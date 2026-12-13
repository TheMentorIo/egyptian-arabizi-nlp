"""Tests for Sentence Transformer data prep, model forward/decode, protected spans, and resume."""
import argparse
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from modeling.models.sentence_transformer import (
    BOS_ID,
    PAD_ID,
    SentenceSeq2SeqTransformer,
    SentenceTransformerTransliterator,
    train_sentencepiece_tokenizer,
)
from modeling.prepare_sentence_data import mask_pair_protected_spans, prepare_sentence_data
from modeling.train_sentence_transformer import train_sentence_transformer
import sentencepiece as spm


class SentenceTransformerTests(unittest.TestCase):
    def test_mask_pair_protected_spans_and_data_filtering(self):
        # Guard numeric boundary: standalone '2' skips '20' and matches standalone '2'
        mf2, ma2, n_sp2 = mask_pair_protected_spans("for 2 days", "لمدة 20 يوم و 2 ساعة")
        self.assertEqual(n_sp2, 1)
        self.assertEqual(mf2, "for ⟦0⟧ days")
        self.assertEqual(ma2, "لمدة 20 يوم و ⟦0⟧ ساعة")

        # Exact protected span matching across URL, date, time, two numbers
        mf, ma, n_sp = mask_pair_protected_spans(
            "visit https://example.com on 2020-05-19 at 3:49 pm for 2 days (not 20)",
            "زور https://example.com في 2020-05-19 الساعة 3:49 pm لمدة 2 يوم (مش 20)",
        )
        self.assertEqual(n_sp, 5)
        self.assertIn("⟦0⟧", mf)
        self.assertIn("⟦4⟧", mf)
        self.assertIn("⟦3⟧", ma)
        self.assertIn("⟦4⟧", ma)

        # Missing span in Arabic leaves pair raw
        rf, ra, n_zero = mask_pair_protected_spans("ana 3ayez 25 ktab", "أنا عايز خمسة وعشرين كتاب")
        self.assertEqual(n_zero, 0)
        self.assertEqual(rf, "ana 3ayez 25 ktab")
        self.assertEqual(ra, "أنا عايز خمسة وعشرين كتاب")

        # 2. prepare_sentence_data preserves tanween and filters low sim / high Latin / long rows
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_tsv = root / "train.tsv"
            tune_tsv = root / "tune.tsv"
            out_dir = root / "out"

            train_tsv.write_text(
                "\n".join(
                    [
                        "ID\tFranco\tEgyptian\ttier\tsim\tsource",
                        "1\tana b7eb el shoghl gedan\tأنا بحب الشغل جداً\t1\t0.96\teq",
                        "2\thowwa gay dayman 3:49 pm\tهو جاي دايماً 3:49 pm\t1\t0.95\teq",
                        "3\thadaf mohem\tthis is mostly english words not arabic\t1\t0.95\teq",
                        "4\tlow sim text\tنص ضعيف\t2\t0.70\teq",
                        "5\t" + ("a" * 400) + "\tنص طويل\t1\t0.99\teq",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            tune_tsv.write_text(
                "ID\tFranco\tEgyptian\ttier\tsim\tsource\n"
                "10\tenta 3amel eh\tأنت عامل إيه\t1\t0.98\teq\n",
                encoding="utf-8",
            )

            stats = prepare_sentence_data(
                train_tsv=train_tsv,
                tune_tsv=tune_tsv,
                out_dir=out_dir,
                min_sim=0.85,
                max_rows=10,
                max_chars=384,
                seed=261128,
            )
            self.assertEqual(stats["kept_rows"], 2)
            self.assertEqual(stats["filtered_out"]["high_latin_arabic"], 1)
            self.assertEqual(stats["filtered_out"]["low_sim"], 1)
            self.assertEqual(stats["filtered_out"]["too_long"], 1)

            with gzip.open(out_dir / "train_sent.tsv.gz", "rt", encoding="utf-8") as gz:
                lines = [ln.rstrip("\n") for ln in gz if ln.strip()]
            self.assertEqual(lines[0], "Franco\tEgyptian")
            self.assertIn("جداً", lines[1])
            self.assertIn("دايماً ⟦0⟧", lines[2])

    def test_model_forward_decode_and_protected_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            corpus.write_text(
                "\n".join(
                    [
                        "enta 3amel eh w 3ayez 7'las ⟦0⟧",
                        "أنت عامل إيه وعايز خلاص ⟦0⟧",
                        "visit ⟦0⟧ on ⟦1⟧ at ⟦2⟧ test",
                        "زور ⟦0⟧ يوم ⟦1⟧ الساعة ⟦2⟧ تجربة",
                    ]
                    * 15
                )
                + "\n",
                encoding="utf-8",
            )
            spm_model = train_sentencepiece_tokenizer(corpus, root / "spm_test", vocab_size=512)
            sp = spm.SentencePieceProcessor(model_file=str(spm_model))
            # Check user-defined sentinel token stays atomic as 1 piece inside text
            pieces = sp.encode("visit ⟦0⟧ bokra", out_type=str)
            self.assertIn("⟦0⟧", pieces)
            self.assertEqual(sp.decode(sp.encode("visit ⟦0⟧ bokra", out_type=int)), "visit ⟦0⟧ bokra")

            model = SentenceSeq2SeqTransformer(
                vocab_size=sp.get_piece_size(),
                d_model=64,
                nhead=4,
                num_encoder_layers=2,
                num_decoder_layers=2,
                dim_feedforward=128,
                dropout=0.0,
            )
            self.assertIs(model.lm_head.weight, model.embed.weight)

            model.eval()
            src = torch.tensor([[BOS_ID, 5, 6, 7], [BOS_ID, 5, 6, PAD_ID]], dtype=torch.long)
            tgt = torch.tensor([[BOS_ID, 8, 9], [BOS_ID, 8, 10]], dtype=torch.long)
            with torch.inference_mode():
                logits = model(src, tgt)
                self.assertEqual(logits.shape, (2, 3, sp.get_piece_size()))

                # Verify incremental KV-cache matches full-sequence uncached forward within 1e-4
                src_pad = src.eq(PAD_ID)
                mem = model.encode(src, src_key_padding_mask=src_pad)
                ckv = model._precompute_cross_kv(mem)
                cmask = model._build_cross_attn_mask(src_pad, mem.dtype)
                pkv = None
                step_logits = []
                for pos_i in range(tgt.size(1)):
                    sl, pkv = model._decode_step_cached(tgt[:, pos_i], pos_i, ckv, cmask, pkv)
                    step_logits.append(sl.unsqueeze(1))
                cached_logits = torch.cat(step_logits, dim=1)
                self.assertLess((cached_logits - logits).abs().max().item(), 1e-4)

            greedy = model.decode_greedy(src, max_new_tokens=10)
            beam = model.decode_beam(src, beam_size=3, max_new_tokens=10)
            beam_1 = model.decode_beam(src, beam_size=1, max_new_tokens=10)
            self.assertEqual(len(greedy), 2)
            self.assertEqual(len(beam), 2)
            self.assertEqual(beam_1, greedy)

            # Force decoder to echo sentinel ⟦0⟧..⟦3⟧ cleanly and ensure protected-span restore keeps exact spans
            # even if Franco contains apostrophe digraphs like 3'areeba / 7'las.
            wrapper = SentenceTransformerTransliterator(
                model=model, sp=sp, device=torch.device("cpu"), max_new_tokens=16
            )
            test_text = "email me@example.com on 2020-05-19 at 3:49 pm, 007 & 3'areeba 7'las"
            from unittest.mock import patch

            with patch.object(
                model,
                "decode_beam",
                return_value=[sp.encode("راسل ⟦0⟧ يوم ⟦1⟧ الساعة ⟦2⟧، ⟦3⟧ غريبة خلاص", out_type=int)],
            ):
                out = wrapper.predict(test_text, beam_size=2)
            self.assertIn("me@example.com", out)
            self.assertIn("2020-05-19", out)
            self.assertIn("3:49 pm", out)
            self.assertIn("007", out)
            self.assertNotIn("⟦", out)

    def test_small_cpu_train_and_resume_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_tsv = root / "train_sent.tsv.gz"
            val_tsv = root / "val_sent.tsv"
            spm_corpus = root / "spm_corpus.txt"
            out_dir = root / "ckpt"

            sample_pairs = [
                ("enta 3amel eh", "أنت عامل إيه"),
                ("el gaw gamil gedan", "الجو جميل جداً"),
                ("ana raye7 el shoghl", "أنا رايح الشغل"),
                ("visit ⟦0⟧ bokra", "زور ⟦0⟧ بكرة"),
                ("da kalam kwayes awi", "ده كلام كويس أوي"),
                ("mesta7'as men el 3'orba", "مستخس من الغربة"),
            ] * 8

            with gzip.open(train_tsv, "wt", encoding="utf-8") as gz:
                gz.write("Franco\tEgyptian\n")
                for f, a in sample_pairs:
                    gz.write(f"{f}\t{a}\n")

            with val_tsv.open("w", encoding="utf-8") as vf:
                vf.write("ID\tFranco\tEgyptian\ttier\tsim\tsource\n")
                for i, (f, a) in enumerate(sample_pairs[:4]):
                    vf.write(f"{i}\t{f}\t{a}\t1\t1.0\teq\n")

            with spm_corpus.open("w", encoding="utf-8") as cf:
                for f, a in sample_pairs:
                    cf.write(f"{f}\n{a}\n")

            def _make_args(max_steps: int, resume: bool) -> argparse.Namespace:
                return argparse.Namespace(
                    train_tsv=train_tsv,
                    val_tsv=val_tsv,
                    spm_corpus=spm_corpus,
                    out_dir=out_dir,
                    vocab_size=512,
                    d_model=128,
                    nhead=4,
                    enc_layers=2,
                    dec_layers=2,
                    d_ff=256,
                    dropout=0.1,
                    epochs=2,
                    max_steps=max_steps,
                    batch_tokens=256,
                    grad_accum=1,
                    lr=5e-4,
                    warmup_steps=2,
                    label_smoothing=0.05,
                    save_every=1,
                    eval_every=2,
                    eval_limit=4,
                    seed=261128,
                    resume=resume,
                    small=True,
                )

            res1 = train_sentence_transformer(_make_args(max_steps=2, resume=False))
            self.assertEqual(res1["global_step"], 2)
            self.assertTrue((out_dir / "spm_franco_ar.model").exists())
            self.assertTrue((out_dir / "sentence_transformer_last.pt").exists())
            self.assertTrue((out_dir / "sentence_transformer_best.pt").exists())

            res2 = train_sentence_transformer(_make_args(max_steps=4, resume=True))
            self.assertEqual(res2["global_step"], 4)
            history_lines = (out_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(history_lines), 2)

            loaded = SentenceTransformerTransliterator.load(
                ckpt_path=out_dir / "sentence_transformer_best.pt",
                spm_path=out_dir / "spm_franco_ar.model",
                device="cpu",
            )
            pred = loaded.predict("visit https://example.com bokra", beam_size=2)
            self.assertIsInstance(pred, str)
            # Protected span must always round-trip cleanly if emitted or absent, no leaked sentinel tokens
            self.assertNotIn("⟦", pred)

            # Verify dynamic int8 quantization on CPU works without PyTorch MHA fastpath crash
            loaded_q = SentenceTransformerTransliterator.load(
                ckpt_path=out_dir / "sentence_transformer_best.pt",
                spm_path=out_dir / "spm_franco_ar.model",
                device="cpu",
                quantize_cpu=True,
            )
            pred_q = loaded_q.predict("visit https://example.com bokra", beam_size=2)
            self.assertIsInstance(pred_q, str)
            self.assertNotIn("⟦", pred_q)


if __name__ == "__main__":
    unittest.main()
