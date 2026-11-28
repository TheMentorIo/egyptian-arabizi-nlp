import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch

from modeling.features import CharVocab
from modeling.models.hybrid_decoder import clean_arabic_post
from modeling.models.seq2seq_rnn import Seq2SeqRNN
from modeling.models.seq2seq_transformer import Seq2SeqTransformer
from modeling.train_neural import NeuralSentenceTransliterator, train_neural


class NeuralModelTests(unittest.TestCase):
    def test_rnn_and_transformer_forward_and_decode(self):
        vocab = CharVocab(list("abcdefghijklmnopqrstuvwxyz37 'اأبجدهوزحطيكلمنسعفصقرشتثخذضظغىة"))
        s1 = vocab.encode_text("ana <W> gam3a </W> keda", add_eos=True)
        s2 = vocab.encode_text("<W> eh </W>", add_eos=True)
        max_s = max(len(s1), len(s2))
        src = torch.tensor(
            [s1 + [vocab.pad_id] * (max_s - len(s1)), s2 + [vocab.pad_id] * (max_s - len(s2))],
            dtype=torch.long,
        )
        src_lens = torch.tensor([len(s1), len(s2)], dtype=torch.long)
        t1 = vocab.encode_text("جامعة", add_bos=True)
        t2 = vocab.encode_text("إيه", add_bos=True)
        max_t = max(len(t1), len(t2))
        tgt_inp = torch.tensor(
            [t1 + [vocab.pad_id] * (max_t - len(t1)), t2 + [vocab.pad_id] * (max_t - len(t2))],
            dtype=torch.long,
        )

        for model in (
            Seq2SeqRNN(len(vocab), emb_dim=16, hidden_dim=32, enc_layers=2, dropout=0.0, pad_id=vocab.pad_id),
            Seq2SeqTransformer(len(vocab), d_model=32, nhead=4, num_enc_layers=1, num_dec_layers=1, dim_feedforward=64, dropout=0.0, pad_id=vocab.pad_id),
        ):
            logits = model(src, src_lens, tgt_inp)
            self.assertEqual(logits.shape, (2, tgt_inp.size(1), len(vocab)))
            loss = logits.sum()
            loss.backward()

            seqs, avg_lps = model.decode_greedy(src, src_lens, vocab.bos_id, vocab.eos_id, max_len=10)
            self.assertEqual(len(seqs), 2)
            self.assertEqual(len(avg_lps), 2)
            for s in seqs:
                self.assertLessEqual(len(s), 10)

    def test_checkpoint_resume_and_sentence_predictor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "models"
            data_dir.mkdir()

            rows = [
                ["gam3a", "ana <W> gam3a </W>", "جامعة"],
                ["eh", "3amel <W> eh </W>", "إيه"],
                ["mesh", "ana <W> mesh </W> fahm", "مش"],
                ["el", "<W> el </W> nas", "ال"],
                ["nas", "el <W> nas </W>", "ناس"],
            ] * 10

            for fname in ("train_neural.tsv", "val_neural.tsv"):
                with (data_dir / fname).open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f, delimiter="\t")
                    w.writerow(["franco", "context", "arabic"])
                    w.writerows(rows[: 40 if "train" in fname else 10])

            vocab = CharVocab(list("abcdefghijklmnopqrstuvwxyz0123456789 'اأإبتجحخدذرزسشصضطظعغفقكلمنهويىة"))
            (data_dir / "vocab.json").write_text(json.dumps({"itos": vocab.state_dict()}), encoding="utf-8")

            # Train 1 epoch, then resume to epoch 2
            train_neural("rnn", "context", data_dir=data_dir, output_dir=out_dir, run_name="test_rnn", epochs=1, batch_size=16, lr=5e-3, resume=True)
            ckpt1 = torch.load(out_dir / "test_rnn_last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ckpt1["epoch"], 1)

            best_path = train_neural("rnn", "context", data_dir=data_dir, output_dir=out_dir, run_name="test_rnn", epochs=2, batch_size=16, lr=5e-3, resume=True)
            ckpt2 = torch.load(out_dir / "test_rnn_last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ckpt2["epoch"], 2)
            self.assertTrue(best_path.exists())

            pred = NeuralSentenceTransliterator.from_checkpoint(best_path)
            outs = pred.predict_batch(["gam3a, eh? 50,"])
            self.assertEqual(len(outs), 1)
            self.assertIn("؟", outs[0])
            self.assertIn("50,", outs[0])

    def test_hybrid_post_processing(self):
        self.assertEqual(clean_arabic_post("ال مغربي وال علماء'"), "المغربي والعلماء")
        self.assertEqual(clean_arabic_post("ال الولايات المتحدة"), "الولايات المتحدة")


if __name__ == "__main__":
    unittest.main()
