import csv
import unittest
from pathlib import Path

from cleaning.phonetics import LATIN_RE
from modeling.build_gold_test import build_gold_test_set
from modeling.features import CharVocab, normalize_mixed_and_digit_tokens
from modeling.models.hybrid_decoder import HybridTransliterator
from modeling.models.repair_stage import PostDecodeRepairer
from modeling.models.seq2seq_rnn import Seq2SeqRNN
from modeling.models.seq2seq_transformer import Seq2SeqTransformer
from modeling.models.statistical_lm import StatisticalLMTransliterator
from modeling.train_neural import NeuralSentenceTransliterator


class RepairStageAndGoldTestTests(unittest.TestCase):
    def _dummy_stat(self) -> StatisticalLMTransliterator:
        return StatisticalLMTransliterator(
            lexicon={
                "ana": [("أنا", -0.05)],
                "mesh": [("مش", -0.05)],
                "fahm": [("فهم", -0.45), ("فاهم", -0.55)],
                "el": [("ال", -0.05)],
                "mawdoo3": [("الموضوع", -0.05)],
                "bass": [("بص", -0.35), ("باص", -0.40)],
                "elmadrasa": [("المدرسة", -0.05)],
                "le": [("إلى", -0.3), ("ل", -0.4)],
                "shahr": [("شهر", -0.05)],
                "org": [("أورج", -0.05)],
                "book": [("بوك", -0.05)],
            },
            ascii_keep=set(),
            char_table={
                "1:s": [("س", -0.1)],
                "1:t": [("ت", -0.1)],
                "1:r": [("ر", -0.1)],
                "1:y": [("ي", -0.1)],
                "1:p": [("ب", -0.1)],
                "1:e": [("ي", -0.1)],
                "1:a": [("ا", -0.1)],
                "1:n": [("ن", -0.1)],
            },
            unigrams={
                "أنا": -2.0,
                "مش": -2.0,
                "فهم": -3.0,
                "فاهم": -2.8,
                "الموضوع": -2.5,
                "بص": -2.5,
                "باص": -3.0,
                "المدرسة": -2.2,
                "وبشجع": -3.5,
                "ووبشجع": -12.0,
            },
            bigrams={
                ("مش", "فاهم"): -0.4,
                ("مش", "فهم"): -3.5,
                ("فاهم", "الموضوع"): -0.3,
                ("فهم", "الموضوع"): -3.5,
                ("باص", "المدرسة"): -0.2,
                ("بص", "المدرسة"): -5.0,
            },
            trigrams={
                ("مش", "فاهم", "الموضوع"): -0.2,
                ("مش", "فهم", "الموضوع"): -6.0,
                ("أنا", "مش", "فاهم"): -0.4,
                ("أنا", "مش", "فهم"): -5.5,
            },
            unk_logp=-9.0,
        )

    def test_oov_loop_repair_and_double_waw_repair(self):
        stat = self._dummy_stat()
        rep = PostDecodeRepairer(stat, lm_weight=0.30, repair_margin=0.40)

        # 1. OOV repeating-loop garbage repaired via char_candidates
        segs = [(0, 1, "الستريبسرينسرينسرينس")]
        fixed = rep.repair_segments(["strypser"], segs, [False])
        self.assertEqual(len(fixed[0][2]) > 0, True)
        self.assertNotIn("رينسرينس", fixed[0][2])

        # 2. Double-waw repair when source does not start with w/o/u/v
        segs_waw = [(0, 1, "ووبشجع")]
        fixed_waw = rep.repair_segments(["bsh3'km"], segs_waw, [False])
        self.assertEqual(fixed_waw[0][2], "وبشجع")
        self.assertEqual(rep.repair_text("أنا بحب بلدي ووبشجع"), "أنا بحب بلدي وبشجع")

    def test_bidirectional_lm_homograph_and_hyphen_proclitic(self):
        stat = self._dummy_stat()
        vocab = CharVocab(list("abcdefghijklmnopqrstuvwxyz 'اأإبتجحخدذرزسشصضطظعغفقكلمنهويىة"))
        rnn = Seq2SeqRNN(len(vocab), emb_dim=16, hidden_dim=32, enc_layers=2, dropout=0.0, pad_id=vocab.pad_id)
        hyb = HybridTransliterator(
            stat,
            NeuralSentenceTransliterator(rnn, vocab, features="context"),
            lambda_neural=0.0,
            enable_repair=True,
            repair_lm_weight=0.40,
            repair_margin=0.40,
        )

        # Bidirectional left+right LM repairs "فهم الموضوع" -> "فاهم الموضوع" & "بص المدرسة" -> "باص المدرسة"
        out1 = hyb.predict("ana mesh fahm el mawdoo3")
        self.assertIn("فاهم", out1)
        out2 = hyb.predict("bass elmadrasa")
        self.assertIn("باص المدرسة", out2)

        # Hyphenated "le-shahr" must attach as "لشهر", not "إلى شهر"
        out3 = hyb.predict("le-shahr org book")
        self.assertIn("لشهر", out3)
        self.assertNotIn("إلى شهر", out3)
        self.assertIn("أورج", out3)
        self.assertIn("بوك", out3)
        self.assertFalse(LATIN_RE.search(out3))

    def test_decode_greedy_anti_repetition_loop_guard(self):
        self.assertTrue(Seq2SeqRNN._has_repeat_loop([5, 6, 7, 5, 6, 7]))
        self.assertTrue(Seq2SeqTransformer._has_repeat_loop([8, 9, 8, 9]))
        self.assertFalse(Seq2SeqRNN._has_repeat_loop([5, 6, 7, 8, 9]))

        self.assertEqual(normalize_mixed_and_digit_tokens("5tوتين w10"), "5twtyn w-10")

    def test_gold_test_500_exists_and_clean(self):
        gold_path = Path("results/pairs_v2/gold_test_500.tsv")
        if not gold_path.exists():
            gold_path = build_gold_test_set()
        with gold_path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(rows), 500)
        self.assertTrue(all(not LATIN_RE.search(r["Egyptian"]) for r in rows))


if __name__ == "__main__":
    unittest.main()
