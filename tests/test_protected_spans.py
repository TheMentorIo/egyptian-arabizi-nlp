import unittest

from modeling.features import CharVocab
from modeling.models.hybrid_decoder import HybridTransliterator
from modeling.models.seq2seq_rnn import Seq2SeqRNN
from modeling.models.statistical_lm import StatisticalLMTransliterator
from modeling.protected_spans import (
    detect_protected_spans,
    mask_protected_spans,
    restore_protected_spans,
)
from modeling.train_neural import NeuralSentenceTransliterator


class ProtectedSpanTests(unittest.TestCase):
    def test_precedence_boundaries_and_franco_exclusions(self):
        text = (
            "3ayez 7al2a w10 el7aya 3'areeba 7'lal 2'adam mesta7'as at (https://example.com/a(b)/c). "
            "Contact me@test.org on 2010-05-19 at 3:49 pm; code 007, ٢٥%, 85,350, and 72."
        )
        spans = detect_protected_spans(text)
        kinds_texts = [(sp.kind, sp.text) for sp in spans]
        self.assertEqual(
            kinds_texts,
            [
                ("url", "https://example.com/a(b)/c"),
                ("email", "me@test.org"),
                ("date", "2010-05-19"),
                ("time", "3:49 pm"),
                ("number", "007"),
                ("number", "٢٥%"),
                ("number", "85,350"),
                ("number", "72"),
            ],
        )
        # Ensure Franco alphanumeric tokens and apostrophe digraphs are never protected
        protected_set = {t for _, t in kinds_texts}
        for tok in ("3ayez", "7al2a", "w10", "el7aya", "3'areeba", "7'lal", "2'adam", "mesta7'as", "3", "7", "2"):
            self.assertNotIn(tok, protected_set)

    def test_mask_restore_repeated_spans_and_sentinel_collision(self):
        src = "visit https://a.com and 007 twice: https://a.com + 007 ⟦keep⟧"
        masked, spans, delim = mask_protected_spans(src)
        self.assertNotEqual(delim, ("⟦", "⟧"))
        self.assertEqual([sp.text for sp in spans], ["https://a.com", "007", "https://a.com", "007"])
        restored, report = restore_protected_spans(masked, spans, delim)
        self.assertEqual(restored, src)
        self.assertTrue(report["all_restored_once"])
        self.assertTrue(report["order_preserved"])
        self.assertEqual(report["leaked_placeholders"], 0)

        # Missing or duplicated restoration must be caught by invariants
        bad_dup, rep_dup = restore_protected_spans(masked + f" {delim[0]}1{delim[1]}", spans, delim)
        self.assertFalse(rep_dup["all_restored_once"])
        self.assertIn(1, rep_dup["duplicated_ids"])
        self.assertIn("007", bad_dup)

        bad_miss, rep_miss = restore_protected_spans(masked.replace(f"{delim[0]}2{delim[1]}", ""), spans, delim)
        self.assertFalse(rep_miss["all_restored_once"])
        self.assertIn(2, rep_miss["missing_ids"])

    def test_inference_paths_single_batch_consistency_and_no_leaks(self):
        stat = StatisticalLMTransliterator(
            lexicon={"enta": [("انت", -0.05)], "visit": [("زور", -0.05)], "w": [("و", -0.05)]},
            ascii_keep=set(),
            char_table={"1:a": [("ا", -0.1)]},
            unigrams={"انت": -1.0, "زور": -1.0},
            bigrams={},
            trigrams={},
            unk_logp=-8.0,
        )
        vocab = CharVocab(list("abcdefghijklmnopqrstuvwxyz 'اأإبتجحخدذرزسشصضطظعغفقكلمنهويىة"))
        rnn = Seq2SeqRNN(len(vocab), emb_dim=16, hidden_dim=32, enc_layers=2, dropout=0.0, pad_id=vocab.pad_id)
        hyb = HybridTransliterator(
            stat,
            NeuralSentenceTransliterator(rnn, vocab, features="context"),
            lambda_neural=0.0,
            enable_repair=True,
            use_protected_spans=True,
        )

        samples = [
            "enta visit https://site.org/path?x=1&y=2, 3:49 pm",
            "visit me@mail.com on 2020-05-19, 007 and w 72",
        ]
        for s in samples:
            stat_out = stat.predict(s, use_protected_spans=True)
            hyb_single = hyb.predict(s)
            self.assertNotIn("⟦", stat_out)
            self.assertNotIn("⟦", hyb_single)
            for sp in detect_protected_spans(s):
                self.assertIn(sp.text, stat_out)
                self.assertIn(sp.text, hyb_single)

        batch_out = hyb.predict_batch(samples)
        for s, b_pred in zip(samples, batch_out):
            self.assertEqual(hyb.predict(s), b_pred)
