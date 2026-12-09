import unittest

from iterative.scorer import (
    align_chars_deterministic,
    paired_bootstrap_ci,
    score_passage,
    score_predictions,
)
from modeling.protected_spans import detect_protected_spans


class IterativeScorerTests(unittest.TestCase):
    def test_boundary_insertions_empty_and_repeated_strings(self):
        # 1. Protected span in middle: insertion at boundary adjacent to linguistic char counts as linguistic!
        ref = "عام 2020 هنا"
        ranges = [[4, 8]]
        exp_spans = [{"span_id": 0, "kind": "number", "start": 0, "end": 4, "text": "2020"}]

        # Inserted 'X' immediately after '2020' (adjacent to ' ') -> linguistic_ins=1
        res_adj = score_passage(ref, "عام 2020X هنا", ranges, exp_spans)
        self.assertEqual(res_adj["linguistic_char_errors"], 1)
        self.assertEqual(res_adj["linguistic_ins"], 1)
        self.assertEqual(res_adj["expected_copy_failures"], 0)

        # Inserted 'X' wholly inside '2020' -> protected_char_errors=1, full=1, AND missing span!
        res_in = score_passage(ref, "عام 20X20 هنا", ranges, exp_spans)
        self.assertEqual(res_in["linguistic_char_errors"], 0)
        self.assertEqual(res_in["protected_char_errors"], 1)
        self.assertEqual(res_in["full_char_errors"], 1)
        self.assertEqual(res_in["expected_copy_failures"], 1)
        self.assertEqual(res_in["missing_spans"], 1)

        # 2. Blank prediction charges full deletions + missing spans
        res_empty = score_passage(ref, "", ranges, exp_spans)
        self.assertEqual(res_empty["linguistic_char_errors"], res_empty["linguistic_ref_chars"])
        self.assertEqual(res_empty["full_char_errors"], len(ref))
        self.assertEqual(res_empty["expected_copy_failures"], 1)

        # 3. Duplicated repeated protected span
        res_dup = score_passage(ref, "عام 2020 2020 هنا", ranges, exp_spans)
        self.assertEqual(res_dup["duplicated_spans"], 1)
        self.assertGreater(res_dup["expected_copy_failures"], 0)

    def test_adversarial_linguistic_hidden_in_protected_span_caught_by_copy_gates(self):
        # Adversary drops expected 'https://x.com' and replaces with valid linguistic Arabic
        ref = "افتح https://x.com هنا"
        pred = "افتح الموقع هنا"
        exp_spans = [{"span_id": 0, "kind": "url", "start": 5, "end": 18, "text": "https://x.com"}]
        res = score_passage(ref, pred, [[5, 18]], exp_spans)
        self.assertEqual(res["missing_spans"], 1)
        self.assertEqual(res["expected_copy_failures"], 1)

        # False protection check: Franco word '3ayez' wrongly marked protected
        exp_clean = [sp.to_dict() for sp in detect_protected_spans("3ayez 2020")]
        false_det = exp_clean + [{"span_id": 1, "kind": "number", "start": 0, "end": 5, "text": "3ayez"}]
        res_fp = score_passage("عايز 2020", "عايز 2020", [[5, 9]], exp_clean, detected_spans=false_det)
        self.assertEqual(res_fp["false_protection_count"], 1)
        self.assertEqual(res_fp["extra_spans"], 1)

    def test_arabic_latin_mix_deterministic_tie_breaking_and_missing_pred_error(self):
        ops1 = align_chars_deterministic("abc def", "abXdef")
        ops2 = align_chars_deterministic("abc def", "abXdef")
        self.assertEqual(ops1, ops2)

        manifest = {
            "rows": [
                {
                    "ID": "1",
                    "Franco": "enta",
                    "Egyptian": "أنت",
                    "expected_protected_spans": [],
                    "ref_protected_ranges": [],
                }
            ]
        }
        with self.assertRaises(ValueError):
            score_predictions(manifest, [None])  # type: ignore[list-item]

        boot = paired_bootstrap_ci([10, 12, 8, 15], [3, 4, 2, 5], [1, 2, 1, 3], n_boot=200, seed=42)
        self.assertLess(boot["observed_diff_cer"], 0.0)
        self.assertGreater(boot["prob_cand_better"], 0.9)
