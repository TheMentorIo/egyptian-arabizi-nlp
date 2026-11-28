import csv
import tempfile
import unittest
from pathlib import Path

from cleaning.clean_v2 import evaluate_pair, extract_record_pairs, run_cleaning
from cleaning.phonetics import numbers_compatible, skeleton_similarity, soft_skeleton

PROJECT = Path(__file__).resolve().parents[1]
csv.field_size_limit(2**31 - 1)


def _fetch_rows(target_ids: set[str]) -> dict[str, dict[str, str]]:
    found = {}
    with (PROJECT / "dataset.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["ID"] in target_ids:
                found[row["ID"]] = row
                if len(found) == len(target_ids):
                    break
    return found


class CleanV2Tests(unittest.TestCase):
    def test_phonetic_fixes_and_soft_skeleton(self):
        self.assertEqual(soft_skeleton("eh"), soft_skeleton("إيه"))
        self.assertEqual(soft_skeleton("fi"), soft_skeleton("في"))
        self.assertEqual(soft_skeleton("fe"), soft_skeleton("في"))
        self.assertEqual(soft_skeleton("3ala"), soft_skeleton("على"))
        self.assertEqual(soft_skeleton("el-nas"), soft_skeleton("الناس"))
        self.assertEqual(soft_skeleton("6ayeb"), soft_skeleton("طيب"))
        self.assertEqual(soft_skeleton("3'areeb"), soft_skeleton("غريب"))
        self.assertEqual(soft_skeleton("7'las"), soft_skeleton("خلاص"))
        self.assertGreaterEqual(
            skeleton_similarity("enta 3amel eh?", "أنت عامل إيه؟"), 0.85
        )

    def test_numbers_compatible(self):
        self.assertFalse(
            numbers_compatible("n2l w t7weel el ta2a 32", "نقل وتحويل الطاقة ٣٣")
        )
        self.assertTrue(
            numbers_compatible(
                "sana 1992 fel qarn 20", "سنة ١٩٩٢ في القرن ٢٠"
            )
        )

    def test_real_records_recovery_and_hallucination_rejection(self):
        rows = _fetch_rows({"1", "201", "401", "601", "901", "1001"})
        # ID 1 should recover the previously dropped nuclear energy line
        _, pairs_1, _ = extract_record_pairs(rows["1"])
        joined_1 = " ".join(p[0] for p in pairs_1)
        self.assertIn("2anbela", joined_1)
        self.assertGreaterEqual(len(pairs_1), 3)

        # IDs 201, 401, 601, 901 should recover cleanly (strict cleaner got 0 on them)
        for rid in ("201", "401", "601", "901"):
            _, pairs, _ = extract_record_pairs(rows[rid])
            self.assertGreater(len(pairs), 0, f"Expected recovered pairs for ID {rid}")

        # ID 1001's hallucinated sentence (Christianity mismatch) must be rejected
        _, pairs_1001, _ = extract_record_pairs(rows["1001"])
        for f_txt, a_txt, _, _, _ in pairs_1001:
            self.assertNotIn("المسيحية", a_txt)
        bad_tier, _, _ = evaluate_pair(
            "3la sbeel el meisal, lma t7'aly tb3d 3n el 7'laf el 3'l6 w el 7'laf el 3'l6, momken tbda bta3ref nafsak.",
            "على سبيل المثال، إذا كنت تريد طفلك أن يتعلم أكثر عن المسيحية، يمكنك البدء بتقديم نفسك مع الأساسيات.",
        )
        self.assertEqual(bad_tier, 0)

    def test_resume_matches_fresh_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_csv = root / "input.csv"
            split_csv = root / "split.csv"
            out_fresh = root / "fresh"
            out_resume = root / "resume"

            rows = []
            split_rows = []
            for i in range(1, 21):
                split_name = "development" if i % 5 == 0 else "train"
                rows.append(
                    {
                        "ID": str(i),
                        "Franco": f"ana {i} 3ayz aroo7 el gam3a ya sa7by",
                        "Egyptian": f"أنا {i} عايز أروح الجامعة يا صاحبي",
                    }
                )
                split_rows.append({"ID": str(i), "source_group": f"g{i}", "split": split_name})

            with input_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["ID", "Franco", "Egyptian"])
                w.writeheader()
                w.writerows(rows)
            with split_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["ID", "source_group", "split"])
                w.writeheader()
                w.writerows(split_rows)

            run_cleaning(
                input_csv, split_csv, out_fresh, workers=1, chunk_size=5, resume=False
            )
            # Partial run: 10 rows (chunks 0 and 1)
            run_cleaning(
                input_csv, split_csv, out_resume, workers=1, chunk_size=5, resume=True, limit=10
            )
            marker0 = out_resume / "shards/chunk_0000.done"
            marker1 = out_resume / "shards/chunk_0001.done"
            self.assertTrue(marker0.exists())
            self.assertTrue(marker1.exists())
            mtime0 = marker0.stat().st_mtime_ns
            # Resume full 20 rows; chunks 0 & 1 must be skipped (mtime unchanged)
            run_cleaning(
                input_csv, split_csv, out_resume, workers=1, chunk_size=5, resume=True, limit=None
            )
            self.assertEqual(marker0.stat().st_mtime_ns, mtime0)
            for name in ("train.tsv", "dev.tsv", "review.tsv"):
                self.assertEqual(
                    (out_fresh / name).read_text(encoding="utf-8"),
                    (out_resume / name).read_text(encoding="utf-8"),
                )


if __name__ == "__main__":
    unittest.main()
