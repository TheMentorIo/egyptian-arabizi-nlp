import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cleaning.legacy_v1 as cleaner
from cleaning.legacy_v1 import align, records, reviewed


class CorrespondenceTests(unittest.TestCase):
    def test_real_rows(self):
        rows = records(cleaner.PROJECT / "dataset.csv")
        try:
            first, second = next(rows), next(rows)
        finally:
            rows.close()
        spans = align(first["Franco"], first["Egyptian"])
        self.assertEqual(spans[0][::2], (0, 0))
        self.assertGreaterEqual(spans[0][1], len("n2l w t7weel el ta2a"))
        self.assertGreaterEqual(spans[0][3], len("نقل وتحويل الطاقة"))
        for s,e,t,u in align(second["Franco"], second["Egyptian"]):
            self.assertGreater(t, 0)
            self.assertLess(e-s, len(second["Franco"]))

    def test_extra_heading_and_different_wrapping(self):
        f = "n2l w t7weel\nel ta2a"
        a = "عنوان مختلف\nنقل وتحويل الطاقة"
        self.assertEqual(align(f,a), [(0,len(f),a.index("نقل"),len(a))])

    def test_missing_middle(self):
        f = "n2l w t7weel el ta2a. EXTRA words here. by7sl n2l el ta2a"
        a = "نقل وتحويل الطاقة. بيحصل نقل الطاقة"
        spans = align(f,a)
        self.assertEqual(len(spans), 2)
        self.assertEqual([f[s:e] for s,e,_,_ in spans],
                         ["n2l w t7weel el ta2a.", "by7sl n2l el ta2a"])

    def test_numeric_mismatch(self):
        self.assertFalse(align("n2l w t7weel el ta2a 32", "نقل وتحويل الطاقة ٣٣"))

    def test_ambiguous_repetition(self):
        self.assertFalse(align("n2l w t7weel el ta2a","نقل وتحويل الطاقة. نقل وتحويل الطاقة."))

    def test_arabic_with_latin_acronyms(self):
        copied = "الدعم والمشورة قبل وبعد الولادة PANDAS"
        self.assertFalse(align(copied,copied))

    def test_decimal_boundary(self):
        self.assertFalse(align("n2l w t7weel el ta2a 12.5", "نقل وتحويل الطاقة ١٢.٣"))

    def test_learn_uses_development_only(self):
        token = {"label":"FULL_MATCH", "reviewer":"test", "Franco":"foobar",
                 "Egyptian":"كتب", "split":"development"}
        try:
            cleaner.learn([dict(token,ID="1"),dict(token,ID="2",split="reserved")])
            self.assertNotIn("foobar",cleaner.ALIASES)
            cleaner.learn([dict(token,ID="1"),dict(token,ID="2")])
            self.assertEqual(cleaner.sound("foobar"),cleaner.sound("كتب"))
        finally:
            cleaner.learn([])

    def test_review_round_trip(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(cleaner, "ROOT", Path(directory)):
            path = Path(directory)/"dataset.csv"
            source = [
                {"ID":"1","Franco":"n2l w t7weel el ta2a","Egyptian":"نقل وتحويل الطاقة"},
                {"ID":"2","Franco":"by7sl n2l el ta2a","Egyptian":"بيحصل نقل الطاقة"},
            ]
            with path.open("w", newline="",encoding="utf-8") as f:
                w = csv.DictWriter(f,fieldnames=source[0])
                w.writeheader()
                w.writerows(source)
            ref = dict(source[0],split="reserved",group=cleaner.group(source[0]["Franco"]),
                       label="FULL_MATCH",spans="",reviewer="fixture")
            (cleaner.ROOT/"review").mkdir()
            with (cleaner.ROOT/"review/reference.csv").open("w", newline="",encoding="utf-8") as f:
                w = csv.DictWriter(f,fieldnames=ref)
                w.writeheader()
                w.writerow(ref)
            cleaner.clean(path,1)
            cleaner.verify(path)
            cleaner.evaluate()
            row, = cleaner.read_csv("review/reserved_pairs.csv")
            row.update(correct="yes", reviewer="fixture")
            with (cleaner.ROOT/"review/reserved_pairs.csv").open("w",newline="",encoding="utf-8") as f:
                w = csv.DictWriter(f,fieldnames=row)
                w.writeheader()
                w.writerow(row)
            cleaner.evaluate()
            metrics = json.loads((cleaner.ROOT/"diagnostics/evaluation.json").read_text())
            self.assertEqual(metrics["reserved_pair_precision"],1)
            self.assertEqual(metrics["reserved_character_coverage"],1)
            self.assertFalse(metrics["audit_target_met"])
            self.assertEqual([r["ID"] for r in cleaner.read_csv("review/audit.csv")],["2"])

    def test_review_boundaries(self):
        with self.assertRaises(ValueError):
            reviewed(dict(ID="1",Franco="abc",Egyptian="١٢٣",label="PARTIAL_MATCH",
                          reviewer="reader",spans="[[0,4,0,3]]"))


if __name__ == "__main__":
    unittest.main()
