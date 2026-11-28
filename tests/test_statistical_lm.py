import csv
import tempfile
import unittest
from pathlib import Path

from modeling.features import align_sentence_words, tokenize_with_spans
from modeling.models.statistical_lm import StatisticalLMTransliterator, train_statistical_lm


class StatisticalLMTests(unittest.TestCase):
    def test_tokenizer_and_alignment_fixes(self):
        toks = [t for _, _, t, is_w in tokenize_with_spans("el-nas 7'las 50, eh?") if is_w]
        self.assertEqual(toks, ["el", "nas", "7'las", "50", "eh"])

        pairs, ascii_kept = align_sentence_words("el-nas fe el-beet eh?", "الناس في البيت إيه؟", track_ascii=True)
        self.assertIn(("el nas", "الناس"), pairs)
        self.assertIn(("fe", "في"), pairs)
        self.assertIn(("el beet", "البيت"), pairs)
        self.assertIn(("eh", "إيه"), pairs)
        self.assertEqual(ascii_kept, [])

        pairs2, _ = align_sentence_words("ana mesh fahm el mawdoo3", "أنا مش فاهم الموضوع")
        self.assertIn(("fahm", "فاهم"), pairs2)
        self.assertIn(("el mawdoo3", "الموضوع"), pairs2)

    def test_viterbi_homograph_disambiguation(self):
        # "fahm" has equal lexicon priors for "فهم" and "فاهم", LM prefers "مش فاهم"
        lexicon = {
            "ana": [("أنا", -0.1)],
            "mesh": [("مش", -0.1)],
            "fahm": [("فهم", -0.7), ("فاهم", -0.7)],
            "el mawdoo3": [("الموضوع", -0.1)],
        }
        unigrams = {"أنا": -1.5, "مش": -1.5, "فاهم": -1.5, "فهم": -2.0, "الموضوع": -1.5}
        bigrams = {("مش", "فاهم"): -0.1, ("مش", "فهم"): -4.0}
        trigrams = {("أنا", "مش", "فاهم"): -0.05, ("أنا", "مش", "فهم"): -5.0}
        model = StatisticalLMTransliterator(
            lexicon=lexicon,
            ascii_keep=set(),
            char_table={},
            unigrams=unigrams,
            bigrams=bigrams,
            trigrams=trigrams,
            unk_logp=-8.0,
            lambda_lm=0.5,
            lambda_merge=0.5,
        )
        self.assertEqual(
            model.predict("ana mesh fahm el mawdoo3", mode="viterbi_lm"),
            "أنا مش فاهم الموضوع",
        )

    def test_resumable_training_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_tsv = root / "train.tsv"
            rows = []
            for i in range(30):
                rows.append([str(i), "ana 3ayz aroo7 el gam3a", "أنا عايز أروح الجامعة", "1", "0.95", "eq_line"])
                rows.append([str(i + 100), "enta 3amel eh? 50, 1,000", "أنت عامل إيه؟ 50, 1,000", "1", "0.95", "eq_line"])
            with train_tsv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, delimiter="\t")
                w.writerow(["ID", "Franco", "Egyptian", "tier", "sim", "source"])
                w.writerows(rows)

            work_dir = root / "work"
            out_path = root / "stat_lm.pkl.gz"
            train_statistical_lm(
                train_tsv, out_path, work_dir, workers=1, chunk_size=20, resume=True, limit=20
            )
            self.assertTrue((work_dir / "chunk_000.done").exists())
            mtime0 = (work_dir / "chunk_000.done").stat().st_mtime_ns
            model = train_statistical_lm(
                train_tsv, out_path, work_dir, workers=1, chunk_size=20, resume=True, limit=None
            )
            self.assertEqual((work_dir / "chunk_000.done").stat().st_mtime_ns, mtime0)

            loaded = StatisticalLMTransliterator.load(out_path)
            self.assertEqual(loaded.predict("enta 3amel eh? 50,"), "أنت عامل إيه؟ 50,")
            self.assertEqual(loaded.predict("ana 3ayz aroo7 el gam3a"), "أنا عايز أروح الجامعة")
            self.assertTrue(len(loaded.char_candidates("gam3a")[0][0]) > 0)


if __name__ == "__main__":
    unittest.main()
