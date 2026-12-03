import csv
import tempfile
import unittest
from pathlib import Path

from cleaning.phonetics import LATIN_RE
from modeling.features import (
    align_sentence_words,
    clean_arabic_clitics_and_hyphens,
    normalize_mixed_and_digit_tokens,
    tokenize_with_spans,
)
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

        # Non-proclitic words with empty soft skeletons ('ya', 'awy') must NOT merge!
        pairs3, _ = align_sentence_words("7elwa awy ya hnm", "حلوة أوي يا هانم")
        self.assertNotIn(("7elwa awy", "حلوة"), pairs3)
        self.assertNotIn(("ya hnm", "هانم"), pairs3)
        self.assertIn(("7elwa", "حلوة"), pairs3)

        # Proclitic w/we/wa MUST merge 2:1 instead of poisoning non-w stems with leading و!
        pairs4, _ = align_sentence_words("w ba3deen w yeb3ad w rabna", "وبعدين ويبعد وربنا")
        self.assertIn(("w ba3deen", "وبعدين"), pairs4)
        self.assertIn(("w yeb3ad", "ويبعد"), pairs4)
        self.assertIn(("w rabna", "وربنا"), pairs4)
        self.assertNotIn(("ba3deen", "وبعدين"), pairs4)

        # Tanween "geddan" must NOT split 1:2 into "جدا إن"!
        pairs5, _ = align_sentence_words("geddan ya3ny", "جدا إن")
        self.assertNotIn(("geddan", "جدا إن"), pairs5)

        # Mixed-script and proclitic+digit normalization
        self.assertEqual(normalize_mixed_and_digit_tokens("w10 5tوتين mمكن"), "w-10 5twtyn mmkn")

    def test_english_as_franco_and_clitic_hyphen_cleanup(self):
        # Mixed-Latin targets like "PDF" or "org أو" must not pollute lexicon alignment.
        pairs, _ = align_sentence_words("open org file", "افتح أورج PDF", track_ascii=True)
        self.assertIn(("org", "أورج"), pairs)
        self.assertTrue(all(not LATIN_RE.search(ap) for _, ap in pairs))

        # Every English/Latin word (including org, book, OOV tokens) must transliterate to Arabic.
        lexicon = {
            "org": [("أورج", -0.05)],
            "book": [("بوك", -0.01)],
        }
        char_table = {
            "1:f": [("ف", -0.1)],
            "1:o": [("و", -0.1)],
            "1:b": [("ب", -0.1)],
            "1:a": [("ا", -0.1)],
            "1:r": [("ر", -0.1)],
        }
        model = StatisticalLMTransliterator(
            lexicon=lexicon,
            ascii_keep={"org", "book"},
            char_table=char_table,
            unigrams={"أورج": -1.0, "بوك": -1.0},
            bigrams={},
            trigrams={},
            unk_logp=-8.0,
        )
        out = model.predict("org book foobar", mode="viterbi_lm")
        self.assertIn("أورج", out)
        self.assertIn("بوك", out)
        self.assertFalse(LATIN_RE.search(out), f"Expected zero Latin leftovers in {out!r}")

        self.assertEqual(
            clean_arabic_clitics_and_hyphens("ال-تلفزيون ال-التوحد على-تلفزيون و مية علماء'"),
            "التلفزيون التوحد على تلفزيون ومية علماء",
        )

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
