import random
import unittest
from collections import Counter

from modeling.train import aligned_words, contains_heldout, distance, fit, new_spellings, predictor


class ModelingTests(unittest.TestCase):
    def test_edit_distance(self):
        rng = random.Random(5)
        for _ in range(100):
            a, b = ([rng.randrange(4) for _ in range(rng.randrange(24))] for _ in range(2))
            row = list(range(len(b)+1))
            for i, left in enumerate(a,1):
                next_row = [i]
                for j,right in enumerate(b,1):
                    next_row.append(min(next_row[-1]+1,row[j]+1,row[j-1]+(left!=right)))
                row = next_row
            self.assertEqual(distance(a,b),row[-1])

    def test_attached_article_and_unseen_word(self):
        pairs = list(aligned_words("el ta2a bnt","الطاقة بنت"))
        self.assertEqual(pairs,[("el ta2a","الطاقة"),("bnt","بنت")])
        model = fit({word:Counter({target:4}) for word,target in pairs})
        self.assertEqual(predictor(model,"combined")("EL ta2a, bnt?"),"الطاقة، بنت؟")
        self.assertEqual(predictor(model,"combined")("bnb"),"بنب")
        self.assertEqual(predictor(model,"word")("bnb"),"bnb")

    def test_review_passage_embedded_in_a_longer_paragraph(self):
        trie = {"el": {"beet": {"?": {None: True}}}}
        self.assertTrue(contains_heldout(["fe", "el", "beet", "?", "ah"], trie))
        self.assertFalse(contains_heldout(["el", "beet"], trie))
        self.assertFalse(contains_heldout(["el", "gamed", "beet", "?"], trie))

    def test_raw_vocabulary_votes(self):
        # Repetition inside one record gives at most one vote. Ambiguous keys abstain.
        self.assertEqual(list(new_spellings(["bnt", "bnt"], "بنت بنت", {})), [("bnt", "بنت")])
        self.assertEqual(list(new_spellings(["bnt"], "بنت بنات", {})), [])
        self.assertEqual(list(new_spellings(["bnt"], "بنت", {"bnt":"بنت"})), [])
