"""Unified evaluation metrics and error taxonomy for Egyptian Arabizi transliteration."""
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.phonetics import EASTERN_DIGITS, NUMBER_RE, edit_distance

LATIN_RE = re.compile(r"[a-zA-Z]")
WORD_SPLIT_RE = re.compile(r"[^\W_]+", re.UNICODE)
HAMZA_TRANS = str.maketrans("أإآٱ", "اااا")
ORTHO_TRANS = str.maketrans("أإآٱةى", "اااااهي"[:6])

PDF_EXAMPLES = [
    ("ana 3ayz aroo7 el gam3a", "أنا عايز أروح الجامعة"),
    ("enta 3amel eh?", "أنت عامل إيه؟"),
    ("ana mesh fahm el mawdoo3", "أنا مش فاهم الموضوع"),
    ("momken tesa3edny?", "ممكن تساعدني؟"),
]


def seq_edit_distance(a: list[str], b: list[str]) -> int:
    """Exact Levenshtein distance over token sequences via Myers' bit-vector."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) > len(b):
        a, b = b, a
    masks: dict[str, int] = {}
    for i, tok in enumerate(a):
        masks[tok] = masks.get(tok, 0) | (1 << i)
    masks_get = masks.get
    pos = -1
    neg = 0
    score = len(a)
    high = 1 << (len(a) - 1)
    for tok in b:
        eq = masks_get(tok, 0)
        xv = eq | neg
        xh = (((eq & pos) + pos) ^ pos) | eq
        ph = neg | ~(xh | pos)
        mh = pos & xh
        score += bool(ph & high) - bool(mh & high)
        ph = (ph << 1) | 1
        pos = (mh << 1) | ~(xv | ph)
        neg = ph & xv
    return score


def _norm_digits(text: str) -> set[str]:
    out = set()
    for m in NUMBER_RE.findall(text):
        cleaned = m.translate(EASTERN_DIGITS).replace(",", "")
        if len(re.sub(r"\D", "", cleaned)) >= 2:
            out.add(cleaned)
    return out


def evaluate_predictions(
    pairs: list[tuple[str, str, str]],
    predict_fn: Callable[[str], str],
    collect_examples: int = 0,
) -> dict:
    """Compute corpus CER, WER, exact match, length buckets, and error taxonomy."""
    buckets: dict[str, Counter] = {
        "all": Counter(),
        "1-5": Counter(),
        "6-15": Counter(),
        "16+": Counter(),
    }
    tax = Counter()
    sample_errors = []

    for rid, source, target in pairs:
        ref = " ".join(target.split())
        hyp_raw = predict_fn(source)
        hyp = " ".join(hyp_raw.split())

        ref_words = ref.split()
        hyp_words = hyp.split()
        ce = edit_distance(ref, hyp)
        we = seq_edit_distance(ref_words, hyp_words)
        exact = int(ref == hyp)

        w_count = len(source.split())
        len_bucket = "1-5" if w_count <= 5 else "6-15" if w_count <= 15 else "16+"

        row_stats = {
            "pairs": 1,
            "exact": exact,
            "characters": len(ref),
            "words": len(ref_words),
            "char_errors": ce,
            "word_errors": we,
        }
        buckets["all"].update(row_stats)
        buckets[len_bucket].update(row_stats)

        ref_h = ref.translate(HAMZA_TRANS)
        hyp_h = hyp.translate(HAMZA_TRANS)
        tax["hamza_char_errors"] += edit_distance(ref_h, hyp_h)

        ref_o = ref.translate(ORTHO_TRANS)
        hyp_o = hyp.translate(ORTHO_TRANS)
        tax["ortho_char_errors"] += edit_distance(ref_o, hyp_o)

        ref_latin_toks = {
            w.casefold() for w in WORD_SPLIT_RE.findall(ref) if LATIN_RE.search(w)
        }
        hyp_toks = WORD_SPLIT_RE.findall(hyp)
        tax["total_hyp_words"] += len(hyp_toks)
        for w in hyp_toks:
            if LATIN_RE.search(w) and w.casefold() not in ref_latin_toks:
                tax["latin_leftover_words"] += 1

        rn = _norm_digits(ref)
        hn = _norm_digits(hyp)
        if rn != hn:
            tax["digit_mismatch_sentences"] += 1

        if collect_examples and exact == 0 and len(sample_errors) < collect_examples:
            sample_errors.append(
                {
                    "ID": rid,
                    "Franco": source,
                    "Reference": ref,
                    "Prediction": hyp,
                    "char_errors": ce,
                }
            )

    summary = {}
    for k, v in buckets.items():
        summary[k] = {
            "pairs": v["pairs"],
            "CER": round(v["char_errors"] / max(1, v["characters"]), 6),
            "WER": round(v["word_errors"] / max(1, v["words"]), 6),
            "exact_match": round(v["exact"] / max(1, v["pairs"]), 6),
        }

    total_chars = max(1, buckets["all"]["characters"])
    total_hyp_words = max(1, tax["total_hyp_words"])
    summary["taxonomy"] = {
        "hamza_norm_CER": round(tax["hamza_char_errors"] / total_chars, 6),
        "orthography_norm_CER": round(tax["ortho_char_errors"] / total_chars, 6),
        "latin_leftover_words": tax["latin_leftover_words"],
        "latin_leftover_rate": round(tax["latin_leftover_words"] / total_hyp_words, 6),
        "digit_mismatch_sentences": tax["digit_mismatch_sentences"],
    }
    if collect_examples:
        summary["sample_errors"] = sample_errors
    return summary
