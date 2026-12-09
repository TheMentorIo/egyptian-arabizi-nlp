"""Shared protected-span detector, masker, and verified exact-copy restorer.

Used identically across training preparation, StatisticalLMTransliterator,
HybridTransliterator, demo/app.py, and predict_submission.py.
"""
from dataclasses import asdict, dataclass
import re

DETECTOR_VERSION = "protected_spans_v1"

# Ordered highest-precedence first. Matches are resolved greedily with longest/highest priority.
URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'\u200e\u200f]+",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(
    r"(?<![a-zA-Z0-9._%+-])[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?![a-zA-Z0-9-])",
)
DATE_RE = re.compile(
    r"(?<![a-zA-Z0-9\u0621-\u064A-])(?:\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})(?![a-zA-Z0-9\u0621-\u064A-])",
)
TIME_RE = re.compile(
    r"(?<![a-zA-Z0-9\u0621-\u064A])\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?(?![a-zA-Z0-9\u0621-\u064A])",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(
    r"(?<![a-zA-Z0-9\u0621-\u064A])(?<![a-zA-Z]['\u2019])"
    r"(?:(?:(?<=^)|(?<=[\s(\[{\"']))[+-])?"
    r"(?:\d+(?:[.,:/-]\d+)*%?|[\u0660-\u0669]+(?:[.,:/-][\u0660-\u0669]+)*%?)"
    r"(?![a-zA-Z0-9\u0621-\u064A])(?!['\u2019][a-zA-Z])",
)

SENTINEL_PRIMARY = ("⟦", "⟧")
SENTINEL_ALT = ("\uE000", "\uE001")
TRAILING_URL_PUNCT = set(".,;:!?؟،؛")
BRACKET_PAIRS = {")": "(", "]": "[", "}": "{", '"': '"', "'": "'"}


@dataclass(frozen=True)
class ProtectedSpan:
    span_id: int
    kind: str
    start: int
    end: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _trim_url_boundaries(raw: str, start: int, end: int) -> tuple[int, int]:
    """Trim trailing sentence punctuation and unmatched closing brackets from URLs."""
    cur = raw
    cur_end = end
    while cur:
        ch = cur[-1]
        if ch in TRAILING_URL_PUNCT:
            cur = cur[:-1]
            cur_end -= 1
        elif ch in BRACKET_PAIRS:
            opener = BRACKET_PAIRS[ch]
            if opener == ch:
                if cur.count(ch) % 2 == 1:
                    cur = cur[:-1]
                    cur_end -= 1
                else:
                    break
            elif cur.count(ch) > cur.count(opener):
                cur = cur[:-1]
                cur_end -= 1
            else:
                break
        else:
            break
    return start, cur_end


def detect_protected_spans(text: str) -> list[ProtectedSpan]:
    """Detect ordered non-overlapping protected spans with explicit precedence.

    Precedence: url > email > date > time > number.
    Alphanumeric Franco words (e.g., 3ayez, 7al2a, el7aya, w10) are excluded.
    Standalone ambiguous '72' is protected under the copy-when-uncertain policy.
    """
    if not text:
        return []

    raw_candidates: list[tuple[int, int, int, str, str]] = []
    specs = (
        (0, "url", URL_RE),
        (1, "email", EMAIL_RE),
        (2, "date", DATE_RE),
        (3, "time", TIME_RE),
        (4, "number", NUMBER_RE),
    )
    for prio, kind, pattern in specs:
        for m in pattern.finditer(text):
            s, e = m.start(), m.end()
            if kind == "url":
                s, e = _trim_url_boundaries(m.group(0), s, e)
                if e <= s:
                    continue
            tok = text[s:e]
            raw_candidates.append((s, prio, -(e - s), kind, tok))

    # Sort by start asc, precedence asc, longest match first.
    raw_candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    selected: list[ProtectedSpan] = []
    occupied_until = -1
    for s, _prio, neg_len, kind, tok in raw_candidates:
        e = s - neg_len
        if s < occupied_until:
            continue
        selected.append(
            ProtectedSpan(span_id=len(selected), kind=kind, start=s, end=e, text=tok)
        )
        occupied_until = e
    return selected


def mask_protected_spans(text: str) -> tuple[str, list[ProtectedSpan], tuple[str, str]]:
    """Replace protected spans with collision-free indexed placeholders."""
    spans = detect_protected_spans(text)
    if not spans:
        return text, [], SENTINEL_PRIMARY

    delim = (
        SENTINEL_PRIMARY
        if SENTINEL_PRIMARY[0] not in text and SENTINEL_PRIMARY[1] not in text
        else SENTINEL_ALT
    )
    pref, suff = delim
    out: list[str] = []
    pos = 0
    for sp in spans:
        out.append(text[pos : sp.start])
        out.append(f"{pref}{sp.span_id}{suff}")
        pos = sp.end
    out.append(text[pos:])
    return "".join(out), spans, delim


def restore_protected_spans(
    text: str,
    spans: list[ProtectedSpan],
    delim: tuple[str, str] = SENTINEL_PRIMARY,
) -> tuple[str, dict]:
    """Restore each protected span byte-for-byte and verify ordering/uniqueness invariants."""
    pref, suff = delim
    sentinel_re = re.compile(re.escape(pref) + r"(\d+)" + re.escape(suff))

    if not spans:
        leaked = len(sentinel_re.findall(text))
        return text, {
            "expected_count": 0,
            "restored_count": 0,
            "all_restored_once": leaked == 0,
            "order_preserved": True,
            "leaked_placeholders": leaked,
            "missing_ids": [],
            "duplicated_ids": [],
            "extra_ids": [],
        }

    expected_ids = [sp.span_id for sp in spans]
    seen_ids: list[int] = []
    counts: dict[int, int] = {}

    def _replace(m: re.Match) -> str:
        sid = int(m.group(1))
        seen_ids.append(sid)
        counts[sid] = counts.get(sid, 0) + 1
        if 0 <= sid < len(spans):
            return spans[sid].text
        return m.group(0)

    restored = sentinel_re.sub(_replace, text)
    missing = [sid for sid in expected_ids if counts.get(sid, 0) == 0]
    duplicated = [sid for sid in expected_ids if counts.get(sid, 0) > 1]
    extra = [sid for sid in counts if sid not in set(expected_ids)]
    leaked = len(sentinel_re.findall(restored))
    order_ok = seen_ids == expected_ids
    all_once = (not missing) and (not duplicated) and (not extra) and leaked == 0

    return restored, {
        "expected_count": len(spans),
        "restored_count": len(seen_ids),
        "all_restored_once": all_once,
        "order_preserved": order_ok,
        "leaked_placeholders": leaked,
        "missing_ids": missing,
        "duplicated_ids": duplicated,
        "extra_ids": extra,
    }
