"""Upgraded Arabizi <-> Egyptian Arabic phonetic normalization and similarity helpers."""
import re
from functools import lru_cache

LATIN_RE = re.compile(r"[a-zA-Z]")
ARABIC_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A]")
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
WORD_RE = re.compile(
    r"[a-zA-Z0-9]+(?:['\u2019][a-zA-Z0-9]+)*|[\u0621-\u064A\u0671]+",
    re.UNICODE,
)
NUMBER_RE = re.compile(
    r"(?<![a-zA-Z])(?:\d+(?:[.,]\d+)?|[\u0660-\u0669]+(?:[.,][\u0660-\u0669]+)?)(?![a-zA-Z])"
)
REPEAT_RE = re.compile(r"(.)\1+")

DIGRAPH_MAP = {
    "7'": "X",
    "3'": "G",
    "5'": "X",
    "2'": "Q",
    "6'": "z",
    "9'": "d",
    "t'": "t",
    "s'": "s",
    "d'": "d",
    "kh": "X",
    "gh": "G",
    "sh": "S",
    "ch": "S",
    "th": "t",
    "dh": "d",
    "ph": "f",
    "ee": "y",
    "oo": "w",
    "ou": "w",
    "ii": "y",
}
DIGRAPHS_RE = re.compile(
    "|".join(re.escape(k) for k in sorted(DIGRAPH_MAP, key=len, reverse=True))
)

FR_MAP = str.maketrans(
    {
        "2": "Q",
        "3": "E",
        "4": "S",
        "5": "X",
        "6": "t",
        "7": "H",
        "8": "G",
        "9": "s",
        "q": "Q",
        "j": "g",
        "c": "k",
        "p": "b",
        "v": "f",
        "a": "",
        "e": "",
        "i": "",
        "o": "",
        "u": "",
        "'": "",
        "\u2019": "",
    }
)

AR_MAP = str.maketrans(
    {
        "ب": "b",
        "ت": "t",
        "ث": "t",
        "ج": "g",
        "ح": "H",
        "خ": "X",
        "د": "d",
        "ذ": "d",
        "ر": "r",
        "ز": "z",
        "س": "s",
        "ش": "S",
        "ص": "s",
        "ض": "d",
        "ط": "t",
        "ظ": "z",
        "ع": "E",
        "غ": "G",
        "ف": "f",
        "ق": "Q",
        "ك": "k",
        "ل": "l",
        "م": "m",
        "ن": "n",
        "ه": "h",
        "و": "w",
        "ي": "y",
        "ى": "y",
        "ة": "",
        "ء": "Q",
        "ؤ": "Q",
        "ئ": "Q",
        "أ": "",
        "إ": "",
        "آ": "",
        "ا": "",
        "ٱ": "",
        "پ": "b",
        "چ": "g",
        "ڤ": "f",
        "گ": "g",
    }
)

EASTERN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
SOFT_STRIP_TRANS = str.maketrans("", "", "yw~")


@lru_cache(maxsize=250000)
def sound_v2(word: str) -> str:
    """Map an Arabizi or Arabic word token to its phonetic consonant key."""
    w = DIACRITICS_RE.sub("", word.replace("\u2019", "'").casefold())
    if not w:
        return "~"
    if w.isdecimal():
        return "#" + w.translate(EASTERN_DIGITS)
    w = DIGRAPHS_RE.sub(lambda m: DIGRAPH_MAP[m[0]], w)
    w = w.translate(FR_MAP).translate(AR_MAP)
    return REPEAT_RE.sub(r"\1", w) or "~"


def soft_skeleton(text: str) -> str:
    """Return a vowel/glide-tolerant consonant skeleton for clause comparison."""
    parts = [sound_v2(w).translate(SOFT_STRIP_TRANS) for w in WORD_RE.findall(text)]
    joined = "".join(p for p in parts if p)
    return REPEAT_RE.sub(r"\1", joined)


def edit_distance(a: str, b: str) -> int:
    """Compute exact Levenshtein distance via Myers' bit-vector algorithm."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    # Strip common prefix and suffix before running bit-vector DP.
    start = 0
    limit = la if la < lb else lb
    while start < limit and a[start] == b[start]:
        start += 1
    while la > start and lb > start and a[la - 1] == b[lb - 1]:
        la -= 1
        lb -= 1
    if start or la != len(a) or lb != len(b):
        a = a[start:la]
        b = b[start:lb]
        la, lb = len(a), len(b)
    if not la:
        return lb
    if not lb:
        return la
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    masks: dict[str, int] = {}
    for i, ch in enumerate(a):
        masks[ch] = masks.get(ch, 0) | (1 << i)
    masks_get = masks.get
    pos = -1
    neg = 0
    score = la
    high = 1 << (la - 1)
    for ch in b:
        eq = masks_get(ch, 0)
        xv = eq | neg
        xh = (((eq & pos) + pos) ^ pos) | eq
        ph = neg | ~(xh | pos)
        mh = pos & xh
        score += bool(ph & high) - bool(mh & high)
        ph = (ph << 1) | 1
        pos = (mh << 1) | ~(xv | ph)
        neg = ph & xv
    return score


def skeleton_similarity(franco_text: str, arabic_text: str) -> float:
    """Normalized consonant-skeleton similarity in [0.0, 1.0]."""
    sf = soft_skeleton(franco_text)
    sa = soft_skeleton(arabic_text)
    if not sf or not sa:
        return 0.0
    return 1.0 - edit_distance(sf, sa) / max(len(sf), len(sa))


def _normalize_number(token: str) -> str:
    return token.translate(EASTERN_DIGITS).replace(",", "")


def numbers_compatible(franco_text: str, arabic_text: str) -> bool:
    """Reject pairs where standalone multi-digit numbers contradict each other."""
    f_nums = {
        _normalize_number(m)
        for m in NUMBER_RE.findall(franco_text)
        if len(re.sub(r"\D", "", m)) >= 2
    }
    a_nums = {
        _normalize_number(m)
        for m in NUMBER_RE.findall(arabic_text)
        if len(re.sub(r"\D", "", m)) >= 2
    }
    if not f_nums or not a_nums:
        return True
    overlap = len(f_nums & a_nums)
    union = len(f_nums | a_nums)
    if max(len(f_nums), len(a_nums)) <= 2:
        return f_nums == a_nums
    return (overlap / union) >= 0.5
