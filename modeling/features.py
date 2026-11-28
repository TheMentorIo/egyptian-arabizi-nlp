"""Shared tokenization, phonetic word/character alignment, and feature extractors."""
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.phonetics import (
    ARABIC_RE,
    DIACRITICS_RE,
    LATIN_RE,
    SOFT_STRIP_TRANS,
    WORD_RE,
    edit_distance,
    sound_v2,
)

TOKENS_RE = re.compile(
    r"[a-zA-Z0-9]+(?:['\u2019][a-zA-Z0-9]+)*|[^\W_]+|[^\w\s]|_",
    re.UNICODE,
)
WORD_TOKEN_RE = re.compile(
    r"(?:[a-zA-Z0-9]+(?:['\u2019][a-zA-Z0-9]+)*|[^\W_]+)\Z",
    re.UNICODE,
)
ARABIZI_DIGIT_RE = re.compile(r"[23456789]")


def tokenize_with_spans(text: str) -> list[tuple[int, int, str, bool]]:
    """Return (start, end, token, is_word) preserving apostrophe digraphs and punctuation."""
    out = []
    for m in TOKENS_RE.finditer(text):
        tok = m.group()
        out.append((m.start(), m.end(), tok, bool(WORD_TOKEN_RE.fullmatch(tok))))
    return out


def _join_dedup(a: str, b: str) -> str:
    if a and b and a[-1] == b[0]:
        return a + b[1:]
    return a + b


def align_sentence_words(
    franco: str, arabic: str, track_ascii: bool = False
) -> tuple[list[tuple[str, str]], list[str]]:
    """Align Franco and Egyptian Arabic word tokens via soft-phonetic monotonic DP.

    Returns (transliteration_pairs, ascii_identity_words).
    """
    fw = [tok.casefold() for tok in WORD_RE.findall(franco)]
    aw = [DIACRITICS_RE.sub("", tok) for tok in WORD_RE.findall(arabic)]
    if not fw or not aw:
        return [], []

    m, n = len(fw), len(aw)
    if m > 120 or n > 120:
        return [], []

    fs = [sound_v2(w) for w in fw]
    as_ = [sound_v2(w) for w in aw]
    fsoft = [s.translate(SOFT_STRIP_TRANS) for s in fs]
    asoft = [s.translate(SOFT_STRIP_TRANS) for s in as_]

    # Fast linear O(m+n) path when the whole sentence aligns monotonically 1:1 / 2:1 / 1:2.
    fast_pairs: list[tuple[str, str]] = []
    fast_ascii: list[str] = []
    i = j = 0
    fast_ok = True
    while i < m and j < n:
        if fs[i] == as_[j] or (fsoft[i] and fsoft[i] == asoft[j]):
            fp, ap = fw[i], aw[j]
            if LATIN_RE.search(fp) and ARABIC_RE.search(ap):
                fast_pairs.append((fp, ap))
            elif (
                track_ascii
                and fp == ap.casefold()
                and LATIN_RE.search(fp)
                and not ARABIZI_DIGIT_RE.search(fp)
            ):
                fast_ascii.append(fp)
            i += 1
            j += 1
        elif i + 1 < m and (
            _join_dedup(fs[i], fs[i + 1]) == as_[j]
            or (fsoft[i] and _join_dedup(fsoft[i], fsoft[i + 1]) == asoft[j])
        ):
            fp = fw[i] + " " + fw[i + 1]
            ap = aw[j]
            if LATIN_RE.search(fp) and ARABIC_RE.search(ap):
                fast_pairs.append((fp, ap))
            i += 2
            j += 1
        elif j + 1 < n and (
            fs[i] == _join_dedup(as_[j], as_[j + 1])
            or (fsoft[i] and fsoft[i] == _join_dedup(asoft[j], asoft[j + 1]))
        ):
            fp = fw[i]
            ap = aw[j] + " " + aw[j + 1]
            if LATIN_RE.search(fp) and ARABIC_RE.search(ap):
                fast_pairs.append((fp, ap))
            i += 1
            j += 2
        else:
            fast_ok = False
            break
    if fast_ok and i == m and j == n:
        return fast_pairs, fast_ascii

    # Precompute 2-word phonetic joins in O(m + n) before banded DP.
    f2_s = [""] + [_join_dedup(fs[k - 1], fs[k]) for k in range(1, m)]
    f2_soft = [""] + [_join_dedup(fsoft[k - 1], fsoft[k]) for k in range(1, m)]
    a2_s = [""] + [_join_dedup(as_[k - 1], as_[k]) for k in range(1, n)]
    a2_soft = [""] + [_join_dedup(asoft[k - 1], asoft[k]) for k in range(1, n)]
    fw_cf = fw
    aw_cf = [w.casefold() for w in aw]

    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (n + 1) for _ in range(m + 1)]

    skip_pen = -0.35
    for i in range(1, m + 1):
        dp[i][0] = dp[i - 1][0] + skip_pen
        back[i][0] = (i - 1, 0)
    for j in range(1, n + 1):
        dp[0][j] = dp[0][j - 1] + skip_pen
        back[0][j] = (0, j - 1)

    band = max(4, int(0.18 * max(m, n)))
    ratio_nm = n / max(1, m)

    for i in range(1, m + 1):
        fi_raw = fw_cf[i - 1]
        fi = fs[i - 1]
        fis = fsoft[i - 1]
        len_fis = len(fis)
        j_center = int(i * ratio_nm)
        j_lo = max(1, j_center - band)
        j_hi = min(n, j_center + band)

        for j in range(1, n + 1):
            best_val = dp[i - 1][j] + skip_pen
            best_prev = (i - 1, j)

            v_ins = dp[i][j - 1] + skip_pen
            if v_ins > best_val:
                best_val = v_ins
                best_prev = (i, j - 1)

            if j_lo <= j <= j_hi:
                aj = as_[j - 1]
                ajs = asoft[j - 1]

                if fi_raw == aw_cf[j - 1] or fi == aj:
                    s11 = 2.0
                elif fis and fis == ajs:
                    s11 = 1.85
                elif (
                    len_fis >= 3
                    and len(ajs) >= 3
                    and abs(len_fis - len(ajs)) <= 1
                    and (fis[0] == ajs[0] or fis[-1] == ajs[-1])
                    and edit_distance(fis, ajs) <= 1
                ):
                    s11 = 1.1
                else:
                    s11 = -1.5

                cand11 = dp[i - 1][j - 1] + s11
                if cand11 > best_val:
                    best_val = cand11
                    best_prev = (i - 1, j - 1)

                if i >= 2:
                    f2s_i = f2_s[i - 1]
                    f2soft_i = f2_soft[i - 1]
                    if f2s_i == aj or (f2soft_i and f2soft_i == ajs):
                        s21 = 2.45 if f2s_i == aj else 2.25
                        cand21 = dp[i - 2][j - 1] + s21
                        if cand21 > best_val:
                            best_val = cand21
                            best_prev = (i - 2, j - 1)

                if j >= 2:
                    a2s_j = a2_s[j - 1]
                    a2soft_j = a2_soft[j - 1]
                    if fi == a2s_j or (fis and fis == a2soft_j):
                        s12 = 2.3 if fi == a2s_j else 2.1
                        cand12 = dp[i - 1][j - 2] + s12
                        if cand12 > best_val:
                            best_val = cand12
                            best_prev = (i - 1, j - 2)

            dp[i][j] = best_val
            back[i][j] = best_prev

    pairs: list[tuple[str, str]] = []
    ascii_kept: list[str] = []
    i, j = m, n
    while i > 0 or j > 0:
        prev = back[i][j]
        if prev is None:
            break
        pi, pj = prev
        if pi < i and pj < j:
            fp = " ".join(fw[pi:i])
            ap = " ".join(aw[pj:j])
            if LATIN_RE.search(fp) and ARABIC_RE.search(ap):
                pairs.append((fp, ap))
            elif (
                track_ascii
                and i - pi == 1
                and j - pj == 1
                and fp == ap.casefold()
                and LATIN_RE.search(fp)
                and not ARABIZI_DIGIT_RE.search(fp)
            ):
                ascii_kept.append(fp)
        i, j = pi, pj
    pairs.reverse()
    ascii_kept.reverse()
    return pairs, ascii_kept


def letters_v2(word: str, target: str) -> list[str]:
    """Assign each Franco character an Arabic substring by monotonic DP."""
    n = len(target)
    prev = {0: 0}
    back = []
    for i, ch in enumerate(word):
        cur: dict[int, int] = {}
        parents: dict[int, int] = {}
        s_ch = sound_v2(ch)
        for start, cost in prev.items():
            for end in range(start, min(start + 3, n) + 1):
                piece = target[start:end]
                if n - end > 3 * (len(word) - i - 1):
                    continue
                if piece and s_ch == sound_v2(piece):
                    step = 0
                elif not piece and ch in "aeiou'":
                    step = 1
                elif not piece:
                    step = 3
                else:
                    step = 2
                total = cost + step + max(0, len(piece) - 1)
                if end not in cur or total < cur[end]:
                    cur[end] = total
                    parents[end] = start
        prev = cur
        back.append(parents)
    if n not in prev:
        return []
    pieces = []
    for parents in reversed(back):
        start = parents[n]
        pieces.append(target[start:n])
        n = start
    return pieces[::-1]


def extract_char_ngram_features(word: str, i: int) -> tuple[str, ...]:
    """Return hierarchical 5->4->3->2->1 character n-gram context keys for index i."""
    padded = "^^" + word + "$$"
    idx = i + 2
    return (
        "5:" + padded[idx - 2 : idx + 3],
        "4L:" + padded[idx - 2 : idx + 2],
        "4R:" + padded[idx - 1 : idx + 3],
        "3C:" + padded[idx - 1 : idx + 2],
        "3L:" + padded[idx - 2 : idx + 1],
        "3R:" + padded[idx : idx + 3],
        "2L:" + padded[idx - 1 : idx + 1],
        "2R:" + padded[idx : idx + 2],
        "1:" + padded[idx],
    )


def align_sentence_indexed(
    franco: str, arabic: str
) -> tuple[list[str], list[tuple[int, int, str, str]]]:
    """Align Franco and Arabic words and return (franco_words, [(start_i, end_i, fp, ap)])."""
    fw = [tok.casefold() for tok in WORD_RE.findall(franco)]
    aw = [DIACRITICS_RE.sub("", tok) for tok in WORD_RE.findall(arabic)]
    if not fw or not aw or len(fw) > 120 or len(aw) > 120:
        return fw, []

    m, n = len(fw), len(aw)
    fs = [sound_v2(w) for w in fw]
    as_ = [sound_v2(w) for w in aw]
    fsoft = [s.translate(SOFT_STRIP_TRANS) for s in fs]
    asoft = [s.translate(SOFT_STRIP_TRANS) for s in as_]

    fast_out: list[tuple[int, int, str, str]] = []
    i = j = 0
    fast_ok = True
    while i < m and j < n:
        if fs[i] == as_[j] or (fsoft[i] and fsoft[i] == asoft[j]):
            fp, ap = fw[i], aw[j]
            if LATIN_RE.search(fp) and ARABIC_RE.search(ap):
                fast_out.append((i, i + 1, fp, ap))
            i += 1
            j += 1
        elif i + 1 < m and (
            _join_dedup(fs[i], fs[i + 1]) == as_[j]
            or (fsoft[i] and _join_dedup(fsoft[i], fsoft[i + 1]) == asoft[j])
        ):
            fp = fw[i] + " " + fw[i + 1]
            ap = aw[j]
            if LATIN_RE.search(fp) and ARABIC_RE.search(ap):
                fast_out.append((i, i + 2, fp, ap))
            i += 2
            j += 1
        elif j + 1 < n and (
            fs[i] == _join_dedup(as_[j], as_[j + 1])
            or (fsoft[i] and fsoft[i] == _join_dedup(asoft[j], asoft[j + 1]))
        ):
            fp = fw[i]
            ap = aw[j] + " " + aw[j + 1]
            if LATIN_RE.search(fp) and ARABIC_RE.search(ap):
                fast_out.append((i, i + 1, fp, ap))
            i += 1
            j += 2
        else:
            fast_ok = False
            break
    if fast_ok and i == m and j == n:
        return fw, fast_out

    f2_s = [""] + [_join_dedup(fs[k - 1], fs[k]) for k in range(1, m)]
    f2_soft = [""] + [_join_dedup(fsoft[k - 1], fsoft[k]) for k in range(1, m)]
    a2_s = [""] + [_join_dedup(as_[k - 1], as_[k]) for k in range(1, n)]
    a2_soft = [""] + [_join_dedup(asoft[k - 1], asoft[k]) for k in range(1, n)]
    aw_cf = [w.casefold() for w in aw]

    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (n + 1) for _ in range(m + 1)]
    skip_pen = -0.35
    for i in range(1, m + 1):
        dp[i][0] = dp[i - 1][0] + skip_pen
        back[i][0] = (i - 1, 0)
    for j in range(1, n + 1):
        dp[0][j] = dp[0][j - 1] + skip_pen
        back[0][j] = (0, j - 1)

    band = max(4, int(0.18 * max(m, n)))
    ratio_nm = n / max(1, m)
    for i in range(1, m + 1):
        fi_raw = fw[i - 1]
        fi = fs[i - 1]
        fis = fsoft[i - 1]
        len_fis = len(fis)
        j_center = int(i * ratio_nm)
        j_lo = max(1, j_center - band)
        j_hi = min(n, j_center + band)
        for j in range(1, n + 1):
            best_val = dp[i - 1][j] + skip_pen
            best_prev = (i - 1, j)
            v_ins = dp[i][j - 1] + skip_pen
            if v_ins > best_val:
                best_val = v_ins
                best_prev = (i, j - 1)
            if j_lo <= j <= j_hi:
                aj = as_[j - 1]
                ajs = asoft[j - 1]
                if fi_raw == aw_cf[j - 1] or fi == aj:
                    s11 = 2.0
                elif fis and fis == ajs:
                    s11 = 1.85
                elif (
                    len_fis >= 3
                    and len(ajs) >= 3
                    and abs(len_fis - len(ajs)) <= 1
                    and (fis[0] == ajs[0] or fis[-1] == ajs[-1])
                    and edit_distance(fis, ajs) <= 1
                ):
                    s11 = 1.1
                else:
                    s11 = -1.5
                cand11 = dp[i - 1][j - 1] + s11
                if cand11 > best_val:
                    best_val = cand11
                    best_prev = (i - 1, j - 1)
                if i >= 2 and (f2_s[i - 1] == aj or (f2_soft[i - 1] and f2_soft[i - 1] == ajs)):
                    s21 = 2.45 if f2_s[i - 1] == aj else 2.25
                    cand21 = dp[i - 2][j - 1] + s21
                    if cand21 > best_val:
                        best_val = cand21
                        best_prev = (i - 2, j - 1)
                if j >= 2 and (fi == a2_s[j - 1] or (fis and fis == a2_soft[j - 1])):
                    s12 = 2.3 if fi == a2_s[j - 1] else 2.1
                    cand12 = dp[i - 1][j - 2] + s12
                    if cand12 > best_val:
                        best_val = cand12
                        best_prev = (i - 1, j - 2)
            dp[i][j] = best_val
            back[i][j] = best_prev

    out: list[tuple[int, int, str, str]] = []
    i, j = m, n
    while i > 0 or j > 0:
        prev = back[i][j]
        if prev is None:
            break
        pi, pj = prev
        if pi < i and pj < j:
            fp = " ".join(fw[pi:i])
            ap = " ".join(aw[pj:j])
            if LATIN_RE.search(fp) and ARABIC_RE.search(ap):
                out.append((pi, i, fp, ap))
        i, j = pi, pj
    out.reverse()
    return fw, out


def build_context_window(
    words: list[str],
    idx: int,
    left_chars: int = 12,
    right_chars: int = 12,
    end_idx: int | None = None,
) -> str:
    """Format target word/phrase with bounded left/right neighboring word context."""
    stop = idx + 1 if end_idx is None else end_idx
    left_str = " ".join(words[max(0, idx - 3) : idx])
    if len(left_str) > left_chars:
        left_str = left_str[-left_chars:]
    right_str = " ".join(words[stop : stop + 3])
    if len(right_str) > right_chars:
        right_str = right_str[:right_chars]
    target = " ".join(words[idx:stop])
    if left_str and right_str:
        return f"{left_str} <W> {target} </W> {right_str}"
    if left_str:
        return f"{left_str} <W> {target} </W>"
    if right_str:
        return f"<W> {target} </W> {right_str}"
    return f"<W> {target} </W>"


class CharVocab:
    """Character vocabulary for neural sequence models (built strictly on train split)."""

    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"
    UNK = "<unk>"
    W_OPEN = "<w>"
    W_CLOSE = "</w>"
    SPECIALS = (PAD, BOS, EOS, UNK, W_OPEN, W_CLOSE)

    def __init__(self, tokens: list[str] | None = None):
        self.itos: list[str] = list(self.SPECIALS)
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}
        if tokens:
            for tok in tokens:
                self.add(tok)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def bos_id(self) -> int:
        return 1

    @property
    def eos_id(self) -> int:
        return 2

    @property
    def unk_id(self) -> int:
        return 3

    @property
    def w_open_id(self) -> int:
        return 4

    @property
    def w_close_id(self) -> int:
        return 5

    def add(self, tok: str) -> int:
        if tok not in self.stoi:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)
        return self.stoi[tok]

    def encode_text(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.bos_id] if add_bos else []
        # Recognize <W> and </W> markers cleanly when encoding context windows.
        i = 0
        n = len(text)
        while i < n:
            if text.startswith("<W>", i):
                ids.append(self.w_open_id)
                i += 3
            elif text.startswith("</W>", i):
                ids.append(self.w_close_id)
                i += 4
            else:
                ids.append(self.stoi.get(text[i], self.unk_id))
                i += 1
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode_ids(self, ids: list[int]) -> str:
        out = []
        skip = {self.pad_id, self.bos_id, self.eos_id, self.w_open_id, self.w_close_id}
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in skip:
                continue
            if 0 <= idx < len(self.itos):
                tok = self.itos[idx]
                if tok != self.UNK:
                    out.append(tok)
        return "".join(out)

    def __len__(self) -> int:
        return len(self.itos)

    def state_dict(self) -> list[str]:
        return list(self.itos)

    @classmethod
    def from_state_dict(cls, itos: list[str]) -> "CharVocab":
        obj = cls()
        obj.itos = list(itos)
        obj.stoi = {tok: i for i, tok in enumerate(obj.itos)}
        return obj
