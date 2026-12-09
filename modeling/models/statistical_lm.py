"""Resumable full-corpus Statistical Contextual Viterbi/Beam Transliterator (Model 1)."""
import argparse
import csv
import gzip
import json
import math
import multiprocessing
import pickle
import sys
import time
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.phonetics import ARABIC_RE, DIACRITICS_RE, LATIN_RE, WORD_RE
from modeling.features import (
    FRANCO_PROCLITICS,
    PROCLITIC_AR_PREFIXES,
    align_sentence_words,
    clean_arabic_clitics_and_hyphens,
    extract_char_ngram_features,
    letters_v2,
    normalize_mixed_and_digit_tokens,
    tokenize_with_spans,
)
from modeling.metrics import evaluate_predictions

csv.field_size_limit(2**31 - 1)


def _count_batch(rows: list[tuple[str, str]]):
    pair_counts = Counter()
    ascii_counts = Counter()
    ar_uni = Counter()
    ar_bi = Counter()
    ar_tri = Counter()

    for franco, arabic in rows:
        pairs, ascii_kept = align_sentence_words(franco, arabic, track_ascii=True)
        for fp, ap in pairs:
            pair_counts[(fp, ap)] += 1
        for ak in ascii_kept:
            ascii_counts[ak] += 1

        aw = [
            DIACRITICS_RE.sub("", tok)
            for tok in WORD_RE.findall(arabic)
            if ARABIC_RE.search(tok)
        ]
        if aw:
            seq = ["<s>", "<s>"] + aw + ["</s>"]
            for i in range(2, len(seq)):
                w2, w1, w0 = seq[i - 2], seq[i - 1], seq[i]
                if w0 != "</s>":
                    ar_uni[w0] += 1
                ar_bi[(w1, w0)] += 1
                ar_tri[(w2, w1, w0)] += 1

    return pair_counts, ascii_counts, ar_uni, ar_bi, ar_tri


def _prune_counter(counter: Counter, min_count: int) -> Counter:
    return Counter({k: v for k, v in counter.items() if v >= min_count})


def _iter_clean_train_rows(
    train_path: Path, min_sim: float = 0.75, limit: int | None = None, max_tier: int = 1
):
    count = 0
    with train_path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if not header:
            return
        idx_f = header.index("Franco")
        idx_a = header.index("Egyptian")
        idx_tier = header.index("tier") if "tier" in header else None
        idx_sim = header.index("sim") if "sim" in header else None
        for row in reader:
            if len(row) <= max(idx_f, idx_a):
                continue
            if idx_tier is not None and not 1 <= int(row[idx_tier]) <= max_tier:
                continue
            if idx_sim is not None and float(row[idx_sim]) < min_sim:
                continue
            yield row[idx_f], row[idx_a]
            count += 1
            if limit is not None and count >= limit:
                break


LATIN_TO_AR_FALLBACK = {
    "a": "ا", "b": "ب", "c": "ك", "d": "د", "e": "ي", "f": "ف", "g": "ج",
    "h": "ه", "i": "ي", "j": "ج", "k": "ك", "l": "ل", "m": "م", "n": "ن",
    "o": "و", "p": "ب", "q": "ق", "r": "ر", "s": "س", "t": "ت", "u": "و",
    "v": "ف", "w": "و", "x": "كس", "y": "ي", "z": "ز",
}


class StatisticalLMTransliterator:
    """Contextual word/clitic + 1-5gram char + 3-gram Arabic LM Viterbi decoder."""

    def __init__(
        self,
        lexicon: dict[str, list[tuple[str, float]]],
        ascii_keep: set[str],
        char_table: dict[str, list[tuple[str, float]]],
        unigrams: dict[str, float],
        bigrams: dict[tuple[str, str], float],
        trigrams: dict[tuple[str, str, str], float],
        unk_logp: float,
        lambda_lm: float = 0.20,
        lambda_merge: float = 0.0,
        ascii_ratio: dict[str, float] | None = None,
    ):
        self.lexicon = lexicon
        self.ascii_keep = ascii_keep
        self.char_table = char_table
        self.unigrams = unigrams
        self.bigrams = bigrams
        self.trigrams = trigrams
        self.unk_logp = unk_logp
        self.lambda_lm = lambda_lm
        self.lambda_merge = lambda_merge
        self.ascii_ratio = ascii_ratio or {}
        self._char_cache: dict[str, list[tuple[str, float]]] = {}

    def lm_logp(self, w_prev2: str, w_prev1: str, w_cur: str) -> float:
        tri = self.trigrams.get((w_prev2, w_prev1, w_cur))
        if tri is not None:
            return tri
        bi = self.bigrams.get((w_prev1, w_cur))
        if bi is not None:
            return -0.91629 + bi  # log(0.4) + bi
        uni = self.unigrams.get(w_cur)
        if uni is not None:
            return -1.83258 + uni  # 2*log(0.4) + uni
        return self.unk_logp

    def char_candidates(self, word: str, top_k: int = 2) -> list[tuple[str, float]]:
        cached = self._char_cache.get(word)
        if cached is not None:
            return cached[:top_k]
        if not LATIN_RE.search(word):
            res = [(word, 0.0)]
            self._char_cache[word] = res
            return res

        chosen: list[str] = []
        second_best: tuple[int, str, float] | None = None
        for i, ch in enumerate(word):
            opts = None
            for key in extract_char_ngram_features(word, i):
                opts = self.char_table.get(key)
                if opts:
                    break
            if opts:
                chosen.append(opts[0][0])
                if len(opts) > 1:
                    gap = opts[0][1] - opts[1][1]
                    if second_best is None or gap < second_best[0]:
                        second_best = (gap, i, opts[1][0])
            else:
                chosen.append(LATIN_TO_AR_FALLBACK.get(ch.lower(), ""))

        best_str = "".join(chosen) or word
        res = [(best_str, -0.2)]
        if second_best is not None and top_k > 1:
            _, idx, alt_piece = second_best
            alt_list = list(chosen)
            alt_list[idx] = alt_piece
            alt_str = "".join(alt_list)
            if alt_str and alt_str != best_str:
                res.append((alt_str, -1.4))
        if len(self._char_cache) < 200000:
            self._char_cache[word] = res
        return res[:top_k]

    def _word_candidates(self, word: str) -> list[tuple[str, float]]:
        if not LATIN_RE.search(word):
            return [(word, 0.0)]
        cands = self.lexicon.get(word)
        if cands:
            return list(cands)
        return list(self.char_candidates(word, top_k=2))

    @staticmethod
    def _map_punct(tok: str, prev_tok: str | None, next_tok: str | None, sep_prev: str, sep_next: str) -> str:
        if tok == ",":
            prev_digit = bool(prev_tok and prev_tok[-1:].isdigit() and sep_prev == "")
            next_digit = bool(next_tok and next_tok[:1].isdigit() and sep_next == "")
            return "," if (prev_digit or next_digit) else "،"
        return {"?": "؟", ";": "؛"}.get(tok, tok)

    def predict(
        self,
        text: str,
        mode: str = "viterbi_lm",
        beam_width: int = 8,
        use_protected_spans: bool = False,
    ) -> str:
        protected_info = None
        if use_protected_spans:
            from modeling.protected_spans import mask_protected_spans, restore_protected_spans

            text, p_spans, p_delim = mask_protected_spans(text)
            if p_spans:
                protected_info = (p_spans, p_delim, restore_protected_spans)
        text = normalize_mixed_and_digit_tokens(text)
        spans = tokenize_with_spans(text)
        if not spans:
            if protected_info is not None:
                return protected_info[2](text, protected_info[0], protected_info[1])[0]
            return text

        # Separate word positions vs full span list so formatting/punctuation stays intact.
        word_indices = [idx for idx, (_, _, _, is_w) in enumerate(spans) if is_w]
        if not word_indices:
            out = []
            end = 0
            for idx, (s, e, tok, _) in enumerate(spans):
                out.append(text[end:s])
                out.append(self._map_punct(tok, None, None, "", ""))
                end = e
            out.append(text[end:])
            res = "".join(out)
            return protected_info[2](res, protected_info[0], protected_info[1])[0] if protected_info is not None else res

        if mode in ("word_unigram", "char_ngram"):
            res = self._predict_greedy(text, spans, mode)
            return protected_info[2](res, protected_info[0], protected_info[1])[0] if protected_info is not None else res

        # Build word-level lattice with exact span pointers for reconstruction.
        n_words = len(word_indices)
        words = [spans[idx][2].casefold() for idx in word_indices]

        # Check which adjacent word pairs can merge (proclitic + whitespace or single hyphen '-').
        can_merge = [False] * max(0, n_words - 1)
        is_hyphen_merge = [False] * max(0, n_words - 1)
        for k in range(n_words - 1):
            if words[k] not in FRANCO_PROCLITICS:
                continue
            sp_a = word_indices[k]
            sp_b = word_indices[k + 1]
            if sp_b == sp_a + 1:
                if text[spans[sp_a][1] : spans[sp_b][0]].isspace():
                    can_merge[k] = True
            elif sp_b == sp_a + 2 and spans[sp_a + 1][2] == "-":
                if (
                    text[spans[sp_a][1] : spans[sp_a + 1][0]] == ""
                    and text[spans[sp_a + 1][1] : spans[sp_b][0]] == ""
                ):
                    can_merge[k] = True
                    is_hyphen_merge[k] = True

        # Check sentence breaks between consecutive words.
        breaks_after = [False] * n_words
        for k in range(n_words - 1):
            between = text[spans[word_indices[k]][1] : spans[word_indices[k + 1]][0]]
            if any(ch in between for ch in ".!?؟\n\r"):
                breaks_after[k] = True

        states: list[list[tuple[float, str, str, int, int, str]]] = [[] for _ in range(n_words + 1)]
        states[0].append((0.0, "<s>", "<s>", -1, -1, ""))

        for k in range(n_words):
            cur_beam = states[k]
            if not cur_beam:
                continue
            cur_beam.sort(key=lambda x: x[0], reverse=True)
            cur_beam = cur_beam[:beam_width]
            states[k] = cur_beam

            orig_tok = spans[word_indices[k]][2]
            cands_1 = (
                [(orig_tok, 0.0)]
                if not LATIN_RE.search(words[k])
                else self._word_candidates(words[k])
            )
            if k < n_words - 1 and is_hyphen_merge[k] and LATIN_RE.search(words[k]):
                bound_pref = PROCLITIC_AR_PREFIXES[words[k]][0]
                filtered = [(ar_w, lp) for ar_w, lp in cands_1 if not (words[k] in ("l", "le", "li", "lel", "ll") and ar_w == "إلى")]
                if not any(ar_w == bound_pref for ar_w, _ in filtered):
                    filtered.append((bound_pref, -0.1))
                cands_1 = filtered or [(bound_pref, -0.1)]
            for s_idx, (sc, h2, h1, _, _, _) in enumerate(cur_beam):
                for ar_w, lex_lp in cands_1:
                    lm_lp = self.lm_logp(h2, h1, ar_w)
                    new_sc = sc + lex_lp + self.lambda_lm * lm_lp
                    nh2, nh1 = ("<s>", "<s>") if breaks_after[k] else (h1, ar_w)
                    states[k + 1].append((new_sc, nh2, nh1, k, s_idx, ar_w))

                if k + 1 < n_words and can_merge[k]:
                    two = words[k] + " " + words[k + 1]
                    cands_2 = self.lexicon.get(two)
                    if cands_2:
                        hyph_bonus = 1.8 if is_hyphen_merge[k] else 0.0
                        for ar_w, lex_lp in cands_2[:4]:
                            lm_lp = self.lm_logp(h2, h1, ar_w)
                            # Length-normalize 2:1 merge so it does not dodge an LM step.
                            new_sc = (
                                sc
                                + lex_lp
                                + 2.0 * self.lambda_lm * lm_lp
                                + self.lambda_merge
                                + hyph_bonus
                            )
                            nh2, nh1 = ("<s>", "<s>") if breaks_after[k + 1] else (h1, ar_w)
                            states[k + 2].append((new_sc, nh2, nh1, k, s_idx, ar_w))

        best_end_idx = max(range(len(states[n_words])), key=lambda idx: states[n_words][idx][0])
        chosen_segments: list[tuple[int, int, str]] = []
        pos = n_words
        s_idx = best_end_idx
        while pos > 0:
            _, _, _, prev_k, prev_s_idx, emitted = states[pos][s_idx]
            chosen_segments.append((prev_k, pos, emitted))
            pos = prev_k
            s_idx = prev_s_idx
        chosen_segments.reverse()

        # Reconstruct output preserving original non-word spans and punctuation mapping.
        word_span_lookup = {sp_i: w_k for w_k, sp_i in enumerate(word_indices)}
        seg_by_start = {start_k: (end_k, emitted) for start_k, end_k, emitted in chosen_segments}

        out_parts: list[str] = []
        end_char = 0
        sp_i = 0
        while sp_i < len(spans):
            s, e, tok, is_w = spans[sp_i]
            out_parts.append(text[end_char:s])
            if is_w:
                w_k = word_span_lookup[sp_i]
                end_k, emitted = seg_by_start[w_k]
                out_parts.append(emitted)
                last_sp_i = word_indices[end_k - 1]
                end_char = spans[last_sp_i][1]
                sp_i = last_sp_i + 1
            else:
                prev_tok = spans[sp_i - 1][2] if sp_i > 0 else None
                next_tok = spans[sp_i + 1][2] if sp_i + 1 < len(spans) else None
                sep_prev = text[spans[sp_i - 1][1] : s] if sp_i > 0 else ""
                sep_next = text[e : spans[sp_i + 1][0]] if sp_i + 1 < len(spans) else ""
                out_parts.append(self._map_punct(tok, prev_tok, next_tok, sep_prev, sep_next))
                end_char = e
                sp_i += 1
        out_parts.append(text[end_char:])
        res = clean_arabic_clitics_and_hyphens("".join(out_parts))
        if protected_info is not None:
            return protected_info[2](res, protected_info[0], protected_info[1])[0]
        return res

    def _predict_greedy(self, text: str, spans: list[tuple[int, int, str, bool]], mode: str) -> str:
        out_parts: list[str] = []
        end_char = 0
        i = 0
        n = len(spans)
        while i < n:
            s, e, tok, is_w = spans[i]
            out_parts.append(text[end_char:s])
            if is_w:
                w = tok.casefold()
                if mode == "word_unigram":
                    if i + 1 < n and spans[i + 1][3] and text[e : spans[i + 1][0]].isspace():
                        two = w + " " + spans[i + 1][2].casefold()
                        if two in self.lexicon:
                            out_parts.append(self.lexicon[two][0][0])
                            end_char = spans[i + 1][1]
                            i += 2
                            continue
                    if (
                        i + 2 < n
                        and spans[i + 1][2] == "-"
                        and spans[i + 2][3]
                        and text[e : spans[i + 1][0]] == ""
                        and text[spans[i + 1][1] : spans[i + 2][0]] == ""
                    ):
                        two = w + " " + spans[i + 2][2].casefold()
                        if two in self.lexicon:
                            out_parts.append(self.lexicon[two][0][0])
                            end_char = spans[i + 2][1]
                            i += 3
                            continue
                    if w in self.lexicon:
                        out_parts.append(self.lexicon[w][0][0])
                    else:
                        out_parts.append(tok)
                else:
                    # char_ngram mode: pure 1-5 gram character transduction
                    out_parts.append(self.char_candidates(w, top_k=1)[0][0] if LATIN_RE.search(w) else tok)
                end_char = e
            else:
                prev_tok = spans[i - 1][2] if i > 0 else None
                next_tok = spans[i + 1][2] if i + 1 < n else None
                sep_prev = text[spans[i - 1][1] : s] if i > 0 else ""
                sep_next = text[e : spans[i + 1][0]] if i + 1 < n else ""
                out_parts.append(self._map_punct(tok, prev_tok, next_tok, sep_prev, sep_next))
                end_char = e
            i += 1
        out_parts.append(text[end_char:])
        return "".join(out_parts)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "lexicon": self.lexicon,
            "ascii_keep": self.ascii_keep,
            "char_table": self.char_table,
            "unigrams": self.unigrams,
            "bigrams": self.bigrams,
            "trigrams": self.trigrams,
            "unk_logp": self.unk_logp,
            "lambda_lm": self.lambda_lm,
            "lambda_merge": self.lambda_merge,
            "ascii_ratio": self.ascii_ratio,
        }
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "StatisticalLMTransliterator":
        with gzip.open(path, "rb") as f:
            payload = pickle.load(f)
        return cls(**payload)


def train_statistical_lm(
    train_path: Path,
    output_path: Path,
    work_dir: Path,
    tune_path: Path | None = None,
    workers: int = 4,
    chunk_size: int = 500000,
    resume: bool = True,
    min_sim: float = 0.75,
    limit: int | None = None,
    max_tier: int = 1,
) -> StatisticalLMTransliterator:
    """Train resumable full-corpus StatisticalLMTransliterator."""
    started = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        for p in work_dir.glob("chunk_*"):
            p.unlink()

    import gc

    stream = _iter_clean_train_rows(train_path, min_sim=min_sim, limit=limit, max_tier=max_tier)
    ctx = multiprocessing.get_context("fork")
    pool = ctx.Pool(workers) if workers > 1 else None
    chunk_idx = 0
    total_rows = 0

    try:
        while True:
            done_marker = work_dir / f"chunk_{chunk_idx:03d}.done"
            shard_path = work_dir / f"chunk_{chunk_idx:03d}.pkl"
            rows = list(islice(stream, chunk_size))
            if not rows:
                break
            total_rows += len(rows)
            if resume and done_marker.exists() and shard_path.exists():
                print(f"stat_lm chunk {chunk_idx:03d}: resumed (skipped {len(rows):,} rows)", flush=True)
                chunk_idx += 1
                continue

            batch_size = max(1, (len(rows) + workers * 4 - 1) // (workers * 4))
            batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
            if pool is not None and len(batches) > 1:
                parts = pool.map(_count_batch, batches)
            else:
                parts = [_count_batch(b) for b in batches]

            c_pairs = Counter()
            c_ascii = Counter()
            c_uni = Counter()
            c_bi = Counter()
            c_tri = Counter()
            for p_c, a_c, u_c, b_c, t_c in parts:
                c_pairs.update(p_c)
                c_ascii.update(a_c)
                c_uni.update(u_c)
                c_bi.update(b_c)
                c_tri.update(t_c)

            # Prune extreme singletons only when a single chunk exceeds huge size
            if len(c_tri) > 2500000:
                c_tri = _prune_counter(c_tri, 2)

            tmp_shard = work_dir / f"chunk_{chunk_idx:03d}.pkl.tmp"
            with tmp_shard.open("wb") as sf:
                pickle.dump(
                    (c_pairs, c_ascii, c_uni, c_bi, c_tri),
                    sf,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            tmp_shard.replace(shard_path)
            done_marker.write_text("ok\n", encoding="utf-8")
            print(
                f"stat_lm chunk {chunk_idx:03d}: counted {total_rows:,} rows "
                f"(pairs={len(c_pairs):,}, tri={len(c_tri):,}) in {time.monotonic()-started:.1f}s",
                flush=True,
            )
            del c_pairs, c_ascii, c_uni, c_bi, c_tri, parts, rows
            gc.collect()
            chunk_idx += 1
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    is_small = total_rows < 10000
    min_word_cnt = 1 if is_small else 2
    min_uni = 1 if is_small else 2
    min_bi = 1 if is_small else 3
    min_tri = 1 if is_small else 4

    shard_paths = sorted(work_dir.glob("chunk_*.pkl"))

    # Pass A: Merge and compile Arabic 3-gram LM only (low peak RAM).
    total_uni = Counter()
    total_bi = Counter()
    total_tri = Counter()
    for idx, sp in enumerate(shard_paths):
        with sp.open("rb") as sf:
            _, _, c_uni, c_bi, c_tri = pickle.load(sf)
        total_uni.update(c_uni)
        total_bi.update(c_bi)
        total_tri.update(c_tri)
        del c_uni, c_bi, c_tri
        if idx % 2 == 1:
            if len(total_tri) > 2500000:
                total_tri = _prune_counter(total_tri, 2)
            if len(total_bi) > 2000000:
                total_bi = _prune_counter(total_bi, 2)
            gc.collect()

    uni_kept = {w: c for w, c in total_uni.items() if c >= min_uni}
    total_toks = max(1, sum(uni_kept.values()))
    unigrams = {w: round(math.log(c / total_toks), 5) for w, c in uni_kept.items()}
    unigrams["</s>"] = round(math.log(0.05), 5)

    bi_ctx_tot: dict[str, int] = defaultdict(int)
    for (w1, _), c in total_bi.items():
        if c >= min_bi:
            bi_ctx_tot[w1] += c
    bigrams = {
        (w1, w2): round(math.log(c / bi_ctx_tot[w1]), 5)
        for (w1, w2), c in total_bi.items()
        if c >= min_bi and bi_ctx_tot[w1] > 0
    }

    tri_ctx_tot: dict[tuple[str, str], int] = defaultdict(int)
    for (w2, w1, _), c in total_tri.items():
        if c >= min_tri:
            tri_ctx_tot[(w2, w1)] += c
    trigrams = {
        (w2, w1, w0): round(math.log(c / tri_ctx_tot[(w2, w1)]), 5)
        for (w2, w1, w0), c in total_tri.items()
        if c >= min_tri and tri_ctx_tot[(w2, w1)] > 0
    }
    unk_logp = round(-1.83258 + math.log(0.5 / total_toks), 5)
    del total_uni, total_bi, total_tri, uni_kept, bi_ctx_tot, tri_ctx_tot
    gc.collect()
    print(
        f"stat_lm Pass A complete: uni={len(unigrams):,}, bi={len(bigrams):,}, tri={len(trigrams):,}",
        flush=True,
    )

    # Pass B: Merge and compile Lexicon + 1-5gram Character Transducer.
    total_pairs = Counter()
    total_ascii = Counter()
    for idx, sp in enumerate(shard_paths):
        with sp.open("rb") as sf:
            c_pairs, c_ascii, _, _, _ = pickle.load(sf)
        total_pairs.update(c_pairs)
        total_ascii.update(c_ascii)
        del c_pairs, c_ascii
        if idx % 2 == 1:
            if len(total_pairs) > 3500000:
                total_pairs = _prune_counter(total_pairs, 2)
            gc.collect()

    by_franco: dict[str, dict[str, int]] = defaultdict(dict)
    for (fp, ap), cnt in total_pairs.items():
        if cnt < min_word_cnt or LATIN_RE.search(ap):
            continue
        if " " not in fp and " " in ap:
            parts = ap.split()
            if (
                len(parts) != 2
                or any(len(p) == 1 for p in parts)
                or parts[1] in ("إن", "أن", "ان", "إننا", "أننا", "إنا", "أول", "اول", "أنا", "انا", "ا", "أ", "إ", "نا", "ني", "كم", "هم", "هن", "ها")
                or (parts[1] == "من" and not fp.endswith(("men", "mn", "min")))
                or parts[0] in ("جدا", "جداً")
            ):
                continue
        by_franco[fp][ap] = cnt
    del total_pairs
    gc.collect()

    lexicon: dict[str, list[tuple[str, float]]] = {}
    char_emissions: dict[str, Counter] = defaultdict(Counter)

    for fp, targets in by_franco.items():
        if not fp.startswith(("w", "o", "u", "v")):
            cleaned = {
                ap: cnt
                for ap, cnt in targets.items()
                if not (ap.startswith("و") and len(ap) >= 3 and targets.get(ap[1:], 0) * 4 >= cnt)
            }
            if cleaned:
                targets = cleaned
        sorted_t = sorted(targets.items(), key=lambda x: (-x[1], x[0]))[:6]
        tot = sum(c for _, c in sorted_t)
        k_len = len(sorted_t)
        lexicon[fp] = [
            (ap, round(math.log((c + 0.5) / (tot + 0.5 * k_len)), 5))
            for ap, c in sorted_t
        ]
        top_ap, top_cnt = sorted_t[0]
        if (
            " " not in fp
            and " " not in top_ap
            and LATIN_RE.search(fp)
            and ARABIC_RE.search(top_ap)
            and max(len(fp), len(top_ap)) <= 28
        ):
            pieces = letters_v2(fp, top_ap)
            if pieces:
                weight = min(top_cnt, 500)
                for i, piece in enumerate(pieces):
                    for key in extract_char_ngram_features(fp, i):
                        char_emissions[key][piece] += weight

    # Canonical compound proclitic prepositions + definite article ("في ال", "على ال", "لل", ...)
    # and high-frequency Arabic tanween-fath (-an -> ا) adverbs missed by short consonant skeletons.
    compound_proclitics: dict[str, list[tuple[str, float]]] = {
        "3al": [("على ال", -0.05), ("على", -1.8)],
        "3l": [("على ال", -0.05), ("على", -1.8)],
        "fel": [("في ال", -0.05), ("فل", -2.2)],
        "fil": [("في ال", -0.05), ("فل", -2.2)],
        "wel": [("وال", -0.1), ("ويل", -2.2)],
        "wal": [("وال", -0.1)],
        "bel": [("بال", -0.1), ("بل", -1.6)],
        "lel": [("لل", -0.05)],
        "ll": [("لل", -0.05)],
        "gedan": [("جدا", -0.05), ("جداً", -2.5)],
        "geddan": [("جدا", -0.05), ("جداً", -2.5)],
        "gdan": [("جدا", -0.15), ("جدعان", -1.6)],
        "aslan": [("أصلا", -0.05), ("اصلا", -2.2)],
        "masalan": [("مثلا", -0.05)],
        "3adatan": [("عادة", -0.05)],
        "da2eman": [("دائما", -0.05)],
        "abdan": [("أبدا", -0.05)],
        "abadan": [("أبدا", -0.05)],
        "fawran": [("فورا", -0.05)],
        "tamaman": [("تماما", -0.05)],
        "haqan": [("حقا", -0.05)],
        "awalan": [("أولا", -0.05)],
    }
    for fp_key, priors in compound_proclitics.items():
        existing = [
            item
            for item in lexicon.get(fp_key, [])
            if item[0] not in {p[0] for p in priors}
            and not (fp_key in ("ll", "lel") and item[0] == "إلى")
        ]
        lexicon[fp_key] = (priors + existing)[:6]

    # Data-driven 2:1 proclitic consistency rescue: if a proclitic+stem merge lacks the
    # composed Arabic form from confident 1:1 stem entries even though unigrams attest it
    # strongly above the 2:1 top target, promote the composed Arabic word.
    for fp, cands in list(lexicon.items()):
        if " " not in fp or not cands:
            continue
        parts = fp.split(" ")
        if len(parts) != 2 or parts[0] not in FRANCO_PROCLITICS:
            continue
        proc, stem = parts
        scands = lexicon.get(stem)
        if not scands or scands[0][1] <= -0.35:
            continue
        top_stem = scands[0][0]
        if " " in top_stem or len(top_stem) < 2:
            continue
        pref = PROCLITIC_AR_PREFIXES[proc][0]
        if pref == "لل" and top_stem.startswith("ال"):
            comp = "لل" + top_stem[2:]
        elif pref.endswith("ال") and top_stem.startswith("ال"):
            comp = pref[:-2] + top_stem
        elif pref == "ل" and top_stem.startswith("ال"):
            comp = "لل" + top_stem[2:]
        else:
            comp = pref + top_stem
        if len(comp) < 3 or comp in {a for a, _ in cands}:
            continue
        u_comp = unigrams.get(comp, -99.0)
        u_cur = unigrams.get(cands[0][0], -99.0)
        if u_comp > -99.0 and u_comp > u_cur + 0.5:
            shifted = [(a, round(lp - 2.0, 5)) for a, lp in cands[:5]]
            lexicon[fp] = [(comp, -0.05)] + shifted

    # Domain policy: transliterate all English/Latin tokens phonetically as Franco into Arabic.
    ascii_keep: set[str] = set()
    ascii_ratio: dict[str, float] = {}
    del by_franco, total_ascii
    gc.collect()

    char_table: dict[str, list[tuple[str, float]]] = {}
    for key, counts in char_emissions.items():
        tot = counts.total()
        if tot < min_word_cnt and len(key) > 2:
            continue
        top2 = counts.most_common(2)
        char_table[key] = [
            (piece, round(math.log((cnt + 0.5) / (tot + 0.5 * len(counts))), 5))
            for piece, cnt in top2
        ]
    del char_emissions
    gc.collect()

    model = StatisticalLMTransliterator(
        lexicon=lexicon,
        ascii_keep=ascii_keep,
        char_table=char_table,
        unigrams=unigrams,
        bigrams=bigrams,
        trigrams=trigrams,
        unk_logp=unk_logp,
        ascii_ratio=ascii_ratio,
    )

    if tune_path is not None and tune_path.exists():
        with tune_path.open(encoding="utf-8", newline="") as tf:
            tune_pairs = [
                (r["ID"], r["Franco"], r["Egyptian"])
                for r in csv.DictReader(tf, delimiter="\t")
            ]
        best_cer = 1e9
        best_cfg = (0.20, 0.0)
        for lam_lm in (0.05, 0.12, 0.20, 0.30):
            for lam_m in (-0.5, 0.0, 0.5):
                model.lambda_lm = lam_lm
                model.lambda_merge = lam_m
                res = evaluate_predictions(tune_pairs, lambda s: model.predict(s, mode="viterbi_lm"))
                cer = res["all"]["CER"]
                print(f"  tune lm={lam_lm:.2f} merge={lam_m:.1f} -> dev_tune_1k CER={cer*100:.3f}%", flush=True)
                if cer < best_cer:
                    best_cer = cer
                    best_cfg = (lam_lm, lam_m)
        model.lambda_lm, model.lambda_merge = best_cfg
        print(f"Selected best tune config: lambda_lm={best_cfg[0]}, lambda_merge={best_cfg[1]} (CER={best_cer*100:.3f}%)", flush=True)

    model.save(output_path)
    print(
        f"Saved StatisticalLMTransliterator to {output_path} "
        f"(lex={len(lexicon):,}, chars={len(char_table):,}, uni={len(unigrams):,}, "
        f"bi={len(bigrams):,}, tri={len(trigrams):,}) in {time.monotonic()-started:.1f}s",
        flush=True,
    )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=PROJECT / "results/pairs_v2/train.tsv")
    parser.add_argument("--tune", type=Path, default=PROJECT / "results/pairs_v2/dev_tune_1k.tsv")
    parser.add_argument("--output", type=Path, default=PROJECT / "results/models/statistical_lm.pkl.gz")
    parser.add_argument("--work-dir", type=Path, default=PROJECT / "results/models/stat_lm_work")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=500000)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--min-sim", type=float, default=0.75)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    train_statistical_lm(
        train_path=args.train,
        output_path=args.output,
        work_dir=args.work_dir,
        tune_path=args.tune,
        workers=args.workers,
        chunk_size=args.chunk_size,
        resume=args.resume,
        min_sim=args.min_sim,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
