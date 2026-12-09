"""Prepare full-sentence (Franco, Arabic) training data with protected-span masking.

Streams results/pairs_v2/train.tsv and results/pairs_v2/dev_tune_1k.tsv without
touching dev_eval_10k.tsv or stripping Arabic tanween/orthography.
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from modeling.protected_spans import SENTINEL_PRIMARY, mask_protected_spans

MAX_SENTINEL_SLOTS = 16
WS_COLLAPSE_RE = re.compile(r"[\r\n\t]+")


def _clean_field(text: str) -> str:
    """Normalize NFC and flatten embedded tabs/newlines while keeping Arabic diacritics."""
    s = unicodedata.normalize("NFC", text)
    return WS_COLLAPSE_RE.sub(" ", s).strip()


def _latin_letter_ratio(text: str) -> float:
    """Return fraction of ASCII Latin letters over non-whitespace characters."""
    non_ws = 0
    latin = 0
    for ch in text:
        if ch.isspace():
            continue
        non_ws += 1
        o = ord(ch)
        if (65 <= o <= 90) or (97 <= o <= 122):
            latin += 1
    return (latin / non_ws) if non_ws else 0.0


def _is_digit_char(ch: str) -> bool:
    return ("0" <= ch <= "9") or ("\u0660" <= ch <= "\u0669")


def mask_pair_protected_spans(franco: str, arabic: str) -> tuple[str, str, int]:
    """Mask shared protected spans consistently across a (Franco, Arabic) sentence pair.

    Returns (masked_franco, masked_arabic, masked_span_count).
    If >16 spans, non-primary delimiters, or any span fails ordered exact match
    in Arabic, returns the raw (franco, arabic, 0) pair so source/target stay aligned.
    """
    masked_f, spans, delim = mask_protected_spans(franco)
    if (
        not spans
        or len(spans) > MAX_SENTINEL_SLOTS
        or delim != SENTINEL_PRIMARY
        or SENTINEL_PRIMARY[0] in arabic
        or SENTINEL_PRIMARY[1] in arabic
    ):
        return franco, arabic, 0

    out_parts: list[str] = []
    pos = 0
    for sp in spans:
        tok = sp.text
        search_from = pos
        matched_idx = -1
        while True:
            idx = arabic.find(tok, search_from)
            if idx < 0:
                break
            # Guard numeric boundaries so e.g. '2' never matches inside '20'
            left_bad = _is_digit_char(tok[0]) and idx > 0 and _is_digit_char(arabic[idx - 1])
            right_bad = (
                _is_digit_char(tok[-1])
                and (idx + len(tok)) < len(arabic)
                and _is_digit_char(arabic[idx + len(tok)])
            )
            if not left_bad and not right_bad:
                matched_idx = idx
                break
            search_from = idx + 1

        if matched_idx < 0:
            return franco, arabic, 0

        out_parts.append(arabic[pos:matched_idx])
        out_parts.append(f"{SENTINEL_PRIMARY[0]}{sp.span_id}{SENTINEL_PRIMARY[1]}")
        pos = matched_idx + len(tok)

    out_parts.append(arabic[pos:])
    return masked_f, "".join(out_parts), len(spans)


def _parse_header_indices(header_cols: list[str]) -> dict[str, int] | None:
    lower = [c.strip().lower() for c in header_cols]
    if "franco" in lower and "egyptian" in lower:
        return {name: idx for idx, name in enumerate(lower)}
    return None


def _extract_row_fields(
    cols: list[str], col_map: dict[str, int] | None
) -> tuple[str, str, float] | None:
    if col_map is not None:
        f_idx = col_map["franco"]
        e_idx = col_map["egyptian"]
        s_idx = col_map.get("sim")
        if max(f_idx, e_idx) >= len(cols):
            return None
        franco = cols[f_idx]
        egyptian = cols[e_idx]
        sim_val = 1.0
        if s_idx is not None and s_idx < len(cols) and cols[s_idx]:
            try:
                sim_val = float(cols[s_idx])
            except ValueError:
                return None
        return franco, egyptian, sim_val

    if len(cols) >= 5:
        try:
            sim_val = float(cols[4])
        except ValueError:
            return None
        return cols[1], cols[2], sim_val
    if len(cols) == 2:
        return cols[0], cols[1], 1.0
    return None


def _iter_tsv_rows(path: Path):
    """Yield (franco, egyptian, sim) cleanly from plain or gzipped TSV."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        col_map = None
        for line_no, raw_line in enumerate(fh):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            cols = line.split("\t")
            if line_no == 0:
                maybe_header = _parse_header_indices(cols)
                if maybe_header is not None:
                    col_map = maybe_header
                    continue
            parsed = _extract_row_fields(cols, col_map)
            if parsed is not None:
                yield parsed


def _check_pair(
    franco: str,
    arabic: str,
    sim: float,
    min_sim: float,
    max_chars: int,
    max_latin_ratio: float = 0.20,
) -> tuple[bool, str, str, str]:
    f_clean = _clean_field(franco)
    a_clean = _clean_field(arabic)
    if not f_clean or not a_clean:
        return False, "empty", f_clean, a_clean
    if sim < min_sim:
        return False, "low_sim", f_clean, a_clean
    if len(f_clean) > max_chars or len(a_clean) > max_chars:
        return False, "too_long", f_clean, a_clean
    if _latin_letter_ratio(a_clean) > max_latin_ratio:
        return False, "high_latin_arabic", f_clean, a_clean
    return True, "kept", f_clean, a_clean


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def prepare_sentence_data(
    train_tsv: Path = PROJECT / "results/pairs_v2/train.tsv",
    tune_tsv: Path = PROJECT / "results/pairs_v2/dev_tune_1k.tsv",
    out_dir: Path = PROJECT / "results/models/sentence_data",
    min_sim: float = 0.85,
    max_rows: int = 2500000,
    max_chars: int = 384,
    seed: int = 261128,
    spm_max_lines: int = 400000,
) -> dict:
    """Filter, mask, and deterministically sample full-sentence pairs for Seq2Seq training."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    for franco, arabic, sim in _iter_tsv_rows(train_tsv):
        counts["train_input_rows"] += 1
        ok, reason, _, _ = _check_pair(franco, arabic, sim, min_sim=min_sim, max_chars=max_chars)
        counts[f"filter_{reason}"] += 1

    eligible = counts["filter_kept"]
    target_rows = eligible if max_rows <= 0 else min(eligible, max_rows)

    # Exact uniform deterministic selection over all eligible rows in ~8.8 MB memory
    keep_mask = bytearray(eligible)
    if target_rows == eligible:
        for i in range(eligible):
            keep_mask[i] = 1
    else:
        rng = random.Random(seed)
        for idx in rng.sample(range(eligible), target_rows):
            keep_mask[idx] = 1

    # Spaced indices into kept rows to draw <= spm_max_lines (2 lines per chosen pair)
    spm_pair_target = min(target_rows, max(1, spm_max_lines // 2))
    spm_every = max(1, target_rows // spm_pair_target) if target_rows else 1

    train_out = out_dir / "train_sent.tsv.gz"
    train_tmp = out_dir / "train_sent.tsv.gz.tmp"
    spm_out = out_dir / "spm_corpus.txt"
    spm_tmp = out_dir / "spm_corpus.txt.tmp"

    elig_idx = 0
    written_train = 0
    spm_lines = 0
    masked_train_pairs = 0
    masked_train_spans = 0

    with (
        gzip.open(train_tmp, "wt", encoding="utf-8", compresslevel=6) as gz_fh,
        spm_tmp.open("w", encoding="utf-8") as spm_fh,
    ):
        gz_fh.write("Franco\tEgyptian\n")
        for franco, arabic, sim in _iter_tsv_rows(train_tsv):
            ok, _, f_clean, a_clean = _check_pair(
                franco, arabic, sim, min_sim=min_sim, max_chars=max_chars
            )
            if not ok:
                continue
            if keep_mask[elig_idx]:
                mf, ma, n_sp = mask_pair_protected_spans(f_clean, a_clean)
                gz_fh.write(f"{mf}\t{ma}\n")
                if n_sp > 0:
                    masked_train_pairs += 1
                    masked_train_spans += n_sp
                if spm_lines + 2 <= spm_max_lines and (written_train % spm_every == 0):
                    spm_fh.write(mf + "\n" + ma + "\n")
                    spm_lines += 2
                written_train += 1
            elig_idx += 1

    os.replace(train_tmp, train_out)
    os.replace(spm_tmp, spm_out)

    # Build masked validation file strictly from dev_tune_1k.tsv
    val_out = out_dir / "val_sent.tsv"
    val_tmp = out_dir / "val_sent.tsv.tmp"
    val_rows = 0
    val_masked_pairs = 0
    with val_tmp.open("w", encoding="utf-8") as vfh:
        vfh.write("Franco\tEgyptian\n")
        for franco, arabic, _sim in _iter_tsv_rows(tune_tsv):
            f_clean = _clean_field(franco)
            a_clean = _clean_field(arabic)
            if not f_clean or not a_clean:
                continue
            mf, ma, n_sp = mask_pair_protected_spans(f_clean, a_clean)
            if n_sp > 0:
                val_masked_pairs += 1
            vfh.write(f"{mf}\t{ma}\n")
            val_rows += 1
    os.replace(val_tmp, val_out)

    train_size_mb = round(train_out.stat().st_size / (1024 * 1024), 3)
    stats = {
        "train_tsv": str(train_tsv),
        "tune_tsv": str(tune_tsv),
        "min_sim": min_sim,
        "max_rows": max_rows,
        "max_chars": max_chars,
        "seed": seed,
        "input_rows": counts["train_input_rows"],
        "eligible_rows": eligible,
        "kept_rows": written_train,
        "filtered_out": {
            "empty": counts["filter_empty"],
            "low_sim": counts["filter_low_sim"],
            "too_long": counts["filter_too_long"],
            "high_latin_arabic": counts["filter_high_latin_arabic"],
        },
        "kept_share_of_input": round(
            written_train / max(1, counts["train_input_rows"]), 6
        ),
        "eligible_share_of_input": round(
            eligible / max(1, counts["train_input_rows"]), 6
        ),
        "masked_train_pairs": masked_train_pairs,
        "masked_train_spans": masked_train_spans,
        "spm_corpus_lines": spm_lines,
        "val_rows": val_rows,
        "val_masked_pairs": val_masked_pairs,
        "train_sent_path": str(train_out),
        "train_sent_mb": train_size_mb,
        "train_sent_sha256": _sha256_file(train_out),
        "val_sent_path": str(val_out),
        "spm_corpus_path": str(spm_out),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    stats_path = out_dir / "stats.json"
    stats_tmp = out_dir / "stats.json.tmp"
    stats_tmp.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(stats_tmp, stats_path)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-tsv", type=Path, default=PROJECT / "results/pairs_v2/train.tsv")
    parser.add_argument("--tune-tsv", type=Path, default=PROJECT / "results/pairs_v2/dev_tune_1k.tsv")
    parser.add_argument("--out-dir", type=Path, default=PROJECT / "results/models/sentence_data")
    parser.add_argument("--min-sim", type=float, default=0.85)
    parser.add_argument("--max-rows", type=int, default=2500000)
    parser.add_argument("--max-chars", type=int, default=384)
    parser.add_argument("--seed", type=int, default=261128)
    args = parser.parse_args()

    stats = prepare_sentence_data(
        train_tsv=args.train_tsv,
        tune_tsv=args.tune_tsv,
        out_dir=args.out_dir,
        min_sim=args.min_sim,
        max_rows=args.max_rows,
        max_chars=args.max_chars,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
