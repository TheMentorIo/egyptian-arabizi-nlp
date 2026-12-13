"""Resumable, shard-checkpointed Cleaning v2 pipeline for dataset.csv."""
import argparse
import csv
import json
import multiprocessing
import random
import re
import sys
import time
from collections import Counter
from itertools import islice
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.legacy_v1 import align as legacy_align, group, records
from cleaning.phonetics import (
    ARABIC_RE,
    LATIN_RE,
    REPEAT_RE,
    SOFT_STRIP_TRANS,
    WORD_RE,
    edit_distance,
    numbers_compatible,
    skeleton_similarity,
    soft_skeleton,
    sound_v2,
)

csv.field_size_limit(2**31 - 1)

SENT_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+")
TSV_FIELDS = ["ID", "Franco", "Egyptian", "tier", "sim", "source"]
SPOT_FIELDS = ["ID", "Franco", "Egyptian", "tier", "sim", "source", "split", "correct", "notes"]


def evaluate_pair(franco: str, arabic: str) -> tuple[int, float, str]:
    """Score a candidate (franco, arabic) line/sentence pair.

    Returns (tier, similarity, reject_reason) where tier is:
      1 = high confidence
      2 = medium confidence
      0 = rejected
    """
    f = franco.strip()
    a = arabic.strip()
    if not f or not a:
        return 0, 0.0, "empty"
    if not LATIN_RE.search(f) or not ARABIC_RE.search(a):
        return 0, 0.0, "missing_script"

    ar_in_f = len(ARABIC_RE.findall(f)) / max(1, len(f))
    if ar_in_f > 0.15:
        return 0, 0.0, "arabic_in_franco"

    fw = WORD_RE.findall(f)
    aw = WORD_RE.findall(a)
    lat_tokens = sum(1 for w in fw if LATIN_RE.search(w))
    ar_tokens = sum(1 for w in aw if ARABIC_RE.search(w))
    if lat_tokens == 0 or ar_tokens == 0:
        return 0, 0.0, "no_script_tokens"

    cratio = len(a) / max(1, len(f))
    if not (0.45 <= cratio <= 1.30):
        return 0, 0.0, "char_ratio"

    if len(fw) >= 3:
        wratio = len(aw) / len(fw)
        if not (0.45 <= wratio <= 1.55):
            return 0, 0.0, "word_ratio"

    if not numbers_compatible(f, a):
        return 0, 0.0, "number_mismatch"

    f_skels = [sound_v2(w).translate(SOFT_STRIP_TRANS) for w in fw]
    a_skels = [sound_v2(w).translate(SOFT_STRIP_TRANS) for w in aw]
    sf = REPEAT_RE.sub(r"\1", "".join(f_skels))
    sa = REPEAT_RE.sub(r"\1", "".join(a_skels))
    if not sf or not sa:
        return 0, 0.0, "low_similarity"
    max_len = max(len(sf), len(sa))
    if min(len(sf), len(sa)) / max_len < 0.58:
        return 0, min(len(sf), len(sa)) / max_len, "low_similarity"
    sim = 1.0 - edit_distance(sf, sa) / max_len

    if min(lat_tokens, ar_tokens) < 2:
        if lat_tokens == 1 and ar_tokens == 1 and sim >= 0.85:
            return 1, sim, ""
        return 0, sim, "too_short"

    if sim < 0.58:
        return 0, sim, "low_similarity"

    if len(f) >= 120 and sim < 0.80:
        mid_f = len(f_skels) // 2
        mid_a = len(a_skels) // 2
        sf1 = REPEAT_RE.sub(r"\1", "".join(f_skels[:mid_f]))
        sa1 = REPEAT_RE.sub(r"\1", "".join(a_skels[:mid_a]))
        sf2 = REPEAT_RE.sub(r"\1", "".join(f_skels[mid_f:]))
        sa2 = REPEAT_RE.sub(r"\1", "".join(a_skels[mid_a:]))
        s1 = (1.0 - edit_distance(sf1, sa1) / max(len(sf1), len(sa1))) if sf1 and sa1 else 0.0
        s2 = (1.0 - edit_distance(sf2, sa2) / max(len(sf2), len(sa2))) if sf2 and sa2 else 0.0
        min_half = min(s1, s2)
    else:
        min_half = sim

    if sim >= 0.68 and (len(f) < 120 or min_half >= 0.58):
        return 1, sim, ""
    if sim >= 0.58 and (len(f) < 120 or min_half >= 0.50):
        return 2, sim, ""
    return 0, sim, "low_similarity"


def _split_or_accept(
    franco: str,
    arabic: str,
    source_tag: str,
    min_tier: int,
    stats: Counter,
) -> list[tuple[str, str, int, float, str]]:
    """Accept a clean line or split long lines into clean sentences."""
    f = franco.strip()
    a = arabic.strip()
    if len(f) > 260:
        fsents = [s.strip() for s in SENT_SPLIT_RE.split(f) if s.strip()]
        asents = [s.strip() for s in SENT_SPLIT_RE.split(a) if s.strip()]
        if len(fsents) == len(asents) >= 2:
            recovered = []
            for fs, as_ in zip(fsents, asents):
                if len(fs) > 600:
                    continue
                tier, sim, reason = evaluate_pair(fs, as_)
                if 1 <= tier <= min_tier:
                    recovered.append((fs, as_, tier, round(sim, 4), source_tag + "_sent"))
                else:
                    stats[f"reject_{reason}"] += 1
            return recovered

    if len(f) <= 600:
        tier, sim, reason = evaluate_pair(f, a)
        if 1 <= tier <= min_tier:
            return [(f, a, tier, round(sim, 4), source_tag)]
        stats[f"reject_{reason}"] += 1
        return []

    # Fallback to conservative clause aligner on unsplit long blobs (>600 chars)
    out = []
    for s, e, t, u in legacy_align(f, a):
        sub_f, sub_a = f[s:e].strip(), a[t:u].strip()
        if sub_f and sub_a and len(sub_f) <= 600:
            sim = skeleton_similarity(sub_f, sub_a)
            out.append((sub_f, sub_a, 1, round(sim, 4), "legacy_clause"))
    if not out:
        stats["reject_unsplit_long"] += 1
    return out


def _align_unequal_lines(flines: list[str], alines: list[str]) -> list[tuple[str, str]]:
    """Monotonic DP line aligner allowing 1:1, 1:2, 2:1, and skips."""
    m, n = len(flines), len(alines)
    f_skels = [soft_skeleton(x) for x in flines]
    a_skels = [soft_skeleton(x) for x in alines]
    f_bigrams = [{s[k : k + 2] for k in range(len(s) - 1)} for s in f_skels]
    a_bigrams = [{s[k : k + 2] for k in range(len(s) - 1)} for s in a_skels]
    f_lens = [len(x) for x in flines]
    a_lens = [len(x) for x in alines]
    band = max(5, int(0.25 * max(m, n)))

    def pair_score(i1: int, i2: int, j1: int, j2: int) -> float:
        fl_len = sum(f_lens[i1:i2])
        al_len = sum(a_lens[j1:j2])
        cratio = al_len / max(1, fl_len)
        if not (0.45 <= cratio <= 1.35):
            return -1e9
        sf = f_skels[i1] if i2 - i1 == 1 else (f_skels[i1] + f_skels[i1 + 1])
        sa = a_skels[j1] if j2 - j1 == 1 else (a_skels[j1] + a_skels[j1 + 1])
        if not sf or not sa:
            return -1e9
        max_len = max(len(sf), len(sa))
        min_len = min(len(sf), len(sa))
        if (min_len / max_len) < 0.55:
            return -1e9
        if min_len < 4:
            sim = 1.0 - edit_distance(sf, sa) / max_len
        else:
            fb = f_bigrams[i1] if i2 - i1 == 1 else (f_bigrams[i1] | f_bigrams[i1 + 1])
            ab = a_bigrams[j1] if j2 - j1 == 1 else (a_bigrams[j1] | a_bigrams[j1 + 1])
            if not fb or not ab:
                return -1e9
            # Fast C-speed bigram Dice score inside DP; exact edit_distance runs in evaluate_pair.
            sim = (2.0 * len(fb & ab)) / (len(fb) + len(ab))
        if sim < 0.45:
            return -1e9
        return (sim - 0.40) * min_len

    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        back[i][0] = (i - 1, 0)
    for j in range(1, n + 1):
        back[0][j] = (0, j - 1)

    ratio_mn = n / max(1, m)
    for i in range(1, m + 1):
        j_center = int(i * ratio_mn)
        j_lo = max(1, j_center - band)
        j_hi = min(n, j_center + band)
        for j in range(1, n + 1):
            best_val = dp[i - 1][j]
            best_prev = (i - 1, j)
            if dp[i][j - 1] > best_val:
                best_val = dp[i][j - 1]
                best_prev = (i, j - 1)

            if j_lo <= j <= j_hi:
                s11 = pair_score(i - 1, i, j - 1, j)
                if s11 > 0:
                    cand = dp[i - 1][j - 1] + s11
                    if cand > best_val:
                        best_val = cand
                        best_prev = (i - 1, j - 1)
                if s11 <= 0:
                    if j >= 2 and a_lens[j - 1] + a_lens[j - 2] <= 1.4 * f_lens[i - 1]:
                        s12 = pair_score(i - 1, i, j - 2, j)
                        if s12 > 0:
                            cand = dp[i - 1][j - 2] + s12
                            if cand > best_val:
                                best_val = cand
                                best_prev = (i - 1, j - 2)
                    if i >= 2 and f_lens[i - 1] + f_lens[i - 2] <= 2.2 * a_lens[j - 1]:
                        s21 = pair_score(i - 2, i, j - 1, j)
                        if s21 > 0:
                            cand = dp[i - 2][j - 1] + s21
                            if cand > best_val:
                                best_val = cand
                                best_prev = (i - 2, j - 1)

            dp[i][j] = best_val
            back[i][j] = best_prev

    pairs = []
    i, j = m, n
    while i > 0 or j > 0:
        prev = back[i][j]
        if prev is None:
            break
        pi, pj = prev
        if pi < i and pj < j:
            pairs.append((" ".join(flines[pi:i]), " ".join(alines[pj:j])))
        i, j = pi, pj
    pairs.reverse()
    return pairs


def extract_record_pairs(
    row: dict[str, str], min_tier: int = 2
) -> tuple[str, list[tuple[str, str, int, float, str]], dict[str, int]]:
    """Extract clean pairs from one raw dataset.csv record."""
    f_raw = row["Franco"]
    a_raw = row["Egyptian"]
    stats = Counter()
    stats["raw_franco_chars"] = len(f_raw)
    stats["raw_arabic_chars"] = len(a_raw)

    flines = [line.strip() for line in f_raw.splitlines() if line.strip()]
    alines = [line.strip() for line in a_raw.splitlines() if line.strip()]

    extracted: list[tuple[str, str, int, float, str]] = []
    if len(flines) == len(alines) and flines:
        stats["equal_line_records"] = 1
        for fl, al in zip(flines, alines):
            extracted.extend(_split_or_accept(fl, al, "eq_line", min_tier, stats))
    elif 1 <= len(flines) <= 80 and 1 <= len(alines) <= 80:
        stats["dp_line_records"] = 1
        for fl, al in _align_unequal_lines(flines, alines):
            extracted.extend(_split_or_accept(fl, al, "dp_line", min_tier, stats))
    else:
        stats["huge_unequal_records"] = 1
        for s, e, t, u in legacy_align(f_raw, a_raw):
            sf, sa = f_raw[s:e].strip(), a_raw[t:u].strip()
            if sf and sa and len(sf) <= 600:
                sim = skeleton_similarity(sf, sa)
                extracted.append((sf, sa, 1, round(sim, 4), "legacy_huge"))

    return row["ID"], extracted, dict(stats)


def _worker_batch(args: tuple[list[dict[str, str]], int]):
    rows, min_tier = args
    return [extract_record_pairs(r, min_tier=min_tier) for r in rows]


def _sanitize_tsv(text: str) -> str:
    return text.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


def _load_splits(split_path: Path) -> dict[str, str]:
    splits = {}
    with split_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rid, partition = row["ID"], row["split"]
            if rid in splits or partition not in {"train", "development", "review"}:
                raise ValueError(f"Invalid split entry for {rid}")
            splits[rid] = partition
    return splits


def _load_review_blocks() -> set[str]:
    blocked = set()
    for name in ("reference.csv", "audit.csv"):
        p = PROJECT / "results/review" / name
        if p.exists():
            with p.open(encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    if r.get("Franco", "").strip():
                        blocked.add(group(r["Franco"]))
    return blocked


def _process_chunk(
    chunk_idx: int,
    rows: list[dict[str, str]],
    splits: dict[str, str],
    shards_dir: Path,
    pool,
    workers: int,
    min_tier: int,
) -> dict[str, int]:
    done_marker = shards_dir / f"chunk_{chunk_idx:04d}.done"
    stats_path = shards_dir / f"chunk_{chunk_idx:04d}.stats.json"
    if done_marker.exists() and stats_path.exists():
        return json.loads(stats_path.read_text(encoding="utf-8"))

    batch_size = max(1, (len(rows) + workers * 2 - 1) // (workers * 2))
    batches = [(rows[i : i + batch_size], min_tier) for i in range(0, len(rows), batch_size)]

    if pool is not None and len(batches) > 1:
        results = [item for sub in pool.map(_worker_batch, batches) for item in sub]
    else:
        results = [item for b in batches for item in _worker_batch(b)]

    chunk_stats = Counter()
    tmp_files = {}
    writers = {}
    try:
        for split_name in ("train", "development", "review"):
            tmp_p = shards_dir / f"chunk_{chunk_idx:04d}.{split_name}.tsv.tmp"
            f = tmp_p.open("w", encoding="utf-8", newline="")
            tmp_files[split_name] = (tmp_p, f)
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            writers[split_name] = w

        for rid, pairs, rec_stats in results:
            chunk_stats["input_records"] += 1
            chunk_stats.update(rec_stats)
            split_name = splits[rid]
            if pairs:
                chunk_stats["records_with_pairs"] += 1
            for f_txt, a_txt, tier, sim, src in pairs:
                f_clean = _sanitize_tsv(f_txt)
                a_clean = _sanitize_tsv(a_txt)
                if not f_clean or not a_clean:
                    continue
                writers[split_name].writerow([rid, f_clean, a_clean, tier, sim, src])
                chunk_stats["extracted_pairs"] += 1
                chunk_stats[f"tier_{tier}_pairs"] += 1
                chunk_stats[f"src_{src}_pairs"] += 1
                chunk_stats[f"split_{split_name}_pairs"] += 1
                chunk_stats["kept_franco_chars"] += len(f_clean)
                chunk_stats["kept_arabic_chars"] += len(a_clean)
    finally:
        for _, f in tmp_files.values():
            f.close()

    for split_name, (tmp_p, _) in tmp_files.items():
        tmp_p.replace(shards_dir / f"chunk_{chunk_idx:04d}.{split_name}.tsv")

    stats_tmp = shards_dir / f"chunk_{chunk_idx:04d}.stats.json.tmp"
    stats_tmp.write_text(json.dumps(dict(chunk_stats), indent=2), encoding="utf-8")
    stats_tmp.replace(stats_path)
    done_marker.write_text("ok\n", encoding="utf-8")
    return dict(chunk_stats)


def _merge_shards(
    shards_dir: Path,
    output_dir: Path,
    blocked_review_groups: set[str],
    seed: int = 261128,
) -> dict[str, int]:
    """Merge shards atomically with strict cross-split deduplication."""
    shard_indices = sorted(
        int(p.stem.split("_")[1]) for p in shards_dir.glob("chunk_*.done")
    )
    review_norms = set(blocked_review_groups)
    dev_norms: set[str] = set()

    for idx in shard_indices:
        for split_name, target_set in (("review", review_norms), ("development", dev_norms)):
            p = shards_dir / f"chunk_{idx:04d}.{split_name}.tsv"
            if not p.exists():
                continue
            with p.open(encoding="utf-8", newline="") as f:
                for row in csv.reader(f, delimiter="\t"):
                    if len(row) >= 2:
                        target_set.add(group(row[1]))

    merge_counts = Counter()
    rng = random.Random(seed)
    spot_t1: list[dict[str, str]] = []
    spot_t2: list[dict[str, str]] = []
    n_t1 = 0
    n_t2 = 0

    split_to_file = {
        "review": "review.tsv",
        "development": "dev.tsv",
        "train": "train.tsv",
    }

    for split_name, out_name in split_to_file.items():
        seen_in_split: set[str] = set()
        tmp_out = output_dir / f"{out_name}.tmp"
        with tmp_out.open("w", encoding="utf-8", newline="") as out_f:
            w = csv.writer(out_f, delimiter="\t", lineterminator="\n")
            w.writerow(TSV_FIELDS)
            for idx in shard_indices:
                shard_p = shards_dir / f"chunk_{idx:04d}.{split_name}.tsv"
                if not shard_p.exists():
                    continue
                with shard_p.open(encoding="utf-8", newline="") as in_f:
                    for row in csv.reader(in_f, delimiter="\t"):
                        if len(row) != 6:
                            continue
                        rid, f_txt, a_txt, tier_s, sim_s, src = row
                        key = group(f_txt)
                        if split_name == "development" and key in review_norms:
                            merge_counts["dropped_dev_review_overlap"] += 1
                            continue
                        if split_name == "train" and (key in review_norms or key in dev_norms):
                            merge_counts["dropped_train_leakage"] += 1
                            continue
                        pair_key = key + "\0" + group(a_txt)
                        if pair_key in seen_in_split:
                            merge_counts[f"dedup_{split_name}"] += 1
                            continue
                        seen_in_split.add(pair_key)
                        w.writerow(row)
                        merge_counts[f"final_{split_name}_pairs"] += 1
                        merge_counts[f"final_{split_name}_franco_chars"] += len(f_txt)
                        merge_counts[f"final_{split_name}_arabic_chars"] += len(a_txt)

                        if split_name in ("train", "development"):
                            item = {
                                "ID": rid,
                                "Franco": f_txt,
                                "Egyptian": a_txt,
                                "tier": tier_s,
                                "sim": sim_s,
                                "source": src,
                                "split": split_name,
                                "correct": "",
                                "notes": "",
                            }
                            if tier_s == "1":
                                n_t1 += 1
                                if len(spot_t1) < 50:
                                    spot_t1.append(item)
                                else:
                                    r_idx = rng.randrange(n_t1)
                                    if r_idx < 50:
                                        spot_t1[r_idx] = item
                            else:
                                n_t2 += 1
                                if len(spot_t2) < 50:
                                    spot_t2.append(item)
                                else:
                                    r_idx = rng.randrange(n_t2)
                                    if r_idx < 50:
                                        spot_t2[r_idx] = item
        tmp_out.replace(output_dir / out_name)

    spot_rows = spot_t1 + spot_t2
    rng.shuffle(spot_rows)
    spot_tmp = output_dir / "spot_audit_100.csv.tmp"
    with spot_tmp.open("w", encoding="utf-8", newline="") as sf:
        sw = csv.DictWriter(sf, fieldnames=SPOT_FIELDS)
        sw.writeheader()
        sw.writerows(spot_rows)
    spot_tmp.replace(output_dir / "spot_audit_100.csv")
    return dict(merge_counts)


def run_cleaning(
    input_path: Path,
    split_path: Path,
    output_dir: Path,
    workers: int = 4,
    chunk_size: int = 10000,
    resume: bool = True,
    limit: int | None = None,
    min_tier: int = 2,
) -> dict:
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = output_dir / "shards"
    if not resume and shards_dir.exists():
        for p in shards_dir.iterdir():
            p.unlink()
    shards_dir.mkdir(parents=True, exist_ok=True)

    splits = _load_splits(split_path)
    blocked_review = _load_review_blocks()
    total_stats = Counter()

    stream = records(input_path)
    if limit is not None:
        stream = islice(stream, limit)

    ctx = multiprocessing.get_context("fork")
    pool = ctx.Pool(workers) if workers > 1 else None
    try:
        chunk_idx = 0
        while True:
            rows = list(islice(stream, chunk_size))
            if not rows:
                break
            c_stats = _process_chunk(
                chunk_idx, rows, splits, shards_dir, pool, workers, min_tier
            )
            total_stats.update(c_stats)
            kept_pct = (
                100.0 * total_stats["kept_franco_chars"] / max(1, total_stats["raw_franco_chars"])
            )
            print(
                f"chunk {chunk_idx:03d} | records={total_stats['input_records']:,} "
                f"| pairs={total_stats['extracted_pairs']:,} "
                f"(T1={total_stats['tier_1_pairs']:,}, T2={total_stats['tier_2_pairs']:,}) "
                f"| kept_chars={kept_pct:.1f}% | elapsed={time.monotonic()-started:.1f}s",
                flush=True,
            )
            chunk_idx += 1
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    merge_stats = _merge_shards(shards_dir, output_dir, blocked_review)
    summary = {
        "input_path": str(input_path),
        "workers": workers,
        "chunk_size": chunk_size,
        "min_tier": min_tier,
        "limit": limit,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "kept_franco_char_pct": round(
            100.0 * total_stats["kept_franco_chars"] / max(1, total_stats["raw_franco_chars"]),
            2,
        ),
        "kept_arabic_char_pct": round(
            100.0 * total_stats["kept_arabic_chars"] / max(1, total_stats["raw_arabic_chars"]),
            2,
        ),
        "extraction_counts": dict(total_stats),
        "merged_counts": merge_stats,
    }
    stats_out = output_dir / "stats.json"
    stats_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if (limit is None and input_path.resolve() == (PROJECT / "dataset.csv").resolve()
            and output_dir.resolve() == (PROJECT / "results/pairs_v2").resolve()):
        diag_path = PROJECT / "results/diagnostics/cleaning_v2_stats.json"
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        diag_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT / "dataset.csv")
    parser.add_argument(
        "--split", type=Path, default=PROJECT / "results/modeling/source_split.csv"
    )
    parser.add_argument("--output", type=Path, default=PROJECT / "results/pairs_v2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=10000)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from completed shard checkpoints (default: True; use --no-resume to restart).",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-tier", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    run_cleaning(
        input_path=args.input,
        split_path=args.split,
        output_dir=args.output,
        workers=args.workers,
        chunk_size=args.chunk_size,
        resume=args.resume,
        limit=args.limit,
        min_tier=args.min_tier,
    )


if __name__ == "__main__":
    main()
