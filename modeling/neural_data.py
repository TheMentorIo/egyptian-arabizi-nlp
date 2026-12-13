"""Build curated, diverse contextual word/clitic training and validation splits for PyTorch models."""
import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.legacy_v1 import group
from cleaning.phonetics import ARABIC_RE, LATIN_RE, edit_distance, soft_skeleton
from modeling.features import CharVocab, align_sentence_indexed, build_context_window

csv.field_size_limit(2**31 - 1)


def neural_words(franco, arabic):
    fw, aligned = align_sentence_indexed(franco, arabic)
    for start_i, end_i, fp, ap in aligned:
        if end_i - start_i != 1 or not (1 <= len(fp) <= 24 and 1 <= len(ap) <= 24):
            continue
        if " " in fp or " " in ap or not LATIN_RE.search(fp) or not ARABIC_RE.search(ap):
            continue
        if ap.startswith("و") and not fp.startswith(("w", "o", "u", "v")):
            continue
        sf, sa = soft_skeleton(fp), soft_skeleton(ap)
        if sf and sa and edit_distance(sf, sa) > max(1, max(len(sf), len(sa)) // 3):
            continue
        ctx = build_context_window(fw, start_i, left_chars=8, right_chars=8, end_idx=end_i)
        yield fp,ctx,ap


def _extract_examples_from_tsv(
    tsv_path: Path,
    target_count: int,
    max_per_type: int,
    min_sim: float = 0.85,
    exclude_norms: set[str] | None = None,
) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    type_counts: Counter[tuple[str, str]] = Counter()
    with tsv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if not header:
            return out
        idx_f = header.index("Franco")
        idx_a = header.index("Egyptian")
        idx_tier = header.index("tier") if "tier" in header else None
        idx_sim = header.index("sim") if "sim" in header else None

        for row in reader:
            if len(row) <= max(idx_f, idx_a):
                continue
            if idx_tier is not None and row[idx_tier] != "1":
                continue
            if idx_sim is not None and float(row[idx_sim]) < min_sim:
                continue
            franco = row[idx_f]
            if exclude_norms and group(franco) in exclude_norms:
                continue
            for fp,ctx,ap in neural_words(franco,row[idx_a]):
                key = (fp, ap)
                if type_counts[key] >= max_per_type:
                    continue
                type_counts[key] += 1
                out.append((fp,ctx,ap))
                if len(out) >= target_count:
                    return out
    return out


def build_neural_datasets(
    train_tsv: Path = PROJECT / "results/pairs_v2/train.tsv",
    dev_tsv: Path = PROJECT / "results/pairs_v2/dev.tsv",
    dev_tune_tsv: Path = PROJECT / "results/pairs_v2/dev_tune_1k.tsv",
    dev_eval_tsv: Path = PROJECT / "results/pairs_v2/dev_eval_10k.tsv",
    output_dir: Path = PROJECT / "results/models/neural_data_v2",
    train_size: int = 120000,
    val_size: int = 4000,
    max_per_type: int = 60,
    min_sim: float = 0.88,
    resume: bool = True,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_out = output_dir / "train_neural.tsv"
    val_out = output_dir / "val_neural.tsv"
    vocab_out = output_dir / "vocab.json"
    if resume and train_out.exists() and val_out.exists() and vocab_out.exists():
        print(f"Neural dataset already exists in {output_dir}; skipping.", flush=True)
        return train_out, val_out, vocab_out

    t0 = time.monotonic()
    print(f"Building up to {train_size:,} curated 1:1 training examples (min_sim={min_sim})...", flush=True)
    train_examples = _extract_examples_from_tsv(
        train_tsv, target_count=train_size, max_per_type=max_per_type, min_sim=min_sim
    )

    # Strictly exclude dev_eval_10k.tsv from val_neural.tsv
    eval_norms: set[str] = set()
    if dev_eval_tsv.exists():
        with dev_eval_tsv.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                eval_norms.add(group(r["Franco"]))

    val_examples: list[tuple[str, str, str]] = []
    if dev_tune_tsv.exists():
        val_examples.extend(
            _extract_examples_from_tsv(
                dev_tune_tsv,
                target_count=val_size,
                max_per_type=max(10, max_per_type // 3),
                min_sim=min(min_sim, 0.85),
                exclude_norms=eval_norms,
            )
        )
    if len(val_examples) < val_size and dev_tsv.exists():
        extra = _extract_examples_from_tsv(
            dev_tsv,
            target_count=val_size - len(val_examples),
            max_per_type=max(10, max_per_type // 3),
            min_sim=min_sim,
            exclude_norms=eval_norms,
        )
        val_examples.extend(extra)

    # Build CharVocab strictly from train_examples (freq >= 5)
    char_counts: Counter[str] = Counter()
    for fp, ctx, ap in train_examples:
        cleaned_ctx = ctx.replace("<W>", "").replace("</W>", "")
        char_counts.update(fp)
        char_counts.update(cleaned_ctx)
        char_counts.update(ap)

    vocab = CharVocab([ch for ch, cnt in sorted(char_counts.items()) if cnt >= 5])

    for path, rows in ((train_out, train_examples), (val_out, val_examples)):
        tmp = path.with_suffix(".tsv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["franco", "context", "arabic"])
            w.writerows(rows)
        tmp.replace(path)

    vocab_tmp = vocab_out.with_suffix(".json.tmp")
    vocab_tmp.write_text(
        json.dumps(
            {
                "itos": vocab.state_dict(),
                "train_examples": len(train_examples),
                "val_examples": len(val_examples),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    vocab_tmp.replace(vocab_out)

    print(
        f"Built neural data in {time.monotonic()-t0:.1f}s: "
        f"train={len(train_examples):,}, val={len(val_examples):,}, vocab={len(vocab)}",
        flush=True,
    )
    return train_out, val_out, vocab_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "results/models/neural_data_v3")
    parser.add_argument("--train-size", type=int, default=140000)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--max-per-type", type=int, default=70)
    parser.add_argument("--min-sim", type=float, default=0.88)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    build_neural_datasets(
        output_dir=args.output_dir,
        train_size=args.train_size,
        val_size=args.val_size,
        max_per_type=args.max_per_type,
        min_sim=args.min_sim,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
