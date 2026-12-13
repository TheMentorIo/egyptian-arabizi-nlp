"""Resumable batch inference CLI for generating hidden test-set submissions."""
import argparse
import csv
import shutil
import sys
import time
from itertools import islice
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from modeling.eval_suite import load_predictor
from pipeline.config import load_config

_PIPELINE_CFG = load_config()
DEFAULT_MODEL = str(_PIPELINE_CFG.get("default_model", "sentence_transformer"))
DEFAULT_CHUNK_SIZE = int(_PIPELINE_CFG.get("predict", {}).get("chunk_size", 2000))
DEFAULT_BATCH_SIZE = int(_PIPELINE_CFG.get("predict", {}).get("batch_size", 32))

csv.field_size_limit(2**31 - 1)


def _predict_multiline_chunk(
    records: list[tuple[str, str]],
    predict_obj,
    batch_size: int = 256,
) -> list[tuple[str, str]]:
    """Transliterate multi-line Franco paragraphs while preserving exact line layout."""
    nonempty_lines: list[str] = []
    record_line_maps: list[list[int | None]] = []

    for _, franco in records:
        lines = franco.split("\n")
        mapping: list[int | None] = []
        for line in lines:
            if line.strip():
                mapping.append(len(nonempty_lines))
                nonempty_lines.append(line)
            else:
                mapping.append(None)
        record_line_maps.append(mapping)

    if nonempty_lines:
        if hasattr(predict_obj, "predict_batch"):
            translated_lines = predict_obj.predict_batch(nonempty_lines, batch_size=batch_size)
        else:
            translated_lines = [predict_obj(line) for line in nonempty_lines]
    else:
        translated_lines = []

    out: list[tuple[str, str]] = []
    for (rid, franco), mapping in zip(records, record_line_maps):
        lines = franco.split("\n")
        rebuilt = [
            translated_lines[idx] if idx is not None else orig_line
            for orig_line, idx in zip(lines, mapping)
        ]
        out.append((rid, "\n".join(rebuilt)))
    return out


def generate_submission(
    input_path: Path,
    output_path: Path,
    model_name: str = DEFAULT_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    resume: bool = True,
    keep_shards: bool = False,
    predictor_override=None,
) -> dict:
    """Generate a verified, resumable CSV submission (ID,Egyptian) from test CSV."""
    started = time.monotonic()
    shards_dir = output_path.parent / f"{output_path.name}.shards"
    if not resume and shards_dir.exists():
        shutil.rmtree(shards_dir)
    shards_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    predict_obj = predictor_override if predictor_override is not None else load_predictor(model_name)

    input_ids: list[str] = []
    total_records = 0

    with input_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "ID" not in reader.fieldnames or "Franco" not in reader.fieldnames:
            raise ValueError(f"Expected 'ID' and 'Franco' columns, found {reader.fieldnames}")

        chunk_idx = 0
        while True:
            rows = [(r["ID"], r["Franco"]) for r in islice(reader, chunk_size)]
            if not rows:
                break
            total_records += len(rows)
            input_ids.extend(r[0] for r in rows)

            done_marker = shards_dir / f"chunk_{chunk_idx:04d}.done"
            shard_csv = shards_dir / f"chunk_{chunk_idx:04d}.csv"
            if resume and done_marker.exists() and shard_csv.exists():
                print(
                    f"submission chunk {chunk_idx:04d}: resumed (skipped {len(rows):,} rows)",
                    flush=True,
                )
                chunk_idx += 1
                continue

            translated = _predict_multiline_chunk(rows, predict_obj, batch_size=batch_size)
            tmp_shard = shards_dir / f"chunk_{chunk_idx:04d}.csv.tmp"
            with tmp_shard.open("w", encoding="utf-8", newline="") as sf:
                w = csv.writer(sf)
                w.writerow(["ID", "Egyptian"])
                w.writerows(translated)
            tmp_shard.replace(shard_csv)
            done_marker.write_text("ok\n", encoding="utf-8")
            print(
                f"submission chunk {chunk_idx:04d}: wrote {total_records:,} rows ({time.monotonic()-started:.1f}s)",
                flush=True,
            )
            chunk_idx += 1

    # Merge shards atomically into final submission CSV
    tmp_out = output_path.with_suffix(".csv.tmp")
    out_ids: list[str] = []
    empty_outputs = 0
    with tmp_out.open("w", encoding="utf-8", newline="") as out_f:
        w = csv.writer(out_f)
        w.writerow(["ID", "Egyptian"])
        for shard_csv in sorted(shards_dir.glob("chunk_*.csv")):
            with shard_csv.open(encoding="utf-8", newline="") as sf:
                sr = csv.DictReader(sf)
                for row in sr:
                    out_ids.append(row["ID"])
                    if not row["Egyptian"].strip():
                        empty_outputs += 1
                    w.writerow([row["ID"], row["Egyptian"]])
    tmp_out.replace(output_path)

    if out_ids != input_ids:
        raise ValueError(
            f"Submission ID mismatch: input={len(input_ids)} output={len(out_ids)}"
        )

    if not keep_shards:
        shutil.rmtree(shards_dir, ignore_errors=True)

    elapsed = round(time.monotonic() - started, 2)
    stats = {
        "model": model_name,
        "input_rows": len(input_ids),
        "output_rows": len(out_ids),
        "empty_outputs": empty_outputs,
        "elapsed_seconds": elapsed,
        "rows_per_second": round(len(out_ids) / max(0.01, elapsed), 2),
        "output_path": str(output_path),
    }
    print(f"Submission complete & verified: {stats}", flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input CSV with ID,Franco")
    parser.add_argument("--output", type=Path, required=True, help="Output submission CSV")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=(
            "sentence_transformer",
            "hybrid_final",
            "stat_viterbi_lm",
            "rnn_context",
            "rnn_char",
            "transformer_context",
            "baseline_v1",
        ),
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--keep-shards", action="store_true")
    args = parser.parse_args()

    generate_submission(
        input_path=args.input,
        output_path=args.output,
        model_name=args.model,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        resume=args.resume,
        keep_shards=args.keep_shards,
    )


if __name__ == "__main__":
    main()
