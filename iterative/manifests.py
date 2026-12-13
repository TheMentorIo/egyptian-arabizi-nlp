"""Freeze benchmark manifests, audit split isolation, and snapshot baseline incumbent."""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.legacy_v1 import group
from cleaning.phonetics import EASTERN_DIGITS
from modeling.metrics import WORD_SPLIT_RE
from modeling.protected_spans import DETECTOR_VERSION, detect_protected_spans

csv.field_size_limit(2**31 - 1)

ITER_ROOT = PROJECT / "results/iterative"
MANIFEST_DIR = ITER_ROOT / "manifests"
SNAPSHOT_DIR = ITER_ROOT / "snapshots"
RUN_CONFIG_PATH = ITER_ROOT / "run_config.json"

DEFAULT_RUN_CONFIG = {
    "seed": 261128,
    "max_rounds": 4,
    "max_retries_per_experiment": 1,
    "deployment_limits": {
        "max_model_size_mb": 500,
        "max_ram_gb": 12.0,
    },
    "splits": {
        "train": "results/pairs_v2/train.tsv",
        "tune": "results/pairs_v2/dev_tune_1k.tsv",
        "heldout": "results/pairs_v2/dev_eval_10k.tsv",
    },
    "policies": {
        "unicode_normalization": "preserve_raw_track_nfc",
        "whitespace_policy": "exact_preserved",
        "punctuation_policy": "arabic_map_numeric_comma",
        "wer_tokenization_regex": WORD_SPLIT_RE.pattern,
        "protected_span_detector_version": DETECTOR_VERSION,
        "scorer_tie_break_order": ["MATCH", "SUB", "DEL", "INS"],
    },
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _map_spans_to_reference(
    arabic_ref: str, expected_spans: list[dict]
) -> tuple[list[list[int]], list[dict]]:
    """Map expected literal protected spans from Franco onto frozen Arabic reference."""
    ref_ranges: list[list[int]] = []
    discrepancies: list[dict] = []
    cursor = 0
    for sp in expected_spans:
        lit = sp["text"]
        pos = arabic_ref.find(lit, cursor)
        if pos != -1:
            end = pos + len(lit)
            ref_ranges.append([pos, end])
            cursor = end
            continue
        # Fallback: non-overlapping anywhere in ref (if reordered in translation)
        any_pos = arabic_ref.find(lit)
        if any_pos != -1 and all(any_pos >= e or any_pos + len(lit) <= s for s, e in ref_ranges):
            ref_ranges.append([any_pos, any_pos + len(lit)])
            discrepancies.append(
                {
                    "span_id": sp["span_id"],
                    "kind": sp["kind"],
                    "source_text": lit,
                    "reason": "reordered_in_reference",
                }
            )
            continue

        # Record source-vs-reference literal disagreement while keeping source authoritative
        eastern_lit = lit.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
        reason = "missing_from_reference"
        if eastern_lit != lit and eastern_lit in arabic_ref:
            reason = "eastern_digits_in_reference"
        elif "," in lit and lit.replace(",", "") in arabic_ref:
            reason = "comma_formatting_differs_in_reference"
        elif sp["kind"] == "number" and lit.translate(EASTERN_DIGITS) in arabic_ref:
            reason = "digit_format_differs_in_reference"
        discrepancies.append(
            {
                "span_id": sp["span_id"],
                "kind": sp["kind"],
                "source_text": lit,
                "reason": reason,
            }
        )
    ref_ranges.sort()
    return ref_ranges, discrepancies


def _compute_linguistic_char_count(ref: str, ref_ranges: list[list[int]]) -> int:
    if not ref_ranges:
        return len(ref)
    is_prot = [False] * len(ref)
    for s, e in ref_ranges:
        for i in range(max(0, s), min(len(ref), e)):
            is_prot[i] = True
    return sum(1 for flag in is_prot if not flag)


def build_manifest(tsv_path: Path, out_path: Path, split_name: str) -> dict:
    """Create a frozen, deterministic manifest with span mappings and discrepancy notes."""
    rows: list[dict] = []
    total_ling_chars = 0
    total_full_chars = 0
    total_expected_spans = 0
    total_discrepancies = 0
    non_nfc_inputs = 0
    non_nfc_refs = 0

    with tsv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for idx, r in enumerate(reader):
            rid = r["ID"]
            fr = r["Franco"]
            ar = r["Egyptian"]
            if not unicodedata.is_normalized("NFC", fr):
                non_nfc_inputs += 1
            if not unicodedata.is_normalized("NFC", ar):
                non_nfc_refs += 1
            spans = [sp.to_dict() for sp in detect_protected_spans(fr)]
            ref_ranges, discrepancies = _map_spans_to_reference(ar, spans)
            ling_chars = _compute_linguistic_char_count(ar, ref_ranges)

            total_ling_chars += ling_chars
            total_full_chars += len(ar)
            total_expected_spans += len(spans)
            total_discrepancies += len(discrepancies)

            rows.append(
                {
                    "idx": idx,
                    "ID": rid,
                    "Franco": fr,
                    "Egyptian": ar,
                    "tier": int(r.get("tier", 1) or 1),
                    "sim": float(r.get("sim", 1.0) or 1.0),
                    "input_sha256": sha256_text(fr),
                    "ref_sha256": sha256_text(ar),
                    "expected_protected_spans": spans,
                    "ref_protected_ranges": ref_ranges,
                    "ref_linguistic_char_count": ling_chars,
                    "ref_full_char_count": len(ar),
                    "source_ref_discrepancies": discrepancies,
                }
            )

    manifest = {
        "split_name": split_name,
        "source_path": str(tsv_path.relative_to(PROJECT) if tsv_path.is_relative_to(PROJECT) else tsv_path),
        "source_sha256": sha256_file(tsv_path),
        "row_count": len(rows),
        "total_linguistic_ref_chars": total_ling_chars,
        "total_full_ref_chars": total_full_chars,
        "total_expected_protected_spans": total_expected_spans,
        "total_source_ref_discrepancies": total_discrepancies,
        "non_nfc_inputs": non_nfc_inputs,
        "non_nfc_refs": non_nfc_refs,
        "policies": DEFAULT_RUN_CONFIG["policies"],
        "rows": rows,
    }
    manifest_body_hash = sha256_text(
        json.dumps(
            {k: v for k, v in manifest.items()},
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    manifest["manifest_sha256"] = manifest_body_hash
    _atomic_write_json(out_path, manifest)
    return manifest


def audit_split_isolation(
    train_tsv: Path,
    tune_tsv: Path,
    heldout_tsv: Path,
    out_path: Path,
) -> dict:
    """Audit exact pair, exact input, and normalized group(Franco) isolation across splits."""

    def _load_split_sets(path: Path):
        pairs: set[tuple[str, str]] = set()
        inputs: set[str] = set()
        groups: set[str] = set()
        rows_cnt = 0
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                rows_cnt += 1
                fr, ar = r["Franco"], r["Egyptian"]
                pairs.add((fr, ar))
                inputs.add(fr)
                g = group(fr)
                if g:
                    groups.add(g)
        return rows_cnt, pairs, inputs, groups

    tune_cnt, tune_pairs, tune_inputs, tune_groups = _load_split_sets(tune_tsv)
    held_cnt, held_pairs, held_inputs, held_groups = _load_split_sets(heldout_tsv)

    tr_cnt = 0
    tr_tune_pair = tr_tune_in = tr_tune_grp = 0
    tr_held_pair = tr_held_in = tr_held_grp = 0
    with train_tsv.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            tr_cnt += 1
            fr, ar = r["Franco"], r["Egyptian"]
            if fr in tune_inputs:
                tr_tune_in += 1
                if (fr, ar) in tune_pairs:
                    tr_tune_pair += 1
            if fr in held_inputs:
                tr_held_in += 1
                if (fr, ar) in held_pairs:
                    tr_held_pair += 1
            g = group(fr)
            if g:
                if g in tune_groups:
                    tr_tune_grp += 1
                if g in held_groups:
                    tr_held_grp += 1

    audit = {
        "counts": {
            "train_rows": tr_cnt,
            "tune_rows": tune_cnt,
            "heldout_rows": held_cnt,
        },
        "train_vs_tune": {
            "exact_pair_overlaps": tr_tune_pair,
            "exact_input_overlaps": tr_tune_in,
            "normalized_group_overlaps": tr_tune_grp,
        },
        "train_vs_heldout": {
            "exact_pair_overlaps": tr_held_pair,
            "exact_input_overlaps": tr_held_in,
            "normalized_group_overlaps": tr_held_grp,
        },
        "tune_vs_heldout": {
            "exact_pair_overlaps": len(tune_pairs & held_pairs),
            "exact_input_overlaps": len(tune_inputs & held_inputs),
            "normalized_group_overlaps": len(tune_groups & held_groups),
        },
        "elapsed_seconds": 0.0,
    }
    _atomic_write_json(out_path, audit)
    return audit


def snapshot_incumbent(snapshot_dir: Path, overwrite: bool = False) -> dict:
    """Create immutable baseline rollback snapshot of hybrid_final weights and config."""
    meta_path = snapshot_dir / "snapshot_manifest.json"
    if meta_path.exists() and not overwrite:
        return json.loads(meta_path.read_text(encoding="utf-8"))

    snapshot_dir.mkdir(parents=True, exist_ok=True)
    files_to_copy = [
        PROJECT / "results/models/statistical_lm.pkl.gz",
        PROJECT / "results/models/rnn_context_best.pt",
        PROJECT / "results/models/transformer_context_best.pt",
        PROJECT / "results/models/hybrid_config.json",
    ]
    copied = []
    for src in files_to_copy:
        dst = snapshot_dir / src.name
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copy2(src, tmp)
        tmp.replace(dst)
        copied.append(
            {
                "name": src.name,
                "source_rel": str(src.relative_to(PROJECT)),
                "snapshot_rel": str(dst.relative_to(PROJECT)),
                "size_bytes": dst.stat().st_size,
                "sha256": sha256_file(dst),
            }
        )

    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    except Exception:
        git_head = "unknown"

    deps = {}
    for mod_name in ("torch", "numpy", "scipy", "pandas", "sklearn", "flask"):
        try:
            mod = __import__(mod_name)
            deps[mod_name] = getattr(mod, "__version__", "unknown")
        except Exception:
            deps[mod_name] = "not_installed"

    meta = {
        "snapshot_name": snapshot_dir.name,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": git_head,
        "python_version": platform.python_version(),
        "dependencies": deps,
        "seed": DEFAULT_RUN_CONFIG["seed"],
        "files": copied,
        "total_size_mb": round(sum(f["size_bytes"] for f in copied) / (1024 * 1024), 2),
    }
    _atomic_write_json(meta_path, meta)
    return meta


def init_frozen_environment(overwrite: bool = False) -> dict:
    """Initialize run_config, frozen manifests, split isolation audit, and baseline snapshot."""
    t0 = time.monotonic()
    ITER_ROOT.mkdir(parents=True, exist_ok=True)
    if not RUN_CONFIG_PATH.exists() or overwrite:
        _atomic_write_json(RUN_CONFIG_PATH, DEFAULT_RUN_CONFIG)

    tune_m_path = MANIFEST_DIR / "tune_1k_manifest.json"
    held_m_path = MANIFEST_DIR / "heldout_10k_manifest.json"
    audit_path = MANIFEST_DIR / "split_audit.json"

    tune_m = (
        json.loads(tune_m_path.read_text(encoding="utf-8"))
        if tune_m_path.exists() and not overwrite
        else build_manifest(PROJECT / "results/pairs_v2/dev_tune_1k.tsv", tune_m_path, "tune_1k")
    )
    held_m = (
        json.loads(held_m_path.read_text(encoding="utf-8"))
        if held_m_path.exists() and not overwrite
        else build_manifest(PROJECT / "results/pairs_v2/dev_eval_10k.tsv", held_m_path, "heldout_10k")
    )
    audit = (
        json.loads(audit_path.read_text(encoding="utf-8"))
        if audit_path.exists() and not overwrite
        else audit_split_isolation(
            PROJECT / "results/pairs_v2/train.tsv",
            PROJECT / "results/pairs_v2/dev_tune_1k.tsv",
            PROJECT / "results/pairs_v2/dev_eval_10k.tsv",
            audit_path,
        )
    )
    snap = snapshot_incumbent(SNAPSHOT_DIR / "baseline_hybrid_final", overwrite=overwrite)
    return {
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "tune_manifest_sha256": tune_m["manifest_sha256"],
        "tune_rows": tune_m["row_count"],
        "tune_ling_chars": tune_m["total_linguistic_ref_chars"],
        "tune_full_chars": tune_m["total_full_ref_chars"],
        "tune_expected_spans": tune_m["total_expected_protected_spans"],
        "tune_discrepancies": tune_m["total_source_ref_discrepancies"],
        "heldout_manifest_sha256": held_m["manifest_sha256"],
        "heldout_rows": held_m["row_count"],
        "split_audit": audit,
        "snapshot_total_mb": snap["total_size_mb"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", action="store_true", help="Build frozen manifests, split audit, and snapshot.")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild manifests even if they exist.")
    args = parser.parse_args()
    if args.init:
        res = init_frozen_environment(overwrite=args.overwrite)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
