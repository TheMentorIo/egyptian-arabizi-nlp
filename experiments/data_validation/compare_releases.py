"""Measure which training pairs changed between the validated v2 and candidate releases."""
import csv
import json
from collections import Counter
from itertools import groupby

from cleaning.legacy_v1 import group
from experiments.data_validation.data_validation import OUT, PROJECT, digest, publish
from experiments.data_validation.partitions import entries


def compare(old, revised, source_ids):
    """Both TSVs are emitted in raw record order. Compare within their original ID."""
    streams = [iter(groupby(rows, key=lambda r: r["ID"])) for rows in (old, revised)]
    pending = [next(stream, None) for stream in streams]
    stats = Counter()
    method_counts = {"added": Counter(), "removed": Counter()}
    examples = {"added": [], "removed": []}
    for rid in source_ids:
        docs = []
        for i, item in enumerate(pending):
            pairs = {}
            if item and item[0] == rid:
                for row in item[1]:
                    key = (group(row["Franco"]), group(row["Egyptian"]))
                    if key in pairs:
                        raise ValueError(f"Duplicate normalized pair in record {rid}")
                    pairs[key] = row
                pending[i] = next(streams[i], None)
            docs.append(pairs)
        before, after = docs
        shared = before.keys() & after.keys()
        stats["v2_pairs"] += len(before)
        stats["revised_pairs"] += len(after)
        stats["retained_pairs"] += len(shared)
        stats["tier_changes"] += sum(before[k]["tier"] != after[k]["tier"] for k in shared)
        changed = False
        for change, a, b in (("added",after,before),("removed",before,after)):
            diff = a.keys() - b.keys()
            if diff:
                changed = True
                stats[change+"_documents"] += 1
                stats[change+"_pairs"] += len(diff)
                method_counts[change].update(a[k]["source"] for k in diff)
                if len(examples[change]) < 10:
                    row = a[min(diff)]
                    examples[change].append({k:row[k] for k in ("ID","Franco","Egyptian","source","tier")})
        stats["documents_with_changed_pairs"] += int(changed)
    if any(pending):
        raise ValueError("Source IDs or row order do not match the validated split.")
    if (stats["retained_pairs"] + stats["added_pairs"] != stats["revised_pairs"] or
        stats["retained_pairs"] + stats["removed_pairs"] != stats["v2_pairs"]):
        raise ValueError("Unreconciled pair counts")
    return {"counts":stats,"extraction_methods":method_counts,"examples":examples}


def main():
    old = PROJECT / "results/pairs_v2/train.tsv"
    new = OUT / "candidate/train.tsv"
    stamps = json.loads((OUT/"v2_lineage.json").read_text()), json.loads((OUT/"candidate_release.json").read_text())
    if digest(old) != stamps[0]["sha256"]["train"] or digest(new) != stamps[1]["files"]["train"]:
        raise ValueError("Training corpus hash mismatch")
    with (OUT/"source_split.csv").open(newline="") as f:
        ids = (r["ID"] for r in csv.DictReader(f) if r["split"]=="train")
        report = compare(entries(old), entries(new), ids)
    publish("training_pair_changes.json",report)


if __name__ == "__main__":
    main()
