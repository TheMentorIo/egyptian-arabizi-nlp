"""Dataset-only lineage gates for the revised cleaning experiment."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from cleaning.legacy_v1 import group, records
from cleaning.clean_v2 import ARABIC_RE, LATIN_RE

PROJECT = Path(__file__).resolve().parents[2]
RAW = PROJECT / "dataset.csv"
OUT = PROJECT / "results/data_validation"
SPLIT = PROJECT / "results/modeling/source_split.csv"
EXPECTED = "8f2868aaf3fe9d411b8517a61bb3f9d5baf3ec27f5ead17da8157a8c07a714bc"
DIGIT_WORD = re.compile(r"[a-zA-Z][235789]|[235789][a-zA-Z]")
NUMBER = re.compile(r"(?<!\w)\d+(?!\w)")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(name, data):
    temp = OUT / (name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(OUT / name)


def profile(stream):
    counts = Counter()
    examples = defaultdict(list)
    lengths = defaultdict(Counter)
    ids, pairs, conflicts = set(), set(), set()
    first = {}
    for r in stream:
        rid, f, a = r["ID"], r["Franco"], r["Egyptian"]
        if not rid.strip() or rid in ids:
            raise ValueError(f"Missing or repeated ID {rid!r}")
        ids.add(rid)
        counts["records"] += 1
        fg, ag = group(f), group(a)
        pair = (fg, ag)
        flags = {"empty_franco": not f.strip(), "empty_egyptian": not a.strip(),
                 "repeated_normalized_pair": pair in pairs,
                 "repeated_normalized_source": fg in first,
                 "unequal_nonempty_lines": sum(bool(x.strip()) for x in f.splitlines()) !=
                                           sum(bool(x.strip()) for x in a.splitlines()),
                 "franco_contains_arabic_and_latin": bool(ARABIC_RE.search(f) and LATIN_RE.search(f)),
                 "arabizi_digit_next_to_latin": bool(DIGIT_WORD.search(f)),
                 "standalone_number": bool(NUMBER.search(f))}
        if fg in first and first[fg][0] != ag:
            conflicts.add(fg)
            if len(examples["conflicting_targets"]) < 5:
                examples["conflicting_targets"].append([first[fg][1], rid])
        first.setdefault(fg,(ag,rid))
        pairs.add(pair)
        for key, flag in flags.items():
            counts[key] += int(flag)
            if flag and len(examples[key]) < 5:
                examples[key].append(rid)
        for name, text in (("Franco",f),("Egyptian",a)):
            lengths[name][next((str(k) for k in (100,300,600,2000) if len(text)<=k),">2000")] += 1
    counts["conflicting_normalized_source_groups"] = len(conflicts)
    return dict(counts=counts,example_ids=examples,character_length_upper_bounds=lengths)


def frozen_groups():
    assignments = {}
    groups = {}
    with SPLIT.open(newline="") as f:
        for row in csv.DictReader(f):
            rid,key,part = row["ID"],row["source_group"],row["split"]
            if rid in assignments or part not in {"train","development","review"}:
                raise ValueError(f"Invalid split {rid}")
            if part == "development":
                part = "tune" if int(hashlib.sha256(key.encode()).hexdigest(),16)%5==0 else "evaluation"
            if groups.setdefault(key,part)!=part:
                raise ValueError("Source group crosses partitions")
            assignments[rid]=(key,part)
    return assignments


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    fingerprint = digest(RAW)
    if fingerprint != EXPECTED:
        raise ValueError("Unexpected dataset.csv checksum")
    assignments = frozen_groups()
    remaining = assignments.copy()
    def checked():
        for row in records(RAW):
            entry = remaining.pop(row["ID"],None)
            if entry is None or entry[0]!=group(row["Franco"]):
                raise ValueError(f"Unrecognized or changed source {row['ID']}")
            yield row
    result = profile(checked())
    if remaining or result["counts"]["records"] != 542947:
        raise ValueError("Unreconciled records")
    result.update(source_sha256=fingerprint,split_sha256=digest(SPLIT),
                  partition_records=Counter(part for _,part in assignments.values()))
    publish("profile.json",result)


if __name__ == "__main__":
    main()
