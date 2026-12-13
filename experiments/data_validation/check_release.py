"""Validate the published release independently and produce per-tier coverage totals."""
import csv
import json
from collections import Counter, defaultdict
from cleaning.legacy_v1 import group
from experiments.data_validation.data_validation import OUT,digest,publish
from experiments.data_validation.release import PRIORITY


def main():
    with (OUT/"source_split.csv").open(newline="") as f:
        split={r["ID"]:r["split"] for r in csv.DictReader(f)}
    protected=set()
    stats=defaultdict(Counter)
    manifest=json.loads((OUT/"candidate_release.json").read_text())
    for part in PRIORITY:
        path=OUT/"candidate"/(part+".tsv")
        if digest(path)!=manifest["files"][part]:
            raise ValueError("Release file digest changed")
        new=set()
        parents=set()
        with path.open(newline="") as f:
            for r in csv.DictReader(f,delimiter="\t"):
                if split[r["ID"]]!=part:
                    raise ValueError("Source partition mismatch")
                key=group(r["Franco"])
                if key in protected:
                    raise ValueError("Training/evaluation passage overlap")
                if part!="train":
                    new.add(key)
                parents.add(r["ID"])
                c=stats[part]
                c["rows"]+=1
                c["franco_characters"]+=len(r["Franco"])
                c["egyptian_characters"]+=len(r["Egyptian"])
                c["tier_"+r["tier"]]+=1
        protected.update(new)
        stats[part]["source_ids"]=len(parents)
        if stats[part]["rows"]!=manifest["counts"][part]:
            raise ValueError("Release row count mismatch")
    publish("validated_release.json",dict(partitions=stats,source_group_and_passage_overlaps=0))


if __name__=="__main__":
    main()
