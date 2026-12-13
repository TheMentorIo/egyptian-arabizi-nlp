"""Validate v2 releases against raw source groups and freeze document-disjoint benchmarks."""
import csv
import json
import random
from collections import Counter
from pathlib import Path

from cleaning.legacy_v1 import group
from experiments.data_validation.data_validation import PROJECT, OUT, RAW, EXPECTED, SPLIT, digest, frozen_groups, publish

V2 = PROJECT / "results/pairs_v2"


def entries(path):
    with path.open(newline="",encoding="utf-8") as f:
        yield from csv.DictReader(f,delimiter="\t")


def build():
    a = frozen_groups()
    # The incumbent already used the original tuning set. Keep all those
    # documents on the tuning side when comparing against that checkpoint.
    past = {a[r["ID"]][0] for r in entries(V2/"dev_tune_1k.tsv")}
    a = {rid:(key,"tune" if key in past and part=="evaluation" else part)
         for rid,(key,part) in a.items()}
    split_file = OUT/"source_split.csv"
    temp = split_file.with_suffix(".tmp")
    with temp.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["ID","source_group","split"])
        w.writerows((rid,*entry) for rid,entry in a.items())
    temp.replace(split_file)
    counts = Counter()
    protected = {}
    samples = {}
    for part,filename,size in (("review","review.tsv",0),("evaluation","dev.tsv",10000),
                               ("tune","dev.tsv",1000),("train","train.tsv",0)):
        keys = set()
        rng = random.Random(261208)
        sample = []
        for r in entries(V2/filename):
            actual = a[r["ID"]][1]
            if part in {"evaluation","tune"} and actual in {"evaluation","tune"} and part!=actual:
                continue
            if part!=actual:
                raise ValueError(f"Unknown or wrong split at {r['ID']}")
            key = group(r["Franco"])
            if key in protected:
                counts["excluded_"+part] += 1
                continue
            if part!="train":
                keys.add(key)
            counts[part]+=1
            if size:
                if len(sample)<size:
                    sample.append(r)
                else:
                    j=rng.randrange(counts[part])
                    if j<size:
                        sample[j]=r
        protected.update(dict.fromkeys(keys,part))
        if size:
            samples[part]=sample
            path=OUT/(part+".tsv")
            with path.with_suffix(".tmp").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=sample[0],delimiter="\t")
                w.writeheader()
                w.writerows(sample)
            path.with_suffix(".tmp").replace(path)
    if counts["train"]!=8884109:
        raise ValueError("Unexpected v2 training count or held-out overlap")
    sets=[{a[r["ID"]][0] for r in s} for s in samples.values()]
    texts=[{group(r["Franco"]) for r in s} for s in samples.values()]
    if sets[0]&sets[1] or texts[0]&texts[1]:
        raise ValueError("Released benchmark overlaps")
    publish("partitions.json",dict(rows=counts,old_tune_docs_excluded_from_evaluation=len(past),
            partition_documents=Counter(part for _,part in a.values()),
            files={p:digest(OUT/p) for p in ("source_split.csv","tune.tsv","evaluation.tsv")}))
    

if __name__=="__main__":
    build()
