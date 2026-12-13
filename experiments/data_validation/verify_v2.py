"""Independently verify provenance of the comparison and its fixed target passages."""
import csv
from collections import Counter
from contextlib import ExitStack

from cleaning.legacy_v1 import records
from experiments.data_validation.data_validation import OUT, PROJECT, RAW, digest, publish
from experiments.data_validation.partitions import entries
from experiments.data_validation.revised import normalize


def check():
    counts=Counter()
    inputs={p: PROJECT/"results/pairs_v2"/(p+".tsv") for p in ("train","dev","review")}
    with ExitStack() as stack:
        streams={k:csv.DictReader(stack.enter_context(v.open(newline="")),delimiter="\t") for k,v in inputs.items()}
        heads={k:next(it,None) for k,it in streams.items()}
        for r in records(RAW):
            parent_f,parent_a=normalize(r["Franco"]),normalize(r["Egyptian"])
            for k,stream in streams.items():
                while heads[k] and heads[k]["ID"]==r["ID"]:
                    row=heads[k]
                    if normalize(row["Franco"]) not in parent_f or normalize(row["Egyptian"]) not in parent_a:
                        raise ValueError(f"Untraceable v2 pair at {k} ID {r['ID']}")
                    counts[k]+=1
                    heads[k]=next(stream,None)
        if any(heads.values()):
            raise ValueError("Untraceable source IDs")
    publish("v2_lineage.json",dict(reconstructed_rows=counts,sha256={k:digest(p) for k,p in inputs.items()}))


if __name__=="__main__":
    check()
