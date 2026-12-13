"""Build a resumable candidate release; publish only after independent source reconstruction."""
import csv
import json
import multiprocessing as mp
import os
from collections import Counter
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

from cleaning.legacy_v1 import group, records
from experiments.data_validation.data_validation import EXPECTED, OUT, PROJECT, RAW, digest, publish
from experiments.data_validation.revised import normalize, recover

FIELDS = ["ID","Franco","Egyptian","tier","sim","source","franco_spans","egyptian_spans"]
PRIORITY = ("review","evaluation","tune","train")
CHUNK = 2048


def compact(spans):
    return ",".join(f"{s}-{e}" for s,e in spans)


def rebuild(text, encoded):
    last = 0
    parts = []
    for span in encoded.split(","):
        s,e = map(int,span.split("-"))
        if not last<=s<e<=len(text):
            raise ValueError("Invalid source offsets")
        parts.append(text[s:e])
        last=e
    return normalize(" ".join(parts))


def extract(row):
    return [(*p[:6],compact(p[6]),compact(p[7])) for p in recover(row)]


def require_manifest(folder, manifest):
    path = folder / "manifest.json"
    if path.exists():
        if json.loads(path.read_text())!=manifest:
            raise ValueError("Stale release: source, split, or cleaning configuration changed")
    elif any(folder.iterdir()):
        raise ValueError("Unidentified release artifacts")
    else:
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest,indent=2))
        tmp.replace(path)


def build():
    profile=json.loads((OUT/"profile.json").read_text())
    split_path=OUT/"source_split.csv"
    parts=json.loads((OUT/"partitions.json").read_text())
    if digest(RAW)!=EXPECTED or profile["source_sha256"]!=EXPECTED or digest(split_path)!=parts["files"]["source_split.csv"]:
        raise ValueError("Input gate failed")
    with split_path.open(newline="") as f:
        assignments={r["ID"]:r["split"] for r in csv.DictReader(f)}
    root=OUT/"candidate"
    root.mkdir(exist_ok=True)
    manifest={"source":EXPECTED,"split":digest(split_path),"chunk":CHUNK,"code":{
        p:digest(PROJECT/p) for p in ("cleaning/legacy_v1.py","experiments/data_validation/release.py","experiments/data_validation/revised.py",
                                     "cleaning/clean_v2.py","cleaning/phonetics.py")}}
    require_manifest(root,manifest)
    chunks=root/"shards"
    chunks.mkdir(exist_ok=True)
    stream=records(RAW)
    idx=0
    with mp.get_context("fork").Pool(4) as pool:
        while batch:=list(islice(stream,CHUNK)):
            path=chunks/f"{idx:04d}.tsv"
            marker=path.with_suffix(".sha256")
            if not(path.exists() and marker.exists() and marker.read_text()==digest(path)):
                tmp=path.with_suffix(".tmp")
                with tmp.open("w",newline="") as f:
                    w=csv.writer(f,delimiter="\t",lineterminator="\n")
                    for item in pool.imap(extract,batch,chunksize=16):
                        w.writerows(item)
                tmp.replace(path)
                marker.write_text(digest(path))
            idx+=1
            if idx%25==0:
                print("Extraction:",idx*CHUNK,"raw rows",flush=True)
    # Independent pass over source text and serialized shards, including resumed ones.
    raw=iter(records(RAW))
    r=next(raw,None)
    bounds={}
    stats=Counter()
    def shard_rows():
        for i in range(idx):
            with (chunks/f"{i:04d}.tsv").open(newline="") as f:
                yield from csv.reader(f,delimiter="\t")
    for rid,x,y,tier,sim,method,fs,ars in shard_rows():
        while r and r["ID"]!=rid:
            r=next(raw,None)
        if r is None or rebuild(r["Franco"],fs)!=x or rebuild(r["Egyptian"],ars)!=y:
            raise ValueError(f"Reconstruction failure at {rid}")
        part=assignments[rid]
        if part!="train":
            key=group(x)
            bounds[key]=min(bounds.get(key,3),PRIORITY.index(part))
        stats["reconstructed"]+=1
    # Keep old held-out texts excluded even if the revised extractor skipped them.
    for part,filename in (("review","review.tsv"),("evaluation","dev.tsv")):
        with (PROJECT/"results/pairs_v2"/filename).open(newline="") as f:
            for row in csv.DictReader(f,delimiter="\t"):
                actual=assignments[row["ID"]]
                priority=PRIORITY.index(actual)
                k=group(row["Franco"])
                bounds[k]=min(priority,bounds.get(k,3))
    import hashlib
    # A 128-bit fingerprint covers both normalized sides; avoid holding raw strings.
    seen=set()
    with ExitStack() as stack:
        writers={}
        for part in PRIORITY:
            f=stack.enter_context((root/(part+".tmp")).open("w",newline=""))
            writers[part]=csv.writer(f,delimiter="\t",lineterminator="\n")
            writers[part].writerow(FIELDS)
        for row in shard_rows():
            rid,x,y,tier,_,method,*_=row
            part=assignments[rid]
            source=group(x)
            if bounds.get(source,3)<PRIORITY.index(part):
                stats["overlap_removed"]+=1
                continue
            k=hashlib.blake2b((source+group(y)).encode(),digest_size=16).digest()
            if k in seen:
                stats["duplicates_removed"]+=1
                continue
            seen.add(k)
            writers[part].writerow(row)
            stats[part]+=1
            stats["tier_"+tier]+=1
            stats["method_"+method]+=1
    for part in PRIORITY:
        (root/(part+".tmp")).replace(root/(part+".tsv"))
    if stats["reconstructed"]!=sum(stats[p] for p in PRIORITY)+stats["overlap_removed"]+stats["duplicates_removed"]:
        raise ValueError("Release accounting mismatch")
    publish("candidate_release.json",dict(counts=stats,files={p:digest(root/(p+".tsv")) for p in PRIORITY}))


if __name__=="__main__":
    build()
