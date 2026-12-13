"""Score the incumbent and compare cleaning policies on frozen, dataset-derived splits."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from experiments.data_validation.data_validation import OUT, PROJECT, digest, publish
from experiments.data_validation.partitions import entries
from cleaning.phonetics import edit_distance
from experiments.data_validation.release import require_manifest
from modeling.metrics import evaluate_predictions


def benchmark(part):
    path = OUT/(part+".tsv")
    stamp=json.loads((OUT/"partitions.json").read_text())
    if digest(path)!=stamp["files"][path.name]:
        raise ValueError("Frozen benchmark changed")
    return list(entries(path))


def measure(predictor, data, document_errors=None):
    grouped=defaultdict(list)
    for start in range(0,len(data),64):
        batch=data[start:start+64]
        sources=[r["Franco"] for r in batch]
        predictions=(predictor.predict_batch(sources) if hasattr(predictor,"predict_batch")
                     else [predictor(s) for s in sources])
        if len(predictions)!=len(batch):
            raise ValueError("Prediction count mismatch")
        for r,hyp in zip(batch,predictions):
            row=(r["ID"],r["Franco"],r["Egyptian"],hyp)
            if document_errors is not None:
                ref=" ".join(r["Egyptian"].split())
                doc=document_errors.setdefault(r["ID"],[0,0])
                doc[0]+=edit_distance(ref," ".join(hyp.split()))
                doc[1]+=len(ref)
            grouped["all"].append(row)
            if len(r["Franco"])>300: grouped["long"].append(row)
            if float(r["sim"])<0.80: grouped["lower_similarity"].append(row)
            if "dp_" in r["source"]: grouped["unequal_lines"].append(row)
            if any("ء"<=ch<="ي" for ch in r["Franco"]): grouped["mixed_script"].append(row)
    out={}
    for name,rows in grouped.items():
        lookup={r[1]:r[3] for r in rows}
        out[name]=evaluate_predictions([r[:3] for r in rows],lookup.__getitem__)["all"]
        out[name]["characters"]=sum(len(" ".join(r[2].split())) for r in rows)
    return out


def incumbent():
    from modeling.eval_suite import load_predictor
    obj=load_predictor("hybrid_final")
    publish("incumbent.json",measure(obj,benchmark("evaluation")))


def compare():
    from modeling.models.statistical_lm import train_statistical_lm, StatisticalLMTransliterator
    manifest=json.loads((OUT/"candidate_release.json").read_text())
    train=OUT/"candidate/train.tsv"
    if digest(train)!=manifest["files"]["train"]:
        raise ValueError("Training release changed")
    v2=PROJECT/"results/pairs_v2/train.tsv"
    original=json.loads((OUT/"v2_lineage.json").read_text())
    if digest(v2)!=original["sha256"]["train"]:
        raise ValueError("Historical training data changed")
    data=benchmark("tune")
    policies={}
    for name,path,tier in (("v2",PROJECT/"results/pairs_v2/train.tsv",1),("revised_1",train,1),
                           ("revised_1_2",train,2)):
        directory=OUT/name
        directory.mkdir(exist_ok=True)
        require_manifest(directory,dict(train=digest(path),max_tier=tier,min_similarity=.58,
            split=digest(OUT/"source_split.csv"),tune=digest(OUT/"tune.tsv"),
            code=digest(PROJECT/"modeling/models/statistical_lm.py"),
            alignment=digest(PROJECT/"modeling/features.py")))
        checkpoint=directory/"stat.pkl.gz"
        # Use the same lower bound for all policies so the tier-2 arm actually receives tier-2 pairs.
        model=train_statistical_lm(path,checkpoint,directory/"work",workers=3,chunk_size=200000,
                                   min_sim=.58,max_tier=tier)
        policies[name]=measure(model.predict,data)
        reloaded=StatisticalLMTransliterator.load(checkpoint)
        for row in data[:10]:
            if model.predict(row["Franco"])!=reloaded.predict(row["Franco"]):
                raise ValueError("Checkpoint roundtrip failed")
        del model,reloaded
    publish("policy_comparison.json",dict(scores=policies,selected=min(policies,key=lambda p:policies[p]["all"]["CER"])))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["incumbent","compare"])
    args=parser.parse_args()
    (incumbent if args.stage=="incumbent" else compare)()
