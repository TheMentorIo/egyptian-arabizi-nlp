"""Compare early and document-balanced BiGRU sampling on the validated winning release."""
import csv
import json
import random
from collections import Counter, deque
from itertools import groupby
from pathlib import Path

from experiments.data_validation.data_validation import PROJECT, OUT, digest, publish
from experiments.data_validation.partitions import entries
from experiments.data_validation.release import require_manifest
from experiments.data_validation.cleaning_comparison import benchmark,measure
from modeling.features import CharVocab
from modeling.neural_data import neural_words

SEED=261208


def samples(rows, target, balanced, cap, allowed):
    rng=random.Random(SEED)
    counts=Counter()
    picked=[]
    buckets=[]
    doc_count=0
    for rid,document in groupby(rows,key=lambda r:r["ID"]):
        if rid not in allowed:
            raise ValueError(f"Unexpected neural parent {rid}")
        pool=[]
        seen=0
        for row in document:
            if row["tier"]!="1" or float(row["sim"])<.88:
                continue
            if balanced:
                # Reservoir sample two passages per parent before word alignment.
                seen+=1
                if len(pool)<2:
                    pool.append(row)
                else:
                    index=rng.randrange(seen)
                    if index<2:
                        pool[index]=row
                continue
            for fp,ctx,ap in neural_words(row["Franco"],row["Egyptian"]):
                if counts[fp,ap]<cap:
                    counts[fp,ap]+=1
                    picked.append((fp,ctx,ap,rid,row["Franco"],row["Egyptian"]))
                    if len(picked)==target:
                        return picked
        if balanced and pool:
            # Keep a seeded reservoir of documents across the entire training file.
            doc_count+=1
            if len(buckets)<max(1,target//4):
                buckets.append((rid,pool))
            else:
                j=rng.randrange(doc_count)
                if j<len(buckets):
                    buckets[j]=(rid,pool)
    if balanced:
        candidates=[]
        for rid,pool in buckets:
            words=[(fp,ctx,ap,rid,row["Franco"],row["Egyptian"]) for row in pool
                   for fp,ctx,ap in neural_words(row["Franco"],row["Egyptian"])]
            rng.shuffle(words)
            if words:
                candidates.append(words)
        rng.shuffle(candidates)
        active=deque(candidates)
        while active and len(picked)<target:
            words=active.popleft()
            while words:
                item=words.pop()
                key=item[0],item[2]
                if counts[key]<cap:
                    counts[key]+=1
                    picked.append(item)
                    break
            if words:
                active.append(words)
    if len(picked)!=target:
        raise ValueError(f"Only {len(picked)} of {target} eligible neural examples")
    return picked


def prepare(directory,train,val):
    chars=Counter()
    for fp,ctx,ap,*_ in train:
        chars.update(fp+ctx.replace("<W>","").replace("</W>","")+ap)
    vocab=CharVocab([c for c,n in sorted(chars.items()) if n>=5])
    for name,rows in (("train",train),("val",val)):
        with (directory/(name+"_neural.tsv")).open("w",newline="") as f:
            w=csv.writer(f,delimiter="\t")
            w.writerow(["franco","context","arabic","ID","parent_franco","parent_egyptian"])
            w.writerows(rows)
    (directory/"vocab.json").write_text(json.dumps({"itos":vocab.state_dict()}))
    return dict(examples=len(train),parents=len({r[3] for r in train}),forms=len({r[0] for r in train}))


def paired_interval(before, after, replicates=1000):
    if before.keys()!=after.keys() or any(before[k][1]!=after[k][1] for k in before):
        raise ValueError("Mismatched evaluation documents")
    import numpy as np
    rng=np.random.default_rng(SEED)
    delta=np.array([after[k][0]-before[k][0] for k in before])
    lengths=np.array([before[k][1] for k in before])
    samples=[]
    for _ in range(replicates):
        ix=rng.integers(0,len(delta),size=len(delta))
        samples.append(float(delta[ix].sum()/lengths[ix].sum()))
    return np.quantile(samples,[.025,.975]).tolist()


def run():
    import torch
    from modeling.models.hybrid_decoder import HybridTransliterator
    from modeling.train_neural import train_neural
    policy=json.loads((OUT/"policy_comparison.json").read_text())["selected"]
    file=(PROJECT/"results/pairs_v2/train.tsv" if policy=="v2" else OUT/"candidate/train.tsv")
    expected=(json.loads((OUT/"v2_lineage.json").read_text())["sha256"]["train"] if policy=="v2" else
              json.loads((OUT/"candidate_release.json").read_text())["files"]["train"])
    if digest(file)!=expected:
        raise ValueError("Training artifact changed")
    with (OUT/"source_split.csv").open() as f:
        parts={r["ID"]:r["split"] for r in csv.DictReader(f)}
    allowed={rid for rid,part in parts.items() if part=="train"}
    tune=benchmark("tune")
    tune_ids={rid for rid,part in parts.items() if part=="tune"}
    val=samples(iter(tune),5000,False,70,tune_ids)
    scored={}
    incumbent=HybridTransliterator.load()
    scored["incumbent"]={"tune":measure(incumbent,tune)}
    del incumbent
    for name,n,balanced in (("first_140k",140000,False),("balanced_140k",140000,True),
                             ("balanced_560k",560000,True)):
        directory=OUT/name
        directory.mkdir(exist_ok=True)
        require_manifest(directory,dict(train=expected,policy=policy,seed=SEED,n=n,balanced=balanced,
            tune=digest(OUT/"tune.tsv"),code=digest(Path(__file__)),trainer=digest(PROJECT/"modeling/train_neural.py")))
        train=samples(entries(file),n,balanced,70,allowed)
        coverage=prepare(directory,train,val)
        del train
        torch.manual_seed(SEED)
        checkpoint=train_neural("rnn","context",directory,directory,name,epochs=8,lr=.003)
        model=HybridTransliterator.load(stat_path=OUT/policy/"stat.pkl.gz",neural_ckpt=checkpoint)
        result=measure(model,tune)
        scored[name]=dict(coverage=coverage,tune=result,checkpoint=str(checkpoint.relative_to(PROJECT)))
        del model
        publish("neural_comparison.json",scored)
    pick=min(scored,key=lambda k:scored[k]["tune"]["all"]["CER"])
    current=json.loads((OUT/"incumbent.json").read_text())
    interval=[0.,0.]
    if pick=="incumbent":
        final=current
    else:
        data=benchmark("evaluation")
        before,after={},{}
        incumbent=HybridTransliterator.load()
        if measure(incumbent,data,before)!=current:
            raise ValueError("Incumbent score did not reproduce")
        del incumbent
        model=HybridTransliterator.load(stat_path=OUT/policy/"stat.pkl.gz",neural_ckpt=PROJECT/scored[pick]["checkpoint"])
        final=measure(model,data,after)
        interval=paired_interval(before,after)
    recommended=pick if final["all"]["CER"]<current["all"]["CER"] else "incumbent"
    checkpoint_files={}
    if recommended!="incumbent":
        for role,path in (("stat",OUT/policy/"stat.pkl.gz"),("rnn",PROJECT/scored[pick]["checkpoint"]),
                          ("transformer",PROJECT/"results/models/transformer_context_best.pt"),
                          ("hybrid_config",PROJECT/"results/models/hybrid_config.json")):
            checkpoint_files[role]={"path":str(path.relative_to(PROJECT)),"sha256":digest(path)}
    publish("selection.json",dict(tuning_winner=pick,evaluation=final,incumbent=current,
            recommended=recommended,delta_cer_document_bootstrap_95=interval,checkpoints=checkpoint_files))
    progress=PROJECT/"PROGRESS.md"
    title="### Completed dataset-only model comparison"
    history=progress.read_text()
    if title in history:
        return
    policies=json.loads((OUT/"policy_comparison.json").read_text())["scores"]
    report=["",title,"","| Experiment | Tune CER |","|---|---:|"]
    report.extend(f"| Statistical {name} | {score['all']['CER']:.2%} |" for name,score in policies.items())
    report.extend(f"| Hybrid {name} | {entry['tune']['all']['CER']:.2%} |" for name,entry in scored.items())
    report.extend(["",f"Selected **{recommended}**. Evaluation CER was {final['all']['CER']:.2%} "
                      f"for the tuning winner and {current['all']['CER']:.2%} for the incumbent."])
    progress.write_text(history.rstrip()+"\n"+"\n".join(report)+"\n")


if __name__=="__main__":
    run()
