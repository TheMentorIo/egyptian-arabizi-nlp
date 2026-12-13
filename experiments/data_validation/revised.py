"""Pilot a source-traceable cleaner on frozen training documents."""
import csv
import json
import re
from collections import Counter
from itertools import groupby

from cleaning.legacy_v1 import group, records
from cleaning import clean_v2 as old
from cleaning.phonetics import EASTERN_DIGITS
from experiments.data_validation.data_validation import RAW, OUT, frozen_groups, publish


def components(text):
    """Map each nonempty line to its raw code-point range."""
    return [(m.start()+len(m[0])-len(m[0].lstrip()), m.end()-len(m[0])+len(m[0].rstrip()))
            for m in re.finditer(r"[^\r\n]+",text) if m[0].strip()]


def locate(raw, text, cursor):
    """Locate a contiguous or whitespace-joined source slice after the previous match."""
    pos = raw.find(text, cursor)
    if pos >= 0 and (not raw[cursor:pos].strip() or not any(ch in raw[cursor:pos] for ch in "\r\n")):
        return [(pos,pos+len(text))]
    if pos >= 0:
        # An identical later occurrence must not jump over an earlier wrapped one.
        limit = pos + len(text)
    else:
        limit = len(raw)
    pattern = r"\s+".join(re.escape(w) for w in text.split())
    match = re.compile(pattern).search(raw,cursor,limit)
    if not match:
        raise ValueError("Candidate is not reconstructible from its source")
    s,e = match.span()
    return [(s+m.start(),s+m.end()) for m in re.finditer(r"[^\r\n]+",raw[s:e]) if m[0].strip()]


def normalize(text):
    return " ".join(text.split())


# Four-digit years are comparatively unambiguous. Short all-digit Arabizi
# tokens can be whole words (72 = حق), and a numeral can be spelled out.
LITERAL = re.compile(r"(?<![\w’'])\d+(?:[.,٫٬]\d+)*(?![\w’'])")


def literal_numbers(text, target=False):
    # Arabic prefixes attach to literal quantities (e.g. و534).
    pattern = re.compile(r"\d+(?:[.,٫٬]\d+)*") if target else LITERAL
    return [m[0].translate(EASTERN_DIGITS).replace("٬","").replace(",","").replace("٫",".")
            for m in pattern.finditer(text) if sum(c.isdecimal() for c in m[0])>=2]


def final_check(x,y,tier):
    if not tier or normalize(x).casefold()==normalize(y).casefold():
        return False
    left,right=literal_numbers(x),literal_numbers(y,target=True)
    # Accept matching digit runs on both sides even with attached clitics/units.
    if literal_numbers(x,target=True)==right:
        return True
    if left and right and len(left)==len(right):
        return left==right
    # Short numbers can be spelled as words. Only reject an unexplained
    # numerical year in addition to the historical contradiction check.
    return [v for v in left if re.fullmatch(r"(?:19|20)\d{2}",v)] == [
        v for v in right if re.fullmatch(r"(?:19|20)\d{2}",v)]


def recover(row):
    f,a = row["Franco"],row["Egyptian"]
    fl = [f[s:e] for s,e in components(f)]
    al = [a[s:e] for s,e in components(a)]
    stats = Counter()
    def scored(left,right,method):
        out = []
        for x,y,tier,sim,tag in old._split_or_accept(left,right,method,2,stats):
            if tag.startswith("legacy"):
                tier,sim,_ = old.evaluate_pair(x,y)
            if final_check(x,y,tier):
                out.append((x,y,tier,round(sim,4),tag))
        return out
    def realign(left,right,method):
        return [p for x,y in old._align_unequal_lines(left,right) for p in scored(x,y,method)]
    if len(fl)==len(al):
        aligned = [scored(x,y,"eq_line") for x,y in zip(fl,al)]
        pairs = []
        for valid, indexes in groupby(range(len(fl)),key=lambda i:bool(aligned[i])):
            indices = list(indexes)
            if valid:
                pairs.extend(p for i in indices for p in aligned[i])
            elif 1 < len(indices) <= 80:
                lo,hi = indices[0],indices[-1]+1
                pairs.extend(realign(fl[lo:hi],al[lo:hi],"local_dp"))
    elif 0 < len(fl)<=80 and 0 < len(al)<=80:
        pairs = realign(fl,al,"dp_line")
    else:
        pairs = []
        for s,e,t,u in old.legacy_align(f,a):
            x,y=f[s:e].strip(),a[t:u].strip()
            tier,sim,_=old.evaluate_pair(x,y)
            if len(x)<=600 and final_check(x,y,tier):
                pairs.append((x,y,tier,round(sim,4),"legacy_huge"))
    fc = ac = 0
    for x,y,tier,sim,tag in pairs:
        fs,ars = locate(f,x,fc),locate(a,y,ac)
        for raw,text,spans in ((f,x,fs),(a,y,ars)):
            if normalize(" ".join(raw[s:e] for s,e in spans)) != normalize(text):
                raise ValueError("Invalid raw reconstruction")
        fc,ac = fs[-1][1],ars[-1][1]
        yield (row["ID"],normalize(x),normalize(y),tier,sim,tag,fs,ars)


def pilot():
    splits = frozen_groups()
    ids = sorted((rid for rid,(key,p) in splits.items() if p=="train"),
                 key=lambda rid: (splits[rid][0],rid))[:300]
    ids = set(ids)
    counts = Counter()
    changes = {"added":[],"removed":[]}
    changed_ids = []
    for r in records(RAW):
        if r["ID"] not in ids:
            continue
        old_pairs = {(normalize(x),normalize(y)) for x,y,*_ in old.extract_record_pairs(r)[1]}
        new = list(recover(r))
        new_pairs = {(x,y) for _,x,y,*_ in new}
        counts["records"]+=1
        counts["v2"]+=len(old_pairs)
        counts["revised"]+=len(new_pairs)
        for k,delta in (("added",new_pairs-old_pairs),("removed",old_pairs-new_pairs)):
            counts[k]+=len(delta)
            for x,y in sorted(delta):
                if len(changes[k])<30:
                    changes[k].append([r["ID"],x,y])
        if old_pairs!=new_pairs:
            changed_ids.append(r["ID"])
    if counts["records"]!=len(ids):
        raise ValueError("Incomplete pilot")
    publish("pilot.json",dict(counts=counts,examples=changes,changed_ids=changed_ids))


if __name__=="__main__":
    pilot()
