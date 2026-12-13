"""Clean and review paired Egyptian Arabizi records using Python's standard library."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import multiprocessing
from itertools import islice
import random
import re
import time
import tempfile
import shutil
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

csv.field_size_limit(2**31 - 1)
PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "results"
SEED = 261127
FIELDS = ["ID", "Franco", "Egyptian", "franco_start", "franco_end", "egyptian_start",
          "egyptian_end", "status"]
WORD = re.compile(r"[^\W_]+", re.UNICODE)
# Keep clauses intact, including their final punctuation.
CLAUSE = re.compile(r"[^\n\r.!?؟؛;،,]+(?:[.!?؟؛;،,]+|$)?")
LATIN = re.compile("[a-zA-Z]")
ARABIC = re.compile("[ء-غف-ي]")
DIGRAPH_MAP = {
    "kh": "X", "gh": "G", "sh": "S", "ch": "S", "th": "t",
    "dh": "d", "ph": "f", "ee": "y", "oo": "w",
}
DIGRAPHS = re.compile("|".join(DIGRAPH_MAP))
AR_MAP = str.maketrans({
    "ب": "b", "ت": "t", "ث": "t", "ج": "g", "ح": "H", "خ": "X",
    "د": "d", "ذ": "d", "ر": "r", "ز": "z", "س": "s", "ش": "S",
    "ص": "s", "ض": "d", "ط": "t", "ظ": "z", "ع": "E", "غ": "G",
    "ف": "f", "ق": "Q", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    "ه": "h", "و": "w", "ي": "y", "ى": "y", "ة": "", "ء": "Q",
    "ؤ": "Q", "ئ": "Q", "أ": "", "إ": "", "آ": "", "ا": "",
})
FR_MAP = str.maketrans({
    "2": "Q", "3": "E", "5": "X", "7": "H", "8": "G", "9": "s",
    "q": "Q", "j": "g", "a": "", "e": "", "i": "", "o": "", "u": "",
})
REPEAT = re.compile(r"(.)\1+")
ALIASES = {}
CHAR_RULES = {}
CHAR_PATTERN = None


def records(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["ID", "Franco", "Egyptian"]:
            raise ValueError(f"Unexpected input columns: {reader.fieldnames}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV record at line {reader.line_num}")
            yield row


def writer(stack, path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    return w


def group(text):
    return hashlib.blake2b(" ".join(text.casefold().split()).encode(), digest_size=16).hexdigest()


def prepare(path):
    """Select distinct records for development and independent human review."""
    # Bottom-k hash sampling per stratum. A duplicate text has a single split and priority.
    import heapq
    buckets = defaultdict(list)
    for r in records(path):
        f, a = r["Franco"], r["Egyptian"]
        if not f.strip() or not a.strip():
            continue
        key = group(f)
        rank = int(key, 16)
        split = "development" if rank % 2 else "reserved"
        bucket = buckets[split, len(f) >= 1000, f.count("\n") == a.count("\n"), bool(ARABIC.search(f))]
        if len(bucket) >= 100 and rank >= -bucket[0][0]:
            continue
        if any(entry[1] == key for entry in bucket):
            continue
        entry = (-rank, key, r["ID"], r)
        if len(bucket) == 100:
            heapq.heapreplace(bucket, entry)
        else:
            heapq.heappush(bucket, entry)
    with ExitStack() as stack:
        w = writer(stack, ROOT/"review/reference.csv", ["ID","Franco","Egyptian","split","group","label","spans","reviewer"])
        for split in ("development","reserved"):
            pools = [sorted(v, reverse=True) for k,v in sorted(buckets.items()) if k[0] == split]
            used = set()
            for i in range(100):
                for pool in pools:
                    if i >= len(pool):
                        continue
                    _, key, _, r = pool[i]
                    if key in used:
                        continue
                    used.add(key)
                    w.writerow(dict(r, split=split, group=key, label="", spans="", reviewer=""))
                    if len(used) == 100:
                        break
                if len(used) == 100:
                    break
            if len(used) != 100:
                raise ValueError("Insufficient distinct source texts")


@lru_cache(maxsize=250000)
def sound(word):
    w = word.casefold()
    if w.isdecimal():
        return "#" + "".join(str(int(c)) for c in w)
    w = ALIASES.get(w, w)
    if CHAR_PATTERN:
        w = CHAR_PATTERN.sub(lambda m: CHAR_RULES[m[0]], w)
    w = DIGRAPHS.sub(lambda m: DIGRAPH_MAP[m[0]], w).translate(FR_MAP).translate(AR_MAP)
    # A vowel-only token still occupies a place in the sequence.
    return REPEAT.sub(r"\1", w) or "~"


def units(text):
    result = []
    for m in CLAUSE.finditer(text):
        s = m[0].strip()
        if not s:
            continue
        words = WORD.findall(s)
        if words:
            start = m.start() + len(m[0]) - len(m[0].lstrip())
            result.append((start, start + len(s), tuple(sound(w) for w in words)))
    return result


def word_groups(source_keys, target_keys):
    """Return word offsets for complete monotonic 1:1, 2:1 or 1:2 matches."""
    i = j = 0
    groups = []
    while i < len(source_keys) and j < len(target_keys):
        start_i, start_j = i, j
        x, y = source_keys[i], target_keys[j]
        if x == y:
            i += 1
            j += 1
        elif i + 1 < len(source_keys) and x + source_keys[i + 1] == y:
            i += 2
            j += 1
        elif j + 1 < len(target_keys) and x == y + target_keys[j + 1]:
            i += 1
            j += 2
        else:
            return None
        groups.append((start_i, i, start_j, j))
    if i == len(source_keys) and j == len(target_keys):
        return groups
    return None


def cuts_word(text, start, end):
    # A full stop can occur inside a decimal, a domain name, or an abbreviation.
    # Do not export a clause that drops one side of such a token.
    return ((start >= 2 and text[start-1] == "." and text[start-2].isalnum()
             and text[start].isalnum()) or
            (end < len(text) and end >= 2 and text[end-1] == "."
             and text[end-2].isalnum() and text[end].isalnum()))


def converted_passage(raw_f, raw_a, span):
    s,e,t,u = span
    if cuts_word(raw_f,s,e) or cuts_word(raw_a,t,u):
        return False
    source = WORD.findall(raw_f[s:e])
    target = WORD.findall(raw_a[t:u])
    groups = word_groups([sound(w) for w in source], [sound(w) for w in target])
    if groups is None:
        return False
    changes = 0
    for i, end_i, j, end_j in groups:
        x, y = "".join(source[i:end_i]), "".join(target[j:end_j])
        if LATIN.search(x) and not ARABIC.search(x) and ARABIC.search(y) and not LATIN.search(y):
            changes += 1
    return changes >= 2



def align(raw_f, raw_a):
    """Return corresponding passage offsets in the original Franco and Egyptian text."""
    f, a = units(raw_f), units(raw_a)
    # Index complete phonetic sequences for up to three adjacent clauses.
    # Boundaries may differ between scripts. Validate word order and legal joins
    # before consuming a candidate, even when the concatenated keys agree.
    def windows(items):
        keys = ["".join(words) for _, _, words in items]
        for pos in range(len(items)):
            key = ""
            for end in range(pos, min(pos+3, len(items))):
                key += keys[end]
                yield pos, end+1, key

    targets = {}
    for j, end, key in windows(a):
        if len(key) >= 8:
            targets[key] = (j,end) if key not in targets else None
    candidates = defaultdict(list)
    for i, end, key in windows(f):
        location = targets.get(key)
        if location:
            candidates[i].append((end,*location))
    hits = []
    i = floor = 0
    while i < len(f):
        choice = None
        for end,j,next_a in reversed(candidates.get(i,())):
            if j < floor:
                continue
            fw = tuple(w for unit in f[i:end] for w in unit[2])
            aw = tuple(w for unit in a[j:next_a] for w in unit[2])
            if min(len(fw),len(aw)) >= 3 and word_groups(fw, aw) is not None:
                choice = end,j,next_a
                break
        if choice is None:
            i += 1
            continue
        end,j,next_a = choice
        fs, fe = f[i][0], f[end-1][1]
        ars, ae = a[j][0], a[next_a-1][1]
        if LATIN.search(raw_f[fs:fe]) and ARABIC.search(raw_a[ars:ae]):
            if hits and hits[-1][4:] == (i,j) and not raw_f[hits[-1][1]:fs].strip() and not raw_a[hits[-1][3]:ars].strip():
                fs, _, ars, _, _, _ = hits.pop()
            hits.append((fs,fe,ars,ae,end,next_a))
            floor = next_a
        i = end
    return [h[:4] for h in hits if converted_passage(raw_f,raw_a,h[:4])]


def reference():
    with (ROOT/"review/reference.csv").open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    if len({r["ID"] for r in rows}) != len(rows) or len({r["group"] for r in rows}) != len(rows):
        raise ValueError("Duplicate reference ID or source group")
    for r in rows:
        if group(r["Franco"]) != r["group"] or r["split"] not in {"reserved","development"}:
            raise ValueError(f"Invalid reference group or split for {r['ID']}")
    return rows


def reviewed(r):
    label = r["label"]
    if not label:
        return None
    if not r["reviewer"].strip():
        raise ValueError(f"Missing reviewer for {r['ID']}")
    if label == "FULL_MATCH":
        return [(0,len(r["Franco"]),0,len(r["Egyptian"]))]
    if label in {"WRONG","UNCLEAR"}:
        return []
    if label != "PARTIAL_MATCH":
        raise ValueError(f"Unknown label {label}")
    spans = json.loads(r["spans"])
    pf = pa = 0
    for s,e,t,u in spans:
        if any(type(i) is not int for i in (s,e,t,u)):
            raise ValueError("Offsets must be integers")
        if not (pf <= s < e <= len(r["Franco"]) and pa <= t < u <= len(r["Egyptian"])):
            raise ValueError(f"Invalid spans for {r['ID']}")
        pf,pa = e,u
    if not spans:
        raise ValueError("A partial match needs at least one span")
    return spans


def learn(ref):
    """Fit spelling rules using labeled passages from the development split."""
    # Learn alternate word forms from unambiguous equal-token reviewed spans.
    # Repeated votes from distinct records guard against shifted token boundaries.
    votes = defaultdict(lambda: defaultdict(set))
    for r in ref:
        if r["split"] != "development":
            continue
        for s,e,t,u in reviewed(r) or []:
            f = WORD.findall(r["Franco"][s:e].casefold())
            a = WORD.findall(r["Egyptian"][t:u])
            if len(f)==len(a):
                for x,y in zip(f,a):
                    if LATIN.search(x) and ARABIC.search(y):
                        votes[x][y].add(r['ID'])
    ALIASES.clear()
    for x, variants in votes.items():
        if len(variants)==1:
            y, ids = next(iter(variants.items()))
            if len(ids)>=2:
                ALIASES[x] = y
    # Induce short residual grapheme replacements from corroborated word pairs.
    # Apply a rule only when its residual context is present in a new token.
    global CHAR_PATTERN
    CHAR_RULES.clear()
    CHAR_PATTERN = None
    sound.cache_clear()
    proposals = defaultdict(lambda: defaultdict(set))
    for x, variants in votes.items():
        if len(variants) != 1:
            continue
        y = next(iter(variants))
        if not x.isascii() or not x.isalpha():
            continue
        # Find one Arabic letter aligned to a short Latin cluster, keeping
        # already equivalent pronunciations on either side as anchors.
        for left in range(min(len(x),len(y))):
            if sound(x[:left]) != sound(y[:left]):
                continue
            right = len(y)-left-1
            if right <= 0 or sound(x[-right:]) != sound(y[-right:]):
                continue
            src, dst = x[left:-right], y[left]
            if 2 <= len(src) <= 3 and sound(src) != sound(dst):
                proposals[src][dst].add(x)
    for src, variants in proposals.items():
        if len(variants) == 1:
            dst, words = next(iter(variants.items()))
            if len(words) >= 3:
                CHAR_RULES[src] = dst
    if CHAR_RULES:
        CHAR_PATTERN = re.compile("|".join(sorted(CHAR_RULES,key=len,reverse=True)))
    sound.cache_clear()


def pair(r, span, status):
    s,e,t,u = span
    return dict(zip(FIELDS,(r["ID"],r["Franco"][s:e],r["Egyptian"][t:u],s,e,t,u,status)))


def batch_align(rows):
    return [(r,align(r["Franco"],r["Egyptian"])) for r in rows]


def aligned_records(path, workers, pool):
    stream = records(path)
    while True:
        # Keep a bounded number of raw multiline records in flight.
        batches = [list(islice(stream, 96)) for _ in range(2*workers)]
        if not batches[0]:
            break
        for batch in pool.map(batch_align, [b for b in batches if b]):
            yield from batch


def fingerprint(rows, fields):
    digest = hashlib.sha256()
    for r in rows:
        digest.update(json.dumps([str(r[k]) for k in fields],ensure_ascii=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def clean(path, workers, candidate_stream=None):
    """Extract candidate pairs, record unmatched regions and draw an audit sample."""
    ref = reference()
    learn(ref)
    (ROOT/"diagnostics").mkdir(parents=True, exist_ok=True)
    (ROOT/"diagnostics/mapping.json").write_text(json.dumps({"forms": ALIASES, "characters": CHAR_RULES}, ensure_ascii=False, indent=2)+"\n")
    reference_groups = {r["group"] for r in ref}
    reference_rows = {r["ID"]:r for r in ref}
    rng = random.Random(SEED)
    audit, counts = [], Counter()
    started = time.monotonic()
    with ExitStack() as stack:
        pairs = writer(stack, ROOT/"pairs/provisional_pairs.csv", FIELDS)
        verified = writer(stack, ROOT/"pairs/verified_pairs.csv", FIELDS+["split"])
        gaps = writer(stack, ROOT/"diagnostics/review_queue.csv", ["ID","franco_start","franco_end","egyptian_start","egyptian_end"])
        for r in ref:
            for span in reviewed(r) or []:
                verified.writerow(dict(pair(r,span,"human_verified"), split=r["split"]))
                counts["verified_pairs"] += 1
        if candidate_stream is None:
            pool = stack.enter_context(multiprocessing.get_context("fork").Pool(workers))
            candidate_stream = aligned_records(path,workers,pool)
        for r,result in candidate_stream:
            counts["input_records"] += 1
            f,a = r["Franco"],r["Egyptian"]
            reference_row = reference_rows.pop(r["ID"], None)
            if reference_row and (reference_row["Franco"] != f or reference_row["Egyptian"] != a):
                raise ValueError(f"Reference text changed for {r['ID']}")
            excluded = bool(result) and group(f) in reference_groups
            fs = ars = 0
            for s,e,t,u in result + [(len(f),len(f),len(a),len(a))]:
                if f[fs:s].strip() or a[ars:t].strip():
                    gaps.writerow(dict(zip(gaps.fieldnames,(r["ID"],fs,s,ars,t))))
                    counts["review_regions"] += 1
                if e > s:
                    p = pair(r,(s,e,t,u),"automatic_provisional")
                    pairs.writerow(p)
                    counts["automatic_pairs"] += 1
                    if not excluded:
                        counts["audit_population"] += 1
                        n = counts["audit_population"]
                        if n <= 200:
                            audit.append(p)
                        else:
                            idx = rng.randrange(n)
                            if idx < 200:
                                audit[idx] = p
                fs,ars = e,u
            if not result:
                counts["records_without_candidates"] += 1
            elif len(result)==1 and f.strip()==f[result[0][0]:result[0][1]] and a.strip()==a[result[0][2]:result[0][3]]:
                counts["whole_paragraphs"] += 1
            else:
                counts["partial_records"] += 1
            if counts["input_records"] % 50000 == 0:
                print(dict(counts),flush=True)
        w = writer(stack,ROOT/"review/audit.csv",FIELDS+["correct","reviewer"])
        w.writerows(audit)
    if reference_rows:
        raise ValueError("Reference IDs missing from input")
    counts["reference_digest"] = fingerprint(ref,["ID","Franco","Egyptian","group","split"])
    counts["audit_digest"] = fingerprint(audit,FIELDS)
    counts["verified_pairs"] += 0
    counts["partial_passages"] = counts["automatic_pairs"] - counts["whole_paragraphs"]
    counts["learned_character_rules"] = len(CHAR_RULES)
    counts["learned_forms"] = len(ALIASES)
    counts["elapsed_seconds"] = round(time.monotonic()-started)
    with path.open("rb") as f:
        counts["source_sha256"] = hashlib.file_digest(f,"sha256").hexdigest()
    (ROOT/"diagnostics/counts.json").write_text(json.dumps(counts,indent=2)+"\n")


def read_csv(name):
    with (ROOT/name).open(encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def audit_decisions(rows):
    n = ok = 0
    for r in rows:
        value = r["correct"].strip().lower()
        if value:
            if value not in {"yes","no"}:
                raise ValueError("Audit decisions require yes or no")
            n += 1
            ok += value == "yes"
    return ok,n


def reserved_candidates():
    # Only create a fresh sheet. Repeated evaluation preserves annotations.
    path = ROOT/"review/reserved_pairs.csv"
    if path.exists():
        return
    with ExitStack() as stack:
        w = writer(stack,path,FIELDS+["correct","reviewer"])
        for r in reference():
            if r["split"] == "reserved":
                for span in align(r["Franco"],r["Egyptian"]):
                    w.writerow(pair(r,span,"automatic_provisional"))


def evaluate():
    """Score human judgments and export the passages that reviewers confirmed."""
    global CHAR_PATTERN
    ref = reference()
    model = json.loads((ROOT/"diagnostics/mapping.json").read_text())
    ALIASES.clear()
    ALIASES.update(model["forms"])
    CHAR_RULES.clear()
    CHAR_RULES.update(model["characters"])
    CHAR_PATTERN = re.compile("|".join(sorted(CHAR_RULES,key=len,reverse=True))) if CHAR_RULES else None
    sound.cache_clear()
    manifest = json.loads((ROOT/"diagnostics/counts.json").read_text())
    if fingerprint(ref,["ID","Franco","Egyptian","group","split"]) != manifest["reference_digest"]:
        raise ValueError("Reference records changed since cleaning")
    reserved_candidates()
    decisions = list(read_csv("review/reserved_pairs.csv"))
    expected = (pair(r,span,"automatic_provisional") for r in ref if r["split"] == "reserved"
                for span in align(r["Franco"],r["Egyptian"]))
    if fingerprint(expected,FIELDS) != fingerprint(decisions,FIELDS):
        raise ValueError("Reserved candidate rows changed since cleaning")
    yes, total = audit_decisions(decisions)
    by_id = defaultdict(list)
    for decision in decisions:
        by_id[decision["ID"]].append(decision)
    scores = Counter()
    for r in ref:
        if r["split"] != "reserved":
            continue
        spans = reviewed(r)
        if spans is None:
            continue
        scores["labeled_records"] += 1
        if r["label"] == "UNCLEAR":
            scores["unclear_records"] += 1
            continue
        predicted = by_id[r["ID"]]
        if any(not p["correct"].strip() for p in predicted):
            continue
        scores["recovery_scored_records"] += 1
        for s,e,t,u in spans:
            scores["verified_characters"] += e-s+u-t
        for decision in predicted:
            if decision["correct"].strip().lower() != "yes":
                continue
            s,e,t,u = (int(decision[k]) for k in FIELDS[3:7])
            for gs,ge,gt,gu in spans:
                fc = max(0,min(e,ge)-max(s,gs))
                ac = max(0,min(u,gu)-max(t,gt))
                if fc and ac:
                    scores["covered_characters"] += fc+ac
    metrics = dict(scores)
    metrics.update(reserved_reviewed_pairs=total, reserved_correct_pairs=yes,
                   reserved_candidate_count=len(decisions),
                   reserved_pair_precision=yes/total if total else None)
    metrics["reserved_character_coverage"] = (scores["covered_characters"]/scores["verified_characters"]
                                                if scores["verified_characters"] else None)
    audit = list(read_csv("review/audit.csv"))
    if fingerprint(audit,FIELDS) != manifest["audit_digest"]:
        raise ValueError("Audit sample changed since cleaning")
    ok, n = audit_decisions(audit)
    metrics.update(audit_size=len(audit), audit_reviewed=n, audit_correct=ok,
                   audit_precision=ok/n if n else None, audit_target_met=n==200 and ok>=196)
    if n:
        z = 1.96
        p = ok/n
        mid = p + z*z/(2*n)
        radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
        metrics["audit_precision_wilson95"] = [(mid-radius)/(1+z*z/n),(mid+radius)/(1+z*z/n)]
    with ExitStack() as stack:
        verified = writer(stack, ROOT/"pairs/verified_pairs.tmp", FIELDS+["split"])
        seen = set()
        for r in ref:
            for span in reviewed(r) or []:
                p = pair(r,span,"human_verified")
                seen.add((p["ID"], *span))
                verified.writerow(dict(p,split=r["split"]))
        for split, rows in (("reserved",decisions),("audit",audit)):
            for r in rows:
                key = (r["ID"], *(int(r[k]) for k in FIELDS[3:7]))
                if r["correct"].strip().lower() == "yes" and key not in seen:
                    seen.add(key)
                    p = {k:r[k] for k in FIELDS}
                    verified.writerow(dict(p,status="human_verified",split=split))
    (ROOT/"pairs/verified_pairs.tmp").replace(ROOT/"pairs/verified_pairs.csv")
    metrics["human_verified_pairs"] = len(seen)
    (ROOT/"diagnostics/evaluation.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics, indent=2))


def verify(path):
    """Reconstruct every candidate and unmatched region from the original CSV."""
    pairs = iter(read_csv("pairs/provisional_pairs.csv"))
    gaps = iter(read_csv("diagnostics/review_queue.csv"))
    row = next(pairs, None)
    gap = next(gaps, None)
    totals = Counter()
    word_lengths = Counter()
    for record in records(path):
        source, target = record["Franco"], record["Egyptian"]
        record_id = record["ID"]
        totals["input_records"] += 1
        totals["source_characters"] += len(source)
        totals["target_characters"] += len(target)
        pf = pa = 0
        while True:
            has_pair = row is not None and row["ID"] == record_id
            if has_pair:
                s,e,t,u = (int(row[k]) for k in FIELDS[3:7])
            else:
                s, t = len(source), len(target)
            if source[pf:s].strip() or target[pa:t].strip():
                location = (record_id, str(pf), str(s), str(pa), str(t))
                if not gap or tuple(gap[k] for k in ("ID", *FIELDS[3:7])) != location:
                    raise ValueError(f"Unaccounted review region in {record_id}")
                totals["review_regions"] += 1
                gap = next(gaps, None)
            if not has_pair:
                break
            if not (pf <= s < e <= len(source) and pa <= t < u <= len(target)
                    and source[s:e] == row["Franco"] and target[t:u] == row["Egyptian"]):
                raise ValueError(f"Invalid raw slice for {record_id}")
            totals["automatic_pairs"] += 1
            totals["exported_source_characters"] += e-s
            totals["exported_target_characters"] += u-t
            word_lengths[len(WORD.findall(row["Franco"]))] += 1
            pf, pa = e, u
            row = next(pairs, None)
    manifest = json.loads((ROOT/"diagnostics/counts.json").read_text())
    if row or gap or any(totals[k] != manifest.get(k, 0)
                        for k in ("input_records", "review_regions", "automatic_pairs")):
        raise ValueError("Unreconciled output rows")
    middle = (totals["automatic_pairs"] + 1) // 2
    n = 0
    for length in sorted(word_lengths):
        n += word_lengths[length]
        if n >= middle:
            totals["lower_median_source_words"] = length
            break
    (ROOT/"diagnostics/verification.json").write_text(json.dumps(totals, indent=2)+"\n")
    print(f"Verified both raw slices for {totals['automatic_pairs']:,} provisional pairs "
          f"and reconciled {totals['review_regions']:,} review regions.")


def main():
    global ROOT
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="prepare draws a review sample, clean extracts pairs, verify checks source offsets, "
               "and evaluate scores saved judgments. See README.md for the review workflow.",
    )
    parser.add_argument("action", choices=["prepare", "clean", "evaluate", "verify"])
    parser.add_argument("--input", type=Path, default=PROJECT / "dataset.csv")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    ROOT = args.output
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT/".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "evaluate":
            evaluate()
            return
        if args.action == "verify":
            verify(args.input)
            return
        destination = ROOT
        existing = "review/reference.csv" if args.action == "prepare" else "review/audit.csv"
        if (destination/existing).exists():
            parser.error(f"{existing} already exists. Use a fresh output directory.")
        # Keep incomplete runs out of the deliverables. Publish the manifest last.
        with tempfile.TemporaryDirectory(dir=destination) as work:
            ROOT = Path(work)
            if args.action == "prepare":
                prepare(args.input)
            else:
                (ROOT/"review").mkdir()
                shutil.copyfile(destination/"review/reference.csv", ROOT/"review/reference.csv")
                clean(args.input, args.workers)
            files = (p for p in ROOT.rglob("*") if p.is_file())
            for artifact in sorted(files, key=lambda p: p.name == "counts.json"):
                if artifact.name == "reference.csv" and args.action == "clean":
                    continue
                target = destination / artifact.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                artifact.replace(target)
        ROOT = destination


if __name__ == "__main__":
    main()
