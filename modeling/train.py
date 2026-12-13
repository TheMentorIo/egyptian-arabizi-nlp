"""Train, evaluate, or run the CPU transliteration baselines from the project root."""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from cleaning.legacy_v1 import group, records, sound, word_groups

OUT = PROJECT / "results/modeling"
PAIRS = PROJECT / "results/pairs/provisional_pairs.csv"
TOKENS = re.compile(r"[a-zA-Z0-9]+(?:['\u2019][a-zA-Z0-9]+)*|[^\W_]+|[^\w\s]|_", re.UNICODE)
WORD = re.compile(r"(?:[a-zA-Z0-9]+(?:['\u2019][a-zA-Z0-9]+)*|[^\W_]+)\Z", re.UNICODE)
ARABIC = re.compile("[ء-ي]")
LATIN = re.compile("[a-z]", re.I)
MODES = ("word", "character", "combined")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def split():
    review_ids = {r["ID"] for file in ("reference.csv", "audit.csv")
                  for r in rows(PROJECT / "results/review" / file)}
    groups = {}
    review_groups = set()
    for r in records(PROJECT / "dataset.csv"):
        key = group(r["Franco"])
        groups[r["ID"]] = key
        if r["ID"] in review_ids:
            review_groups.add(key)
    with (OUT / "source_split.tmp").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "source_group", "split"])
        for record_id, key in groups.items():
            partition = "review" if key in review_groups else (
                "development" if int(key, 16) % 20 == 0 else "train")
            writer.writerow([record_id, key, partition])
    (OUT / "source_split.tmp").replace(OUT / "source_split.csv")


def pair_partitions():
    partitions = {r["ID"]: r["split"] for r in rows(OUT / "source_split.csv")}
    # A repeated extracted passage inherits the strictest exclusion across sources.
    blocked, development = set(), set()
    for r in rows(PAIRS):
        part = partitions[r["ID"]]
        if part == "review":
            blocked.add(group(r["Franco"]))
        elif part == "development":
            development.add(group(r["Franco"]))
    for r in rows(PAIRS):
        part, key = partitions[r["ID"]], group(r["Franco"])
        if key in blocked or (part == "train" and key in development):
            part = "excluded"
        yield part, r


def aligned_words(source, target):
    fw = [m.group().casefold() for m in TOKENS.finditer(source) if WORD.fullmatch(m.group())]
    aw = [m.group() for m in TOKENS.finditer(target) if WORD.fullmatch(m.group())]
    for i, e, j, u in word_groups([sound(w) for w in fw], [sound(w) for w in aw]) or ():
        yield " ".join(fw[i:e]), " ".join(aw[j:u])


def letters(word, target):
    """Assign each source character a target substring by monotonic dynamic programming."""
    n = len(target)
    prev = {0: 0}
    back = []
    for i, ch in enumerate(word):
        cur, parents = {}, {}
        for start, cost in prev.items():
            for end in range(start, min(start + 3, n) + 1):
                piece = target[start:end]
                if n-end > 3*(len(word)-i-1):
                    continue
                step = (0 if piece and sound(ch) == sound(piece) else
                        1 if not piece and ch in "aeiou" else 3 if not piece else 2)
                total = cost + step + max(0,len(piece)-1)
                if end not in cur or total < cur[end]:
                    cur[end], parents[end] = total, start
        prev = cur
        back.append(parents)
    if n not in prev:
        return []
    pieces = []
    for parents in reversed(back):
        start = parents[n]
        pieces.append(target[start:n])
        n = start
    return pieces[::-1]


def best(counter):
    return max(counter, key=lambda item: (counter[item],item))


def contexts(word, i):
    padded = "^" + word + "$"
    return (padded[i:i+3], padded[i+1])


def fit(votes):
    lexicon = {word:best(targets) for word,targets in votes.items()}
    emissions = defaultdict(Counter)
    for word, target in lexicon.items():
        if (not LATIN.search(word) or not ARABIC.search(target) or
                " " in word or " " in target or max(len(word),len(target)) > 28):
            continue
        for i,piece in enumerate(letters(word,target)):
            for key in contexts(word,i):
                emissions[key][piece] += votes[word][target]
    return {"words":lexicon, "characters":{k:best(v) for k,v in emissions.items()}}


def predictor(model, mode):
    words, chars = model["words"], model["characters"]

    @lru_cache(maxsize=100000)
    def convert(word):
        if mode != "character" and word in words:
            return words[word]
        if mode == "word" or not LATIN.search(word):
            return word
        out = []
        for i,ch in enumerate(word):
            tri, single = contexts(word,i)
            out.append(chars.get(tri,chars.get(single,ch)))
        return "".join(out)

    def predict(source):
        spans = list(TOKENS.finditer(source))
        parts, end, i = [], 0, 0
        while i < len(spans):
            token = spans[i]
            parts.append(source[end:token.start()])
            word = token.group().casefold()
            end = token.end()
            if WORD.fullmatch(word):
                if mode != "character" and i+1 < len(spans):
                    if source[end:spans[i+1].start()].isspace():
                        two = word + " " + spans[i+1].group().casefold()
                        if two in words:
                            parts.append(words[two])
                            end = spans[i+1].end()
                            i += 2
                            continue
                    elif (
                        i + 2 < len(spans)
                        and spans[i+1].group() == "-"
                        and source[end:spans[i+1].start()] == ""
                        and source[spans[i+1].end():spans[i+2].start()] == ""
                    ):
                        two = word + " " + spans[i+2].group().casefold()
                        if two in words:
                            parts.append(words[two])
                            end = spans[i+2].end()
                            i += 3
                            continue
                parts.append(convert(word))
            else:
                if word == ",":
                    prev_is_digit = (
                        i > 0
                        and spans[i-1].group()[-1:].isdigit()
                        and source[spans[i-1].end():token.start()] == ""
                    )
                    next_is_digit = (
                        i + 1 < len(spans)
                        and spans[i+1].group()[:1].isdigit()
                        and source[end:spans[i+1].start()] == ""
                    )
                    parts.append("," if (prev_is_digit or next_is_digit) else "،")
                else:
                    parts.append({"?":"؟",";":"؛"}.get(word,word))
            i += 1
        return "".join(parts)+source[end:]
    return predict


def distance(a,b):
    # Myers' bit-vector edit distance, for either characters or word tokens.
    if not a:
        return len(b)
    masks = {}
    for i,x in enumerate(a):
        masks[x] = masks.get(x,0) | (1 << i)
    pos,neg,score = -1,0,len(a)
    high = 1 << (len(a)-1)
    for x in b:
        eq = masks.get(x,0)
        xv = eq | neg
        xh = (((eq & pos)+pos)^pos) | eq
        ph = neg | ~(xh|pos)
        mh = pos & xh
        score += bool(ph & high) - bool(mh & high)
        ph = (ph<<1)|1
        pos,neg = (mh<<1) | ~(xv|ph), ph & xv
    return score


def score(model, mode, dev):
    predict = predictor(model,mode)
    buckets = defaultdict(Counter)
    for _,source,target in dev:
        ref = " ".join(target.split())
        hyp = " ".join(predict(source).split())
        w = len(source.split())
        stats = dict(pairs=1,exact=int(ref==hyp),characters=len(ref),words=len(ref.split()),
                     char_errors=distance(ref,hyp),word_errors=distance(ref.split(),hyp.split()))
        for bucket in ("all", "1–5" if w<=5 else "6–15" if w<=15 else "16+"):
            buckets[bucket].update(stats)
    return {k:dict(pairs=v["pairs"],CER=v["char_errors"]/v["characters"],
        WER=v["word_errors"]/v["words"],exact_match=v["exact"]/v["pairs"]) for k,v in buckets.items()}


def run():
    votes = defaultdict(Counter)
    dev, counts = [], Counter()
    for partition,r in pair_partitions():
        counts[partition] += 1
        if partition == "development":
            dev.append((r["ID"],r["Franco"],r["Egyptian"]))
        elif partition == "train":
            for word,target in aligned_words(r["Franco"],r["Egyptian"]):
                votes[word][target] += 1
    if not dev or not votes:
        raise ValueError("Both training and development data are required.")
    print("Split complete", dict(counts), flush=True)
    model = fit(votes)
    report = {"pairs":dict(counts),"development_sources":len({r[0] for r in dev}),"scores":{}}
    for mode in MODES:
        report["scores"][mode] = score(model, mode, dev)
        print(mode,report["scores"][mode]["all"],flush=True)
    model["selected"] = min(MODES,key=lambda m:report["scores"][m]["all"]["CER"])
    report["selected"] = model["selected"]
    for name,obj in (("baseline.json",model),("scores.json",report)):
        temp = OUT / (name+".tmp")
        temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2 if name=="scores.json" else None))
        temp.replace(OUT/name)


def heldout_trie(partitions):
    """Index token sequences so embedded evaluation passages can be detected in raw text."""
    trie = {}
    for row in rows(PAIRS):
        if partitions[row["ID"]][0] == "train":
            continue
        node = trie
        for token in TOKENS.findall(row["Franco"].casefold()):
            node = node.setdefault(token, {})
        node[None] = True
    return trie


def contains_heldout(tokens, trie):
    for start, token in enumerate(tokens):
        node = trie.get(token)
        end = start + 1
        while node is not None:
            if None in node:
                return True
            if end == len(tokens):
                break
            node = node.get(tokens[end])
            end += 1
    return False


def new_spellings(source_tokens, target, known):
    """One vote per new source form when its phonetic key has a single Arabic spelling here."""
    unknown = {w for w in source_tokens if len(w) > 1 and w not in known
               and w.isascii() and w.isalnum() and LATIN.search(w)}
    by_sound = defaultdict(list)
    for w in unknown:
        key = sound(w)
        if len(key) >= 2:
            by_sound[key].append(w)
    if not by_sound:
        return
    targets = defaultdict(set)
    for arabic in set(WORD_SCAN.findall(target)):
        if ARABIC.search(arabic):
            key = sound(arabic)
            if key in by_sound:
                targets[key].add(arabic)
    for key, options in targets.items():
        if len(options) == 1:
            spelling, = options
            for word in by_sound[key]:
                yield word, spelling


WORD_SCAN = re.compile(r"[^\W_]+")


def baseline_digest():
    with (OUT/"baseline.json").open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def expand():
    expected_hash = json.loads((PROJECT/"results/diagnostics/counts.json").read_text())["source_sha256"]
    with (PROJECT/"dataset.csv").open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != expected_hash:
            raise ValueError("Raw CSV differs from the source used for this experiment.")
    model = json.loads((OUT/"baseline.json").read_text())
    partitions = {r["ID"]:(r["split"],r["source_group"]) for r in rows(OUT/"source_split.csv")}
    trie = heldout_trie(partitions)
    seen = set()
    counts = Counter()
    votes = defaultdict(Counter)
    for row in records(PROJECT/"dataset.csv"):
        counts["raw_records_scanned"] += 1
        part, key = partitions[row["ID"]]
        if part != "train" or key in seen:
            continue
        seen.add(key)
        tokens = TOKENS.findall(row["Franco"].casefold())
        if contains_heldout(tokens,trie):
            counts["blocked_for_passage_overlap"] += 1
            continue
        counts["eligible_training_paragraphs"] += 1
        found = False
        for word, target in new_spellings(tokens,row["Egyptian"],model["words"]):
            votes[word][target] += 1
            found = True
        counts["paragraphs_casting_votes"] += found
    additions = {}
    for word, options in votes.items():
        target = best(options)
        if options[target] >= 2 and options[target] / options.total() >= 0.8:
            additions[word] = target
    counts["added_word_forms"] = len(additions)
    print("Raw-data pass:",dict(counts),flush=True)
    dev = [(r["ID"],r["Franco"],r["Egyptian"]) for part,r in pair_partitions() if part=="development"]
    baseline = score(model,model["selected"],dev)
    original_scores = json.loads((OUT/"scores.json").read_text())
    if baseline != original_scores["scores"][model["selected"]]:
        raise ValueError("Baseline scores on this split differ from the saved experiment")
    model["words"].update(additions)
    expanded = score(model,model["selected"],dev)
    use_expanded = expanded["all"]["CER"] < baseline["all"]["CER"]
    checkpoint = {"base_sha256":baseline_digest(),"selected":use_expanded,"words":additions}
    report = {"counts":dict(counts),"baseline":baseline,"expanded":expanded,
              "selected":"expanded" if use_expanded else "baseline"}
    for name,obj in (("raw_vocabulary.json",checkpoint),("raw_scores.json",report)):
        temp = OUT/(name+".tmp")
        temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2 if name=="raw_scores.json" else None))
        temp.replace(OUT/name)
    print("Expanded development scores:",expanded["all"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("split","train","expand","predict"))
    parser.add_argument("text",nargs="?")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action == "split":
        split()
    elif args.action == "train":
        run()
    elif args.action == "expand":
        expand()
    else:
        if args.text is None:
            parser.error("Supply a Franco sentence.")
        model = json.loads((OUT/"baseline.json").read_text())
        extra = OUT/"raw_vocabulary.json"
        if extra.exists():
            expansion = json.loads(extra.read_text())
            if expansion["selected"] and expansion["base_sha256"] == baseline_digest():
                model["words"].update(expansion["words"])
        print(predictor(model,model["selected"])(args.text))


if __name__ == "__main__":
    main()
