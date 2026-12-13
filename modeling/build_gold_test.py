"""Build and verify a 500-record strictly unseen gold test set (results/pairs_v2/gold_test_500.tsv)."""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.legacy_v1 import group
from cleaning.phonetics import ARABIC_RE, DIACRITICS_RE, LATIN_RE, WORD_RE, edit_distance, soft_skeleton
from modeling.features import _align_core

csv.field_size_limit(2**31 - 1)

MIXED_WORD_RE = re.compile(r"[a-zA-Z0-9][\u0621-\u064A]|[\u0621-\u064A][a-zA-Z0-9]")

# 50 curated English-as-Franco and edge-case test pairs (disjoint from train/dev).
GOLD_EDGE_50: list[tuple[str, str, str]] = [
    ("efta7 el app org delwa2ty 3al shasha", "افتح الأب أورج دلوقتي على الشاشة", "eng_franco"),
    ("el book da feeh kalam mohem gedan", "البوك ده فيه كلام مهم جداً", "eng_franco"),
    ("sagel el 7esab 3ala facebook w google", "سجل الحساب على فيسبوك وجوجل", "eng_franco"),
    ("et3alem python 3ashan tefham el barmaga", "اتعلم بايثون عشان تفهم البرمجة", "eng_franco"),
    ("el computer beta3y sha3'al kwayes awy", "الكمبيوتر بتاعي شغال كويس أوي", "eng_franco"),
    ("neset el mobile beta3y fel beet elnaharda", "نسيت الموبايل بتاعي في البيت النهاردة", "eng_franco"),
    ("el internet fel sharm saree3 bas ghaly", "الإنترنت في الشرم سريع بس غالي", "eng_franco"),
    ("shoft el 7al2a el gededa 3ala youtube", "شوفت الحلقة الجديدة على يوتيوب", "eng_franco"),
    ("b3atlak el rsalat 3al whatsapp men badry", "بعتلك الرسالات على واتساب من بدري", "eng_franco"),
    ("nazel el sora el gededa 3ala instagram", "نزل الصورة الجديدة على إنستجرام", "eng_franco"),
    ("el khabar nazel rasmy 3ala twitter embara7", "الخبر نزل رسمي على تويتر إمبارح", "eng_franco"),
    ("el dars mawgood online 3al mawqe3 beta3na", "الدرس موجود أونلاين على الموقع بتاعنا", "eng_franco"),
    ("el video dah tawel awy bas mofeed", "الفيديو ده طويل أوي بس مفيد", "eng_franco"),
    ("el server beta3 el sherka wa2e3 men el sob7", "السيرفر بتاع الشركة واقع من الصبح", "eng_franco"),
    ("laazem ne7ades el software abl ma neshtaghal", "لازم نحدث السوفتوير قبل ما نشتغل", "eng_franco"),
    ("el hardware el adeem msh haysta7mel el lo3ba", "الهاردوير القديم مش هيستحمل اللعبة", "eng_franco"),
    ("eb3at el email 3ala el 3enwan el sa7", "ابعت الإيميل على العنوان الصح", "eng_franco"),
    ("el system el geded asr3 men el awel", "السيستم الجديد أسرع من الأول", "eng_franco"),
    ("ekteb el code be taree2a monazama w wade7a", "اكتب الكود بطريقة منظمة وواضحة", "eng_franco"),
    ("efta7 el browser w edkhol 3al link da", "افتح البراوزر وادخل على اللينك ده", "eng_franco"),
    ("el camera el khalfeya btetsawar be gawda 3alya", "الكاميرا الخلفية بتتصور بجودة عالية", "eng_franco"),
    ("el screen beta3et el laptop maksoora lel2asaf", "السكرين بتاعة اللاب توب مكسورة للأسف", "eng_franco"),
    ("el network el da5eleya me7taga tazbeet kbeer", "النيتورك الداخلية محتاجة تظبيط كبير", "eng_franco"),
    ("e7faz kol el data fe malaf wa7ed ameen", "احفظ كل الداتا في ملف واحد أمين", "eng_franco"),
    ("gebt kitab w book tanya 3ashan el emte7an", "جبت كتاب وبوك تانية عشان الامتحان", "eng_franco"),
    ("ana bafata7 org w book 3al computer", "أنا بفتح أورج وبوك على الكمبيوتر", "eng_sentence"),
    ("estakhdem python 3ashan tekteb el code", "استخدم بايثون عشان تكتب الكود", "eng_sentence"),
    ("el video nazel 3ala youtube w facebook", "الفيديو نازل على يوتيوب وفيسبوك", "eng_sentence"),
    ("eb3at el email 3ala whatsapp aw mobile", "ابعت الإيميل على واتساب أو موبايل", "eng_sentence"),
    ("el server we2ef w el system msh shaghal", "السيرفر وقف والسيستم مش شغال", "eng_sentence"),
    ("el network el gededa 3al internet saree3a", "النيتورك الجديدة على الإنترنت سريعة", "eng_sentence"),
    ("el camera w el screen fe el mobile kwayesa", "الكاميرا والسكرين في الموبايل كويسة", "eng_sentence"),
    ("e7faz el data fe el hardware beta3ak", "احفظ الداتا في الهاردوير بتاعك", "eng_sentence"),
    ("w ba3deen w yeb3ad w rabna ma3akom", "وبعدين ويبعد وربنا معاكم", "double_waw"),
    ("ana ba7eb balady w bshg3 el fareeq", "أنا بحب بلدي وبشجع الفريق", "double_waw"),
    ("w b7es b-sa3ada lama banzel el-gam3a", "وبحس بسعادة لما بنزل الجامعة", "double_waw"),
    ("w btshte3'al kol yom w btesa3ed el-nas", "وبتشتغل كل يوم وبتساعد الناس", "double_waw"),
    ("le-shahr ramadan, kolena benstana el-fanous", "لشهر رمضان، كلنا بنستنى الفانوس", "hyphen_proclitic"),
    ("lel-nas elly bet7eb el-qeraya w el-ketaba", "للناس اللي بتحب القراءة والكتابة", "hyphen_proclitic"),
    ("bel-3araby keda el-mawdoo3 sahel gedan", "بالعربي كده الموضوع سهل جداً", "hyphen_proclitic"),
    ("wel-ma3lomat el-gededa fel-barnameg mofeeda", "والمعلومات الجديدة في البرنامج مفيدة", "hyphen_proclitic"),
    ("el sa3a 10:30, w 50,000 goneh masry", "الساعة 10:30, و 50,000 جنيه مصري", "numbers_punct"),
    ("w10 atfal mato fe sana 2024?", "و10 أطفال ماتوا في سنة 2024؟", "proclitic_digit"),
    ("fe 5tوتين bas w mمكن tewfar wa2t", "في خطوتين بس وممكن توفر وقت", "mixed_script"),
    ("de zkrى 7elwa awy lekol el-so7ab", "دي ذكرى حلوة أوي لكل الأصحاب", "mixed_script"),
    ("eltلاتa2 el gay hansafer eskendereya", "الثلاثاء الجاي هنسافر إسكندرية", "mixed_script"),
    ("ana mesh fahm el mawdoo3 da khales", "أنا مش فاهم الموضوع ده خالص", "homograph"),
    ("howa fahm el dars w 7al kol el as2ela", "هو فهم الدرس وحل كل الأسئلة", "homograph"),
    ("7elwa awy ya hnm el 7afla elnaharda", "حلوة أوي يا هانم الحفلة النهاردة", "non_merge"),
    ("momken tesa3edny fe 7al el moshkela de?", "ممكن تساعدني في حل المشكلة دي؟", "colloquial"),
]


def _load_seen_franco_groups(paths: list[Path]) -> set[str]:
    seen: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            col = "Franco" if reader.fieldnames and "Franco" in reader.fieldnames else "franco"
            if not reader.fieldnames or col not in reader.fieldnames:
                continue
            for r in reader:
                txt = r.get(col, "")
                if txt:
                    seen.add(group(txt))
    return seen


def _is_high_purity_review_pair(franco: str, arabic: str, sim: float) -> bool:
    if sim < 0.94 or LATIN_RE.search(arabic) or not ARABIC_RE.search(arabic):
        return False
    if "\u200e" in franco or "\u200f" in franco or "\u200e" in arabic or "\u200f" in arabic:
        return False
    if MIXED_WORD_RE.search(franco):
        return False
    if re.search(r"[\u064B-\u065F\u0670]", arabic):
        return False
    if re.search(r"([\u0621-\u064A])\1\1", arabic):
        return False
    if re.search(r"(^|\s)و\s+[\u0621-\u064A]", arabic):
        return False
    if (franco.startswith("- ") != arabic.startswith("- ")) or (
        franco.endswith(":") != arabic.endswith(":")
    ):
        return False
    if franco.count('"') != arabic.count('"'):
        return False
    words = franco.split()
    if not (3 <= len(words) <= 28):
        return False
    sf = soft_skeleton(franco)
    sa = soft_skeleton(arabic)
    if not sf or not sa:
        return False
    if edit_distance(sf, sa) / max(len(sf), len(sa)) > 0.025:
        return False
    fw = [tok.casefold() for tok in WORD_RE.findall(franco)]
    aw = [tok for tok in WORD_RE.findall(arabic)]
    if not fw or not aw or abs(len(fw) - len(aw)) > max(1, int(0.15 * len(fw))):
        return False
    aligned, _ = _align_core(fw, aw, track_ascii=False)
    covered_f = sum(e - s for s, e, _, _ in aligned)
    covered_a = sum(2 if " " in ap else 1 for _, _, _, ap in aligned)
    if covered_f < len(fw) or covered_a < len(aw):
        return False
    return True


def build_gold_test_set(
    review_tsv: Path = PROJECT / "results/pairs_v2/review.tsv",
    train_tsv: Path = PROJECT / "results/pairs_v2/train.tsv",
    dev_tsv: Path = PROJECT / "results/pairs_v2/dev.tsv",
    output_tsv: Path = PROJECT / "results/pairs_v2/gold_test_500.tsv",
    audit_json: Path = PROJECT / "results/diagnostics/gold_test_500_audit.json",
    seed: int = 20261202,
) -> Path:
    assert len(GOLD_EDGE_50) == 50, f"Expected 50 edge pairs, got {len(GOLD_EDGE_50)}"

    exclusion_paths = [
        train_tsv,
        dev_tsv,
        PROJECT / "results/models/neural_data/train_neural.tsv",
        PROJECT / "results/models/neural_data/val_neural.tsv",
        PROJECT / "results/models/neural_data_v2/train_neural.tsv",
        PROJECT / "results/models/neural_data_v2/val_neural.tsv",
        PROJECT / "results/models/neural_data_v3/train_neural.tsv",
        PROJECT / "results/models/neural_data_v3/val_neural.tsv",
    ]
    seen_groups = _load_seen_franco_groups(exclusion_paths)

    candidates_by_bucket: dict[str, list[dict[str, str]]] = defaultdict(list)
    with review_tsv.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["tier"] != "1":
                continue
            fr = r["Franco"].strip()
            ar = r["Egyptian"].strip()
            g = group(fr)
            if not g or g in seen_groups:
                continue
            if not _is_high_purity_review_pair(fr, ar, float(r["sim"])):
                continue
            nw = len(fr.split())
            bucket = "1-5" if nw <= 5 else "6-15" if nw <= 15 else "16+"
            candidates_by_bucket[bucket].append(r)

    rng = random.Random(seed)
    quotas = {"1-5": 155, "6-15": 215, "16+": 80}
    selected_review: list[list[str]] = []
    used_groups: set[str] = set()
    id_counts: Counter[str] = Counter()

    for bucket, target_n in quotas.items():
        pool = list(candidates_by_bucket[bucket])
        rng.shuffle(pool)
        # Prefer rich Arabizi diversity (digits [2-9], hyphens, punctuation) first.
        pool.sort(
            key=lambda r: (
                bool(re.search(r"[2-9]", r["Franco"])),
                "-" in r["Franco"],
                float(r["sim"]),
            ),
            reverse=True,
        )
        taken = 0
        for pass_cap in (3, 10):
            for r in pool:
                if taken >= target_n:
                    break
                g = group(r["Franco"])
                if g in used_groups or id_counts[r["ID"]] >= pass_cap:
                    continue
                used_groups.add(g)
                id_counts[r["ID"]] += 1
                selected_review.append(
                    [r["ID"], r["Franco"].strip(), r["Egyptian"].strip(), f"review_{bucket}", r["source"], r["sim"]]
                )
                taken += 1
        if taken < target_n:
            raise ValueError(f"Bucket {bucket} only had {taken} clean unseen candidates (needed {target_n})")

    final_rows = list(selected_review)
    for idx, (fr, ar, cat) in enumerate(GOLD_EDGE_50, start=1):
        g = group(fr)
        if g in seen_groups or g in used_groups:
            raise ValueError(f"Edge pair overlaps with seen train/dev data: {fr!r}")
        used_groups.add(g)
        final_rows.append([f"EDGE_{idx:02d}", fr, ar, cat, "curated_edge", "1.0"])

    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_tsv.with_suffix(".tsv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["ID", "Franco", "Egyptian", "category", "source", "sim"])
        w.writerows(final_rows)
    tmp.replace(output_tsv)

    overlap_train_dev = sum(1 for row in final_rows if group(row[1]) in seen_groups)
    stats = {
        "output_tsv": str(output_tsv),
        "total_rows": len(final_rows),
        "review_rows": len(selected_review),
        "edge_rows": len(GOLD_EDGE_50),
        "distinct_review_doc_ids": len(id_counts),
        "train_dev_overlap_count": overlap_train_dev,
        "latin_in_arabic_refs": sum(1 for row in final_rows if LATIN_RE.search(row[2])),
        "candidate_pool_sizes": {k: len(v) for k, v in candidates_by_bucket.items()},
        "selected_categories": dict(Counter(row[3] for row in final_rows)),
    }
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    audit_tmp = audit_json.with_suffix(".json.tmp")
    audit_tmp.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit_tmp.replace(audit_json)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return output_tsv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    build_gold_test_set()
