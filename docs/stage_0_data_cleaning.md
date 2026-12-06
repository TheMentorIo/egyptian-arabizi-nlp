# Stage 0: Data Cleaning v2, Phonetics & Split Isolation

**Primary Modules:** [cleaning/phonetics.py](../cleaning/phonetics.py), [cleaning/clean_v2.py](../cleaning/clean_v2.py), [clean_pairs.py](../clean_pairs.py)  
**Verification:** [tests/test_clean_v2.py](../tests/test_clean_v2.py), [tests/test_clean_pairs.py](../tests/test_clean_pairs.py)

---

## 1. Why Cleaning v2 Replaced Cleaning v1

The input dataset (`dataset.csv`) contains **542,947 multi-line document pairs** (`3.25 GB`, ~1.254B Franco characters) spanning conversational Egyptian Arabic, encyclopedic articles, code-switched tech text, and noisy/partially aligned translations.

Legacy [clean_pairs.py](../clean_pairs.py) relied on exact consonant skeleton equality per clause (`word_groups()`), deleted all Latin vowels while keeping Arabic glides `ي/و`, lacked Arabizi numeral mappings for `6` and `4`, and discarded entire paragraphs when one clause mismatched — recovering only **3.66%** of raw Franco characters (41 documents).

---

## 2. Upgraded Phonetic Normalization ([cleaning/phonetics.py](../cleaning/phonetics.py))

### 2.1 Arabizi Numerals, Digraphs & Consonant Reduction

`sound_v2(word)` strips Arabic diacritics/tatweel (`DIACRITICS_RE`), normalizes curly apostrophes, preserves standalone decimals/integers with `#` + Eastern Arabic digit normalization (`EASTERN_DIGITS`), substitutes multi-character digraphs (`DIGRAPH_MAP`), translates Latin and Arabic characters to a shared phonetic alphabet (`FR_MAP`, `AR_MAP`), and collapses consecutive duplicate consonants (`REPEAT_RE`):

| Category | Rules Applied |
|---|---|
| **Arabizi Apostrophe Digraphs** | `7' → X (خ)`, `3' → G (غ)`, `5' → X`, `2' → Q`, `6' → z`, `9' → d`, `t' → t`, `s' → s`, `d' → d` |
| **Latin Digraphs** | `kh → X`, `gh → G`, `sh/ch → S`, `th → t`, `dh → d`, `ph → f`, `ee/ii → y`, `oo/ou → w` |
| **Arabizi Digits** | `2 → Q`, `3 → E`, `4 → S`, `5 → X`, `6 → t`, `7 → H`, `8 → G`, `9 → s` |
| **Phonetic Mergers** | `q/2/ء/ؤ/ئ/ق → Q`, `j/g/ج/چ/گ → g`, `c/k/ك → k`, `p/b/ب/پ → b`, `v/f/ف/ڤ → f`, `s/ص/س → s`, `t/ت/ث/ط → t`, `d/د/ذ/ض → d` |
| **Vowels Deleted (`sound_v2`)** | Latin `a, e, i, o, u, '` deleted; Arabic `ة, أ, إ, آ, ا, ٱ` deleted |

### 2.2 Soft Skeleton, Similarity & Number Compatibility
- **`soft_skeleton(text)`:** Applies `sound_v2(w)` per `WORD_RE` token, strips glide/filler symbols `"yw~"` (`SOFT_STRIP_TRANS`), concatenates, and collapses repeated characters (`REPEAT_RE`). This allows `eh ↔ إيه`, `fi ↔ في`, `3ala ↔ على`, and `el-nas ↔ الناس` to align smoothly.
- **`skeleton_similarity(franco, arabic)`:** `1.0 - edit_distance(sf, sa) / max(len(sf), len(sa))` via Myers' bit-vector Levenshtein `edit_distance()`.
- **`numbers_compatible(franco, arabic)`:** Extracts standalone numbers (`>= 2` digits via `NUMBER_RE`), requiring exact set match when `max(len) <= 2` or Jaccard overlap `>= 0.5` otherwise, rejecting mismatched statistics/years.

---

## 3. Alignment, Filtering Tiers & Anti-Hallucination Gates ([cleaning/clean_v2.py](../cleaning/clean_v2.py))

### 3.1 Scoring & Tiers (`evaluate_pair`)
Each candidate `(franco, arabic)` pair is scored using `skeleton_similarity()` + `numbers_compatible()`:
- **Tier 1 (`tier = 1`):** High-confidence literal correspondence (`sim >= 0.68`, compatible numbers, valid script presence).
- **Tier 2 (`tier = 2`):** Medium-confidence / looser correspondence (`0.50 <= sim < 0.68`), isolated from Tier 1 during evaluation and statistical LM training.
- **Rejected (`tier = 0`):** Mixed-script garbage (Arabic inside Franco), empty script, contradictory numbers, or `sim < 0.50`.
- **Half-Line Anti-Hallucination Gate:** Any line `>= 120` Franco characters must pass **both** full-line similarity AND `min(sim_first_half, sim_second_half) >= 0.58`, preventing truncated or partially hallucinated long-paragraph pairs from entering `train.tsv`.

### 3.2 Equal-Line & Unequal-Line Block Alignment
1. When Franco and Arabic documents have identical line counts and compatible line structure, `clean_v2.py` evaluates line-by-line (falling back to `SENT_SPLIT_RE` sentence splitting when long paragraphs align better at sentence granularity).
2. When line counts differ (extra headers, merged line breaks), a compiled-speed **bigram DP block aligner** (`_dp_align_blocks`) merges 1–2 adjacent lines on either side to recover true correspondences while skipping unmatched boilerplate headers.

---

## 4. Resumable Execution & Strict Zero-Leakage Merging

```sh
.venv/bin/python cleaning/clean_v2.py --workers 4 --chunk-size 10000 --resume
```

- **Shard Checkpointing:** Processes `dataset.csv` in `10,000`-record chunks across `4` worker processes (`results/pairs_v2/shards/chunk_XXXX.done`). Interrupted runs skip completed shards on `--resume`.
- **Source & Normalized Split Isolation:** Respects `results/modeling/source_split.csv` (`train`, `development`, `review`), then deduplicates via `group(franco)` so any normalized Franco string appearing in `dev` or `review` is excluded from `train.tsv`.

| Artifact | Pairs / Size | Role & Key Audit Stats |
|---|---|---|
| `results/pairs_v2/train.tsv` | **8,884,109** pairs | Strictly isolated training pool (`72,011` overlaps dropped, `38,103` duplicates removed; **90.65%** Franco chars kept vs v1 `3.66%`; **86.46%** Arabic chars kept; `1,612.07s`) |
| `results/pairs_v2/dev.tsv` | **469,612** pairs | Unbiased dev pool → frozen disjoint **`dev_eval_10k.tsv` (10,000)** and **`dev_tune_1k.tsv` (1,000)** (`tier=1, sim>=0.80, len<=300`, seed `261128`) |
| `results/pairs_v2/review.tsv` | **6,589** pairs | Unseen held-out partition → strict 1:1 subset forms 450 rows of **`gold_test_500.tsv`** |
