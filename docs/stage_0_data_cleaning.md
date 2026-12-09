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

## Dataset-only validation experiment (8 December 2026)

The new experiment starts from the distributed CSV (SHA-256 `8f2868aaf3fe9d411b8517a61bb3f9d5baf3ec27f5ead17da8157a8c07a714bc`). All 542,947 IDs reconciled to their source-group hashes. Eleven records have blank Franco and one has blank Egyptian. After case and whitespace normalization, 25 source rows repeat, including 14 repeated pairs. Two source groups have conflicting targets: the blank source and the nonempty source shared by IDs 162224 and 291971. The raw file contains 62,692 unequal-line records and 78,772 mixed-script Franco records. Latin-adjacent Arabizi digits occur in 525,729 records. These counts overlap. See [raw profile](../results/data_validation/profile.json) for examples and length distributions.

The independent benchmark preserves the original training/review partition. All 977 documents from the earlier tuning sheet are excluded from the new evaluation pool. After source-text cross-checks, the 10,000 evaluation and 1,000 tuning examples share zero document groups and zero normalized Franco passages. Sampling includes both tiers and long lines. Twenty-two tuning-pool occurrences duplicated evaluation-pool sources and were excluded. The full v2 training file reconciled to 8,884,109 rows. See [partition checks and hashes](../results/data_validation/partitions.json).

ID 1 illustrates a correctly retained energy-transliteration line. ID 2 includes an Arabic introduction before corresponding retinal-condition list items. ID 1001 contains a target clause mentioning Christianity that is absent from its source. A first stricter numeric check wrongly rejected ID 154451, where standalone Franco `72` represents Arabic `حق`. It also rejected ID 64036 (`b12`/ `ب12`). These are reasons to distinguish phonetic digits, literal numbers, and numerals written as words. The v1 audit labels cannot estimate precision of the v2 or revised releases.

The final 300-document pilot retained the same 5,691 distinct pairs as v2. Its first strict numeric variant removed 36 pairs; checking them exposed false rejections of phonetic digits. A second variant exposed attached Arabic numeric prefixes such as `و534`. The final rule recognizes attached quantities and avoids treating short all-digit Franco words as conclusive evidence of an omitted number.

The complete candidate build reconstructed 9,476,206 extracted pairs from source offsets before split exclusion and deduplication. It removed 74,466 cross-partition occurrences and 39,650 duplicate pairs. Final counts were 8,885,648 training, 113,949 tuning, 355,904 evaluation, and 6,589 review passages. Of the exported passages, 3,556 came from local realignment. In ID 2244 this recovered `wyd3y mt7dth bsm eljm3ya, rabma bshy2 mn elshk,` with `ويدعي متحدث باسم الجمعية، ربما بشيء من الشك،`. In ID 443 it also admitted a paraphrase (`ba2ol` against `أعتقد`). Thus source reconstruction validates provenance; it cannot measure correspondence precision. Treat this release as an experimental training candidate.

The v2 comparison arm was independently checked against the raw CSV. Every one of its 8,884,109 training, 469,612 development, and 6,589 review rows reconstructed as normalized substrings of the recorded parent. [Candidate counts and digests](../results/data_validation/candidate_release.json) · [V2 lineage audit](../results/data_validation/v2_lineage.json)

An independent scan of the four published candidate TSVs reconciled every ID, count and file digest. Training contains 8,683,505 tier-1 and 202,143 tier-2 passages from 496,372 original IDs. Zero normalized Franco passages crossed partition boundaries. Rebuilding the partition manifest in a separate temporary directory reproduced all three SHA-256 hashes. [Release validation](../results/data_validation/validated_release.json)

Matching both sides of each training pair within its original document found 8,882,407 pairs in both releases. The revised cleaner added 3,241 and removed 1,702 across 1,852 changed documents. A further 15 retained pairs changed tier. To inspect what changed, the report includes examples of additions and removals with the original document IDs. [Training-pair comparison](../results/data_validation/training_pair_changes.json)

### What changed on each side of a pair

The comparison report saves one example from each of the first ten changed documents in each direction. Reading the two sides together exposes several distinct outcomes. These examples come from training documents and their order follows the input file, so they cannot estimate corpus-wide accuracy.

| Change | ID | Franco on the left | Arabic on the right | Alignment finding |
|---|---:|---|---|---|
| Added, tier 1 | 11701 | Ba3tha San Diego de Alcala | بعثة سان دييجو دي الكالا | The full phrase and place name correspond. |
| Added, tier 1 | 5305 | el-mestkhadamat | المستندات | Most of the passage corresponds, but the word for documents differs. |
| Added, tier 2 | 443 | ba2ol | أعتقد | The target says “I believe” where the speaker says “I say.” |
| Removed | 129 | The Franco ends after the invitation to take action. | The Arabic continues with ١٩ أكتوبر ٢٠١٢. | The Arabic adds an entire date. |
| Removed | 1732 | 26.5 mm … 39 mm | ٣٩ مم … ٢٦.٥ مم | The two sizes occur in reverse order. Checking only the set of numbers would miss this. |
| Removed from this parent | 2220 | - Belzabt kedah. | - بالظبط كده. | The phrase corresponds. A pair disappearing from one parent does not by itself explain whether cleaning or deduplication removed it. |

The first three rows show why a higher similarity tier alone cannot guarantee word-for-word correspondence. For model interpretation, the frozen test score measures agreement with the supplied Arabic, including any disagreement already present in the reference.
