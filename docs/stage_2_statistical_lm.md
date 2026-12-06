# Stage 2: Statistical Contextual Viterbi + 3-Gram Arabic LM (Model 1 v4)

**Primary Module:** [modeling/models/statistical_lm.py](../modeling/models/statistical_lm.py)  
**Model Artifact:** `results/models/statistical_lm.pkl.gz` (Work dir: `results/models/stat_lm_v4_work/`)  
**Verification:** [tests/test_statistical_lm.py](../tests/test_statistical_lm.py)

---

## 1. Architecture Overview & Low-RAM Two-Pass Counting

`StatisticalLMTransliterator` combines a corpus-scale Franco→Arabic lexicon, a hierarchical 1–5gram character transducer for out-of-vocabulary (OOV) and English loanword transliteration, and a Stupid-Backoff 3-gram Arabic language model inside a beam-8 lattice decoder.

### 1.1 Shard Counting & Memory Bounding (`17` Shards, `8,142,510` Pairs)
Processing **8,142,510** Tier-1 (`sim >= 0.80`) training pairs on `15 GB` RAM uses a shard-checkpointed two-pass compiler:
1. **Parallel Shard Extraction (`chunk_size = 500,000`, `3` workers):** Each chunk aligns Franco/Arabic sentences via `align_sentence_words()` and extracts Arabic n-gram transitions (`1..3`-grams with `<s>` / `</s>` sentence boundaries), writing `chunk_XXX.pkl` + `chunk_XXX.done` atomically.
2. **Pass A — Stupid-Backoff 3-Gram Arabic LM (`_prune_counter`):** Merges n-gram counts across all 17 shards with periodic frequency pruning (`> 2.5M` trigrams / `> 2.0M` bigrams) and compiles smoothed log-probabilities:
   - `unigrams`: **575,261** entries
   - `bigrams`: **3,338,478** transitions
   - `trigrams`: **1,475,770** transitions
3. **Pass B — Lexicon & Hierarchical Char Transducer:**
   - Filters noisy pairs (`cnt >= min_word_cnt`, `not LATIN_RE.search(ap)`) and rejects poisoned `1:2` two-word splits onto particles/suffixes (`"إن"`, `"إننا"`, `"أول"`, `"أنا"`, `"من"`, `"نا"`, `"ني"`, `"كم"`, `"هم"`, `"هن"`, `"ها"`, `"جدا"`).
   - Filters leading-`و` poison on non-`w/o/u/v` words whenever `targets.get(ap[1:], 0) * 4 >= cnt`.
   - Compiles top-6 smoothed log-prob candidates per Franco key → **1,759,428 lexicon entries**.
   - Runs `letters_v2(fp, top_ap)` on clean `1:1` entries to build **1,487,229** 1–5gram character emission rules with phonetic `LATIN_TO_AR_FALLBACK` (`char_candidates`).

---

## 2. v3 / v4 Lexicon Improvements

### 2.1 Strict English-as-Franco Policy
`ascii_keep` is fixed to `set()`: every Latin/English token (`org`, `book`, `python`, `software`) is transliterated into Arabic script rather than copied verbatim.

### 2.2 Compound Proclitics & Tanween-Fath Priors (`compound_proclitics`)
- Compound prepositions + definite article are explicitly anchored so they cleanly attach via `clean_arabic_clitics_and_hyphens()`:
  - `3al` / `3l` → `[("على ال", -0.05), ("على", -1.8)]`
  - `fel` / `fil` → `[("في ال", -0.05), ("فل", -2.2)]`
  - `wel` / `wal` → `وال`, `bel` → `بال`, `lel` / `ll` → `[("لل", -0.05)]` (stripping `"إلى"` from `existing` on `"ll"` / `"lel"` so `ll-kornthyeen` → `للكورنثيين`).
- High-frequency short-stem tanween-fath (`-an → ا`) adverbs (`gedan`→`جدا`, `aslan`→`أصلا`, `masalan`→`مثلا`, `da2eman`→`دائما`, etc.) reinforce native `_tanween_stem` alignments.

### 2.3 Data-Driven `2:1` Proclitic Consistency Rescue
Even after `1:1` `gededa` → `جديدة` (`-0.00316`) was fixed, legacy `2:1` keys like `el gededa` → `[('الجيدة', -0.24)]` could override composed `el` + `gededa`. Pass B scans every `proc stem` entry in `lexicon`:
- When `stem` has a confident `1:1` top target (`lex_lp > -0.35`), it forms the composed Arabic string `comp` (`pref + top_stem`, handling `"لل"` / `"ال"` assimilation).
- If `comp` is absent from `lexicon[fp]` and `unigrams.get(comp)` exceeds `unigrams.get(cands[0][0])` by `> 0.5`, Pass B promotes `(comp, -0.05)` ahead of shifted existing candidates.
- Across `stat_lm_v4`, this data-driven pass rescued **4,046** `2:1` entries (`el gededa → الجديدة`, `el geded → الجديد`, `w kal → وقال`, `el ragm → الرغم`, `bel karab → بالقرب`).

---

## 3. Lattice Beam-8 Viterbi Decoding & Tuning

During `predict(text, mode="viterbi_lm", beam_width=8)`:
1. Calls `normalize_mixed_and_digit_tokens(text)` and `tokenize_with_spans(text)`.
2. Detects sentence breaks (`breaks_after` at `.!?؟\n\r`) to reset `(h2, h1)` to `("<s>", "<s>")`.
3. Allows `2:1` proclitic transitions **only** when `words[k] in FRANCO_PROCLITICS` (`can_merge[k]`), applying **`2.0 * self.lambda_lm * lm_lp`** so `2:1` steps cannot dodge an LM penalty, plus `hyph_bonus = 1.8` on hyphenated proclitics (`is_hyphen_merge`).
4. For hyphenated proclitics (`le-shahr`, `fel-barnameg`), restricts single-token `l`/`le`/`li`/`lel`/`ll` against emitting `"إلى"` and prioritizes `PROCLITIC_AR_PREFIXES`.
5. Maps punctuation (`_map_punct`: `? → ؟`, `; → ؛`, numeric `,` stays `,` while prose `,` becomes `،`) and calls `clean_arabic_clitics_and_hyphens()`.

### Hyperparameter Tuning (`dev_tune_1k.tsv`)
Grid search over `lambda_lm ∈ {0.05, 0.12, 0.20, 0.30}` × `lambda_merge ∈ {-0.5, 0.0, 0.5}` selected **`lambda_lm = 0.05, lambda_merge = 0.5`** with **`dev_tune_1k CER = 6.259%`** (down from `6.904%` in early v3 and `6.675%` after compound proclitics).

---

## 4. Model 1 Progression Across Versions

| Version | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ | `lit_92` CER ↓ | `gold_500` WordAcc / CharAcc ↑ | `ver_195` (`no_lat`) CER ↓ / EM ↑ |
|---|---:|---:|---:|---:|---:|---|
| `stat_v1` | 8.40% | 25.98% | 9.12% | — | — | 3.63% / 66.67% |
| `stat_v2` | 7.42% | 21.58% | 11.37% | 5.25% | 89.73% / 97.42% | 3.48% (1.94%) / 66.67% |
| `stat_v3` | 6.99% | 20.31% | 12.21% | 4.83% | 90.05% / 97.50% | 3.07% (1.51%) / 71.79% |
| **`stat_v4` (Current)** | **6.67%** | **19.19%** | **13.15%** | **4.54%** | **94.01%** / **98.49%** (`63.80%` EM) | 3.06% (**1.53%**) / **71.79%** |

Reproducible CLI command:
```sh
.venv/bin/python modeling/models/statistical_lm.py --min-sim 0.80 --workers 3 --chunk-size 500000 --output results/models/statistical_lm.pkl.gz --work-dir results/models/stat_lm_v4_work --resume
```
