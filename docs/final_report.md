# Egyptian Arabizi (Franco) → Egyptian Arabic Transliteration

**Course:** Natural Language Processing — Fall 2026 (Computer Engineering Department, Faculty of Engineering, Cairo University)  
**Constraint Compliance:** Trained and evaluated **100% from scratch on the supplied `dataset.csv` only** (zero external datasets, zero external pretrained checkpoints).

---

## 1. Executive Summary & Final Model Selection

We built an end-to-end, reproducible, and crash-resumable Egyptian Arabizi (Franco-Arabic) → Egyptian Arabic transliteration system trained locally on CPU (Intel Core i5-8400H, 4 cores, 15 GB RAM).

- **Data Recovery Breakthrough (`Cleaning v2`):** The initial conservative phonetic extractor ([clean_pairs.py](file:///home/thementor/Desktop/project/Nlp%20Project/clean_pairs.py)) retained only **3.66%** of raw Franco characters (41 whole paragraphs) due to asymmetric vowel deletion (`FR_MAP` deleting `a/e/i/o/u` while `AR_MAP` kept `ي/و`). Our upgraded [cleaning/clean_v2.py](file:///home/thementor/Desktop/project/Nlp%20Project/cleaning/clean_v2.py) recovered **90.65%** of raw Franco characters (**8,884,109** zero-leakage training pairs and **469,612** dev pairs) while rejecting script noise and semantic hallucinations.
- **English-as-Franco Domain Policy:** Every Latin/English token in the input is treated as Franco and transliterated phonetically into Egyptian Arabic script (e.g., `org` → `أورج`, `book` → `بوك`, `facebook` → `فيسبوك`, `python` → `بايثون`), leaving **0 untransliterated Latin words (`0.00%`)** on `dev_eval_10k`.
- **v2 Error-Diagnosis & Architecture Upgrades:** Empirical error analysis of v1 models revealed five concrete bottlenecks: unconstrained `2:1` merges deleting content words (`ya hnm`, `awy`), double-proclitic emission (`و وربنا`) from mixing `2:1` merges into single-word neural training data, Transformer Post-LN + embedding scale mismatch (`25.48%` CER), heuristic keyword boosting instead of neural likelihood scoring, and stray clitic hyphens (`ال-تلفزيون`). Fixing all five delivered major v2 gains across every model family.
- **Final Selected System (`hybrid_final` v2 — Model 4):** Combines a full-corpus **Statistical Contextual Viterbi + 3-gram Arabic LM** (`Model 1`, trained across **8,142,510** `sim >= 0.80` Tier-1 pairs) with a **PyTorch BiGRU + Luong Attention contextual neural model** (`Model 2`, `rnn_context_best.pt`) for OOV decoding and teacher-forced candidate rescoring plus Arabic clitic/hyphen cleanup:
  - **`dev_eval_10k` (10,000 unbiased sentences):** **7.22% CER**, **20.82% WER**, **12.26% Exact Match** (**55.4% relative CER reduction** and **6.7× higher exact match** vs `baseline_v1`; improved from `8.00%` CER / `23.95%` WER / `9.78%` EM in v1).
  - **`dev_eval_10k_no_latin` (9,385 pure-Arabic-reference sentences):** **6.47% CER**, **20.00% WER**, **13.06% Exact Match** (`6.10%` orthography-normalized CER).
  - **`dev_eval_10k_literal_92` (6,001 `sim >= 0.92` sentences):** **5.06% CER**, **16.14% WER**, **18.30% Exact Match**.
  - **`verified_195` (195 human-confirmed audit pairs):** **3.83% CER**, **10.33% WER**, **65.13% Exact Match** overall, and **2.30% CER / 66.84% EM** on the 190 pure-Arabic audit rows (`verified_195_no_latin`, where the remaining 5 rows intentionally penalize translating Latin words that v2 transliterates phonetically such as `.org` → `.أورج`).
  - **`dev_v1_61k` (61,828 legacy phonetic split):** **3.13% CER**, **9.27% WER**, **65.68% Exact Match**.

---

## 2. End-to-End Project Pipeline

```
dataset.csv (542,947 multi-line docs, 3.25 GB)
   │
   ├─► results/modeling/source_split.csv (frozen deterministic source-group split: train / dev / review)
   │
   ├─► cleaning/clean_v2.py (resumable 4-core shard cleaner: soft-phonetic + half-line guard + DP line aligner)
   │      ├── results/pairs_v2/train.tsv   (8,884,109 pairs; strictly isolated from dev & review)
   │      ├── results/pairs_v2/dev.tsv     (469,612 pairs) -> dev_eval_10k.tsv (10k) & dev_tune_1k.tsv (1k)
   │      └── results/pairs_v2/review.tsv  (6,589 pairs)
   │
   ├─► modeling/models/statistical_lm.py (2-pass low-RAM shard counting across 8,142,510 Tier-1 sim>=0.80 pairs)
   │      └── results/models/statistical_lm.pkl.gz (1.59M lexicon + 1.48M 1-5gram char rules + 3-gram Arabic LM)
   │
   ├─► modeling/neural_data.py -> modeling/train_neural.py (strict 1:1 120k/4k data + PyTorch CPU checkpoints)
   │      ├── results/models/rnn_char_best.pt            (Feature Set F3 + Model 2 BiGRU+Attn)
   │      ├── results/models/rnn_context_best.pt         (Feature Set F4 + Model 2 BiGRU+Attn)
   │      └── results/models/transformer_context_best.pt (Feature Set F4 + Model 3 Pre-LN Transformer)
   │
   ├─► modeling/models/hybrid_decoder.py (Model 4: Statistical LM + teacher-forced rnn_context scoring + cleanup)
   │
   └─► Deliverables: predict_submission.py (resumable batch CSV CLI) & demo/app.py (Flask web + CLI demo)
```

---

## 3. Data Preprocessing, Cleaning v2 & Split Isolation

### 3.1 Why Raw `dataset.csv` Needed Cleaning v2
An empirical audit of `dataset.csv` (542,947 multi-line paragraphs, median ~2,012 Franco chars) showed:
1. **Why v1 (`clean_pairs.py`) kept only 3.66%:** `FR_MAP` stripped all vowels `a/e/i/o/u` while `AR_MAP` kept `ي/ى → y` and `و → w`, and `word_groups()` required 100% exact phonetic equality per clause. Everyday words like `eh`, `fi`, `fe`, `3ala`, and `kbir` were dropped on every sentence, leaving `5,983` untransliterated Latin words on `dev_eval_10k` in `baseline_v1`.
2. **Why raw training without filtering is unsafe:** ~4.3% of raw characters are mixed-script/empty noise (e.g., Arabic text inside the Franco field) and ~2.9% contain semantic divergences/hallucinations.

### 3.2 Cleaning v2 Design ([cleaning/phonetics.py](file:///home/thementor/Desktop/project/Nlp%20Project/cleaning/phonetics.py) & [cleaning/clean_v2.py](file:///home/thementor/Desktop/project/Nlp%20Project/cleaning/clean_v2.py))
- **Preserving Arabizi Numerals & Digraphs:** Preserves Arabizi digits `2 (ء/ق), 3 (ع), 4 (ش), 5 (خ), 6 (ط), 7 (ح), 8 (غ), 9 (ص)` and apostrophe digraphs (`7'→خ`, `3'→غ`, `5'→خ`, `2'→ء`, `6'→ظ`, `t'→ت`, `s'→س`), while normalizing standalone multi-digit numbers (`1992`, `50,`, `1,000`).
- **Soft Consonant-Core Skeleton & Anti-Hallucination Gate:** `soft_skeleton()` strips soft glides (`y`, `w`) when comparing lines, enabling `eh↔إيه`, `fi↔في`, `3ala↔على`, `el-nas↔الناس`. Long lines (`≥ 120` chars) must pass **both** full-line similarity (`sim ≥ 0.68` for Tier 1) and **both-halves minimum similarity** (`min_half ≥ 0.58`).
- **Zero-Leakage Split Isolation:** Preserves `results/modeling/source_split.csv` and removes any normalized Franco string appearing in `review` or `development` from `train.tsv` (`72,011` overlapping pairs dropped; `38,103` duplicates removed).
- **Result:** `1,612.07s` on 4 cores → **90.65%** Franco chars kept (`8,884,109` train / `469,612` dev / `6,589` review pairs).

---

## 4. Feature Representation Investigation (F1–F4)

To answer whether character-level features are more suitable than word-level representations for Arabizi transliteration, we implemented and evaluated **four distinct representations** in [modeling/features.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/features.py):

| Feature Representation | Description | Model | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ |
|---|---|---|---:|---:|---:|
| **F1: Word & Clitic Lookup** | Unigram + proclitic-aware (`el gam3a`, `el-nas`) normalized tokens | `stat_word_unigram` | 14.97% | 32.74% | 6.50% |
| **F2: Character N-grams (1–5)** | Hierarchical sliding character 5→4→3→2→1-grams with boundary markers | `stat_char_ngram` | 14.38% | 62.38% | 1.32% |
| **F3: Trainable Char Embeddings** | Learned 64-dim dense char embeddings on strict `1:1` isolated words (`120k` train) | `rnn_char` (BiGRU) | **10.66%** | **36.87%** | 3.41% |
| **F4: Hybrid Char + Word Context** | Target characters wrapped in `±8`-char neighboring word window (`left <W> w </W> right`) | `rnn_context` (BiGRU) | 11.27% | 36.94% | **3.51%** |

**Findings on Character-Level vs Word-Level Suitability:**
1. **Pure character transducers handle unseen spellings without Latin leftovers (`0.00%` Latin leftover in F2/F3 vs `6.85%` in F1):** However, isolated character-only statistical prediction (F2) suffers high WER (`62.38%`) because single ambiguous vowels break full-word accuracy.
2. **Adding local word context (`±8` chars, F4) disambiguates short-vowel homographs:** On the diagnostic test `'ana mesh fahm el mawdoo3'`, F3 outputs `'أنا ومش فهم الموضوع'` whereas `rnn_context` (F4) resolves `'أنا مش فاهم الموضوع'` (`EM` rises to `3.51%`, and `val_word_CER` drops to **`6.32%`** vs **`8.01%`** for `rnn_char`).
3. **Integrating word/clitic lattices + 3-gram Arabic LM + neural teacher-forced scoring (Model 4)** achieves the strongest overall accuracy (**7.22% CER**, **20.82% WER**, **12.26% EM**).

---

## 5. Model Architectures & v2 Improvements

All models were trained locally on 4 CPU cores with crash-safe resumable checkpoints:

1. **Baseline (`baseline_v1` — Fixed [modeling/train.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/train.py)):** Word/bigram lookup from v1 pairs + 3-gram char fallback, patched for hyphenated clitics, apostrophe digraphs, and numeric commas.
2. **Model 1 (`stat_viterbi_lm` — [modeling/models/statistical_lm.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/models/statistical_lm.py)):**
   - Resumable two-pass counting across **8,142,510** high-similarity (`sim >= 0.80`) Tier-1 pairs (`17` shards), filtering mixed-Latin targets (`not LATIN_RE.search(ap)`).
   - Compiles **1,592,670** word/clitic lexicon entries, **1,478,266** hierarchical 1–5gram character rules (with phonetic Arabic fallback `LATIN_TO_AR_FALLBACK`), and a Stupid-Backoff 3-gram Arabic LM (**575,261** unigrams, **3,338,478** bigrams, **1,475,770** trigrams).
   - Decodes with beam-8 Viterbi using **proclitic-restricted `2:1` merges** (`FRANCO_PROCLITICS` + Arabic prefix match) and **length-normalized LM transitions** (`2.0 * lambda_lm * lm_lp`), eliminating spurious content-word deletions (`awy`, `ya hnm`), plus `clean_arabic_clitics_and_hyphens`. Tuned `lambda_lm = 0.05`, `lambda_merge = 0.5`.
3. **Model 2 (`Seq2SeqRNN` — [modeling/models/seq2seq_rnn.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/models/seq2seq_rnn.py)):**
   - **434,738 parameters:** 64-dim character embedding, Bidirectional GRU encoder (`hidden_dim=144`), linear initial projection, Luong bilinear attention, and 1-layer GRU decoder (`dropout=0.15`).
   - Trained for 8 epochs on **120,000** strict `1:1` (`sim >= 0.88`, `max_per_type=60`) word contexts and **4,000** isolated validation contexts (`400`-step linear warmup + cosine LR, `lr=3e-3`, `label_smoothing=0.05`, `batch_size=256`).
   - `rnn_char_v2`: `val_word_CER = 8.01%` (`dev_10k` improved `17.12% → 10.66%`).
   - `rnn_context_v2`: **`val_word_CER = 6.32%`**, `val_word_EM = 79.48%` (`dev_10k` improved `13.93% → 11.27%`).
4. **Model 3 (`Seq2SeqTransformer` — [modeling/models/seq2seq_transformer.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/models/seq2seq_transformer.py)):**
   - **684,114 parameters:** `d_model=128`, `4` heads, `2` encoder layers, `2` decoder layers, `dim_feedforward=256`, **`norm_first=True` Pre-LN blocks with final encoder/decoder `LayerNorm(d_model)`**, **`N(0, d_model^-0.5)` embedding initialization**, and `400`-step LR warmup (`lr=2.5e-3`).
   - Fixing v1's embedding-scale/final-norm bug reduced initial loss from `8.24 → 4.55` and slashed `val_word_CER` from **`21.02% → 6.89%`** (`val_word_EM = 77.90%`) and `dev_10k` CER from **`25.48% → 12.10%`**.
5. **Model 4 (`hybrid_final` — [modeling/models/hybrid_decoder.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/models/hybrid_decoder.py)):**
   - Uses Model 1's lexicon and 3-gram LM lattice with proclitic-only `2:1` merges, runs deduplicated batched neural decoding for OOV words and **teacher-forced neural log-probability rescoring** (`score_candidates_batch`: `lex_lp + lambda_neural * nn_lp`) over ambiguous candidates (`P_lex(top1) < 0.92`) using `rnn_context_best.pt`, with tuned `lambda_lm = 0.12`, `lambda_neural = 0.40`, `ambig_thresh = 0.92` (`dev_tune_1k CER = 6.729%`).

---

## 6. Experimental Evaluation & v1 → v2 Progression

### 6.1 Full System Comparison (`dev_eval_10k` & `verified_195`)

| System | `dev_10k` CER (v1 → v2) ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ | `lit_92` CER ↓ | Ortho-Norm CER ↓ | Latin Leftover | `ver_195` CER / `no_lat` ↓ | `ver_195` EM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_v1` (fixed v1) | 16.18% | 48.90% | 1.82% | 13.50% | 15.60% | 5,983 (3.24%) | **2.61%** / 2.16% | 62.56% |
| `stat_word_unigram` (F1) | 15.73% → **14.97%** | 32.74% | 6.50% | 11.37% | 14.61% | 12,548 (6.85%) | 6.41% / 5.25% | 49.23% |
| `stat_char_ngram` (F2) | **14.30%** → 14.38% | 62.38% | 1.32% | 12.35% | 13.48% | 0 (0.00%) | 10.70% / 9.30% | 13.85% |
| `rnn_char` (F3 + Model 2) | 17.12% → **10.66%** | 36.87% | 3.41% | 8.51% | 10.11% | 0 (0.00%) | 5.73% / 4.26% | 37.95% |
| `rnn_context` (F4 + Model 2) | 13.93% → **11.27%** | 36.94% | 3.51% | 9.14% | 10.72% | 0 (0.00%) | 6.97% / 5.50% | 35.90% |
| `transformer_context` (F4 + Model 3) | 25.48% → **12.10%** | 39.19% | 2.95% | 9.96% | 11.52% | 0 (0.00%) | 7.43% / 5.96% | 30.26% |
| `stat_viterbi_lm` (Model 1) | 8.40% → **7.42%** | 21.58% | 11.37% | 5.25% | 6.98% | **0 (0.00%)** | 3.48% / **1.94%** | **66.67%** |
| **`hybrid_final` (Model 4 — Selected)** | 8.00% → **7.22%** | **20.82%** | **12.26%** | **5.06%** | **6.85%** | **0 (0.00%)** | 3.83% / 2.30% | 65.13% (66.84% `no_lat`) |

On `dev_10k` length buckets, `hybrid_final` improves consistently across all lengths (`1–5` words: **8.23% CER / 50.24% EM**; `6–15` words: **7.47% CER / 16.75% EM**; `16+` words: **7.13% CER / 3.99% EM**).

### 6.2 Error Taxonomy & Remaining Gaps
- **Surface Egyptian Orthography (`0.37%` CER):** Normalizing `أ/إ/آ→ا` reduces `hybrid_final` CER from `7.22%` to `6.99%`; also normalizing `ة→ه` and `ى→ي` reduces it to `6.85%`.
- **Zero Latin Leftovers:** Untransliterated Franco/English words dropped from `5,983` (`3.24%`) in `baseline_v1` and `175` (`0.10%`) in v1 to **`0` (`0.00%`)** in v2.
- **Noisy References vs Literal Subset:** Focusing on literal `sim >= 0.92` pairs drops `hybrid_final` CER to **5.06%** (`4.76%` orthography-normalized, `18.30%` EM). Remaining errors stem mainly from free-paraphrase target noise (`2nd -> تاني` vs phonetic `أند`), rare short-vowel homographs, and unseen OOV proper names.

---

## 7. Deliverables, Submission & Working Demo

- **Saved Weights & Checkpoints (`results/models/`):**
  - `statistical_lm.pkl.gz` (Model 1), `rnn_char_best.pt`, `rnn_context_best.pt`, `transformer_context_best.pt` (PyTorch `.pt` format), and `hybrid_config.json`.
- **Hidden Test-Set Submission CLI ([predict_submission.py](file:///home/thementor/Desktop/project/Nlp%20Project/predict_submission.py)):**
  ```sh
  .venv/bin/python predict_submission.py --input test.csv --output submission.csv --model hybrid_final --resume
  ```
  Preserves multi-line paragraphs, exact `ID` ordering, and UTF-8 encoding with resumable chunk shards.
- **Interactive Web & CLI Demo ([demo/app.py](file:///home/thementor/Desktop/project/Nlp%20Project/demo/app.py)):**
  ```sh
  .venv/bin/python demo/app.py --host 127.0.0.1 --port 5000   # Flask web UI
  .venv/bin/python demo/app.py --cli                           # Interactive terminal mode
  .venv/bin/python demo/app.py --text "enta 3amel eh? org book"
  ```
- **Verification:** All **29/29 unit tests** pass (`.venv/bin/python -m unittest discover -s tests -v`).
