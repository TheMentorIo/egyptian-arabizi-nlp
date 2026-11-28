# Egyptian Arabizi (Franco) → Egyptian Arabic Transliteration

**Course:** Natural Language Processing — Fall 2026 (Computer Engineering Department, Faculty of Engineering, Cairo University)  
**Constraint Compliance:** Trained and evaluated **100% from scratch on the supplied `dataset.csv` only** (zero external datasets, zero external pretrained checkpoints).

---

## 1. Executive Summary & Final Model Selection

We built an end-to-end, reproducible, and crash-resumable Egyptian Arabizi (Franco-Arabic) → Egyptian Arabic transliteration system trained locally on CPU (Intel Core i5-8400H, 4 cores, 15 GB RAM).

- **Data Recovery Breakthrough (`Cleaning v2`):** The initial conservative phonetic extractor ([clean_pairs.py](file:///home/thementor/Desktop/project/Nlp%20Project/clean_pairs.py)) retained only **3.66%** of raw Franco characters (41 whole paragraphs) due to asymmetric vowel deletion (`FR_MAP` deleting `a/e/i/o/u` while `AR_MAP` kept `ي/و`). Our upgraded [cleaning/clean_v2.py](file:///home/thementor/Desktop/project/Nlp%20Project/cleaning/clean_v2.py) recovered **90.65%** of raw Franco characters (**8,884,109** zero-leakage training pairs and **469,612** dev pairs) while rejecting script noise and semantic hallucinations.
- **Unbiased Evaluation:** On our frozen 10,000-sentence unbiased benchmark (`dev_eval_10k.tsv`), the v1 baseline scored **16.18% CER** (`1.82%` Exact Match) because everyday words (`eh`, `fi`, `fe`, `3ala`, `6`, `7'`, `3'`) were missing or corrupted.
- **Final Selected System (`hybrid_final` — Model 4):** Combining a full-corpus **Statistical Contextual Viterbi + 3-gram Arabic LM** (`Model 1`, trained across **8,476,425** clean Tier-1 pairs) with a **PyTorch BiGRU + Luong Attention contextual neural model** (`Model 2`, `rnn_context_best.pt`) for OOV transliteration and ambiguous-word reranking plus Arabic clitic post-processing achieves:
  - **`dev_eval_10k` (unbiased):** **8.00% CER**, **23.95% WER**, **9.78% Exact Match** (**50.6% relative CER reduction** and **5.4× higher exact match** vs `baseline_v1`, running 10,000 sentences in **33.7s** on CPU).
  - **`verified_195` (human-confirmed audit set):** **3.56% CER**, **10.16% WER**, **67.69% Exact Match**.
  - **`dev_v1_61k` (legacy phonetic split):** **3.12% CER**, **10.02% WER**, **64.92% Exact Match**.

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
   ├─► modeling/models/statistical_lm.py (2-pass low-RAM shard counting across 8.48M Tier-1 pairs)
   │      └── results/models/statistical_lm.pkl.gz (1.77M word/clitic lexicon + 1.47M 1-5gram char rules + 3-gram Arabic LM)
   │
   ├─► modeling/neural_data.py -> modeling/train_neural.py (PyTorch CPU training with mid-epoch & per-epoch .pt checkpoints)
   │      ├── results/models/rnn_char_best.pt            (Feature Set F3 + Model 2 BiGRU+Attn)
   │      ├── results/models/rnn_context_best.pt         (Feature Set F4 + Model 2 BiGRU+Attn)
   │      └── results/models/transformer_context_best.pt (Feature Set F4 + Model 3 Compact Transformer)
   │
   ├─► modeling/models/hybrid_decoder.py (Model 4: Statistical LM + rnn_context OOV/reranking + Arabic post-processing)
   │
   └─► Deliverables: predict_submission.py (resumable batch CSV CLI) & demo/app.py (Flask web + CLI demo)
```

---

## 3. Data Preprocessing, Cleaning v2 & Split Isolation

### 3.1 Why Raw `dataset.csv` Needed Cleaning v2
An empirical audit of `dataset.csv` (542,947 multi-line paragraphs, median ~2,012 Franco chars) showed:
1. **Why v1 (`clean_pairs.py`) kept only 3.66%:** `FR_MAP` stripped all vowels `a/e/i/o/u` while `AR_MAP` kept `ي/ى → y` and `و → w`, and `word_groups()` required 100% exact phonetic equality per clause. Words like `eh`, `fi`, `fe`, `3ala`, and `kbir` were dropped on every sentence, corrupting the v1 baseline (`'eh' → 'eh'`, `'fi' → 'Fi'`, `5,983` untransliterated Latin words on `dev_eval_10k`).
2. **Why raw training without filtering is unsafe:** ~4.3% of raw characters are mixed-script/empty noise (e.g., Arabic text inside the Franco field) and ~2.9% contain genuine semantic divergences/hallucinations (e.g., ID `1001`, where part of a paragraph diverges completely between Franco and Arabic).

### 3.2 Cleaning v2 Design ([cleaning/phonetics.py](file:///home/thementor/Desktop/project/Nlp%20Project/cleaning/phonetics.py) & [cleaning/clean_v2.py](file:///home/thementor/Desktop/project/Nlp%20Project/cleaning/clean_v2.py))
- **Preserving Arabizi Numerals & Digraphs:** Never strips Arabizi digits `2 (ء/ق), 3 (ع), 4 (ش), 5 (خ), 6 (ط), 7 (ح), 8 (غ), 9 (ص)` or apostrophe digraphs (`7'→خ`, `3'→غ`, `5'→خ`, `2'→ء`, `6'→ظ`, `t'→ت`, `s'→س`). Standalone multi-digit numbers (`1992`, `50,`, `1,000`) are normalized across ASCII/Eastern Arabic digits and checked for numeric consistency (`numbers_compatible`).
- **Soft Consonant-Core Skeleton & Anti-Hallucination Gate:** `soft_skeleton()` strips soft glides (`y`, `w`) when comparing whole lines, enabling `eh↔إيه`, `fi↔في`, `3ala↔على`, `el-nas↔الناس`. Long lines (`≥ 120` chars) must pass **both** full-line similarity (`sim ≥ 0.68` for Tier 1) and **both-halves minimum similarity** (`min_half ≥ 0.58`), catching partial-paragraph hallucinations.
- **Line & Sentence Recovery:** Equal-line records (480,255 docs) are scored per line and sentence-split when `> 260` chars; unequal-line records (62,368 docs) are aligned via a banded monotonic DP (`1:1`, `1:2`, `2:1`) using C-speed bigram Dice scoring before exact Myers edit-distance verification.
- **Zero-Leakage Split Isolation:** Preserves `results/modeling/source_split.csv` (hash-grouped by normalized Franco text) and removes any normalized Franco string appearing in `review` or `development` from `train.tsv` (`72,011` overlapping pairs dropped; `38,103` duplicates removed).
- **Result:** `1,612.07s` on 4 cores → **90.65%** Franco chars kept (`8,884,109` train / `469,612` dev / `6,589` review pairs).

---

## 4. Feature Representation Investigation (F1–F4)

To answer whether character-level features are more suitable than word-level representations for Arabizi transliteration, we implemented and evaluated **four distinct representations** in [modeling/features.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/features.py):

| Feature Representation | Description | Model | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ |
|---|---|---|---:|---:|---:|
| **F1: Word & Clitic Lookup** | Unigram + 2-word clitic (`el gam3a`, `el-nas`) normalized word tokens | `stat_word_unigram` | 15.73% | 29.94% | 6.06% |
| **F2: Character N-grams (1–5)** | Hierarchical sliding character 5→4→3→2→1-grams with boundary markers | `stat_char_ngram` | 14.30% | 62.25% | 1.33% |
| **F3: Trainable Char Embeddings** | Learned 64-dim dense char embeddings on isolated words | `rnn_char` (BiGRU) | 17.12% | 55.43% | 1.96% |
| **F4: Hybrid Char + Word Context** | Target characters wrapped in `±8`-char neighboring word window (`left <W> w </W> right`) | `rnn_context` (BiGRU) | **13.93%** | **43.28%** | **2.40%** |

**Findings on Character-Level vs Word-Level Suitability:**
1. **Pure character features (F2) beat word-only lookup (F1) on CER (`14.30%` vs `15.73%`)** because Arabizi has massive orthographic variation (`keda`/`kda`/`kedah`, `3amel`/`3aml`) and word lookup leaves 7.33% of tokens untransliterated (OOV). However, pure character prediction doubles WER (`62.25%` vs `29.94%`) because a single mispredicted vowel creates a word error.
2. **Adding local word context to character embeddings (F4 vs F3) cuts CER by `3.19%` (`17.12% → 13.93%`) and WER by `12.15%` (`55.43% → 43.28%`):** For example, isolated `rnn_char` maps `el` in `el gam3a` to `اللي`, whereas `rnn_context` resolves `el` → `ال` (`الجامعة`).
3. **Combining word/clitic lattices + character representations + contextual LM** delivers the strongest performance (**8.00% CER**, **23.95% WER**).

---

## 5. Model Architectures & Training Procedures

All models were trained locally on 4 CPU cores with crash-safe resumable checkpoints:

1. **Baseline (`baseline_v1` — Fixed [modeling/train.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/train.py)):** Word/bigram lookup from v1 pairs + 3-gram char fallback, patched for hyphenated clitics (`el-nas`), apostrophe digraphs (`7'las`), and numeric commas (`50,`, `1,000`).
2. **Model 1 (`stat_viterbi_lm` — [modeling/models/statistical_lm.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/models/statistical_lm.py)):**
   - Resumable two-pass counting across **8,476,425** clean Tier-1 training pairs (`17` shards of 500k rows; `2,251.7s`).
   - Compiles top-6 lexicon candidates per Franco word/clitic (`1,771,256` entries), hierarchical 1–5gram character transducer (`1,467,470` rules) for OOVs, and Stupid-Backoff 3-gram Arabic LM (`587,885` unigrams, `3,434,566` bigrams, `1,505,058` trigrams).
   - Decodes sentences with beam-8 Viterbi search (tuned `lambda_lm = 0.20` / `0.12`).
3. **Model 2 (`Seq2SeqRNN` — [modeling/models/seq2seq_rnn.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/models/seq2seq_rnn.py)):**
   - **354,258 parameters:** 64-dim character embedding, 1-layer Bidirectional GRU encoder (`hidden=128`), linear initial state projection, Luong bilinear attention over encoder outputs, and 1-layer GRU decoder (`dropout=0.15`).
   - Trained for 8 epochs on `80,000` curated diverse word/clitic contexts (`max_per_type=15`, strictly isolated `3,000`-sample val set, `AdamW lr=3e-3`, cosine decay, `label_smoothing=0.05`, `batch_size=256`). Best checkpoints: `rnn_char_best.pt` (`val_word_CER=7.12%`) and `rnn_context_best.pt` (`val_word_CER=7.55%`, `val_word_EM=74.27%`).
4. **Model 3 (`Seq2SeqTransformer` — [modeling/models/seq2seq_transformer.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/models/seq2seq_transformer.py)):**
   - **683,602 parameters:** `d_model=128`, `4` attention heads, `2` encoder layers, `2` decoder layers, `dim_feedforward=256`, sinusoidal positional encoding, `dropout=0.10`.
   - Trained for 8 epochs on the exact same 80k/3k splits (`AdamW lr=2e-3`, `val_word_CER=21.02%`, `val_word_EM=48.57%`).
   - **Architecture Takeaway:** Even with nearly 2× the parameters of `Seq2SeqRNN`, a small Transformer trained from scratch on 80k character sequences trails BiGRU+Attention (`25.48%` vs `13.93%` dev CER) because recurrent inductive bias + explicit monotonic attention alignment are substantially more data-efficient for transliteration.
5. **Model 4 (`hybrid_final` — [modeling/models/hybrid_decoder.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/models/hybrid_decoder.py)):**
   - Uses Model 1's 1.77M-entry lexicon and 3-gram LM lattice, queries `rnn_context_best.pt` in deduplicated PyTorch batches for **OOV words** and **ambiguous IV words** (`P_lex(top1) < 0.75`), injects the neural prediction with tuned `neural_bonus=1.3` and `lambda_lm=0.20`, decodes via beam-8 Viterbi, and applies deterministic Arabic clitic/apostrophe cleanup (`clean_arabic_post`).

---

## 6. Experimental Evaluation & Error Analysis

### 6.1 Full System Comparison

| System | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ | Ortho-Norm CER ↓ | Latin Leftover | `ver_195` CER ↓ | `ver_195` EM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_v1` (fixed v1) | 16.18% | 48.90% | 1.82% | 15.60% | 5,983 (3.24%) | **2.61%** | 62.56% |
| `stat_word_unigram` (F1) | 15.73% | 29.94% | 6.06% | 15.38% | 12,825 (7.33%) | 6.57% | 53.85% |
| `stat_char_ngram` (F2) | 14.30% | 62.25% | 1.33% | 13.40% | 0 (0.00%) | 10.63% | 13.85% |
| `rnn_char` (F3 + Model 2) | 17.12% | 55.43% | 1.96% | 16.54% | 0 (0.00%) | 11.86% | 24.62% |
| `rnn_context` (F4 + Model 2) | 13.93% | 43.28% | 2.40% | 13.20% | 0 (0.00%) | 8.73% | 28.72% |
| `transformer_context` (F4 + Model 3) | 25.48% | 68.21% | 0.04% | 24.69% | 0 (0.00%) | 27.95% | 0.51% |
| `stat_viterbi_lm` (Model 1) | 8.40% | 25.98% | 9.12% | 7.98% | 189 (0.11%) | 3.63% | 66.67% |
| **`hybrid_final` (Model 4 — Selected)** | **8.00%** | **23.95%** | **9.78%** | **7.65%** | **175 (0.10%)** | 3.56% | **67.69%** |

On `dev_10k` length buckets, `hybrid_final` improves consistently across all lengths (`1–5` words: **8.75% CER / 45.10% EM**; `6–15` words: **8.23% CER / 13.19% EM**; `16+` words: **7.93% CER / 2.56% EM**).

### 6.2 Error Taxonomy & Remaining Failure Modes
- **Surface Egyptian Orthography (`0.35%` CER):** Normalizing `أ/إ/آ→ا` reduces `hybrid_final` CER from `8.00%` to `7.78%`; also normalizing `ة→ه` and `ى→ي` reduces it to `7.65%` (e.g., `النهاردة` vs `النهارده`, `انت` vs `أنت`).
- **Latin Leftover Elimination:** Untransliterated Franco words drop from `5,983` (`3.24%`) in `baseline_v1` to just `175` (`0.10%`) in `hybrid_final`.
- **Remaining Hard Cases:**
  1. Short-vowel homographs where the surface 3-gram LM lacks the specific context (`ana mesh fahm el mawdoo3` → `أنا مش فهم الموضوع` instead of `فاهم`).
  2. English code-switched words sometimes transliterated phonetically in references (`Google News` → `جوجل news` vs `جوجل نيوز`).
  3. Uncommon hyphenated clitics (`3ala el-television` → `على-تلفزيون`).

---

## 7. Deliverables, Submission & Working Demo

- **Saved Weights & Checkpoints (`results/models/`):**
  - `statistical_lm.pkl.gz` (Model 1), `rnn_char_best.pt`, `rnn_context_best.pt`, `transformer_context_best.pt` (PyTorch `.pt` format), and `hybrid_config.json`.
- **Hidden Test-Set Submission CLI ([predict_submission.py](file:///home/thementor/Desktop/project/Nlp%20Project/predict_submission.py)):**
  ```sh
  .venv/bin/python predict_submission.py --input test.csv --output submission.csv --model hybrid_final --resume
  ```
  Preserves multi-line paragraphs, exact `ID` ordering, and UTF-8 encoding with resumable chunk shards (~300 records/sec throughput).
- **Interactive Web & CLI Demo ([demo/app.py](file:///home/thementor/Desktop/project/Nlp%20Project/demo/app.py)):**
  ```sh
  .venv/bin/python demo/app.py --host 127.0.0.1 --port 5000   # Flask web UI
  .venv/bin/python demo/app.py --cli                           # Interactive terminal mode
  .venv/bin/python demo/app.py --text "enta 3amel eh?"         # One-shot prediction
  ```
- **Verification:** All **27/27 unit tests** pass (`python3 -m unittest discover -s tests`).
