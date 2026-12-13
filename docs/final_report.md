# Egyptian Arabizi (Franco) → Egyptian Arabic Transliteration

**Course:** Natural Language Processing — Fall 2026 (Computer Engineering Department, Faculty of Engineering, Cairo University)  
**Constraint Compliance:** Trained and evaluated **100% from scratch on the supplied `dataset.csv` only** (zero external datasets, zero external pretrained checkpoints).

---

## 1. Executive Summary & Final Model Selection

We built an end-to-end, reproducible, and crash-resumable Egyptian Arabizi (Franco-Arabic) → Egyptian Arabic transliteration system trained 100% from scratch on the supplied `dataset.csv` (across CPU statistical/hybrid stages and a Colab GPU 6+6 Seq2Seq Transformer).

- **Data Recovery Breakthrough (`Cleaning v2`):** The initial conservative phonetic extractor ([clean_pairs.py](file:///home/thementor/Desktop/project/Nlp%20Project/clean_pairs.py)) retained only **3.66%** of raw Franco characters (41 whole paragraphs) due to asymmetric vowel deletion (`FR_MAP` deleting `a/e/i/o/u` while `AR_MAP` kept `ي/و`). Our upgraded [cleaning/clean_v2.py](file:///home/thementor/Desktop/project/Nlp%20Project/cleaning/clean_v2.py) recovered **90.65%** of raw Franco characters (**8,884,109** zero-leakage training pairs and **469,612** dev pairs) while rejecting script noise and semantic hallucinations.
- **English-as-Franco Domain Policy:** Every Latin/English token in the input is treated as Franco and transliterated phonetically into Egyptian Arabic script (e.g., `org` → `أورج`, `book` → `بوك`, `facebook` → `فيسبوك`, `python` → `بايثون`), while non-linguistic entities (`URLs`, `emails`, `dates`, `times`, `numbers`) are preserved via shared protected-span masking ([protected_spans.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/protected_spans.py)).
- **Stages 1–5 (`hybrid_final` — Strong CPU/Lexical Fallback):**
  - **Stage 1 (`modeling/features.py`):** Mixed-script and proclitic+digit normalization (`w10→w-10`), `soft_dedup` consonant alignment, tanween `-an` stem matching, and proclitic guards.
  - **Stage 2 (`modeling/models/statistical_lm.py`):** 1.76M-entry lexicon + 3-gram Arabic LM + 2:1 proclitic consistency rescue (`dev_10k`: `6.67%` CER).
  - **Stage 3 (`modeling/neural_data.py` & `modeling/train_neural.py`):** Word-level context `Seq2SeqRNN` (`985,905` params) and `Seq2SeqTransformer` (`1,015,121` params).
  - **Stage 4 & 5 (`modeling/models/hybrid_decoder.py`, `modeling/models/repair_stage.py`, `iterative/reranker.py`):** Upgraded in Phase 9 with protected-span masking, dual neural OOV decoding, ambiguous neural OOV rescue, and a train-only pairwise contextual linear reranker (`dev_eval_10k`: **6.23% CER**, **18.19% WER**, **14.92% EM**, `0` missing protected spans).
- **Final Selected System (`sentence_transformer` — Phase 10 Full-Sentence 6+6 Transformer, Promoted Default):**
  - **Architecture & Data:** SentencePiece Unigram (`vocab=8,192`, byte fallback, atomic protected-span tokens `⟦0⟧`..`⟦15⟧`) + 6-encoder / 6-decoder Pre-LN Transformer (`d_model=512`, `nhead=8`, `d_ff=2048`, tied embeddings) trained via [modeling/train_sentence_transformer.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/train_sentence_transformer.py) on `2,500,000` raw-orthography sentences (`sim >= 0.85`, preserving tanween `ً`) prepared by [modeling/prepare_sentence_data.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/prepare_sentence_data.py), with exact incremental KV-cache + CPU int8 FFN quantization (`beam_size=4`, `7.29 rows/s` on CPU).
  - **`dev_eval_10k` (10,000 unbiased sealed sentences):** **3.78% CER** (`0.037763`), **10.84% WER** (`0.108438`), **30.85% Exact Match** — cutting CER by **39.4% relative** (`-2.46%` abs), cutting WER by **40.4% relative** (`-7.35%` abs), and **more than doubling Exact Match** vs promoted `hybrid_final` (`6.23%` CER / `18.19%` WER / `14.92%` EM). Paired bootstrap 95% CI: **-2.478% abs CER (`[-2.569%, -2.381%]`, `P(better) = 1.000`)**.
  - **`dev_eval_10k_literal_92` (6,001 `sim >= 0.92` sentences):** **2.45% CER**, **8.18% WER**, **39.08% Exact Match**.
  - **`dev_eval_10k_no_latin` (9,385 pure-Arabic-reference sentences):** **3.53% CER**, **10.50% WER**, **31.84% Exact Match**.
  - **`gold_test_500.tsv` (500 strictly unseen gold sentences):** **95.18% Raw WordAcc** (**95.87% Ortho WordAcc**, **69.00% Exact Match**) and **98.75% CharAcc** (`1.25% CER`).
  - **`verified_195` (195 human-confirmed audit pairs):** **2.80% CER**, **7.62% WER**, **76.41% Exact Match** (`1.56% CER` on pure-Arabic `ver_195_no_latin`; `fp32`: `2.79% CER` / `1.55% no_lat`).
  - **`dev_tune_1k` (1,000 tuning passages):** **3.68% CER**, **11.00% WER**, **29.30% Exact Match**, `3,600` linguistic char errors (vs `5,549` on `hybrid_final`).
  - **4 Official `NLP-Project-F26.pdf` Examples:** `3/4` exact matches (`ana 3ayz aroo7 el gam3a` → `أنا عايز أروح الجامعة`, `ana mesh fahm el mawdoo3` → `أنا مش فاهم الموضوع`, `momken tesa3edny?` → `ممكن تساعدني؟`, plus `enta 3amel eh?` → `انت عامل ايه؟` vs ref `أنت عامل إيه؟`).
  - **Protected-Span Tradeoff Note:** `sentence_transformer` halves `protected_char_errors` (`11 → 6`, `false_protection_count = 0`), though the Seq2Seq decoder omitted `39` of `2,744` sentinel placeholders (`missing_spans = 39`, `expected_copy_failures = 198` vs `138` with `0` missing on `hybrid_final`). `hybrid_final` remains selectable via `--model hybrid_final` when deterministic `0`-missing span guarantees take priority over linguistic CER/EM.

---

## 2. End-to-End 5-Stage Pipeline

```
dataset.csv (542,947 multi-line docs, 3.25 GB)
   │
   ├─► results/modeling/source_split.csv (frozen deterministic source-group split: train / dev / review)
   │
   ├─► Stage 0: cleaning/clean_v2.py (4-core shard cleaner -> 8.88M train / 470k dev / 6.6k review)
   │      └── modeling/build_gold_test.py -> results/pairs_v2/gold_test_500.tsv (500 strictly unseen gold tests)
   │
   ├─► Stage 1 & 2: modeling/features.py -> modeling/models/statistical_lm.py
   │      └── results/models/statistical_lm.pkl.gz (1.76M lexicon + 1.49M 1-5gram char rules + 3-gram Arabic LM)
   │
   ├─► Stage 3: modeling/neural_data.py -> modeling/train_neural.py (140k/5k strict 1:1 context pairs)
   │      ├── results/models/rnn_context_best.pt         (BiGRU+Attn ±8 ctx, 985,905 params, 5.92% val word CER)
   │      ├── results/models/transformer_context_best.pt (3+3 Pre-LN Transformer, 1,015,121 params, 5.96% val word CER)
   │      └── results/models/rnn_char_best.pt            (Char-only BiGRU+Attn ablation)
   │
   ├─► Stage 4 & 5: modeling/models/hybrid_decoder.py + repair_stage.py + iterative/reranker.py
   │
   ├─► Phase 10 (Selected): modeling/prepare_sentence_data.py -> modeling/train_sentence_transformer.py
   │      └── results/models/sentence_transformer_infer.pt + spm_franco_ar.model (6+6 Pre-LN Seq2Seq, KV-cached beam=4)
   │
   └─► Deliverables: predict_submission.py (default: sentence_transformer) & demo/app.py (Flask web + CLI demo)
```

---

## 3. Gold Benchmark Construction (`results/pairs_v2/gold_test_500.tsv`)

Built by [modeling/build_gold_test.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/build_gold_test.py) with audited zero-overlap verification (`results/diagnostics/gold_test_500_audit.json`):
- **450 Unseen Natural Sentences from `review.tsv` (`tier=1, sim >= 0.94`):** Filtered purely via intrinsic source-vs-reference alignment integrity (`100%` covered Franco and Arabic tokens under `_align_core`, `soft_skeleton` edit ratio `<= 0.025`, zero Arabic diacritics or lengthened letter spam, exact punctuation parity), stratified across `1–5` (155), `6–15` (215), and `16+` (80) words from `185` distinct document IDs.
- **50 Curated Hard Edge Cases (`GOLD_EDGE_50`):** 25 English-as-Franco tech/loanword phrases (`org → أورج`, `book → بوك`, `python → بايثون`, `software → سوفتوير`), 8 longer English-in-Franco sentences, 4 double-`waw` sentences (`w ba3deen w yeb3ad w rabna`), 4 hyphenated proclitics (`le-shahr`, `wel-ma3lomat`, `fel-barnameg`), 3 mixed-script tokens (`5tوتين`, `mمكن`), 2 homographs (`fahm`), and number/digit proclitic cases (`10:30`, `w10`, `50,000`).
- **Strict Disjointness:** Verified `train_dev_overlap_count: 0` against `train.tsv`, `dev.tsv`, and all `neural_data*` splits, and `latin_in_arabic_refs: 0`.

---

## 4. Feature Representation & Stage Ablation

| System | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ | `lit_92` CER ↓ | `gold_500` WordAcc ↑ | `gold_500` CharAcc ↑ | `ver_195` CER / `no_lat` ↓ | `ver_195` EM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_v1` (fixed v1) | 16.18% | 48.90% | 1.82% | 13.50% | 70.29% | 89.98% | **2.61%** / 2.16% | 62.56% |
| `stat_word_unigram` (F1) | 13.62% | 26.19% | 8.61% | 10.03% | 91.01% | 94.69% | 5.15% / 4.03% | 67.69% |
| `stat_char_ngram` (F2) | 14.46% | 62.17% | 1.33% | 12.45% | 60.11% | 92.33% | 10.67% / 9.28% | 13.85% |
| `rnn_char` (F3 + Model 2) | 10.74% | 37.00% | 3.37% | 8.61% | 79.00% | 95.10% | 5.84% / 4.38% | 36.92% |
| `rnn_context` (F4 + Model 2 v3) | 10.27% | 35.12% | 3.71% | 8.09% | 81.70% | 95.75% | 5.29% / 3.84% | 46.67% |
| `transformer_context` (F4 + Model 3 v3) | 10.56% | 35.30% | 3.69% | 8.38% | 81.52% | 95.57% | 5.70% / 4.31% | 44.62% |
| `stat_viterbi_lm` (Model 1 v4) | 6.67% | 19.19% | 13.15% | 4.54% | 94.01% | 98.49% | 3.06% / 1.53% | 71.79% |
| `hybrid_no_repair` (Model 4) | 6.50% | 18.69% | 13.72% | 4.39% | 94.54% | 98.66% | 2.91% / 1.40% | 74.36% |
| `hybrid_final` (v4 baseline) | 6.42% | 18.30% | 14.46% | 4.30% | 95.09% | **98.79%** | 2.90% / **1.37%** | 75.38% |
| `hybrid_final` (Phase 9 promoted) | 6.23% | 18.19% | 14.92% | 4.04% | — | — | — | — |
| **`sentence_transformer` (6+6 KV int8, Selected)** | **3.78%** | **10.84%** | **30.85%** | **2.45%** | **95.18%** | 98.75% | **2.80%** / 1.56% | **76.41%** |

**Progression Summary (`dev_eval_10k`):**
- `baseline_v1` (16.18%) → v1 `hybrid_final` (8.00%) → v2 `hybrid_final` (7.22%) → v4 `hybrid_final` (6.42%) → Phase 9 `hybrid_final` (6.23%) → **Phase 10 `sentence_transformer` (`3.78%` CER / `10.84%` WER / `30.85%` EM)**.
- Length-bucket progression on `dev_eval_10k` (`sentence_transformer`): `1–5` words: **4.36% CER / 63.64% EM**; `6–15` words: **3.92% CER / 39.59% EM**; `16+` words: **3.72% CER / 20.77% EM**.
- Complete validation outputs are saved in [sentence_transformer_val.json](file:///home/thementor/Desktop/project/Nlp%20Project/results/experiments/sentence_transformer_val.json) and [final_submission_validation.json](file:///home/thementor/Desktop/project/Nlp%20Project/results/experiments/final_submission_validation.json).

---

## 5. Deliverables, Submission & Verification (`NLP-Project-F26.pdf`)

1. **Final Project Document:** This report ([docs/final_report.md](file:///home/thementor/Desktop/project/Nlp%20Project/docs/final_report.md)), [README.md](file:///home/thementor/Desktop/project/Nlp%20Project/README.md), and [PROGRESS.md](file:///home/thementor/Desktop/project/Nlp%20Project/PROGRESS.md) covering all pipeline stages, preprocessing, feature extraction (4 representations), multiple model families, CER/WER/Exact-Match comparisons, and final model selection.
2. **Code & Notebooks:** Preprocessing ([cleaning/clean_v2.py](file:///home/thementor/Desktop/project/Nlp%20Project/cleaning/clean_v2.py), [modeling/prepare_sentence_data.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/prepare_sentence_data.py)), training ([modeling/models/statistical_lm.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/models/statistical_lm.py), [modeling/train_neural.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/train_neural.py), [modeling/train_sentence_transformer.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/train_sentence_transformer.py), [notebooks/train_sentence_transformer_colab.ipynb](file:///home/thementor/Desktop/project/Nlp%20Project/notebooks/train_sentence_transformer_colab.ipynb)), evaluation ([modeling/eval_suite.py](file:///home/thementor/Desktop/project/Nlp%20Project/modeling/eval_suite.py)), and submission ([predict_submission.py](file:///home/thementor/Desktop/project/Nlp%20Project/predict_submission.py)).
3. **Final Model Weights (`results/models/`):** Compact inference checkpoint `sentence_transformer_infer.pt` (`184.4 MB`) + `spm_franco_ar.model` (`371 KB`) (alongside `sentence_transformer_best.pt`, `statistical_lm.pkl.gz`, `rnn_char_best.pt`, `rnn_context_best.pt`, `transformer_context_best.pt`, `reranker_v1.json`, and `hybrid_config.json`).
4. **Working Demo & Submission CLI Verification:** Verified via end-to-end 10-row multi-line submission dry-run (`predict_submission.py --model sentence_transformer`, 10/10 non-empty verified outputs), `demo/app.py --text` + Flask API `/health` & `/api/transliterate`, and **60/60 unit tests** passing across [tests/](file:///home/thementor/Desktop/project/Nlp%20Project/tests/).

---

## 6. Detailed Documentation Index

- **[Documentation Hub & System Map](./README.md)**
- **[Engineering Postmortem: Problems Faced & Solutions](./problems_and_solutions.md)** — Detailed root-cause and fix guide for all 12 engineering challenges (`Cleaning v1` data loss, English-as-Franco, proclitic `2:1` merges, `w` poisoning, OOV loops, Transformer Pre-LN, `soft_dedup`, tanween/glottal alignment, compound proclitics, `2:1` proclitic rescue, `DOUBLE_WAW_RE`, CPU/RAM scaling).
- **[Stage 0 — Data Cleaning v2 & Split Isolation](./stage_0_data_cleaning.md)**
- **[Stage 1 — Features, Normalization & Phonetic Alignment](./stage_1_features_and_alignment.md)**
- **[Stage 2 — Statistical Contextual Viterbi + 3-Gram LM (Model 1 v4)](./stage_2_statistical_lm.md)**
- **[Stage 3 — Contextual Neural Seq2Seq Models (BiGRU+Attn & Transformer v3)](./stage_3_neural_models.md)**
- **[Stage 4 & 5 — Hybrid Ensemble Decoder & Post-Decode Repair](./stage_4_5_hybrid_and_repair.md)**
- **[Evaluation, Gold Benchmark (`gold_test_500`), Testing & Deployment Runbook](./evaluation_and_deployment.md)**
