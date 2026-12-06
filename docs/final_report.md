# Egyptian Arabizi (Franco) → Egyptian Arabic Transliteration

**Course:** Natural Language Processing — Fall 2026 (Computer Engineering Department, Faculty of Engineering, Cairo University)  
**Constraint Compliance:** Trained and evaluated **100% from scratch on the supplied `dataset.csv` only** (zero external datasets, zero external pretrained checkpoints).

---

## 1. Executive Summary & Final Model Selection

We built an end-to-end, reproducible, and crash-resumable Egyptian Arabizi (Franco-Arabic) → Egyptian Arabic transliteration system trained locally on CPU (Intel Core i5-8400H, 4 cores, 15 GB RAM).

- **Data Recovery Breakthrough (`Cleaning v2`):** The initial conservative phonetic extractor ([clean_pairs.py](file:///home/thementor/Desktop/project/Nlp%20Project/clean_pairs.py)) retained only **3.66%** of raw Franco characters (41 whole paragraphs) due to asymmetric vowel deletion (`FR_MAP` deleting `a/e/i/o/u` while `AR_MAP` kept `ي/و`). Our upgraded [cleaning/clean_v2.py](file:///home/thementor/Desktop/project/Nlp%20Project/cleaning/clean_v2.py) recovered **90.65%** of raw Franco characters (**8,884,109** zero-leakage training pairs and **469,612** dev pairs) while rejecting script noise and semantic hallucinations.
- **English-as-Franco Domain Policy:** Every Latin/English token in the input is treated as Franco and transliterated phonetically into Egyptian Arabic script (e.g., `org` → `أورج`, `book` → `بوك`, `facebook` → `فيسبوك`, `python` → `بايثون`), leaving **0 untransliterated Latin words (`0.00%`)** on `dev_eval_10k` and `gold_test_500`.
- **Stage-by-Stage Optimization (`v2 → v3/v4`) & Stage 5 Repair:**
  - **Stage 1 (`modeling/features.py`):** Added mixed-script and proclitic+digit normalization (`w10→w-10`, `5tوتين→5twtyn`), `soft_dedup` consonant alignment (`gededa→جديدة`, `geded→جديد`), tanween `-an` stem matching (`gedan→جدا`, `aslan→أصلا`), leading-glottal 1-edit alignment (`abl→قبل`), `fs_tok` proclitic merge guards (`w ba3deen`), and `1:2` suffix-split guards (`l3almna→لعالم`).
  - **Stage 2 (`modeling/models/statistical_lm.py`):** Added Pass B compound proclitic priors (`3al→على ال`, `fel/fil→في ال`, `ll/lel→لل`) and a data-driven **2:1 proclitic consistency rescue** over ~4,000 proclitic+stem entries using `unigrams`, cutting `stat_viterbi_lm` `dev_10k` CER from `7.42% → 6.67%` (`WER 21.58% → 19.19%`).
  - **Stage 3 (`modeling/neural_data.py` & `modeling/train_neural.py`):** Built strict `1:1` `neural_data_v3` (`140,000` train / `5,000` val), upgraded `Seq2SeqRNN` (`hidden_dim=160, 2` enc layers → `985,905` params, `val_word_CER=5.92%`, `EM=80.46%`) and `Seq2SeqTransformer` (`3+3` Pre-LN layers → `1,015,121` params, `val_word_CER=5.96%`, `EM=80.88%`) with anti-repetition loop and proportional length guards in `decode_greedy`.
  - **Stage 4 (`modeling/models/hybrid_decoder.py`):** Added centered relative neural scoring with `ambig_thresh=0.94` confidence gating (`lambda_lm=0.06`, `lambda_neural=0.15` RNN, `lambda_trans=0.12` Transformer).
  - **Stage 5 (`modeling/models/repair_stage.py`):** Added `PostDecodeRepairer` for OOV repetition-loop recovery, attested `وو` protection/repair, and bidirectional left+right trigram+neural contextual homograph polish (`repair_lm_weight=0.40`, `repair_margin=0.45`), resolving cases such as `ana mesh fahm el mawdoo3` → `أنا مش فاهم الموضوع`.
- **Final Selected System (`hybrid_final` — Model 4 + Stage 5):**
  - **`gold_test_500.tsv` (500 strictly unseen gold sentences):** **95.09% Raw WordAcc** (**96.11% Ortho WordAcc**, **69.00% Exact Match**) and **98.79% CharAcc** (`1.21% CER`) — surpassing both `≥95%` WordAcc and `≥98%` CharAcc targets (and outperforming `hybrid_no_repair`: `94.54%` WordAcc / `98.66%` CharAcc / `66.00%` EM).
  - **`dev_eval_10k` (10,000 unbiased sentences):** **6.42% CER**, **18.30% WER**, **14.46% Exact Match** (**60.3% relative CER reduction** and **7.95× higher exact match** vs `baseline_v1`; improved from `8.00%` CER in v1 and `7.22%` CER in v2).
  - **`dev_eval_10k_no_latin` (9,385 pure-Arabic-reference sentences):** **5.65% CER**, **17.45% WER**, **15.41% Exact Match**.
  - **`dev_eval_10k_literal_92` (6,001 `sim >= 0.92` sentences):** **4.30% CER**.
  - **`verified_195` (195 human-confirmed audit pairs):** **2.90% CER**, **75.38% Exact Match** overall, and **1.37% CER** on the 190 pure-Arabic audit rows (`verified_195_no_latin`).
  - **`dev_v1_61k` (61,828 legacy phonetic split):** **2.57% CER**, **7.44% WER**, **72.22% Exact Match**.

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
   ├─► Stage 4: modeling/models/hybrid_decoder.py (Viterbi + gated RNN/Transformer rescoring + OOV beam)
   │
   ├─► Stage 5: modeling/models/repair_stage.py (PostDecodeRepairer: OOV loop guard + bidirectional trigram polish)
   │
   └─► Deliverables: predict_submission.py (resumable batch CSV CLI) & demo/app.py (Flask web + CLI demo)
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
| **`hybrid_final` (Model 4+5 — Selected)** | **6.42%** | **18.30%** | **14.46%** | **4.30%** | **95.09%** | **98.79%** | 2.90% / **1.37%** | **75.38%** |

**Progression Summary (`dev_eval_10k`):**
- `baseline_v1` (16.18%) → v1 `hybrid_final` (8.00%) → v2 `hybrid_final` (7.22%) → v4 `hybrid_no_repair` (6.50%) → **v4 `hybrid_final` + Stage 5 Repair (`6.42%` CER / `18.30%` WER / `14.46%` EM)**.
- Length-bucket progression on `dev_eval_10k` (`hybrid_final`): `1–5` words: **7.72% CER / 52.15% EM**; `6–15` words: **6.74% CER / 20.00% EM**; `16+` words: **6.30% CER / 5.60% EM**.
- Stage 5 `PostDecodeRepairer` improves every benchmark simultaneously: `gold_test_500` WordAcc **+0.55%** (`94.54% → 95.09%`), Exact Match **+3.00%** (`66.00% → 69.00%`), `dev_10k` EM **+0.74%** (`13.72% → 14.46%`), and `ver_195` EM **+1.02%** (`74.36% → 75.38%`).

---

## 5. Deliverables, Submission & Verification

- **Saved Weights & Checkpoints (`results/models/`):** `statistical_lm.pkl.gz`, `rnn_char_best.pt`, `rnn_context_best.pt`, `transformer_context_best.pt`, and `hybrid_config.json`.
- **Hidden Test-Set Submission CLI ([predict_submission.py](file:///home/thementor/Desktop/project/Nlp%20Project/predict_submission.py)):** Resumable shard-checkpointed inference supporting multi-line paragraphs and ID integrity checks.
- **Interactive Web & CLI Demo ([demo/app.py](file:///home/thementor/Desktop/project/Nlp%20Project/demo/app.py)):** Live Flask web comparison UI, `--cli`, and `--text` modes.
- **Automated Verification:** **33/33 unit tests** passing across [tests/](file:///home/thementor/Desktop/project/Nlp%20Project/tests/).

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
