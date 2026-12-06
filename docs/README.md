# Technical Documentation Hub

Complete engineering documentation for **Egyptian Arabizi (Franco) → Egyptian Arabic Transliteration**, built 100% from scratch on local CPU (`Intel Core i5-8400H`, 4 cores, 15 GB RAM, `torch 2.6.0+cpu`) using **only `dataset.csv`** (zero external datasets or pretrained weights).

---

## End-to-End 5-Stage System Architecture

```
dataset.csv (542,947 multi-line documents, 3.25 GB)
   │
   ├─► results/modeling/source_split.csv (frozen zero-leakage source-group split)
   │
   ├─► Stage 0: Data Cleaning v2 (cleaning/phonetics.py, cleaning/clean_v2.py)
   │      ├── results/pairs_v2/train.tsv   (8,884,109 pairs)
   │      ├── results/pairs_v2/dev.tsv     (469,612 pairs -> dev_eval_10k.tsv, dev_tune_1k.tsv)
   │      └── results/pairs_v2/review.tsv  (6,589 pairs -> build_gold_test.py -> gold_test_500.tsv)
   │
   ├─► Stage 1: Normalization, Alignment & Feature Representations (modeling/features.py)
   │      └── normalize_mixed_and_digit_tokens, _align_core (soft_dedup, _tanween_stem, glottal, proclitic), F1-F4
   │
   ├─► Stage 2: Statistical Contextual Viterbi + 3-Gram LM (modeling/models/statistical_lm.py)
   │      └── results/models/statistical_lm.pkl.gz (1.76M lexicon + 1.49M 1-5gram chars + 3-gram LM)
   │
   ├─► Stage 3: Contextual Neural Seq2Seq Models (modeling/neural_data.py, modeling/train_neural.py)
   │      ├── results/models/rnn_context_best.pt         (Seq2SeqRNN, 985,905 params, 5.92% val word CER)
   │      ├── results/models/transformer_context_best.pt (Seq2SeqTransformer, 1,015,121 params, 5.96% val word CER)
   │      └── results/models/rnn_char_best.pt            (F3 char-only ablation, 434,738 params)
   │
   ├─► Stage 4: Hybrid Beam-8 Ensemble Decoder (modeling/models/hybrid_decoder.py)
   │      └── results/models/hybrid_config.json (lambda_lm=0.06, rnn=0.15, trans=0.12, ambig=0.94)
   │
   ├─► Stage 5: Post-Decode Contextual Repair (modeling/models/repair_stage.py)
   │      └── PostDecodeRepairer (OOV loop/double-waw recovery + bidirectional trigram/neural polish)
   │
   └─► Evaluation & Deployment (eval_suite.py, error_analysis.py, predict_submission.py, demo/app.py)
```

---

## Documentation Index

| Document | Scope | Key Modules Covered |
|---|---|---|
| [Executive Final Report](./final_report.md) | High-level project report, v1 → v2 → v4 progression, final selection, and summary tables | Entire system |
| [Problems Faced & Solutions](./problems_and_solutions.md) | Detailed engineering postmortem of all **12 technical problems**, symptoms, root causes, fixes, and before/after metrics | `cleaning/`, `modeling/`, `tests/` |
| [Stage 0 — Data Cleaning v2 & Split Isolation](./stage_0_data_cleaning.md) | Phonetic normalization (`sound_v2`, `soft_skeleton`), unequal-line DP alignment, anti-hallucination gate, `source_split.csv`, and `--resume` shards | [phonetics.py](../cleaning/phonetics.py), [clean_v2.py](../cleaning/clean_v2.py), [clean_pairs.py](../clean_pairs.py) |
| [Stage 1 — Features & Word/Char Alignment](./stage_1_features_and_alignment.md) | Tokenization, mixed-script/digit normalization, banded DP alignment (`soft_dedup`, tanween, glottal, `2:1`/`1:2`), `letters_v2`, F1–F4 benchmarks | [features.py](../modeling/features.py) |
| [Stage 2 — Statistical Viterbi + 3-Gram LM](./stage_2_statistical_lm.md) | Two-pass low-RAM counting, Stupid-Backoff 3-gram LM, compound proclitics, `2:1` proclitic consistency rescue, beam-8 Viterbi, `v1 → v4` gains | [statistical_lm.py](../modeling/models/statistical_lm.py) |
| [Stage 3 — Contextual Neural Seq2Seq Models](./stage_3_neural_models.md) | Curated strict `1:1` context data (`140k`/`5k`), `Seq2SeqRNN` (`985,905` params), 3+3 Pre-LN `Seq2SeqTransformer` (`1,015,121` params), decoding loop guards | [neural_data.py](../modeling/neural_data.py), [seq2seq_rnn.py](../modeling/models/seq2seq_rnn.py), [seq2seq_transformer.py](../modeling/models/seq2seq_transformer.py), [train_neural.py](../modeling/train_neural.py) |
| [Stage 4 & 5 — Hybrid Decoder & Post-Decode Repair](./stage_4_5_hybrid_and_repair.md) | Confidence-gated centered neural rescoring, OOV candidate fusion, `PostDecodeRepairer` Pass A/B, and Stage 5 ablation | [hybrid_decoder.py](../modeling/models/hybrid_decoder.py), [repair_stage.py](../modeling/models/repair_stage.py) |
| [Evaluation, Gold Benchmark & Deployment](./evaluation_and_deployment.md) | `gold_test_500.tsv` construction & audit, unified metrics & error taxonomy, batch caching, unit tests (`33/33`), submission CLI, and Flask/CLI demo | [build_gold_test.py](../modeling/build_gold_test.py), [metrics.py](../modeling/metrics.py), [eval_suite.py](../modeling/eval_suite.py), [predict_submission.py](../predict_submission.py), [demo/app.py](../demo/app.py) |

---

## Quick-Glance Headline Results (`hybrid_final` = Model 4 + Stage 5 Repair)

| Benchmark | Metric | Baseline (`baseline_v1`) | `stat_viterbi_lm` (v4) | `hybrid_no_repair` | `hybrid_final` (Selected) |
|---|---|---:|---:|---:|---:|
| **`gold_test_500.tsv`** *(500 unseen)* | Raw WordAcc / CharAcc | 70.29% / 89.98% | 94.01% / 98.49% | 94.54% / 98.66% | **95.09%** (`96.11%` ortho) / **98.79%** |
| **`gold_test_500.tsv`** *(500 unseen)* | Exact Match (EM) | 16.60% | 63.80% | 66.00% | **69.00%** |
| **`dev_eval_10k.tsv`** *(10,000 unbiased)* | CER ↓ / WER ↓ / EM ↑ | 16.18% / 48.90% / 1.82% | 6.67% / 19.19% / 13.15% | 6.50% / 18.69% / 13.72% | **6.42%** / **18.30%** / **14.46%** |
| **`dev_eval_10k_literal_92`** *(6,001 `sim>=0.92`)* | CER ↓ | 13.50% | 4.54% | 4.39% | **4.30%** |
| **`dev_eval_10k_no_latin`** *(9,385 pure Arabic)* | CER ↓ / WER ↓ / EM ↑ | 15.85% / 48.59% / 1.89% | 5.91% / 18.34% / 14.01% | 5.73% / 17.85% / 14.62% | **5.65%** / **17.45%** / **15.41%** |
| **`verified_195`** *(human-verified)* | CER (`no_lat`) ↓ / EM ↑ | **2.61%** (2.16%) / 62.56% | 3.06% (1.53%) / 71.79% | 2.91% (1.40%) / 74.36% | 2.90% (**1.37%**) / **75.38%** |
| **`dev_v1_61k`** *(61,828 legacy)* | CER ↓ / WER ↓ / EM ↑ | — | — | 2.69% / 7.95% / 70.16% | **2.57%** / **7.44%** / **72.22%** |
| **Untransliterated Latin Leftovers** | `dev_eval_10k` words | 5,983 (3.24%) | **0 (0.00%)** | **0 (0.00%)** | **0 (0.00%)** |
