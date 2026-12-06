# Egyptian Arabizi → Egyptian Arabic

Transliterates Egyptian Arabizi (Franco-Arabic) such as `n2l w t7weel el ta2a`, `enta 3amel eh?`, and English loanwords (`org`, `book`) phonetically into Egyptian Arabic script (`نقل وتحويل الطاقة`, `أنت عامل إيه؟`, `أورج`, `بوك`). Built strictly from the supplied `dataset.csv` with **zero external datasets or pretrained weights**.

## Final Results Leaderboard (v4 Pipeline + Stage 5 Repair)

Evaluated on **10,000 unbiased held-out sentences** (`results/pairs_v2/dev_eval_10k.tsv`, plus `sim >= 0.92` literal subset `lit_92`), **500 strictly unseen gold test sentences** (`results/pairs_v2/gold_test_500.tsv` — 450 strict 1:1 `review.tsv` pairs + 50 curated `GOLD_EDGE_50` sentences), **195 human-confirmed audit pairs** (`results/pairs/verified_pairs.csv` + `no_lat` pure-Arabic subset), and **61,828 legacy v1 dev passages**:

| System | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ | `lit_92` CER ↓ | `gold_500` WordAcc / CharAcc ↑ | Latin Leftover | `ver_195` CER / `no_lat` ↓ | `ver_195` EM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_v1` (fixed v1 lookup) | 16.18% | 48.90% | 1.82% | 13.50% | 70.29% / 89.98% | 5,983 | **2.61%** / 2.16% | 62.56% |
| F1: `stat_word_unigram` (v4 data) | 13.62% | 26.19% | 8.61% | 10.03% | 91.01% / 94.69% | 11,829 | 5.15% / 4.03% | 67.69% |
| F2: `stat_char_ngram` (1–5gram char) | 14.46% | 62.17% | 1.33% | 12.45% | 60.11% / 92.33% | **0** | 10.67% / 9.28% | 13.85% |
| F3 + Model 2: `rnn_char` (BiGRU+Attn) | 10.74% | 37.00% | 3.37% | 8.61% | 79.00% / 95.10% | **0** | 5.84% / 4.38% | 36.92% |
| F4 + Model 2: `rnn_context` (v3, ±8 ctx) | 10.27% | 35.12% | 3.71% | 8.09% | 81.70% / 95.75% | **0** | 5.29% / 3.84% | 46.67% |
| F4 + Model 3: `transformer_context` (v3, 3+3 Pre-LN) | 10.56% | 35.30% | 3.69% | 8.38% | 81.52% / 95.57% | **0** | 5.70% / 4.31% | 44.62% |
| Model 1: `stat_viterbi_lm` (1.76M lex + 3-gram LM) | 6.67% | 19.19% | 13.15% | 4.54% | 94.01% / 98.49% | **0** | 3.06% / 1.53% | 71.79% |
| Model 4 (`hybrid_no_repair`): Hybrid Stat + RNN + Trans | 6.50% | 18.69% | 13.72% | 4.39% | 94.54% / 98.66% | **0** | 2.91% / 1.40% | 74.36% |
| **Model 4+5 (`hybrid_final` — Selected)** | **6.42%** | **18.30%** | **14.46%** | **4.30%** | **95.09% / 98.79%** | **0** | 2.90% / **1.37%** | **75.38%** |

- On `gold_test_500.tsv`, `hybrid_final` exceeds both accuracy gates: **95.09% Raw WordAcc** (**96.11% Ortho WordAcc**, **69.00% Exact Match**) and **98.79% CharAcc** (`CER = 1.21%`).
- On `dev_eval_10k_no_latin` (9,385 pure-Arabic-reference sentences), `hybrid_final` scores **5.65% CER**, **17.45% WER**, and **15.41% Exact Match**.
- On legacy `dev_v1_61k`, `hybrid_final` achieves **2.57% CER**, **7.44% WER**, and **72.22% Exact Match**.

## Quickstart

### 1. Environment Setup
```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Interactive Demo (Web UI & CLI)
```sh
# Flask web UI at http://127.0.0.1:5000 (supports live model comparison)
.venv/bin/python demo/app.py --host 127.0.0.1 --port 5000

# Interactive CLI or single sentence
.venv/bin/python demo/app.py --cli
.venv/bin/python demo/app.py --text "enta 3amel eh? org book w ba3deen w10 le-shahr"
```

### 3. Generate Hidden Test-Set Submission
```sh
.venv/bin/python predict_submission.py --input test.csv --output submission.csv --model hybrid_final --resume
```
Supports multi-line paragraphs, atomic shard checkpointing (`--resume`), and automatic ID/row verification.

### 4. Reproducing Cleaning, Gold Test & Training (All Resumable)
```sh
# Phase 1: Cleaning v2 (90.65% Franco chars kept -> 8.88M train / 470k dev pairs)
.venv/bin/python cleaning/clean_v2.py --workers 4 --chunk-size 10000 --resume

# Build 500-record strictly unseen gold test set (450 strict review.tsv + 50 GOLD_EDGE_50)
.venv/bin/python modeling/build_gold_test.py

# Statistical Viterbi + 3-gram Arabic LM (v4 alignment + proclitic consistency rescue)
.venv/bin/python modeling/models/statistical_lm.py --min-sim 0.80 --workers 3 --chunk-size 500000 --output results/models/statistical_lm.pkl.gz --work-dir results/models/stat_lm_v4_work --resume

# Strict 1:1 Neural Data v3 (140k/5k) + PyTorch BiGRU+Attn & 3+3 Pre-LN Transformer
.venv/bin/python modeling/neural_data.py --output-dir results/models/neural_data_v3 --train-size 140000 --val-size 5000 --resume
.venv/bin/python modeling/train_neural.py --model rnn --features context --data-dir results/models/neural_data_v3 --run-name rnn_context --epochs 8 --batch-size 256 --lr 3e-3 --hidden-dim 160 --num-layers 2 --resume
.venv/bin/python modeling/train_neural.py --model transformer --features context --data-dir results/models/neural_data_v3 --run-name transformer_context --epochs 8 --batch-size 256 --lr 2.5e-3 --num-layers 3 --resume

# Tune Hybrid Ensemble (Stat + RNN + Transformer) + Stage 5 PostDecodeRepairer, then evaluate
.venv/bin/python modeling/models/hybrid_decoder.py --tune
.venv/bin/python modeling/eval_suite.py --models baseline_v1 stat_word_unigram stat_char_ngram stat_viterbi_lm --output results/experiments/model1_eval.json
.venv/bin/python modeling/eval_suite.py --models rnn_char rnn_context transformer_context --output results/experiments/milestone3_eval.json
.venv/bin/python modeling/eval_suite.py --models hybrid_no_repair hybrid_final --include-dev-v1 --output results/experiments/hybrid_full_eval.json
.venv/bin/python modeling/error_analysis.py
```

### 5. Run Tests
```sh
.venv/bin/python -m unittest discover -s tests -v
```

## Key Project Files

- **Report & Tracking:** [Documentation Hub](docs/README.md) · [Problems & Solutions](docs/problems_and_solutions.md) · [Final Project Document](docs/final_report.md) · [Error Analysis](results/experiments/error_analysis.md) · [Progress & Runbook](PROGRESS.md)
- **Stage Docs:** [Stage 0 Cleaning](docs/stage_0_data_cleaning.md) · [Stage 1 Features](docs/stage_1_features_and_alignment.md) · [Stage 2 Stat LM](docs/stage_2_statistical_lm.md) · [Stage 3 Neural](docs/stage_3_neural_models.md) · [Stage 4 & 5 Hybrid/Repair](docs/stage_4_5_hybrid_and_repair.md) · [Eval & Deployment](docs/evaluation_and_deployment.md)
- **Data Cleaning & Gold Benchmark:** [Cleaning v2](cleaning/clean_v2.py) · [Phonetics v2](cleaning/phonetics.py) · [Gold Test 500 Builder](modeling/build_gold_test.py) · [Original v1 Cleaner](clean_pairs.py)
- **Features & Evaluation:** [Features & Aligners](modeling/features.py) · [Metrics & Taxonomy](modeling/metrics.py) · [Evaluation Suite](modeling/eval_suite.py) · [Error Analysis](modeling/error_analysis.py)
- **Models & Repair:** [Statistical Viterbi+LM (M1)](modeling/models/statistical_lm.py) · [BiGRU+Attention (M2)](modeling/models/seq2seq_rnn.py) · [Transformer (M3)](modeling/models/seq2seq_transformer.py) · [Hybrid Decoder (M4)](modeling/models/hybrid_decoder.py) · [Stage 5 Post-Decode Repair (M5)](modeling/models/repair_stage.py) · [PyTorch Trainer](modeling/train_neural.py)
- **Deliverables:** [Submission CLI](predict_submission.py) · [Flask/CLI Demo](demo/app.py) · [Unit Tests](tests/)
