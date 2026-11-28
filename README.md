# Egyptian Arabizi → Egyptian Arabic

Transliterates Egyptian Arabizi (Franco-Arabic) such as `n2l w t7weel el ta2a`, `enta 3amel eh?`, and English loanwords (`org`, `book`) phonetically into Egyptian Arabic script (`نقل وتحويل الطاقة`, `أنت عامل إيه؟`, `أورج`, `بوك`). Built strictly from the supplied `dataset.csv` with **zero external datasets or pretrained weights**.

## Final Results Leaderboard (v2)

Evaluated on **10,000 unbiased held-out sentences** (`results/pairs_v2/dev_eval_10k.tsv`, plus `sim >= 0.92` literal subset `lit_92`), **195 human-confirmed audit pairs** (`results/pairs/verified_pairs.csv` + 190 pure-Arabic `no_lat` subset), and **61,828 legacy v1 dev passages**:

| System | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ | `lit_92` CER ↓ | Latin Leftover | `ver_195` CER / `no_lat` ↓ | `ver_195` EM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_v1` (fixed v1 lookup) | 16.18% | 48.90% | 1.82% | 13.50% | 5,983 | **2.61%** / 2.16% | 62.56% |
| F1: `stat_word_unigram` (v2 data) | 14.97% | 32.74% | 6.50% | 11.37% | 12,548 | 6.41% / 5.25% | 49.23% |
| F2: `stat_char_ngram` (1–5gram char) | 14.38% | 62.38% | 1.32% | 12.35% | **0** | 10.70% / 9.30% | 13.85% |
| F3 + Model 2: `rnn_char` (BiGRU+Attn) | 10.66% | 36.87% | 3.41% | 8.51% | **0** | 5.73% / 4.26% | 37.95% |
| F4 + Model 2: `rnn_context` (BiGRU+Attn ±8 ctx) | 11.27% | 36.94% | 3.51% | 9.14% | **0** | 6.97% / 5.50% | 35.90% |
| F4 + Model 3: `transformer_context` (Pre-LN ±8 ctx) | 12.10% | 39.19% | 2.95% | 9.96% | **0** | 7.43% / 5.96% | 30.26% |
| Model 1: `stat_viterbi_lm` (1.59M lex + 3-gram LM) | 7.42% | 21.58% | 11.37% | 5.25% | **0** | 3.48% / **1.94%** | **66.67%** |
| **Model 4: `hybrid_final` (Selected)** | **7.22%** | **20.82%** | **12.26%** | **5.06%** | **0** | 3.83% / 2.30% | 65.13% |

On `dev_eval_10k_no_latin` (9,385 pure-Arabic-reference sentences), `hybrid_final` scores **6.47% CER**, **20.00% WER**, and **13.06% Exact Match**. On legacy `dev_v1_61k`, `hybrid_final` achieves **3.13% CER**, **9.27% WER**, and **65.68% Exact Match**.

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
.venv/bin/python demo/app.py --text "enta 3amel eh? org book"
```

### 3. Generate Hidden Test-Set Submission
```sh
.venv/bin/python predict_submission.py --input test.csv --output submission.csv --model hybrid_final --resume
```
Supports multi-line paragraphs, atomic shard checkpointing (`--resume`), and automatic ID/row verification.

### 4. Reproducing Cleaning & Training (All Resumable)
```sh
# Phase 1: Cleaning v2 (90.65% Franco chars kept -> 8.88M train / 470k dev pairs)
.venv/bin/python cleaning/clean_v2.py --workers 4 --chunk-size 10000 --resume

# Phase 4A: Model 1 v2 (Statistical Viterbi + 3-gram Arabic LM, sim >= 0.80)
.venv/bin/python modeling/models/statistical_lm.py --min-sim 0.80 --workers 3 --chunk-size 500000 --resume

# Phase 4B: Strict 1:1 Neural Data v2 + PyTorch BiGRU+Attention & Pre-LN Transformer
.venv/bin/python modeling/neural_data.py --output-dir results/models/neural_data_v2 --train-size 120000 --val-size 4000 --max-per-type 60 --min-sim 0.88 --resume
.venv/bin/python modeling/train_neural.py --model rnn --features context --data-dir results/models/neural_data_v2 --run-name rnn_context --epochs 8 --batch-size 256 --lr 3e-3 --resume
.venv/bin/python modeling/train_neural.py --model transformer --features context --data-dir results/models/neural_data_v2 --run-name transformer_context --epochs 8 --batch-size 256 --lr 2.5e-3 --resume
.venv/bin/python modeling/train_neural.py --model rnn --features char --data-dir results/models/neural_data_v2 --run-name rnn_char --epochs 8 --batch-size 256 --lr 3e-3 --resume

# Phase 4C & 5: Tune Teacher-Forced Hybrid Model 4, Evaluate & Generate Error Analysis
.venv/bin/python modeling/models/hybrid_decoder.py --tune
.venv/bin/python modeling/eval_suite.py --models baseline_v1 stat_word_unigram stat_char_ngram stat_viterbi_lm rnn_char rnn_context transformer_context hybrid_final --output results/experiments/all_eval.json
.venv/bin/python modeling/error_analysis.py
```

### 5. Run Tests
```sh
.venv/bin/python -m unittest discover -s tests -v
```

## Key Project Files

- **Report & Tracking:** [Final Project Document](docs/final_report.md) · [Error Analysis](results/experiments/error_analysis.md) · [Progress & Runbook](PROGRESS.md)
- **Data Cleaning:** [Cleaning v2](cleaning/clean_v2.py) · [Phonetics v2](cleaning/phonetics.py) · [Original v1 Cleaner](clean_pairs.py)
- **Features & Evaluation:** [Features & Aligners](modeling/features.py) · [Metrics & Taxonomy](modeling/metrics.py) · [Evaluation Suite](modeling/eval_suite.py) · [Error Analysis](modeling/error_analysis.py)
- **Models:** [Statistical Viterbi+LM (M1)](modeling/models/statistical_lm.py) · [BiGRU+Attention (M2)](modeling/models/seq2seq_rnn.py) · [Transformer (M3)](modeling/models/seq2seq_transformer.py) · [Hybrid Decoder (M4)](modeling/models/hybrid_decoder.py) · [PyTorch Trainer](modeling/train_neural.py)
- **Deliverables:** [Submission CLI](predict_submission.py) · [Flask/CLI Demo](demo/app.py) · [Unit Tests](tests/)
