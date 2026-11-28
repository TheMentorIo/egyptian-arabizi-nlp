# Egyptian Arabizi → Egyptian Arabic

Transliterates Egyptian Arabizi (Franco-Arabic) such as `n2l w t7weel el ta2a` and `enta 3amel eh?` into Egyptian Arabic script (`نقل وتحويل الطاقة`, `إنت عامل إيه؟`). Built strictly from the supplied `dataset.csv` with **zero external datasets or pretrained weights**.

## Final Results Leaderboard

Evaluated on **10,000 unbiased held-out sentences** (`results/pairs_v2/dev_eval_10k.tsv`), **195 human-confirmed audit pairs** (`results/pairs/verified_pairs.csv`), and **61,828 legacy v1 dev passages**:

| System | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ | `ver_195` CER ↓ | `ver_195` EM ↑ |
|---|---:|---:|---:|---:|---:|
| `baseline_v1` (fixed v1 lookup) | 16.18% | 48.90% | 1.82% | **2.61%** | 62.56% |
| F1: `stat_word_unigram` (v2 data) | 15.73% | 29.94% | 6.06% | 6.57% | 53.85% |
| F2: `stat_char_ngram` (1–5gram char) | 14.30% | 62.25% | 1.33% | 10.63% | 13.85% |
| F3 + Model 2: `rnn_char` (BiGRU+Attn) | 17.12% | 55.43% | 1.96% | 11.86% | 24.62% |
| F4 + Model 2: `rnn_context` (BiGRU+Attn ±8 ctx) | 13.93% | 43.28% | 2.40% | 8.73% | 28.72% |
| F4 + Model 3: `transformer_context` (±8 ctx) | 25.48% | 68.21% | 0.04% | 27.95% | 0.51% |
| Model 1: `stat_viterbi_lm` (1.77M lex + 3-gram LM) | 8.40% | 25.98% | 9.12% | 3.63% | 66.67% |
| **Model 4: `hybrid_final` (Selected)** | **8.00%** | **23.95%** | **9.78%** | 3.56% | **67.69%** |

On the legacy `dev_v1_61k` split, `hybrid_final` achieves **3.12% CER**, **10.02% WER**, and **64.92% Exact Match**.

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
.venv/bin/python demo/app.py --text "enta 3amel eh?"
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

# Phase 4A: Model 1 (Full Statistical Viterbi + 3-gram Arabic LM)
.venv/bin/python modeling/models/statistical_lm.py --workers 3 --chunk-size 500000 --resume

# Phase 4B: PyTorch BiGRU+Attention & Compact Transformer
.venv/bin/python modeling/neural_data.py --resume
.venv/bin/python modeling/train_neural.py --model rnn --features char --epochs 8 --batch-size 256 --lr 3e-3 --resume
.venv/bin/python modeling/train_neural.py --model rnn --features context --epochs 8 --batch-size 256 --lr 3e-3 --resume
.venv/bin/python modeling/train_neural.py --model transformer --features context --epochs 8 --batch-size 256 --lr 2e-3 --resume

# Phase 4C & 5: Tune Hybrid Model 4, Evaluate & Generate Error Analysis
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
