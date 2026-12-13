# Egyptian Arabizi → Egyptian Arabic

Transliterates Egyptian Arabizi (Franco-Arabic) such as `n2l w t7weel el ta2a`, `enta 3amel eh?`, and English loanwords (`org`, `book`) phonetically into Egyptian Arabic script (`نقل وتحويل الطاقة`, `أنت عامل إيه؟`, `أورج`, `بوك`). Built strictly from the supplied `dataset.csv` with **zero external datasets or pretrained weights**.

## Promoted Final Submission Model: `sentence_transformer` (Phase 10)

A **6+6 Pre-LN Full-Sentence Seq2Seq Transformer** (`vocab=8,192` SentencePiece with atomic protected-span tokens, trained on `2,500,000` raw-orthography sentences from `train.tsv` with zero external data, served on CPU with exact incremental KV-cache + int8 FFN quantization at `beam_size=4`) is now the default model in [predict_submission.py](predict_submission.py) and [demo/app.py](demo/app.py):

- **Sealed `dev_eval_10k` (`10,000` passages) vs Phase 9 `hybrid_final`:**
  - **CER:** **`3.78%`** vs `6.23%` (**-39.4% relative**, `-2.46%` abs; **paired bootstrap 95% CI `[-2.569%, -2.381%]`**, `P(better) = 1.000`)
  - **WER:** **`10.84%`** vs `18.19%` (**-40.4% relative**)
  - **Exact Match:** **`30.85%`** vs `14.92%` (**2.07× higher**)
  - `lit_92` (`6,001` rows): **`2.45%` CER / `8.18%` WER / `39.08%` EM** · `dev_eval_10k_no_latin` (`9,385` rows): **`3.53%` CER / `10.50%` WER / `31.84%` EM**
  - **Protected spans:** `protected_char_errors` halved (`11 → 6`, `false_protection_count = 0`); Seq2Seq dropped `39 / 2,744` placeholders (`expected_copy_failures = 198` vs `138` on `hybrid_final`). Use `--model hybrid_final` if deterministic `0`-missing span guarantees are required.
- **`dev_tune_1k` (`1,000` rows):** **`3.68%` CER** (`3,600` ling errors vs `5,549`), **`11.00%` WER**, **`29.30%` Exact Match**.
- **`gold_test_500` (`500` rows):** **`1.25%` CER**, **`95.18%` Raw WordAcc** (`95.87%` Ortho WordAcc, `98.75%` CharAcc), **`69.00%` Exact Match**.
- **`ver_195` (`195` rows):** **`2.80%` CER** (`1.56%` `no_lat`), **`7.62%` WER**, **`76.41%` Exact Match**.
- **Official `NLP-Project-F26.pdf` Examples (`3/4` exact):** `ana 3ayz aroo7 el gam3a` → `أنا عايز أروح الجامعة`, `ana mesh fahm el mawdoo3` → `أنا مش فاهم الموضوع`, `momken tesa3edny?` → `ممكن تساعدني؟`, `enta 3amel eh?` → `انت عامل ايه؟`. ([Full validation JSON](results/experiments/final_submission_validation.json) · [Dev/Gold JSON](results/experiments/sentence_transformer_val.json))

## Current dataset-only validation & Iterative Optimization (Phase 9)

### Promoted `hybrid_final` (Protected-Span Decoding + Pairwise Contextual Reranker)
Starting from the frozen `baseline_hybrid_final` snapshot, a controlled single-factor iterative loop tuned strictly on `1,000` frozen passages ([`tune_1k_manifest.json`](results/iterative/manifests/tune_1k_manifest.json)) and verified once on `10,000` sealed held-out passages ([`heldout_10k_manifest.json`](results/iterative/manifests/heldout_10k_manifest.json), `0` train overlaps across `8,884,109` training rows in [`split_audit.json`](results/iterative/manifests/split_audit.json)). Stopped on a verified **`tested-candidate plateau`** in Round 6 (`r5_ambig_neural_oov_rescue` promoted after passing all held-out gates):

- **Primary objective (`linguistic_char_errors`)**: integer Levenshtein character edit distance (tie-break `MATCH > SUB > DEL > INS`) over NFC-preserved text with expected protected spans masked (`url > email > date > time > number`, `protected_spans_v1` via [`modeling/protected_spans.py`](modeling/protected_spans.py), excluding Franco alphanumeric tokens and apostrophe digraphs). Secondary metrics track `full_char_errors`, `wer` (`[^\W_]+` tokenization), `expected_copy_failures`, and `false_protection_count`.
- **`tune_1k` (1,000 passages, 97,000 linguistic / 97,885 full ref chars):** `5,700 -> 5,549` linguistic char errors (`5.876% -> 5.721%` CER), `180 -> 0` protected char errors (`expected_copy_failures: 24 -> 13`, `missing_spans: 11 -> 0`, `false_protection_count: 0`), full CER `6.007% -> 5.669%`, WER `16.86% -> 16.43%`.
- **Sealed `heldout_10k` (10,000 passages, 960,599 linguistic / 969,358 full ref chars):** `60,603 -> 59,608` linguistic char errors (`-995`, CER `6.309% -> 6.205%`; **paired bootstrap 95% CI `[-0.1218%, -0.0854%]`**, `P(winner better) = 1.000`, `n_boot = 2,000`, seed `261128`), `1,594 -> 11` protected char errors, `62,197 -> 59,619` full char errors (`6.416% -> 6.150%` CER), WER `17.674% -> 17.367%`, `expected_copy_failures: 329 -> 138` (`missing_spans: 196 -> 0`, `false_protection_count: 0`). ([Full held-out JSON](results/iterative/final_heldout_comparison.json) · [Iterative details](PROGRESS.md))

| Iterative CLI Commands | Command |
|---|---|
| Freeze deterministic manifests & rollback snapshot | `.venv/bin/python iterative/manifests.py --init --overwrite` |
| Train train-only pairwise contextual reranker | `.venv/bin/python iterative/reranker.py --train --max-examples 25000` |
| Diagnose incumbent without mutating state | `.venv/bin/python iterative/runner.py --diagnose-baseline` |
| Run controlled rounds until `tested-candidate plateau` | `.venv/bin/python iterative/experiments.py --run` |
| Evaluate winner vs baseline once on sealed `10k` split | `.venv/bin/python iterative/experiments.py --final-heldout` |

**Rollback to pre-Phase-9 `baseline_hybrid_final`:**
```sh
cp results/iterative/snapshots/baseline_hybrid_final/hybrid_config.json results/models/hybrid_config.json
```

### Earlier dataset-only validation experiment

The revised cleaner produced 8,885,648 training passages. All 9,476,206 candidate pairs were reconstructed from their recorded source offsets before deduplication. A new 1,000-passage tuning sample and 10,000-passage evaluation sample separate source documents. These benchmarks include harder and longer examples than the historical leaderboard. On the new benchmark, the earlier deployed hybrid had 7.77% character error rate (CER). In the statistical comparison, revised tier 1 narrowly led on tuning CER (8.4359% versus 8.4369% for v2). [Stage results](PROGRESS.md) · [Data validation](docs/stage_0_data_cleaning.md)

The earlier selection kept **hybrid_final**, which scored 7.9040% on the 1,000 data-validation tuning passages vs 8.0184% for a 560,000-example replacement. [Final decision](results/data_validation/selection.json)

| To inspect | Open |
|---|---|
| Original Franco and Arabic paragraphs used for training | [dataset.csv](dataset.csv) |
| Human-reviewed examples used to check alignment | [Reviewed pairs](franco_egyptian_reviewed.csv) |
| How the cleaner matches passages, including a known paraphrase | [Cleaning analysis](docs/stage_0_data_cleaning.md) |
| Examples added and removed by the revised cleaner | [Training-pair comparison](results/data_validation/training_pair_changes.json) |
| Paired passages used for model selection | [1,000 tuning passages](results/data_validation/tune.tsv) |
| Scores on the separate 10,000-passage benchmark | [Deployed hybrid benchmark](results/data_validation/incumbent.json) |

## Historical v4 results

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
| `hybrid_no_repair` (Model 4) | 6.50% | 18.69% | 13.72% | 4.39% | 94.54% / 98.66% | **0** | 2.91% / 1.40% | 74.36% |
| `hybrid_final` (v4 baseline) | 6.42% | 18.30% | 14.46% | 4.30% | 95.09% / **98.79%** | **0** | 2.90% / **1.37%** | 75.38% |
| `hybrid_final` (Phase 9 promoted) | 6.23% | 18.19% | 14.92% | 4.04% | — | **0** | — | — |
| **`sentence_transformer` (Phase 10, Default)** | **3.78%** | **10.84%** | **30.85%** | **2.45%** | **95.18%** / 98.75% | 222 | **2.80%** / 1.56% | **76.41%** |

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
.venv/bin/python predict_submission.py --input test.csv --output submission.csv --model sentence_transformer --resume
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

### 5. Full-Sentence Seq2Seq Transformer (Colab GPU Training)
To surpass word-level hybrid limits (modelling full-sentence Arabic semantics and preserving tanween/orthography without alignment stripping):
```sh
# Step 1 (local): Prepare up to 2.5M high-similarity protected-span masked sentences
.venv/bin/python modeling/prepare_sentence_data.py --max-rows 2500000

# Step 2 (Colab GPU): Open notebooks/train_sentence_transformer_colab.ipynb, mount Drive,
# and run resumable training (`modeling/train_sentence_transformer.py --resume`)
```
Once `sentence_transformer_best.pt` and `spm_franco_ar.model` are saved to `results/models/`, run inference via `--model sentence_transformer` in [predict_submission.py](predict_submission.py) or [demo/app.py](demo/app.py).

### 6. Run Tests
```sh
.venv/bin/python -m unittest discover -s tests -v
```

## Key Project Files

- **Report & Tracking:** [Documentation Hub](docs/README.md) · [Problems & Solutions](docs/problems_and_solutions.md) · [Final Project Document](docs/final_report.md) · [Error Analysis](results/experiments/error_analysis.md) · [Progress & Runbook](PROGRESS.md)
- **Stage Docs:** [Stage 0 Cleaning](docs/stage_0_data_cleaning.md) · [Stage 1 Features](docs/stage_1_features_and_alignment.md) · [Stage 2 Stat LM](docs/stage_2_statistical_lm.md) · [Stage 3 Neural](docs/stage_3_neural_models.md) · [Stage 4 & 5 Hybrid/Repair](docs/stage_4_5_hybrid_and_repair.md) · [Eval & Deployment](docs/evaluation_and_deployment.md)
- **Data Cleaning & Gold Benchmark:** [Cleaning v2](cleaning/clean_v2.py) · [Phonetics v2](cleaning/phonetics.py) · [Gold Test 500 Builder](modeling/build_gold_test.py) · [Original v1 Cleaner](clean_pairs.py)
- **Features & Evaluation:** [Features & Aligners](modeling/features.py) · [Metrics & Taxonomy](modeling/metrics.py) · [Evaluation Suite](modeling/eval_suite.py) · [Error Analysis](modeling/error_analysis.py)
- **Models & Repair:** [Statistical Viterbi+LM (M1)](modeling/models/statistical_lm.py) · [BiGRU+Attention (M2)](modeling/models/seq2seq_rnn.py) · [Transformer (M3)](modeling/models/seq2seq_transformer.py) · [Hybrid Decoder (M4)](modeling/models/hybrid_decoder.py) · [Stage 5 Post-Decode Repair (M5)](modeling/models/repair_stage.py) · [Protected Spans](modeling/protected_spans.py) · [Sentence Transformer](modeling/models/sentence_transformer.py) · [Colab Trainer Notebook](notebooks/train_sentence_transformer_colab.ipynb) · [PyTorch Trainer](modeling/train_neural.py)
- **Iterative Optimization (`PLAN.md`):** [Plan](PLAN.md) · [Manifests](iterative/manifests.py) · [Deterministic Scorer](iterative/scorer.py) · [Diagnostics](iterative/diagnose.py) · [Reranker](iterative/reranker.py) · [Runner](iterative/runner.py) · [Experiments](iterative/experiments.py)
- **Deliverables:** [Submission CLI](predict_submission.py) · [Flask/CLI Demo](demo/app.py) · [Unit Tests](tests/)
