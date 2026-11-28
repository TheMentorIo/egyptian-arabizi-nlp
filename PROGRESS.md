# Project Progress & Resumable Runbook

**Hardware:** Intel Core i5-8400H (4 cores, AVX2), 15 GB RAM, local CPU training, zero external datasets/checkpoints.  
**Repository:** https://github.com/TheMentorIo/egyptian-arabizi-nlp

---

## Phase Checklist

- [x] **Phase 0 — Environment, Scaffolding & Progress Tracking** *(2026-11-28)*
  - Clean `.venv` with `torch 2.6.0+cpu` (`4` CPU threads), `numpy`, `scipy`, `pandas`, `scikit-learn`, `flask`, `tqdm` (`requirements.txt`)
  - Package layout (`cleaning/`, `modeling/`, `modeling/models/`, `demo/`, `docs/`)
  - Updated `.gitignore` and removed stale `.~lock.dataset.csv#`
- [x] **Phase 1 — Resumable Data Cleaning v2** *(2026-11-28, `1,612.07s` on 4 cores)*
  - `cleaning/phonetics.py`: upgraded Arabizi rules (`6→ط`, `4→ش`, `7'→خ`, `3'→غ`, soft-vowel tolerance, apostrophe digraphs, number compatibility)
  - `cleaning/clean_v2.py`: shard-checkpointed multiprocessing cleaner + half-line anti-hallucination guard + C-speed bigram DP unequal-line aligner
  - `tests/test_clean_v2.py`: 18/18 unit tests passing (including `--resume` crash-recovery equivalence)
  - Full run across all `542,947` records (`results/diagnostics/cleaning_v2_stats.json`):
    - **90.65%** Franco chars kept (`1.137B / 1.254B`, **24.8×** vs v1's `3.66%`); **86.46%** Arabic chars kept
    - Merged zero-leakage splits: `train.tsv` = **8,884,109** pairs (`72,011` leakage overlaps dropped, `38,103` deduped), `dev.tsv` = **469,612** pairs, `review.tsv` = **6,589** pairs
    - Spot-audit (`results/pairs_v2/spot_audit_100.csv`): Tier 1 clean literal Egyptian Arabizi ↔ Arabic; Tier 2 (`2.3%` of pairs) contains paraphrases → use `tier == 1, sim >= 0.75` for clean modeling & unbiased dev evaluation
- [ ] **Phase 2 — Unified Evaluation Suite & Fixed Baseline**
  - `modeling/metrics.py` & `modeling/eval_suite.py` (`dev_v2`, `dev_v1`, `verified_pairs.csv`)
  - Fix baseline tokenization/clitic/comma/ASCII-identity bugs in `modeling/train.py`
- [ ] **Phase 3 — Feature Representation Experiments (≥3 Required)**
  - `modeling/features.py` & `modeling/run_feature_ablations.py` (F1 word/clitic, F2 char n-gram, F3 trainable char embeddings, F4 hybrid char + word context)
- [ ] **Phase 4 — Local Model Training (Statistical LM, BiGRU/BiLSTM Attn, Transformer, Hybrid)**
  - `modeling/models/statistical_lm.py`
  - `modeling/models/seq2seq_rnn.py`
  - `modeling/models/seq2seq_transformer.py`
  - `modeling/models/hybrid_decoder.py`
  - `modeling/train_neural.py` (per-epoch `.pt` checkpointing + `--resume`)
- [ ] **Phase 5 — Error Analysis & Final Model Selection**
  - `modeling/error_analysis.py` → `results/experiments/comparison.json` & `error_analysis.md`
- [ ] **Phase 6 — Submission Pipeline, Working Demo & Final Report**
  - `predict_submission.py` (resumable/fast batch CSV inference)
  - `demo/app.py` (Flask web + CLI demo)
  - `docs/final_report.md` & updated `README.md`

---

## Resumable Commands (If Interrupted or Closed)

### Phase 1: Data Cleaning v2
```sh
.venv/bin/python cleaning/clean_v2.py --workers 4 --chunk-size 10000 --resume
```
*(Skips any completed `results/pairs_v2/shards/chunk_XXXX.done` and continues from the next chunk.)*

### Phase 4: Neural Training (when implemented)
```sh
.venv/bin/python modeling/train_neural.py --model rnn --features context --resume
.venv/bin/python modeling/train_neural.py --model transformer --features context --resume
```
*(Loads the latest `results/models/<run>_last.pt` epoch checkpoint and optimizer state.)*
