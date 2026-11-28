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
- [x] **Phase 2 — Unified Evaluation Suite & Fixed Baseline** *(2026-11-28)*
  - `modeling/metrics.py` & `modeling/eval_suite.py`: corpus CER/WER/EM + length buckets + error taxonomy (`hamza_norm_CER`, `orthography_norm_CER`, `latin_leftover_rate`, `digit_mismatch_sentences`)
  - Frozen unbiased splits from Cleaning v2 `dev.tsv`: `dev_eval_10k.tsv` (10,000 sentences) and disjoint `dev_tune_1k.tsv` (1,000 sentences)
  - Fixed hyphen clitics (`el-nas`), apostrophe digraphs (`7'las`), and numeric commas (`50,`, `1,000`) in `modeling/train.py` (`tests/test_modeling.py` passing)
  - `baseline_v1` benchmark (`results/experiments/baseline_v1_eval.json`): `dev_10k` **CER=16.18%**, WER=48.90%, EM=1.82%; `verified_195` CER=2.61%, EM=62.56%
- [ ] **Phase 3 — Feature Representation Experiments (≥3 Required)**
  - [x] `modeling/features.py`: F1 word/clitic DP alignment (`align_sentence_words`), F2 hierarchical 1–5 gram character features (`extract_char_ngram_features`), `CharVocab` & `build_context_window`
  - [x] Evaluated F1 (`stat_word_unigram`: `dev_10k` **CER=15.73%**, WER=29.94%, EM=6.06%) & F2 (`stat_char_ngram`: `dev_10k` **CER=14.30%**, WER=62.25%, EM=1.33%)
  - [ ] F3 (trainable character embeddings) & F4 (hybrid char + word context) via PyTorch neural ablations
- [ ] **Phase 4 — Local Model Training (Statistical LM, BiGRU/BiLSTM Attn, Transformer, Hybrid)**
  - [x] **Model 1 — `modeling/models/statistical_lm.py`** *(2026-11-28, `2,251.7s` across 8,476,425 clean Tier-1 pairs)*:
    - Low-RAM two-pass shard-checkpointed training (`lex=1,771,256`, `chars=1,467,470`, `uni=587,885`, `bi=3,434,566`, `tri=1,505,058`), tuned `lambda_lm=0.12`
    - `stat_viterbi_lm` benchmark (`results/experiments/model1_eval.json`): `dev_10k` **CER=8.40%** (**48% relative reduction vs baseline_v1**), WER=25.98%, EM=9.12%; `verified_195` CER=3.63%, EM=66.67%; `dev_v1_61k` CER=3.16%, WER=10.25%, EM=64.53%
  - [ ] `modeling/models/seq2seq_rnn.py` (Model 2: PyTorch BiGRU/BiLSTM + Luong Attention)
  - [ ] `modeling/models/seq2seq_transformer.py` (Model 3: Compact Character Transformer)
  - [ ] `modeling/models/hybrid_decoder.py` (Model 4: Statistical + Neural Hybrid Reranker)
  - [ ] `modeling/train_neural.py` (per-epoch `.pt` checkpointing + `--resume`)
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

### Phase 4A: Statistical Contextual LM (Model 1)
```sh
.venv/bin/python modeling/models/statistical_lm.py --workers 3 --chunk-size 500000 --resume
```
*(Skips completed `results/models/stat_lm_work/chunk_XXX.done` shards and compiles via low-RAM 2-pass merge.)*

### Phase 4B: Neural Training (when implemented)
```sh
.venv/bin/python modeling/train_neural.py --model rnn --features context --resume
.venv/bin/python modeling/train_neural.py --model transformer --features context --resume
```
*(Loads the latest `results/models/<run>_last.pt` epoch checkpoint and optimizer state.)*
