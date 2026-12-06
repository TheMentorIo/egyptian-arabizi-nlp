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
- [x] **Phase 3 — Feature Representation Experiments (≥3 Required)** *(2026-11-28)*
  - [x] `modeling/features.py`: F1 word/clitic DP alignment (`align_sentence_words`), F2 hierarchical 1–5 gram character features (`extract_char_ngram_features`), F3 trainable character embeddings, F4 hybrid char + `±8`-char word context (`build_context_window`)
  - [x] Controlled Feature Benchmark (`dev_10k`):
    - F1 (`stat_word_unigram`): **CER=15.73%**, WER=29.94%, EM=6.06%
    - F2 (`stat_char_ngram`): **CER=14.30%**, WER=62.25%, EM=1.33%
    - F3 (`rnn_char`, BiGRU+Attn): **CER=17.12%**, WER=55.43%, EM=1.96% (`val_word_CER=7.12%`)
    - F4 (`rnn_context`, BiGRU+Attn): **CER=13.93%**, WER=43.28%, EM=2.40% (`val_word_CER=7.55%`, **-3.19% CER vs F3**)
- [x] **Phase 4 — Local Model Training (Statistical LM, BiGRU+Attn, Transformer, Hybrid)** *(2026-11-28)*
  - [x] **Model 1 — `modeling/models/statistical_lm.py`** (`2,251.7s` across 8,476,425 clean Tier-1 pairs; `lex=1,771,256`, `chars=1,467,470`, `tri=1,505,058`):
    - `dev_10k`: **CER=8.40%**, WER=25.98%, EM=9.12% | `verified_195`: CER=3.63%, EM=66.67% | `dev_v1_61k`: CER=3.16%, WER=10.25%, EM=64.53%
  - [x] **Model 2 — `modeling/models/seq2seq_rnn.py`** (BiGRU + Luong Attention, 354,258 params, 8 epochs on 80k curated pairs):
    - `rnn_char` (F3): `dev_10k` CER=17.12%, WER=55.43%, EM=1.96%
    - `rnn_context` (F4): `dev_10k` **CER=13.93%**, WER=43.28%, EM=2.40% (`verified_195`: CER=8.73%, EM=28.72%)
  - [x] **Model 3 — `modeling/models/seq2seq_transformer.py`** (Compact Character Transformer, 683,602 params, 8 epochs on 80k curated pairs):
    - `transformer_context` (F4): `dev_10k` CER=25.48%, WER=68.21%, EM=0.04% (`val_word_CER=21.02%`)
  - [x] **Model 4 — `modeling/models/hybrid_decoder.py`** (Model 1 + `rnn_context_best.pt` + Arabic post-processing; tuned `lm=0.20, ambig=0.75, bonus=1.3`):
    - `hybrid_final`: `dev_10k` **CER=8.00%** (**best overall, 50.6% relative reduction vs baseline_v1**), **WER=23.95%**, **EM=9.78%** (`33.7s` for 10k) | `verified_195`: **CER=3.56%**, **EM=67.69%** | `dev_v1_61k`: **CER=3.12%**, **WER=10.02%**, **EM=64.92%**
  - [x] `modeling/train_neural.py` & `modeling/neural_data.py` (per-150-step & per-epoch `.pt` checkpointing + `--resume`)
- [x] **Phase 5 — Error Analysis & Final Model Selection** *(2026-11-28)*
  - `modeling/error_analysis.py` → `results/experiments/comparison.json` & `results/experiments/error_analysis.md`
  - Selected `hybrid_final` (`dev_10k` **8.00% CER**, **23.95% WER**, **9.78% EM**, `ortho_norm_CER=7.65%`, `latin_leftover=175 (0.10%)`)
- [x] **Phase 6 — Submission Pipeline, Working Demo & Final Report** *(2026-11-28)*
  - `predict_submission.py`: resumable shard-checkpointed batch inference CLI (`ID,Franco` → `ID,Egyptian`) + integrity checks
  - `demo/app.py` & `demo/templates/index.html`: Flask web UI + `--cli` + `--text` live demo
  - `docs/final_report.md` & updated `README.md`
  - `tests/test_deliverables.py`: all **27/27** unit tests passing
- [x] **Phase 7 — Performance Diagnosis & v2 Model Upgrade + English-as-Franco Policy** *(2026-11-28)*
  - **Root causes fixed:** proclitic-restricted `2:1` merges (`FRANCO_PROCLITICS` + `PROCLITIC_AR_PREFIXES`), length-normalized `2:1` LM steps (`2.0 * lambda_lm`), `not LATIN_RE.search(ap)` Pass B filtering + phonetic fallback (`LATIN_TO_AR_FALLBACK`), strict `1:1` `neural_data_v2` (`120k`/`4k`, eliminating `و وربنا` duplication), `Seq2SeqTransformer` Pre-LN + `d_model**-0.5` embedding init + final `LayerNorm` + warmup, teacher-forced `HybridTransliterator` candidate scoring (`score_candidates_batch`), clitic/hyphen cleanup, and phonetic English-as-Franco transliteration (`org -> أورج`, `book -> بوك`, `0` Latin leftovers).
  - **Before → After (`dev_eval_10k`):**
    - `stat_viterbi_lm`: `8.40%` → **7.42% CER** (`25.98%` → **21.58% WER**, `9.12%` → **11.37% EM**, `ver_195_no_latin` = **1.94% CER**)
    - `rnn_char`: `17.12%` → **10.66% CER** (`55.43%` → **36.87% WER**)
    - `rnn_context`: `13.93%` → **11.27% CER** (`43.28%` → **36.94% WER**, `val_word_CER` = **6.32%**)
    - `transformer_context`: `25.48%` → **12.10% CER** (`68.21%` → **39.19% WER**, `val_word_CER` = **6.89%**)
    - `hybrid_final` (Selected): `8.00%` → **7.22% CER** (`23.95%` → **20.82% WER**, `9.78%` → **12.26% EM**; `lit_92` = **5.06% CER**; `dev_10k_no_latin` = **6.47% CER**; `ver_195_no_latin` = **2.30% CER**; `dev_v1_61k` = **3.13% CER**; `0` Latin leftovers)
  - Verified **29/29** unit tests (`python3 -m unittest discover -s tests -v`) and updated `docs/final_report.md`, `README.md`, `PROGRESS.md`.
- [x] **Phase 8 — Gold Test 500, v3/v4 Optimization & Stage 5 Repair** *(2026-12-06 — Final Pass Gate Exceeded)*
  - [x] `modeling/build_gold_test.py`: Generated strictly unseen **500-record** test set (`results/pairs_v2/gold_test_500.tsv` = `450` pristine strict-1:1 `review.tsv` pairs across `185` doc IDs + `50` curated `GOLD_EDGE_50`; `train_dev_overlap_count: 0`, `latin_in_arabic_refs: 0`).
  - [x] `modeling/features.py` & `modeling/models/statistical_lm.py`: Mixed-script/digit normalization (`w10→w-10`, `5tوتين→5twtyn`), proclitic-merge `fs_tok` fix, `_valid_12_split` suffix/split guards, `soft_dedup` (`gededa→جديدة`, `geded→جديد`), leading-glottal 1-edit alignment (`abl→قبل`), tanween `-an` stem matching, compound proclitic priors (`3al`, `fel`, `ll`), and Pass B `2:1` proclitic consistency rescue (`~4,046` rescued merges).
  - [x] **Statistical LM v4** (`results/models/statistical_lm.pkl.gz`, `stat_lm_v4_work`): Trained across `8,142,510` rows (`lex=1,759,428`, `chars=1,487,229`, `uni=575,261`, `bi=3,338,478`, `tri=1,475,770`); `dev_10k` dropped `7.42% → 6.67%` CER (`21.58% → 19.19%` WER), `lit_92 CER=4.54%`, `gold_500 WAcc=94.01% / CAcc=98.49%`.
  - [x] **Neural v3** (`results/models/neural_data_v3`, `140k`/`5k`): Trained and promoted **`rnn_context_best.pt`** (`985,905` params, `val_word_CER=5.92%`, `dev_10k CER=10.27%` vs v2 `11.27%`) and **`transformer_context_best.pt`** (`1,015,121` params, 3+3 Pre-LN layers, `val_word_CER=5.96%`, `dev_10k CER=10.56%` vs v2 `12.10%`).
  - [x] **Hybrid v4 + Stage 5 `PostDecodeRepairer`** (`modeling/models/repair_stage.py`, `results/models/hybrid_config.json`: `lambda_lm=0.06`, `rnn=0.15`, `trans=0.12`, `ambig=0.94`, `repair_lm_weight=0.40`, `repair_margin=0.45`):
    - `gold_test_500.tsv`: **`RAW WordAcc=95.09%`** (**96.11% Ortho WordAcc**), **`CharAcc=98.79%`** (`1.21% CER`), **`EM=69.00%`** (vs `hybrid_no_repair`: `94.54% WAcc / 98.66% CAcc / 66.00% EM`).
    - `dev_eval_10k`: **`CER=6.42%`**, **`WER=18.30%`**, **`EM=14.46%`**, `lit_92=4.30%`, `dev_10k_no_latin=5.65%`, `0` Latin leftovers (vs `hybrid_no_repair`: `6.50% CER / 18.69% WER / 13.72% EM`, and vs v2: `7.22% CER / 20.82% WER`).
    - `verified_195`: **`CER=2.90%`**, **`no_lat=1.37%`**, **`EM=75.38%`**; `dev_v1_61k`: **`2.57% CER / 7.44% WER / 72.22% EM`**.
  - [x] Verified **33/33 unit tests**, refreshed `docs/final_report.md`, `README.md`, `PROGRESS.md`, and pushed to `origin/main`.

---

## Resumable Commands (If Interrupted or Closed)

### Phase 1: Data Cleaning v2
```sh
.venv/bin/python cleaning/clean_v2.py --workers 4 --chunk-size 10000 --resume
```
*(Skips any completed `results/pairs_v2/shards/chunk_XXXX.done` and continues from the next chunk.)*

### Phase 4A: Statistical Contextual LM (Model 1 v2)
```sh
.venv/bin/python modeling/models/statistical_lm.py --min-sim 0.80 --workers 3 --chunk-size 500000 --resume
```
*(Skips completed `results/models/stat_lm_work/chunk_XXX.done` shards and compiles via low-RAM 2-pass merge.)*

### Phase 4B: Neural & Hybrid Training (v2)
```sh
.venv/bin/python modeling/neural_data.py --output-dir results/models/neural_data_v2 --train-size 120000 --val-size 4000 --max-per-type 60 --min-sim 0.88 --resume
.venv/bin/python modeling/train_neural.py --model rnn --features context --data-dir results/models/neural_data_v2 --run-name rnn_context --epochs 8 --batch-size 256 --lr 3e-3 --resume
.venv/bin/python modeling/train_neural.py --model transformer --features context --data-dir results/models/neural_data_v2 --run-name transformer_context --epochs 8 --batch-size 256 --lr 2.5e-3 --resume
.venv/bin/python modeling/train_neural.py --model rnn --features char --data-dir results/models/neural_data_v2 --run-name rnn_char --epochs 8 --batch-size 256 --lr 3e-3 --resume
.venv/bin/python modeling/models/hybrid_decoder.py --tune
```
### Phase 6: Resumable Hidden-Test Submission
```sh
.venv/bin/python predict_submission.py --input test.csv --output submission.csv --model hybrid_final --resume
```

### Phase 8: Post-Reboot Completion (v4 Stat LM Alignment Rebuild & Final Eval)
```sh
.venv/bin/python modeling/models/statistical_lm.py --min-sim 0.80 --workers 3 --chunk-size 500000 --output results/models/statistical_lm.pkl.gz --work-dir results/models/stat_lm_v4_work --resume
.venv/bin/python modeling/models/hybrid_decoder.py --tune
.venv/bin/python modeling/eval_suite.py --models baseline_v1 stat_word_unigram stat_char_ngram stat_viterbi_lm --output results/experiments/model1_eval.json
.venv/bin/python modeling/eval_suite.py --models rnn_char rnn_context transformer_context --output results/experiments/milestone3_eval.json
.venv/bin/python modeling/eval_suite.py --models hybrid_no_repair hybrid_final --include-dev-v1 --output results/experiments/hybrid_full_eval.json
.venv/bin/python modeling/error_analysis.py
```
*(Skips completed `submission.csv.shards/chunk_XXXX.done` shards and verifies ID/row integrity on merge.)*
