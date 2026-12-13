# Project Progress & Resumable Runbook

**Hardware:** Intel Core i5-8400H (4 cores, AVX2), 15 GB RAM, local CPU training, zero external datasets/checkpoints.  
**Repository:** https://github.com/TheMentorIo/egyptian-arabizi-nlp

---

For the current experiment, start with the [dataset-only stages](#dataset-only-experiment--8-december-2026) and [validation results](#model-validation-on-the-frozen-benchmark). Earlier model releases follow below.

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

## Dataset-only experiment — 8 December 2026

- Raw profile and ID reconciliation passed on 542,947 records. Fixed a cleaner fallback that assigned unknown IDs to training. Fixed a test-fixture run overwriting the production statistics summary.
- Frozen source-group benchmark built. The new tune/evaluation samples have zero shared source groups or exact normalized source passages. Kept the current deployed model and historical results available.
- Cleaning pilot compares the same 300 training documents before and after each rule change. Intermediate number filtering removed correct Arabizi examples and was revised. The full-data and model gates use separate experiment outputs under `results/data_validation/`.
- Stages 3–4: final pilot (300 documents) produced 5,691 pairs. Complete candidate build reconstructed 9,476,206 pairs and published 8,885,648 training pairs after isolation/deduplication. Confirmed all v2 comparison rows against the original CSV. A targeted check of local realignments found both a recovered match (2244) and a paraphrase (443).
- Stage 5: evaluating longer passages exposed a 127-position input exceeding the saved Transformer’s 96-position sinusoidal buffer. Extended inference positions analytically and kept the checkpoint buffer compatible. Verified on the saved Transformer and in the test suite. Candidate release and model comparisons run in isolation from the existing demo.
- Long-input fix verified against the promoted Transformer checkpoint with 24- and 127-position inputs. The full suite passed 46 tests, and the later interruption/resume release test also passed. Statistical comparison started with the same 0.58 minimum similarity for all three arms; the original trainer's default tier-1 filter would otherwise silently exclude tier 2. The final tuning scores and deployment decision appear below.
- Independent release validation passed. The 8,885,648 training passages cover 496,372 original IDs. Measured cross-partition passage overlap was zero. Rebuilding the split independently reproduced the source manifest and both benchmark files byte for byte.

### Model validation on the frozen benchmark

The statistical model trained on revised tier 1 had 8.4359% tuning CER, compared with 8.4369% on v2 and 8.4673% on revised tiers 1 and 2. The 0.001 percentage-point lead over v2 selected the training policy under the preset rule. This margin gives little evidence of a practical quality difference. [Policy scores](results/data_validation/policy_comparison.json)

On the same 1,000 tuning passages, the deployed hybrid scored 7.9040% CER. Training the replacement RNN on the first 140,000 word examples gave 8.0509%. Balancing 140,000 examples by document gave 8.0540%. Both runs kept the same statistical policy and Transformer. [Neural comparison](results/data_validation/neural_comparison.json)

On the 10,000 held-out passages, the deployed hybrid scored 7.77% CER, 20.91% word error rate and 13.14% exact passage match. Its CER reached 22.83% on the 845 lower-similarity passages. These results use the new benchmark. The historical 6.42% figure uses a different sample. The release comparison and validation suite passed all 49 tests. [Held-out scores](results/data_validation/incumbent.json)

### Completed dataset-only model comparison

| Experiment | Tune CER |
|---|---:|
| Statistical v2 | 8.44% |
| Statistical revised_1 | 8.44% |
| Statistical revised_1_2 | 8.47% |
| Hybrid incumbent | 7.90% |
| Hybrid first_140k | 8.05% |
| Hybrid balanced_140k | 8.05% |
| Hybrid balanced_560k | 8.02% |

The existing **hybrid_final** won on tuning CER (7.9040%). Increasing the document-balanced sample from 140,000 to 560,000 word examples reduced tuning CER from 8.0540% to 8.0184%. The existing hybrid therefore supplies the held-out result of 7.7744%. The post-selection submission check verified Arabic output, preserved IDs and blank-line placement. All 49 regression tests passed.

---

## Phase 9 — Controlled Iterative Optimization & Protected-Span Decoding (`PLAN.md`)

Executed with frozen splits (`train.tsv`: `8,884,109` rows, `dev_tune_1k.tsv`: `1,000` rows, `dev_eval_10k.tsv`: `10,000` rows; `0` train/tune and `0` train/heldout overlaps in [split_audit.json](results/iterative/manifests/split_audit.json)) under seed `261128`, optimizing integer **`linguistic_char_errors`** on `tune_1k` before touching `heldout_10k` once.

### Headline Before/After Comparison

| Split | Metric | Baseline (`baseline_hybrid_final`) | Promoted (`r5_ambig_neural_oov_rescue`) | Delta |
|---|---|---:|---:|---:|
| **`tune_1k`** (`1,000`) | Linguistic char errors | `5,700` (`5.876%` CER) | **`5,549`** (`5.721%` CER) | **`-151`** (`-0.156%`) |
| `tune_1k` | Protected char errors | `180` | **`0`** | `-180` |
| `tune_1k` | Full-passage char errors / CER | `5,880` (`6.007%`) | **`5,549`** (`5.669%`) | `-331` (`-0.338%`) |
| `tune_1k` | WER | `16.86%` (`2,876/17,057`) | **`16.43%`** (`2,802/17,057`) | `-0.43%` |
| `tune_1k` | Expected copy failures (missing / dup) | `24` (`11` / `13`) | **`13`** (`0` / `13`) | `-11` (`-11` / `0`) |
| `tune_1k` | False protection count | `0` | `0` | `0` |
| **`heldout_10k`** (`10,000`) | Linguistic char errors | `60,603` (`6.309%` CER) | **`59,608`** (`6.205%` CER) | **`-995`** (`-0.104%`) |
| `heldout_10k` | Protected char errors | `1,594` | **`11`** | `-1,583` |
| `heldout_10k` | Full-passage char errors / CER | `62,197` (`6.416%`) | **`59,619`** (`6.150%`) | `-2,578` (`-0.266%`) |
| `heldout_10k` | WER | `17.674%` (`29,789/168,548`) | **`17.367%`** (`29,272/168,548`) | `-0.307%` |
| `heldout_10k` | Expected copy failures (missing / dup) | `329` (`196` / `133`) | **`138`** (`0` / `138`) | `-191` (`-196` / `+5`) |
| `heldout_10k` | False protection count | `0` | `0` | `0` |

- **Paired bootstrap significance (`heldout_10k`, `n_boot=2,000`, `seed=261128`):** observed linguistic CER difference `-0.1036%`, **95% CI `[-0.1218%, -0.0854%]`**, **`P(winner better) = 1.000`**.
- **Promotion decision:** `promote_winner` (all 3 gates passed: `linguistic_strictly_decreased=true`, `copy_failures_non_increasing=true`, `false_protection_non_increasing=true`). Promoted config written to [hybrid_config.json](results/models/hybrid_config.json) + `results/models/reranker_v1.json`; pre-change rollback snapshot preserved at `results/iterative/snapshots/baseline_hybrid_final/`.

### Round-by-Round Progression (`tune_1k`, Primary = `linguistic_char_errors`)

1. **Train-only reranker (`iterative/reranker.py`):** Trained on `25,000` disjoint `train.tsv` examples (`93,213` pairwise comparisons, `pairwise_train_acc=0.9546`; saved in [reranker_v1.json](results/models/reranker_v1.json)).
2. **Baseline diagnosis (`round_01`):** `5,700` ling errors, `oracle_candidate_coverage = 589/873 (67.47%)` → prioritized `contextual_reranker`.
3. **Round Progression (Strict Improvement Required):**

| Round | Candidate ID | Factor Changed | Ling Errors | Delta | Full Errors | Decision / Outcome |
|---|---|---|---:|---:|---:|---|
| 1 | **`r1_reranker_linear`** | `reranker_v1 + repair_cand_limit=6 + repair_margin=0.15` | **5,612** | **-88** | 5,793 | **Winner (Round 1)** |
| 1 | `r1_dual_neural_oov` | `dual_neural_oov=True + oov_char_topk=4` | 5,677 | -23 | 5,857 | Eligible (2nd) |
| 1 | `r1_protected_spans` | `use_protected_spans=True` | 5,682 | -18 | 5,682 | Eligible (3rd) |
| 1 | `r1_wide_beam_ambig` | `beam_width=12 + ambig_thresh=0.98` | 5,691 | -9 | 5,871 | Eligible (4th) |
| 1 | `r1_repair_depth` | `repair_lm_weight=0.55 + repair_margin=0.35 + repair_cand_limit=6` | 5,737 | +37 | 5,918 | Rejected (worse than incumbent) |
| 2 | **`r2_dual_neural_oov`** | `dual_neural_oov=True + oov_char_topk=4` | **5,588** | **-24** | 5,769 | **Winner (Round 2)** |
| 2 | `r2_protected_spans` | `use_protected_spans=True` | 5,592 | -20 | 5,592 | Eligible (2nd) |
| 2 | `r2_wide_beam_ambig` | `beam_width=12 + ambig_thresh=0.98` | 5,602 | -10 | 5,783 | Eligible (3rd) |
| 3 | **`r3_protected_spans`** | `use_protected_spans=True` | **5,568** | **-20** | **5,568** | **Winner (Round 3)** |
| 3 | `r3_wide_beam_ambig` | `beam_width=12 + ambig_thresh=0.98` | 5,574 | -14 | 5,755 | Eligible (2nd) |
| 4 | **`r4_wide_beam_ambig`** | `beam_width=12 + ambig_thresh=0.98` | **5,554** | **-14** | **5,554** | **Winner (Round 4)** |
| 5 | **`r5_ambig_neural_oov_rescue`** | `ambig_neural_oov_rescue=True` | **5,549** | **-5** | **5,549** | **Winner (Round 5)** |
| 5 | `r5_reranker_margin_035` | `repair_margin=0.35` | 5,555 | +1 | 5,555 | Rejected (no improvement) |
| 5 | `r5_reranker_margin_0` | `repair_margin=0.0` | 5,556 | +2 | 5,556 | Rejected (no improvement) |
| 5 | `r5_neural_weight_up` | `lambda_neural=0.25 + lambda_trans=0.20` | 5,569 | +15 | 5,569 | Rejected (no improvement) |
| 5 | `r5_lm_weight_up` | `lambda_lm=0.10` | 5,710 | +156 | 5,710 | Rejected (no improvement) |
| 6 | `r6_reranker_margin_035` | `repair_margin=0.35` | 5,550 | +1 | 5,550 | Rejected (`tested-candidate plateau`) |
| 6 | `r6_reranker_margin_0` | `repair_margin=0.0` | 5,551 | +2 | 5,551 | Rejected (`tested-candidate plateau`) |
| 6 | `r6_neural_weight_up` | `lambda_neural=0.25 + lambda_trans=0.20` | 5,561 | +12 | 5,561 | Rejected (`tested-candidate plateau`) |
| 6 | `r6_lm_weight_up` | `lambda_lm=0.10` | 5,705 | +156 | 5,705 | Rejected (`tested-candidate plateau`) |

- **Stopping reason:** `tested-candidate plateau` in `round_06` (`state.json` verified) after Round 5 won with `r5_ambig_neural_oov_rescue` (`5,549`) and all 4 remaining single-factor candidates in Round 6 failed to beat `5,549`.

### Representative Observed Examples (`tune_1k` Diagnosis)
- **Fixed / Improved:** ID `188157` (`alpanthywn ... 24 ywlyw 2013، 3:49 sba7'an`) reduced `ling_errors` from `6` to `4` (`البنثيون` -> `البانثيون`) while preserving `2013، 3:49` identically; ID `536952` (`1. El ma9'al el r2eesi: https://www.psychologytoday.com/...`) preserved the URL and produced `0` linguistic errors.
- **Residual Limitations:** `52.7%` (`2,926 / 5,549`) of remaining `tune_1k` errors remain candidate-ranking choices (`400045` `el 3'olad -> الولاد` vs ref `المجلد`; `112599` standalone `x` -> `ك` vs `×`); `8.9%` (`496 / 5,549`) stem from noisy/paraphrase training-alignment references (`124650` `35 sana` -> `35 سنة` vs ref `35 ثانية`; `158733` `mnm` typo vs `ممكن`); and `13` `tune_1k` / `138` `heldout_10k` copy-failure flags occur where a short protected number/year legitimately repeats in a passage (`duplicated_spans`, `missing_spans = 0`).

**Rollback command:**
```sh
cp results/iterative/snapshots/baseline_hybrid_final/hybrid_config.json results/models/hybrid_config.json
```

---

## Phase 10 — Full-Sentence Seq2Seq Transformer & Final Submission Validation (`NLP-Project-F26.pdf`)

Trained on Colab GPU (`T4`) on `2,500,000` raw-orthography sentences (`sim >= 0.85`, SentencePiece `8,192` with atomic protected-span symbols, 6+6 Pre-LN `d_model=512, nhead=8, d_ff=2048`) strictly from `train.tsv` with zero external data. Added exact incremental KV-cache + int8 CPU FFN quantization (`beam_size=4`, `7.29 rows/s` on CPU across 10k rows; compact inference checkpoint `results/models/sentence_transformer_infer.pt`, `184.4 MB`).

### Final Head-to-Head Comparison (`sentence_transformer` vs Promoted `hybrid_final`)

| Split | Metric | Promoted `hybrid_final` | **`sentence_transformer` (`int8 beam=4`)** | Delta |
|---|---|---:|---:|---:|
| **`dev_eval_10k`** (`10,000`) | **CER / WER** | `6.23%` / `18.19%` | **`3.78%`** / **`10.84%`** | **`-2.46%` / `-7.35%`** |
| `dev_eval_10k` (`10,000`) | **Exact Match** | `14.92%` | **`30.85%`** | **`+15.93%` (`2.07×`)** |
| `lit_92` (`6,001`) | CER / WER / EM | `4.04%` / `13.51%` / `22.23%` | **`2.45%` / `8.18%` / `39.08%`** | **`-1.59%` / `-5.33%` / `+16.85%`** |
| `dev_10k_no_latin` (`9,385`) | CER / WER / EM | `5.63%` / `17.39%` / `15.82%` | **`3.53%` / `10.50%` / `31.84%`** | **`-2.11%` / `-6.89%` / `+16.02%`** |
| `dev_eval_10k` Scorer | Linguistic char errors | `60,406` | **`36,600`** | **`-23,806` (`-39.4%`)** |
| `dev_eval_10k` Scorer | Protected char errors / Missing spans | `11` / `0` | **`6`** / `39` | `-5` / `+39` |
| `dev_tune_1k` (`1,000`) | CER / WER / EM / Ling errs | `5.67%` / `16.43%` / `14.90%` / `5,549` | **`3.68%` / `11.00%` / `29.30%` / `3,600`** | **`-1.99%` / `-5.43%` / `+14.40%` / `-1,949`** |
| `gold_test_500` (`500`) | Raw WordAcc / CER / EM | `95.09%` / `1.21%` / `69.00%` | **`95.18%`** / `1.25%` / **`69.00%`** | `+0.09%` / `+0.04%` / `0` |
| `ver_195` (`195`) | CER / WER / EM | `2.90%` / `—` / `75.38%` | **`2.80%`** / `7.62%` / **`76.41%`** | `-0.10%` / `—` / `+1.03%` |

- **Paired bootstrap significance on `dev_eval_10k` (`n_boot=2,000`, `seed=261128`):** observed linguistic CER delta `-2.478%`, **95% CI `[-2.569%, -2.381%]`**, **`P(better) = 1.000`** ([final_submission_validation.json](results/experiments/final_submission_validation.json)).
- **Known tradeoff:** `sentence_transformer` halved `protected_char_errors` (`11 -> 6`, `false_protection_count = 0`), while omitting `39` of `2,744` sentinel placeholders (`expected_copy_failures = 198` vs `138` on `hybrid_final`). Promoted `sentence_transformer` as default in [predict_submission.py](predict_submission.py) and [demo/app.py](demo/app.py) based on massive CER/WER/EM gains (`NLP-Project-F26.pdf` primary ranking metric is CER), with `hybrid_final` kept selectable as fallback.
- **Deliverable verification:** Verified 10-row multi-line submission dry-run (`predict_submission.py --model sentence_transformer`), CLI + Flask API (`demo/app.py`), all 4 PDF examples (`3/4` exact + `انت عامل ايه؟`), and **60/60 unit tests** passing (`Ran 60 tests in 7.277s, OK`).
