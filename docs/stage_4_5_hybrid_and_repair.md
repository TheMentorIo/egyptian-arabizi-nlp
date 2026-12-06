# Stage 4 & 5: Hybrid Ensemble Decoder & Post-Decode Contextual Repair

**Primary Modules:** [modeling/models/hybrid_decoder.py](../modeling/models/hybrid_decoder.py), [modeling/models/repair_stage.py](../modeling/models/repair_stage.py)  
**Tuned Configuration:** [results/models/hybrid_config.json](../results/models/hybrid_config.json)  
**Verification:** [tests/test_repair_stage.py](../tests/test_repair_stage.py), [tests/test_neural_models.py](../tests/test_neural_models.py)

---

## 1. Stage 4 — Hybrid Ensemble Decoder (`HybridTransliterator`)

`HybridTransliterator` unifies corpus-scale lexical precision (`stat_viterbi_lm`) with contextual neural scoring from both `rnn_context_best.pt` and `transformer_context_best.pt` in a single batched decoding pass (`predict_batch`).

### 1.1 Confidence-Gated Centered Relative Scoring
1. **Unambiguous Gate (`ambig_thresh = 0.94`):** In `_collect_queries_for_sentence()`, in-vocab words whose top corpus candidate already satisfies $\exp(\text{lex\_lp}_1) \ge 0.94$ bypass neural perturbation completely, preserving high-confidence lexical choices.
2. **Relative Neural Margin:** For ambiguous in-vocab tokens ($P_1 < 0.94$) across top-6 lexicon candidates, both `rnn_context` (`lambda_neural = 0.15`) and `transformer_context` (`lambda_trans = 0.12`) evaluate teacher-forced log-probabilities `score_candidates_batch()`. Scores are centered per word and bounded against outliers:
   $$\Delta_{\text{nn}}(c) = \max(-4.0,\ \text{nn\_lp}(c) - \max_{c'} \text{nn\_lp}(c'))$$
   $$\text{score}(c) = \text{lex\_lp}(c) + \lambda_{\text{neural}}\Delta_{\text{rnn}}(c) + \lambda_{\text{trans}}\Delta_{\text{trans}}(c)$$
   Candidates ranked beyond top-6 receive a tail penalty `-2.5 * (lambda_neural + lambda_trans)`.
3. **OOV Fusion:** Unseen Latin tokens invoke deduplicated batched greedy neural prediction (`predict_batch_inputs`) plus `stat.char_candidates(word, top_k=2)`, rescored via neural likelihood and decoded in the beam-8 Viterbi lattice (`lambda_lm = 0.06`, length-normalized `2.0 * lambda_lm` on `FRANCO_PROCLITICS` `2:1` merges, `hyph_bonus = 1.8`).

---

## 2. Stage 5 — Post-Decode Contextual Repair (`PostDecodeRepairer`)

Even after forward beam-8 Viterbi decoding, greedy left-to-right history (`h2, h1`) misses **right-side context** and can leave rare OOV artifacts. `PostDecodeRepairer` applies two post-decode passes plus surface repair:

### 2.1 `repair_segments()` — Segment-Level Lattice Polish
- **Pass A — OOV Corruption & Double-Waw Recovery:**
  - Guards non-`w/o/u/v` source tokens against accidental `وو...` emissions when `unigrams[stripped] >= unigrams[em] - 1.0`.
  - Detects corrupted OOV emissions (`REPEAT_CYCLE_RE` 2–4 char cycles repeated 3+ times, leftover Latin, or length `> max(8, 2 * len(fp) + 2)`) and re-selects the highest-scoring `char_candidates(fp, top_k=3)` balancing `-skel_weight * _skeleton_norm_dist + lm_weight * _bi_trigram_score`.
- **Pass B — Bidirectional Left+Right Trigram & Neural Polish:**
  - Skips bound proclitic prefixes (`"ل"`, `"لل"`, `"ب"`, `"ف"`, `"ك"`, `"و"`, `"ال"`, `"وال"`, `"بال"`, `"في ال"`, `"على ال"`) and confident lexicon entries (`top_lex > -0.05`).
  - Evaluates each ambiguous segment using full symmetric trigram context `(l2, l1, cand, r1, r2)`:
    $$\text{LM}_{\text{bi}}(c) = \log P(c \mid l_2, l_1) + \log P(r_1 \mid l_1, c) + \log P(r_2 \mid c, r_1)$$
    combined with lexicon log-prob, normalized `soft_skeleton` penalty (`skel_weight = 2.5`), and Stage 4 neural relative scores, committing an edit only when the gain meets `repair_margin` (`0.45`) and `sdist <= cur_sdist + 0.25`.

### 2.2 `repair_text()` — Clitic Cleanup & Protected `DOUBLE_WAW_RE`
Runs `clean_arabic_clitics_and_hyphens()` and collapses obvious doubled-`و` artifacts (`\bوو([\u0621-\u064A]{2,})\b`) **only** when the `وو` string is unattested (`full not in self.stat.unigrams`) or dramatically rarer than `و + stem` (`u_stem > u_full + 7.0`), preserving valid Arabic conjunction+stem forms like `وواضحة`, `وواحد`, and `ووجود`.

---

## 3. Tuning & Stage 5 Ablation Results

### 3.1 Hyperparameter Tuning (`dev_tune_1k.tsv` Only)
```sh
.venv/bin/python modeling/models/hybrid_decoder.py --tune
```
Saved [hybrid_config.json](../results/models/hybrid_config.json): `lambda_lm = 0.06`, `lambda_neural = 0.15` (`rnn_context_best.pt`), `lambda_trans = 0.12` (`transformer_context_best.pt`), `ambig_thresh = 0.94`, `enable_repair = True`, `repair_lm_weight = 0.40`, `repair_margin = 0.45`, reaching **`best_tune_cer = 6.007%`** (improved from `6.259%` for `stat_v4` and `6.363%` in v3).

### 3.2 Measured Ablation (`hybrid_no_repair` vs `hybrid_final`)

| Benchmark | Metric | `hybrid_no_repair` (Stage 4 Only) | `hybrid_final` (Stage 4 + Stage 5 Repair) | Delta |
|---|---|---:|---:|---:|
| **`gold_test_500.tsv`** | Raw WordAcc / Ortho WordAcc | 94.54% / 95.62% | **95.09% / 96.11%** | **+0.55% / +0.49%** |
| **`gold_test_500.tsv`** | CharAcc / Exact Match | 98.66% / 66.00% | **98.79% / 69.00%** | **+0.13% / +3.00%** |
| **`dev_eval_10k.tsv`** | CER ↓ / WER ↓ / EM ↑ | 6.50% / 18.69% / 13.72% | **6.42% / 18.30% / 14.46%** | **-0.08% / -0.39% / +0.74%** |
| **`dev_eval_10k_literal_92`** | CER ↓ | 4.39% | **4.30%** | **-0.09%** |
| **`dev_eval_10k_no_latin`** | CER ↓ / WER ↓ / EM ↑ | 5.73% / 17.85% / 14.62% | **5.65% / 17.45% / 15.41%** | **-0.08% / -0.40% / +0.79%** |
| **`verified_195`** | CER (`no_lat`) ↓ / EM ↑ | 2.91% (1.40%) / 74.36% | **2.90% (1.37%) / 75.38%** | **-0.01% (-0.03%) / +1.02%** |
| **`dev_v1_61k`** | CER ↓ / WER ↓ / EM ↑ | 2.69% / 7.95% / 70.16% | **2.57% / 7.44% / 72.22%** | **-0.12% / -0.51% / +2.06%** |

### 3.3 Diagnostic Sanity Sentences
| Input | `stat_viterbi_lm` (v4) | `hybrid_no_repair` | `hybrid_final` (Selected) |
|---|---|---|---|
| `ana 3ayz aroo7 el gam3a` | أنا عايز أروح الجامعة | أنا عايز أروح الجامعة | **أنا عايز أروح الجامعة** |
| `enta 3amel eh?` | انت عامل إيه؟ | انت عامل إيه؟ | **انت عامل إيه؟** |
| `ana mesh fahm el mawdoo3` | أنا مش فهم الموضوع | أنا مش فهم الموضوع | **أنا مش فاهم الموضوع** |
| `momken tesa3edny?` | ممكن تساعدني؟ | ممكن تساعدني؟ | **ممكن تساعدني؟** |
| `enta 3amel eh? org book w ba3deen w10 le-shahr fel-barnameg 3al computer` | — | — | **انت عامل إيه؟ أورج بوك وبعدين و10 لشهر في البرنامج على الكمبيوتر** |
