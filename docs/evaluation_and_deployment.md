# Evaluation Suite, Gold Benchmark (`gold_test_500`), Testing & Deployment Runbook

**Primary Modules:** [modeling/build_gold_test.py](../modeling/build_gold_test.py), [modeling/metrics.py](../modeling/metrics.py), [modeling/eval_suite.py](../modeling/eval_suite.py), [modeling/error_analysis.py](../modeling/error_analysis.py), [predict_submission.py](../predict_submission.py), [demo/app.py](../demo/app.py)

---

## 1. Strictly Unseen Gold Benchmark ([modeling/build_gold_test.py](../modeling/build_gold_test.py))

To verify real-world quality against high-confidence unseen sentences with zero train/dev leakage, `build_gold_test.py` generates `results/pairs_v2/gold_test_500.tsv` and `results/diagnostics/gold_test_500_audit.json`:

- **450 Pristine `review.tsv` Pairs:** Filtered purely by intrinsic source-to-reference correspondence (`tier == 1`, `sim >= 0.94`, `not LATIN_RE.search(arabic)`, no directional marks or intra-word mixed scripts, no Arabic diacritics or repeated `3+` Arabic letters, no spaced `" و "` conjunction typos, exact leading `"- "` / trailing `":"` / `"` quote parity, `soft_skeleton` edit ratio `<= 0.025`, and **100% token coverage** for both Franco and Arabic tokens under `_align_core`), stratified across word lengths: `review_1-5` (**155**), `review_6-15` (**215**), `review_16+` (**80**) from **185 distinct document IDs**.
- **50 Curated Hard Edge Cases (`GOLD_EDGE_50`):**
  - `eng_franco` (**25**) + `eng_sentence` (**8**): `org` → `أورج`, `book` → `بوك`, `python` → `بايثون`, `software` → `سوفتوير`, `hardware` → `هاردوير`, `browser` → `براوزر`, `laptop` → `لاب توب`.
  - `double_waw` (**4**), `hyphen_proclitic` (**4**), `mixed_script` (**3**), `homograph` (**2**), `numbers_punct` (**1**), `proclitic_digit` (**1**), `non_merge` (**1**), `colloquial` (**1**).
- **Zero-Leakage Audit (`gold_test_500_audit.json`):** `train_dev_overlap_count: 0` (checked against `train.tsv`, `dev.tsv`, `neural_data`, `neural_data_v2`, `neural_data_v3`), `latin_in_arabic_refs: 0`.

---

## 2. Unified Evaluation Suite & Error Taxonomy ([metrics.py](../modeling/metrics.py), [eval_suite.py](../modeling/eval_suite.py))

- **Metrics:** Character Error Rate (`CER = 1 - CharAcc`), Word Error Rate (`WER = 1 - WordAcc`), Sentence Exact Match (`EM`), length buckets (`1-5`, `6-15`, `16+` words) using Myers' bit-vector `seq_edit_distance`.
- **Error Taxonomy (`hybrid_final` on `dev_eval_10k`):**
  - Raw CER: **`6.42%`**
  - Hamza-normalized CER (`أ/إ/آ/ٱ → ا`): **`6.20%`** (hamza delta: `0.22%`)
  - Orthography-normalized CER (`+ ة→ه, ى→ي`): **`6.07%`** (surface Egyptian spelling delta: `0.35%`)
  - Untransliterated Latin leftovers: **`0` words (`0.00%`)** (vs `5,983` in `baseline_v1`)
  - Multi-digit number mismatches: **`34` / 10,000** sentences
- **Batch Caching Optimization:** `eval_suite.py` computes `predict_batch()` once on `dev_eval_10k` and `verified_195`, reusing the lookup across `dev_eval_10k_literal_92`, `dev_eval_10k_no_latin`, and `verified_195_no_latin` slices (~3× faster than re-decoding overlapping splits).

---

## 3. Unit Test Suite (`tests/` — 33 Tests Across 7 Modules)

Run with `.venv/bin/python -m unittest discover -s tests -v` (**33/33 OK**):

| Test Module | Scope Verified |
|---|---|
| [test_clean_pairs.py](../tests/test_clean_pairs.py) | Legacy correspondence boundaries, decimals, review round-trip |
| [test_clean_v2.py](../tests/test_clean_v2.py) | Phonetic fixes, `numbers_compatible`, hallucination rejection, `--resume` shard equivalence |
| [test_modeling.py](../tests/test_modeling.py) | Hyphen clitics, apostrophe digraphs, numeric commas, lookup baseline |
| [test_statistical_lm.py](../tests/test_statistical_lm.py) | Alignment/proclitic guards (`w`, `geddan`, `7'las`), mixed-script normalization, English-as-Franco, Viterbi homographs, resumable training |
| [test_neural_models.py](../tests/test_neural_models.py) | BiGRU+Attn & Transformer forward/decode, checkpoint `--resume`, hybrid post-processing & English-as-Franco |
| [test_repair_stage.py](../tests/test_repair_stage.py) | OOV repeat-loop guards (`_has_repeat_loop`), double-waw repair, bidirectional LM homograph & hyphen proclitic repair, `gold_test_500` disjointness & purity |
| [test_deliverables.py](../tests/test_deliverables.py) | Multi-line `predict_submission.py` `--resume` equivalence, Flask `/health` and `/api/transliterate` endpoints |

---

## 4. Deployment & Operations Runbook

### 4.1 Resumable Submission Generator ([predict_submission.py](../predict_submission.py))
Reads an input CSV (`ID,Franco`), preserves multi-line paragraph breaks via `_predict_multiline_chunk()`, checkpoints atomically by shard, and verifies output row count + exact `ID` alignment:
```sh
.venv/bin/python predict_submission.py --input test.csv --output submission.csv --model hybrid_final --resume
```

### 4.2 Interactive Web & CLI Demo ([demo/app.py](../demo/app.py))
Supports `hybrid_final`, `stat_viterbi_lm`, `rnn_context`, `rnn_char`, and `transformer_context`:
```sh
# Flask UI at http://127.0.0.1:5000
.venv/bin/python demo/app.py --host 127.0.0.1 --port 5000

# Terminal interactive loop or single-sentence check
.venv/bin/python demo/app.py --cli
.venv/bin/python demo/app.py --text "enta 3amel eh? org book w ba3deen w10 le-shahr fel-barnameg 3al computer"
```

### 4.3 Full End-to-End Reproduction Commands
```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python cleaning/clean_v2.py --workers 4 --chunk-size 10000 --resume
.venv/bin/python modeling/build_gold_test.py
.venv/bin/python modeling/models/statistical_lm.py --min-sim 0.80 --workers 3 --chunk-size 500000 --output results/models/statistical_lm.pkl.gz --work-dir results/models/stat_lm_v4_work --resume
.venv/bin/python modeling/neural_data.py --output-dir results/models/neural_data_v3 --train-size 140000 --val-size 5000 --resume
.venv/bin/python modeling/train_neural.py --model rnn --features context --data-dir results/models/neural_data_v3 --run-name rnn_context --epochs 8 --batch-size 256 --lr 3e-3 --hidden-dim 160 --num-layers 2 --resume
.venv/bin/python modeling/train_neural.py --model transformer --features context --data-dir results/models/neural_data_v3 --run-name transformer_context --epochs 8 --batch-size 256 --lr 2.5e-3 --num-layers 3 --resume
.venv/bin/python modeling/models/hybrid_decoder.py --tune
.venv/bin/python modeling/eval_suite.py --models baseline_v1 stat_word_unigram stat_char_ngram stat_viterbi_lm --output results/experiments/model1_eval.json
.venv/bin/python modeling/eval_suite.py --models rnn_char rnn_context transformer_context --output results/experiments/milestone3_eval.json
.venv/bin/python modeling/eval_suite.py --models hybrid_no_repair hybrid_final --include-dev-v1 --output results/experiments/hybrid_full_eval.json
.venv/bin/python modeling/error_analysis.py
.venv/bin/python -m unittest discover -s tests -v
```
