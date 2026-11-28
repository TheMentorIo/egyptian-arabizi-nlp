# 04 — New execution plan: trusted data → baseline → selective recovery

## Objective

Build a Franco→Egyptian-Arabic **transliteration** system with low development-set **CER**, while reducing harmful input/target mismatch. Meet assignment rules: supplied dataset only, ≥3 feature representations, ≥2 models, report CER/WER/exact-match accuracy.

## Current cleaning and review workflow (27 November 2026)

Start with the distributed `dataset.csv`. A row qualifies when the Franco and Arabic convey the same wording in the same order throughout the exported passage. Keep corresponding paragraphs intact. For partial records, keep individual passages with their original ID and offsets. Preserve Arabizi numerals, Egyptian dialect, punctuation, spelling, and spacing in the exports.

### Running the cleaner

The full-run artifacts live in `results/`. To reproduce from scratch in a fresh directory, use Python 3.11 or later on Linux.

```sh
python3 clean_pairs.py prepare --output rerun
python3 clean_pairs.py clean --output rerun
python3 clean_pairs.py verify --output rerun
python3 clean_pairs.py evaluate --output rerun
```

`prepare` draws 100 development and 100 reserved records by source-group hash, balanced across length, newline-count agreement, and Arabic letters in the input. Case and whitespace variants of identical Franco text share a group. If refitting on reviewed development passages, copy the annotated `review/reference.csv` into a fresh output directory and run `clean`, `verify`, and `evaluate` there. Preserve the split. Keep reserved and audit IDs, their source groups, and all derived spans out of training.

### Reviewing correspondence

1. In `review/reference.csv`, read both original fields. Use `FULL_MATCH` for a complete transliteration. For example, `n2l w t7weel el ta2a` corresponds to `نقل وتحويل الطاقة`. Allow different word spacing, spelling, punctuation and wrapping.
2. Use `PARTIAL_MATCH` when only some passages correspond. Enter maximal matching spans as JSON arrays of `[franco_start, franco_end, egyptian_start, egyptian_end]`. Count Unicode code points from zero in each original field and exclude the end position. ID 1’s opening phrase alone has offsets `[0,20,0,17]`. Keep each side’s spans ordered and disjoint.
3. Use `WRONG` when no reliable passage corresponds and `UNCLEAR` when you cannot decide. An added heading, a paraphrase, a changed number, or an unrelated ending prevents a full match. Topic overlap alone earns no credit. Record the reviewer’s name or initials. Leave unreviewed labels blank.
   Two development examples illustrate the decision. In ID 250799, the identifier D-4246, year 1967, Apollo 13, and the two closing questions appear in order on both sides despite different wrapping. In ID 357458, the source is already written in Arabic, with Latin acronyms; the target copies it and stops mid-sentence. That record supplies no Franco passage for training. These are annotation examples, and the team records its decisions in the review sheet.
4. Review every exported pair in `review/reserved_pairs.csv` and the 200 independently sampled pairs in `review/audit.csv`. Enter `yes` or `no` in `correct` and fill in `reviewer`. Edit only annotation fields. Use the ID and offsets to check context in the raw record when necessary.
5. Run `python3 clean_pairs.py evaluate` after annotation. It updates `pairs/verified_pairs.csv` and `diagnostics/evaluation.json`. Reserved precision is the fraction of reviewed candidate pairs judged correct. Recovery is the share of reference characters on both sides covered by confirmed matches, computed on decidable records with complete candidate judgments. Audit precision includes a 95% Wilson interval.
6. Release automatic pairs only after 200 audit decisions and at least 196 correct. Exclude individually rejected pairs from any release. If the audit falls short, use the separately verified passages, review errors on development data, and draw a fresh independent audit for the revised cleaner.

`diagnostics/review_queue.csv` locates unselected regions by original ID and offsets on each side. Zero-width intervals identify one-sided gaps. Each row is a review location and may contain multiple distinct passages. Low coverage can reflect the conservative matching rules.

## Stage 3 — Train an early supervised baseline

Do not wait for complete automated alignment. Use trusted training examples to evaluate whether the transliteration objective is learnable.

**Candidate feature experiments** (choose/justify at least three):
- character IDs / character n-gram encoding;
- word/subword token representations;
- combined character + word context or trainable embeddings.

**Candidate distinct models** (train/compare at least two):
- character-level encoder–decoder RNN/GRU/LSTM with attention;
- a small character/subword Transformer encoder–decoder trained only on the supplied examples.

These are proposed model families, **not yet trained results**. Confirm any pretrained checkpoint or outside-resource use complies with the course policy; using no external training data is the safe default.

**Dev evaluation:** CER first; WER and exact-match secondary; also measure output-length error, hallucinated insertions, deletion errors, dialect preservation, mixed-script and numeral handling. Compare against a naive copy/transliteration baseline where sensible.

## Stage 4 — Use model errors to triage more data

For candidate training rows, compare input to target and model prediction as **anomaly signals only**. Examples of possible issues: large unexplained insertions, omissions, duplicated phrases, or substantial semantic mismatch. Manually inspect samples of accepted/rejected rows, and measure false positives. Never treat model disagreement as automatic proof that the target is wrong.

Iterate cautiously:

```
Fixed source dataset
   ↓
Manual reference labels
   ↓
Conservative verified candidates
   ↓
Baseline training + dev CER/WER/exact match
   ↓
Error analysis and mismatch flags
   ↓
Selective human verification / span recovery
   ↓
Expand training set, retrain, re-evaluate
```

## Stage 5 — Optional selective alignment (only if useful)

Use the existing line-alignment outputs to **prioritize review**, not certify pairs. If needed, apply word alignment only inside plausible corresponding spans. A complex aligner should be accepted only if it improves manually measured correspondence precision/recall *and* downstream dev CER compared to the simpler pipeline.

## Current tasks

- [x] Prepare the stratified reference and the annotation instructions above.
- [x] Implement raw-text passage extraction and regression checks.
- [x] Process all 542,947 source records and draw the independent 200-pair audit.
- [ ] Complete human correspondence labels and the independent pair audit.
- [ ] Measure reserved precision and recovered reference text, then decide which passages to release.
- [ ] Freeze training and model-development IDs before baseline experiments.

## Success criteria and stopping conditions

**Success:** Verifiably aligned pairs plus reproducible development-set CER improvements, and ultimately two compared models and three feature variants per assignment.  
**Stop/pivot:** If an alignment stage adds runtime/complexity but does not improve verified correspondence or downstream CER, remove it from the main pipeline.  
**Safety for dataset quality:** Never train on `WRONG` or `UNCLEAR` pairs as if they were confirmed ground truth; retain raw records for future review.
