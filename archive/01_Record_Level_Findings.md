# 01 — Record-Level Findings

## Purpose
Check whether each row has an `ID`, a Franco paragraph, and an Egyptian Arabic paragraph. Record-level inspection does **not** prove that the two texts correspond.

## Results

| Check | Result | Meaning |
|---|---:|---|
| Original rows | **542,947** | Paragraph pairs before cleaning |
| Columns | **3** | `ID`, `Franco`, `Egyptian` |
| Missing Franco | **11** | Source text unavailable |
| Missing Egyptian | **1** | Target text unavailable |
| Incomplete pairs | **12** | Cannot be used as complete pairs |
| Duplicate IDs | **0** | IDs were unique |
| Extra repeated Franco paragraphs | **25** | Repeated source alone is not automatically invalid |
| Extra repeated Egyptian paragraphs | **39** | Repeated target alone is not automatically invalid |
| Extra identical Franco–Egyptian pairs | **14** | Exact duplicate pairs; keep one occurrence |
| Franco texts with multiple Egyptian mappings | **2 groups** | Need linguistic review, not automatic deletion |

## Cleaning applied

| Stage | Pairs |
|---|---:|
| Original | 542,947 |
| Removed incomplete pairs | −12 |
| Removed extra exact duplicate pairs | −14 |
| **Cleaned dataset** | **542,921** |

**File:** `cleaned_dataset.csv`. The original dataset remains unchanged.

## What remains unresolved
The record-level checks do not establish whether the Franco text is Egyptian Arabizi, whether the target preserves Egyptian dialect, or whether both paragraphs contain the same content. The two conflicting mapping groups still need content-level validation.

**Status:** Record-level inspection and its limited cleaning are complete.

## Downstream handoff

`cleaned_dataset.csv` is the immutable input to the **Phase A** notebook. The optimized Phase A stage order is **A1 script → A2 lengths → A3 density → A4 formatting**; its final cleaned output is **`cleaned_dataset_A.csv`**, not a replacement for this file. Phase A processes input in **10,000-row chunks**. See `02_Phase_A_Paragraph_Findings.md` for historical statistics and the current detection-rule distinction.


---

## Updated project status — 22 November 2026

The **record-level counts above remain historical facts** about the original input and the record-cleaned `cleaned_dataset.csv`. They are **not** alignment-accuracy measurements and should not be revised using later heuristic alignment scores.

### Later work and implications

- Phase A produced the downstream **working artifact `cleaned_dataset_A.csv`** in the project workflow. A working alignment discussion mentioned approximately **530,332 paragraphs**, but this document does not independently verify or reconcile that count with Phase A's execution audit; consult `phase_A_outputs/Phase_A_execution_audit.csv` before reporting a final Phase A retention count.
- B11 sentence alignment, chunk merging, progressive Arabic boundary search, word-first alignment, and line-based alignment were subsequently tested. **None has been validated as a reliable automatic paragraph-pair verifier** against human-reviewed ground truth.
- A fixed diagnostic sample of **100 paragraph pairs** was examined. **91** had equal counts of nonempty lines; this is a useful structural clue, **not proof** of content correspondence.
- A separate direct-dataset line-alignment run on the **first 100 valid rows** produced **1,076 candidate groups**, with **461 weak-evidence groups** and **18 unmatched groups**. This is a different cohort from the fixed 100-pair sample.

### Revised handoff

**Do not automatically remove records on the basis of B11 confidence, mismatched line counts, or line-alignment review flags.** First create a manually reviewed correspondence reference set with labels `FULL_MATCH`, `PARTIAL_MATCH`, `WRONG`, and `UNCLEAR`. Save recoverable text offsets for partial matches; reserve an untouched subset for evaluation. Then train and evaluate a character-level transliteration baseline before investing in more elaborate alignment.

See `03_Inspection_Plan.md`, `04_Current_Status_and_Next_Steps.md`, and `README.md` in this documentation package. Assignment restrictions prohibit external datasets; verify permissions before using external pretrained resources.
