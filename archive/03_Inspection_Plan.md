# 03 — Dataset Inspection Plan

## Project goal

Build a trustworthy paragraph-pair dataset for **Egyptian Arabizi → Egyptian Arabic-script** conversion while retaining Egyptian dialect and corresponding meaning. **This inspection does not train a model.**

## Rules

- Keep `ID` and original column order; never overwrite `cleaned_dataset.csv`.
- Load input CSVs in **10,000-row chunks**.
- Make the code a real Jupyter notebook: setup, checks, metrics, plots, evidence, cleaning, and audit in separate cells.
- Reuse calculated lengths and minimize disk reads; keep all charts, count summaries, and evidence exports.
- Distinguish **historical findings**, **measured new-run flags**, **automatic cleaning rules**, and **verified alignment errors**.
- Deliver **`cleaned_dataset_A.csv`** beside `cleaned_dataset.csv` after A3; A4 only inspects it.

## Record level — completed

Input had **542,947** rows. Remove **12** incomplete pairs and **14** excess exact duplicate pairs; working input `cleaned_dataset.csv` has **542,921** pairs. See `01_Record_Level_Findings.md` and `Record Level Inspection.ipynb` (unchanged).

## Phase A — optimized notebook (execute in this order)

| Step | Stage | Measure | Action | Main output |
|---|---|---|---|---|
| 1 | **A1 — Script** | Latin/Arabic letter counts, dominant scripts, review flags | **Delete** zero-Latin Franco or zero-Arabic Egyptian pairs | Intermediate A1 CSV, script plot and evidence |
| 2 | **A2 — Lengths** | Character lengths, quantiles, distributions | **No deletion**; reuse A1-cached lengths | Length statistics and 2 plots |
| 3 | **A3 — Density** | Paired lengths, ratio-IQR, **120×120** grid occupancy | **Delete** pairs with occupancy **≤ 2** on A1 survivors | **`cleaned_dataset_A.csv`**, 4 plots, removed-ID list and evidence |
| 4 | **A4 — Formatting** | Lines, blanks, bullets, numbering on retained pairs | **No deletion**; review candidates only | Formatting summaries, 2 plots and examples |

The **≤ 2 occupancy threshold is a new explicit reproducible choice**. It is not verified to reproduce the original **4,087 approved IDs**, because their ID file and exact original rule are missing from the archive. Do not claim new results match historical counts. Report actual run counts in `phase_A_outputs/Phase_A_execution_audit.csv`.

### Execution and performance

Open `Paragraph Level Inspection Phase A.ipynb` and **Run All** with `cleaned_dataset.csv` in the working directory. A1 reads the source once and caches survivor ID and length arrays. A2 uses those arrays without rereading text. A3 computes grid occupancy, then makes **one** pass over the A1 intermediate CSV to write the final dataset and collect evidence. A4 makes **one** pass over that final CSV. There are **three full text-file scans** in the normal workflow, rather than separate repeated scans for every metric. Large per-row metric CSVs are optional (`SAVE_FULL_METRICS=False` by default); summaries, plots, deleted IDs, and examples are always saved. Full-data runtime is not yet benchmarked.

## Phase B — linguistic and mapping validation (pending)

| Stage | Question |
|---|---|
| B1 — Alignment | Does each retained source correspond to the target? |
| B2 — Conversion fidelity | Does the target preserve meaning without additions or omissions? |
| B3 — Dialect | Is the text Egyptian Arabic rather than MSA or unrelated content? |
| B4 — Mapping conflicts | Why does a repeated Franco paragraph map to different targets? |
| B5 — Completeness | Are paragraphs truncated, stitched, or partially aligned? |

## Phase C — diversity and leakage (later)

Inspect content types, near-duplicates, topics, styles, and data-split leakage.

**Current next action:** Execute Phase A on the real input, inspect the fresh audit and low-density evidence, then review A4 flags and proceed to Phase B.


---

## Plan revision — 22 November 2026: evidence-first correspondence validation

The Phase A order and preservation rules above remain applicable. **The older Phase B table describes questions to investigate, not completed verification stages.** Subsequent automatic alignment prototypes did not establish reliable paragraph correspondence, so the execution sequence has changed.

### Alignment experiments completed (diagnostic only)

| Approach | Outcome / reason not adopted as a full-data gate |
|---|---|
| B11 independent sentence segmentation + DP | High proportion of low-evidence candidate groups; long projected runtime and some deferred paragraphs |
| Arbitrary chunk split/merge | Destroyed useful newline boundaries, increased fragmentation, and deferred many long paragraphs |
| Structure-aware chunk merge | Better boundary preservation, but weak/unverified matches persisted |
| Progressive Franco-first Arabic boundary search (V1/V2) | Some plausible spans, but short Franco fragments still matched implausibly long Arabic spans |
| Word-first alignment (V1/V2) | Produced readable reconstructed spans and V2 handled long paragraphs; forced/weak token matches were still possible |
| Test 2 line alignment | Useful candidate generator, **not** proof of true pair correspondence |

### Revised Phase B protocol

1. **Freeze original and cleaned inputs.** Keep `ID`, raw `Franco`, raw `Egyptian`, cleaning provenance and source offsets. Do not overwrite `cleaned_dataset.csv` or `cleaned_dataset_A.csv`.
2. **Construct a manually reviewed reference set.** Select roughly 100–200 diverse pairs/lines, with `FULL_MATCH`, `PARTIAL_MATCH`, `WRONG`, `UNCLEAR` annotations and matching offsets for partial pairs. Prefer double annotation on a subset and retain a held-out evaluation portion.
3. **Recover conservative training candidates.** Accept human-verified full paragraph pairs, verified corresponding lines, or verified spans from partial pairs. Retain unmatched material separately.
4. **Freeze train/dev/holdout groups before tuning.** Keep repeated text/source IDs together where possible to avoid leakage.
5. **Train a baseline early.** Compare at least three feature representations and two models trained on the provided data; evaluate CER (primary), WER and exact-match accuracy.
6. **Use model disagreements as review signals.** A model prediction is not proof the target text is wrong; manual checking is needed before filtering or repairing data.
7. **Reconsider automatic alignment only if it measurably helps.** Require improvement in reviewed correspondence accuracy and development-set CER, not merely higher heuristic confidence.

### Immediate artifacts to create

- `pair_review_template.csv` containing original texts, pair label, missing/additional content flags, matched offsets, reviewer and rationale.
- `annotation_guidelines.md` documenting labels and boundary cases.
- `frozen_split_ids.csv` and `experiment_manifest.json` recording input provenance, sample choice, code version and metrics.
- Baseline development report with CER/WER/exact-match and representative insertion/deletion errors.

**Status:** record-level inspection complete; Phase A historical counts documented (recheck current-run audit); multiple alignment experiments completed but **no gold-validated aligner selected**; manual reference labeling and model training remain pending. This replaces the earlier instruction that the immediate next action is to continue automatic Phase B alignment.
