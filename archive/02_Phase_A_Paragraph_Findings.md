# 02 — Phase A: Paragraph-Level Findings and Cleaning Decisions

## Purpose and optimized stage order

Inspect paragraph pairs for **Egyptian Arabizi → Egyptian Arabic script**. The runnable Phase A notebook uses **A1 script cleaning → A2 paragraph lengths → A3 paired-length density cleaning → A4 formatting inspection**, then produces **`cleaned_dataset_A.csv`** next to the unchanged input **`cleaned_dataset.csv`**. It reads data in **10,000-row chunks**. Tables in this file document **historical findings** on **542,921 pairs before Phase A cleaning**, not measured outcomes from the newly ordered pipeline. Updated counts must be taken from the execution audit after running the notebook.

## A1 — Script consistency (inspect and clean; formerly A4)

| Historical finding, before Phase A cleaning | Pairs | Interpretation |
|---|---:|---|
| Franco Latin-dominant | 524,248 (96.56%) | Expected source-script dominance |
| Franco Arabic-dominant | 17,781 (3.28%) | Unexpected dominance; not automatically invalid |
| Egyptian Arabic-dominant | 532,975 (98.17%) | Expected target-script dominance |
| Egyptian Latin-dominant | 10 | Unexpected target-script dominance |
| Expected Latin-dominant → Arabic-dominant pairing | 514,682 (94.80%) | Dominant-script combination |
| Script review flags | **28,239 (5.20%)** | **Review flags are not deletion counts** |

**Approved deletion rule:** delete a pair if **Franco has zero Latin-script letters OR Egyptian has zero Arabic-script letters**. Mixed-script and Arabic-dominant Franco records are **not** automatically removed. The notebook recomputes the counts, saves its intermediate A1 survivors in `phase_A_outputs/intermediate_after_A1.csv`, and exports script summaries, examples, and a plot. Exact A1 removals remain **pending full-data execution**.

## A2 — Paragraph lengths (inspect only; formerly A1)

| Historical measure, original base | Franco | Egyptian |
|---|---:|---:|
| Mean characters | 2,310 | 1,999 |
| Median characters | 1,993 | 1,662 |
| Minimum–maximum | 4–6,805 | 4–6,770 |
| 95th percentile | 4,658 | 4,478 |

Character lengths include spaces and line breaks. **A2 makes no deletions.** The optimized notebook caches the character lengths of **A1 survivors during the A1 scan**, then reuses them to compute A2 distributions and evidence. Therefore its new A2 statistics can differ from the historical original-base table above.

## A3 — Paired lengths and 120×120 density (automatic cleaning; formerly A2)

| Historical finding, original base | Value |
|---|---:|
| Mean Franco minus Egyptian length | +312 characters |
| Median Franco/Egyptian ratio | 1.2106 |
| Pearson / Spearman length correlation | 0.968 / 0.988 |
| Ratio-IQR anomalies | 25,362 |
| Low-density pairs | **4,087 (0.7528%)** |
| Ratio/density overlap | 3,599 |
| Either flag | 25,850 |

The original 4,087 low-density cases were reviewed and approved for exclusion because examples raised partial-alignment concerns. **The archive contains neither those 4,087 IDs nor the exact original cell-selection threshold.** It would be inaccurate to claim the revised notebook exactly reproduces that reviewed list.

**Current reproducible rule:** bin the **A1-retained** Franco/Egyptian character lengths using a **120×120 histogram**. **Automatically delete all pairs in cells with occupancy ≤ 2** (configurable with `MAX_LOW_DENSITY_OCCUPANCY` in setup). This is an **explicit new selection criterion**, not an assertion that all such pairs are linguistically invalid. Ratio-IQR anomalies remain review-only. Generate the density heatmap, sampled scatter (statistics calculated on every retained row), ratio and occupancy histograms, complete removed-ID report, numerical summary, and example texts. Do not assume the new deletion count is 4,087; the exact new count is calculated when run. The cleaned data is written to **`cleaned_dataset_A.csv`**.

## A4 — Formatting (inspect retained pairs; formerly A3)

| Historical finding, original base | Pairs |
|---|---:|
| Total-line mismatch | 167,403 (30.83%) |
| Nonempty-line mismatch | 62,680 (11.55%) |
| Bullet-count mismatch | 16,334 (3.01%) |
| Numbered-list mismatch | 5,659 (1.04%) |
| Formatting review flags | **70,931 (13.07%)** |
| Large line difference | 31,460 (5.80%) |

Historically, Franco had more blank lines on average (3.69 versus 1.87). **A formatting mismatch is not proof of missing content.** A4 recomputes the line/blank/bullet/numbering metrics on **only the final retained records**, saves figures, summaries, and evidence, and performs **no automatic deletions**. Revised A4 review counts are pending execution.

## Status and output

The original record-level cleaned input is **542,921 rows**. The archive does **not** contain the dataset CSV, so this delivery cannot report fresh full-data counts. Execute `Paragraph Level Inspection Phase A.ipynb` from a directory containing `cleaned_dataset.csv` to generate `cleaned_dataset_A.csv`, the plot and evidence directories under `phase_A_outputs/`, and `phase_A_outputs/Phase_A_execution_audit.csv`. Keep historical results distinct from new run statistics. Further semantic alignment and dialect checks remain Phase B work.


---

## Updated interpretation after alignment experiments — 22 November 2026

**Do not rewrite the historical tables above using later sample results.** In particular, the historical **4,087** low-density pairs cannot be equated to the revised A3 occupancy-≤2 deletion rule or to linguistically incorrect paragraph pairs. The true retained-row count for a particular Phase A execution must come from its audit file.

### What subsequent experiments established

| Experiment/cohort | Observation | What it does **not** establish |
|---|---|---|
| B11 partial run, 36,360 paragraphs | 698,857 / 728,325 alignment groups (95.95%) marked low-evidence | That 95.95% of true correspondences are wrong |
| B11 segmentation check, 37,726 paragraphs | Different sentence-unit counts in 13,072 pairs (34.65%); unmatched-containing status more common in these pairs | That count differences cause every mismatch |
| Fixed, length-stratified 100-pair diagnostic sample | 91 equal nonempty-line counts, 9 different | That equal-line pairs are necessarily correct |
| Fixed 100-pair Test 1 | 33 review-flagged pairs; zero empty pairs in the sample | That all 33 flags are alignment errors |
| Fixed 100-pair Test 2 | 703 candidate line-alignment groups, 297 weak-evidence | That every unflagged line is verified |
| First 100 valid rows of `cleaned_dataset_A.csv`, separate Test 2 | 1,076 candidate groups, 461 weak, 18 unmatched, 55.48 s | Comparable accuracy to the stratified fixed-sample run |

The experiments uncovered two distinct difficulties: (1) **potentially partial or mismatched content in some original pairs**, and (2) **cross-script matching scores that can be low even for obvious Franco↔Arabic correspondence**. More segmentation/merging alone did not resolve them.

### Revised Phase B handoff

1. Preserve `ID`, original source/target, original formatting, and all Phase A audit evidence.
2. Review a diverse, fixed sample manually (`FULL_MATCH`, `PARTIAL_MATCH`, `WRONG`, `UNCLEAR`); for `PARTIAL_MATCH`, note which source and target spans correspond.
3. Use existing line structure and heuristic outputs only to **prioritize review** and propose candidates. Do not assume a high score means a correct pair.
4. Create trusted training candidates, freeze train/development/holdout splits before model selection, and train early baseline models.
5. Judge enhancements by **human-reviewed correspondence quality and downstream CER** (plus WER/exact match), not only heuristic confidence.

The official project requires **at least three feature representations, at least two models, and CER/WER/exact-match evaluation**, with **no external dataset**. See `03_Inspection_Plan.md`, `04_Current_Status_and_Next_Steps.md`, and `04_Next_Plan.md`.
