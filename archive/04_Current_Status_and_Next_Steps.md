# 04 — Current Project Status and Next Steps

## Active data source and handoff, 27 November 2026

The current cleaner reads the distributed `dataset.csv` directly. The saved Phase A notebook reports 530,332 retained records after script and density filters. That historical count measures filter survival. Correspondence quality requires separate review of the actual Franco and Arabic.

The current run scanned all **542,947 records** and exported **1,240,190 provisional pairs**. These comprise 41 entire paragraphs and 1,240,149 shorter passages. Another 139,839 records yielded no candidate. The review queue contains 1,699,341 unmatched regions across the dataset.

**Pending human review.** The reference sheet has 100 development and 100 reserved records, and the independent audit has 200 provisional pairs. No human judgments have been supplied. Precision and recovery are pending. The release target is 196 correct audit pairs out of 200. [Provisional pairs](../results/pairs/provisional_pairs.csv) · [Reference sheet](../results/review/reference.csv) · [Audit sheet](../results/review/audit.csv)

The full-run counts and evaluation details appear in the 27 November experiment entry. Use the current workflow and annotation rubric for reviewing or reproducing the run. [Experiment log](02_Experiments_and_Results.md) · [Cleaning and review workflow](04_Next_Plan.md)

## Confirmed historical state

| Item | Historical count / result | Status |
|---|---:|---|
| Original input rows | 542,947 | Record-level inspection completed |
| Incomplete rows removed | 12 | Completed |
| Extra identical pairs removed | 14 | Completed |
| Base `cleaned_dataset.csv` | **542,921** pairs | Historical record-level output |
| Script review flags on base | **28,239 (5.20%)** | Historical measurement; NOT deletion count |
| Low-density pairs on base | **4,087 (0.7528%)** | Historical reviewed set; IDs/rule not in archive |
| Formatting review flags on base | **70,931 (13.07%)** | Historical measurement; NOT deletion count |

Original-base statistics are **not** the expected counts for Phase A retained subsets.

## Updated Phase A workflow and files

**A1 script cleaning → A2 length inspection → A3 density cleaning → A4 formatting review.** Input `cleaned_dataset.csv` remains unchanged. The final cleaned output is **`cleaned_dataset_A.csv`** in the same directory.

| Stage | Operational behavior | Output |
|---|---|---|
| **A1 — Script** | Delete Franco with **zero Latin-script letters** or Egyptian with **zero Arabic-script letters**; keep otherwise. Inspect mixed/dominant-script review flags separately. | `phase_A_outputs/intermediate_after_A1.csv` plus summaries and plot |
| **A2 — Length** | Inspect the A1 survivors. No deletion. | Length stats, examples, histograms and boxplot |
| **A3 — Density** | Compute 120×120 length grid on A1 survivors; **automatically delete occupancy ≤ 2 pairs**. Ratio-IQR anomalies remain review-only. | `cleaned_dataset_A.csv`, grid/numeric summary, deleted ID list and four plots |
| **A4 — Formatting** | Inspect retained pairs for line, bullet, numbering differences. No deletion. | Formatting numeric summaries, two plots and examples |

**Important rule distinction:** The historical **4,087 low-density IDs** were approved for exclusion, but the ZIP provides neither those IDs nor the precise original detection threshold. The notebook uses the **new, explicit, reproducible occupancy ≤ 2 rule** so it can run independently. This may yield a different result; it does **not** claim the old list is reconstructed.

## Earlier archive status before the saved notebook run was inspected

The archive contains no `cleaned_dataset.csv`. Therefore A1 deletion count, A3 deletion count, A4 retained-only flags, final row count, and full-data runtime all remain **unverified** until the notebook is run on the actual data. The executable code and synthetic tests are not substitutes for a full-data run.

## How to run and check

1. Put `cleaned_dataset.csv` next to `Paragraph Level Inspection Phase A.ipynb` (or configure `SOURCE_CSV` in the first code cell).
2. Run cells from top to bottom. The chunk size is **10,000**, and the notebook writes `cleaned_dataset_A.csv` beside the input; it does not overwrite the input.
3. Check `phase_A_outputs/Phase_A_execution_audit.csv`, A3 removed-ID evidence, and the nine saved plots. Investigate A4 flags before declaring structural alignment quality.
4. Continue to Phase B: meaning, dialect and content alignment. Rare density or formatting mismatches alone cannot prove incorrect conversions.

**Notebook:** `Paragraph Level Inspection Phase A.ipynb`. **Record-level notebook:** `Record Level Inspection.ipynb` (unchanged). **Original historical findings:** `01_Record_Level_Findings.md` and `02_Phase_A_Paragraph_Findings.md`.


---

## Current status update — 22 November 2026

The counts in the **Confirmed historical state** section are preserved as originally recorded. This update documents later experiments without treating their scores as verified alignment accuracy.

### Diagnostic experiment record

| Cohort / method | Recorded outcome | Interpretation |
|---|---|---|
| B11 at 36,360 paragraphs | 728,325 aligned groups; 698,857 low-evidence (95.95%); 797 paragraphs deferred for size | Heuristic flags, **not** true-match error rate |
| B11 at 37,726 paragraphs | 34.65% had unequal sentence-unit counts | Segmentation mismatch associated with more unmatched outputs |
| Chunk-and-merge experiment | 12 / 100 processed in one structure-aware test; other cases hit size/eligibility limits | Over-segmentation and coverage problems |
| Progressive V1/V2 | 100 / 100 paragraphs processed per run; most groups labeled uncertain | Low confidence and some clearly implausible matches remained |
| Word-first V2 | 20 / 20 paragraphs processed; 4,341 word groups, 3,048 `MATCH` | Better processing coverage; **not** measured precision |
| Fixed stratified 100-pair sample | 91 pairs had equal nonempty-line counts; Test 1 flagged 33 for review | Formatting offers candidate anchors, not validation |
| Fixed-sample Test 2 | 703 line groups, 297 weak | Provisional line pair candidates |
| Direct-dataset Test 2, first 100 valid rows | 1,076 groups: 1,005 `1:1`, 39 `1:2`, 2 `2:1`, 12 `2:2`, 18 `0:1`; 461 weak; 55.48 seconds | Separate cohort, heuristic candidate results |

### Updated decision

**Pause automatic full-dataset alignment as a mandatory pretraining step.** The key unresolved issue is whether each target contains the same information as its Franco source, not simply how to split sentences. Do not delete suspicious pairs solely because their lengths, formatting or similarity scores are unusual.

### Next actions recorded on 22 November (historical)

1. Create a **human-verified correspondence reference set** from diverse examples: `FULL_MATCH`, `PARTIAL_MATCH`, `WRONG`, `UNCLEAR`; record missing content and matching source/target spans.
2. Hold out a portion of the reviewed set for independent evaluation; optionally double-label some items.
3. Recover high-trust paragraph/line/span pairs from reviewed material for an initial training set.
4. Freeze train/dev/holdout IDs and prevent near-duplicate leakage.
5. Train a baseline Franco→Egyptian-Arabic script system on approved project data; report **CER (primary), WER and exact-match**.
6. Expand by targeted human review and model-assisted triage; only reintroduce automatic alignment if it improves checked correspondence accuracy or development CER.

**Assignment obligations:** use no external dataset; compare **at least three feature representations** and **two models**; produce report, code, weights and demo. Any external pretrained model/service requires instructor-policy clarification.

**Not yet verified or completed:** exact final Phase A retained count/audit reconciliation; gold correspondence labels; full-data alignment correctness; trained baseline models; measured CER/WER/exact-match on a frozen development set.

For a full experiment log and rationale, see `02_Experiments_and_Results.md`, `03_Failure_Analysis.md`, `04_Next_Plan.md`, and `05_Evidence_and_Reproducibility.md` in this package.
