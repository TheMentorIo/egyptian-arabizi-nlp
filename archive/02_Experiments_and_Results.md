# 02 — Chronological experiments and measured results

**Interpretation rule:** These are *automated heuristic outputs*, not accuracy against a manually verified gold set. Different experiments used different samples, stages, and definitions, so their scores are generally **not directly comparable**.

## A. Phase B / B11 sentence alignment (large partial run)

**Design:** Independently segment Franco and Arabic into sentence-like units, then dynamic-programming alignment with operations `1:1`, `1:2`, `2:1`, `2:2`, `1:0`, `0:1`. Matching included approximate Franco-to-Arabic conversion, character-overlap, length similarity and number/URL cues; many matches had low scores. Paragraphs exceeding size limits could be deferred.

**Performance (user-reported progress snapshot):** After 1.5 hours, `B11_paragraph_alignment_status.csv` contained **36,360** rows of an approximately **530,332**-paragraph run (about **6.86%**). At that early average speed a roughly **22-hour total runtime** was projected; that was a projection, **not** an observed full-run duration.

**Status at 36,360 paragraphs (reported):**

| Paragraph status | Count |
|---|---:|
| `UNCERTAIN` | 20,202 |
| `HAS_UNMATCHED` | 15,317 |
| `DEFERRED_SIZE` | 797 |
| `HIGH_HEURISTIC_ONLY` | 44 |

**Group counts at that point (reported):** 728,325 aligned groups, of which 698,857 were `Low_Evidence_Groups` (**95.95%**), leaving 29,468 not flagged low-evidence. Mean paragraph score **0.4365**, median **0.4769**. These figures are not true-match accuracy.

**Segmentation diagnosis at later 37,726-row snapshot (reported):** 24,654 (**65.35%**) had equal unit counts; 13,072 (**34.65%**) differed. `HAS_UNMATCHED` occurred in **32.90%** of equal-count and **59.51%** of different-count paragraphs. This demonstrates an **association** between count mismatch and unmatched outputs, but equal counts did not resolve uncertainty.

**Decision:** Pause B11 rather than apply it blindly to the whole dataset.

## B. Arbitrary chunk segmentation + merge

**Design:** Split both sides into small word-count chunks; try adjacent chunk merges and choose a DP alignment path. Later added verbose traces.

**Observed qualitative failure:** Fixed word-count splitting crossed original newline boundaries, for example combining `tany` (end of one Franco sentence) with `el 2anbela` (start of the next). The alignment path then matched fragments of different sentences.

**Structure-aware variant:** Preserve newline/sentence cues, allow internal chunking and penalize crossing strong boundaries. On the archived 100-row chunk experiment (`chunk_alignment_test_100.zip`), **12 rows** had `State=OK` and **88** were not aligned due to limits/eligibility. Within the 12 processed rows:

| Metric | Baseline | Chunk version |
|---|---:|---:|
| Groups | 97 | 241 |
| High heuristic | 13 | 36 |
| Uncertain | 84 | 205 |
| Unmatched | 1 | 3 |
| Mean of per-row mean scores (12 rows) | ~0.553 | ~0.531 |

**Decision:** Do not continue splitting every line into many arbitrary chunks. Bigger group counts are not proof of improvement.

## C. Progressive Franco-first segmentation (V1 and V2)

**Design:** Segment the Franco paragraph first, keep Arabic unsplit initially, and predict successive Arabic word boundaries with beam-search/lookahead. V2 improved punctuation/number handling and allowing unmatched spans.

**Previously reported results on 100 examples per version:**

| Metric | V1 | V2 |
|---|---:|---:|
| Paragraphs processed | 100 | 100 |
| Alignment groups | 2,154 | 2,049 |
| High heuristic | 119 | 104 |
| Uncertain | 2,033 | 1,938 |
| Unmatched | 2 | 7 |
| Mean paragraph score | 0.5424 | 0.5463 |

**Observed failure:** Even V2 could align a short Franco fragment (`ba3d ma`) to a much longer Arabic sentence. Progression can propagate an early incorrect Arabic boundary; poor underlying similarity remained.

**Decision:** Boundary-search improvements alone were insufficient.

## D. Word-first alignment and sentence reconstruction (V1 and V2)

**Design:** Token-level alignment with 1:1 and one-to-many matching, then reconstruct sentence-like spans using word evidence and original punctuation. Preserve paragraph text.

**V1 reported 10-row run:** 6 processed, 4 deferred for word-count limits; 842 word groups, 653 `MATCH`, 189 `LOW_EVIDENCE`, 64 reconstructed spans. Some valid transliterations received poor scores.

**V2 reported 20-row run; CSV exports inspected:**

| Metric | Result |
|---|---:|
| Paragraphs processed | **20 / 20** |
| Franco tokens | 5,006 |
| Arabic tokens | 4,301 |
| Word alignment groups | 4,341 |
| `MATCH` | 3,048 (70.21%) |
| `LOW_EVIDENCE` | 985 (22.70%) |
| `UNMATCHED_FRANCO` | 201 (4.63%) |
| `UNMATCHED_ARABIC` | 107 (2.46%) |
| Reconstructed spans | 325 |

**Decision:** Better handling of long inputs and useful text spans, **but not an accuracy estimate**. Alignment can still force wrong word correspondences; 325 reconstructed spans are not verified sentence pairs.

## E. Fixed 100-paragraph sample and Test 1 cleaning

**Design:** Create one reproducible stratified sample (`alignment_sample_100.zip`) across four length bands; preserve both original paragraphs. Run light, non-destructive cleaning and validation (`test1_clean_validation.zip`).

**Verified sample/validation findings:**
- **100** paragraph pairs.
- **91** with equal nonempty line counts; **9** with different counts.
- **33** pairs had one or more *review flags*.
- **8** Franco texts contained Arabic-script characters; **25** Arabic texts contained Latin characters (overlapping flags).
- **0** Franco cleaned copies changed; **1** Arabic cleaned copy changed.
- **0** empty pairs reported during this test.

**Decision:** Keep clean source/target as distinct, preserved fields. Treat flags as triage hints, not deletion rules.

## F. Test 2 line alignment on fixed sample

**Input:** Test 1 cleaned 100-pair ZIP (`test2_line_alignment_results.zip`).

| Operation | Count |
|---|---:|
| `1:1` | 653 |
| `1:2` | 19 |
| `2:1` | 1 |
| `2:2` | 9 |
| `0:1` unmatched Arabic | 21 |
| **Total** | **703** |

**Weak-evidence review groups:** **297**. Equal line counts help generate candidate pairs but do not verify the content.

## G. Test 2 line alignment on `cleaned_dataset_A.csv` (`--sample 100`)

**Important:** This is the **first 100 valid rows**, not the fixed stratified 100 sample. Source: the uploaded `report.json` and `line_alignments.csv`.

| Measure | Observed result |
|---|---:|
| Paragraphs processed | **100 / 100** |
| Rows scanned | 100 |
| Alignment groups | **1,076** |
| `1:1` | 1,005 |
| `1:2` | 39 |
| `2:1` | 2 |
| `2:2` | 12 |
| `0:1` | 18 |
| Weak-evidence groups | **461** |
| Unmatched groups | **18** |
| Elapsed time | **55.48 s** |

There were **no verified correctness labels**. This run demonstrates script execution/coverage and produces candidate line pairs—not a validated alignment model.

## Summary: why these were not accepted as a final solution

All approaches produced some visually good examples, but **none has been benchmarked against manually verified matching/mismatching pairs**. Score thresholds, group counts, and completion rates cannot establish generalizable alignment correctness. See [03 — Failure analysis](03_Failure_Analysis.md).


## H. Raw-data correspondence cleaning, 27 November 2026

**Input and method.** The cleaner reads the original CSV with quoted multiline fields and indexes candidate sequences spanning one to three adjacent clauses. Each word must have an ordered phonetic match on the other side; one-to-two and two-to-one word groups allow attached articles and conjunctions. The algorithm skips unsupported or ambiguous regions and combines adjacent accepted passages. A final check requires at least two word groups to change from Latin to Arabic script and excludes boundaries inside dotted words or numbers.

**What was fitted.** This first run uses explicit Arabizi character and digraph rules. The 200-record reference sheet is awaiting human labels. On future runs the cleaner can learn additional word forms and character correspondences from reviewed development passages only. Phonetic equality is evidence for a candidate, and correctness is adjudicated separately.

**Outputs.** `provisional_pairs.csv` stores exact original text and offsets. `review_queue.csv` stores unmatched locations. The frozen review materials and machine-readable counts live alongside them in `correspondence_outputs/`. The independent audit samples uniformly from exported pairs outside the 200 reference source groups. This sample estimates pair precision; it does not estimate the share of all original records that correspond.

| Full-run measure | Count |
|---|---:|
| Original records scanned | 542,947 |
| Candidates before checking script conversion and dotted boundaries | 1,304,086 |
| Candidates removed by those checks | 63,896 |
| Whole paragraphs exported | 41 |
| Passages recovered from 403,067 partially matched records | 1,240,149 |
| Total provisional pairs | 1,240,190 |
| Records yielding no candidate | 139,839 |
| Unselected regions queued for review | 1,699,341 |
| Human-reviewed pairs at handoff | 0 |

The initial scan took 667 seconds. Applying the final checks to those saved candidates took another 191 seconds, excluding independent export verification. The accepted source records reconcile as 41 whole + 403,067 partial + 139,839 with no candidate = 542,947. The supplied CSV's SHA-256 is `8f2868aaf3fe9d411b8517a61bb3f9d5baf3ec27f5ead17da8157a8c07a714bc`.

**Evaluation status.** There are 143 candidate pairs from the 100 reserved reference records. The separate 200-pair audit is ready, with zero judgments entered. Reserved precision, character recovery against reviewed passages, and audit precision are unmeasured. The release target is at least 196 correct out of 200. All automatic exports retain provisional status. [Counts](../results/diagnostics/counts.json) · [Evaluation](../results/diagnostics/evaluation.json)

**Export verification.** Re-reading the original CSV reproduced both text slices for every provisional pair and accounted for all 1,699,341 queued regions. The exports contain 3.66% of raw Franco characters and 3.43% of raw Egyptian characters. The median exported source passage contains 6 word tokens (lower median). These describe retained volume. Measuring recovery of genuinely matching text requires reference annotations. [Verification counts](../results/diagnostics/verification.json)
