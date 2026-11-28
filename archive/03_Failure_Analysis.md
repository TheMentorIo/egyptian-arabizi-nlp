# 03 — What failed, why, and what we learned

## Problem 1 — We assumed the input paragraph pair was fully corresponding

Some sample pairs have added, missing, or differently ordered material on one side. A forced algorithm must either merge unrelated text or silently discard portions. **Segmentation cannot repair a fundamentally incorrect pair.**

What evidence supports this: source inspection of the fixed sample identified differing line counts and examples with extra Arabic content. A different line count alone is **not** proof of missing information; manual review is required.

## Problem 2 — Cross-script character similarity does not equal correspondence

Examples such as `n2l w t7weel el ta2a` ↔ `نقل وتحويل الطاقة` can be correct but score poorly under naive Latin-to-Arabic mapping plus character overlap. Franco contains spelling variation, nonstandard numerals, attached clitics, English words, and phonetic ambiguity. Conversely, two sentences on the same topic can appear similar without being exact transliterations.

**Lesson:** A threshold on a basic heuristic score is not a calibrated probability of a true match. Lowering it just to produce more `HIGH` rows is not a valid fix.

## Problem 3 — Sentence boundaries were selected before validating content

Independent sentence splitting can produce 3:1 or more complex boundary differences, while the B11 transition set permits at most 2:2 groups. Count mismatch correlated with extra unmatched operations, but even equal-count pairs were frequently `UNCERTAIN`.

**Lesson:** Neither equal counts nor punctuation alignment proves correspondence.

## Problem 4 — Arbitrary chunking destroyed strong structural clues

A fixed word-count chunk could cross newline boundaries and combine the end of one sentence with the start of the next. More merge combinations increased the search burden; small-chunk methods also hit per-paragraph size caps.

**Lesson:** Use newlines as *soft evidence*, never discard them, but do not let arbitrary chunk counts define sentence truth.

## Problem 5 — Greedy/progressive boundaries can propagate an early error

Franco-first boundary search solved the immediate need to avoid independently presegmenting Arabic, but weak similarity sometimes attached very long Arabic spans to short Franco fragments. Beam search reduced some local commitment but did not resolve pair correctness.

**Lesson:** A sophisticated boundary search is limited by its scoring function and by mismatch in source/target content.

## Problem 6 — Word-first alignment raised scores without verifying correctness

Word matching found sensible words and rebuilt readable spans, but it could also produce implausible forced matches. The same approach can create multiple groups with different meanings, making raw `MATCH` percentages incomparable to sentence-level `HIGH` percentages.

**Lesson:** Readable output and higher heuristic scores are useful debugging evidence, **not measured precision/recall**.

## Problem 7 — No ground-truth evaluation set

All experiments used automatically generated confidence labels. We never had a manually reviewed sample identifying `FULL_MATCH`, `PARTIAL_MATCH`, `WRONG`, and `UNCLEAR` pairs and the source/target spans that truly match. Consequently, we could not calculate:
- precision of accepting a candidate pair;
- recall of recoverable matching material;
- sentence/word boundary accuracy;
- the rate of rejecting correct but unusual spellings.

**Primary lesson:** Stop optimizing heuristics without a reference set; build the evaluation set first.

## What was **not** proved

- We have **not** proved that the entire dataset is mispaired.
- We have **not** proved that 95.95% of real alignments are incorrect; that number was a *low-heuristic-evidence* share in one B11 partial output.
- We have **not** proved word-first alignment is superior on real alignment accuracy.
- We have **not** demonstrated that training on all existing paragraph pairs would fail or succeed.
- We have **not** compared final transliteration models using CER/WER/exact-match accuracy.

## Decisions

1. Do not run expensive full-data B11 alignment as a prerequisite to baseline training.
2. Preserve Phase A cleaning and the experimental outputs for analysis/reproducibility.
3. Hold out a manually verified subset for evaluation.
4. Train initial models only after specifying data selection and evaluation criteria.
5. Add complexity only when it improves an independently measured metric.


## Correspondence cleaner observations, 27 November 2026

| Source | Observation | Consequence |
|---|---|---|
| ID 2 | The Franco starts with a list of retinal conditions. The Arabic starts with an explanation and later contains matching list items, including `Elghesh2 Faw2 Elshabkeya` / `الغشاء فوق الشبكية`. | The cleaner skips the introduction and recovers supported entries. Rejecting the entire record loses usable passages. |
| ID 71 | A candidate contained an Arabic sentence copied to both fields, with Latin acronyms APNI and PANDAS. Checking for Latin anywhere on the left and Arabic anywhere on the right admitted it. | Require at least two aligned word groups with actual Latin-to-Arabic conversion. ID 71 now yields zero candidates. |
| ID 1 | The opening two lines match. The next corresponding line begins `el 2anbela el nwya` / `القنبلة النووية`; the pronunciation keys for these spelling variants differ. | The cleaner recovers the opening and queues the later line. This is a concrete missed match. Review coverage alongside precision. |

Clause boundaries limit recovery. A matching phrase embedded within a longer clause can remain in the queue. Ambiguous repeated phrases and passages with fewer than three words on either side can also be missed. Phonetic keys collapse some distinct words. Human review is needed to measure how often these choices matter.
