# Iterative Franco–Arabic cleaning and model improvement plan

## 0. Objective and operating contract

Start from the existing `hybrid_final`. Improve Franco–Arabic transliteration by fixing training-data alignment, protected-span handling, candidate generation, and candidate ranking. Optimize the **integer total of linguistic character errors** on the fixed 1,000-passage tuning set, without sacrificing exact copying or breaking the demo and submission paths.

A round starts from an immutable incumbent, diagnoses its remaining errors, and evaluates a finite set of applicable, independently controlled changes. Accept only a validated candidate with strictly fewer linguistic character errors. Repeat until a complete round produces no such candidate. A plateau means that the tested changes did not improve the incumbent; it does not establish that further improvement is impossible.

Deliverables:
- Reproducible baseline and benchmark manifests, scorer, and regression tests.
- Resumable experiment runner and round-by-round experiment log.
- Versioned winning cleaner, model, decoder, and inference configuration.
- One final held-out comparison and a documented promotion or rollback decision.
- Updated `README.md` and `PROGRESS.md`.

## 1. Freeze the benchmark, splits, and scoring contract

### 1.1 Data and reproducibility

- Preserve the existing training partition of `dataset.csv`, the same 1,000 tuning passages, and the same 10,000 held-out passages. Save their IDs, input/reference hashes, ordering, and split membership in immutable manifests.
- Audit split isolation, including identical input/reference pairs and near-duplicate groups where practical. Do not silently alter the existing benchmark. Record any contamination; resolve material leakage before claiming an unbiased result.
- Freeze reference text, reference linguistic spans, expected protected input spans, and the mapping between input protected spans and reference spans. Record Unicode, whitespace, punctuation, and tokenization policies explicitly. Resolve annotation ambiguities before comparing candidates; never change masks in response to model performance.
- Snapshot `hybrid_final`, its cleaner, model weights, tokenizer, decoder settings, code version, dependencies, and random seeds. Retain a runnable rollback artifact.
- The tuning set is for evaluation, error diagnosis, and selecting among experiments. Derive learned rules, candidate dictionaries, normalization mappings, thresholds fitted to data, and model weights only from the training partition (with an internal training-validation split if necessary). Do not add tuning examples to training or create example-specific exceptions. Keep the held-out set inaccessible to the improvement loop.

### 1.2 Metrics

Evaluate every candidate on the same 1,000 inputs with fixed reference labels. No filtering of difficult passages, candidate-defined masks, or use of gold protected spans at inference time.

| Metric | Definition and role |
|---|---|
| Linguistic character errors | Primary objective: integer sum of character substitutions, deletions, and insertions attributable to fixed linguistic reference spans. Lower is better. |
| Linguistic CER | Primary error count divided by the total number of fixed linguistic reference characters. Report as a percentage; never use rounded percentages for acceptance. |
| Full-passage CER | Micro-averaged edit distance against full frozen references, with a fixed denominator. Includes protected content and other characters. |
| WER | Micro-averaged word edit distance with a frozen tokenization policy. Diagnostic only. |
| Protected-span metrics | Expected-span detection precision/recall, exact-copy failures per span and passage, false protection of linguistic words, and missing/extra/duplicated spans. |
| Operational metrics | Output coverage, regression results, runtime, memory, and model size. Track operational costs; enforce any existing deployment limits. |

Implement the linguistic scorer once and test it independently:

1. Align the **actual complete prediction** to the frozen reference using deterministic character-level Levenshtein alignment with a documented tie-breaking order.
2. Charge substitutions and deletions to the label of the affected reference character. Charge an insertion to linguistic text if either adjacent reference character is linguistic (including passage edges where applicable). Specify handling of any neutral separators or empty references in tests and freeze that policy. Insertions wholly inside a protected region are evaluated by full CER and copy checks.
3. Use a fixed reference-based denominator. Never strip text based on the candidate's static detector or remove a passage because a cleaner or decoder fails. A blank prediction still incurs the relevant deletion errors; a missing prediction is a validation failure.
4. Test boundary insertions, missing and duplicated protected spans, repeated strings, empty predictions, Arabic/Latin mixing, and falsely protected words. Report ambiguous alignment cases; check adversarial examples in which linguistic output is hidden inside a protected span; require the independent copy gates to catch such cases.

Where the dataset reference disagrees with the literal protected source, record the discrepancy in the frozen manifest and use the source as the authority for exact copying. Keep raw-reference full CER separate from any optional copy-corrected reference metric.

Recompute the starting baseline with this scorer. The historical **7.904% full-passage CER** is contextual information, not the starting linguistic CER. Verify baseline reproducibility before proceeding.

## 2. Protected-span handling and training-data cleaning

### 2.1 Copying contract

Copy URLs, emails, structured dates, times, and literal numbers directly from the Franco source. Preserve case, separators, leading zeros, and digit script. Use context for ambiguous `72`; copy when uncertain. Keep alphanumeric Franco words such as `3ayez` eligible for transliteration.

- Implement one shared protected-span detector/restorer for training preparation, demo inference, batch inference, and submission generation, with explicit precedence for overlapping matches.
- Retain ordered, non-overlapping source offsets and the original literal strings. Use stable internal span IDs or a structured segmented representation; never regenerate protected strings through the model.
- Check that each detected span is restored once, in the correct order, with byte-for-byte literal equality. Separately compare detections with frozen benchmark annotations to detect misses and false protection. A detector cannot validate itself merely by restoring its own detections correctly.
- Add regression cases for punctuation adjacent to URLs/emails, repeated spans, mixed digit scripts, leading zeros, date/time formats, ambiguous numbers, and Franco words containing digits. Verify source reconstruction, no leaked placeholders, and consistent single/batch results.
- Distinguish hard copying invariants (every detected protected span restored exactly; all mandatory copy tests pass) from aggregate benchmark detection quality. Record any existing baseline failures and require no increase in expected-span copy failures or false-protection errors when selecting candidates.

### 2.2 Alignment-aware cleaning

For suspected training misalignments:

1. Identify corresponding static anchors and recover candidate phrase regions in source/reference order. Keep both original source and target offsets.
2. Verify monotonic, non-overlapping alignment, complete source accounting, and unambiguous correspondence. Exclude static contents from the transliteration targets while preserving relevant context and boundaries.
3. Quarantine uncertain or conflicting regions instead of manufacturing source–target pairs. Keep the raw dataset unchanged and record rejection reasons.
4. Measure retained passages, phrases, linguistic characters, rejection rates, and coverage by relevant error group. Review examples from training data to detect systematic loss of difficult but valid pairs.
5. Compare the revised cleaner against the incumbent using unchanged model architecture, training settings, and seed. Rebuild derived artifacts from the correct data version; never reuse incompatible caches.

## 3. Diagnose the incumbent at the start of every round

Run the fixed evaluator and produce an error report with counts, representative Franco–Arabic pairs, and contributions to the primary score. Assign a primary cause where evidence supports it; use secondary tags for overlapping causes and an `unknown` category rather than forcing uncertain classifications.

| Error group | Evidence to collect | Candidate direction |
|---|---|---|
| Static copying/detection | Missing, changed, duplicated, or falsely protected spans | Detector precedence, span boundaries, restoration fixes |
| Training alignment/cleaning | Incorrect phrase correspondences, anchor conflicts, excessive rejection, noisy mappings | Alignment-aware cleaner, quarantine rules |
| Candidate generation | Correct Arabic spelling absent from the actual decoder's candidate list | Candidate generator, search coverage, left-to-right character transducer |
| Candidate ranking | Correct spelling present but ranked below a wrong alternative | Contextual reranker, scoring features or weights |
| Other/unknown | Ambiguous references, token boundary errors, unexplained edits | Inspect evidence; queue only supported and testable changes |

For clearly aligned linguistic errors, log the incumbent's candidate list at the actual decoding settings. Measure **oracle candidate coverage**: the proportion of eligible error units for which the exact reference spelling exists in the candidate set. Fix the error-unit definition and matching policy, report the numerator, denominator, and excluded cases, and also report coverage weighted by linguistic character errors.

If candidate coverage is at least 50%, prioritize a contextual reranker. Otherwise prioritize a left-to-right character transducer. This threshold determines experiment order, not whether the other approach is permitted. If coverage cannot be measured reliably, treat it as unknown and use the available diagnostic evidence rather than inventing a percentage.

## 4. Run controlled improvement rounds

### 4.1 Create a finite experiment queue

Before launching a round, register its incumbent, diagnosis, candidate hypotheses, evaluation settings, and a finite queue of applicable experiments. Include:

- A protected-span fix when copying or detection errors remain and a testable cause is identified.
- An alignment-aware cleaning experiment when training alignment evidence supports it.
- The prioritized modeling approach and the alternative approach if applicable. Test the alternative before declaring a plateau even if the first approach fails to improve.
- Other small, evidence-based decoder or preprocessing changes when they address a diagnosed error group.

For each candidate, state the hypothesis, exact factor changed, parent, expected effect, training settings, and checks required. Record why an approach is not applicable. Freeze the queue for the round; defer newly discovered optional hypotheses to subsequent work rather than letting a round expand indefinitely.

### 4.2 Execute and evaluate

| Step | Required action |
|---|---|
| Build | Create each candidate from the round's starting incumbent, not from another unaccepted candidate. Change one experimental factor at a time. Hold unrelated settings fixed and document necessary dependent rebuilds. |
| Train | Fit on training data only. Use a fixed, recorded seed and consistent training/validation protocol. A new model architecture may require its own documented settings; do not attribute a multi-factor change to a single mechanism. |
| Decode | Produce a prediction for every tuning ID, in the correct order, through the real inference path. Save raw predictions and diagnostic outputs. |
| Score | Run the same frozen evaluator and compute integer error differences relative to the incumbent. Report improved/worsened passages and error groups, not just aggregate CER. |
| Validate | Apply all acceptance gates in section 5. Save machine-readable test results. |
| Confirm | For stochastic training changes, declare before the loop whether shortlisted gains require repeat-seed confirmation, and how that confirmation affects eligibility. If enabled, compare matched seeds against equivalent incumbent runs and report variability; never select the luckiest seed after inspecting tuning scores. |

Do not automatically bundle individually unproven changes. If the diagnosis explicitly supports an interaction, register a bounded joint experiment as a distinct, labeled candidate with appropriate component controls. If multiple changes win independently, carry the best into the next round and retest the other changes against the new incumbent where still relevant.

### 4.3 Maintain a resumable experiment log

Use one durable, machine-readable log and immutable artifacts. Record at minimum:

- Round ID, candidate ID, parent checkpoint/configuration, hypothesis, factor changed.
- Dataset/split/benchmark/scorer hashes, code/configuration hashes, seed, environment, checkpoint and prediction paths.
- Status (`queued`, `running`, `completed`, `invalid`, `failed`, `interrupted`), failure reason, attempt count, and test results.
- Integer errors, all secondary metrics, copy metrics, paired deltas, operational cost, and selection decision.

Use a stable experiment fingerprint (including parent, data, scorer, code, configuration, and seed). Skip identical completed experiments after restart. Commit results and incumbent updates atomically; resume from the last verified state. Retry transient failures under a predeclared bounded retry policy. Record exhausted failures as blockers, not as evidence that the hypothesis does not work.

## 5. Validate and select the winner

A candidate is eligible for selection only when:

- It produces exactly one valid output for every tuning ID and preserves ordering and blank lines in the submission format.
- Source reconstruction, split isolation, alignment invariants, protected-span restoration, and regression tests pass.
- Single/batch outputs agree for identical inputs, and demo/submission inference uses the same relevant preprocessing and decoding logic.
- Expected protected-span copy failures and false-protection errors do not increase relative to the incumbent; mandatory copy invariants pass.
- It meets existing deployment constraints, if any, and its artifacts and scores can be reproduced from the experiment log.

Use the following deterministic ordering among eligible candidates with strictly lower linguistic error counts:

1. Lowest integer linguistic character error count.
2. Lowest full-passage character error count (equivalent to full CER on a fixed denominator).
3. Smaller change relative to the incumbent (use a documented complexity/changed-component rule).
4. Stable candidate ID if still tied.

Do not accept a tie on the primary objective, even if a secondary metric improves. Report secondary regressions explicitly; copy and mandatory operational gates cannot be waived by a better linguistic score.

Promote the selected candidate to the **next tuning incumbent** only. Save the previous incumbent and its artifacts. Rediagnose the new incumbent and create the next finite experiment queue. Reconsider other previously tested changes only when the parent, data, configuration, or hypothesis materially changes.

## 6. Stop correctly

Let `E` be the round's starting linguistic character error count. A complete round has a documented outcome for every planned experiment: a scored candidate, a candidate invalidated by a conclusive acceptance-gate failure, or a justified determination of non-applicability. Unresolved execution failures or interruptions do not count as completed tests.

- If an applicable experiment remains unresolved after its retry allowance, report **blocked/incomplete**. Preserve the queue and any provisional best candidate for resumption; do not finalize the round.
- If the round is complete and an eligible candidate has fewer than `E` errors, select the best and continue with it.
- If the round is complete and no eligible candidate has fewer than `E` errors, stop: **tested-candidate plateau**.
- If a user-defined compute, time, or round budget is reached, stop with **budget exhausted**, not a plateau. Do not silently redefine the zero-improvement criterion.

Example: with `E = 7,400`, eligible counts of 7,405, 7,400, and 7,398 yield a new incumbent of 7,398. A subsequent complete round with only ties or increases establishes a plateau at 7,398. A failed experiment in that subsequent round prevents claiming a complete plateau until resolved.

Strict improvement in a nonnegative integer objective prevents accepted incumbents from cycling. It does not guarantee that each individual experiment finishes, so execution and retry limits must be explicit.

## 7. Confirm generalization and make the final promotion decision

Keep the 10,000 held-out passages outside all tuning rounds, error-driven design, and training. After the loop stops at a verified plateau:

1. Freeze the final incumbent, original `hybrid_final`, scorer, inference settings, and promotion criteria before opening the held-out results.
2. If the incumbent is unchanged, document that no candidate was selected; a duplicate comparison is unnecessary. Otherwise evaluate the two frozen systems once on all 10,000 passages with the same metric definitions and fixed held-out reference annotations.
3. Report absolute and relative changes in linguistic errors/CER, full CER, WER, protected-span failures, and operational metrics. Compute a paired passage-level bootstrap confidence interval for the linguistic CER difference, with a fixed analysis seed, to describe uncertainty. Treat it as supporting evidence, not a new post-hoc optimization target.
4. Promote the winner only if held-out linguistic errors strictly decrease, copy and regression gates pass, expected-span copy failures and false protection do not increase relative to the starting hybrid, and existing deployment constraints are satisfied. Otherwise retain `hybrid_final`. Small gains with substantial uncertainty should be described as such.
5. Do not try a runner-up, revise the model, adjust thresholds, or tune on the held-out results after this comparison. Any future improvement cycle informed by these results needs a fresh untouched final test set.

A blocked or budget-limited run is not a verified plateau. Preserve its best tuning checkpoint and report the stopping reason; do not automatically trigger the final held-out comparison while further tuning is planned.

## 8. Automation, tests, and documentation

Implement the workflow as an explicit state machine:

```text
incumbent = frozen_baseline

repeat:
    diagnosis = diagnose(incumbent, tuning_manifest)
    queue = register_finite_experiments(incumbent, diagnosis)
    results = execute_or_resume(queue)
    if unresolved_applicable_experiments_exist(results):
        stop_with_status("blocked/incomplete")

    winner = best_eligible_strict_improvement(results, incumbent)

    if winner exists:
        checkpoint_round_and_set_incumbent(winner)
        continue

    stop_with_status("tested-candidate plateau")
```

Check explicit resource limits before launching experiments and starting new rounds. Preserve state on interruption. On restart, restore the saved queue and incumbent rather than diagnosing or retraining completed work unnecessarily.

Test the loop with simulated improving, tied, worsening, invalid, failed, interrupted, resumed, duplicate, and budget-exhausted rounds. Include a case where an early experiment fails to improve but a later experiment wins, and a case where a better score fails a copy gate. Verify that held-out evaluation is never called from the tuning loop.

Update `README.md` with reproducible commands, scorer definitions, data preparation, inference usage, and final model/rollback instructions. Update `PROGRESS.md` with baseline and final metrics, round history, candidate outcomes (including failed and rejected attempts), representative Franco–Arabic pairs, stopping reason, held-out decision, and known limitations.

### Definition of done

- [ ] Frozen benchmark and scoring tests pass; starting baseline is reproducible.
- [ ] Protected-span detection and exact restoration are tested across inference paths.
- [ ] Every round and candidate can be reconstructed from the experiment log.
- [ ] Every accepted round strictly decreases the integer linguistic error count.
- [ ] The stopping status accurately distinguishes a plateau from incomplete or budget-limited work.
- [ ] Final held-out comparison, if warranted, is performed once and promotion follows the frozen criteria.
- [ ] Winning artifacts, rollback artifacts, documentation, and regression results are saved.

## 9. Decisions to set before execution

The source plan does not specify the repository's actual commands, existing deployment limits, compute budget, dependency versions, or how many repeat seeds are affordable. Inspect the repository and record these in the run configuration before execution. Keep all proposed additions above compatible with the existing split sizes, exact-copy policy, strict-improvement objective, and held-out isolation; do not invent project-specific commands or report unmeasured results.
