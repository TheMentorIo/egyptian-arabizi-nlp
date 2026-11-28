# Egyptian Arabizi → Egyptian Arabic

The project converts Franco such as `n2l w t7weel el ta2a` into Egyptian Arabic such as `نقل وتحويل الطاقة`. The first trained baseline is ready to use.

**Audit complete.** The supplied review marked 195 of 200 sampled pairs correct (97.5%). The sample came from the cleaner’s 1,240,190 proposed pairs. The 195 confirmed passages carry the audit split and should be held out of training along with other passages from their source records. The baseline uses a separate development split. [Submitted judgments](franco_egyptian_reviewed.csv) · [Audit results](results/diagnostics/evaluation.json)

The submitted file omitted reviewer names. Ten rows had differences in line-break formatting or escaped list markers. The project audit keeps the original text and offsets and imports the supplied decisions.

## Modeling stages

1. **Freeze the split.** Group original paragraphs by Franco text after case and whitespace normalization. Hold out all source groups represented in the audit or reference sheets. Assign about 5% of remaining source groups to development by a deterministic hash. Drop training passages whose normalized Franco also occurs in development, and exclude passages found in held-out review groups from both sets.
2. **Fit a word baseline.** Learn the most frequent Egyptian spelling for each aligned Franco word or two-word expression in training. The cleaner’s phonetic rules supply word alignment during training. Prediction takes only Franco as input.
3. **Compare character and combined models.** Learn the Arabic character sequences emitted by a Franco character using its left and right neighbors. Compare this model alone and as a fallback for unseen words in the word baseline.
4. **Evaluate.** Score every retained development passage with corpus CER, corpus WER and exact match, collapsing whitespace and preserving spelling and punctuation. Break down scores by Franco passage length. Select the lowest overall CER for prediction.
5. **Use the raw training paragraphs.** Run `expand` to learn additional Franco word spellings from `dataset.csv`. A paragraph casts a vote when a previously unseen Franco form has a single Egyptian spelling with a matching phonetic key in that paragraph. Each new entry needs support from at least two distinct normalized source paragraphs and at least 80% agreement among the votes cast. Paragraphs containing token sequences from held-out candidate passages are excluded. Score the expanded model on the frozen development set; `predict` uses its vocabulary when overall CER improves.

The [modeling script](modeling/train.py) runs with standard Python on CPU. From the project folder:

```sh
python3 modeling/train.py split
python3 modeling/train.py train
python3 modeling/train.py expand
python3 modeling/train.py predict "ana 3ayz aroo7 el gam3a"
```

### First development results

Stages 1–4 are complete. Training used 1,124,606 passages. Development used 61,828 passages across 20,098 original records. The split excluded 53,756 candidate passages for review isolation or normalized source-text overlap.

| System | CER ↓ | WER ↓ | Exact match ↑ |
|---|---:|---:|---:|
| Word lookup | 8.08% | 15.63% | 52.51% |
| Character model | 12.15% | 56.66% | 7.96% |
| Word lookup with character fallback | **3.69%** | **14.53%** | **55.48%** |

The combined system achieved the lowest CER. For 1,371 passages of 16 or more words, exact match was 28.15%. The cleaner selected the evaluation passages using phonetic correspondence, so these figures describe performance on that subset. [Model checkpoint](results/modeling/baseline.json) · [Scores by length](results/modeling/scores.json) · [Frozen source split](results/modeling/source_split.csv)

## Review a pair

1. Open the audit CSV as UTF-8. Read the `Franco` and `Egyptian` cells in the same row.
2. Enter `yes` in `correct` if both passages contain the same words in order, allowing transliteration, spacing and punctuation differences. Enter `no` if either passage adds, drops or changes content. Leave undecided rows blank.
3. Optionally add initials in `reviewer` and save the CSV, preserving the other columns. From the project folder, run `python3 clean_pairs.py evaluate` to update the [reviewed pairs](results/pairs/verified_pairs.csv) and [review scores](results/diagnostics/evaluation.json).

The team's release target is 196 correct judgments out of 200. The [full annotation instructions](archive/04_Next_Plan.md#reviewing-correspondence) explain how to mark partially matching records.

## Which file do I need?

| I want to… | Open |
|---|---|
| Read the assignment | [Project brief](NLP-Project-F26.pdf) |
| See the original paired paragraphs | [dataset.csv](dataset.csv) |
| See what the cleaner extracted | [Provisional pairs](results/pairs/provisional_pairs.csv) |
| See passages a person has confirmed | [Verified pairs](results/pairs/verified_pairs.csv) |
| Mark matching spans in 200 original records | [Reference sheet](results/review/reference.csv) |
| Judge the cleaner’s predictions on the reserved reference records | [Reserved pairs](results/review/reserved_pairs.csv) |
| Find text the cleaner skipped | [Review queue](results/diagnostics/review_queue.csv), with original IDs and character offsets |
| Check run totals, verification, or learned spellings | [Diagnostics folder](results/diagnostics/) |
| Understand earlier cleaning attempts | [Experiment log](archive/02_Experiments_and_Results.md) and [failure analysis](archive/03_Failure_Analysis.md) |

## How the script works

[clean_pairs.py](clean_pairs.py) reads each original record, compares the pronunciation of Franco and Arabic word groups in sequence, and extracts matching passages. It can skip an extra heading or recover part of a paragraph. Each export carries its original ID and character offsets so you can look up both sides.

| Command | Purpose |
|---|---|
| `python3 clean_pairs.py prepare` | Draw the 200 original records for a new review sheet. |
| `python3 clean_pairs.py clean` | Extract candidate pairs and generate the audit sample. |
| `python3 clean_pairs.py verify` | Check exported text and unmatched regions against the original CSV. |
| `python3 clean_pairs.py evaluate` | Read saved judgments and update the reviewed output and scores. |

For a fresh run, add `--output results/new_run` to each command and run them in table order. For the existing run, use `evaluate` after editing review sheets. Run the [tests](tests/) with `python3 -m unittest discover -s tests`. The cleaner uses the Python standard library on Linux with Python 3.11 or later.
