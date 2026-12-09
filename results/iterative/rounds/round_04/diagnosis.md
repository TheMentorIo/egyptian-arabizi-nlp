# Diagnosis — round_04 (`r3_protected_spans`)

- **Linguistic char errors:** `5,568` / `97,000` (**CER=5.740%**)
- **Full-passage char errors:** `5,568` / `97,885` (**CER=5.688%**)
- **WER:** `16.48%`
- **Protected spans:** expected=`277`, copy_failures=`13` (`passages=7`), missing=`0`, duplicated=`13`, false_protection=`0`

## Oracle Candidate Coverage
- **Eligible aligned error words:** `580 / 855` (**67.84%** unweighted; excluded=`2340`)
- **Weighted by linguistic char edits:** `942 / 1431` (**65.83%**)
- **Recommended primary modeling direction:** `contextual_reranker`

## Error Groups
| Error Group | Passages | Linguistic Char Errors | Share |
|---|---:|---:|---:|
| `static_copying_detection` | 7 | 53 | 1.0% |
| `training_alignment_cleaning` | 70 | 496 | 8.9% |
| `candidate_generation` | 121 | 845 | 15.2% |
| `candidate_ranking` | 362 | 2948 | 52.9% |
| `other_unknown` | 295 | 1226 | 22.0% |
