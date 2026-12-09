# Diagnosis — round_06 (`r5_ambig_neural_oov_rescue`)

- **Linguistic char errors:** `5,549` / `97,000` (**CER=5.721%**)
- **Full-passage char errors:** `5,549` / `97,885` (**CER=5.669%**)
- **WER:** `16.43%`
- **Protected spans:** expected=`277`, copy_failures=`13` (`passages=7`), missing=`0`, duplicated=`13`, false_protection=`0`

## Oracle Candidate Coverage
- **Eligible aligned error words:** `574 / 850` (**67.53%** unweighted; excluded=`2334`)
- **Weighted by linguistic char edits:** `929 / 1418` (**65.51%**)
- **Recommended primary modeling direction:** `contextual_reranker`

## Error Groups
| Error Group | Passages | Linguistic Char Errors | Share |
|---|---:|---:|---:|
| `static_copying_detection` | 7 | 53 | 1.0% |
| `training_alignment_cleaning` | 70 | 496 | 8.9% |
| `candidate_generation` | 122 | 849 | 15.3% |
| `candidate_ranking` | 359 | 2926 | 52.7% |
| `other_unknown` | 294 | 1225 | 22.1% |
