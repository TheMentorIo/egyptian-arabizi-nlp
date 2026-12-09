# Diagnosis — round_03 (`r2_dual_neural_oov`)

- **Linguistic char errors:** `5,588` / `97,000` (**CER=5.761%**)
- **Full-passage char errors:** `5,769` / `97,885` (**CER=5.894%**)
- **WER:** `16.61%`
- **Protected spans:** expected=`277`, copy_failures=`24` (`passages=16`), missing=`11`, duplicated=`13`, false_protection=`0`

## Oracle Candidate Coverage
- **Eligible aligned error words:** `578 / 853` (**67.76%** unweighted; excluded=`2338`)
- **Weighted by linguistic char edits:** `939 / 1428` (**65.76%**)
- **Recommended primary modeling direction:** `contextual_reranker`

## Error Groups
| Error Group | Passages | Linguistic Char Errors | Share |
|---|---:|---:|---:|
| `static_copying_detection` | 16 | 157 | 2.8% |
| `training_alignment_cleaning` | 68 | 461 | 8.2% |
| `candidate_generation` | 119 | 803 | 14.4% |
| `candidate_ranking` | 360 | 2947 | 52.7% |
| `other_unknown` | 294 | 1220 | 21.8% |
