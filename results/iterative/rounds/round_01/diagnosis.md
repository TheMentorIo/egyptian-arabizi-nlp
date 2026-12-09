# Diagnosis — round_01 (`baseline_hybrid_final`)

- **Linguistic char errors:** `5,700` / `97,000` (**CER=5.876%**)
- **Full-passage char errors:** `5,880` / `97,885` (**CER=6.007%**)
- **WER:** `16.86%`
- **Protected spans:** expected=`277`, copy_failures=`24` (`passages=16`), missing=`11`, duplicated=`13`, false_protection=`0`

## Oracle Candidate Coverage
- **Eligible aligned error words:** `589 / 873` (**67.47%** unweighted; excluded=`2352`)
- **Weighted by linguistic char edits:** `949 / 1457` (**65.13%**)
- **Recommended primary modeling direction:** `contextual_reranker`

## Error Groups
| Error Group | Passages | Linguistic Char Errors | Share |
|---|---:|---:|---:|
| `static_copying_detection` | 16 | 161 | 2.8% |
| `training_alignment_cleaning` | 64 | 453 | 7.9% |
| `candidate_generation` | 123 | 851 | 14.9% |
| `candidate_ranking` | 371 | 2989 | 52.4% |
| `other_unknown` | 290 | 1246 | 21.9% |
