# Diagnosis — round_02 (`r1_reranker_linear`)

- **Linguistic char errors:** `5,612` / `97,000` (**CER=5.786%**)
- **Full-passage char errors:** `5,793` / `97,885` (**CER=5.918%**)
- **WER:** `16.71%`
- **Protected spans:** expected=`277`, copy_failures=`24` (`passages=16`), missing=`11`, duplicated=`13`, false_protection=`0`

## Oracle Candidate Coverage
- **Eligible aligned error words:** `575 / 859` (**66.94%** unweighted; excluded=`2344`)
- **Weighted by linguistic char edits:** `932 / 1438` (**64.81%**)
- **Recommended primary modeling direction:** `contextual_reranker`

## Error Groups
| Error Group | Passages | Linguistic Char Errors | Share |
|---|---:|---:|---:|
| `static_copying_detection` | 16 | 160 | 2.9% |
| `training_alignment_cleaning` | 67 | 458 | 8.2% |
| `candidate_generation` | 123 | 830 | 14.8% |
| `candidate_ranking` | 358 | 2937 | 52.3% |
| `other_unknown` | 296 | 1227 | 21.9% |
