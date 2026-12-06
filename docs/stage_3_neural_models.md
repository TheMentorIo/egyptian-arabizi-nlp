# Stage 3: Contextual Neural Seq2Seq Models (BiGRU+Attn & Pre-LN Transformer v3)

**Primary Modules:** [modeling/neural_data.py](../modeling/neural_data.py), [modeling/models/seq2seq_rnn.py](../modeling/models/seq2seq_rnn.py), [modeling/models/seq2seq_transformer.py](../modeling/models/seq2seq_transformer.py), [modeling/train_neural.py](../modeling/train_neural.py)  
**Saved Checkpoints:** `results/models/rnn_context_best.pt`, `results/models/transformer_context_best.pt`, `results/models/rnn_char_best.pt`  
**Verification:** [tests/test_neural_models.py](../tests/test_neural_models.py), [tests/test_repair_stage.py](../tests/test_repair_stage.py)

---

## 1. Strict `1:1` Curated Context Dataset (`neural_data_v3`)

[modeling/neural_data.py](../modeling/neural_data.py) extracts high-precision contextual training pairs from Tier-1 `sim >= 0.88` pairs using `align_sentence_indexed()`:
- **Strict `1:1` Isolation (`end_i - start_i == 1`, `" " not in fp/ap`):** Excludes `2:1` proclitic merges from word-level Seq2Seq data so models never learn duplicate prefixes like `و وربنا`.
- **Phonetic & `و` Contamination Guards:** Rejects leading-`و` mismatches (`not fp.startswith(("w", "o", "u", "v"))`) and rejects pairs whose `soft_skeleton` distance exceeds `max(1, max_len // 3)`.
- **Dataset Size (`results/models/neural_data_v3`):** **`140,000`** diverse training pairs + **`5,000`** isolated validation pairs (`vocab = 81`, `CharVocab`), built in `15.4s`.
- **Feature Formats:**
  - `F3` (`char`): isolated lowercase target token.
  - `F4` (`context`): `left_ctx <W> word </W> right_ctx` (`±8`-char neighboring word context via `build_context_window()`).

---

## 2. Model Architectures

### 2.1 Model 2: BiGRU Encoder-Decoder with Luong Attention ([seq2seq_rnn.py](../modeling/models/seq2seq_rnn.py))
- **Parameters (`rnn_context_best.pt` v3):** **985,905 parameters** (`emb_dim=64`, `hidden_dim=160`, `enc_layers=2` bidirectional GRU, linear `init_proj`, Luong bilinear attention `attn_proj`, 1-layer GRU decoder, `concat_proj`, `dropout=0.15`).
- `rnn_char_best.pt` (F3 baseline ablation): **434,738 parameters** (`hidden_dim=144`, `enc_layers=1` / v2).

### 2.2 Model 3: Pre-LN Compact Character Transformer ([seq2seq_transformer.py](../modeling/models/seq2seq_transformer.py))
- **Parameters (`transformer_context_best.pt` v3):** **1,015,121 parameters** (`d_model=128`, `nhead=4`, `num_enc_layers=3`, `num_dec_layers=3`, `dim_feedforward=256`, `dropout=0.10`, sinusoidal `PositionalEncoding`, `norm_first=True`).
- **Critical v1 → v2/v3 Stabilization Fixes:**
  1. `norm_first=True` Pre-LN encoder & decoder blocks + final `LayerNorm(d_model)` on both encoder memory and decoder output.
  2. Scaled embedding initialization `N(0, d_model ** -0.5)` so `emb * sqrt(d_model)` matches unit-scale sinusoidal positional encodings (fixing v1's initial loss spike `8.24 → 4.55` and `25.48% → 10.56%` CER).

---

## 3. Decoding Safety Guards & Teacher-Forced Scoring

Both `Seq2SeqRNN` and `Seq2SeqTransformer` share two key production capabilities:

1. **Autoregressive Loop & Length Guards in `decode_greedy()`:**
   - `_has_repeat_loop(ids)` halts generation for a sample immediately if the trailing `4`-gram repeats twice or the last `4` emitted tokens are identical, stopping runaway OOV repetitions (`الستريبسرينسرينس...`).
   - Optional `word_lens` (`NeuralSentenceTransliterator._target_word_len()` extracts `<W>...</W>` target word length) caps decoding proportionally per word at `min(max_len, max(8, 2 * wlen + 3))`.
2. **Teacher-Forced Candidate Rescoring (`score_candidates_batch`):**
   - Computes exact length-normalized log-likelihood $\frac{1}{|T|}\sum_t \log P(y_t \mid y_{<t}, x)$ for arbitrary `(context_window, candidate_arabic)` pairs so `HybridTransliterator` and `PostDecodeRepairer` can score Stage 2 lexicon alternatives using neural context.

---

## 4. Training Setup & Convergence History

- **Optimization:** `AdamW`, cosine LR schedule after **400-step linear warmup**, `label_smoothing=0.05`, gradient clipping (`1.0`), `batch_size=256`, `epochs=8`.
- **Crash-Resumable Checkpointing:** Saves periodic intra-epoch `step` snapshots (`every 150 steps`) and per-epoch `*_last.pt` / `*_best.pt` checkpoints via `--resume`.

### Epoch-by-Epoch Validation Convergence (`neural_data_v3`, `5,000` Val Contexts)

| Epoch | `rnn_context_v3` Loss | `rnn_context_v3` Val CER ↓ | `rnn_context_v3` Val EM ↑ | `transformer_context_v3` Loss | `transformer_context_v3` Val CER ↓ | `transformer_context_v3` Val EM ↑ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.5977 | 10.88% | 65.74% | 1.4470 | 12.48% | 61.78% |
| 2 | 0.7218 | 8.67% | 72.82% | 0.7429 | 9.62% | 70.26% |
| 3 | 0.6696 | 7.59% | 75.98% | 0.6902 | 8.46% | 73.74% |
| 4 | 0.6444 | 7.34% | 76.72% | 0.6569 | 7.76% | 75.88% |
| 5 | 0.6217 | 6.71% | 78.24% | 0.6313 | 6.96% | 77.66% |
| 6 | 0.5997 | 6.18% | 79.94% | 0.6096 | 6.55% | 79.08% |
| 7 | 0.5845 | 6.02% | 80.28% | 0.5938 | 6.05% | 80.80% |
| **8** | **0.5769** | **5.92%** | **80.46%** | **0.5843** | **5.96%** | **80.88%** |

*(Exact per-epoch metrics from [rnn_context_history.json](../results/models/rnn_context_history.json) and [transformer_context_history.json](../results/models/transformer_context_history.json).)*

### Standalone Sentence-Level Benchmark Progression (`v1 → v2 → v3`)

| Model | `v1 dev_10k` CER | `v2 dev_10k` CER | **`v3 dev_10k` CER / WER / EM** | **`v3 gold_500` WAcc / CAcc** | `ver_195` (`no_lat`) CER |
|---|---:|---:|---|---|---|
| `rnn_char` (F3) | 17.12% | 10.66% | 10.74% / 37.00% / 3.37% | 79.00% / 95.10% | 5.84% (4.38%) |
| `rnn_context` (F4) | 13.93% | 11.27% | **10.27% / 35.12% / 3.71%** | **81.70% / 95.75%** | **5.29%** (**3.84%**) |
| `transformer_context` (F4) | 25.48% | 12.10% | **10.56% / 35.30% / 3.69%** | 81.52% / 95.57% | 5.70% (4.31%) |

Reproducible sequential CPU training commands:
```sh
.venv/bin/python modeling/neural_data.py --output-dir results/models/neural_data_v3 --train-size 140000 --val-size 5000 --resume
.venv/bin/python modeling/train_neural.py --model rnn --features context --data-dir results/models/neural_data_v3 --run-name rnn_context --epochs 8 --batch-size 256 --lr 3e-3 --hidden-dim 160 --num-layers 2 --resume
.venv/bin/python modeling/train_neural.py --model transformer --features context --data-dir results/models/neural_data_v3 --run-name transformer_context --epochs 8 --batch-size 256 --lr 2.5e-3 --num-layers 3 --resume
```
