"""Full-Sentence SentencePiece + Pre-LN Seq2Seq Transformer for Egyptian Arabizi."""
import math
import sys
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from modeling.protected_spans import (
    SENTINEL_PRIMARY,
    mask_protected_spans,
    restore_protected_spans,
)

MAX_SPAN_SLOTS = 16
SPAN_SYMBOLS = [f"⟦{i}⟧" for i in range(MAX_SPAN_SLOTS)]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3


def train_sentencepiece_tokenizer(
    corpus_path: Path,
    model_prefix: Path,
    vocab_size: int = 8192,
) -> Path:
    """Train a SentencePiece Unigram tokenizer with protected-span user symbols."""
    model_prefix = Path(model_prefix)
    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        vocab_size=int(vocab_size),
        model_type="unigram",
        character_coverage=0.9999,
        byte_fallback=True,
        pad_id=PAD_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        unk_id=UNK_ID,
        user_defined_symbols=SPAN_SYMBOLS,
        split_digits=False,
        hard_vocab_limit=False,
        shuffle_input_sentence=True,
    )
    return Path(f"{model_prefix}.model")


class SinusoidalPositionalEncoding(nn.Module):
    """Analytic sinusoidal positional encoding supporting arbitrary sequence lengths."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("pe", self._build_table(d_model, max_len, None), persistent=False)

    @staticmethod
    def _build_table(d_model: int, length: int, device: torch.device | None) -> torch.Tensor:
        pe = torch.zeros(length, d_model, device=device, dtype=torch.float)
        position = torch.arange(0, length, dtype=torch.float, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float, device=device)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].size(1)])
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        table = self.pe
        if seq_len > table.size(1):
            table = self._build_table(self.d_model, seq_len, x.device)
            self.pe = table
        return x + table[:, :seq_len].to(dtype=x.dtype, device=x.device)


class SentenceSeq2SeqTransformer(nn.Module):
    """Pre-LN Transformer Encoder-Decoder with weight-tied SentencePiece embeddings."""

    def __init__(
        self,
        vocab_size: int = 8192,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        pad_id: int = PAD_ID,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout_p = dropout
        self.pad_id = pad_id
        self.scale = math.sqrt(d_model)

        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.embed.weight, mean=0.0, std=d_model**-0.5)
        with torch.no_grad():
            self.embed.weight[pad_id].zero_()

        self.pos = SinusoidalPositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer,
            num_layers=num_decoder_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    @staticmethod
    def _causal_mask(size: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(size, size, device=device, dtype=torch.bool), diagonal=1)

    @staticmethod
    def _has_repeat_loop(seq: list[int]) -> bool:
        n = len(seq)
        for k in (2, 3, 4):
            if n >= 2 * k and seq[-k:] == seq[-2 * k : -k]:
                return True
        if n >= 6 and len(set(seq[-6:])) == 1:
            return True
        return False

    def encode(
        self,
        src_ids: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if src_key_padding_mask is None:
            src_key_padding_mask = src_ids.eq(self.pad_id)
        src_emb = self.drop(self.pos(self.embed(src_ids) * self.scale))
        return self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_in_ids: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if src_key_padding_mask is None:
            src_key_padding_mask = src_ids.eq(self.pad_id)
        if tgt_key_padding_mask is None:
            tgt_key_padding_mask = tgt_in_ids.eq(self.pad_id)
        memory = self.encode(src_ids, src_key_padding_mask=src_key_padding_mask)
        tgt_emb = self.drop(self.pos(self.embed(tgt_in_ids) * self.scale))
        causal = self._causal_mask(tgt_in_ids.size(1), tgt_in_ids.device)
        dec_out = self.decoder(
            tgt_emb,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.lm_head(dec_out)

    def config_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_encoder_layers": self.num_encoder_layers,
            "num_decoder_layers": self.num_decoder_layers,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout_p,
            "pad_id": self.pad_id,
        }

    @torch.inference_mode()
    def decode_greedy(
        self,
        src_ids: torch.Tensor,
        max_new_tokens: int = 256,
        bos_id: int = BOS_ID,
        eos_id: int = EOS_ID,
    ) -> list[list[int]]:
        batch_size = src_ids.size(0)
        device = src_ids.device
        src_pad_mask = src_ids.eq(self.pad_id)
        memory = self.encode(src_ids, src_key_padding_mask=src_pad_mask)

        tgt = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        seqs: list[list[int]] = [[] for _ in range(batch_size)]

        for step_t in range(max_new_tokens):
            tgt_emb = self.pos(self.embed(tgt) * self.scale)
            causal = self._causal_mask(tgt.size(1), device)
            dec_out = self.decoder(
                tgt_emb, memory, tgt_mask=causal, memory_key_padding_mask=src_pad_mask
            )
            logits = self.lm_head(dec_out[:, -1, :])
            logits[:, self.pad_id] = -1e9
            next_tok = logits.argmax(dim=-1)
            tok_list = next_tok.tolist()
            for idx, tok in enumerate(tok_list):
                if finished[idx]:
                    next_tok[idx] = eos_id
                    continue
                if tok == eos_id or step_t >= max_new_tokens - 1:
                    finished[idx] = True
                    next_tok[idx] = eos_id
                else:
                    candidate = seqs[idx] + [tok]
                    if self._has_repeat_loop(candidate):
                        finished[idx] = True
                        next_tok[idx] = eos_id
                    else:
                        seqs[idx].append(tok)
            if finished.all():
                break
            tgt = torch.cat([tgt, next_tok.unsqueeze(1)], dim=1)
        return seqs

    @torch.inference_mode()
    def decode_beam(
        self,
        src_ids: torch.Tensor,
        beam_size: int = 4,
        length_penalty: float = 0.6,
        max_new_tokens: int = 256,
        bos_id: int = BOS_ID,
        eos_id: int = EOS_ID,
    ) -> list[list[int]]:
        if beam_size <= 1:
            return self.decode_greedy(src_ids, max_new_tokens=max_new_tokens, bos_id=bos_id, eos_id=eos_id)

        batch_size = src_ids.size(0)
        device = src_ids.device
        src_pad_mask = src_ids.eq(self.pad_id)
        memory = self.encode(src_ids, src_key_padding_mask=src_pad_mask)

        results: list[list[int]] = []
        for b in range(batch_size):
            mem_b = memory[b : b + 1].expand(beam_size, -1, -1)
            mask_b = src_pad_mask[b : b + 1].expand(beam_size, -1)

            beams: list[tuple[list[int], float, bool]] = [([bos_id], 0.0, False)]
            for step_t in range(max_new_tokens):
                active_indices = [i for i, (_, _, done) in enumerate(beams) if not done]
                if not active_indices:
                    break

                cur_seqs = [beams[i][0] for i in active_indices]
                seq_len = len(cur_seqs[0])
                tgt = torch.tensor(cur_seqs, dtype=torch.long, device=device)
                n_act = tgt.size(0)
                tgt_emb = self.pos(self.embed(tgt) * self.scale)
                causal = self._causal_mask(seq_len, device)
                dec_out = self.decoder(
                    tgt_emb,
                    mem_b[:n_act],
                    tgt_mask=causal,
                    memory_key_padding_mask=mask_b[:n_act],
                )
                step_lp = F.log_softmax(self.lm_head(dec_out[:, -1, :]), dim=-1)
                step_lp[:, self.pad_id] = -1e9
                if step_t == 0:
                    step_lp[:, eos_id] = -1e9  # prevent empty output at step 0 if better token exists

                topk_lp, topk_ids = torch.topk(step_lp, k=min(beam_size * 2, step_lp.size(-1)), dim=-1)

                candidates: list[tuple[list[int], float, bool]] = [
                    b_item for b_item in beams if b_item[2]
                ]
                for row_idx, b_idx in enumerate(active_indices):
                    prefix, score, _ = beams[b_idx]
                    for rank in range(topk_ids.size(1)):
                        tok = int(topk_ids[row_idx, rank].item())
                        lp = float(topk_lp[row_idx, rank].item())
                        if tok == eos_id:
                            candidates.append((prefix, score + lp, True))
                        else:
                            cand_body = prefix[1:] + [tok]
                            if self._has_repeat_loop(cand_body):
                                continue
                            candidates.append((prefix + [tok], score + lp, False))

                if not candidates:
                    break
                candidates.sort(
                    key=lambda item: item[1] / (((5.0 + max(1, len(item[0]) - 1)) / 6.0) ** length_penalty),
                    reverse=True,
                )
                beams = candidates[:beam_size]
                if all(item[2] for item in beams):
                    break

            best_seq = beams[0][0][1:] if beams else []
            results.append(best_seq)
        return results


class SentenceTransformerTransliterator:
    """High-level inference wrapper with shared protected-span mask/restore."""

    def __init__(
        self,
        model: SentenceSeq2SeqTransformer,
        sp: spm.SentencePieceProcessor,
        device: torch.device,
        max_new_tokens: int = 256,
    ):
        self.model = model
        self.sp = sp
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.use_protected_spans = True

    @classmethod
    def load(
        cls,
        ckpt_path: Path = PROJECT / "results/models/sentence_transformer_best.pt",
        spm_path: Path = PROJECT / "results/models/spm_franco_ar.model",
        device: str | torch.device | None = None,
        quantize_cpu: bool = False,
    ) -> "SentenceTransformerTransliterator":
        if device is None:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)

        if not Path(spm_path).exists():
            raise FileNotFoundError(f"SentencePiece model not found: {spm_path}")
        if not Path(ckpt_path).exists():
            raise FileNotFoundError(f"Sentence Transformer checkpoint not found: {ckpt_path}")

        sp = spm.SentencePieceProcessor(model_file=str(spm_path))
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        model = SentenceSeq2SeqTransformer(
            vocab_size=int(cfg.get("vocab_size", sp.get_piece_size())),
            d_model=int(cfg.get("d_model", 512)),
            nhead=int(cfg.get("nhead", 8)),
            num_encoder_layers=int(cfg.get("num_encoder_layers", 6)),
            num_decoder_layers=int(cfg.get("num_decoder_layers", 6)),
            dim_feedforward=int(cfg.get("dim_feedforward", 2048)),
            dropout=float(cfg.get("dropout", 0.1)),
            pad_id=int(cfg.get("pad_id", PAD_ID)),
        )
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        if quantize_cpu and dev.type == "cpu":
            model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        else:
            model = model.to(dev)
        return cls(model=model, sp=sp, device=dev)

    def _encode_sentence(self, text: str) -> list[int]:
        return [BOS_ID] + self.sp.encode(text, out_type=int) + [EOS_ID]

    def _decode_ids(self, ids: list[int]) -> str:
        clean = [i for i in ids if i not in (PAD_ID, BOS_ID, EOS_ID)]
        return self.sp.decode(clean)

    def predict(self, sentence: str, beam_size: int = 4) -> str:
        return self.predict_batch([sentence], batch_size=1, beam_size=beam_size)[0]

    @torch.inference_mode()
    def predict_batch(
        self,
        sentences: list[str],
        batch_size: int = 32,
        beam_size: int = 4,
    ) -> list[str]:
        if not sentences:
            return []

        masked_inputs: list[str] = []
        span_meta: list[tuple[list, tuple[str, str]] | None] = []
        for s in sentences:
            if not s or not s.strip():
                masked_inputs.append("")
                span_meta.append(None)
                continue
            masked, spans, delim = mask_protected_spans(s)
            if spans and len(spans) <= MAX_SPAN_SLOTS and delim == SENTINEL_PRIMARY:
                masked_inputs.append(masked)
                span_meta.append((spans, delim))
            else:
                masked_inputs.append(s)
                span_meta.append(None)

        outputs = list(sentences)
        non_empty = [i for i, txt in enumerate(masked_inputs) if txt]

        # Sort by encoded token length for minimal padding, then unsort back
        encoded_items = [(i, self._encode_sentence(masked_inputs[i])) for i in non_empty]
        encoded_items.sort(key=lambda item: len(item[1]))

        for start in range(0, len(encoded_items), batch_size):
            batch = encoded_items[start : start + batch_size]
            max_len = max(len(ids) for _, ids in batch)
            src_tensor = torch.full((len(batch), max_len), PAD_ID, dtype=torch.long, device=self.device)
            for b_idx, (_, ids) in enumerate(batch):
                src_tensor[b_idx, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)

            cap = min(self.max_new_tokens, max(32, int(max_len * 1.8) + 16))
            pred_seqs = self.model.decode_beam(
                src_tensor, beam_size=beam_size, max_new_tokens=cap
            )
            for (orig_idx, _), pred_ids in zip(batch, pred_seqs):
                raw_out = self._decode_ids(pred_ids)
                meta = span_meta[orig_idx]
                if meta is not None:
                    restored, _ = restore_protected_spans(raw_out, meta[0], meta[1])
                    outputs[orig_idx] = restored
                else:
                    outputs[orig_idx] = raw_out

        return outputs
