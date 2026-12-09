"""PyTorch Compact Character Transformer Encoder-Decoder (Model 3)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        self.register_buffer("pe", self.table(d_model, max_len, None))

    @staticmethod
    def table(d_model, max_len, device):
        pe = torch.zeros(max_len, d_model, device=device)
        position = torch.arange(0, max_len, dtype=torch.float, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float, device=device) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        table = self.pe
        if x.size(1) > table.size(1):
            table = self.table(x.size(2), x.size(1), x.device).to(table.dtype)
        return x + table[:, :x.size(1)]


class Seq2SeqTransformer(nn.Module):
    """Compact character/context Transformer encoder-decoder for CPU training & inference."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_enc_layers: int = 2,
        num_dec_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        pad_id: int = 0,
        max_len: int = 96,
        norm_first: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_enc_layers = num_enc_layers
        self.num_dec_layers = num_dec_layers
        self.dim_feedforward = dim_feedforward
        self.dropout_p = dropout
        self.pad_id = pad_id
        self.max_len = max_len
        self.norm_first = norm_first
        self.scale = math.sqrt(d_model)

        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.emb.weight, mean=0.0, std=d_model**-0.5)
        with torch.no_grad():
            self.emb.weight[pad_id].zero_()
        self.pos = PositionalEncoding(d_model, max_len=max_len)
        self.drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_enc_layers,
            norm=nn.LayerNorm(d_model) if norm_first else None,
            enable_nested_tensor=not norm_first,
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=norm_first,
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer,
            num_layers=num_dec_layers,
            norm=nn.LayerNorm(d_model) if norm_first else None,
        )
        self.out_proj = nn.Linear(d_model, vocab_size)

    def _causal_mask(self, size: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(size, size, device=device, dtype=torch.bool), diagonal=1)

    def encode(self, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_pad_mask = src_ids.eq(self.pad_id)
        src_emb = self.drop(self.pos(self.emb(src_ids) * self.scale))
        memory = self.encoder(src_emb, src_key_padding_mask=src_pad_mask)
        return memory, src_pad_mask

    def forward(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        tgt_inp_ids: torch.Tensor,
    ) -> torch.Tensor:
        del src_lens  # Transformer uses padding mask from src_ids directly
        memory, src_pad_mask = self.encode(src_ids)
        tgt_pad_mask = tgt_inp_ids.eq(self.pad_id)
        tgt_emb = self.drop(self.pos(self.emb(tgt_inp_ids) * self.scale))
        causal = self._causal_mask(tgt_inp_ids.size(1), tgt_inp_ids.device)
        dec_out = self.decoder(
            tgt_emb,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )
        return self.out_proj(dec_out)

    @staticmethod
    def _has_repeat_loop(seq: list[int]) -> bool:
        n = len(seq)
        for k in (2, 3, 4):
            if n >= 2 * k and seq[-k:] == seq[-2 * k : -k]:
                return True
        return False

    @torch.inference_mode()
    def decode_greedy(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 28,
        word_lens: list[int] | None = None,
    ) -> tuple[list[list[int]], list[float]]:
        del src_lens
        batch_size = src_ids.size(0)
        device = src_ids.device
        memory, src_pad_mask = self.encode(src_ids)

        tgt = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        seqs: list[list[int]] = [[] for _ in range(batch_size)]
        log_probs = torch.zeros(batch_size, dtype=torch.float, device=device)
        lengths = torch.zeros(batch_size, dtype=torch.float, device=device)

        for step_t in range(max_len):
            tgt_emb = self.pos(self.emb(tgt) * self.scale)
            causal = self._causal_mask(tgt.size(1), device)
            dec_out = self.decoder(
                tgt_emb, memory, tgt_mask=causal, memory_key_padding_mask=src_pad_mask
            )
            logits = self.out_proj(dec_out[:, -1, :])
            step_lp = F.log_softmax(logits, dim=-1)
            best_lp, next_tok = step_lp.max(dim=-1)
            active = ~finished
            log_probs[active] += best_lp[active]
            lengths[active] += 1.0
            tok_list = next_tok.tolist()
            for idx, tok in enumerate(tok_list):
                if not finished[idx]:
                    cap = max(6, int(1.8 * word_lens[idx]) + 2) if word_lens is not None else max_len
                    if tok == eos_id or step_t >= cap or self._has_repeat_loop(seqs[idx]):
                        finished[idx] = True
                        if tok != eos_id:
                            next_tok[idx] = eos_id
                    else:
                        seqs[idx].append(tok)
            if finished.all():
                break
            tgt = torch.cat([tgt, next_tok.unsqueeze(1)], dim=1)

        avg_lps = (log_probs / lengths.clamp(min=1.0)).tolist()
        return seqs, avg_lps

    @torch.inference_mode()
    def score_candidates(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        tgt_ids: torch.Tensor,
    ) -> list[float]:
        """Return length-normalized teacher-forced log-probabilities for target sequences."""
        tgt_inp = tgt_ids[:, :-1]
        tgt_out = tgt_ids[:, 1:]
        logits = self.forward(src_ids, src_lens, tgt_inp)
        log_probs = F.log_softmax(logits, dim=-1)
        tok_lp = log_probs.gather(-1, tgt_out.unsqueeze(-1)).squeeze(-1)
        mask = tgt_out.ne(self.pad_id)
        avg_lps = (tok_lp * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
        return avg_lps.tolist()
