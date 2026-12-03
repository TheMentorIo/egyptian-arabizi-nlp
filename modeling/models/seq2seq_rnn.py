"""PyTorch BiGRU Encoder-Decoder with Luong Attention (Model 2)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Seq2SeqRNN(nn.Module):
    """Bidirectional GRU encoder + Luong-attention GRU decoder for transliteration."""

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 64,
        hidden_dim: int = 160,
        enc_layers: int = 2,
        dropout: float = 0.15,
        pad_id: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.enc_layers = enc_layers
        self.dropout_p = dropout
        self.pad_id = pad_id

        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.GRU(
            emb_dim,
            hidden_dim,
            num_layers=enc_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if enc_layers > 1 else 0.0,
        )
        self.init_proj = nn.Linear(2 * hidden_dim, hidden_dim)
        self.attn_proj = nn.Linear(2 * hidden_dim, hidden_dim, bias=False)
        self.decoder = nn.GRU(emb_dim, hidden_dim, num_layers=1, batch_first=True)
        self.concat_proj = nn.Linear(3 * hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, vocab_size)

    def encode(self, src_ids: torch.Tensor, src_lens: torch.Tensor):
        embedded = self.drop(self.emb(src_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, h_n = self.encoder(packed)
        enc_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=src_ids.size(1)
        )
        # Concatenate last layer's forward and backward hidden states
        fwd_last = h_n[-2]
        bwd_last = h_n[-1]
        dec_init = torch.tanh(self.init_proj(torch.cat([fwd_last, bwd_last], dim=-1))).unsqueeze(0)
        attn_keys = self.attn_proj(enc_out)  # [B, S, H]
        src_pad_mask = src_ids.eq(self.pad_id)  # [B, S]
        return enc_out, attn_keys, dec_init, src_pad_mask

    def decode_step(
        self,
        inp_ids: torch.Tensor,
        dec_hidden: torch.Tensor,
        enc_out: torch.Tensor,
        attn_keys: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ):
        emb = self.drop(self.emb(inp_ids)).unsqueeze(1)  # [B, 1, E]
        dec_out, next_hidden = self.decoder(emb, dec_hidden)  # [B, 1, H]
        scores = torch.bmm(dec_out, attn_keys.transpose(1, 2))  # [B, 1, S]
        scores = scores.masked_fill(src_pad_mask.unsqueeze(1), -1e9)
        attn_w = F.softmax(scores, dim=-1)
        context = torch.bmm(attn_w, enc_out)  # [B, 1, 2H]
        combined = torch.tanh(
            self.concat_proj(torch.cat([dec_out, context], dim=-1))
        ).squeeze(1)
        logits = self.out_proj(self.drop(combined))
        return logits, next_hidden

    def forward(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        tgt_inp_ids: torch.Tensor,
    ) -> torch.Tensor:
        enc_out, attn_keys, dec_hidden, src_pad_mask = self.encode(src_ids, src_lens)
        emb = self.drop(self.emb(tgt_inp_ids))  # [B, T, E]
        dec_out, _ = self.decoder(emb, dec_hidden)  # [B, T, H]
        scores = torch.bmm(dec_out, attn_keys.transpose(1, 2))  # [B, T, S]
        scores = scores.masked_fill(src_pad_mask.unsqueeze(1), -1e9)
        attn_w = F.softmax(scores, dim=-1)
        context = torch.bmm(attn_w, enc_out)  # [B, T, 2H]
        combined = torch.tanh(self.concat_proj(torch.cat([dec_out, context], dim=-1)))
        return self.out_proj(self.drop(combined))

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
        batch_size = src_ids.size(0)
        enc_out, attn_keys, dec_hidden, src_pad_mask = self.encode(src_ids, src_lens)
        cur_tok = torch.full((batch_size,), bos_id, dtype=torch.long, device=src_ids.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=src_ids.device)
        seqs: list[list[int]] = [[] for _ in range(batch_size)]
        log_probs = torch.zeros(batch_size, dtype=torch.float, device=src_ids.device)
        lengths = torch.zeros(batch_size, dtype=torch.float, device=src_ids.device)

        for step_t in range(max_len):
            logits, dec_hidden = self.decode_step(
                cur_tok, dec_hidden, enc_out, attn_keys, src_pad_mask
            )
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
            cur_tok = next_tok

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
