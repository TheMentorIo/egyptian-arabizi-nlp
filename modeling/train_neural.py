"""Crash-safe resumable local CPU trainer and batched predictor for PyTorch models."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.phonetics import LATIN_RE
from modeling.features import CharVocab, build_context_window, tokenize_with_spans
from modeling.metrics import edit_distance
from modeling.models.seq2seq_rnn import Seq2SeqRNN
from modeling.models.seq2seq_transformer import Seq2SeqTransformer

torch.set_num_threads(4)


class TranslitDataset(Dataset):
    def __init__(self, samples: list[tuple[list[int], list[int], str]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def load_samples(
    tsv_path: Path,
    features: str,
    vocab: CharVocab,
    limit: int | None = None,
) -> list[tuple[list[int], list[int], str]]:
    samples: list[tuple[list[int], list[int], str]] = []
    with tsv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            src_str = row["franco"] if features == "char" else row["context"]
            src_ids = vocab.encode_text(src_str, add_bos=False, add_eos=True)
            tgt_ids = vocab.encode_text(row["arabic"], add_bos=True, add_eos=True)
            samples.append((src_ids, tgt_ids, row["arabic"]))
            if limit is not None and len(samples) >= limit:
                break
    return samples


def _collate(batch, pad_id: int = 0):
    src_lens = torch.tensor([len(x[0]) for x in batch], dtype=torch.long)
    max_s = int(src_lens.max().item())
    max_t = max(len(x[1]) for x in batch)
    bsz = len(batch)

    src_pad = torch.full((bsz, max_s), pad_id, dtype=torch.long)
    tgt_pad = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    refs = []
    for i, (s, t, ref) in enumerate(batch):
        src_pad[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_pad[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        refs.append(ref)
    return src_pad, src_lens, tgt_pad[:, :-1], tgt_pad[:, 1:], refs


def build_model(config: dict, vocab_size: int, pad_id: int = 0) -> nn.Module:
    if config["model"] == "rnn":
        return Seq2SeqRNN(
            vocab_size=vocab_size,
            emb_dim=config.get("emb_dim", 64),
            hidden_dim=config.get("hidden_dim", 160),
            enc_layers=config.get("enc_layers", 2),
            dropout=config.get("dropout", 0.15),
            pad_id=pad_id,
        )
    if config["model"] == "transformer":
        return Seq2SeqTransformer(
            vocab_size=vocab_size,
            d_model=config.get("d_model", 128),
            nhead=config.get("nhead", 4),
            num_enc_layers=config.get("num_enc_layers", 2),
            num_dec_layers=config.get("num_dec_layers", 2),
            dim_feedforward=config.get("dim_feedforward", 256),
            dropout=config.get("dropout", 0.1),
            pad_id=pad_id,
        )
    raise ValueError(f"Unknown model type: {config['model']}")


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.inference_mode()
def evaluate_word_cer(
    model: nn.Module,
    val_loader: DataLoader,
    vocab: CharVocab,
) -> tuple[float, float]:
    model.eval()
    total_chars = 0
    total_errs = 0
    exact = 0
    total = 0
    for src_pad, src_lens, _, _, refs in val_loader:
        seqs, _ = model.decode_greedy(src_pad, src_lens, vocab.bos_id, vocab.eos_id, max_len=28)
        for seq, ref in zip(seqs, refs):
            hyp = vocab.decode_ids(seq)
            total_errs += edit_distance(ref, hyp)
            total_chars += max(1, len(ref))
            exact += int(hyp == ref)
            total += 1
    return total_errs / max(1, total_chars), exact / max(1, total)


def train_neural(
    model_type: str,
    features: str,
    data_dir: Path = PROJECT / "results/models/neural_data",
    output_dir: Path = PROJECT / "results/models",
    run_name: str | None = None,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 2e-3,
    resume: bool = True,
    quick: bool = False,
) -> Path:
    run_id = run_name or f"{model_type}_{features}"
    last_ckpt = output_dir / f"{run_id}_last.pt"
    best_ckpt = output_dir / f"{run_id}_best.pt"

    vocab_data = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab = CharVocab.from_state_dict(vocab_data["itos"])

    train_limit = 4000 if quick else None
    val_limit = 500 if quick else None
    train_samples = load_samples(data_dir / "train_neural.tsv", features, vocab, limit=train_limit)
    val_samples = load_samples(data_dir / "val_neural.tsv", features, vocab, limit=val_limit)

    train_ds = TranslitDataset(train_samples)
    val_ds = TranslitDataset(val_samples)
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: _collate(b, vocab.pad_id),
    )

    config = {
        "model": model_type,
        "features": features,
        "emb_dim": 64,
        "hidden_dim": 128,
        "enc_layers": 1,
        "d_model": 128,
        "nhead": 4,
        "num_enc_layers": 2,
        "num_dec_layers": 2,
        "dim_feedforward": 256,
        "dropout": 0.15 if model_type == "rnn" else 0.10,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
    }

    model = build_model(config, len(vocab), pad_id=vocab.pad_id)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = max(1, (len(train_ds) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * steps_per_epoch), eta_min=1e-4
    )
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, label_smoothing=0.05)

    start_epoch = 0
    resume_step = 0
    best_val_cer = 1e9
    history: list[dict] = []

    if resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"]
        resume_step = ckpt.get("step_in_epoch", 0)
        best_val_cer = ckpt.get("best_val_cer", 1e9)
        history = ckpt.get("history", [])
        print(
            f"Resumed {run_id} from epoch={start_epoch} step={resume_step} best_val_cer={best_val_cer*100:.2f}%",
            flush=True,
        )
        if start_epoch >= epochs and resume_step == 0:
            print(f"{run_id} already completed {epochs} epochs; skipping training.", flush=True)
            return best_ckpt if best_ckpt.exists() else last_ckpt

    print(
        f"Training {run_id} ({n_params:,} params) | train={len(train_ds):,} val={len(val_ds):,} "
        f"| epochs={epochs} batch={batch_size} lr={lr}",
        flush=True,
    )

    for epoch in range(start_epoch, epochs):
        t_ep = time.monotonic()
        gen = torch.Generator().manual_seed(261128 + epoch)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            generator=gen,
            collate_fn=lambda b: _collate(b, vocab.pad_id),
        )
        model.train()
        running_loss = 0.0
        n_batches = 0

        for step_idx, (src_pad, src_lens, tgt_inp, tgt_out, _) in enumerate(train_loader):
            if epoch == start_epoch and step_idx < resume_step:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model(src_pad, src_lens, tgt_inp)
            loss = criterion(logits.reshape(-1, len(vocab)), tgt_out.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            n_batches += 1

            if (step_idx + 1) % 150 == 0:
                print(
                    f"  [{run_id}] ep {epoch+1}/{epochs} step {step_idx+1}/{steps_per_epoch} "
                    f"loss={running_loss/n_batches:.4f} ({time.monotonic()-t_ep:.1f}s)",
                    flush=True,
                )
                _atomic_torch_save(
                    {
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "epoch": epoch,
                        "step_in_epoch": step_idx + 1,
                        "best_val_cer": best_val_cer,
                        "history": history,
                        "config": config,
                        "vocab": vocab.state_dict(),
                    },
                    last_ckpt,
                )

        resume_step = 0
        val_cer, val_em = evaluate_word_cer(model, val_loader, vocab)
        ep_sec = round(time.monotonic() - t_ep, 1)
        avg_loss = round(running_loss / max(1, n_batches), 4)
        ep_info = {
            "epoch": epoch + 1,
            "train_loss": avg_loss,
            "val_word_cer": round(val_cer, 6),
            "val_word_em": round(val_em, 6),
            "seconds": ep_sec,
        }
        history.append(ep_info)
        print(
            f"[{run_id}] epoch {epoch+1}/{epochs} done in {ep_sec}s | "
            f"loss={avg_loss:.4f} | val_word_CER={val_cer*100:.2f}% | val_word_EM={val_em*100:.2f}%",
            flush=True,
        )

        payload = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch + 1,
            "step_in_epoch": 0,
            "best_val_cer": min(best_val_cer, val_cer),
            "history": history,
            "config": config,
            "vocab": vocab.state_dict(),
        }
        if val_cer < best_val_cer:
            best_val_cer = val_cer
            _atomic_torch_save(payload, best_ckpt)
            print(f"  -> New best saved: {best_ckpt} (val_word_CER={best_val_cer*100:.2f}%)", flush=True)
        _atomic_torch_save(payload, last_ckpt)

    hist_path = output_dir / f"{run_id}_history.json"
    hist_path.write_text(
        json.dumps({"run_id": run_id, "params": n_params, "best_val_cer": best_val_cer, "history": history}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return best_ckpt


class NeuralSentenceTransliterator:
    """Batched sentence-level wrapper around trained Seq2SeqRNN / Seq2SeqTransformer."""

    def __init__(self, model: nn.Module, vocab: CharVocab, features: str):
        self.model = model
        self.model.eval()
        self.vocab = vocab
        self.features = features
        self._cache: dict[str, str] = {}

    @classmethod
    def from_checkpoint(cls, ckpt_path: Path) -> "NeuralSentenceTransliterator":
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        vocab = CharVocab.from_state_dict(ckpt["vocab"])
        config = ckpt["config"]
        model = build_model(config, len(vocab), pad_id=vocab.pad_id)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return cls(model, vocab, config["features"])

    @staticmethod
    def _map_punct(tok: str, prev_tok: str | None, next_tok: str | None, sep_prev: str, sep_next: str) -> str:
        if tok == ",":
            prev_digit = bool(prev_tok and prev_tok[-1:].isdigit() and sep_prev == "")
            next_digit = bool(next_tok and next_tok[:1].isdigit() and sep_next == "")
            return "," if (prev_digit or next_digit) else "،"
        return {"?": "؟", ";": "؛"}.get(tok, tok)

    @torch.inference_mode()
    def predict_batch_inputs(self, inputs: list[str], batch_size: int = 256) -> dict[str, str]:
        """Predict unique encoded model input strings (word or context window) in batches."""
        missing = [inp for inp in dict.fromkeys(inputs) if inp not in self._cache]
        if missing:
            encoded = [
                (inp, self.vocab.encode_text(inp, add_bos=False, add_eos=True))
                for inp in missing
            ]
            encoded.sort(key=lambda x: len(x[1]))
            for start in range(0, len(encoded), batch_size):
                chunk = encoded[start : start + batch_size]
                src_lens = torch.tensor([len(x[1]) for x in chunk], dtype=torch.long)
                max_s = int(src_lens.max().item())
                src_pad = torch.full((len(chunk), max_s), self.vocab.pad_id, dtype=torch.long)
                for row_i, (_, ids) in enumerate(chunk):
                    src_pad[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                seqs, _ = self.model.decode_greedy(
                    src_pad, src_lens, self.vocab.bos_id, self.vocab.eos_id, max_len=28
                )
                for (inp, _), seq in zip(chunk, seqs):
                    pred = self.vocab.decode_ids(seq)
                    if len(self._cache) < 300000:
                        self._cache[inp] = pred
        return {inp: self._cache.get(inp, inp) for inp in inputs}

    def predict_batch(self, sentences: list[str], batch_size: int = 256) -> list[str]:
        parsed = []
        needed_inputs: list[str] = []

        for sent in sentences:
            spans = tokenize_with_spans(sent)
            words = [tok.casefold() for _, _, tok, is_w in spans if is_w]
            word_idx_map = {}
            w_pos = 0
            token_keys: dict[int, tuple[str, str]] = {}
            for sp_i, (_, _, tok, is_w) in enumerate(spans):
                if is_w:
                    word_idx_map[sp_i] = w_pos
                    w_cf = tok.casefold()
                    if LATIN_RE.search(w_cf):
                        inp_key = (
                            w_cf
                            if self.features == "char"
                            else build_context_window(words, w_pos, left_chars=8, right_chars=8)
                        )
                        token_keys[sp_i] = (inp_key, tok)
                        needed_inputs.append(inp_key)
                    w_pos += 1
            parsed.append((sent, spans, token_keys))

        preds_map = self.predict_batch_inputs(needed_inputs, batch_size=batch_size)
        outputs: list[str] = []

        for sent, spans, token_keys in parsed:
            parts: list[str] = []
            end_char = 0
            n = len(spans)
            for sp_i, (s, e, tok, is_w) in enumerate(spans):
                parts.append(sent[end_char:s])
                if is_w:
                    if sp_i in token_keys:
                        inp_key, orig_tok = token_keys[sp_i]
                        out_w = preds_map.get(inp_key, "") or orig_tok
                        parts.append(out_w)
                    else:
                        parts.append(tok)
                else:
                    prev_tok = spans[sp_i - 1][2] if sp_i > 0 else None
                    next_tok = spans[sp_i + 1][2] if sp_i + 1 < n else None
                    sep_prev = sent[spans[sp_i - 1][1] : s] if sp_i > 0 else ""
                    sep_next = sent[e : spans[sp_i + 1][0]] if sp_i + 1 < n else ""
                    parts.append(self._map_punct(tok, prev_tok, next_tok, sep_prev, sep_next))
                end_char = e
            parts.append(sent[end_char:])
            text_out = "".join(parts)
            # Clean standalone Arabic definite article spacing ("ال مغربي" -> "المغربي")
            text_out = _clean_arabic_spacing(text_out)
            outputs.append(text_out)
        return outputs

    def predict(self, sentence: str) -> str:
        return self.predict_batch([sentence])[0]


def _clean_arabic_spacing(text: str) -> str:
    import re

    text = re.sub(r"(?<=[\u0621-\u064A])'", "", text)
    text = re.sub(r"(^|\s)([وفبك]?)ال\s+(?=ال[\u0621-\u064A])", r"\1\2", text)
    text = re.sub(r"(^|\s)([وفبك]?ال)\s+(?=[\u0621-\u064A])", r"\1\2", text)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("rnn", "transformer"), required=True)
    parser.add_argument("--features", choices=("char", "context"), required=True)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    train_neural(
        model_type=args.model,
        features=args.features,
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        resume=args.resume,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
