"""Resumable GPU/CPU trainer for the Full-Sentence Seq2Seq Transformer."""
import argparse
import gzip
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from iterative.manifests import MANIFEST_DIR
from iterative.scorer import score_predictions
from modeling.metrics import evaluate_predictions
from modeling.models.sentence_transformer import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    SentenceSeq2SeqTransformer,
    SentenceTransformerTransliterator,
    train_sentencepiece_tokenizer,
)


def _atomic_torch_save(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _iter_tsv_pairs(path: Path):
    """Yield (id_or_idx, franco, egyptian) from 2-col or multi-col TSV(.gz)."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        col_map = None
        row_idx = 0
        for line_no, raw in enumerate(fh):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            cols = line.split("\t")
            lower = [c.strip().lower() for c in cols]
            if line_no == 0 and "franco" in lower and "egyptian" in lower:
                col_map = {name: idx for idx, name in enumerate(lower)}
                continue
            if col_map is not None:
                f = cols[col_map["franco"]]
                e = cols[col_map["egyptian"]]
                rid = cols[col_map["id"]] if "id" in col_map and col_map["id"] < len(cols) else str(row_idx)
            elif len(cols) >= 3:
                rid, f, e = cols[0], cols[1], cols[2]
            elif len(cols) == 2:
                rid, f, e = str(row_idx), cols[0], cols[1]
            else:
                continue
            if f and e:
                yield rid, f, e
                row_idx += 1


def _load_validation_rows(val_tsv: Path, limit: int = 0) -> list[dict]:
    rows = []
    for rid, franco, egyptian in _iter_tsv_pairs(val_tsv):
        rows.append({"ID": rid, "Franco": franco, "Egyptian": egyptian})
        if limit > 0 and len(rows) >= limit:
            break
    return rows


def _ensure_tokenizer(
    out_dir: Path,
    spm_corpus: Path,
    train_tsv: Path,
    vocab_size: int,
) -> tuple[Path, spm.SentencePieceProcessor]:
    model_prefix = out_dir / "spm_franco_ar"
    model_path = out_dir / "spm_franco_ar.model"
    if not model_path.exists():
        corpus_to_use = spm_corpus
        temp_corpus = None
        if not corpus_to_use.exists():
            temp_corpus = out_dir / "_tmp_spm_corpus.txt"
            with temp_corpus.open("w", encoding="utf-8") as cfh:
                for idx, (_, franco, arabic) in enumerate(_iter_tsv_pairs(train_tsv)):
                    cfh.write(franco + "\n" + arabic + "\n")
                    if idx >= 200000:
                        break
            corpus_to_use = temp_corpus
        print(f"Training SentencePiece tokenizer (vocab_size={vocab_size}) from {corpus_to_use} ...")
        train_sentencepiece_tokenizer(corpus_to_use, model_prefix, vocab_size=vocab_size)
        if temp_corpus is not None and temp_corpus.exists():
            temp_corpus.unlink()
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    return model_path, sp


def _tokenize_and_bucket_batches(
    train_tsv: Path,
    sp: spm.SentencePieceProcessor,
    batch_tokens: int,
    seed: int,
    epoch: int,
    super_chunk_size: int = 64000,
    max_seq_tokens: int = 256,
):
    """Stream TSV in shuffled length-bucketed super-chunks to minimize padding waste."""
    rng = random.Random(seed + epoch * 7919)

    def _emit_chunk(pairs: list[tuple[str, str]]):
        rng.shuffle(pairs)
        encoded: list[tuple[list[int], list[int]]] = []
        for franco, arabic in pairs:
            src = [BOS_ID] + sp.encode(franco, out_type=int)[: max_seq_tokens - 2] + [EOS_ID]
            tgt = [BOS_ID] + sp.encode(arabic, out_type=int)[: max_seq_tokens - 2] + [EOS_ID]
            encoded.append((src, tgt))

        batches: list[list[tuple[list[int], list[int]]]] = []
        win = 4096
        for start in range(0, len(encoded), win):
            sub = encoded[start : start + win]
            sub.sort(key=lambda pair: (max(len(pair[0]), len(pair[1])), len(pair[0])))
            cur_batch: list[tuple[list[int], list[int]]] = []
            cur_max_len = 0
            for pair in sub:
                p_len = max(len(pair[0]), len(pair[1]))
                cand_max = max(cur_max_len, p_len)
                if cur_batch and cand_max * (len(cur_batch) + 1) > batch_tokens:
                    batches.append(cur_batch)
                    cur_batch = [pair]
                    cur_max_len = p_len
                else:
                    cur_batch.append(pair)
                    cur_max_len = cand_max
            if cur_batch:
                batches.append(cur_batch)
        rng.shuffle(batches)
        return batches

    buf: list[tuple[str, str]] = []
    for _, franco, arabic in _iter_tsv_pairs(train_tsv):
        buf.append((franco, arabic))
        if len(buf) >= super_chunk_size:
            for batch in _emit_chunk(buf):
                yield batch
            buf = []
    if buf:
        for batch in _emit_chunk(buf):
            yield batch


def _collate_batch(
    batch: list[tuple[list[int], list[int]]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(batch)
    src_max = max(len(src) for src, _ in batch)
    tgt_max = max(len(tgt) - 1 for _, tgt in batch)
    src_t = torch.full((bsz, src_max), PAD_ID, dtype=torch.long)
    tgt_in_t = torch.full((bsz, tgt_max), PAD_ID, dtype=torch.long)
    tgt_out_t = torch.full((bsz, tgt_max), PAD_ID, dtype=torch.long)
    for i, (src, tgt) in enumerate(batch):
        src_t[i, : len(src)] = torch.tensor(src, dtype=torch.long)
        tgt_in_t[i, : len(tgt) - 1] = torch.tensor(tgt[:-1], dtype=torch.long)
        tgt_out_t[i, : len(tgt) - 1] = torch.tensor(tgt[1:], dtype=torch.long)
    return src_t.to(device), tgt_in_t.to(device), tgt_out_t.to(device)


def _estimate_steps_per_epoch(
    train_tsv: Path,
    sp: spm.SentencePieceProcessor,
    batch_tokens: int,
    grad_accum: int,
) -> int:
    total_rows = 0
    tok_sum = 0
    for idx, (_, franco, arabic) in enumerate(_iter_tsv_pairs(train_tsv)):
        total_rows += 1
        if idx < 2000:
            tok_sum += max(len(sp.encode(franco, out_type=int)), len(sp.encode(arabic, out_type=int))) + 2
    if total_rows == 0:
        return 1
    avg_len = max(8.0, tok_sum / min(2000, total_rows))
    approx_micro = max(1, int(total_rows * avg_len / max(1, batch_tokens)))
    return max(1, math.ceil(approx_micro / max(1, grad_accum)))


def _evaluate_validation(
    model: SentenceSeq2SeqTransformer,
    sp: spm.SentencePieceProcessor,
    val_rows: list[dict],
    device: torch.device,
    tune_manifest: dict | None = None,
    beam_size: int = 2,
) -> dict:
    was_training = model.training
    model.eval()
    t0 = time.monotonic()
    wrapper = SentenceTransformerTransliterator(model=model, sp=sp, device=device)
    inputs = [r["Franco"] for r in val_rows]
    pairs = [(str(r["ID"]), r["Franco"], r["Egyptian"]) for r in val_rows]
    preds = wrapper.predict_batch(inputs, batch_size=32, beam_size=beam_size)
    pred_lookup = dict(zip(inputs, preds))
    metrics = evaluate_predictions(pairs, lambda src: pred_lookup[src])["all"]
    ling_errs = None
    if tune_manifest is not None and len(tune_manifest.get("rows", [])) == len(preds):
        if [str(r["ID"]) for r in tune_manifest["rows"]] == [str(r["ID"]) for r in val_rows]:
            s = score_predictions(tune_manifest, preds, keep_per_passage=False)
            ling_errs = int(s["linguistic_char_errors"])
    if was_training:
        model.train()
    return {
        "val_rows": len(val_rows),
        "val_cer": float(metrics["CER"]),
        "val_wer": float(metrics["WER"]),
        "val_em": float(metrics["exact_match"]),
        "linguistic_char_errors": ling_errs,
        "eval_seconds": round(time.monotonic() - t0, 2),
    }


def train_sentence_transformer(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.small:
        args.d_model = 128
        args.nhead = 4
        args.enc_layers = 2
        args.dec_layers = 2
        args.d_ff = 256
        if args.vocab_size == 8192:
            args.vocab_size = 512

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spm_path, sp = _ensure_tokenizer(
        out_dir=out_dir,
        spm_corpus=Path(args.spm_corpus),
        train_tsv=Path(args.train_tsv),
        vocab_size=int(args.vocab_size),
    )
    actual_vocab_size = sp.get_piece_size()

    val_rows = _load_validation_rows(Path(args.val_tsv), limit=int(args.eval_limit))
    tune_manifest = None
    tune_manifest_path = MANIFEST_DIR / "tune_1k_manifest.json"
    if tune_manifest_path.exists():
        tune_manifest = json.loads(tune_manifest_path.read_text(encoding="utf-8"))

    model = SentenceSeq2SeqTransformer(
        vocab_size=actual_vocab_size,
        d_model=int(args.d_model),
        nhead=int(args.nhead),
        num_encoder_layers=int(args.enc_layers),
        num_decoder_layers=int(args.dec_layers),
        dim_feedforward=int(args.d_ff),
        dropout=float(args.dropout),
        pad_id=PAD_ID,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=0.01,
    )

    steps_per_epoch = _estimate_steps_per_epoch(
        Path(args.train_tsv), sp, int(args.batch_tokens), int(args.grad_accum)
    )
    total_steps = (
        int(args.max_steps)
        if int(args.max_steps) > 0
        else max(1, steps_per_epoch * int(args.epochs))
    )
    warmup = max(1, min(int(args.warmup_steps), max(1, total_steps // 5)))

    def _lr_lambda(step: int) -> float:
        s = step + 1
        if s <= warmup:
            return float(s) / float(warmup)
        progress = min(1.0, float(s - warmup) / float(max(1, total_steps - warmup)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp_enabled and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if amp_enabled else None

    last_ckpt = out_dir / "sentence_transformer_last.pt"
    best_ckpt = out_dir / "sentence_transformer_best.pt"
    history_path = out_dir / "history.jsonl"

    start_epoch = 0
    skip_batches = 0
    global_step = 0
    best_val_cer = 1e9

    if args.resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if scaler is not None and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt.get("epoch", 0))
        skip_batches = int(ckpt.get("batches_done_in_epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        best_val_cer = float(ckpt.get("best_val_cer", 1e9))
        print(
            f"Resumed from {last_ckpt} (epoch={start_epoch}, batches_done={skip_batches}, "
            f"global_step={global_step}, best_val_cer={best_val_cer:.4%})"
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"SentenceSeq2SeqTransformer ({n_params:,} params) on {device} | vocab={actual_vocab_size} | "
        f"epochs={args.epochs} max_steps={args.max_steps} batch_tokens={args.batch_tokens} grad_accum={args.grad_accum}"
    )

    last_eval_metrics: dict | None = None
    running_loss = 0.0
    loss_count = 0

    def _save_state(epoch_idx: int, batches_done: int, path: Path) -> None:
        payload = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch_idx,
            "batches_done_in_epoch": batches_done,
            "global_step": global_step,
            "best_val_cer": best_val_cer,
            "config": model.config_dict(),
            "spm_model": str(spm_path),
        }
        _atomic_torch_save(payload, path)

    model.train()
    stop_training = int(args.max_steps) > 0 and global_step >= int(args.max_steps)

    for epoch in range(start_epoch, int(args.epochs)):
        if stop_training:
            break
        optimizer.zero_grad(set_to_none=True)
        accum_i = 0
        batches_done = 0

        for b_idx, batch in enumerate(
            _tokenize_and_bucket_batches(
                Path(args.train_tsv),
                sp=sp,
                batch_tokens=int(args.batch_tokens),
                seed=int(args.seed),
                epoch=epoch,
            )
        ):
            if epoch == start_epoch and b_idx < skip_batches:
                batches_done = b_idx + 1
                continue

            src_t, tgt_in_t, tgt_out_t = _collate_batch(batch, device)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if amp_enabled
                else nullcontext()
            )
            with amp_ctx:
                logits = model(src_t, tgt_in_t)
                loss = F.cross_entropy(
                    logits.reshape(-1, actual_vocab_size),
                    tgt_out_t.reshape(-1),
                    ignore_index=PAD_ID,
                    label_smoothing=float(args.label_smoothing),
                )
                scaled_loss = loss / float(max(1, int(args.grad_accum)))

            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running_loss += float(loss.item())
            loss_count += 1
            accum_i += 1
            batches_done = b_idx + 1

            if accum_i >= int(args.grad_accum):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_i = 0
                global_step += 1

                if global_step % 100 == 0 or global_step == 1:
                    avg_l = running_loss / max(1, loss_count)
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"epoch={epoch + 1} step={global_step} | loss={avg_l:.4f} | lr={lr_now:.6g}"
                    )
                    running_loss = 0.0
                    loss_count = 0

                if int(args.save_every) > 0 and global_step % int(args.save_every) == 0:
                    _save_state(epoch, batches_done, last_ckpt)

                if int(args.eval_every) > 0 and global_step % int(args.eval_every) == 0 and val_rows:
                    ev = _evaluate_validation(model, sp, val_rows, device, tune_manifest=tune_manifest)
                    last_eval_metrics = ev
                    ev_rec = {"epoch": epoch + 1, "global_step": global_step, **ev}
                    with history_path.open("a", encoding="utf-8") as hfh:
                        hfh.write(json.dumps(ev_rec, ensure_ascii=False) + "\n")
                    print(
                        f"[EVAL step={global_step}] val_cer={ev['val_cer']:.4%} "
                        f"val_wer={ev['val_wer']:.4%} val_em={ev['val_em']:.2%} "
                        f"ling_errs={ev['linguistic_char_errors']}"
                    )
                    if ev["val_cer"] < best_val_cer:
                        best_val_cer = ev["val_cer"]
                        _save_state(epoch, batches_done, best_ckpt)

                if int(args.max_steps) > 0 and global_step >= int(args.max_steps):
                    stop_training = True
                    break

        # Flush remaining micro-batches at end of epoch if not stopped early
        if accum_i > 0 and not stop_training:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        next_epoch = epoch if stop_training else (epoch + 1)
        next_skip = batches_done if stop_training else 0
        _save_state(next_epoch, next_skip, last_ckpt)

        if val_rows:
            ev = _evaluate_validation(model, sp, val_rows, device, tune_manifest=tune_manifest)
            last_eval_metrics = ev
            ev_rec = {"epoch": epoch + 1, "global_step": global_step, **ev}
            with history_path.open("a", encoding="utf-8") as hfh:
                hfh.write(json.dumps(ev_rec, ensure_ascii=False) + "\n")
            print(
                f"[END EPOCH {epoch + 1} step={global_step}] val_cer={ev['val_cer']:.4%} "
                f"val_wer={ev['val_wer']:.4%} val_em={ev['val_em']:.2%} "
                f"ling_errs={ev['linguistic_char_errors']}"
            )
            if ev["val_cer"] < best_val_cer or not best_ckpt.exists():
                best_val_cer = min(best_val_cer, ev["val_cer"])
                _save_state(next_epoch, next_skip, best_ckpt)
        elif not best_ckpt.exists():
            _save_state(next_epoch, next_skip, best_ckpt)

        skip_batches = 0

    return {
        "out_dir": str(out_dir),
        "spm_model": str(spm_path),
        "last_ckpt": str(last_ckpt),
        "best_ckpt": str(best_ckpt),
        "global_step": global_step,
        "best_val_cer": None if best_val_cer >= 1e8 else best_val_cer,
        "last_eval": last_eval_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-tsv",
        type=Path,
        default=PROJECT / "results/models/sentence_data/train_sent.tsv.gz",
    )
    parser.add_argument("--val-tsv", type=Path, default=PROJECT / "results/pairs_v2/dev_tune_1k.tsv")
    parser.add_argument(
        "--spm-corpus",
        type=Path,
        default=PROJECT / "results/models/sentence_data/spm_corpus.txt",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT / "results/models/sentence_transformer",
    )
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--enc-layers", type=int, default=6)
    parser.add_argument("--dec-layers", type=int, default=6)
    parser.add_argument("--d-ff", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-tokens", type=int, default=8192)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--eval-limit", type=int, default=500)
    parser.add_argument("--seed", type=int, default=261128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()

    res = train_sentence_transformer(args)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
