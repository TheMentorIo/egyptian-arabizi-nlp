"""Unified orchestrator functions for all 6 stages of the NLP workflow."""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

from pipeline.config import PROJECT, load_config, resolve_path
from pipeline.state import PipelineState, detect_disk_artifacts, is_stage_ready


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_model_for_cfg(cfg: dict, model_name: str):
    """Load predictor while honoring custom base_dir in isolated tests."""
    import torch

    from modeling.eval_suite import load_predictor
    from modeling.models.sentence_transformer import SentenceTransformerTransliterator

    base_dir = Path(cfg.get("_base_dir", PROJECT))
    models_dir = resolve_path(cfg, "models_dir")
    sent_train_dir = resolve_path(cfg, "sentence_train_dir")

    if model_name == "sentence_transformer" and base_dir.resolve() != PROJECT.resolve():
        for ckpt in (
            models_dir / "sentence_transformer_infer.pt",
            models_dir / "sentence_transformer_best.pt",
            sent_train_dir / "sentence_transformer_best.pt",
        ):
            if ckpt.exists():
                ckpt_path = ckpt
                break
        else:
            raise FileNotFoundError(f"No sentence_transformer checkpoint found under {models_dir}")
        spm_path = (
            models_dir / "spm_franco_ar.model"
            if (models_dir / "spm_franco_ar.model").exists()
            else sent_train_dir / "spm_franco_ar.model"
        )
        return SentenceTransformerTransliterator.load(
            ckpt_path=ckpt_path,
            spm_path=spm_path,
            quantize_cpu=(not torch.cuda.is_available()),
        )

    if model_name == "sentence_transformer":
        # Prefer configured models_dir when standard repo layout is used
        for ckpt in (
            models_dir / "sentence_transformer_infer.pt",
            models_dir / "sentence_transformer_best.pt",
            sent_train_dir / "sentence_transformer_best.pt",
        ):
            if ckpt.exists():
                spm_path = (
                    models_dir / "spm_franco_ar.model"
                    if (models_dir / "spm_franco_ar.model").exists()
                    else sent_train_dir / "spm_franco_ar.model"
                )
                return SentenceTransformerTransliterator.load(
                    ckpt_path=ckpt,
                    spm_path=spm_path,
                    quantize_cpu=(not torch.cuda.is_available()),
                )

    return load_predictor(model_name)


def run_clean(cfg: dict, resume: bool = True, force: bool = False) -> dict:
    """Stage 1: Clean raw dataset.csv, freeze dev splits, and build gold_test_500."""
    from cleaning.clean_v2 import run_cleaning
    from modeling.build_gold_test import build_gold_test_set
    from modeling.eval_suite import ensure_frozen_dev_splits

    state = PipelineState(resolve_path(cfg, "state_file"))
    t0 = time.monotonic()
    state.mark_running("clean", {"resume": resume, "force": force})
    try:
        pairs_dir = resolve_path(cfg, "pairs_dir")
        train_tsv = resolve_path(cfg, "train_tsv")
        dev_tsv = resolve_path(cfg, "dev_tsv")
        review_tsv = resolve_path(cfg, "review_tsv")
        tune_1k = resolve_path(cfg, "tune_1k_tsv")
        eval_10k = resolve_path(cfg, "eval_10k_tsv")
        gold_500 = resolve_path(cfg, "gold_500_tsv")

        if force or not (train_tsv.exists() and dev_tsv.exists() and review_tsv.exists()):
            c_cfg = cfg["cleaning"]
            run_cleaning(
                input_path=resolve_path(cfg, "raw_dataset"),
                split_path=resolve_path(cfg, "source_split_csv"),
                output_dir=pairs_dir,
                workers=int(c_cfg["workers"]),
                chunk_size=int(c_cfg["chunk_size"]),
                resume=(resume and not force),
            )
        if force or not (tune_1k.exists() and eval_10k.exists()):
            ensure_frozen_dev_splits(seed=int(cfg.get("seed", 261128)))
        if force or not gold_500.exists():
            build_gold_test_set(
                review_path=review_tsv,
                train_path=train_tsv,
                dev_path=dev_tsv,
                output_path=gold_500,
                seed=int(cfg.get("seed", 261128)),
            )

        elapsed = round(time.monotonic() - t0, 2)
        summary = {"train_tsv": str(train_tsv), "tune_1k_tsv": str(tune_1k), "gold_500_tsv": str(gold_500)}
        state.mark_completed(
            "clean",
            artifacts=[str(train_tsv), str(dev_tsv), str(tune_1k), str(eval_10k), str(gold_500)],
            summary=summary,
            elapsed_seconds=elapsed,
        )
        return summary
    except Exception as exc:
        state.mark_failed("clean", str(exc))
        raise


def run_prepare(
    cfg: dict,
    target: str = "sentence_transformer",
    force: bool = False,
) -> dict:
    """Stage 2: Prepare training data for sentence_transformer and/or word/hybrid models."""
    from modeling.neural_data import build_neural_datasets
    from modeling.prepare_sentence_data import prepare_sentence_data

    state = PipelineState(resolve_path(cfg, "state_file"))
    t0 = time.monotonic()
    state.mark_running("prepare", {"target": target, "force": force})
    try:
        p_cfg = cfg["prepare"]
        out: dict = {}
        artifacts: list[str] = []

        if target in ("sentence_transformer", "all"):
            sent_dir = resolve_path(cfg, "sentence_data_dir")
            train_gz = sent_dir / "train_sent.tsv.gz"
            if force or not (train_gz.exists() and (sent_dir / "spm_corpus.txt").exists()):
                st_stats = prepare_sentence_data(
                    train_tsv=resolve_path(cfg, "train_tsv"),
                    tune_tsv=resolve_path(cfg, "tune_1k_tsv"),
                    out_dir=sent_dir,
                    min_sim=float(p_cfg["min_sim"]),
                    max_rows=int(p_cfg["max_rows"]),
                    max_chars=int(p_cfg["max_chars"]),
                    seed=int(cfg.get("seed", 261128)),
                )
            else:
                st_stats = json.loads((sent_dir / "stats.json").read_text(encoding="utf-8")) if (sent_dir / "stats.json").exists() else {"reused": True}
            out["sentence_transformer"] = st_stats
            artifacts.extend([str(train_gz), str(sent_dir / "spm_corpus.txt")])

        if target in ("hybrid", "neural_word", "all"):
            n_dir = resolve_path(cfg, "neural_data_dir")
            t_out, v_out, tok_out = build_neural_datasets(
                train_tsv=resolve_path(cfg, "train_tsv"),
                dev_tsv=resolve_path(cfg, "dev_tsv"),
                dev_tune_tsv=resolve_path(cfg, "tune_1k_tsv"),
                dev_eval_tsv=resolve_path(cfg, "eval_10k_tsv"),
                output_dir=n_dir,
                train_size=int(p_cfg["neural_train_size"]),
                val_size=int(p_cfg["neural_val_size"]),
                min_sim=float(p_cfg["neural_min_sim"]),
                resume=(not force),
            )
            out["neural_word"] = {"train": str(t_out), "val": str(v_out), "vocab": str(tok_out)}
            artifacts.extend([str(t_out), str(v_out), str(tok_out)])

        elapsed = round(time.monotonic() - t0, 2)
        state.mark_completed("prepare", artifacts=artifacts, summary=out, elapsed_seconds=elapsed)
        return out
    except Exception as exc:
        state.mark_failed("prepare", str(exc))
        raise


def run_train(
    cfg: dict,
    target: str = "sentence_transformer",
    resume: bool = True,
    small: bool = False,
    max_steps: int = 0,
    force: bool = False,
) -> dict:
    """Stage 3: Train selected model family with automatic checkpoint resumption."""
    from iterative.reranker import train_reranker
    from modeling.models.hybrid_decoder import tune_hybrid
    from modeling.models.statistical_lm import train_statistical_lm
    from modeling.train_neural import train_neural
    from modeling.train_sentence_transformer import train_sentence_transformer

    state = PipelineState(resolve_path(cfg, "state_file"))
    t0 = time.monotonic()
    state.mark_running("train", {"target": target, "resume": resume, "small": small, "max_steps": max_steps})
    try:
        models_dir = resolve_path(cfg, "models_dir")
        models_dir.mkdir(parents=True, exist_ok=True)
        out: dict = {}
        artifacts: list[str] = []

        if target in ("sentence_transformer", "all"):
            st_cfg = cfg["train"]["sentence_transformer"]
            sent_data = resolve_path(cfg, "sentence_data_dir")
            sent_train_dir = resolve_path(cfg, "sentence_train_dir")
            train_args = argparse.Namespace(
                train_tsv=sent_data / "train_sent.tsv.gz",
                val_tsv=resolve_path(cfg, "tune_1k_tsv"),
                spm_corpus=sent_data / "spm_corpus.txt",
                out_dir=sent_train_dir,
                vocab_size=512 if small else int(st_cfg["vocab_size"]),
                d_model=int(st_cfg["d_model"]),
                nhead=int(st_cfg["nhead"]),
                enc_layers=int(st_cfg["enc_layers"]),
                dec_layers=int(st_cfg["dec_layers"]),
                d_ff=int(st_cfg["d_ff"]),
                dropout=float(st_cfg["dropout"]),
                epochs=int(st_cfg["epochs"]),
                max_steps=int(max_steps),
                batch_tokens=1024 if small else int(st_cfg["batch_tokens"]),
                grad_accum=1 if small else int(st_cfg["grad_accum"]),
                lr=float(st_cfg["lr"]),
                warmup_steps=4 if small else int(st_cfg["warmup_steps"]),
                label_smoothing=float(st_cfg["label_smoothing"]),
                save_every=2 if small else int(st_cfg["save_every"]),
                eval_every=2 if small else int(st_cfg["eval_every"]),
                eval_limit=20 if small else int(st_cfg["eval_limit"]),
                seed=int(cfg.get("seed", 261128)),
                resume=(resume and not force),
                small=small,
            )
            st_res = train_sentence_transformer(train_args)
            # Sync best checkpoint & tokenizer into models_dir so evaluation/predict use them seamlessly
            best_src = Path(st_res["best_ckpt"])
            spm_src = Path(st_res["spm_model"])
            if best_src.exists():
                shutil.copy2(best_src, models_dir / "sentence_transformer_best.pt")
                artifacts.append(str(models_dir / "sentence_transformer_best.pt"))
            if spm_src.exists():
                shutil.copy2(spm_src, models_dir / "spm_franco_ar.model")
                artifacts.append(str(models_dir / "spm_franco_ar.model"))
            out["sentence_transformer"] = st_res

        if target in ("stat_lm", "hybrid", "all"):
            s_cfg = cfg["train"]["stat_lm"]
            stat_out = models_dir / "statistical_lm.pkl.gz"
            train_statistical_lm(
                train_path=resolve_path(cfg, "train_tsv"),
                output_path=stat_out,
                work_dir=resolve_path(cfg, "stat_work_dir"),
                tune_path=resolve_path(cfg, "tune_1k_tsv"),
                workers=int(s_cfg["workers"]),
                chunk_size=int(s_cfg["chunk_size"]),
                resume=(resume and not force),
                min_sim=float(s_cfg["min_sim"]),
                max_tier=int(s_cfg["max_tier"]),
            )
            out["stat_lm"] = str(stat_out)
            artifacts.append(str(stat_out))

        if target in ("neural_word", "hybrid", "all"):
            n_cfg = cfg["train"]["neural_word"]
            n_dir = resolve_path(cfg, "neural_data_dir")
            rnn_ckpt = train_neural(
                model_type="rnn",
                features="context",
                data_dir=n_dir,
                output_dir=models_dir,
                run_name="rnn_context",
                epochs=int(n_cfg["epochs"]),
                batch_size=int(n_cfg["batch_size"]),
                lr=float(n_cfg["rnn_lr"]),
                hidden_dim=int(n_cfg["rnn_hidden_dim"]),
                num_layers=int(n_cfg["rnn_layers"]),
                resume=(resume and not force),
                quick=small,
            )
            tr_ckpt = train_neural(
                model_type="transformer",
                features="context",
                data_dir=n_dir,
                output_dir=models_dir,
                run_name="transformer_context",
                epochs=int(n_cfg["epochs"]),
                batch_size=int(n_cfg["batch_size"]),
                lr=float(n_cfg["transformer_lr"]),
                num_layers=int(n_cfg["transformer_layers"]),
                resume=(resume and not force),
                quick=small,
            )
            out["neural_word"] = {"rnn": str(rnn_ckpt), "transformer": str(tr_ckpt)}
            artifacts.extend([str(rnn_ckpt), str(tr_ckpt)])

        if target in ("reranker", "hybrid", "all"):
            r_out = models_dir / "reranker_v1.json"
            train_reranker(
                train_path=resolve_path(cfg, "train_tsv"),
                stat_path=models_dir / "statistical_lm.pkl.gz",
                rnn_ckpt=models_dir / "rnn_context_best.pt",
                trans_ckpt=models_dir / "transformer_context_best.pt",
                out_path=r_out,
                max_examples=int(cfg["train"]["reranker"]["max_examples"]),
                seed=int(cfg.get("seed", 261128)),
            )
            hyb_cfg_out = models_dir / "hybrid_config.json"
            hyb_res = tune_hybrid(
                stat_path=models_dir / "statistical_lm.pkl.gz",
                neural_ckpt=models_dir / "rnn_context_best.pt",
                trans_ckpt=models_dir / "transformer_context_best.pt",
                tune_path=resolve_path(cfg, "tune_1k_tsv"),
                config_out=hyb_cfg_out,
            )
            out["hybrid"] = {"reranker": str(r_out), "hybrid_config": str(hyb_cfg_out), "tune": hyb_res}
            artifacts.extend([str(r_out), str(hyb_cfg_out)])

        elapsed = round(time.monotonic() - t0, 2)
        state.mark_completed("train", artifacts=artifacts, summary=out, elapsed_seconds=elapsed)
        return out
    except Exception as exc:
        state.mark_failed("train", str(exc))
        raise


def run_evaluate(
    cfg: dict,
    model: str | None = None,
    include_10k: bool = False,
    output: Path | None = None,
    predictor_override=None,
) -> dict:
    """Stage 4: Evaluate model on tune_1k, gold_500, ver_195, official PDF examples & optional 10k."""
    from cleaning.phonetics import LATIN_RE
    from modeling.eval_suite import load_tsv_pairs, load_verified_pairs
    from modeling.metrics import PDF_EXAMPLES, evaluate_predictions

    state = PipelineState(resolve_path(cfg, "state_file"))
    t0 = time.monotonic()
    model_name = model or cfg.get("default_model", "sentence_transformer")
    state.mark_running("evaluate", {"model": model_name, "include_10k": include_10k})
    try:
        pred_obj = (
            predictor_override
            if predictor_override is not None
            else _load_model_for_cfg(cfg, model_name)
        )
        predict_fn = pred_obj.predict if hasattr(pred_obj, "predict") else pred_obj

        def _eval_pairs(pairs):
            if hasattr(pred_obj, "predict_batch"):
                inputs = [p[1] for p in pairs]
                preds = pred_obj.predict_batch(inputs)
                lookup = dict(zip(inputs, preds))
                return evaluate_predictions(pairs, lambda s: lookup[s], collect_examples=5)
            return evaluate_predictions(pairs, predict_fn, collect_examples=5)

        report: dict = {"model": model_name, "benchmarks": {}}

        # 1. Official PDF examples
        pdf_res = []
        for src, expected in PDF_EXAMPLES:
            got = predict_fn(src)
            pdf_res.append({"Franco": src, "Expected": expected, "Prediction": got, "exact": got == expected})
        report["pdf_examples"] = pdf_res

        # 2. dev_tune_1k
        tune_p = resolve_path(cfg, "tune_1k_tsv")
        if tune_p.exists():
            report["benchmarks"]["dev_tune_1k"] = _eval_pairs(load_tsv_pairs(tune_p))

        # 3. gold_test_500
        gold_p = resolve_path(cfg, "gold_500_tsv")
        if gold_p.exists():
            report["benchmarks"]["gold_test_500"] = _eval_pairs(load_tsv_pairs(gold_p))

        # 4. verified_195
        ver_p = resolve_path(cfg, "verified_195_csv")
        if ver_p.exists():
            import csv

            with ver_p.open(encoding="utf-8", newline="") as fh:
                v_pairs = [(r["ID"], r["Franco"], r["Egyptian"]) for r in csv.DictReader(fh)]
            if v_pairs:
                report["benchmarks"]["ver_195"] = _eval_pairs(v_pairs)
                v_nolat = [(rid, fr, ar) for rid, fr, ar in v_pairs if not LATIN_RE.search(ar)]
                if v_nolat:
                    report["benchmarks"]["ver_195_no_latin"] = _eval_pairs(v_nolat)

        # 5. optional sealed dev_eval_10k
        if include_10k:
            eval10k_p = resolve_path(cfg, "eval_10k_tsv")
            if eval10k_p.exists():
                report["benchmarks"]["dev_eval_10k"] = _eval_pairs(load_tsv_pairs(eval10k_p))

        out_path = Path(output) if output is not None else (resolve_path(cfg, "experiments_dir") / "pipeline_eval.json")
        elapsed = round(time.monotonic() - t0, 2)
        report["elapsed_seconds"] = elapsed
        _atomic_write_json(out_path, report)

        compact_summary = {
            k: v["all"] for k, v in report["benchmarks"].items() if isinstance(v, dict) and "all" in v
        }
        state.mark_completed(
            "evaluate",
            artifacts=[str(out_path)],
            summary={"model": model_name, "metrics": compact_summary},
            elapsed_seconds=elapsed,
        )
        return report
    except Exception as exc:
        state.mark_failed("evaluate", str(exc))
        raise


def run_predict(
    cfg: dict,
    input_csv: Path | None = None,
    output_csv: Path | None = None,
    text: str | None = None,
    model: str | None = None,
    resume: bool = True,
    predictor_override=None,
):
    """Stage 5: Predict either a single sentence (--text) or resumable batch CSV (--input/--output)."""
    from predict_submission import generate_submission

    model_name = model or cfg.get("default_model", "sentence_transformer")
    p_cfg = cfg.get("predict", {})

    if text is not None:
        pred_obj = (
            predictor_override
            if predictor_override is not None
            else _load_model_for_cfg(cfg, model_name)
        )
        lines = text.splitlines()
        if not lines:
            return ""
        if hasattr(pred_obj, "predict_batch"):
            nonempty = [ln for ln in lines if ln.strip()]
            preds = iter(pred_obj.predict_batch(nonempty)) if nonempty else iter(())
            return "\n".join(next(preds) if ln.strip() else ln for ln in lines)
        return "\n".join(pred_obj(ln) if ln.strip() else ln for ln in lines)

    if input_csv is None or output_csv is None:
        raise ValueError("Specify either --text or both --input and --output.")

    state = PipelineState(resolve_path(cfg, "state_file"))
    t0 = time.monotonic()
    state.mark_running("predict", {"model": model_name, "input": str(input_csv), "output": str(output_csv)})
    try:
        obj = (
            predictor_override
            if predictor_override is not None
            else _load_model_for_cfg(cfg, model_name)
        )
        stats = generate_submission(
            input_path=Path(input_csv),
            output_path=Path(output_csv),
            model_name=model_name,
            chunk_size=int(p_cfg.get("chunk_size", 2000)),
            batch_size=int(p_cfg.get("batch_size", 32)),
            resume=resume,
            predictor_override=obj,
        )
        elapsed = round(time.monotonic() - t0, 2)
        state.mark_completed("predict", artifacts=[str(output_csv)], summary=stats, elapsed_seconds=elapsed)
        return stats
    except Exception as exc:
        state.mark_failed("predict", str(exc))
        raise


def run_demo(
    cfg: dict,
    model: str | None = None,
    host: str = "127.0.0.1",
    port: int = 5000,
    cli: bool = False,
) -> None:
    """Stage 6: Launch interactive Flask Web UI or CLI demo."""
    from demo.app import create_app, run_cli

    model_name = model or cfg.get("default_model", "sentence_transformer")
    if cli:
        run_cli(model_name)
        return
    app = create_app()
    app.run(host=host, port=port, debug=False)


def run_all(
    cfg: dict,
    target: str = "sentence_transformer",
    resume: bool = True,
    force: bool = False,
    include_10k: bool = False,
    dry_run: bool = False,
) -> dict:
    """Execute end-to-end Stages 1..4 cleanly, skipping ready artifacts unless --force."""
    plan = []
    stage_specs = [
        ("clean", lambda: run_clean(cfg, resume=resume, force=force)),
        ("prepare", lambda: run_prepare(cfg, target=target, force=force)),
        ("train", lambda: run_train(cfg, target=target, resume=resume, force=force)),
        (
            "evaluate",
            lambda: run_evaluate(
                cfg,
                model=(cfg.get("fallback_model", "hybrid_final") if target in ("hybrid", "stat_lm", "neural_word", "reranker") else cfg.get("default_model", "sentence_transformer")),
                include_10k=include_10k,
            ),
        ),
    ]

    results = {}
    for s_name, fn in stage_specs:
        ready = (not force) and is_stage_ready(cfg, s_name, target=target)
        action = "SKIP (artifacts ready)" if ready else "RUN"
        plan.append({"stage": s_name, "action": action, "ready": ready})
        if not dry_run:
            if not ready:
                results[s_name] = fn()
            else:
                results[s_name] = {"skipped": True, "reason": "artifacts_ready"}
    return {"target": target, "dry_run": dry_run, "plan": plan, "results": results}


def get_status(cfg: dict) -> dict:
    """Return full status snapshot across pipeline_state.json and disk artifacts."""
    state = PipelineState(resolve_path(cfg, "state_file"))
    disk = detect_disk_artifacts(cfg)
    return {
        "default_model": cfg.get("default_model"),
        "fallback_model": cfg.get("fallback_model"),
        "config_path": cfg.get("_config_path"),
        "state_file": str(state.path),
        "state_updated_utc": state.data.get("updated_utc"),
        "recorded_stages": state.data.get("stages", {}),
        "disk_artifacts": disk,
    }


def format_status_report(cfg: dict) -> str:
    """Format a human-readable dashboard for `main.py status`."""
    st = get_status(cfg)
    disk = st["disk_artifacts"]
    recorded = st["recorded_stages"]
    lines = [
        "=== Egyptian Arabizi -> Egyptian Arabic Unified Workflow ===",
        f"Config:        {st['config_path']}",
        f"Default model: {st['default_model']} (fallback: {st['fallback_model']})",
        f"State file:    {st['state_file']}",
        "",
        "Stage                       Disk Ready   Tracked Status",
        "--------------------------  -----------  ----------------",
    ]
    rows = [
        ("1. clean (pairs + splits)", disk["clean"]["ready"], recorded.get("clean", {}).get("status", "artifact-only")),
        ("2a. prepare (sentence)", disk["prepare_sentence"]["ready"], recorded.get("prepare", {}).get("status", "artifact-only")),
        ("2b. prepare (neural word)", disk["prepare_neural"]["ready"], recorded.get("prepare", {}).get("status", "artifact-only")),
        ("3a. train (sentence_trans)", disk["train_sentence_transformer"]["ready"], recorded.get("train", {}).get("status", "artifact-only")),
        ("3b. train (hybrid + LM)", disk["train_hybrid"]["ready"], recorded.get("train", {}).get("status", "artifact-only")),
        ("4. evaluate (benchmarks)", disk["evaluate"]["ready"], recorded.get("evaluate", {}).get("status", "artifact-only")),
    ]
    for label, ok, tracked in rows:
        lines.append(f"{label:<26}  {('YES' if ok else 'NO'):<11}  {tracked}")
    return "\n".join(lines)
