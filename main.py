"""Unified CLI entry point for cleaning, preparation, training, evaluation, prediction, and demo."""
import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from pipeline.config import load_config
from pipeline.stages import (
    format_status_report,
    run_all,
    run_clean,
    run_demo,
    run_evaluate,
    run_predict,
    run_prepare,
    run_train,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified Egyptian Arabizi -> Egyptian Arabic NLP Pipeline"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to pipeline_config.json (default: config/pipeline_config.json)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # status
    p_st = sub.add_parser("status", help="Inspect stage status and disk artifacts")
    p_st.add_argument("--json", action="store_true", help="Output raw status JSON")

    # all
    p_all = sub.add_parser("all", help="Run end-to-end clean -> prepare -> train -> evaluate")
    p_all.add_argument(
        "--target",
        default="sentence_transformer",
        choices=("sentence_transformer", "hybrid", "all"),
    )
    p_all.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p_all.add_argument("--force", action="store_true", help="Re-run completed stages")
    p_all.add_argument("--include-10k", action="store_true", help="Also run 10k evaluation")
    p_all.add_argument("--dry-run", action="store_true", help="Print execution plan without running")

    # clean
    p_clean = sub.add_parser("clean", help="Stage 1: Clean dataset.csv and build dev/gold splits")
    p_clean.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p_clean.add_argument("--force", action="store_true")

    # prepare
    p_prep = sub.add_parser("prepare", help="Stage 2: Prepare training datasets")
    p_prep.add_argument(
        "--target",
        default="sentence_transformer",
        choices=("sentence_transformer", "hybrid", "neural_word", "all"),
    )
    p_prep.add_argument("--force", action="store_true")

    # train
    p_tr = sub.add_parser("train", help="Stage 3: Train transliteration model(s)")
    p_tr.add_argument(
        "--target",
        default="sentence_transformer",
        choices=("sentence_transformer", "hybrid", "stat_lm", "neural_word", "reranker", "all"),
    )
    p_tr.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p_tr.add_argument("--small", action="store_true", help="Use tiny model preset for fast smoke tests")
    p_tr.add_argument("--max-steps", type=int, default=0)
    p_tr.add_argument("--force", action="store_true")

    # evaluate
    p_ev = sub.add_parser("evaluate", help="Stage 4: Evaluate CER, WER, EM, and PDF examples")
    p_ev.add_argument("--model", default=None)
    p_ev.add_argument("--include-10k", action="store_true")
    p_ev.add_argument("--output", type=Path, default=None)

    # predict
    p_pr = sub.add_parser("predict", help="Stage 5: Predict single text or batch submission CSV")
    p_pr.add_argument("--text", type=str, default=None)
    p_pr.add_argument("--input", type=Path, default=None)
    p_pr.add_argument("--output", type=Path, default=None)
    p_pr.add_argument("--model", default=None)
    p_pr.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)

    # demo
    p_dm = sub.add_parser("demo", help="Stage 6: Launch Flask web UI or interactive CLI demo")
    p_dm.add_argument("--model", default=None)
    p_dm.add_argument("--host", default="127.0.0.1")
    p_dm.add_argument("--port", type=int, default=5000)
    p_dm.add_argument("--cli", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "status":
        if args.json:
            from pipeline.stages import get_status

            print(json.dumps(get_status(cfg), ensure_ascii=False, indent=2))
        else:
            print(format_status_report(cfg))
        return 0

    if args.command == "all":
        res = run_all(
            cfg,
            target=args.target,
            resume=args.resume,
            force=args.force,
            include_10k=args.include_10k,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "clean":
        print(json.dumps(run_clean(cfg, resume=args.resume, force=args.force), ensure_ascii=False, indent=2))
        return 0

    if args.command == "prepare":
        print(json.dumps(run_prepare(cfg, target=args.target, force=args.force), ensure_ascii=False, indent=2))
        return 0

    if args.command == "train":
        print(
            json.dumps(
                run_train(
                    cfg,
                    target=args.target,
                    resume=args.resume,
                    small=args.small,
                    max_steps=args.max_steps,
                    force=args.force,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "evaluate":
        rep = run_evaluate(cfg, model=args.model, include_10k=args.include_10k, output=args.output)
        summary = {k: v["all"] for k, v in rep["benchmarks"].items() if isinstance(v, dict) and "all" in v}
        print(json.dumps({"model": rep["model"], "metrics": summary, "pdf_examples": rep["pdf_examples"]}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "predict":
        res = run_predict(
            cfg,
            input_csv=args.input,
            output_csv=args.output,
            text=args.text,
            model=args.model,
            resume=args.resume,
        )
        if args.text is not None:
            print(res)
        return 0

    if args.command == "demo":
        run_demo(cfg, model=args.model, host=args.host, port=args.port, cli=args.cli)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
