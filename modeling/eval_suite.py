"""Unified evaluation suite and frozen unbiased dev split generator."""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.phonetics import LATIN_RE
from modeling.metrics import PDF_EXAMPLES, evaluate_predictions
from modeling.train import pair_partitions, predictor

csv.field_size_limit(2**31 - 1)

DEV_V2_FULL = PROJECT / "results/pairs_v2/dev.tsv"
DEV_EVAL_10K = PROJECT / "results/pairs_v2/dev_eval_10k.tsv"
DEV_TUNE_1K = PROJECT / "results/pairs_v2/dev_tune_1k.tsv"
GOLD_TEST_500 = PROJECT / "results/pairs_v2/gold_test_500.tsv"
VERIFIED_PAIRS = PROJECT / "results/pairs/verified_pairs.csv"


def ensure_frozen_dev_splits(seed: int = 261128) -> tuple[Path, Path]:
    """Create disjoint frozen dev_eval_10k.tsv and dev_tune_1k.tsv atomically."""
    if DEV_EVAL_10K.exists() and DEV_TUNE_1K.exists():
        return DEV_EVAL_10K, DEV_TUNE_1K
    if not DEV_V2_FULL.exists():
        raise FileNotFoundError(f"Missing {DEV_V2_FULL}; run cleaning/clean_v2.py first.")

    pool: list[list[str]] = []
    with DEV_V2_FULL.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        for row in reader:
            if len(row) != 6:
                continue
            rid, franco, arabic, tier, sim_s, src = row
            if tier == "1" and float(sim_s) >= 0.80 and len(franco) <= 300:
                pool.append(row)

    if len(pool) < 11000:
        raise ValueError(f"Insufficient eligible dev rows ({len(pool)}) for 11k split.")

    rng = random.Random(seed)
    indices = list(range(len(pool)))
    rng.shuffle(indices)
    eval_rows = [pool[i] for i in indices[:10000]]
    tune_rows = [pool[i] for i in indices[10000:11000]]

    for path, rows in ((DEV_EVAL_10K, eval_rows), (DEV_TUNE_1K, tune_rows)):
        tmp = path.with_suffix(".tsv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as out:
            w = csv.writer(out, delimiter="\t", lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
        tmp.replace(path)
    return DEV_EVAL_10K, DEV_TUNE_1K


def load_tsv_pairs_with_sim(path: Path) -> list[tuple[str, str, str, float]]:
    pairs = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            sim = float(row.get("sim", row.get("Similarity", "1.0")) or 1.0)
            pairs.append((row["ID"], row["Franco"], row["Egyptian"], sim))
    return pairs


def load_tsv_pairs(path: Path) -> list[tuple[str, str, str]]:
    return [(rid, fr, ar) for rid, fr, ar, _ in load_tsv_pairs_with_sim(path)]


def load_verified_pairs() -> list[tuple[str, str, str]]:
    with VERIFIED_PAIRS.open(encoding="utf-8", newline="") as f:
        return [(r["ID"], r["Franco"], r["Egyptian"]) for r in csv.DictReader(f)]


def load_predictor(model_name: str, stat_path: Path | None = None):
    if model_name == "baseline_v1":
        base_path = PROJECT / "results/modeling/baseline.json"
        model = json.loads(base_path.read_text(encoding="utf-8"))
        extra_path = PROJECT / "results/modeling/raw_vocabulary.json"
        if extra_path.exists():
            extra = json.loads(extra_path.read_text(encoding="utf-8"))
            if extra.get("selected"):
                model["words"].update(extra["words"])
        return predictor(model, model["selected"])

    if model_name in ("stat_word_unigram", "stat_char_ngram", "stat_viterbi_lm"):
        from modeling.models.statistical_lm import StatisticalLMTransliterator

        mode_map = {
            "stat_word_unigram": "word_unigram",
            "stat_char_ngram": "char_ngram",
            "stat_viterbi_lm": "viterbi_lm",
        }
        model = StatisticalLMTransliterator.load(
            stat_path or (PROJECT / "results/models/statistical_lm.pkl.gz")
        )
        return lambda text: model.predict(text, mode=mode_map[model_name])

    if model_name in ("rnn_char", "rnn_context", "transformer_context"):
        from modeling.train_neural import NeuralSentenceTransliterator

        ckpt_map = {
            "rnn_char": PROJECT / "results/models/rnn_char_best.pt",
            "rnn_context": PROJECT / "results/models/rnn_context_best.pt",
            "transformer_context": PROJECT / "results/models/transformer_context_best.pt",
        }
        return NeuralSentenceTransliterator.from_checkpoint(ckpt_map[model_name])

    if model_name in ("hybrid_final", "hybrid_no_repair"):
        from modeling.models.hybrid_decoder import HybridTransliterator

        selection_path = PROJECT / "results/data_validation/selection.json"
        if model_name == "hybrid_final" and stat_path is None and selection_path.exists():
            selection = json.loads(selection_path.read_text())
            if selection["recommended"] != "incumbent":
                from experiments.data_validation.data_validation import digest
                files = {}
                for role, artifact in selection["checkpoints"].items():
                    path = PROJECT / artifact["path"]
                    if digest(path) != artifact["sha256"]:
                        raise ValueError(f"Selected {role} checkpoint changed")
                    files[role] = path
                return HybridTransliterator.load(stat_path=files["stat"], neural_ckpt=files["rnn"],
                                                 config_path=files["hybrid_config"], trans_ckpt=files["transformer"])
        obj = HybridTransliterator.load(
            stat_path=stat_path or (PROJECT / "results/models/statistical_lm.pkl.gz")
        )
        if model_name == "hybrid_no_repair":
            obj.enable_repair = False
        return obj

    if model_name == "sentence_transformer":
        import torch
        from modeling.models.sentence_transformer import SentenceTransformerTransliterator

        ckpt_path = PROJECT / "results/models/sentence_transformer_infer.pt"
        for cand in (
            PROJECT / "results/models/sentence_transformer_infer.pt",
            PROJECT / "results/models/sentence_transformer_best.pt",
            PROJECT / "results/models/sentence_transformer/sentence_transformer_best.pt",
        ):
            if cand.exists():
                ckpt_path = cand
                break
        spm_path = PROJECT / "results/models/spm_franco_ar.model"
        if not spm_path.exists():
            alt_spm = PROJECT / "results/models/sentence_transformer/spm_franco_ar.model"
            if alt_spm.exists():
                spm_path = alt_spm
        return SentenceTransformerTransliterator.load(
            ckpt_path=ckpt_path,
            spm_path=spm_path,
            quantize_cpu=(not torch.cuda.is_available()),
        )

    raise ValueError(f"Unknown model name: {model_name}")


def _eval_with_optional_batch(pairs: list[tuple[str, str, str]], obj, collect_examples: int = 0) -> dict:
    if hasattr(obj, "predict_batch"):
        preds = obj.predict_batch([p[1] for p in pairs])
        lookup = {p[1]: h for p, h in zip(pairs, preds)}
        return evaluate_predictions(pairs, lambda s: lookup[s], collect_examples=collect_examples)
    return evaluate_predictions(pairs, obj, collect_examples=collect_examples)


def evaluate_model(
    model_name: str, include_dev_v1: bool = False, stat_path: Path | None = None
) -> dict:
    ensure_frozen_dev_splits()
    pred_obj = load_predictor(model_name, stat_path=stat_path)
    predict_fn = pred_obj.predict if hasattr(pred_obj, "predict") else pred_obj

    t0 = time.monotonic()
    dev_v2_rows = load_tsv_pairs_with_sim(DEV_EVAL_10K)
    dev_v2_pairs = [(rid, fr, ar) for rid, fr, ar, _ in dev_v2_rows]
    literal_92_pairs = [(rid, fr, ar) for rid, fr, ar, sim in dev_v2_rows if sim >= 0.92]
    dev_no_latin_pairs = [(rid, fr, ar) for rid, fr, ar in dev_v2_pairs if not LATIN_RE.search(ar)]
    if hasattr(pred_obj, "predict_batch"):
        dev_preds = pred_obj.predict_batch([p[1] for p in dev_v2_pairs])
        dev_lookup = {p[1]: h for p, h in zip(dev_v2_pairs, dev_preds)}
        dev_fn = lambda s: dev_lookup[s]
        dev_v2_res = evaluate_predictions(dev_v2_pairs, dev_fn, collect_examples=10)
        elapsed_10k = round(time.monotonic() - t0, 2)
        literal_92_res = evaluate_predictions(literal_92_pairs, dev_fn) if literal_92_pairs else {}
        dev_no_latin_res = evaluate_predictions(dev_no_latin_pairs, dev_fn) if dev_no_latin_pairs else {}
    else:
        dev_v2_res = evaluate_predictions(dev_v2_pairs, pred_obj, collect_examples=10)
        elapsed_10k = round(time.monotonic() - t0, 2)
        literal_92_res = evaluate_predictions(literal_92_pairs, pred_obj) if literal_92_pairs else {}
        dev_no_latin_res = evaluate_predictions(dev_no_latin_pairs, pred_obj) if dev_no_latin_pairs else {}

    verified_pairs = load_verified_pairs()
    verified_no_latin_pairs = [(rid, fr, ar) for rid, fr, ar in verified_pairs if not LATIN_RE.search(ar)]
    if hasattr(pred_obj, "predict_batch"):
        ver_preds = pred_obj.predict_batch([p[1] for p in verified_pairs])
        ver_lookup = {p[1]: h for p, h in zip(verified_pairs, ver_preds)}
        ver_fn = lambda s: ver_lookup[s]
        verified_res = evaluate_predictions(verified_pairs, ver_fn, collect_examples=5)
        verified_no_latin_res = evaluate_predictions(verified_no_latin_pairs, ver_fn) if verified_no_latin_pairs else {}
    else:
        verified_res = evaluate_predictions(verified_pairs, pred_obj, collect_examples=5)
        verified_no_latin_res = evaluate_predictions(verified_no_latin_pairs, pred_obj) if verified_no_latin_pairs else {}
    gold_500_res = {}
    if GOLD_TEST_500.exists():
        gold_pairs = load_tsv_pairs(GOLD_TEST_500)
        gold_500_res = _eval_with_optional_batch(gold_pairs, pred_obj, collect_examples=10)

    pdf_results = []
    for src, ref in PDF_EXAMPLES:
        pred = predict_fn(src)
        pdf_results.append({"Franco": src, "Expected": ref, "Prediction": pred})

    report = {
        "model": model_name,
        "dev_eval_10k_seconds": elapsed_10k,
        "dev_eval_10k": dev_v2_res,
        "dev_eval_10k_literal_92": literal_92_res,
        "dev_eval_10k_no_latin": dev_no_latin_res,
        "gold_test_500": gold_500_res,
        "verified_195": verified_res,
        "verified_195_no_latin": verified_no_latin_res,
        "pdf_examples": pdf_results,
    }
    if include_dev_v1:
        dev_v1_pairs = [
            (r["ID"], r["Franco"], r["Egyptian"])
            for part, r in pair_partitions()
            if part == "development"
        ]
        report["dev_v1_61k"] = _eval_with_optional_batch(dev_v1_pairs, pred_obj)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model names: baseline_v1 stat_word_unigram stat_char_ngram stat_viterbi_lm",
    )
    parser.add_argument("--include-dev-v1", action="store_true")
    parser.add_argument("--stat-path", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT / "results/experiments/eval_report.json",
    )
    args = parser.parse_args()

    results = {}
    for m in args.models:
        print(f"Evaluating {m}...", flush=True)
        res = evaluate_model(m, include_dev_v1=args.include_dev_v1, stat_path=args.stat_path)
        results[m] = res
        d10 = res["dev_eval_10k"]["all"]
        lit = res.get("dev_eval_10k_literal_92", {}).get("all", {})
        lit_str = f" | lit_92 CER={lit['CER']*100:.2f}%" if lit else ""
        v_nl = res.get("verified_195_no_latin", {}).get("all", {})
        v195 = res["verified_195"]["all"]
        v_nl_str = f" (no_lat {v_nl['CER']*100:.2f}%)" if v_nl else ""
        g500 = res.get("gold_test_500", {}).get("all", {})
        g_str = (
            f" | gold_500 WAcc={(1-g500['WER'])*100:.2f}% CAcc={(1-g500['CER'])*100:.2f}%"
            if g500
            else ""
        )
        print(
            f"  {m:18s} | dev_10k CER={d10['CER']*100:.2f}% WER={d10['WER']*100:.2f}% EM={d10['exact_match']*100:.2f}%{lit_str}{g_str} ({res['dev_eval_10k_seconds']}s)"
            f" | ver_195 CER={v195['CER']*100:.2f}%{v_nl_str} EM={v195['exact_match']*100:.2f}%",
            flush=True,
        )
        for ex in res["pdf_examples"]:
            print(f"    {ex['Franco']!r} -> {ex['Prediction']!r}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
