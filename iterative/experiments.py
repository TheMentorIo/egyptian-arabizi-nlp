"""Registered iterative experiment queues, candidate builders, and held-out promoter."""
import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from iterative.manifests import ITER_ROOT, MANIFEST_DIR, RUN_CONFIG_PATH, SNAPSHOT_DIR, sha256_file
from iterative.reranker import LinearContextualReranker, RERANKER_OUT_DEFAULT
from iterative.runner import (
    EXPERIMENT_LOG_PATH,
    HELDOUT_OUT_PATH,
    ROUNDS_DIR,
    STATE_PATH,
    run_final_heldout,
    run_iterative_loop,
)
from modeling.models.hybrid_decoder import HybridTransliterator
from modeling.models.statistical_lm import StatisticalLMTransliterator
from modeling.train_neural import NeuralSentenceTransliterator

BASELINE_SNAPSHOT = SNAPSHOT_DIR / "baseline_hybrid_final"
PROD_HYBRID_CFG = PROJECT / "results/models/hybrid_config.json"
PROD_RERANKER = PROJECT / "results/models/reranker_v1.json"

_READONLY_CACHE: dict[str, object] = {}


def _get_base_components():
    if "stat" not in _READONLY_CACHE:
        base_cfg = json.loads((BASELINE_SNAPSHOT / "hybrid_config.json").read_text(encoding="utf-8"))
        stat = StatisticalLMTransliterator.load(BASELINE_SNAPSHOT / "statistical_lm.pkl.gz")
        rnn = NeuralSentenceTransliterator.from_checkpoint(BASELINE_SNAPSHOT / "rnn_context_best.pt")
        trans = NeuralSentenceTransliterator.from_checkpoint(BASELINE_SNAPSHOT / "transformer_context_best.pt")
        _READONLY_CACHE["base_cfg"] = base_cfg
        _READONLY_CACHE["stat"] = stat
        _READONLY_CACHE["rnn"] = rnn
        _READONLY_CACHE["trans"] = trans
    return (
        copy.deepcopy(_READONLY_CACHE["base_cfg"]),
        _READONLY_CACHE["stat"],
        _READONLY_CACHE["rnn"],
        _READONLY_CACHE["trans"],
    )


def build_candidate_from_spec(spec: dict) -> tuple[HybridTransliterator, list[Path] | None]:
    base_cfg, shared_stat, shared_rnn, shared_trans = _get_base_components()
    cfg = dict(base_cfg)
    cfg.update(spec.get("params", {}))

    # Shallow-clone stat so lambda_lm changes never mutate other candidates
    stat = copy.copy(shared_stat)
    stat.lambda_lm = float(cfg.get("lambda_lm", 0.06))

    reranker = None
    artifacts = [
        BASELINE_SNAPSHOT / "statistical_lm.pkl.gz",
        BASELINE_SNAPSHOT / "rnn_context_best.pt",
        BASELINE_SNAPSHOT / "transformer_context_best.pt",
    ]
    reranker_str = cfg.get("reranker_path")
    if reranker_str and Path(reranker_str).exists():
        r_path = Path(reranker_str)
        reranker = LinearContextualReranker.load(r_path)
        artifacts.append(r_path)

    hyb = HybridTransliterator(
        stat_model=stat,
        neural_model=shared_rnn,
        lambda_neural=float(cfg.get("lambda_neural", 0.15)),
        ambig_thresh=float(cfg.get("ambig_thresh", 0.94)),
        trans_model=shared_trans,
        lambda_trans=float(cfg.get("lambda_trans", 0.12)),
        enable_repair=bool(cfg.get("enable_repair", True)),
        repair_lm_weight=float(cfg.get("repair_lm_weight", 0.40)),
        repair_margin=float(cfg.get("repair_margin", 0.45)),
        use_protected_spans=bool(cfg.get("use_protected_spans", False)),
        beam_width=int(cfg.get("beam_width", 8)),
        dual_neural_oov=bool(cfg.get("dual_neural_oov", False)),
        oov_char_topk=int(cfg.get("oov_char_topk", 2)),
        repair_cand_limit=int(cfg.get("repair_cand_limit", 5)),
        ambig_neural_oov_rescue=bool(cfg.get("ambig_neural_oov_rescue", False)),
        reranker=reranker,
    )
    return hyb, artifacts


def _code_hashes() -> dict[str, str]:
    tracked = [
        PROJECT / "modeling/protected_spans.py",
        PROJECT / "modeling/features.py",
        PROJECT / "modeling/models/statistical_lm.py",
        PROJECT / "modeling/models/hybrid_decoder.py",
        PROJECT / "modeling/models/repair_stage.py",
        PROJECT / "iterative/reranker.py",
    ]
    return {str(p.relative_to(PROJECT)): sha256_file(p) for p in tracked}


def _factor_catalog() -> dict[str, dict]:
    return {
        "protected_spans": {
            "hypothesis": "Mask and restore URLs/emails/dates/times/numbers via shared protected-span detector to eliminate exact-copy failures and adjacent linguistic edits.",
            "factor_changed": "use_protected_spans=True",
            "delta_params": {"use_protected_spans": True},
            "builder_ref": "protected_spans_copy",
        },
        "reranker_linear": {
            "hypothesis": "Replace hand-tuned Pass B repair weights with a train-only pairwise contextual linear reranker (prioritized since oracle candidate coverage is 67.47% >= 50%).",
            "factor_changed": "reranker_v1 + repair_cand_limit=6 + repair_margin=0.15",
            "delta_params": {
                "reranker_path": str(RERANKER_OUT_DEFAULT),
                "repair_cand_limit": 6,
                "repair_margin": 0.15,
            },
            "builder_ref": "contextual_reranker",
        },
        "dual_neural_oov": {
            "hypothesis": "Generate OOV transliterations with both RNN and Transformer greedy decoders plus top-4 hierarchical char candidates to fix candidate-generation errors.",
            "factor_changed": "dual_neural_oov=True + oov_char_topk=4",
            "delta_params": {"dual_neural_oov": True, "oov_char_topk": 4},
            "builder_ref": "char_transducer_oov",
        },
        "wide_beam_ambig": {
            "hypothesis": "Expand Viterbi beam_width=12 and raise ambig_thresh=0.98 so borderline ambiguous words receive contextual neural scoring.",
            "factor_changed": "beam_width=12 + ambig_thresh=0.98",
            "delta_params": {"beam_width": 12, "ambig_thresh": 0.98},
            "builder_ref": "decoder_search",
        },
        "repair_depth": {
            "hypothesis": "Strengthen bidirectional trigram repair weight (0.55), lower switch threshold (margin=0.35), and consider top-6 lexicon candidates in Pass B.",
            "factor_changed": "repair_lm_weight=0.55 + repair_margin=0.35 + repair_cand_limit=6",
            "delta_params": {
                "repair_lm_weight": 0.55,
                "repair_margin": 0.35,
                "repair_cand_limit": 6,
            },
            "builder_ref": "repair_tuning",
        },
        "reranker_margin_0": {
            "hypothesis": "Allow Pass B contextual linear reranker to switch candidates on any positive confidence gain (repair_margin=0.0 vs 0.15).",
            "factor_changed": "repair_margin=0.0",
            "delta_params": {"repair_margin": 0.0},
            "builder_ref": "contextual_reranker",
        },
        "reranker_margin_035": {
            "hypothesis": "Require stronger Pass B reranker margin (repair_margin=0.35 vs 0.15) to curb over-corrections.",
            "factor_changed": "repair_margin=0.35",
            "delta_params": {"repair_margin": 0.35},
            "builder_ref": "contextual_reranker",
        },
        "neural_weight_up": {
            "hypothesis": "Increase relative neural beam weights (lambda_neural=0.25, lambda_trans=0.20) for stronger contextual disambiguation in Pass A.",
            "factor_changed": "lambda_neural=0.25 + lambda_trans=0.20",
            "delta_params": {"lambda_neural": 0.25, "lambda_trans": 0.20},
            "builder_ref": "decoder_search",
        },
        "ambig_neural_oov_rescue": {
            "hypothesis": "Inject greedy RNN neural predictions into ambiguous lexicon candidate sets when top lexicon prob < exp(-0.6) to fix missing lexicon spellings.",
            "factor_changed": "ambig_neural_oov_rescue=True",
            "delta_params": {"ambig_neural_oov_rescue": True},
            "builder_ref": "char_transducer_oov",
        },
        "lm_weight_up": {
            "hypothesis": "Increase Arabic bigram LM weight in Pass A Viterbi (lambda_lm=0.10 vs 0.06) to improve multi-word contextual cohesion.",
            "factor_changed": "lambda_lm=0.10",
            "delta_params": {"lambda_lm": 0.10},
            "builder_ref": "decoder_search",
        },
    }


def _incumbent_params_and_applied(state_path: Path) -> tuple[dict, set[str]]:
    base_cfg, _, _, _ = _get_base_components()
    if not state_path.exists():
        return base_cfg, set()
    state = json.loads(state_path.read_text(encoding="utf-8"))
    inc_id = state.get("incumbent_id", "baseline_hybrid_final")
    if inc_id == "baseline_hybrid_final":
        return base_cfg, set()
    # Recover cumulative applied factor keys & params from logged winner record
    applied: set[str] = set()
    params = dict(base_cfg)
    for rnd in state.get("history", []):
        wid = rnd.get("winner_id")
        if wid:
            wid_key = wid.split("_", 1)[1] if "_" in wid else wid
            if wid_key in _factor_catalog():
                applied.add(wid_key)
    if EXPERIMENT_LOG_PATH.exists():
        for line in reversed(EXPERIMENT_LOG_PATH.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("candidate_id") == inc_id and rec.get("status") == "completed":
                params = dict(rec.get("params", params))
                break
    return params, applied


def generate_round_queue(round_id: str, round_idx: int, diagnosis: dict) -> list[dict]:
    del diagnosis
    run_cfg = json.loads(RUN_CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(run_cfg["seed"])
    state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else {}
    inc_id = state.get("incumbent_id", "baseline_hybrid_final")
    inc_params, applied = _incumbent_params_and_applied(STATE_PATH)

    catalog = _factor_catalog()
    order = [
        "protected_spans",
        "reranker_linear",
        "dual_neural_oov",
        "wide_beam_ambig",
        "repair_depth",
        "reranker_margin_0",
        "reranker_margin_035",
        "neural_weight_up",
        "ambig_neural_oov_rescue",
        "lm_weight_up",
    ]
    queue: list[dict] = []
    for f_key in order:
        if f_key in applied:
            continue
        if f_key in ("reranker_margin_0", "reranker_margin_035") and (
            "reranker_margin_0" in applied or "reranker_margin_035" in applied
        ):
            continue
        # repair_depth and reranker_linear target the same Pass B scorer once reranker is already active
        if f_key == "repair_depth" and "reranker_linear" in applied:
            continue
        if f_key == "reranker_linear" and "repair_depth" in applied:
            # Allow reranker even if repair_depth won earlier, resetting linear hand-weights cleanly
            pass
        f_meta = catalog[f_key]
        cand_params = dict(inc_params)
        cand_params.update(f_meta["delta_params"])
        cid = f"r{round_idx}_{f_key}"
        queue.append(
            {
                "round_id": round_id,
                "candidate_id": cid,
                "parent_id": inc_id,
                "hypothesis": f_meta["hypothesis"],
                "factor_changed": f_meta["factor_changed"],
                "params": cand_params,
                "builder_ref": f_meta["builder_ref"],
                "changed_components_count": 1,
                "seed": seed,
            }
        )
    return queue


def _regression_gate_fast() -> bool:
    cmd = [
        sys.executable,
        "-m",
        "unittest",
        "tests.test_protected_spans",
        "tests.test_iterative_scorer",
        "tests.test_repair_stage",
        "tests.test_statistical_lm",
    ]
    res = subprocess.run(cmd, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return res.returncode == 0


def run_all_rounds() -> dict:
    run_cfg = json.loads(RUN_CONFIG_PATH.read_text(encoding="utf-8"))
    tune_m = json.loads((MANIFEST_DIR / "tune_1k_manifest.json").read_text(encoding="utf-8"))
    seed = int(run_cfg["seed"])
    max_rounds = int(run_cfg["max_rounds"])
    max_retries = int(run_cfg["max_retries_per_experiment"])

    def _init_pred():
        hyb, _ = build_candidate_from_spec({"params": {}})
        return hyb

    # Convert pre-diagnosis state into live runner state if needed
    if STATE_PATH.exists():
        st = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if st.get("status") == "diagnosed_ready_for_round_01":
            st["status"] = "running"
            STATE_PATH.write_text(json.dumps(st, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return run_iterative_loop(
        tune_manifest=tune_m,
        initial_incumbent_id="baseline_hybrid_final",
        initial_pred_fn=_init_pred,
        queue_generator_fn=generate_round_queue,
        builder_fn=build_candidate_from_spec,
        state_path=STATE_PATH,
        log_path=EXPERIMENT_LOG_PATH,
        rounds_dir=ROUNDS_DIR,
        max_rounds=max_rounds,
        max_retries=max_retries,
        seed=seed,
        regression_fn=_regression_gate_fast,
    )


def finalize_heldout_and_promote() -> dict:
    run_cfg = json.loads(RUN_CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(run_cfg["seed"])

    def _baseline_pred():
        hyb, _ = build_candidate_from_spec({"params": {}})
        return hyb

    def _winner_pred(winner_id: str):
        win_params, _ = _incumbent_params_and_applied(STATE_PATH)
        hyb, _ = build_candidate_from_spec({"candidate_id": winner_id, "params": win_params})
        return hyb

    res = run_final_heldout(
        heldout_manifest_path=MANIFEST_DIR / "heldout_10k_manifest.json",
        state_path=STATE_PATH,
        baseline_pred_fn=_baseline_pred,
        winner_pred_fn=_winner_pred,
        out_path=HELDOUT_OUT_PATH,
        seed=seed,
    )

    if res.get("decision") == "promote_winner":
        win_params, _ = _incumbent_params_and_applied(STATE_PATH)
        win_snap_dir = SNAPSHOT_DIR / "winner"
        win_snap_dir.mkdir(parents=True, exist_ok=True)
        promoted_cfg = json.loads((BASELINE_SNAPSHOT / "hybrid_config.json").read_text(encoding="utf-8"))
        promoted_cfg.update(win_params)
        if promoted_cfg.get("reranker_path") and Path(promoted_cfg["reranker_path"]).exists():
            shutil.copy2(promoted_cfg["reranker_path"], PROD_RERANKER)
            shutil.copy2(promoted_cfg["reranker_path"], win_snap_dir / PROD_RERANKER.name)
            promoted_cfg["reranker_path"] = str(PROD_RERANKER)
        # Keep model paths anchored to results/models/
        promoted_cfg["neural_ckpt"] = str(PROJECT / "results/models/rnn_context_best.pt")
        promoted_cfg["trans_ckpt"] = str(PROJECT / "results/models/transformer_context_best.pt")

        for target_cfg in (PROD_HYBRID_CFG, win_snap_dir / "hybrid_config.json"):
            tmp = target_cfg.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(promoted_cfg, indent=2) + "\n", encoding="utf-8")
            tmp.replace(target_cfg)

    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Execute resumable iterative rounds until stopping criteria.")
    parser.add_argument("--final-heldout", action="store_true", help="Run sealed 10k held-out comparison after plateau.")
    args = parser.parse_args()
    if args.run:
        st = run_all_rounds()
        print(json.dumps({
            "status": st["status"],
            "incumbent_id": st["incumbent_id"],
            "incumbent_scores": st["incumbent_scores"],
            "history": st["history"],
        }, ensure_ascii=False, indent=2))
    elif args.final_heldout:
        res = finalize_heldout_and_promote()
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
