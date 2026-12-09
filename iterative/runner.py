"""Resumable state-machine experiment runner, verifier, and sealed held-out promoter."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from iterative.diagnose import diagnose_incumbent
from iterative.manifests import ITER_ROOT, MANIFEST_DIR, RUN_CONFIG_PATH, sha256_file, sha256_text
from iterative.scorer import paired_bootstrap_ci, score_predictions
from modeling.protected_spans import detect_protected_spans

EXPERIMENT_LOG_PATH = ITER_ROOT / "experiment_log.jsonl"
STATE_PATH = ITER_ROOT / "state.json"
ROUNDS_DIR = ITER_ROOT / "rounds"
HELDOUT_OUT_PATH = ITER_ROOT / "final_heldout_comparison.json"

SCORER_FILE = PROJECT / "iterative/scorer.py"


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def compute_experiment_fingerprint(
    parent_id: str,
    manifest_sha256: str,
    scorer_sha256: str,
    builder_ref: str,
    params: dict,
    code_hashes: dict[str, str],
    seed: int,
) -> str:
    payload = {
        "parent_id": parent_id,
        "manifest_sha256": manifest_sha256,
        "scorer_sha256": scorer_sha256,
        "builder_ref": builder_ref,
        "params": params,
        "code_hashes": code_hashes,
        "seed": seed,
    }
    return sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def load_completed_by_fingerprint(log_path: Path = EXPERIMENT_LOG_PATH) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not log_path.exists():
        return done
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        fp = rec.get("fingerprint")
        if fp and rec.get("status") in ("completed", "invalid"):
            done[fp] = rec
    return done


def _check_hard_gates(
    cand_pred_obj,
    manifest: dict,
    predictions: list[str],
    scores: dict,
    incumbent_scores: dict,
    regression_fn: Callable[[], bool] | None = None,
    max_model_size_mb: float = 500.0,
    artifact_paths: list[Path] | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    rows = manifest["rows"]

    if len(predictions) != len(rows) or any(p is None or not isinstance(p, str) for p in predictions):
        reasons.append("prediction_count_or_null_failure")

    # Sentinel leak check
    for idx, p in enumerate(predictions):
        if "⟦" in p or "⟧" in p or "\uE000" in p or "\uE001" in p:
            if "⟦" not in rows[idx]["Franco"] and "⟦" in p:
                reasons.append(f"leaked_placeholder_idx_{idx}")
                break
            if "\uE000" in p or "\uE001" in p:
                reasons.append(f"leaked_alt_placeholder_idx_{idx}")
                break

    # Single vs batch equivalence across up to 8 diverse passages
    sample_indices = sorted({0, min(5, len(rows) - 1), len(rows) // 2, len(rows) - 1})
    for idx in sample_indices:
        fr = rows[idx]["Franco"]
        single = cand_pred_obj.predict(fr) if hasattr(cand_pred_obj, "predict") else cand_pred_obj(fr)
        batch = (
            cand_pred_obj.predict_batch([fr])[0]
            if hasattr(cand_pred_obj, "predict_batch")
            else single
        )
        if single != batch or batch != predictions[idx]:
            reasons.append(f"single_batch_mismatch_idx_{idx}")
            break

    # Blank line / multiline preservation check via predict_submission layout invariant
    from predict_submission import _predict_multiline_chunk

    multi_src = "enta 3amel eh?\n\nhttps://example.com 50"
    ml_out = _predict_multiline_chunk([("check_1", multi_src)], cand_pred_obj)
    if len(ml_out) != 1 or len(ml_out[0][1].split("\n")) != 3 or ml_out[0][1].split("\n")[1] != "":
        reasons.append("multiline_blank_line_preservation_failed")

    # Protected span gates (no regression allowed vs incumbent)
    if scores["expected_copy_failures"] > incumbent_scores["expected_copy_failures"]:
        reasons.append(
            f"copy_failures_increased:{scores['expected_copy_failures']}>{incumbent_scores['expected_copy_failures']}"
        )
    if scores["false_protection_count"] > incumbent_scores["false_protection_count"]:
        reasons.append(
            f"false_protection_increased:{scores['false_protection_count']}>{incumbent_scores['false_protection_count']}"
        )

    if artifact_paths:
        total_mb = sum(p.stat().st_size for p in artifact_paths if p.exists()) / (1024 * 1024)
        if total_mb > max_model_size_mb:
            reasons.append(f"model_size_exceeded:{total_mb:.1f}MB>{max_model_size_mb}MB")

    if regression_fn is not None:
        try:
            ok = bool(regression_fn())
            if not ok:
                reasons.append("regression_tests_failed")
        except Exception as exc:
            reasons.append(f"regression_tests_exception:{exc}")

    return (len(reasons) == 0), reasons


def select_best_winner(
    candidates: list[dict],
    incumbent_scores: dict,
) -> dict | None:
    """Apply strict-improvement and deterministic Section 5 tie-breaking ordering."""
    inc_err = incumbent_scores["linguistic_char_errors"]
    eligible = [
        c
        for c in candidates
        if c["status"] == "completed"
        and c.get("gates_passed", False)
        and c["scores"]["linguistic_char_errors"] < inc_err
    ]
    if not eligible:
        return None
    eligible.sort(
        key=lambda c: (
            c["scores"]["linguistic_char_errors"],
            c["scores"]["full_char_errors"],
            c.get("changed_components_count", 1),
            c["candidate_id"],
        )
    )
    return eligible[0]


def evaluate_round_completion(
    results: list[dict],
    incumbent_scores: dict,
    round_idx: int,
    max_rounds: int,
) -> tuple[str, dict | None]:
    """Distinguish winner, tested-candidate plateau, blocked/incomplete, and budget exhausted."""
    unresolved = [
        r for r in results if r["status"] in ("queued", "running", "failed", "interrupted")
    ]
    if unresolved:
        return "blocked/incomplete", None

    winner = select_best_winner(results, incumbent_scores)
    if winner is not None:
        if round_idx >= max_rounds:
            return "budget_exhausted_with_winner", winner
        return "improved", winner

    return "tested-candidate plateau", None


def run_candidate(
    spec: dict,
    manifest: dict,
    incumbent_scores: dict,
    builder_fn: Callable[[dict], tuple[object, list[Path] | None]],
    round_dir: Path,
    log_path: Path = EXPERIMENT_LOG_PATH,
    scorer_sha256: str | None = None,
    code_hashes: dict[str, str] | None = None,
    max_retries: int = 1,
    regression_fn: Callable[[], bool] | None = None,
    max_model_size_mb: float = 500.0,
) -> dict:
    """Execute or resume a single experiment candidate with bounded retries & atomic logging."""
    s_hash = scorer_sha256 or sha256_file(SCORER_FILE)
    c_hashes = code_hashes or {}
    fp = compute_experiment_fingerprint(
        parent_id=spec["parent_id"],
        manifest_sha256=manifest["manifest_sha256"],
        scorer_sha256=s_hash,
        builder_ref=spec["builder_ref"],
        params=spec.get("params", {}),
        code_hashes=c_hashes,
        seed=spec["seed"],
    )

    completed_cache = load_completed_by_fingerprint(log_path)
    if fp in completed_cache:
        cached = dict(completed_cache[fp])
        cached["resumed_from_cache"] = True
        return cached

    cand_dir = round_dir / "candidates" / spec["candidate_id"]
    cand_dir.mkdir(parents=True, exist_ok=True)

    attempts = 0
    last_error = ""
    while attempts <= max_retries:
        attempts += 1
        t0 = time.monotonic()
        _append_jsonl(
            log_path,
            {
                "round_id": spec["round_id"],
                "candidate_id": spec["candidate_id"],
                "parent_id": spec["parent_id"],
                "fingerprint": fp,
                "hypothesis": spec["hypothesis"],
                "factor_changed": spec["factor_changed"],
                "status": "running",
                "attempt_count": attempts,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
        try:
            pred_obj, artifact_paths = builder_fn(spec)
            inputs = [r["Franco"] for r in manifest["rows"]]
            preds = (
                pred_obj.predict_batch(inputs)
                if hasattr(pred_obj, "predict_batch")
                else [pred_obj(s) for s in inputs]
            )
            use_det = bool(getattr(pred_obj, "use_protected_spans", False))
            det_rows = [
                ([sp.to_dict() for sp in detect_protected_spans(s)] if use_det else [])
                for s in inputs
            ]
            scores = score_predictions(manifest, preds, detected_spans_per_row=det_rows, keep_per_passage=False)
            gates_ok, gate_failures = _check_hard_gates(
                cand_pred_obj=pred_obj,
                manifest=manifest,
                predictions=preds,
                scores=scores,
                incumbent_scores=incumbent_scores,
                regression_fn=regression_fn,
                max_model_size_mb=max_model_size_mb,
                artifact_paths=artifact_paths,
            )
            elapsed = round(time.monotonic() - t0, 2)

            pred_path = cand_dir / "predictions.jsonl"
            tmp_p = pred_path.with_suffix(".jsonl.tmp")
            with tmp_p.open("w", encoding="utf-8") as pf:
                for row, p in zip(manifest["rows"], preds):
                    pf.write(json.dumps({"ID": row["ID"], "Prediction": p}, ensure_ascii=False) + "\n")
            tmp_p.replace(pred_path)

            delta_ling = scores["linguistic_char_errors"] - incumbent_scores["linguistic_char_errors"]
            delta_full = scores["full_char_errors"] - incumbent_scores["full_char_errors"]
            status = "completed" if gates_ok else "invalid"
            record = {
                "round_id": spec["round_id"],
                "candidate_id": spec["candidate_id"],
                "parent_id": spec["parent_id"],
                "fingerprint": fp,
                "hypothesis": spec["hypothesis"],
                "factor_changed": spec["factor_changed"],
                "params": spec.get("params", {}),
                "builder_ref": spec["builder_ref"],
                "changed_components_count": spec.get("changed_components_count", 1),
                "seed": spec["seed"],
                "manifest_sha256": manifest["manifest_sha256"],
                "scorer_sha256": s_hash,
                "code_hashes": c_hashes,
                "prediction_path": str(pred_path),
                "artifact_paths": [str(p) for p in (artifact_paths or [])],
                "status": status,
                "gates_passed": gates_ok,
                "gate_failures": gate_failures,
                "failure_reason": "" if gates_ok else ";".join(gate_failures),
                "attempt_count": attempts,
                "elapsed_seconds": elapsed,
                "scores": scores,
                "delta_linguistic_char_errors": delta_ling,
                "delta_full_char_errors": delta_full,
                "decision": (
                    "eligible_improvement"
                    if (gates_ok and delta_ling < 0)
                    else ("rejected_gate_failure" if not gates_ok else "rejected_no_strict_improvement")
                ),
            }
            _append_jsonl(log_path, record)
            return record
        except Exception as exc:
            last_error = str(exc)

    fail_record = {
        "round_id": spec["round_id"],
        "candidate_id": spec["candidate_id"],
        "parent_id": spec["parent_id"],
        "fingerprint": fp,
        "hypothesis": spec["hypothesis"],
        "factor_changed": spec["factor_changed"],
        "params": spec.get("params", {}),
        "builder_ref": spec["builder_ref"],
        "changed_components_count": spec.get("changed_components_count", 1),
        "seed": spec["seed"],
        "status": "failed",
        "gates_passed": False,
        "failure_reason": last_error,
        "attempt_count": attempts,
        "decision": "blocked_failure",
    }
    _append_jsonl(log_path, fail_record)
    return fail_record


def run_iterative_loop(
    tune_manifest: dict,
    initial_incumbent_id: str,
    initial_pred_fn: Callable[[], object],
    queue_generator_fn: Callable[[str, int, dict], list[dict]],
    builder_fn: Callable[[dict], tuple[object, list[Path] | None]],
    state_path: Path = STATE_PATH,
    log_path: Path = EXPERIMENT_LOG_PATH,
    rounds_dir: Path = ROUNDS_DIR,
    max_rounds: int = 4,
    max_retries: int = 1,
    seed: int = 261128,
    regression_fn: Callable[[], bool] | None = None,
) -> dict:
    """Explicit state machine: diagnose -> register finite queue -> execute -> promote/stop."""
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("status") in ("tested-candidate plateau", "budget exhausted"):
            return state
        incumbent_id = state["incumbent_id"]
        incumbent_scores = state["incumbent_scores"]
        start_round = state["current_round"]
    else:
        inc_obj = initial_pred_fn()
        baseline_diag = diagnose_incumbent(
            tune_manifest, inc_obj, round_id="round_01", out_dir=rounds_dir / "round_01", incumbent_id=initial_incumbent_id
        )
        incumbent_id = initial_incumbent_id
        incumbent_scores = baseline_diag["scores"]
        start_round = 1
        state = {
            "incumbent_id": incumbent_id,
            "incumbent_scores": incumbent_scores,
            "current_round": start_round,
            "status": "running",
            "history": [],
        }
        _atomic_write_json(state_path, state)

    for round_idx in range(start_round, max_rounds + 1):
        round_id = f"round_{round_idx:02d}"
        round_dir = rounds_dir / round_id
        diag_path = round_dir / "diagnosis.json"
        if diag_path.exists():
            diag = json.loads(diag_path.read_text(encoding="utf-8"))
        else:
            inc_obj, _ = builder_fn(
                {
                    "candidate_id": incumbent_id,
                    "round_id": round_id,
                    "parent_id": incumbent_id,
                    "builder_ref": incumbent_id,
                    "params": state.get("incumbent_params", {}),
                    "seed": seed,
                }
            )
            diag = diagnose_incumbent(
                tune_manifest, inc_obj, round_id=round_id, out_dir=round_dir, incumbent_id=incumbent_id
            )
            incumbent_scores = diag["scores"]

        queue_path = round_dir / "queue.json"
        if queue_path.exists():
            queue = json.loads(queue_path.read_text(encoding="utf-8"))
        else:
            queue = queue_generator_fn(round_id, round_idx, diag)
            _atomic_write_json(queue_path, {"round_id": round_id, "queue": queue})
            queue = queue
        if isinstance(queue, dict):
            queue = queue["queue"]

        results = []
        for spec in queue:
            res = run_candidate(
                spec=spec,
                manifest=tune_manifest,
                incumbent_scores=incumbent_scores,
                builder_fn=builder_fn,
                round_dir=round_dir,
                log_path=log_path,
                max_retries=max_retries,
                regression_fn=regression_fn,
            )
            results.append(res)

        outcome, winner = evaluate_round_completion(results, incumbent_scores, round_idx, max_rounds)
        round_summary = {
            "round_id": round_id,
            "starting_incumbent": incumbent_id,
            "starting_linguistic_errors": incumbent_scores["linguistic_char_errors"],
            "outcome": outcome,
            "winner_id": winner["candidate_id"] if winner else None,
            "winner_linguistic_errors": winner["scores"]["linguistic_char_errors"] if winner else None,
            "candidates": [
                {
                    "candidate_id": r["candidate_id"],
                    "status": r["status"],
                    "decision": r.get("decision"),
                    "linguistic_char_errors": r.get("scores", {}).get("linguistic_char_errors"),
                }
                for r in results
            ],
        }
        state["history"].append(round_summary)

        if outcome == "blocked/incomplete":
            state["status"] = "blocked/incomplete"
            state["current_round"] = round_idx
            _atomic_write_json(state_path, state)
            return state

        if winner is not None:
            incumbent_id = winner["candidate_id"]
            incumbent_scores = winner["scores"]
            state["incumbent_id"] = incumbent_id
            state["incumbent_scores"] = incumbent_scores
            state["incumbent_params"] = winner.get("params", {})
            if outcome == "budget_exhausted_with_winner":
                state["status"] = "budget exhausted"
                state["current_round"] = round_idx
                _atomic_write_json(state_path, state)
                return state
            state["current_round"] = round_idx + 1
            _atomic_write_json(state_path, state)
            continue

        state["status"] = "tested-candidate plateau"
        state["current_round"] = round_idx
        _atomic_write_json(state_path, state)
        return state

    state["status"] = "budget exhausted"
    _atomic_write_json(state_path, state)
    return state


def run_final_heldout(
    heldout_manifest_path: Path,
    state_path: Path,
    baseline_pred_fn: Callable[[], object],
    winner_pred_fn: Callable[[str], object],
    out_path: Path = HELDOUT_OUT_PATH,
    seed: int = 261128,
) -> dict:
    """Evaluate baseline vs final winning incumbent once on frozen 10k held-out split."""
    if not state_path.exists():
        raise RuntimeError("Missing runner state.json; tuning loop has not completed.")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("status") != "tested-candidate plateau":
        raise RuntimeError(
            f"Held-out evaluation refused unless status=='tested-candidate plateau' (got {state.get('status')!r})."
        )
    winner_id = state["incumbent_id"]
    if winner_id == "baseline_hybrid_final":
        res = {
            "decision": "retain_baseline_no_change",
            "reason": "Incumbent unchanged during tuning rounds; duplicate held-out comparison skipped.",
            "winner_id": winner_id,
        }
        _atomic_write_json(out_path, res)
        return res

    held_m = json.loads(heldout_manifest_path.read_text(encoding="utf-8"))
    inputs = [r["Franco"] for r in held_m["rows"]]

    base_obj = baseline_pred_fn()
    base_preds = base_obj.predict_batch(inputs) if hasattr(base_obj, "predict_batch") else [base_obj(s) for s in inputs]
    base_det = [
        ([sp.to_dict() for sp in detect_protected_spans(s)] if getattr(base_obj, "use_protected_spans", False) else [])
        for s in inputs
    ]
    base_res = score_predictions(held_m, base_preds, detected_spans_per_row=base_det)

    win_obj = winner_pred_fn(winner_id)
    win_preds = win_obj.predict_batch(inputs) if hasattr(win_obj, "predict_batch") else [win_obj(s) for s in inputs]
    win_det = [
        ([sp.to_dict() for sp in detect_protected_spans(s)] if getattr(win_obj, "use_protected_spans", False) else [])
        for s in inputs
    ]
    win_res = score_predictions(held_m, win_preds, detected_spans_per_row=win_det)

    boot = paired_bootstrap_ci(
        ref_ling_chars=[p["linguistic_ref_chars"] for p in base_res["per_passage"]],
        base_errs=[p["linguistic_char_errors"] for p in base_res["per_passage"]],
        cand_errs=[p["linguistic_char_errors"] for p in win_res["per_passage"]],
        seed=seed,
    )

    ling_improved = win_res["linguistic_char_errors"] < base_res["linguistic_char_errors"]
    copy_ok = win_res["expected_copy_failures"] <= base_res["expected_copy_failures"]
    false_prot_ok = win_res["false_protection_count"] <= base_res["false_protection_count"]
    promote = ling_improved and copy_ok and false_prot_ok

    base_res_summary = {k: v for k, v in base_res.items() if k != "per_passage"}
    win_res_summary = {k: v for k, v in win_res.items() if k != "per_passage"}

    report = {
        "winner_id": winner_id,
        "decision": "promote_winner" if promote else "rollback_to_hybrid_final",
        "gates": {
            "linguistic_strictly_decreased": ling_improved,
            "copy_failures_non_increasing": copy_ok,
            "false_protection_non_increasing": false_prot_ok,
        },
        "baseline_heldout": base_res_summary,
        "winner_heldout": win_res_summary,
        "deltas": {
            "linguistic_char_errors": win_res_summary["linguistic_char_errors"] - base_res_summary["linguistic_char_errors"],
            "linguistic_cer_abs": win_res_summary["linguistic_cer"] - base_res_summary["linguistic_cer"],
            "full_char_errors": win_res_summary["full_char_errors"] - base_res_summary["full_char_errors"],
            "full_cer_abs": win_res_summary["full_cer"] - base_res_summary["full_cer"],
            "wer_abs": win_res_summary["wer"] - base_res_summary["wer"],
            "expected_copy_failures": win_res_summary["expected_copy_failures"] - base_res_summary["expected_copy_failures"],
            "false_protection_count": win_res_summary["false_protection_count"] - base_res_summary["false_protection_count"],
        },
        "bootstrap_ci": boot,
    }
    _atomic_write_json(out_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose-baseline", action="store_true", help="Run baseline evaluation and Round 1 diagnosis on tune_1k_manifest.")
    args = parser.parse_args()
    if args.diagnose_baseline:
        from modeling.models.hybrid_decoder import HybridTransliterator

        tune_m = json.loads((MANIFEST_DIR / "tune_1k_manifest.json").read_text(encoding="utf-8"))
        hyb = HybridTransliterator.load()
        diag = diagnose_incumbent(
            tune_m, hyb, round_id="round_01", out_dir=ROUNDS_DIR / "round_01", incumbent_id="baseline_hybrid_final"
        )
        # Reproducibility check: run first 50 passages again and verify identical errors
        sub_m = {**tune_m, "rows": tune_m["rows"][:50]}
        sub_preds1 = hyb.predict_batch([r["Franco"] for r in sub_m["rows"]])
        sub_preds2 = hyb.predict_batch([r["Franco"] for r in sub_m["rows"]])
        s1 = score_predictions(sub_m, sub_preds1, keep_per_passage=False)
        s2 = score_predictions(sub_m, sub_preds2, keep_per_passage=False)
        assert s1["linguistic_char_errors"] == s2["linguistic_char_errors"], "Baseline reproducibility mismatch!"
        state = {
            "incumbent_id": "baseline_hybrid_final",
            "incumbent_scores": diag["scores"],
            "current_round": 1,
            "status": "diagnosed_ready_for_round_01",
            "reproducibility_50_ling_errors": s1["linguistic_char_errors"],
            "history": [],
        }
        _atomic_write_json(STATE_PATH, state)
        print(json.dumps({
            "scores": diag["scores"],
            "oracle_candidate_coverage": diag["oracle_candidate_coverage"],
            "error_groups": {
                k: {"passages": v["passage_count"], "ling_errs": v["linguistic_char_errors"], "share": round(v["share_of_linguistic_errors"], 4)}
                for k, v in diag["error_groups"].items()
            },
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
