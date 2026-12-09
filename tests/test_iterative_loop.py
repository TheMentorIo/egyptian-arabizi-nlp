import json
import tempfile
import unittest
from pathlib import Path

from iterative.runner import run_final_heldout, run_iterative_loop


class _DummyPred:
    def __init__(self, mapping: dict[str, str], use_protected_spans: bool = True):
        self.mapping = mapping
        self.use_protected_spans = use_protected_spans

    def predict(self, s: str) -> str:
        return self.mapping.get(s, s)

    def predict_batch(self, xs: list[str], batch_size: int = 256) -> list[str]:
        del batch_size
        return [self.predict(x) for x in xs]


class IterativeLoopStateMachineTests(unittest.TestCase):
    def _dummy_manifest(self):
        return {
            "manifest_sha256": "dummy_tune_sha",
            "row_count": 2,
            "rows": [
                {
                    "idx": 0,
                    "ID": "1",
                    "Franco": "ana mesh fahm 2020",
                    "Egyptian": "أنا مش فاهم 2020",
                    "expected_protected_spans": [
                        {"span_id": 0, "kind": "number", "start": 14, "end": 18, "text": "2020"}
                    ],
                    "ref_protected_ranges": [[13, 17]],
                },
                {
                    "idx": 1,
                    "ID": "2",
                    "Franco": "enta 3amel eh",
                    "Egyptian": "أنت عامل إيه",
                    "expected_protected_spans": [],
                    "ref_protected_ranges": [],
                },
            ],
        }

    def _base_spec(self, round_id: str, cid: str, parent: str, ref: str):
        return {
            "round_id": round_id,
            "candidate_id": cid,
            "parent_id": parent,
            "hypothesis": f"test {cid}",
            "factor_changed": ref,
            "params": {},
            "builder_ref": ref,
            "changed_components_count": 1,
            "seed": 261128,
        }

    def test_early_fail_later_win_tie_copy_gate_resume_and_heldout_seal(self):
        manifest = self._dummy_manifest()
        heldout_called = False

        def _base_pred():
            return _DummyPred({"ana mesh fahm 2020": "أنا مش فهم 2020", "enta 3amel eh": "انت عامل إيه"})

        def _builder(spec):
            ref = spec["builder_ref"]
            if ref == "worse":
                return _DummyPred({"ana mesh fahm 2020": "أنا مس فهم 2020", "enta 3amel eh": "انت عامل إيه"}), None
            if ref == "tie":
                return _base_pred(), None
            if ref == "copy_violation":
                # Improves linguistic word ('فاهم') but breaks protected span '2020' -> rejected!
                return _DummyPred({"ana mesh fahm 2020": "أنا مش فاهم ٢٠٢٠", "enta 3amel eh": "أنت عامل إيه"}), None
            if ref == "winner_1":
                return _DummyPred({"ana mesh fahm 2020": "أنا مش فاهم 2020", "enta 3amel eh": "انت عامل إيه"}), None
            if ref == "baseline_hybrid_final":
                return _base_pred(), None
            return _DummyPred({"ana mesh fahm 2020": "أنا مش فاهم 2020", "enta 3amel eh": "انت عامل إيه"}), None

        call_counts: dict[str, int] = {}

        def _queue_fn(round_id: str, round_idx: int, diag: dict):
            del diag
            if round_idx == 1:
                return [
                    self._base_spec(round_id, "c_worse", "baseline_hybrid_final", "worse"),
                    self._base_spec(round_id, "c_copy_fail", "baseline_hybrid_final", "copy_violation"),
                    self._base_spec(round_id, "c_tie", "baseline_hybrid_final", "tie"),
                    self._base_spec(round_id, "c_win", "baseline_hybrid_final", "winner_1"),
                ]
            return [
                self._base_spec(round_id, "c_r2_tie", "c_win", "winner_1"),
            ]

        def _wrapped_builder(spec):
            call_counts[spec["candidate_id"]] = call_counts.get(spec["candidate_id"], 0) + 1
            return _builder(spec)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            state_path = tmp_p / "state.json"
            log_path = tmp_p / "log.jsonl"
            rounds_dir = tmp_p / "rounds"

            final_state = run_iterative_loop(
                tune_manifest=manifest,
                initial_incumbent_id="baseline_hybrid_final",
                initial_pred_fn=_base_pred,
                queue_generator_fn=_queue_fn,
                builder_fn=_wrapped_builder,
                state_path=state_path,
                log_path=log_path,
                rounds_dir=rounds_dir,
                max_rounds=4,
                max_retries=0,
            )
            self.assertFalse(heldout_called)
            self.assertEqual(final_state["status"], "tested-candidate plateau")
            self.assertEqual(final_state["incumbent_id"], "c_win")
            self.assertEqual(len(final_state["history"]), 2)
            # Round 1 rejected c_copy_fail (invalid) and picked c_win
            r1_cands = {c["candidate_id"]: c for c in final_state["history"][0]["candidates"]}
            self.assertEqual(r1_cands["c_copy_fail"]["status"], "invalid")
            self.assertEqual(r1_cands["c_tie"]["decision"], "rejected_no_strict_improvement")
            self.assertEqual(final_state["history"][0]["winner_id"], "c_win")

            # Resuming after plateau returns immediately without re-running completed experiments
            prev_calls = dict(call_counts)
            resumed = run_iterative_loop(
                tune_manifest=manifest,
                initial_incumbent_id="baseline_hybrid_final",
                initial_pred_fn=_base_pred,
                queue_generator_fn=_queue_fn,
                builder_fn=_wrapped_builder,
                state_path=state_path,
                log_path=log_path,
                rounds_dir=rounds_dir,
                max_rounds=4,
            )
            self.assertEqual(call_counts, prev_calls)
            self.assertEqual(resumed["status"], "tested-candidate plateau")

            # Verify held-out promotion runs cleanly after plateau
            held_p = tmp_p / "heldout.json"
            held_p.write_text(json.dumps(manifest), encoding="utf-8")
            held_res = run_final_heldout(
                heldout_manifest_path=held_p,
                state_path=state_path,
                baseline_pred_fn=_base_pred,
                winner_pred_fn=lambda wid: _builder({"builder_ref": "winner_1"})[0],
                out_path=tmp_p / "final_heldout.json",
                seed=261128,
            )
            self.assertEqual(held_res["decision"], "promote_winner")
            self.assertLess(held_res["deltas"]["linguistic_char_errors"], 0)

    def test_blocked_incomplete_and_budget_exhausted_and_heldout_refusal(self):
        manifest = self._dummy_manifest()

        def _base_pred():
            return _DummyPred({"ana mesh fahm 2020": "أنا مش فهم 2020", "enta 3amel eh": "انت عامل إيه"})

        def _fail_builder(spec):
            raise RuntimeError("transient error")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            st_fail = run_iterative_loop(
                tune_manifest=manifest,
                initial_incumbent_id="baseline_hybrid_final",
                initial_pred_fn=_base_pred,
                queue_generator_fn=lambda rid, ridx, d: [
                    self._base_spec(rid, "c_fail", "baseline_hybrid_final", "fail")
                ],
                builder_fn=_fail_builder,
                state_path=tmp_p / "state_fail.json",
                log_path=tmp_p / "log_fail.jsonl",
                rounds_dir=tmp_p / "rounds_fail",
                max_rounds=3,
                max_retries=1,
            )
            self.assertEqual(st_fail["status"], "blocked/incomplete")
            # Heldout must refuse when blocked/incomplete
            held_p = tmp_p / "held.json"
            held_p.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_final_heldout(
                    heldout_manifest_path=held_p,
                    state_path=tmp_p / "state_fail.json",
                    baseline_pred_fn=_base_pred,
                    winner_pred_fn=lambda _: _base_pred(),
                )

            # Budget exhaustion when winning hits max_rounds=1
            st_budget = run_iterative_loop(
                tune_manifest=manifest,
                initial_incumbent_id="baseline_hybrid_final",
                initial_pred_fn=_base_pred,
                queue_generator_fn=lambda rid, ridx, d: [
                    self._base_spec(rid, "c_win", "baseline_hybrid_final", "win")
                ],
                builder_fn=lambda spec: (
                    _DummyPred({"ana mesh fahm 2020": "أنا مش فاهم 2020", "enta 3amel eh": "انت عامل إيه"}),
                    None,
                ),
                state_path=tmp_p / "state_bud.json",
                log_path=tmp_p / "log_bud.jsonl",
                rounds_dir=tmp_p / "rounds_bud",
                max_rounds=1,
                max_retries=0,
            )
            self.assertEqual(st_budget["status"], "budget exhausted")
