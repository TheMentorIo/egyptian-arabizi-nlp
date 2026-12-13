"""Unit and end-to-end integration tests for unified main.py & pipeline orchestrator."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from pipeline.config import load_config, resolve_path
from pipeline.stages import run_all, run_evaluate, run_predict, run_prepare, run_train
from pipeline.state import PipelineState, detect_disk_artifacts, is_stage_ready


class PipelineTests(unittest.TestCase):
    def test_load_config_and_state_transitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_config(base_dir=root)
            self.assertEqual(cfg["default_model"], "sentence_transformer")
            self.assertEqual(cfg["fallback_model"], "hybrid_final")
            self.assertEqual(resolve_path(cfg, "models_dir"), root / "results/models")

            st_path = resolve_path(cfg, "state_file")
            state = PipelineState(st_path)
            state.mark_running("prepare", {"target": "sentence_transformer"})
            self.assertEqual(PipelineState(st_path).get_stage("prepare")["status"], "running")

            state.mark_completed("prepare", artifacts=["a.tsv.gz"], summary={"rows": 10}, elapsed_seconds=0.5)
            reloaded = PipelineState(st_path)
            self.assertEqual(reloaded.get_stage("prepare")["status"], "completed")
            self.assertEqual(reloaded.get_stage("prepare")["summary"]["rows"], 10)
            self.assertFalse(is_stage_ready(cfg, "clean"))

    def test_end_to_end_synthetic_workflow_in_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs_dir = root / "results/pairs_v2"
            pairs_dir.mkdir(parents=True, exist_ok=True)

            sample_rows = [
                ("1", "enta 3amel eh", "أنت عامل إيه", "1", "0.99", "eq"),
                ("2", "el gaw gamil gedan", "الجو جميل جداً", "1", "0.98", "eq"),
                ("3", "ana raye7 el shoghl", "أنا رايح الشغل", "1", "0.97", "eq"),
                ("4", "ana b7eb el shoghl el gamil gedan https://example.com bokra el sob7", "أنا بحب الشغل المصري الجميل جداً وعايز أزور https://example.com بكرة الصبح بدري مع كل أصحابي", "1", "0.99", "eq"),
                ("5", "da kalam kwayes awi", "ده كلام كويس أوي", "1", "0.96", "eq"),
                ("6", "ana 3ayz aroo7 el gam3a", "أنا عايز أروح الجامعة", "1", "0.99", "eq"),
            ] * 8

            with (pairs_dir / "train.tsv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, delimiter="\t", lineterminator="\n")
                w.writerow(["ID", "Franco", "Egyptian", "tier", "sim", "source"])
                for idx, row in enumerate(sample_rows):
                    w.writerow([str(idx + 1), row[1], row[2], row[3], row[4], row[5]])

            with (pairs_dir / "dev_tune_1k.tsv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, delimiter="\t", lineterminator="\n")
                w.writerow(["ID", "Franco", "Egyptian", "tier", "sim", "source"])
                for idx, row in enumerate(sample_rows[:4]):
                    w.writerow([str(1000 + idx), row[1], row[2], row[3], row[4], row[5]])

            cfg = load_config(base_dir=root)
            cfg["prepare"]["min_sim"] = 0.85
            cfg["prepare"]["max_rows"] = 48

            # Stage 2: Prepare
            prep = run_prepare(cfg, target="sentence_transformer", force=True)
            self.assertEqual(prep["sentence_transformer"]["kept_rows"], 48)
            self.assertTrue(detect_disk_artifacts(cfg)["prepare_sentence"]["ready"])

            # Stage 3: Train tiny model for 2 steps
            tr = run_train(cfg, target="sentence_transformer", resume=False, small=True, max_steps=2, force=True)
            self.assertEqual(tr["sentence_transformer"]["global_step"], 2)
            self.assertTrue(detect_disk_artifacts(cfg)["train_sentence_transformer"]["ready"])

            # Stage 4: Evaluate
            ev = run_evaluate(cfg, model="sentence_transformer", include_10k=False)
            self.assertIn("dev_tune_1k", ev["benchmarks"])
            self.assertTrue((resolve_path(cfg, "experiments_dir") / "pipeline_eval.json").exists())

            # Stage 5: Single sentence + Batch CSV Predict
            single = run_predict(cfg, text="visit https://example.com bokra", model="sentence_transformer")
            self.assertIsInstance(single, str)
            self.assertNotIn("⟦", single)

            in_csv = root / "test.csv"
            out_csv = root / "sub.csv"
            with in_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["ID", "Franco"])
                w.writerow(["10", "enta 3amel eh"])
                w.writerow(["11", "visit https://example.com bokra\n\nline two"])
            sub_stats = run_predict(cfg, input_csv=in_csv, output_csv=out_csv, model="sentence_transformer", resume=False)
            self.assertEqual(sub_stats["output_rows"], 2)
            self.assertTrue(out_csv.exists())

            # Dry-run `all` checks clean state & recognizes prepared/trained stages
            plan_res = run_all(cfg, target="sentence_transformer", dry_run=True)
            by_stage = {p["stage"]: p for p in plan_res["plan"]}
            self.assertTrue(by_stage["prepare"]["ready"])
            self.assertTrue(by_stage["train"]["ready"])
            self.assertTrue(by_stage["evaluate"]["ready"])

    def test_main_cli_status_help_and_dry_run(self):
        help_res = subprocess.run(
            [sys.executable, "main.py", "--help"],
            cwd=PROJECT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.assertEqual(help_res.returncode, 0)
        for cmd in ("status", "all", "clean", "prepare", "train", "evaluate", "predict", "demo"):
            self.assertIn(cmd, help_res.stdout)

        st_res = subprocess.run(
            [sys.executable, "main.py", "status"],
            cwd=PROJECT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.assertEqual(st_res.returncode, 0)
        self.assertIn("Default model:", st_res.stdout)

        dry_res = subprocess.run(
            [sys.executable, "main.py", "all", "--resume", "--dry-run"],
            cwd=PROJECT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.assertEqual(dry_res.returncode, 0)
        parsed = json.loads(dry_res.stdout)
        self.assertTrue(parsed["dry_run"])
        self.assertEqual(len(parsed["plan"]), 4)


if __name__ == "__main__":
    unittest.main()
