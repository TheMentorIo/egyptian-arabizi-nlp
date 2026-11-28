import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import demo.app as demo_app
from predict_submission import generate_submission


class _MockBatchPredictor:
    def predict_batch(self, sentences: list[str], batch_size: int = 256) -> list[str]:
        return [f"AR({s})" for s in sentences]


class DeliverablesTests(unittest.TestCase):
    def test_submission_multiline_and_resume_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_csv = root / "test.csv"
            out_fresh = root / "sub_fresh.csv"
            out_resume = root / "sub_resume.csv"

            rows = [
                {"ID": "10", "Franco": "ana 3ayz\n\nel gam3a"},
                {"ID": "20", "Franco": "enta 3amel eh?"},
                {"ID": "30", "Franco": "momken tesa3edny?"},
                {"ID": "40", "Franco": "line one\nline two"},
                {"ID": "50", "Franco": "keda keda"},
            ]
            with in_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["ID", "Franco"])
                w.writeheader()
                w.writerows(rows)

            mock_pred = _MockBatchPredictor()
            stats_fresh = generate_submission(
                in_csv, out_fresh, chunk_size=2, resume=False, predictor_override=mock_pred
            )
            self.assertEqual(stats_fresh["input_rows"], 5)
            self.assertEqual(stats_fresh["output_rows"], 5)
            self.assertEqual(stats_fresh["empty_outputs"], 0)

            # Simulate interrupted run: pre-create chunk_0000 shard with keep_shards=True logic
            shards_dir = out_resume.parent / f"{out_resume.name}.shards"
            shards_dir.mkdir(parents=True)
            with (shards_dir / "chunk_0000.csv").open("w", encoding="utf-8", newline="") as sf:
                sw = csv.writer(sf)
                sw.writerow(["ID", "Egyptian"])
                sw.writerow(["10", "AR(ana 3ayz)\n\nAR(el gam3a)"])
                sw.writerow(["20", "AR(enta 3amel eh?)"])
            (shards_dir / "chunk_0000.done").write_text("ok\n", encoding="utf-8")

            generate_submission(
                in_csv, out_resume, chunk_size=2, resume=True, predictor_override=mock_pred
            )
            self.assertEqual(
                out_fresh.read_text(encoding="utf-8"),
                out_resume.read_text(encoding="utf-8"),
            )
            with out_fresh.open(encoding="utf-8", newline="") as f:
                out_rows = list(csv.DictReader(f))
            self.assertEqual([r["ID"] for r in out_rows], ["10", "20", "30", "40", "50"])
            self.assertEqual(out_rows[0]["Egyptian"], "AR(ana 3ayz)\n\nAR(el gam3a)")

    def test_flask_demo_endpoints(self):
        app = demo_app.create_app()
        client = app.test_client()

        resp_home = client.get("/")
        self.assertEqual(resp_home.status_code, 200)
        self.assertIn(b"Egyptian Arabizi", resp_home.data)

        resp_health = client.get("/health")
        self.assertEqual(resp_health.status_code, 200)
        self.assertEqual(resp_health.get_json()["status"], "ok")

        with patch.object(demo_app, "get_model", return_value=_MockBatchPredictor()):
            resp_api = client.post(
                "/api/transliterate",
                json={"text": "enta 3amel eh?", "model": "hybrid_final", "compare": False},
            )
            self.assertEqual(resp_api.status_code, 200)
            data = resp_api.get_json()
            self.assertEqual(data["output"], "AR(enta 3amel eh?)")
            self.assertEqual(data["model"], "hybrid_final")


if __name__ == "__main__":
    unittest.main()
