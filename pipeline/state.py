"""Atomic pipeline state tracking and disk artifact verification."""
import json
import os
import time
from pathlib import Path

from pipeline.config import resolve_path


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class PipelineState:
    """Crash-safe JSON state store at results/pipeline_state.json."""

    def __init__(self, state_path: Path):
        self.path = Path(state_path)
        self.data = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    loaded.setdefault("stages", {})
                    return loaded
            except json.JSONDecodeError:
                pass
        return {"stages": {}, "updated_utc": _utc_now()}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_utc"] = _utc_now()
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def get_stage(self, stage: str) -> dict:
        return dict(self.data.get("stages", {}).get(stage, {}))

    def mark_running(self, stage: str, meta: dict | None = None) -> None:
        self.data.setdefault("stages", {})[stage] = {
            "status": "running",
            "updated_utc": _utc_now(),
            "meta": meta or {},
        }
        self.save()

    def mark_completed(
        self,
        stage: str,
        artifacts: list[str] | None = None,
        summary: dict | None = None,
        elapsed_seconds: float | None = None,
    ) -> None:
        self.data.setdefault("stages", {})[stage] = {
            "status": "completed",
            "updated_utc": _utc_now(),
            "elapsed_seconds": elapsed_seconds,
            "artifacts": artifacts or [],
            "summary": summary or {},
        }
        self.save()

    def mark_failed(self, stage: str, error: str) -> None:
        self.data.setdefault("stages", {})[stage] = {
            "status": "failed",
            "updated_utc": _utc_now(),
            "error": error,
        }
        self.save()


def _exists_nonempty(p: Path) -> bool:
    return p.exists() and p.is_file() and p.stat().st_size > 0


def detect_disk_artifacts(cfg: dict) -> dict[str, dict]:
    """Inspect expected stage outputs on disk to support zero-rework resumption."""
    models_dir = resolve_path(cfg, "models_dir")
    sent_dir = resolve_path(cfg, "sentence_data_dir")
    sent_train_dir = resolve_path(cfg, "sentence_train_dir")
    neural_dir = resolve_path(cfg, "neural_data_dir")
    exp_dir = resolve_path(cfg, "experiments_dir")

    clean_files = [
        resolve_path(cfg, "train_tsv"),
        resolve_path(cfg, "dev_tsv"),
        resolve_path(cfg, "tune_1k_tsv"),
        resolve_path(cfg, "eval_10k_tsv"),
        resolve_path(cfg, "gold_500_tsv"),
    ]
    prep_st_files = [
        sent_dir / "train_sent.tsv.gz",
        sent_dir / "spm_corpus.txt",
        sent_dir / "val_sent.tsv",
    ]
    prep_neural_files = [
        neural_dir / "train_neural.tsv",
        neural_dir / "val_neural.tsv",
        neural_dir / "vocab.json",
    ]
    st_ckpt_ok = (
        _exists_nonempty(models_dir / "sentence_transformer_infer.pt")
        or _exists_nonempty(models_dir / "sentence_transformer_best.pt")
        or _exists_nonempty(sent_train_dir / "sentence_transformer_best.pt")
    )
    st_spm_ok = _exists_nonempty(models_dir / "spm_franco_ar.model") or _exists_nonempty(
        sent_train_dir / "spm_franco_ar.model"
    )
    hybrid_files = [
        models_dir / "statistical_lm.pkl.gz",
        models_dir / "rnn_context_best.pt",
        models_dir / "transformer_context_best.pt",
        models_dir / "hybrid_config.json",
    ]
    eval_files = [
        exp_dir / "final_submission_validation.json",
        exp_dir / "sentence_transformer_val.json",
        exp_dir / "pipeline_eval.json",
    ]

    return {
        "clean": {
            "ready": all(_exists_nonempty(p) for p in clean_files),
            "files": {str(p.name): _exists_nonempty(p) for p in clean_files},
        },
        "prepare_sentence": {
            "ready": all(_exists_nonempty(p) for p in prep_st_files),
            "files": {str(p.name): _exists_nonempty(p) for p in prep_st_files},
        },
        "prepare_neural": {
            "ready": all(_exists_nonempty(p) for p in prep_neural_files),
            "files": {str(p.name): _exists_nonempty(p) for p in prep_neural_files},
        },
        "train_sentence_transformer": {
            "ready": st_ckpt_ok and st_spm_ok,
            "checkpoint_ready": st_ckpt_ok,
            "tokenizer_ready": st_spm_ok,
        },
        "train_hybrid": {
            "ready": all(_exists_nonempty(p) for p in hybrid_files),
            "files": {str(p.name): _exists_nonempty(p) for p in hybrid_files},
        },
        "evaluate": {
            "ready": any(_exists_nonempty(p) for p in eval_files),
            "files": {str(p.name): _exists_nonempty(p) for p in eval_files},
        },
    }


def is_stage_ready(cfg: dict, stage_name: str, target: str = "sentence_transformer") -> bool:
    """Return True if a stage's required disk artifacts are already present."""
    disk = detect_disk_artifacts(cfg)
    if stage_name == "clean":
        return disk["clean"]["ready"]
    if stage_name == "prepare":
        if target == "sentence_transformer":
            return disk["prepare_sentence"]["ready"]
        if target in ("hybrid", "neural_word"):
            return disk["prepare_neural"]["ready"]
        if target == "all":
            return disk["prepare_sentence"]["ready"] and disk["prepare_neural"]["ready"]
        return disk["clean"]["ready"]
    if stage_name == "train":
        if target == "sentence_transformer":
            return disk["train_sentence_transformer"]["ready"]
        if target in ("hybrid", "stat_lm", "neural_word", "reranker"):
            return disk["train_hybrid"]["ready"]
        if target == "all":
            return disk["train_sentence_transformer"]["ready"] and disk["train_hybrid"]["ready"]
    if stage_name == "evaluate":
        return disk["evaluate"]["ready"]
    return False
