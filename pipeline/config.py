"""Central configuration helper for the unified Egyptian Arabizi NLP pipeline."""
import copy
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT / "config/pipeline_config.json"


def load_config(path: Path | None = None, base_dir: Path | None = None) -> dict:
    """Load pipeline configuration JSON and bind resolved root base_dir."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    root = Path(base_dir) if base_dir is not None else PROJECT
    cfg["_base_dir"] = str(root)
    cfg["_config_path"] = str(cfg_path)
    return cfg


def resolve_path(cfg: dict, key: str) -> Path:
    """Resolve a named path entry from cfg['paths'] against project base_dir."""
    raw = cfg["paths"][key]
    p = Path(raw)
    if p.is_absolute():
        return p
    base = Path(cfg.get("_base_dir", PROJECT))
    return base / p


def all_resolved_paths(cfg: dict) -> dict[str, Path]:
    """Return mapping of all path keys to resolved Path objects."""
    return {k: resolve_path(cfg, k) for k in cfg.get("paths", {})}
