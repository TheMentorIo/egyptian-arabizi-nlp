"""Interactive Flask web app and CLI demo for Egyptian Arabizi -> Egyptian Arabic."""
import argparse
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from modeling.eval_suite import load_predictor
from pipeline.config import load_config

DEFAULT_MODEL = str(load_config().get("default_model", "sentence_transformer"))

SUPPORTED_MODELS = (
    "sentence_transformer",
    "hybrid_final",
    "stat_viterbi_lm",
    "rnn_context",
    "rnn_char",
    "transformer_context",
)

_MODEL_CACHE: dict[str, object] = {}


def get_model(name: str):
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {name}")
    if name not in _MODEL_CACHE:
        _MODEL_CACHE[name] = load_predictor(name)
    return _MODEL_CACHE[name]


def translate_text(text: str, model_name: str = DEFAULT_MODEL) -> str:
    obj = get_model(model_name)
    lines = text.splitlines()
    if not lines:
        return ""
    if hasattr(obj, "predict_batch"):
        nonempty = [ln for ln in lines if ln.strip()]
        preds = iter(obj.predict_batch(nonempty)) if nonempty else iter(())
        return "\n".join(next(preds) if ln.strip() else ln for ln in lines)
    return "\n".join(obj(ln) if ln.strip() else ln for ln in lines)


def create_app() -> Flask:
    app = Flask(__name__, template_folder=str(Path(__file__).resolve().parent / "templates"))

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "loaded_models": sorted(_MODEL_CACHE)})

    @app.post("/api/transliterate")
    def api_transliterate():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", ""))
        model_name = str(payload.get("model", DEFAULT_MODEL))
        compare = bool(payload.get("compare", False))
        if model_name not in SUPPORTED_MODELS:
            return jsonify({"error": f"Unknown model '{model_name}'"}), 400
        t0 = time.monotonic()
        output = translate_text(text, model_name=model_name)
        comparisons = {}
        if compare:
            for m in SUPPORTED_MODELS:
                try:
                    comparisons[m] = output if m == model_name else translate_text(text, model_name=m)
                except FileNotFoundError:
                    continue
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return jsonify(
            {
                "model": model_name,
                "output": output,
                "comparisons": comparisons,
                "latency_ms": latency_ms,
            }
        )

    return app


def run_cli(model_name: str):
    print(f"Egyptian Arabizi Demo ({model_name}). Type a sentence or 'quit' to exit.", flush=True)
    while True:
        try:
            line = input("Franco> ").strip()
        except EOFError:
            break
        if not line or line.lower() in {"quit", "exit"}:
            break
        print("Arabic>", translate_text(line, model_name=model_name), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=SUPPORTED_MODELS)
    parser.add_argument("--cli", action="store_true")
    parser.add_argument("--text", type=str, default=None)
    args = parser.parse_args()

    if args.text is not None:
        print(translate_text(args.text, model_name=args.model))
        return
    if args.cli:
        run_cli(args.model)
        return
    app = create_app()
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
