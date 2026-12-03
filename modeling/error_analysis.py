"""Aggregate all experiment metrics and generate error analysis tables and reports."""
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))


MODEL_ORDER = [
    ("baseline_v1", "Fixed Lookup Baseline (v1 data + rules)"),
    ("stat_word_unigram", "F1: Word/Clitic Unigram Lookup (v2 data)"),
    ("stat_char_ngram", "F2: Hierarchical 1-5gram Char Transducer (v2 data)"),
    ("rnn_char", "F3 + Model 2: BiGRU+Attn (Char Embeddings Only)"),
    ("rnn_context", "F4 + Model 2: BiGRU+Attn (Char + ±8 Context)"),
    ("transformer_context", "F4 + Model 3: Compact Char Transformer (±8 Context)"),
    ("stat_viterbi_lm", "Model 1: Full Statistical Viterbi + 3-gram Arabic LM"),
    ("hybrid_no_repair", "Model 4 (No Repair): Hybrid Statistical + Neural"),
    ("hybrid_final", "Model 4+5 (Final): Hybrid + Post-Decode Repair"),
]


def _pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.2f}%"


def generate_error_analysis(
    exp_dir: Path = PROJECT / "results/experiments",
    diag_dir: Path = PROJECT / "results/diagnostics",
    models_dir: Path = PROJECT / "results/models",
) -> tuple[Path, Path]:
    merged: dict[str, dict] = {}
    for fname in ("model1_eval.json", "milestone3_eval.json", "hybrid_full_eval.json"):
        p = exp_dir / fname
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            for k, v in data.items():
                if k not in merged:
                    merged[k] = v
                else:
                    merged[k].update(v)

    cleaning_stats = {}
    c_path = diag_dir / "cleaning_v2_stats.json"
    if c_path.exists():
        cleaning_stats = json.loads(c_path.read_text(encoding="utf-8"))

    histories = {}
    for run_id in ("rnn_char", "rnn_context", "transformer_context"):
        hp = models_dir / f"{run_id}_history.json"
        if hp.exists():
            histories[run_id] = json.loads(hp.read_text(encoding="utf-8"))

    comp_payload = {
        "cleaning_v2": {
            "kept_franco_char_pct": cleaning_stats.get("kept_franco_char_pct"),
            "kept_arabic_char_pct": cleaning_stats.get("kept_arabic_char_pct"),
            "merged_counts": cleaning_stats.get("merged_counts", {}),
        },
        "neural_training": histories,
        "models": merged,
    }
    comp_json = exp_dir / "comparison.json"
    comp_tmp = comp_json.with_suffix(".json.tmp")
    comp_tmp.write_text(json.dumps(comp_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    comp_tmp.replace(comp_json)

    lines: list[str] = [
        "# Experimental Comparison & Error Analysis",
        "",
        "## 1. Overall Model Leaderboard (Unbiased `dev_eval_10k` + `verified_195`)",
        "",
        "| System | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ | Ortho-Norm CER ↓ | Latin Leftover | `ver_195` CER ↓ | `ver_195` EM ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in MODEL_ORDER:
        r = merged.get(key)
        if not r:
            continue
        d10 = r["dev_eval_10k"]["all"]
        tax = r["dev_eval_10k"]["taxonomy"]
        v195 = r["verified_195"]["all"]
        lines.append(
            f"| {label} | **{_pct(d10['CER'])}** | {_pct(d10['WER'])} | {_pct(d10['exact_match'])} | "
            f"{_pct(tax['orthography_norm_CER'])} | {tax['latin_leftover_words']:,} ({_pct(tax['latin_leftover_rate'])}) | "
            f"{_pct(v195['CER'])} | {_pct(v195['exact_match'])} |"
        )

    lines.extend(
        [
            "",
            "## 1b. Verified Unseen `gold_test_500` Accuracy (Target: ≥95% WordAcc / ≥98% CharAcc)",
            "",
            "| System | `gold_test_500` WordAcc ↑ | `gold_test_500` CharAcc ↑ | Ortho CharAcc ↑ | EM ↑ |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, label in MODEL_ORDER:
        r = merged.get(key)
        if not r or not r.get("gold_test_500"):
            continue
        g_all = r["gold_test_500"]["all"]
        g_tax = r["gold_test_500"]["taxonomy"]
        lines.append(
            f"| {label} | **{_pct(1.0 - g_all['WER'])}** | **{_pct(1.0 - g_all['CER'])}** | "
            f"{_pct(1.0 - g_tax['orthography_norm_CER'])} | {_pct(g_all['exact_match'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. Length-Bucket Breakdown (`dev_eval_10k`)",
            "",
            "| System | 1–5 words CER / EM | 6–15 words CER / EM | 16+ words CER / EM |",
            "|---|---|---|---|",
        ]
    )
    for key, label in MODEL_ORDER:
        r = merged.get(key)
        if not r:
            continue
        d = r["dev_eval_10k"]
        b1 = f"{_pct(d['1-5']['CER'])} / {_pct(d['1-5']['exact_match'])}"
        b2 = f"{_pct(d['6-15']['CER'])} / {_pct(d['6-15']['exact_match'])}"
        b3 = f"{_pct(d['16+']['CER'])} / {_pct(d['16+']['exact_match'])}"
        lines.append(f"| {label} | {b1} | {b2} | {b3} |")

    lines.extend(
        [
            "",
            "## 3. Orthographic vs Transliteration Error Gap (`hybrid_final`)",
            "",
        ]
    )
    if "hybrid_final" in merged:
        h_all = merged["hybrid_final"]["dev_eval_10k"]["all"]
        h_tax = merged["hybrid_final"]["dev_eval_10k"]["taxonomy"]
        raw_cer = h_all["CER"]
        hamza_cer = h_tax["hamza_norm_CER"]
        ortho_cer = h_tax["orthography_norm_CER"]
        lines.extend(
            [
                f"- **Raw CER:** `{_pct(raw_cer)}`",
                f"- **Hamza-normalized CER (`أ/إ/آ→ا`):** `{_pct(hamza_cer)}` (hamza accounts for `{_pct(raw_cer - hamza_cer)}`)",
                f"- **Full Orthography-normalized CER (`أ/إ/آ→ا`, `ة→ه`, `ى→ي`):** `{_pct(ortho_cer)}` (surface Egyptian spelling variants account for `{_pct(raw_cer - ortho_cer)}`)",
                f"- **Untransliterated Latin leftovers:** `{h_tax['latin_leftover_words']}` words (`{_pct(h_tax['latin_leftover_rate'])}` vs `5,983` in `baseline_v1`)",
                f"- **Multi-digit number mismatches:** `{h_tax['digit_mismatch_sentences']}` / 10,000 sentences",
            ]
        )

    lines.extend(
        [
            "",
            "## 4. PDF Specification Sanity Examples",
            "",
            "| Franco Input | Expected | `baseline_v1` | `stat_viterbi_lm` | `rnn_context` | `hybrid_final` |",
            "|---|---|---|---|---|---|",
        ]
    )
    for i in range(4):
        src = merged["hybrid_final"]["pdf_examples"][i]["Franco"]
        exp = merged["hybrid_final"]["pdf_examples"][i]["Expected"]
        b_p = merged["baseline_v1"]["pdf_examples"][i]["Prediction"]
        m1_p = merged["stat_viterbi_lm"]["pdf_examples"][i]["Prediction"]
        rn_p = merged["rnn_context"]["pdf_examples"][i]["Prediction"]
        hy_p = merged["hybrid_final"]["pdf_examples"][i]["Prediction"]
        lines.append(f"| `{src}` | {exp} | {b_p} | {m1_p} | {rn_p} | **{hy_p}** |")

    lines.extend(["", "## 5. Sample Remaining Errors (`hybrid_final` on `dev_eval_10k`)", ""])
    if "hybrid_final" in merged:
        for ex in merged["hybrid_final"]["dev_eval_10k"].get("sample_errors", [])[:10]:
            lines.append(f"- **ID {ex['ID']}** (edit distance `{ex['char_errors']}`)")
            lines.append(f"  - Franco: `{ex['Franco']}`")
            lines.append(f"  - Reference: {ex['Reference']}")
            lines.append(f"  - Hybrid: {ex['Prediction']}")

    md_path = exp_dir / "error_analysis.md"
    md_tmp = md_path.with_suffix(".md.tmp")
    md_tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    md_tmp.replace(md_path)
    print(f"Wrote {comp_json} and {md_path}", flush=True)
    return comp_json, md_path


if __name__ == "__main__":
    generate_error_analysis()
