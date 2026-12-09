"""Error diagnosis and oracle candidate coverage analyzer for tuning rounds."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.phonetics import ARABIC_RE, LATIN_RE, edit_distance, soft_skeleton
from iterative.scorer import score_predictions
from modeling.features import (
    align_sentence_indexed,
    build_context_window,
    clean_arabic_clitics_and_hyphens,
    normalize_mixed_and_digit_tokens,
    tokenize_with_spans,
)
from modeling.protected_spans import detect_protected_spans


def _passage_word_predictions(
    pred_obj,
    franco: str,
) -> tuple[str, list[dict]]:
    """Decode one passage and extract segment-level actual candidates when possible."""
    if not hasattr(pred_obj, "stat"):
        out = pred_obj.predict(franco) if hasattr(pred_obj, "predict") else pred_obj(franco)
        return out, []

    stat = pred_obj.stat
    masked_text = franco
    spans_p = []
    if getattr(pred_obj, "use_protected_spans", False):
        from modeling.protected_spans import mask_protected_spans

        masked_text, spans_p, _ = mask_protected_spans(franco)
    del spans_p

    norm_f = normalize_mixed_and_digit_tokens(masked_text)
    spans = tokenize_with_spans(norm_f)
    word_indices = [idx for idx, (_, _, _, is_w) in enumerate(spans) if is_w]
    words = [spans[idx][2].casefold() for idx in word_indices]

    seg_records: list[dict] = []
    for k, w in enumerate(words):
        if not LATIN_RE.search(w):
            continue
        lex_cands = stat.lexicon.get(w)
        cands_list: list[str] = []
        if lex_cands:
            cands_list = [ar_w for ar_w, _ in lex_cands[:6]]
            src_kind = "lexicon"
        else:
            src_kind = "oov"
            if hasattr(pred_obj, "neural"):
                ctx = (
                    w
                    if pred_obj.neural.features == "char"
                    else build_context_window(words, k, left_chars=8, right_chars=8)
                )
                n_pred = pred_obj.neural.predict_batch_inputs([ctx]).get(ctx, "")
                if n_pred and ARABIC_RE.search(n_pred):
                    cands_list.append(n_pred)
            for cw, _ in stat.char_candidates(w, top_k=2):
                if cw not in cands_list:
                    cands_list.append(cw)
        seg_records.append(
            {
                "w_idx": k,
                "word": w,
                "src_kind": src_kind,
                "candidates": cands_list,
            }
        )
    pred = pred_obj.predict(franco) if hasattr(pred_obj, "predict") else pred_obj(franco)
    return pred, seg_records


def diagnose_incumbent(
    manifest: dict,
    pred_obj,
    round_id: str,
    out_dir: Path,
    incumbent_id: str = "hybrid_final",
    include_protected_detection: bool = True,
) -> dict:
    """Evaluate incumbent on manifest, classify errors, and measure oracle candidate coverage."""
    rows = manifest["rows"]
    inputs = [r["Franco"] for r in rows]
    predictions = (
        pred_obj.predict_batch(inputs)
        if hasattr(pred_obj, "predict_batch")
        else [pred_obj(s) for s in inputs]
    )

    det_spans_per_row = None
    if include_protected_detection:
        use_det = bool(getattr(pred_obj, "use_protected_spans", False))
        det_spans_per_row = [
            ([sp.to_dict() for sp in detect_protected_spans(s)] if use_det else [])
            for s in inputs
        ]

    scores = score_predictions(manifest, predictions, detected_spans_per_row=det_spans_per_row)
    per_passage = scores.pop("per_passage")

    group_counts: Counter[str] = Counter()
    group_ling_errors: Counter[str] = Counter()
    group_examples: dict[str, list[dict]] = {
        "static_copying_detection": [],
        "training_alignment_cleaning": [],
        "candidate_generation": [],
        "candidate_ranking": [],
        "other_unknown": [],
    }

    oracle_hits = 0
    oracle_eligible = 0
    oracle_excluded = 0
    oracle_err_chars_total = 0
    oracle_err_chars_hit = 0

    for row, pred, p_score in zip(rows, predictions, per_passage):
        if p_score["full_char_errors"] == 0 and p_score["expected_copy_failures"] == 0:
            continue

        fr = row["Franco"]
        ref = row["Egyptian"]
        has_copy_err = (
            p_score["expected_copy_failures"] > 0 or p_score["protected_char_errors"] > 0
        )

        # Analyze aligned linguistic word units
        fw, aligned_ref = align_sentence_indexed(fr, ref)
        _, aligned_pred = align_sentence_indexed(fr, pred)
        pred_by_start = {s_i: (e_i, ap) for s_i, e_i, _, ap in aligned_pred}
        prot_texts = {sp["text"].casefold() for sp in row["expected_protected_spans"]}

        p_cand_gen = 0
        p_cand_rank = 0
        p_align_noise = 0

        # Precompute token candidates from actual stat/neural components when available
        stat = getattr(pred_obj, "stat", None)
        neural = getattr(pred_obj, "neural", None)

        covered_ref_words = sum(e - s for s, e, _, _ in aligned_ref)
        if fw and covered_ref_words / max(1, len(fw)) < 0.75:
            p_align_noise += 1

        # Build OOV lookup lazily only for OOV error words in this passage
        for s_i, e_i, fp, ref_ap in aligned_ref:
            if not LATIN_RE.search(fp) or fp in prot_texts or re.fullmatch(r"\d+(?:[.,:/-]\d+)*", fp):
                oracle_excluded += 1
                continue
            if " " in fp or e_i - s_i != 1:
                oracle_excluded += 1
                continue

            pred_span = pred_by_start.get(s_i)
            if pred_span is None:
                oracle_excluded += 1
                continue
            _, pred_ap = pred_span
            if clean_arabic_clitics_and_hyphens(pred_ap) == clean_arabic_clitics_and_hyphens(ref_ap):
                continue

            # Check if aligned reference itself looks like paraphrase noise vs transliteration
            sf, sa = soft_skeleton(fp), soft_skeleton(ref_ap)
            if sf and sa and edit_distance(sf, sa) > max(2, max(len(sf), len(sa)) // 2):
                p_align_noise += 1
                oracle_excluded += 1
                continue

            # Measure oracle presence in the actual decoder candidate set
            cands: list[str] = []
            if stat is not None:
                lex_c = stat.lexicon.get(fp)
                if lex_c:
                    cands.extend(w for w, _ in lex_c[:6])
                else:
                    if neural is not None:
                        ctx = (
                            fp
                            if neural.features == "char"
                            else build_context_window(fw, s_i, left_chars=8, right_chars=8)
                        )
                        np = neural.predict_batch_inputs([ctx]).get(ctx, "")
                        if np and ARABIC_RE.search(np):
                            cands.append(np)
                    for cw, _ in stat.char_candidates(fp, top_k=2):
                        if cw not in cands:
                            cands.append(cw)

                # Also consider valid proclitic-free normalized variants in candidate check
                oracle_eligible += 1
                word_ed = max(1, edit_distance(ref_ap, pred_ap))
                oracle_err_chars_total += word_ed
                if ref_ap in cands:
                    oracle_hits += 1
                    oracle_err_chars_hit += word_ed
                    p_cand_rank += 1
                else:
                    p_cand_gen += 1
            else:
                oracle_excluded += 1

        secondary: list[str] = []
        if has_copy_err:
            primary = "static_copying_detection"
            if p_cand_rank > 0:
                secondary.append("candidate_ranking")
            if p_cand_gen > 0:
                secondary.append("candidate_generation")
        elif p_align_noise > 0 and p_cand_gen == 0 and p_cand_rank == 0:
            primary = "training_alignment_cleaning"
        elif p_cand_rank >= p_cand_gen and p_cand_rank > 0:
            primary = "candidate_ranking"
            if p_cand_gen > 0:
                secondary.append("candidate_generation")
            if p_align_noise > 0:
                secondary.append("training_alignment_cleaning")
        elif p_cand_gen > 0:
            primary = "candidate_generation"
            if p_cand_rank > 0:
                secondary.append("candidate_ranking")
            if p_align_noise > 0:
                secondary.append("training_alignment_cleaning")
        else:
            primary = "other_unknown"

        group_counts[primary] += 1
        group_ling_errors[primary] += p_score["linguistic_char_errors"]
        if len(group_examples[primary]) < 5:
            group_examples[primary].append(
                {
                    "ID": row["ID"],
                    "ling_errors": p_score["linguistic_char_errors"],
                    "prot_errors": p_score["protected_char_errors"],
                    "copy_failures": p_score["expected_copy_failures"],
                    "secondary_tags": secondary,
                    "Franco": fr,
                    "Egyptian": ref,
                    "Prediction": pred,
                }
            )

    cov_rate = (oracle_hits / oracle_eligible) if oracle_eligible else None
    cov_weighted = (oracle_err_chars_hit / oracle_err_chars_total) if oracle_err_chars_total else None
    if cov_rate is None:
        priority = "unknown_insufficient_evidence"
    elif cov_rate >= 0.50:
        priority = "contextual_reranker"
    else:
        priority = "char_transducer"

    diagnosis = {
        "round_id": round_id,
        "incumbent_id": incumbent_id,
        "scores": scores,
        "oracle_candidate_coverage": {
            "error_unit_definition": "Aligned 1:1 linguistic word tokens (non-protected, Latin source, valid phonetic skeleton) where decoded token differs from aligned reference token",
            "oracle_hits": oracle_hits,
            "oracle_eligible_units": oracle_eligible,
            "oracle_excluded_units": oracle_excluded,
            "oracle_coverage_rate": cov_rate,
            "oracle_weighted_hits_chars": oracle_err_chars_hit,
            "oracle_weighted_total_chars": oracle_err_chars_total,
            "oracle_coverage_weighted_by_ling_errors": cov_weighted,
            "priority_direction": priority,
        },
        "error_groups": {
            g: {
                "passage_count": group_counts[g],
                "linguistic_char_errors": group_ling_errors[g],
                "share_of_linguistic_errors": (
                    group_ling_errors[g] / scores["linguistic_char_errors"]
                    if scores["linguistic_char_errors"]
                    else 0.0
                ),
                "representative_examples": group_examples[g],
            }
            for g in (
                "static_copying_detection",
                "training_alignment_cleaning",
                "candidate_generation",
                "candidate_ranking",
                "other_unknown",
            )
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_json = out_dir / "diagnosis.json.tmp"
    tmp_json.write_text(json.dumps(diagnosis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_json.replace(out_dir / "diagnosis.json")

    lines = [
        f"# Diagnosis — {round_id} (`{incumbent_id}`)",
        "",
        f"- **Linguistic char errors:** `{scores['linguistic_char_errors']:,}` / `{scores['linguistic_ref_chars']:,}` (**CER={scores['linguistic_cer']*100:.3f}%**)",
        f"- **Full-passage char errors:** `{scores['full_char_errors']:,}` / `{scores['full_ref_chars']:,}` (**CER={scores['full_cer']*100:.3f}%**)",
        f"- **WER:** `{scores['wer']*100:.2f}%`",
        f"- **Protected spans:** expected=`{scores['expected_spans']}`, copy_failures=`{scores['expected_copy_failures']}` (`passages={scores['passages_with_copy_failure']}`), missing=`{scores['missing_spans']}`, duplicated=`{scores['duplicated_spans']}`, false_protection=`{scores['false_protection_count']}`",
        "",
        "## Oracle Candidate Coverage",
        f"- **Eligible aligned error words:** `{oracle_hits} / {oracle_eligible}` (**{cov_rate*100:.2f}%** unweighted; excluded=`{oracle_excluded}`)" if cov_rate is not None else "- **Oracle coverage:** N/A",
        f"- **Weighted by linguistic char edits:** `{oracle_err_chars_hit} / {oracle_err_chars_total}` (**{cov_weighted*100:.2f}%**)" if cov_weighted is not None else "",
        f"- **Recommended primary modeling direction:** `{priority}`",
        "",
        "## Error Groups",
        "| Error Group | Passages | Linguistic Char Errors | Share |",
        "|---|---:|---:|---:|",
    ]
    for g, info in diagnosis["error_groups"].items():
        lines.append(
            f"| `{g}` | {info['passage_count']} | {info['linguistic_char_errors']} | {info['share_of_linguistic_errors']*100:.1f}% |"
        )
    tmp_md = out_dir / "diagnosis.md.tmp"
    tmp_md.write_text("\n".join(ln for ln in lines if ln is not None) + "\n", encoding="utf-8")
    tmp_md.replace(out_dir / "diagnosis.md")
    return diagnosis
