"""Deterministic linguistic character-error scorer and protected-span evaluator."""
import math
import random
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from modeling.metrics import WORD_SPLIT_RE, seq_edit_distance


def align_chars_deterministic(ref: str, pred: str) -> list[tuple[str, int | None, int | None]]:
    """Return deterministic optimal Levenshtein alignment between ref and pred.

    Tie-breaking order for equal-cost paths when scanning backwards from (m, n):
    MATCH (cost 0) < SUB (cost 1) < DEL (cost 1) < INS (cost 1).
    Common prefixes and suffixes are anchored deterministically before running
    exact DP on the differing core slice.
    """
    if ref == pred:
        return [("M", i, i) for i in range(len(ref))]

    m, n = len(ref), len(pred)
    prefix = 0
    limit = m if m < n else n
    while prefix < limit and ref[prefix] == pred[prefix]:
        prefix += 1

    suffix = 0
    rem_limit = min(m - prefix, n - prefix)
    while suffix < rem_limit and ref[m - 1 - suffix] == pred[n - 1 - suffix]:
        suffix += 1

    ops: list[tuple[str, int | None, int | None]] = [("M", i, i) for i in range(prefix)]

    r_mid = ref[prefix : m - suffix]
    p_mid = pred[prefix : n - suffix]
    rm, pn = len(r_mid), len(p_mid)

    if rm == 0:
        for j in range(pn):
            ops.append(("I", None, prefix + j))
    elif pn == 0:
        for i in range(rm):
            ops.append(("D", prefix + i, None))
    else:
        # 1D array storage for fast cache-friendly DP + flat action codes:
        # 0=M, 1=S, 2=D, 3=I
        cols = pn + 1
        dp = [0] * ((rm + 1) * cols)
        act = bytearray((rm + 1) * cols)
        for j in range(1, cols):
            dp[j] = j
            act[j] = 3
        for i in range(1, rm + 1):
            row_off = i * cols
            prev_off = (i - 1) * cols
            dp[row_off] = i
            act[row_off] = 2
            rc = r_mid[i - 1]
            for j in range(1, cols):
                pc = p_mid[j - 1]
                diag = dp[prev_off + j - 1]
                if rc == pc:
                    best_c = diag
                    best_a = 0
                else:
                    best_c = diag + 1
                    best_a = 1
                c_del = dp[prev_off + j] + 1
                if c_del < best_c:
                    best_c = c_del
                    best_a = 2
                c_ins = dp[row_off + j - 1] + 1
                if c_ins < best_c:
                    best_c = c_ins
                    best_a = 3
                dp[row_off + j] = best_c
                act[row_off + j] = best_a

        mid_ops: list[tuple[str, int | None, int | None]] = []
        i, j = rm, pn
        while i > 0 or j > 0:
            code = act[i * cols + j]
            if code == 0:
                mid_ops.append(("M", prefix + i - 1, prefix + j - 1))
                i -= 1
                j -= 1
            elif code == 1:
                mid_ops.append(("S", prefix + i - 1, prefix + j - 1))
                i -= 1
                j -= 1
            elif code == 2:
                mid_ops.append(("D", prefix + i - 1, None))
                i -= 1
            else:
                mid_ops.append(("I", None, prefix + j - 1))
                j -= 1
        mid_ops.reverse()
        ops.extend(mid_ops)

    r_suf_start = m - suffix
    p_suf_start = n - suffix
    for k in range(suffix):
        ops.append(("M", r_suf_start + k, p_suf_start + k))

    return ops


def _evaluate_span_copy(pred: str, expected_spans: list[dict]) -> dict:
    """Verify exact ordered literal presence and multiplicity of source protected spans."""
    if not expected_spans:
        return {
            "expected_spans": 0,
            "expected_copy_failures": 0,
            "missing_spans": 0,
            "duplicated_spans": 0,
        }

    expected_counts = Counter(sp["text"] for sp in expected_spans)
    missing = 0
    duplicated = 0
    cursor = 0
    ordered_misses = 0

    for sp in expected_spans:
        lit = sp["text"]
        pos = pred.find(lit, cursor)
        if pos == -1:
            ordered_misses += 1
            if lit not in pred:
                missing += 1
        else:
            cursor = pos + len(lit)

    for lit, exp_c in expected_counts.items():
        actual_c = pred.count(lit)
        if actual_c > exp_c:
            duplicated += actual_c - exp_c

    return {
        "expected_spans": len(expected_spans),
        "expected_copy_failures": ordered_misses + duplicated,
        "missing_spans": ordered_misses,
        "duplicated_spans": duplicated,
    }


def _evaluate_span_detection(expected_spans: list[dict], detected_spans: list[dict] | None) -> dict:
    if detected_spans is None:
        return {
            "det_tp": 0,
            "det_fp": 0,
            "det_fn": 0,
            "extra_spans": 0,
            "false_protection_count": 0,
        }
    exp_set = Counter((sp["start"], sp["end"], sp["text"]) for sp in expected_spans)
    det_set = Counter((sp["start"], sp["end"], sp["text"]) for sp in detected_spans)
    tp = sum((exp_set & det_set).values())
    fp = sum((det_set - exp_set).values())
    fn = sum((exp_set - det_set).values())
    return {
        "det_tp": tp,
        "det_fp": fp,
        "det_fn": fn,
        "extra_spans": fp,
        "false_protection_count": fp,
    }


def score_passage(
    ref: str,
    pred: str,
    ref_protected_ranges: list[list[int]] | list[tuple[int, int]],
    expected_spans: list[dict],
    detected_spans: list[dict] | None = None,
) -> dict:
    """Score one passage against frozen reference spans and protected-span invariants."""
    m = len(ref)
    is_protected = [False] * m
    for s, e in ref_protected_ranges:
        for idx in range(max(0, s), min(m, e)):
            is_protected[idx] = True

    ling_ref_chars = sum(1 for p in is_protected if not p)
    ops = align_chars_deterministic(ref, pred)

    ling_sub = ling_del = ling_ins = 0
    prot_sub = prot_del = prot_ins = 0
    ref_cursor = 0  # Tracks number of ref chars consumed so far (for insertion boundary checks)

    for kind, r_idx, _p_idx in ops:
        if kind == "M":
            ref_cursor = r_idx + 1
        elif kind == "S":
            if is_protected[r_idx]:
                prot_sub += 1
            else:
                ling_sub += 1
            ref_cursor = r_idx + 1
        elif kind == "D":
            if is_protected[r_idx]:
                prot_del += 1
            else:
                ling_del += 1
            ref_cursor = r_idx + 1
        elif kind == "I":
            # Insertion between ref[ref_cursor - 1] and ref[ref_cursor]
            if m == 0:
                is_ling_ins = True
            else:
                left_ling = ref_cursor > 0 and not is_protected[ref_cursor - 1]
                right_ling = ref_cursor < m and not is_protected[ref_cursor]
                is_ling_ins = left_ling or right_ling
            if is_ling_ins:
                ling_ins += 1
            else:
                prot_ins += 1

    ling_errs = ling_sub + ling_del + ling_ins
    prot_errs = prot_sub + prot_del + prot_ins
    full_errs = ling_errs + prot_errs

    rw = WORD_SPLIT_RE.findall(ref)
    pw = WORD_SPLIT_RE.findall(pred)
    wer_edits = seq_edit_distance(rw, pw)

    copy_stats = _evaluate_span_copy(pred, expected_spans)
    det_stats = _evaluate_span_detection(expected_spans, detected_spans)

    return {
        "linguistic_char_errors": ling_errs,
        "linguistic_ref_chars": ling_ref_chars,
        "linguistic_sub": ling_sub,
        "linguistic_del": ling_del,
        "linguistic_ins": ling_ins,
        "protected_char_errors": prot_errs,
        "full_char_errors": full_errs,
        "full_ref_chars": m,
        "wer_edits": wer_edits,
        "wer_ref_words": len(rw),
        **copy_stats,
        **det_stats,
    }


def score_predictions(
    manifest: dict,
    predictions: list[str],
    detected_spans_per_row: list[list[dict]] | None = None,
    keep_per_passage: bool = True,
) -> dict:
    """Evaluate a complete ordered prediction vector against a frozen manifest."""
    rows = manifest["rows"]
    if len(predictions) != len(rows):
        raise ValueError(f"Prediction count mismatch: got {len(predictions)}, expected {len(rows)}")
    if detected_spans_per_row is not None and len(detected_spans_per_row) != len(rows):
        raise ValueError(
            f"Detected span list mismatch: got {len(detected_spans_per_row)}, expected {len(rows)}"
        )

    tot = Counter()
    per_passage: list[dict] = []
    passages_with_copy_failure = 0

    for idx, row in enumerate(rows):
        pred = predictions[idx]
        if pred is None or not isinstance(pred, str):
            raise ValueError(f"Missing or invalid prediction at idx={idx}, ID={row['ID']}")
        det = detected_spans_per_row[idx] if detected_spans_per_row is not None else None
        res = score_passage(
            ref=row["Egyptian"],
            pred=pred,
            ref_protected_ranges=row["ref_protected_ranges"],
            expected_spans=row["expected_protected_spans"],
            detected_spans=det,
        )
        for k in (
            "linguistic_char_errors",
            "linguistic_ref_chars",
            "linguistic_sub",
            "linguistic_del",
            "linguistic_ins",
            "protected_char_errors",
            "full_char_errors",
            "full_ref_chars",
            "wer_edits",
            "wer_ref_words",
            "expected_spans",
            "expected_copy_failures",
            "missing_spans",
            "duplicated_spans",
            "det_tp",
            "det_fp",
            "det_fn",
            "extra_spans",
            "false_protection_count",
        ):
            tot[k] += res[k]
        if res["expected_copy_failures"] > 0:
            passages_with_copy_failure += 1
        if keep_per_passage:
            per_passage.append({"idx": idx, "ID": row["ID"], **res})

    ling_ref = tot["linguistic_ref_chars"]
    full_ref = tot["full_ref_chars"]
    wer_ref = tot["wer_ref_words"]
    tp, fp, fn = tot["det_tp"], tot["det_fp"], tot["det_fn"]

    summary = {
        "passages": len(rows),
        "linguistic_char_errors": tot["linguistic_char_errors"],
        "linguistic_ref_chars": ling_ref,
        "linguistic_cer": tot["linguistic_char_errors"] / ling_ref if ling_ref else 0.0,
        "linguistic_sub": tot["linguistic_sub"],
        "linguistic_del": tot["linguistic_del"],
        "linguistic_ins": tot["linguistic_ins"],
        "protected_char_errors": tot["protected_char_errors"],
        "full_char_errors": tot["full_char_errors"],
        "full_ref_chars": full_ref,
        "full_cer": tot["full_char_errors"] / full_ref if full_ref else 0.0,
        "wer_edits": tot["wer_edits"],
        "wer_ref_words": wer_ref,
        "wer": tot["wer_edits"] / wer_ref if wer_ref else 0.0,
        "expected_spans": tot["expected_spans"],
        "expected_copy_failures": tot["expected_copy_failures"],
        "passages_with_copy_failure": passages_with_copy_failure,
        "missing_spans": tot["missing_spans"],
        "duplicated_spans": tot["duplicated_spans"],
        "extra_spans": tot["extra_spans"],
        "false_protection_count": tot["false_protection_count"],
        "detection_precision": (tp / (tp + fp)) if (tp + fp) else (1.0 if detected_spans_per_row is not None else None),
        "detection_recall": (tp / (tp + fn)) if (tp + fn) else (1.0 if detected_spans_per_row is not None else None),
    }
    if keep_per_passage:
        summary["per_passage"] = per_passage
    return summary


def paired_bootstrap_ci(
    ref_ling_chars: list[int],
    base_errs: list[int],
    cand_errs: list[int],
    n_boot: int = 2000,
    seed: int = 261128,
) -> dict:
    """Paired passage-level bootstrap 95% CI for linguistic CER difference (cand - base)."""
    n = len(ref_ling_chars)
    assert n == len(base_errs) == len(cand_errs) and n > 0
    rng = random.Random(seed)
    deltas: list[float] = []
    tot_ref = sum(ref_ling_chars)
    obs_diff = (sum(cand_errs) - sum(base_errs)) / tot_ref if tot_ref else 0.0

    for _ in range(n_boot):
        s_ref = 0
        s_base = 0
        s_cand = 0
        for _k in range(n):
            idx = rng.randrange(n)
            s_ref += ref_ling_chars[idx]
            s_base += base_errs[idx]
            s_cand += cand_errs[idx]
        deltas.append((s_cand - s_base) / s_ref if s_ref else 0.0)

    deltas.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    p_improve = sum(1 for d in deltas if d < 0.0) / n_boot
    return {
        "n_passages": n,
        "n_boot": n_boot,
        "seed": seed,
        "observed_diff_cer": obs_diff,
        "ci95_low_cer": deltas[lo_idx],
        "ci95_high_cer": deltas[hi_idx],
        "prob_cand_better": p_improve,
    }
