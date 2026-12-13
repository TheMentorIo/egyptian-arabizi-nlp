"""Train-only linear contextual candidate reranker for ambiguous Arabizi disambiguation."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.legacy_v1 import group
from cleaning.phonetics import ARABIC_RE, LATIN_RE, edit_distance, soft_skeleton
from iterative.manifests import ITER_ROOT, MANIFEST_DIR, sha256_file
from modeling.features import align_sentence_indexed, build_context_window
from modeling.models.statistical_lm import StatisticalLMTransliterator
from modeling.train_neural import NeuralSentenceTransliterator

csv.field_size_limit(2**31 - 1)

RERANKER_OUT_DEFAULT = ITER_ROOT / "models/reranker_v1.json"

FEATURE_NAMES = [
    "lex_lp",
    "is_lex_top1",
    "left_lm_lp",
    "center_tri_lp",
    "right_lm_lp",
    "rnn_rel_lp",
    "trans_rel_lp",
    "neg_skel_dist",
    "neg_len_ratio_diff",
    "uni_lp",
]


def extract_candidate_features(
    stat: StatisticalLMTransliterator,
    fp: str,
    cand_w: str,
    lex_lp: float,
    is_top1: bool,
    l2: str,
    l1: str,
    r1: str,
    r2: str,
    sdist: float,
    rnn_rel: float,
    trans_rel: float,
) -> list[float]:
    left_lm = stat.lm_logp(l2, l1, cand_w)
    center_tri = stat.lm_logp(l1, cand_w, r1) if r1 != "</s>" else 0.0
    right_lm = stat.lm_logp(cand_w, r1, r2) if r2 != "</s>" else 0.0
    len_ratio_diff = abs(len(cand_w) / max(1, len(fp)) - 1.0)
    uni = stat.unigrams.get(cand_w, stat.unk_logp)
    return [
        float(lex_lp),
        1.0 if is_top1 else 0.0,
        float(left_lm),
        float(center_tri),
        float(right_lm),
        float(rnn_rel),
        float(trans_rel),
        float(-sdist),
        float(-len_ratio_diff),
        float(uni),
    ]


class LinearContextualReranker:
    """Standardized linear pairwise-ranking scorer over Stage 2/3/4 features."""

    def __init__(self, weights: list[float], means: list[float], scales: list[float], meta: dict | None = None):
        self.weights = [float(w) for w in weights]
        self.means = [float(m) for m in means]
        self.scales = [float(s) if abs(s) > 1e-8 else 1.0 for s in scales]
        self.meta = meta or {}

    @classmethod
    def load(cls, path: Path = RERANKER_OUT_DEFAULT) -> "LinearContextualReranker":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            weights=data["weights"],
            means=data["means"],
            scales=data["scales"],
            meta=data.get("meta", {}),
        )

    def save(self, path: Path = RERANKER_OUT_DEFAULT) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": FEATURE_NAMES,
            "weights": self.weights,
            "means": self.means,
            "scales": self.scales,
            "meta": self.meta,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    def score(
        self,
        stat: StatisticalLMTransliterator,
        fp: str,
        cand_w: str,
        lex_lp: float,
        is_top1: bool,
        l2: str,
        l1: str,
        r1: str,
        r2: str,
        sdist: float,
        rnn_rel: float,
        trans_rel: float,
    ) -> float:
        feats = extract_candidate_features(
            stat, fp, cand_w, lex_lp, is_top1, l2, l1, r1, r2, sdist, rnn_rel, trans_rel
        )
        total = 0.0
        for f_val, w, mu, sc in zip(feats, self.weights, self.means, self.scales):
            total += ((f_val - mu) / sc) * w
        return total


def train_reranker(
    train_tsv: Path = PROJECT / "results/pairs_v2/train.tsv",
    stat_path: Path = PROJECT / "results/models/statistical_lm.pkl.gz",
    rnn_ckpt: Path = PROJECT / "results/models/rnn_context_best.pt",
    trans_ckpt: Path = PROJECT / "results/models/transformer_context_best.pt",
    out_path: Path = RERANKER_OUT_DEFAULT,
    max_examples: int = 25000,
    max_per_pair: int = 40,
    seed: int = 261128,
) -> dict:
    """Fit pairwise contextual reranker strictly on isolated training partition."""
    exclude_groups: set[str] = set()
    for m_name in ("tune_1k_manifest.json", "heldout_10k_manifest.json"):
        m_path = MANIFEST_DIR / m_name
        if m_path.exists():
            m_data = json.loads(m_path.read_text(encoding="utf-8"))
            for row in m_data["rows"]:
                g = group(row["Franco"])
                if g:
                    exclude_groups.add(g)

    stat = StatisticalLMTransliterator.load(stat_path)
    rnn = NeuralSentenceTransliterator.from_checkpoint(rnn_ckpt)
    trans = NeuralSentenceTransliterator.from_checkpoint(trans_ckpt)

    collected = []
    pair_counts: Counter[tuple[str, str]] = Counter()
    score_pairs: list[tuple[str, str]] = []

    with train_tsv.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        idx_f = header.index("Franco")
        idx_a = header.index("Egyptian")
        idx_tier = header.index("tier")
        idx_sim = header.index("sim")

        for row in reader:
            if len(row) <= max(idx_f, idx_a, idx_tier, idx_sim):
                continue
            if row[idx_tier] != "1" or float(row[idx_sim]) < 0.85:
                continue
            fr, ar = row[idx_f], row[idx_a]
            if exclude_groups and group(fr) in exclude_groups:
                continue

            fw, aligned = align_sentence_indexed(fr, ar)
            if not aligned:
                continue
            # Build clean sentence Arabic token list keyed by Franco start index where 1:1
            ar_by_k = {s_i: ap for s_i, e_i, _, ap in aligned if e_i - s_i == 1}
            for k, fp in enumerate(fw):
                ref_ap = ar_by_k.get(k)
                if not ref_ap or not LATIN_RE.search(fp) or not ARABIC_RE.search(ref_ap):
                    continue
                if pair_counts[(fp, ref_ap)] >= max_per_pair:
                    continue
                lex_c = stat.lexicon.get(fp)
                if not lex_c or len(lex_c) < 2 or lex_c[0][1] > -0.05:
                    continue
                top6 = lex_c[:6]
                cand_words = [w for w, _ in top6]
                if ref_ap not in cand_words:
                    continue
                l2 = ar_by_k.get(k - 2, "<s>")
                l1 = ar_by_k.get(k - 1, "<s>")
                r1 = ar_by_k.get(k + 1, "</s>")
                r2 = ar_by_k.get(k + 2, "</s>")
                ctx_key = build_context_window(fw, k, left_chars=8, right_chars=8)
                for cw in cand_words:
                    score_pairs.append((ctx_key, cw))
                pair_counts[(fp, ref_ap)] += 1
                collected.append((fp, ref_ap, top6, l2, l1, r1, r2, ctx_key))
                if len(collected) >= max_examples:
                    break
            if len(collected) >= max_examples:
                break

    rnn_map = rnn.score_candidates_batch(score_pairs, batch_size=256)
    tr_map = trans.score_candidates_batch(score_pairs, batch_size=256)

    raw_cand_feats: list[list[float]] = []
    pair_diffs: list[np.ndarray] = []
    pair_labels: list[int] = []

    for idx_ex, (fp, ref_ap, top6, l2, l1, r1, r2, ctx_key) in enumerate(collected):
        sf = soft_skeleton(fp)
        raw_rnn = [rnn_map.get((ctx_key, cw), -5.0) for cw, _ in top6]
        max_rnn = max(raw_rnn)
        raw_tr = [tr_map.get((ctx_key, cw), -5.0) for cw, _ in top6]
        max_tr = max(raw_tr)
        top1_w = top6[0][0]

        feat_by_cand: dict[str, np.ndarray] = {}
        for (cw, lex_lp), rl, tl in zip(top6, raw_rnn, raw_tr):
            sa = soft_skeleton(cw)
            sdist = (edit_distance(sf, sa) / max(len(sf), len(sa))) if (sf and sa) else 1.0
            fvec = extract_candidate_features(
                stat,
                fp,
                cw,
                lex_lp,
                cw == top1_w,
                l2,
                l1,
                r1,
                r2,
                sdist,
                max(-4.0, rl - max_rnn),
                max(-4.0, tl - max_tr),
            )
            arr = np.array(fvec, dtype=np.float64)
            feat_by_cand[cw] = arr
            raw_cand_feats.append(fvec)

        pos_vec = feat_by_cand[ref_ap]
        for cw, neg_vec in feat_by_cand.items():
            if cw == ref_ap:
                continue
            diff = pos_vec - neg_vec
            # Alternate sign symmetry for zero-intercept balanced binary fit
            if (idx_ex + len(pair_labels)) % 2 == 0:
                pair_diffs.append(diff)
                pair_labels.append(1)
            else:
                pair_diffs.append(-diff)
                pair_labels.append(0)

    feat_mat = np.array(raw_cand_feats, dtype=np.float64)
    means = feat_mat.mean(axis=0)
    scales = feat_mat.std(axis=0)
    scales = np.where(scales > 1e-8, scales, 1.0)

    X_diff = np.array(pair_diffs, dtype=np.float64) / scales
    y_diff = np.array(pair_labels, dtype=np.int64)
    clf = LogisticRegression(C=0.5, fit_intercept=False, max_iter=500, random_state=seed)
    clf.fit(X_diff, y_diff)
    train_acc = float(clf.score(X_diff, y_diff))

    reranker = LinearContextualReranker(
        weights=clf.coef_[0].tolist(),
        means=means.tolist(),
        scales=scales.tolist(),
        meta={
            "examples": len(collected),
            "pairwise_comparisons": len(pair_labels),
            "pairwise_train_acc": round(train_acc, 4),
            "seed": seed,
            "train_tsv_sha256": sha256_file(train_tsv),
        },
    )
    reranker.save(out_path)
    return {
        "out_path": str(out_path),
        "examples": len(collected),
        "pairwise_comparisons": len(pair_labels),
        "pairwise_train_acc": round(train_acc, 4),
        "weights": dict(zip(FEATURE_NAMES, [round(x, 4) for x in reranker.weights])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--max-examples", type=int, default=25000)
    args = parser.parse_args()
    if args.train:
        res = train_reranker(max_examples=args.max_examples)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
