"""Hybrid Statistical + Contextual Neural Transliterator (Model 4)."""
import argparse
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.phonetics import ARABIC_RE, LATIN_RE
from modeling.features import (
    FRANCO_PROCLITICS,
    build_context_window,
    clean_arabic_clitics_and_hyphens,
    tokenize_with_spans,
)
from modeling.metrics import evaluate_predictions
from modeling.models.statistical_lm import StatisticalLMTransliterator
from modeling.train_neural import NeuralSentenceTransliterator


def clean_arabic_post(text: str) -> str:
    """Clean unambiguous Arabic clitic/article spacing and inter-Arabic hyphens."""
    return clean_arabic_clitics_and_hyphens(text)


class HybridTransliterator:
    """Combines full-corpus StatisticalLMTransliterator with contextual neural candidate scoring."""

    def __init__(
        self,
        stat_model: StatisticalLMTransliterator,
        neural_model: NeuralSentenceTransliterator,
        lambda_neural: float = 0.6,
        ambig_thresh: float = 0.90,
        neural_bonus: float | None = None,
    ):
        self.stat = stat_model
        self.neural = neural_model
        self.lambda_neural = lambda_neural if neural_bonus is None else neural_bonus
        self.ambig_thresh = ambig_thresh

    @classmethod
    def load(
        cls,
        stat_path: Path = PROJECT / "results/models/statistical_lm.pkl.gz",
        neural_ckpt: Path | None = None,
        config_path: Path = PROJECT / "results/models/hybrid_config.json",
    ) -> "HybridTransliterator":
        stat = StatisticalLMTransliterator.load(stat_path)
        cfg = {}
        if config_path.exists():
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            if "lambda_lm" in cfg:
                stat.lambda_lm = cfg["lambda_lm"]
        if neural_ckpt is None:
            ckpt_str = cfg.get("neural_ckpt")
            if ckpt_str and Path(ckpt_str).exists():
                neural_ckpt = Path(ckpt_str)
            else:
                neural_ckpt = auto_select_best_neural_ckpt()
        neural = NeuralSentenceTransliterator.from_checkpoint(neural_ckpt)
        return cls(
            stat_model=stat,
            neural_model=neural,
            lambda_neural=cfg.get("lambda_neural", cfg.get("neural_bonus", 0.6)),
            ambig_thresh=cfg.get("ambig_thresh", 0.90),
        )

    def _ctx_key(self, words: list[str], k: int) -> str:
        return (
            words[k]
            if self.neural.features == "char"
            else build_context_window(words, k, left_chars=8, right_chars=8)
        )

    def _collect_queries_for_sentence(
        self, sent: str
    ) -> tuple[
        list[tuple[int, int, str, bool]],
        list[int],
        list[str],
        dict[int, str],
        list[str],
        list[tuple[str, str]],
    ]:
        spans = tokenize_with_spans(sent)
        word_indices = [idx for idx, (_, _, _, is_w) in enumerate(spans) if is_w]
        words = [spans[idx][2].casefold() for idx in word_indices]
        ctx_by_k: dict[int, str] = {}
        oov_queries: list[str] = []
        score_pairs: list[tuple[str, str]] = []

        for k, w in enumerate(words):
            if not LATIN_RE.search(w):
                continue
            cands = self.stat.lexicon.get(w)
            is_oov = cands is None
            is_ambig = bool(cands and len(cands) > 1 and math.exp(cands[0][1]) < self.ambig_thresh)
            if is_oov or is_ambig:
                ctx_key = self._ctx_key(words, k)
                ctx_by_k[k] = ctx_key
                if is_oov:
                    oov_queries.append(ctx_key)
                    for cw, _ in self.stat.char_candidates(w, top_k=2):
                        score_pairs.append((ctx_key, cw))
                elif cands:
                    for ar_w, _ in cands[:5]:
                        score_pairs.append((ctx_key, ar_w))
        return spans, word_indices, words, ctx_by_k, oov_queries, score_pairs

    def _decode_one(
        self,
        text: str,
        spans: list[tuple[int, int, str, bool]],
        word_indices: list[int],
        words: list[str],
        ctx_by_k: dict[int, str],
        preds_map: dict[str, str],
        score_map: dict[tuple[str, str], float],
        beam_width: int = 8,
    ) -> str:
        if not spans:
            return text
        if not word_indices:
            out = []
            end = 0
            for s, e, tok, _ in spans:
                out.append(text[end:s])
                out.append(self.stat._map_punct(tok, None, None, "", ""))
                end = e
            out.append(text[end:])
            return "".join(out)

        n_words = len(word_indices)
        can_merge = [False] * max(0, n_words - 1)
        for k in range(n_words - 1):
            if words[k] not in FRANCO_PROCLITICS:
                continue
            sp_a = word_indices[k]
            sp_b = word_indices[k + 1]
            if sp_b == sp_a + 1:
                if text[spans[sp_a][1] : spans[sp_b][0]].isspace():
                    can_merge[k] = True
            elif sp_b == sp_a + 2 and spans[sp_a + 1][2] == "-":
                if (
                    text[spans[sp_a][1] : spans[sp_a + 1][0]] == ""
                    and text[spans[sp_a + 1][1] : spans[sp_b][0]] == ""
                ):
                    can_merge[k] = True

        breaks_after = [False] * n_words
        for k in range(n_words - 1):
            between = text[spans[word_indices[k]][1] : spans[word_indices[k + 1]][0]]
            if any(ch in between for ch in ".!?؟\n\r"):
                breaks_after[k] = True

        states: list[list[tuple[float, str, str, int, int, str]]] = [[] for _ in range(n_words + 1)]
        states[0].append((0.0, "<s>", "<s>", -1, -1, ""))

        for k in range(n_words):
            cur_beam = states[k]
            if not cur_beam:
                continue
            cur_beam.sort(key=lambda x: x[0], reverse=True)
            cur_beam = cur_beam[:beam_width]
            states[k] = cur_beam

            orig_tok = spans[word_indices[k]][2]
            cands_1 = self._hybrid_word_candidates(
                words[k], orig_tok, ctx_by_k.get(k), preds_map, score_map
            )
            for s_idx, (sc, h2, h1, _, _, _) in enumerate(cur_beam):
                for ar_w, lex_lp in cands_1:
                    lm_lp = self.stat.lm_logp(h2, h1, ar_w)
                    new_sc = sc + lex_lp + self.stat.lambda_lm * lm_lp
                    nh2, nh1 = ("<s>", "<s>") if breaks_after[k] else (h1, ar_w)
                    states[k + 1].append((new_sc, nh2, nh1, k, s_idx, ar_w))

                if k + 1 < n_words and can_merge[k]:
                    two = words[k] + " " + words[k + 1]
                    cands_2 = self.stat.lexicon.get(two)
                    if cands_2:
                        for ar_w, lex_lp in cands_2[:4]:
                            lm_lp = self.stat.lm_logp(h2, h1, ar_w)
                            new_sc = (
                                sc
                                + lex_lp
                                + 2.0 * self.stat.lambda_lm * lm_lp
                                + self.stat.lambda_merge
                            )
                            nh2, nh1 = ("<s>", "<s>") if breaks_after[k + 1] else (h1, ar_w)
                            states[k + 2].append((new_sc, nh2, nh1, k, s_idx, ar_w))

        best_end_idx = max(range(len(states[n_words])), key=lambda idx: states[n_words][idx][0])
        chosen_segments: list[tuple[int, int, str, int]] = []
        pos = n_words
        s_idx = best_end_idx
        while pos > 0:
            _, _, _, prev_k, prev_s_idx, emitted = states[pos][s_idx]
            chosen_segments.append((prev_k, pos, emitted, prev_k))
            pos = prev_k
            s_idx = prev_s_idx
        chosen_segments.reverse()

        word_span_lookup = {sp_i: w_k for w_k, sp_i in enumerate(word_indices)}
        seg_by_start = {start_k: (end_k, emitted) for start_k, end_k, emitted, _ in chosen_segments}

        out_parts: list[str] = []
        end_char = 0
        sp_i = 0
        while sp_i < len(spans):
            s, e, tok, is_w = spans[sp_i]
            out_parts.append(text[end_char:s])
            if is_w:
                w_k = word_span_lookup[sp_i]
                end_k, emitted = seg_by_start[w_k]
                out_parts.append(emitted)
                last_sp_i = word_indices[end_k - 1]
                end_char = spans[last_sp_i][1]
                sp_i = last_sp_i + 1
            else:
                prev_tok = spans[sp_i - 1][2] if sp_i > 0 else None
                next_tok = spans[sp_i + 1][2] if sp_i + 1 < len(spans) else None
                sep_prev = text[spans[sp_i - 1][1] : s] if sp_i > 0 else ""
                sep_next = text[e : spans[sp_i + 1][0]] if sp_i + 1 < len(spans) else ""
                out_parts.append(self.stat._map_punct(tok, prev_tok, next_tok, sep_prev, sep_next))
                end_char = e
                sp_i += 1
        out_parts.append(text[end_char:])
        return clean_arabic_clitics_and_hyphens("".join(out_parts))

    def _hybrid_word_candidates(
        self,
        word: str,
        orig_tok: str,
        ctx_key: str | None,
        preds_map: dict[str, str],
        score_map: dict[tuple[str, str], float],
    ) -> list[tuple[str, float]]:
        if not LATIN_RE.search(word):
            return [(orig_tok, 0.0)]
        cands = self.stat.lexicon.get(word)
        n_pred = preds_map.get(ctx_key, "") if ctx_key else ""

        if cands:
            if ctx_key and self.lambda_neural > 0:
                rescored = []
                for ar_w, lex_lp in cands[:5]:
                    nn_lp = score_map.get((ctx_key, ar_w), 0.0)
                    rescored.append((ar_w, lex_lp + self.lambda_neural * nn_lp))
                for ar_w, lex_lp in cands[5:]:
                    rescored.append((ar_w, lex_lp))
                return rescored
            return list(cands)

        # OOV word: combine neural greedy prediction + char n-gram candidates via LM + neural score
        oov: list[tuple[str, float]] = []
        seen: set[str] = set()
        if n_pred and ARABIC_RE.search(n_pred) and not LATIN_RE.search(n_pred):
            nn_lp = score_map.get((ctx_key, n_pred), -0.3) if ctx_key else -0.3
            oov.append((n_pred, -0.25 + 0.5 * self.lambda_neural * nn_lp))
            seen.add(n_pred)
        for cw, clp in self.stat.char_candidates(word, top_k=2):
            if cw not in seen:
                nn_lp = score_map.get((ctx_key, cw), -1.0) if ctx_key else -1.0
                base_lp = -0.6 + 0.5 * self.lambda_neural * nn_lp if oov else clp
                oov.append((cw, base_lp))
                seen.add(cw)
        return oov or [(orig_tok, 0.0)]

    def predict_batch(self, sentences: list[str], batch_size: int = 256) -> list[str]:
        parsed = []
        all_oov_queries: list[str] = []
        all_score_pairs: list[tuple[str, str]] = []
        for sent in sentences:
            spans, word_indices, words, ctx_by_k, oov_q, s_pairs = (
                self._collect_queries_for_sentence(sent)
            )
            parsed.append((sent, spans, word_indices, words, ctx_by_k))
            all_oov_queries.extend(oov_q)
            all_score_pairs.extend(s_pairs)

        preds_map = (
            self.neural.predict_batch_inputs(all_oov_queries, batch_size=batch_size)
            if all_oov_queries
            else {}
        )
        # Also score OOV neural predictions alongside char candidates for uniform comparison
        for sent, _, _, words, ctx_by_k in parsed:
            del sent
            for k, ctx_key in ctx_by_k.items():
                if self.stat.lexicon.get(words[k]) is None:
                    n_pred = preds_map.get(ctx_key, "")
                    if n_pred and ARABIC_RE.search(n_pred) and not LATIN_RE.search(n_pred):
                        all_score_pairs.append((ctx_key, n_pred))

        score_map = (
            self.neural.score_candidates_batch(all_score_pairs, batch_size=batch_size)
            if all_score_pairs
            else {}
        )
        return [
            self._decode_one(sent, spans, w_idx, words, ctx_by_k, preds_map, score_map)
            for sent, spans, w_idx, words, ctx_by_k in parsed
        ]

    def predict(self, sentence: str) -> str:
        return self.predict_batch([sentence])[0]


def auto_select_best_neural_ckpt(models_dir: Path = PROJECT / "results/models") -> Path:
    """Pick the contextual neural checkpoint with the lowest validation word CER."""
    import torch

    candidates = [
        models_dir / "rnn_context_best.pt",
        models_dir / "transformer_context_best.pt",
    ]
    best_path = None
    best_cer = 1e9
    for p in candidates:
        if p.exists():
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            cer = ckpt.get("best_val_cer", 1e9)
            if cer < best_cer:
                best_cer = cer
                best_path = p
    if best_path is None:
        raise FileNotFoundError("No contextual neural checkpoint found in results/models/")
    return best_path


def tune_hybrid(
    stat_path: Path = PROJECT / "results/models/statistical_lm.pkl.gz",
    neural_ckpt: Path | None = None,
    tune_path: Path = PROJECT / "results/pairs_v2/dev_tune_1k.tsv",
    config_out: Path = PROJECT / "results/models/hybrid_config.json",
) -> dict:
    t0 = time.monotonic()
    if neural_ckpt is None:
        neural_ckpt = auto_select_best_neural_ckpt()
    stat = StatisticalLMTransliterator.load(stat_path)
    neural = NeuralSentenceTransliterator.from_checkpoint(neural_ckpt)

    with tune_path.open(encoding="utf-8", newline="") as f:
        tune_pairs = [(r["ID"], r["Franco"], r["Egyptian"]) for r in csv.DictReader(f, delimiter="\t")]

    hybrid = HybridTransliterator(stat, neural)
    best_cer = 1e9
    best_cfg = {"lambda_lm": stat.lambda_lm, "lambda_neural": 0.6, "ambig_thresh": 0.90}

    for lam_lm in (0.05, 0.12, 0.20):
        stat.lambda_lm = lam_lm
        for ambig in (0.80, 0.92):
            hybrid.ambig_thresh = ambig
            for lam_nn in (0.0, 0.4, 0.8, 1.2):
                hybrid.lambda_neural = lam_nn
                preds = hybrid.predict_batch([p[1] for p in tune_pairs])
                pred_map = {p[1]: h for p, h in zip(tune_pairs, preds)}
                res = evaluate_predictions(tune_pairs, lambda s: pred_map[s])
                cer = res["all"]["CER"]
                print(
                    f"  hybrid tune lm={lam_lm:.2f} ambig={ambig:.2f} nn={lam_nn:.2f} -> CER={cer*100:.3f}%",
                    flush=True,
                )
                if cer < best_cer:
                    best_cer = cer
                    best_cfg = {"lambda_lm": lam_lm, "lambda_neural": lam_nn, "ambig_thresh": ambig}

    payload = {
        "neural_ckpt": str(neural_ckpt),
        "best_tune_cer": best_cer,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        **best_cfg,
    }
    config_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = config_out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(config_out)
    print(f"Saved best hybrid config to {config_out}: {payload}", flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--stat-path", type=Path, default=PROJECT / "results/models/statistical_lm.pkl.gz")
    parser.add_argument("--neural-ckpt", type=Path, default=None)
    parser.add_argument("--config-out", type=Path, default=PROJECT / "results/models/hybrid_config.json")
    args = parser.parse_args()
    if args.tune:
        tune_hybrid(
            stat_path=args.stat_path,
            neural_ckpt=args.neural_ckpt,
            config_out=args.config_out,
        )


if __name__ == "__main__":
    main()
