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
    PROCLITIC_AR_PREFIXES,
    build_context_window,
    clean_arabic_clitics_and_hyphens,
    normalize_mixed_and_digit_tokens,
    tokenize_with_spans,
)
from modeling.metrics import evaluate_predictions
from modeling.models.repair_stage import PostDecodeRepairer
from modeling.models.statistical_lm import StatisticalLMTransliterator
from modeling.train_neural import NeuralSentenceTransliterator


def clean_arabic_post(text: str) -> str:
    """Clean unambiguous Arabic clitic/article spacing and inter-Arabic hyphens."""
    return clean_arabic_clitics_and_hyphens(text)


class HybridTransliterator:
    """Combines StatisticalLMTransliterator, neural candidate scoring, and Stage 5 repair."""

    def __init__(
        self,
        stat_model: StatisticalLMTransliterator,
        neural_model: NeuralSentenceTransliterator,
        lambda_neural: float = 0.6,
        ambig_thresh: float = 0.90,
        neural_bonus: float | None = None,
        trans_model: NeuralSentenceTransliterator | None = None,
        lambda_trans: float = 0.0,
        enable_repair: bool = True,
        repair_lm_weight: float = 0.25,
        repair_margin: float = 0.45,
        use_protected_spans: bool = False,
        beam_width: int = 8,
        dual_neural_oov: bool = False,
        oov_char_topk: int = 2,
        repair_cand_limit: int = 5,
        ambig_neural_oov_rescue: bool = False,
        reranker=None,
    ):
        self.stat = stat_model
        self.neural = neural_model
        self.trans_neural = trans_model
        self.lambda_neural = lambda_neural if neural_bonus is None else neural_bonus
        self.lambda_trans = lambda_trans
        self.ambig_thresh = ambig_thresh
        self.enable_repair = enable_repair
        self.use_protected_spans = use_protected_spans
        self.beam_width = beam_width
        self.dual_neural_oov = dual_neural_oov
        self.oov_char_topk = oov_char_topk
        self.ambig_neural_oov_rescue = ambig_neural_oov_rescue
        self.repairer = PostDecodeRepairer(
            stat_model,
            lm_weight=repair_lm_weight,
            repair_margin=repair_margin,
            cand_limit=repair_cand_limit,
            reranker=reranker,
        )

    @classmethod
    def load(
        cls,
        stat_path: Path = PROJECT / "results/models/statistical_lm.pkl.gz",
        neural_ckpt: Path | None = None,
        config_path: Path = PROJECT / "results/models/hybrid_config.json",
        trans_ckpt: Path | None = None,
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

        trans_model = None
        trans_ckpt_str = trans_ckpt or cfg.get("trans_ckpt")
        if trans_ckpt_str and Path(trans_ckpt_str).exists() and (cfg.get("lambda_trans", 0.0) > 0 or cfg.get("dual_neural_oov", False) or cfg.get("reranker_path")):
            if Path(trans_ckpt_str).resolve() != Path(neural_ckpt).resolve():
                trans_model = NeuralSentenceTransliterator.from_checkpoint(Path(trans_ckpt_str))

        reranker = None
        reranker_str = cfg.get("reranker_path")
        if reranker_str and Path(reranker_str).exists():
            from iterative.reranker import LinearContextualReranker

            reranker = LinearContextualReranker.load(Path(reranker_str))

        return cls(
            stat_model=stat,
            neural_model=neural,
            lambda_neural=cfg.get("lambda_neural", cfg.get("neural_bonus", 0.6)),
            ambig_thresh=cfg.get("ambig_thresh", 0.90),
            trans_model=trans_model,
            lambda_trans=cfg.get("lambda_trans", 0.0),
            enable_repair=cfg.get("enable_repair", True),
            repair_lm_weight=cfg.get("repair_lm_weight", 0.25),
            repair_margin=cfg.get("repair_margin", 0.45),
            use_protected_spans=cfg.get("use_protected_spans", False),
            beam_width=cfg.get("beam_width", 8),
            dual_neural_oov=cfg.get("dual_neural_oov", False),
            oov_char_topk=cfg.get("oov_char_topk", 2),
            repair_cand_limit=cfg.get("repair_cand_limit", 5),
            ambig_neural_oov_rescue=cfg.get("ambig_neural_oov_rescue", False),
            reranker=reranker,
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
        str,
        list[tuple[int, int, str, bool]],
        list[int],
        list[str],
        dict[int, str],
        list[str],
        list[tuple[str, str]],
    ]:
        sent = normalize_mixed_and_digit_tokens(sent)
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
                    for cw, _ in self.stat.char_candidates(w, top_k=self.oov_char_topk):
                        score_pairs.append((ctx_key, cw))
                elif cands:
                    if self.ambig_neural_oov_rescue and cands[0][1] < -0.6:
                        oov_queries.append(ctx_key)
                    for ar_w, _ in cands[:6]:
                        score_pairs.append((ctx_key, ar_w))
        return sent, spans, word_indices, words, ctx_by_k, oov_queries, score_pairs

    def _decode_one(
        self,
        text: str,
        spans: list[tuple[int, int, str, bool]],
        word_indices: list[int],
        words: list[str],
        ctx_by_k: dict[int, str],
        preds_map: dict[str, str],
        score_map: dict[tuple[str, str], float],
        trans_score_map: dict[tuple[str, str], float],
        trans_preds_map: dict[str, str] | None = None,
        beam_width: int | None = None,
    ) -> str:
        bw = self.beam_width if beam_width is None else beam_width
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
        is_hyphen_merge = [False] * max(0, n_words - 1)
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
                    is_hyphen_merge[k] = True

        breaks_after = [False] * n_words
        for k in range(n_words - 1):
            between = text[spans[word_indices[k]][1] : spans[word_indices[k + 1]][0]]
            if any(ch in between for ch in ".!?؟\n\r"):
                breaks_after[k] = True

        states: list[list[tuple[float, str, str, int, int, str]]] = [[] for _ in range(n_words + 1)]
        states[0].append((0.0, "<s>", "<s>", -1, -1, ""))
        neural_rel_scores: dict[tuple[int, str], float] = {}
        rnn_rel_scores: dict[tuple[int, str], float] = {}
        trans_rel_scores: dict[tuple[int, str], float] = {}

        for k in range(n_words):
            cur_beam = states[k]
            if not cur_beam:
                continue
            cur_beam.sort(key=lambda x: x[0], reverse=True)
            cur_beam = cur_beam[:bw]
            states[k] = cur_beam

            orig_tok = spans[word_indices[k]][2]
            cands_1, rel_map_k, rnn_k, tr_k = self._hybrid_word_candidates(
                words[k],
                orig_tok,
                ctx_by_k.get(k),
                preds_map,
                score_map,
                trans_score_map,
                trans_preds_map=trans_preds_map,
            )
            for ar_w, nrel in rel_map_k.items():
                neural_rel_scores[(k, ar_w)] = nrel
            for ar_w, rval in rnn_k.items():
                rnn_rel_scores[(k, ar_w)] = rval
            for ar_w, tval in tr_k.items():
                trans_rel_scores[(k, ar_w)] = tval

            if k < n_words - 1 and is_hyphen_merge[k] and LATIN_RE.search(words[k]):
                bound_pref = PROCLITIC_AR_PREFIXES[words[k]][0]
                filtered = [
                    (ar_w, lp)
                    for ar_w, lp in cands_1
                    if not (words[k] in ("l", "le", "li", "lel", "ll") and ar_w == "إلى")
                ]
                if not any(ar_w == bound_pref for ar_w, _ in filtered):
                    filtered.append((bound_pref, -0.1))
                cands_1 = filtered or [(bound_pref, -0.1)]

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
                        hyph_bonus = 1.8 if is_hyphen_merge[k] else 0.0
                        for ar_w, lex_lp in cands_2[:4]:
                            lm_lp = self.stat.lm_logp(h2, h1, ar_w)
                            new_sc = (
                                sc
                                + lex_lp
                                + 2.0 * self.stat.lambda_lm * lm_lp
                                + self.stat.lambda_merge
                                + hyph_bonus
                            )
                            nh2, nh1 = ("<s>", "<s>") if breaks_after[k + 1] else (h1, ar_w)
                            states[k + 2].append((new_sc, nh2, nh1, k, s_idx, ar_w))

        best_end_idx = max(range(len(states[n_words])), key=lambda idx: states[n_words][idx][0])
        chosen_segments: list[tuple[int, int, str]] = []
        pos = n_words
        s_idx = best_end_idx
        while pos > 0:
            _, _, _, prev_k, prev_s_idx, emitted = states[pos][s_idx]
            chosen_segments.append((prev_k, pos, emitted))
            pos = prev_k
            s_idx = prev_s_idx
        chosen_segments.reverse()

        if self.enable_repair:
            chosen_segments = self.repairer.repair_segments(
                words,
                chosen_segments,
                breaks_after,
                neural_scores=neural_rel_scores,
                rnn_rel_scores=rnn_rel_scores,
                trans_rel_scores=trans_rel_scores,
            )

        word_span_lookup = {sp_i: w_k for w_k, sp_i in enumerate(word_indices)}
        seg_by_start = {start_k: (end_k, emitted) for start_k, end_k, emitted in chosen_segments}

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
        rebuilt = "".join(out_parts)
        return self.repairer.repair_text(rebuilt) if self.enable_repair else clean_arabic_clitics_and_hyphens(rebuilt)

    def _hybrid_word_candidates(
        self,
        word: str,
        orig_tok: str,
        ctx_key: str | None,
        preds_map: dict[str, str],
        score_map: dict[tuple[str, str], float],
        trans_score_map: dict[tuple[str, str], float] | None = None,
        trans_preds_map: dict[str, str] | None = None,
    ) -> tuple[list[tuple[str, float]], dict[str, float], dict[str, float], dict[str, float]]:
        if not LATIN_RE.search(word):
            return [(orig_tok, 0.0)], {}, {}, {}
        cands = self.stat.lexicon.get(word)
        n_pred = preds_map.get(ctx_key, "") if ctx_key else ""
        t_pred = (trans_preds_map or {}).get(ctx_key, "") if ctx_key else ""
        t_map = trans_score_map or {}

        if cands:
            rel_out: dict[str, float] = {}
            rnn_rel_out: dict[str, float] = {}
            tr_rel_out: dict[str, float] = {}
            need_nn = self.lambda_neural > 0 or self.repairer.reranker is not None
            need_tr = self.trans_neural is not None and (self.lambda_trans > 0 or self.repairer.reranker is not None)
            if ctx_key and (need_nn or need_tr):
                top_c = list(cands[:6])
                if (
                    self.ambig_neural_oov_rescue
                    and n_pred
                    and ARABIC_RE.search(n_pred)
                    and not LATIN_RE.search(n_pred)
                    and top_c
                    and top_c[0][1] < -0.6
                    and n_pred not in {w for w, _ in top_c}
                ):
                    top_c.append((n_pred, min(top_c[-1][1], -2.2)))
                top_set = {w for w, _ in top_c}
                raw_nn = [score_map.get((ctx_key, ar_w), -5.0) for ar_w, _ in top_c]
                max_nn = max(raw_nn) if raw_nn else 0.0
                raw_tr = [t_map.get((ctx_key, ar_w), -5.0) for ar_w, _ in top_c]
                max_tr = max(raw_tr) if raw_tr else 0.0
                rescored = []
                for (ar_w, lex_lp), nn_lp, tr_lp in zip(top_c, raw_nn, raw_tr):
                    rel_nn = max(-4.0, nn_lp - max_nn) if need_nn else 0.0
                    rel_tr = max(-4.0, tr_lp - max_tr) if need_tr else 0.0
                    rnn_rel_out[ar_w] = rel_nn
                    tr_rel_out[ar_w] = rel_tr
                    bonus = (
                        (self.lambda_neural * rel_nn if self.lambda_neural > 0 else 0.0)
                        + (self.lambda_trans * rel_tr if (self.trans_neural is not None and self.lambda_trans > 0) else 0.0)
                    )
                    rel_out[ar_w] = bonus
                    rescored.append((ar_w, lex_lp + bonus))
                for ar_w, lex_lp in cands[6:]:
                    if ar_w in top_set:
                        continue
                    tail_pen = -2.5 * (self.lambda_neural + self.lambda_trans)
                    rescored.append((ar_w, lex_lp + tail_pen))
                return rescored, rel_out, rnn_rel_out, tr_rel_out
            return list(cands), rel_out, rnn_rel_out, tr_rel_out

        # OOV word: combine neural greedy prediction(s) + char n-gram candidates via LM + relative neural score
        oov: list[tuple[str, float]] = []
        seen: set[str] = set()
        if n_pred and ARABIC_RE.search(n_pred) and not LATIN_RE.search(n_pred):
            oov.append((n_pred, -0.25))
            seen.add(n_pred)
        if self.dual_neural_oov and t_pred and ARABIC_RE.search(t_pred) and not LATIN_RE.search(t_pred) and t_pred not in seen:
            oov.append((t_pred, -0.35 if oov else -0.25))
            seen.add(t_pred)
        for cw, clp in self.stat.char_candidates(word, top_k=self.oov_char_topk):
            if cw not in seen:
                base_lp = -0.55 if oov else clp
                oov.append((cw, base_lp))
                seen.add(cw)
        if not oov:
            return [(orig_tok, 0.0)], {}, {}, {}
        if ctx_key and self.lambda_neural > 0 and len(oov) > 1:
            raw_nn = [score_map.get((ctx_key, ar_w), -5.0) for ar_w, _ in oov]
            max_nn = max(raw_nn)
            oov = [
                (ar_w, lp + 0.5 * self.lambda_neural * max(-4.0, nn_lp - max_nn))
                for (ar_w, lp), nn_lp in zip(oov, raw_nn)
            ]
        return oov, {}, {}, {}

    def predict_batch(self, sentences: list[str], batch_size: int = 256) -> list[str]:
        masked_meta: list[tuple[list, tuple[str, str]] | None] = []
        working_sentences: list[str] = []
        if self.use_protected_spans:
            from modeling.protected_spans import mask_protected_spans, restore_protected_spans

            for orig_sent in sentences:
                masked, p_spans, p_delim = mask_protected_spans(orig_sent)
                working_sentences.append(masked)
                masked_meta.append((p_spans, p_delim) if p_spans else None)
        else:
            working_sentences = list(sentences)
            masked_meta = [None] * len(sentences)

        parsed = []
        all_oov_queries: list[str] = []
        all_score_pairs: list[tuple[str, str]] = []
        for orig_sent in working_sentences:
            sent, spans, word_indices, words, ctx_by_k, oov_q, s_pairs = (
                self._collect_queries_for_sentence(orig_sent)
            )
            parsed.append((sent, spans, word_indices, words, ctx_by_k))
            all_oov_queries.extend(oov_q)
            all_score_pairs.extend(s_pairs)

        preds_map = (
            self.neural.predict_batch_inputs(all_oov_queries, batch_size=batch_size)
            if all_oov_queries
            else {}
        )
        trans_preds_map = (
            self.trans_neural.predict_batch_inputs(all_oov_queries, batch_size=batch_size)
            if (all_oov_queries and self.dual_neural_oov and self.trans_neural is not None)
            else {}
        )
        # Also score OOV neural predictions alongside char candidates for uniform comparison
        for sent, _, _, words, ctx_by_k in parsed:
            del sent
            for k, ctx_key in ctx_by_k.items():
                cands = self.stat.lexicon.get(words[k])
                if cands is None:
                    n_pred = preds_map.get(ctx_key, "")
                    if n_pred and ARABIC_RE.search(n_pred) and not LATIN_RE.search(n_pred):
                        all_score_pairs.append((ctx_key, n_pred))
                    t_pred = trans_preds_map.get(ctx_key, "")
                    if t_pred and ARABIC_RE.search(t_pred) and not LATIN_RE.search(t_pred):
                        all_score_pairs.append((ctx_key, t_pred))
                elif self.ambig_neural_oov_rescue and cands[0][1] < -0.6:
                    n_pred = preds_map.get(ctx_key, "")
                    if (
                        n_pred
                        and ARABIC_RE.search(n_pred)
                        and not LATIN_RE.search(n_pred)
                        and n_pred not in {w for w, _ in cands[:6]}
                    ):
                        all_score_pairs.append((ctx_key, n_pred))

        score_map = (
            self.neural.score_candidates_batch(all_score_pairs, batch_size=batch_size)
            if all_score_pairs
            else {}
        )
        trans_score_map = (
            self.trans_neural.score_candidates_batch(all_score_pairs, batch_size=batch_size)
            if (all_score_pairs and self.trans_neural is not None and (self.lambda_trans > 0 or self.repairer.reranker is not None))
            else {}
        )
        decoded = [
            self._decode_one(
                sent, spans, w_idx, words, ctx_by_k, preds_map, score_map, trans_score_map, trans_preds_map=trans_preds_map
            )
            for sent, spans, w_idx, words, ctx_by_k in parsed
        ]
        if self.use_protected_spans:
            out: list[str] = []
            for pred, meta in zip(decoded, masked_meta):
                if meta is None:
                    out.append(pred)
                else:
                    restored, _ = restore_protected_spans(pred, meta[0], meta[1])
                    out.append(restored)
            return out
        return decoded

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
    trans_ckpt: Path | None = None,
    tune_path: Path = PROJECT / "results/pairs_v2/dev_tune_1k.tsv",
    config_out: Path = PROJECT / "results/models/hybrid_config.json",
) -> dict:
    t0 = time.monotonic()
    if neural_ckpt is None:
        neural_ckpt = auto_select_best_neural_ckpt()
    if trans_ckpt is None:
        cand_tr = PROJECT / "results/models/transformer_context_best.pt"
        if cand_tr.exists() and cand_tr.resolve() != Path(neural_ckpt).resolve():
            trans_ckpt = cand_tr

    stat = StatisticalLMTransliterator.load(stat_path)
    neural = NeuralSentenceTransliterator.from_checkpoint(neural_ckpt)
    trans_neural = (
        NeuralSentenceTransliterator.from_checkpoint(trans_ckpt)
        if trans_ckpt is not None and trans_ckpt.exists()
        else None
    )

    with tune_path.open(encoding="utf-8", newline="") as f:
        tune_pairs = [(r["ID"], r["Franco"], r["Egyptian"]) for r in csv.DictReader(f, delimiter="\t")]

    hybrid = HybridTransliterator(stat, neural, trans_model=trans_neural)
    best_cer = 1e9
    best_cfg = {
        "lambda_lm": stat.lambda_lm,
        "lambda_neural": 0.6,
        "lambda_trans": 0.0,
        "ambig_thresh": 0.90,
        "enable_repair": True,
        "repair_lm_weight": 0.25,
        "repair_margin": 0.45,
    }

    trans_grid = (0.0, 0.12) if trans_neural is not None else (0.0,)
    for lam_lm in (0.06, 0.12, 0.20):
        stat.lambda_lm = lam_lm
        for ambig in (0.85, 0.94):
            hybrid.ambig_thresh = ambig
            for lam_nn in (0.0, 0.15, 0.30, 0.50):
                hybrid.lambda_neural = lam_nn
                for lam_tr in trans_grid:
                    hybrid.lambda_trans = lam_tr
                    preds = hybrid.predict_batch([p[1] for p in tune_pairs])
                    pred_map = {p[1]: h for p, h in zip(tune_pairs, preds)}
                    res = evaluate_predictions(tune_pairs, lambda s: pred_map[s])
                    cer = res["all"]["CER"]
                    print(
                        f"  hybrid tune lm={lam_lm:.2f} ambig={ambig:.2f} nn={lam_nn:.2f} tr={lam_tr:.2f} -> CER={cer*100:.3f}%",
                        flush=True,
                    )
                    if cer < best_cer:
                        best_cer = cer
                        best_cfg["lambda_lm"] = lam_lm
                        best_cfg["lambda_neural"] = lam_nn
                        best_cfg["lambda_trans"] = lam_tr
                        best_cfg["ambig_thresh"] = ambig

    # Tune Stage 5 PostDecodeRepairer parameters on top of best hybrid parameters
    stat.lambda_lm = best_cfg["lambda_lm"]
    hybrid.lambda_neural = best_cfg["lambda_neural"]
    hybrid.lambda_trans = best_cfg["lambda_trans"]
    hybrid.ambig_thresh = best_cfg["ambig_thresh"]
    for rep_w in (0.15, 0.25, 0.40):
        hybrid.repairer.lm_weight = rep_w
        for rep_m in (0.25, 0.45, 0.75):
            hybrid.repairer.repair_margin = rep_m
            preds = hybrid.predict_batch([p[1] for p in tune_pairs])
            pred_map = {p[1]: h for p, h in zip(tune_pairs, preds)}
            res = evaluate_predictions(tune_pairs, lambda s: pred_map[s])
            cer = res["all"]["CER"]
            print(
                f"  repair tune r_lm={rep_w:.2f} margin={rep_m:.2f} -> CER={cer*100:.3f}%",
                flush=True,
            )
            if cer < best_cer:
                best_cer = cer
                best_cfg["repair_lm_weight"] = rep_w
                best_cfg["repair_margin"] = rep_m

    payload = {
        "neural_ckpt": str(neural_ckpt),
        "trans_ckpt": str(trans_ckpt) if trans_neural is not None and best_cfg["lambda_trans"] > 0 else None,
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
