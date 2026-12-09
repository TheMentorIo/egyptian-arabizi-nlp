"""Stage 5 Post-Decode Contextual Repair Module for Egyptian Arabizi -> Arabic."""
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from cleaning.phonetics import ARABIC_RE, LATIN_RE, edit_distance, soft_skeleton
from modeling.features import clean_arabic_clitics_and_hyphens

REPEAT_CYCLE_RE = re.compile(r"(.{2,4})\1{2,}")
DOUBLE_WAW_RE = re.compile(r"\bوو([\u0621-\u064A]{2,})\b")


class PostDecodeRepairer:
    """Repairs structural artifacts, OOV repetition loops, and left+right LM homograph mismatches."""

    def __init__(
        self,
        stat_model,
        lm_weight: float = 0.25,
        repair_margin: float = 0.45,
        skel_weight: float = 2.5,
        cand_limit: int = 5,
        reranker=None,
    ):
        self.stat = stat_model
        self.lm_weight = lm_weight
        self.repair_margin = repair_margin
        self.skel_weight = skel_weight
        self.cand_limit = cand_limit
        self.reranker = reranker

    def _bi_trigram_score(self, w_l2: str, w_l1: str, cand: str, w_r1: str, w_r2: str) -> float:
        score = self.stat.lm_logp(w_l2, w_l1, cand)
        if w_r1 != "</s>":
            score += self.stat.lm_logp(w_l1, cand, w_r1)
        if w_r2 != "</s>":
            score += self.stat.lm_logp(cand, w_r1, w_r2)
        return score

    @staticmethod
    def _skeleton_norm_dist(franco_src: str, ar_cand: str) -> float:
        sf = soft_skeleton(franco_src)
        sa = soft_skeleton(ar_cand)
        if not sf or not sa:
            return 1.0
        return edit_distance(sf, sa) / max(len(sf), len(sa))

    def _is_corrupted_oov(self, franco_src: str, ar_emitted: str) -> bool:
        if not ar_emitted or LATIN_RE.search(ar_emitted):
            return True
        if REPEAT_CYCLE_RE.search(ar_emitted):
            return True
        if len(ar_emitted) > max(8, 2 * len(franco_src) + 2):
            return True
        return False

    def repair_segments(
        self,
        franco_words: list[str],
        chosen_segments: list[tuple[int, int, str]],
        breaks_after: list[bool],
        neural_scores: dict[tuple[int, str], float] | None = None,
        rnn_rel_scores: dict[tuple[int, str], float] | None = None,
        trans_rel_scores: dict[tuple[int, str], float] | None = None,
    ) -> list[tuple[int, int, str]]:
        """Repair decoded segments using full left+right Arabic LM context and phonetic guards."""
        if not chosen_segments:
            return chosen_segments

        n_segs = len(chosen_segments)
        segs = list(chosen_segments)
        ar_list = [em for _, _, em in segs]

        # Pass A: OOV corruption / repetition / double-waw repair per segment
        for idx, (sk, ek, em) in enumerate(segs):
            fp = " ".join(franco_words[sk:ek])
            if not LATIN_RE.search(fp):
                continue

            # Guard against accidental double-waw from non-w-initial source tokens
            if (
                em.startswith("وو")
                and len(em) >= 4
                and not fp.startswith(("w", "o", "u", "v"))
            ):
                stripped = em[1:]
                u_em = self.stat.unigrams.get(em, -99.0)
                u_st = self.stat.unigrams.get(stripped, -99.0)
                if u_st >= u_em - 1.0:
                    ar_list[idx] = stripped
                    segs[idx] = (sk, ek, stripped)
                    em = stripped

            cands_raw = self.stat.lexicon.get(fp)
            if cands_raw is None and self._is_corrupted_oov(fp, em):
                pool = [cw for cw, _ in self.stat.char_candidates(fp, top_k=3)]
                l2 = "<s>" if idx < 2 or breaks_after[segs[idx - 2][1] - 1] or breaks_after[segs[idx - 1][1] - 1] else ar_list[idx - 2]
                l1 = "<s>" if idx < 1 or breaks_after[segs[idx - 1][1] - 1] else ar_list[idx - 1]
                r1 = "</s>" if idx + 1 >= n_segs or breaks_after[ek - 1] else ar_list[idx + 1]
                r2 = "</s>" if idx + 2 >= n_segs or breaks_after[ek - 1] or breaks_after[segs[idx + 1][1] - 1] else ar_list[idx + 2]
                best_cand = em
                best_sc = -1e9
                for cand in pool:
                    if LATIN_RE.search(cand) or not ARABIC_RE.search(cand):
                        continue
                    s_dist = self._skeleton_norm_dist(fp, cand)
                    sc = -self.skel_weight * s_dist + self.lm_weight * self._bi_trigram_score(l2, l1, cand, r1, r2)
                    if sc > best_sc:
                        best_sc = sc
                        best_cand = cand
                if best_cand != em and not LATIN_RE.search(best_cand):
                    ar_list[idx] = best_cand
                    segs[idx] = (sk, ek, best_cand)

        # Pass B: Left+Right bidirectional LM contextual rescoring on ambiguous lexicon segments
        n_scores = neural_scores or {}
        r_rel = rnn_rel_scores or {}
        t_rel = trans_rel_scores or {}
        for idx, (sk, ek, cur_em) in enumerate(segs):
            if cur_em in ("ل", "لل", "ب", "ف", "ك", "و", "ال", "وال", "بال", "في ال", "على ال"):
                continue
            fp = " ".join(franco_words[sk:ek])
            if not LATIN_RE.search(fp):
                continue
            lex_cands = self.stat.lexicon.get(fp)
            if not lex_cands or len(lex_cands) < 2:
                continue
            top_lex = lex_cands[0][1]
            # Only reconsider segments that had genuine lexicon ambiguity or alternative candidates.
            if top_lex > -0.05:
                continue

            l2 = "<s>" if idx < 2 or breaks_after[segs[idx - 2][1] - 1] or breaks_after[segs[idx - 1][1] - 1] else ar_list[idx - 2]
            l1 = "<s>" if idx < 1 or breaks_after[segs[idx - 1][1] - 1] else ar_list[idx - 1]
            r1 = "</s>" if idx + 1 >= n_segs or breaks_after[ek - 1] else ar_list[idx + 1]
            r2 = "</s>" if idx + 2 >= n_segs or breaks_after[ek - 1] or breaks_after[segs[idx + 1][1] - 1] else ar_list[idx + 2]

            top_slice = lex_cands[: self.cand_limit]
            cand_map = {ar_w: lp for ar_w, lp in top_slice}
            if cur_em not in cand_map:
                continue

            cur_sdist = self._skeleton_norm_dist(fp, cur_em)
            top1_w = lex_cands[0][0]
            if self.reranker is not None:
                cur_score = self.reranker.score(
                    self.stat, fp, cur_em, cand_map[cur_em], cur_em == top1_w,
                    l2, l1, r1, r2, cur_sdist,
                    r_rel.get((sk, cur_em), 0.0), t_rel.get((sk, cur_em), 0.0),
                )
            else:
                cur_score = (
                    cand_map[cur_em]
                    + self.lm_weight * self._bi_trigram_score(l2, l1, cur_em, r1, r2)
                    - self.skel_weight * cur_sdist
                    + n_scores.get((sk, cur_em), 0.0)
                )
            best_w = cur_em
            best_sc = cur_score
            for cand_w, lex_lp in top_slice:
                if cand_w == cur_em or LATIN_RE.search(cand_w) or " " in cand_w and " " not in fp:
                    continue
                if cand_w.startswith("و") and not cur_em.startswith("و") and not fp.startswith(("w", "o", "u", "v")):
                    continue
                sdist = self._skeleton_norm_dist(fp, cand_w)
                if sdist > cur_sdist + 0.25:
                    continue
                if self.reranker is not None:
                    sc = self.reranker.score(
                        self.stat, fp, cand_w, lex_lp, cand_w == top1_w,
                        l2, l1, r1, r2, sdist,
                        r_rel.get((sk, cand_w), 0.0), t_rel.get((sk, cand_w), 0.0),
                    )
                else:
                    sc = (
                        lex_lp
                        + self.lm_weight * self._bi_trigram_score(l2, l1, cand_w, r1, r2)
                        - self.skel_weight * sdist
                        + n_scores.get((sk, cand_w), 0.0)
                    )
                if sc > best_sc:
                    best_sc = sc
                    best_w = cand_w

            if best_w != cur_em and (best_sc - cur_score) >= self.repair_margin:
                ar_list[idx] = best_w
                segs[idx] = (sk, ek, best_w)

        return segs

    def repair_text(self, text: str) -> str:
        """Apply structural & LM-verified double-waw cleanup to an already reconstructed string."""
        cleaned = clean_arabic_clitics_and_hyphens(text)

        def _fix_double_waw(m: re.Match) -> str:
            full = m.group(0)
            stem = "و" + m.group(1)
            u_full = self.stat.unigrams.get(full, -99.0)
            u_stem = self.stat.unigrams.get(stem, -99.0)
            # Only collapse "ووX" when unattested/rare garbage (protect valid "وواضحة", "وواحد", etc.)
            if full not in self.stat.unigrams or u_stem > u_full + 7.0:
                if u_stem > u_full + 2.0:
                    return stem
            return full

        return DOUBLE_WAW_RE.sub(_fix_double_waw, cleaned)
