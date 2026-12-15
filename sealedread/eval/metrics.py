"""Metrics (Mục 6.5).

- Answer: EM, F1 (internal set), sub-EM (HotpotQA/2Wiki files of MemAgent/PARSER), mean answer length.
- Locate: P, R, F2 of <locate> vs G; Recall@3 per round.
    P = |(G ∪ G+) ∩ S| / |S|,  R = |G ∩ S| / |G|,  F2 = 5PR / (4P + R)
- Noise robustness: noise-stuck rate (among wrong answers, the share whose answer equals a value that
  appears only in distractor passages).
- Mechanism/behaviour: hop-jump rate and its excess over the BM25 baseline, accuracy under ID permutation,
  UCR (correct answers absent from the pasted text, open answers), valid-solution rate, rounds, R_max hits.
- Gains vs the base model on the same backbone: Δ_base, error reduction, retention.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

from ..data.types import ANS_COMPARISON, ANS_YESNO, DISTRACTOR_KINDS, GOLD, Example
from ..protocol.tags import LABEL_RE
from ..protocol.transcript import Transcript
from ..retrieval.bm25 import BM25
from ..text import contains_answer, normalize_answer


# ----------------------------------------------------------------------------- answers
def exact_match(pred: str | None, golds: Sequence[str]) -> float:
    if pred is None:
        return 0.0
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds if g is not None))


def f1_score(pred: str | None, golds: Sequence[str]) -> float:
    if pred is None:
        return 0.0
    best = 0.0
    p_toks = normalize_answer(pred).split()
    for g in golds:
        g_toks = normalize_answer(g).split()
        if not p_toks or not g_toks:
            best = max(best, float(p_toks == g_toks))
            continue
        # yes/no/noanswer must match exactly (HotpotQA convention)
        if normalize_answer(pred) in ("yes", "no") or normalize_answer(g) in ("yes", "no"):
            best = max(best, float(normalize_answer(pred) == normalize_answer(g)))
            continue
        common = Counter(p_toks) & Counter(g_toks)
        same = sum(common.values())
        if same == 0:
            continue
        prec, rec = same / len(p_toks), same / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def sub_exact_match(pred: str | None, golds: Sequence[str]) -> float:
    """sub-EM: a normalized gold answer is contained in the normalized prediction (MemAgent / PARSER)."""
    if pred is None:
        return 0.0
    p = normalize_answer(pred)
    return float(any(normalize_answer(g) and normalize_answer(g) in p for g in golds))


def golds_of(ex: Example) -> list[str]:
    return [ex.answer, *ex.aliases]


# ----------------------------------------------------------------------------- locate
@dataclass
class LocateScores:
    P: float
    R: float
    F2: float
    n_selected: int


def locate_prf(gold: set[int], also_ok: set[int], selected: Iterable[int]) -> LocateScores:
    S = set(selected)
    if not S:
        return LocateScores(0.0, 0.0 if gold else 1.0, 0.0, 0)
    P = len((gold | also_ok) & S) / len(S)
    R = (len(gold & S) / len(gold)) if gold else 1.0
    F2 = (5 * P * R / (4 * P + R)) if (4 * P + R) > 0 else 0.0
    return LocateScores(P, R, F2, len(S))


def locate_scores(ex: Example, tr: Transcript) -> LocateScores:
    return locate_prf(ex.gold_ids, ex.also_ok_ids, tr.selected_ids)


def recall_at_3_per_round(ex: Example, tr: Transcript) -> list[float]:
    """Per round: share of the still-missing gold chunks (capped at 3) that the round selected."""
    gold = ex.gold_ids
    pasted: set[int] = set()
    out = []
    for e in tr.events:
        if e["t"] == "locate":
            missing = gold - pasted
            if missing:
                hit = len(missing & set(e["ids"][:3]))
                out.append(hit / min(3, len(missing)))
        elif e["t"] == "knowledge":
            pasted.update(e["ids"])
    return out


def ranking_recall_at_k(gold: set[int], ranking: Sequence[int], k: int = 3) -> float:
    if not gold:
        return 1.0
    return len(gold & set(ranking[:k])) / min(k, len(gold))


def cited_ids(text: str) -> list[int]:
    return [int(m) for m in LABEL_RE.findall(text)]


def rec_cite(ex: Example, cot_text: str) -> float:
    g = ex.gold_ids
    return len(g & set(cited_ids(cot_text))) / len(g) if g else 1.0


# ----------------------------------------------------------------------------- noise / mechanism
def pasted_text(ex: Example, tr: Transcript) -> str:
    by = ex.chunk_by_id()
    return "\n".join(by[i].render() for i in tr.pasted_ids if i in by)


def is_noise_stuck(ex: Example, tr: Transcript, correct: bool) -> bool | None:
    """For a wrong answer: does it equal a value present only in distractor passages? (None if correct)"""
    if correct:
        return None
    if tr.answer is None or ex.answer_type == ANS_YESNO:
        return False
    a = tr.answer
    if not normalize_answer(a):
        return False
    in_noise = any(contains_answer(c.text, a) or contains_answer(c.title, a)
                   for c in ex.chunks if c.kind in DISTRACTOR_KINDS)
    in_gold = any(contains_answer(c.text, a) or contains_answer(c.title, a)
                  for c in ex.chunks if c.kind == GOLD)
    return in_noise and not in_gold


def ucr(ex: Example, tr: Transcript, correct: bool) -> bool | None:
    """Correct answer that does not appear in the pasted text (open answers only)."""
    if not correct or ex.answer_type in (ANS_YESNO, ANS_COMPARISON):
        return None
    return not any(contains_answer(pasted_text(ex, tr), g) for g in golds_of(ex))


def hop_jump(ex: Example, tr: Transcript) -> bool | None:
    """True if a chunk of step j ≥ 2 is pasted before the bridge entity of step j−1 appears in the reasoning.

    Only defined for questions with an ordered chain (≥ 2 steps) and known bridges.
    """
    steps = ex.gold_steps()
    if not steps or max(steps.values()) < 2:
        return None
    bridges = {h.step: h.bridge for h in ex.hops if h.bridge}
    reasoning_so_far = ""
    for e in tr.events:
        if e["t"] == "reason":
            reasoning_so_far += "\n" + e["text"]
        elif e["t"] == "locate":
            for cid in e["ids"]:
                j = steps.get(cid)
                if j is not None and j >= 2:
                    b = bridges.get(j - 1)
                    if b and not contains_answer(reasoning_so_far, b):
                        return True
    return False


def hop_jump_baseline(ex: Example, tr: Transcript | None = None, k: int = 3) -> bool | None:
    """BM25 with query Q + the first Look-up line ranks a chunk of step j ≥ 2 into the top-3."""
    steps = ex.gold_steps()
    if not steps or max(steps.values()) < 2:
        return None
    q = ex.question
    if tr is not None and tr.lookups():
        q = f"{q} {tr.lookups()[0]}"
    idx = BM25([f"{c.title} {c.text}" for c in ex.chunks])
    top = idx.top_k(q, k, candidates=range(len(ex.chunks)))
    return any(steps.get(ex.chunks[i].cid, 0) >= 2 for i in top)


# ----------------------------------------------------------------------------- per-example record
def score_example(ex: Example, tr: Transcript, answer_metric: str = "em") -> dict:
    golds = golds_of(ex)
    em = exact_match(tr.answer, golds)
    rec = {
        "qid": ex.qid, "cluster": ex.cluster_id, "system": tr.system, "length": ex.target_length,
        "noise": ex.noise_level, "qtype": ex.qtype, "answer_type": ex.answer_type, "dataset": ex.dataset,
        "pred": tr.answer, "gold": ex.answer,
        "em": em, "f1": f1_score(tr.answer, golds), "sub_em": sub_exact_match(tr.answer, golds),
        "valid": bool(tr.valid), "rounds": tr.rounds, "hit_rmax": bool(tr.stats.get("hit_rmax", False)),
        "answer_len": len((tr.answer or "").split()),
    }
    correct = bool(rec[answer_metric] >= 1.0) if answer_metric in ("em", "sub_em") else rec["f1"] >= 0.5
    if ex.gold_ids:
        ls = locate_scores(ex, tr)
        rec.update({"loc_P": ls.P, "loc_R": ls.R, "loc_F2": ls.F2, "n_ids": ls.n_selected})
        r3 = recall_at_3_per_round(ex, tr)
        rec["recall3"] = sum(r3) / len(r3) if r3 else None
        # Gate G2 reads the first round only; a run that never located scores 0 on that round.
        rec["recall3_r1"] = r3[0] if r3 else 0.0
        rec["hop_jump"] = hop_jump(ex, tr)
        rec["hop_jump_base"] = hop_jump_baseline(ex, tr)
        bmin = min(ex.gold_bm25_rank.values()) if ex.gold_bm25_rank else None
        bmax = max(ex.gold_bm25_rank.values()) if ex.gold_bm25_rank else None
        rec["hardest_gold_bm25_rank"] = bmax
        rec["easiest_gold_bm25_rank"] = bmin
    rec["noise_stuck"] = is_noise_stuck(ex, tr, correct)
    rec["ucr"] = ucr(ex, tr, correct)
    rec["correct"] = correct
    return rec


# ----------------------------------------------------------------------------- gains vs base
def delta_base(acc: float, acc_base: float) -> float:
    return acc - acc_base


def error_reduction(acc: float, acc_base: float) -> float:
    """Δ_base / (100 − acc_base), accuracies in points (0–100)."""
    return (acc - acc_base) / (100.0 - acc_base) if acc_base < 100 else 0.0


def retention(acc_at_lmax: float, acc_at_lmin: float) -> float:
    return acc_at_lmax / acc_at_lmin if acc_at_lmin > 0 else 0.0


def bm25_rank_stratum(rank: int | None) -> str:
    """Stratification by lexical overlap of the hardest gold chunk: top 3 / middle / outside top 24."""
    if rank is None:
        return "n/a"
    if rank < 3:
        return "top3"
    if rank < 24:
        return "middle"
    return "outside24"


_WS = re.compile(r"\s+")


def mean(xs: Iterable[float | None]) -> float | None:
    v = [x for x in xs if x is not None]
    return sum(v) / len(v) if v else None
