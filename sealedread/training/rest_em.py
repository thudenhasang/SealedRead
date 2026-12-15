"""One round of ReST-EM (Mục 5).

E-step: sample 4 solutions per train question at T = 0.7 (protocol systems: with noise
injection) and filter as for teacher traces (B1: by answer and Rec_cite). Questions with 1–3 of
4 passing samples keep up to 2 solutions ranked by
    F2 = 5PR / (4P + R),  P = |(G ∪ G+) ∩ S| / |S|,  R = |G ∩ S| / |G|
(ties → fewer IDs); questions with 4/4 passing keep 1 solution; at most 4,000 samples in total.
M-step: fine-tune again *from the SFT checkpoint*, on self-generated samples only.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

from ..config import RestEMConfig
from ..data.types import Example
from ..eval.metrics import locate_scores, rec_cite
from ..protocol.transcript import Transcript
from .traces import passes_cot_filter, passes_protocol_filter


@dataclass
class RestEMSelection:
    kept: list[tuple[Example, Transcript]] = field(default_factory=list)
    n_questions: int = 0
    n_questions_kept: int = 0
    pass_hist: dict[int, int] = field(default_factory=dict)   # number of passing samples -> #questions
    capped: bool = False


def _rank_key(ex: Example, tr: Transcript, system: str) -> tuple[float, int]:
    if system == "B1":
        return (-rec_cite(ex, tr.reasoning_text()), 0)
    ls = locate_scores(ex, tr)
    return (-ls.F2, ls.n_selected)


def select_samples(examples: dict[str, Example], samples: list[Transcript], cfg: RestEMConfig, system: str = "SR",
                   rec_threshold: float = 0.5, seed: int = 1) -> RestEMSelection:
    by_q: dict[str, list[Transcript]] = defaultdict(list)
    for tr in samples:
        by_q[tr.qid].append(tr)
    filt = passes_cot_filter if system == "B1" else passes_protocol_filter
    sel = RestEMSelection()
    for qid, trs in by_q.items():
        ex = examples[qid]
        sel.n_questions += 1
        passing = [t for t in trs if filt(ex, t, rec_threshold)[0]]
        n_pass = len(passing)
        sel.pass_hist[n_pass] = sel.pass_hist.get(n_pass, 0) + 1
        if n_pass == 0:
            continue
        passing.sort(key=lambda t: _rank_key(ex, t, system))
        keep = 1 if n_pass == len(trs) else min(cfg.max_kept_per_question, n_pass)
        sel.kept.extend((ex, t) for t in passing[:keep])
        sel.n_questions_kept += 1
    if len(sel.kept) > cfg.max_total:
        rng = random.Random(seed)
        rng.shuffle(sel.kept)
        sel.kept = sel.kept[: cfg.max_total]
        sel.capped = True
    return sel
