"""Direct tests of the structural guarantee (Mục 3.5) and analyses (Mục 6.6).

- ``invariance_test`` (implementation test): replace every token of C outside the pasted chunks
  (same token count, same chunk order), force the same token sequence again, and compare the
  next-token distributions at every reasoning-phase position. For SealedRead the test holds by
  construction if the engine is correct, so a failure means a bug; the numerical floor is
  calibrated by running the identical input twice. The same test on NM measures the leak.
  When the transcript was located by the model, the replay goes through the *real* ID path: the
  locate stream F (with the perturbed C) is opened, prefilled and scored at every ID slot, and
  only the choice is forced to the recorded IDs — so a leak from F into R would be detected.
- ``dependency_test``: change the answer value inside a pasted chunk (same token count where
  possible); the final answer must change with it.
- ``id_permutation_test``: relabel the pasted chunks with fresh labels that occur nowhere in C;
  if accuracy is unchanged, the ID values carry no information.
- ``mask_vs_position``: ΔNM = (SR − SR_full) + (SR_full − NM).
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, replace

import torch

from ..config import EngineConfig
from ..data.types import Example
from ..protocol.prompts import EncodedPrompt, Layout, encode_prompt, sealed_layout
from ..protocol.render import Pieces
from ..protocol.transcript import Transcript
from ..text import contains_answer, normalize_answer
from .metrics import exact_match, golds_of
from ..engine.backend import Backend, GenerateRequest, ScoreRequest
from ..engine.runner import run_sessions
from ..engine.selectors import ModelSelector, ReplaySelector
from ..engine.session import Session


# ----------------------------------------------------------------------------- forcing backend
class ForcingBackend(Backend):
    """Replays the generated pieces of a transcript and records reasoning-phase distributions.

    ``rounds`` (recorded <locate> rounds) forces the model's own ID path: decisions open <locate>
    while recorded rounds remain, ID slots pick the recorded IDs then </locate>. All score
    requests are still evaluated by the inner backend (F really is opened and prefilled).
    """

    def __init__(self, inner, forced: list[list[int]], rounds: list[list[int]] | None = None) -> None:
        super().__init__()
        self.inner = inner
        self.tokenizer = inner.tokenizer
        self.supports_position_gaps = inner.supports_position_gaps
        self.forced = list(forced)
        self.rounds = [list(r) for r in rounds] if rounds is not None else None
        self._next_round = 0
        self._cur: list[int] = []
        self.records: list[torch.Tensor] = []
        self.decisions: list[list[float]] = []
        self.id_scores: list[list[float]] = []
        self.mismatches = 0

    def close_stream(self, stream) -> None:
        self.inner.close_stream(stream)

    def generate(self, requests: list[GenerateRequest]) -> list[list[int]]:
        out = []
        for r in requests:
            ids = self.forced.pop(0)
            self.records.append(self.inner.continuation_logprobs(r.stream, ids).cpu())
            out.append(ids)
        return out

    def _onehot(self, labels: list | None, n: int, want) -> list[float]:
        idx = 0
        if labels is not None:
            if want in labels:
                idx = labels.index(want)
            else:
                self.mismatches += 1
        out = [float("-inf")] * n
        out[idx] = 0.0
        return out

    def score(self, requests: list[ScoreRequest]) -> list[list[float]]:
        res = self.inner.score(requests)
        out = []
        for r, sc in zip(requests, res):
            if r.kind == "decision":
                self.decisions.append(sc)
                if self.rounds is None:      # ReplaySelector: asked only while recorded rounds remain
                    out.append(self._onehot(r.labels, len(sc), "locate"))
                    continue
                want = "locate" if self._next_round < len(self.rounds) else "answer"
                if want == "locate":
                    self._cur = list(self.rounds[self._next_round])
                    self._next_round += 1
                out.append(self._onehot(r.labels, len(sc), want))
            elif r.kind == "ids":
                self.id_scores.append(sc)
                want = self._cur.pop(0) if self._cur else "close"
                out.append(self._onehot(r.labels, len(sc), want))
            else:
                raise NotImplementedError("greedy ID decoding is not replayed; use id_decoding='full'")
        return out


def forced_pieces(tr: Transcript, pieces: Pieces) -> list[list[int]]:
    out = []
    for e in tr.events:
        if e["t"] == "reason":
            out.append(pieces.event_content(e, tr) + pieces.reason_close())
        elif e["t"] == "answer":
            out.append(pieces.event_content(e, tr) + pieces.answer_close())
    return out


def perturb_prompt(prompt: EncodedPrompt, keep_ids: set[int], vocab_size: int, rng: random.Random,
                   avoid: set[int] | None = None) -> EncodedPrompt:
    """Replace every token of C outside the kept chunks (same count, same chunk order)."""
    avoid = avoid or set()
    C = list(prompt.C)
    for cid, s, e in prompt.chunk_spans:
        if cid in keep_ids:
            continue
        for j in range(s, e):
            t = rng.randrange(vocab_size)
            while t in avoid:
                t = rng.randrange(vocab_size)
            C[j] = t
    return replace(prompt, C=C)


@dataclass
class InvarianceResult:
    max_abs_diff: float          # max |Δ log p| over reasoning positions and vocabulary
    mean_kl: float
    noise_floor: float           # same input twice
    n_positions: int
    decision_max_diff: float
    id_path: bool = False        # True: replay went through F (model locate), not a replay selector
    id_slots: int = 0            # ID slots scored on F during the replay
    replay_mismatches: int = 0   # forced choices that were not available (should be 0)

    def passed(self, factor: float = 10.0, atol: float = 1e-4) -> bool:
        return self.max_abs_diff <= max(atol, factor * self.noise_floor)


def _located_by_model(tr: Transcript) -> bool:
    locs = [e for e in tr.events if e["t"] == "locate"]
    return bool(locs) and all(e.get("by", "model") == "model" for e in locs)


def _run_forced(ex: Example, prompt: EncodedPrompt, tr: Transcript, inner, cfg: EngineConfig) -> ForcingBackend:
    pieces = Pieces(inner.tokenizer, cfg.block_separator)
    if _located_by_model(tr):
        fb = ForcingBackend(inner, forced_pieces(tr, pieces), rounds=tr.locate_rounds())
        sel = ModelSelector()
    else:
        fb = ForcingBackend(inner, forced_pieces(tr, pieces))
        sel = ReplaySelector(tr.locate_rounds())
    ecfg = replace(cfg, temperature=0.0, noise_injection_prob=0.0, id_decoding="full", force_locate="none",
                   locate_view="full")
    # reproduce injected noise exactly: injected chunks are part of the pasted record → replay them as selections
    s = _ReplayInjectSession(ex, prompt, fb, ecfg, selector=sel, injected=[e.get("injected", []) for e in tr.events
                                                                            if e["t"] == "knowledge"])
    run_sessions([s], fb)
    return fb


class _ReplayInjectSession(Session):
    """Session that replays the injected noise of the original transcript."""

    def __init__(self, *a, injected: list[list[int]] | None = None, **kw) -> None:
        super().__init__(*a, **kw)
        self._injected = injected or []
        self.cfg = replace(self.cfg, noise_injection_prob=1.0 if any(self._injected) else 0.0)
        self._round = 0

        class _R:  # deterministic "rng" that returns the recorded injection
            def __init__(inner_self, outer):
                inner_self.outer = outer

            def random(inner_self):
                k = inner_self.outer.state.round
                return 0.0 if k < len(inner_self.outer._injected) and inner_self.outer._injected[k] else 1.0

            def choice(inner_self, pool):
                k = inner_self.outer.state.round
                want = inner_self.outer._injected[k][0]
                return want if want in pool else pool[0]

            def randrange(inner_self, n):
                return 0

            def choices(inner_self, pop, weights=None, k=1):
                return [max(range(len(weights)), key=lambda i: weights[i])] if weights else [pop[0]]

        self.rng = _R(self)


def invariance_test(ex: Example, tr: Transcript, inner, cfg: EngineConfig, layout: Layout | None = None,
                    seed: int = 0) -> InvarianceResult:
    """``inner`` must be an HFBackend (needs ``continuation_logprobs``)."""
    layout = layout or sealed_layout()
    tok = inner.tokenizer
    prompt = encode_prompt(tok, layout, ex)
    a = _run_forced(ex, prompt, tr, inner, cfg)
    a2 = _run_forced(ex, prompt, tr, inner, cfg)
    pert = perturb_prompt(prompt, set(tr.pasted_ids), tok.vocab_size, random.Random(seed),
                          avoid={getattr(tok, "eos_token_id", -1)})
    b = _run_forced(ex, pert, tr, inner, cfg)

    def maxdiff(x, y):
        return max((float((p - q).abs().max()) for p, q in zip(x, y)), default=0.0)

    def kl(x, y):
        vals = [float((p.exp() * (p - q)).sum(-1).mean()) for p, q in zip(x, y)]
        return sum(vals) / len(vals) if vals else 0.0

    dec = max((abs(u - v) for s1, s2 in zip(a.decisions, b.decisions) for u, v in zip(s1, s2)), default=0.0)
    if len(a.records) != len(b.records):
        raise RuntimeError("forced replays diverged (different number of generated blocks)")
    return InvarianceResult(max_abs_diff=maxdiff(a.records, b.records), mean_kl=kl(a.records, b.records),
                            noise_floor=maxdiff(a.records, a2.records),
                            n_positions=sum(r.shape[0] for r in a.records), decision_max_diff=dec,
                            id_path=a.rounds is not None, id_slots=len(b.id_scores),
                            replay_mismatches=a.mismatches + b.mismatches)


# ----------------------------------------------------------------------------- dependency test
def _replacement_value(answer: str, tok, rng: random.Random, candidates: list[str]) -> str:
    n = len(tok.encode(answer))
    same = [c for c in candidates if c != answer and len(tok.encode(c)) == n]
    pool = same or [c for c in candidates if c != answer]
    return rng.choice(pool)


def dependency_test(ex: Example, tr: Transcript, backend: Backend, cfg: EngineConfig,
                    candidates: list[str], layout: Layout | None = None, seed: int = 0) -> dict:
    """Change the answer value inside the pasted chunks, re-run with the same selections."""
    layout = layout or sealed_layout()
    rng = random.Random(seed)
    if not any(contains_answer(ex.chunk_by_id()[i].text, ex.answer) for i in tr.pasted_ids):
        return {"applicable": False}
    new_val = _replacement_value(ex.answer, backend.tokenizer, rng, candidates)
    ex2 = copy.deepcopy(ex)
    pasted = set(tr.pasted_ids)
    for c in ex2.chunks:
        if c.cid in pasted and ex.answer in c.text:
            c.text = c.text.replace(ex.answer, new_val)
    ex2.answer, ex2.aliases = new_val, []
    prompt = encode_prompt(backend.tokenizer, layout, ex2)
    s = Session(ex2, prompt, backend, replace(cfg, temperature=0.0, noise_injection_prob=0.0),
                selector=ReplaySelector(tr.locate_rounds()), system=tr.system + "-dep")
    tr2 = run_sessions([s], backend)[0]
    return {"applicable": True, "new_value": new_val, "orig_pred": tr.answer, "new_pred": tr2.answer,
            "followed": bool(exact_match(tr2.answer, [new_val])),
            "changed": normalize_answer(tr2.answer or "") != normalize_answer(tr.answer or "")}


# ----------------------------------------------------------------------------- ID permutation
def permute_ids(ex: Example, ids_to_relabel: set[int], rng: random.Random) -> tuple[Example, dict[int, int]]:
    used = set(ex.ids)
    free = [i for i in range(1, 10000) if i not in used]
    new = rng.sample(free, len(ids_to_relabel))
    mapping = dict(zip(sorted(ids_to_relabel), new))
    ex2 = copy.deepcopy(ex)
    for c in ex2.chunks:
        if c.cid in mapping:
            c.cid = mapping[c.cid]
    ex2.gold_bm25_rank = {mapping.get(k, k): v for k, v in ex.gold_bm25_rank.items()}
    return ex2, mapping


def id_permutation_test(examples: list[Example], transcripts: list[Transcript], backend: Backend,
                        cfg: EngineConfig, layout: Layout | None = None, seed: int = 0) -> dict:
    layout = layout or sealed_layout()
    rng = random.Random(seed)
    orig_correct, perm_correct = [], []
    for ex, tr in zip(examples, transcripts):
        if not tr.pasted_ids:
            continue
        ex2, mapping = permute_ids(ex, set(tr.pasted_ids), rng)
        prompt = encode_prompt(backend.tokenizer, layout, ex2)
        s = Session(ex2, prompt, backend, replace(cfg, temperature=0.0, noise_injection_prob=0.0),
                    selector=ReplaySelector(tr.locate_rounds(), mapping), system=tr.system + "-perm")
        tr2 = run_sessions([s], backend)[0]
        orig_correct.append(exact_match(tr.answer, golds_of(ex)))
        perm_correct.append(exact_match(tr2.answer, golds_of(ex)))
    n = len(orig_correct)
    return {"n": n, "acc_original": 100 * sum(orig_correct) / max(1, n),
            "acc_permuted": 100 * sum(perm_correct) / max(1, n)}


# ----------------------------------------------------------------------------- mask vs position
def mask_vs_position(acc_sr: float, acc_sr_full: float, acc_nm: float) -> dict:
    return {"delta_nm": acc_sr - acc_nm, "frame_term": acc_sr - acc_sr_full, "mask_term": acc_sr_full - acc_nm}


# ----------------------------------------------------------------------------- gate G2: selector recall
def selector_recall_at_3(examples: list[Example], ranker) -> float:
    """Recall@3 of a ranking selector (BM25 / dense+reranker) in the first round (query = Q)."""
    from ..engine.selectors import SelectionState
    from .metrics import ranking_recall_at_k

    vals = []
    for ex in examples:
        st = SelectionState(example=ex, pasted=set())
        vals.append(ranking_recall_at_k(ex.gold_ids, ranker.ranking(st), 3))
    return sum(vals) / max(1, len(vals))
