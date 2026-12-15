"""Driver: advances many sessions concurrently and batches their backend requests.

``run_sessions`` keeps at most ``max_concurrent`` sessions alive (bounding the number of
pinned prefixes / KV memory), gathers the pending request of every live session, sends all
GenerateRequests in one backend call and all ScoreRequests in another, and feeds the results
back. A session that raises is recorded as an invalid transcript (protocol failure).
"""
from __future__ import annotations

import random
import time
from dataclasses import replace
from typing import Callable, Iterable, Iterator

from ..config import EngineConfig
from ..data.types import Example
from ..protocol.prompts import Layout, encode_prompt, sealed_layout
from ..protocol.transcript import Transcript
from .backend import Backend, GenerateRequest, ScoreRequest
from .selectors import ModelSelector, Selector
from ..utils import stable_hash
from .session import CoTSession, Session


def suggest_concurrency(backend: Backend, tokens_per_session: int, requested: int = 0, cap: int = 256,
                        utilisation: float = 0.85, default_capacity: int = 400_000) -> int:
    """Number of live sessions.

    A backend that does not batch requests (HF) always gets 1: each live session keeps its own KV
    cache (F holds |C|), so 64 sessions at 128K would need hundreds of GB. For vLLM the number is
    chosen so that the pinned prefixes fit in the KV cache (``requested`` > 0 is an upper bound).
    """
    if not getattr(backend, "batches_requests", False):
        return 1
    # unknown capacity: assume a conservative 400K-token KV cache (≈ one 80 GB GPU with a 4B model), so
    # 128K sessions are not over-subscribed (preemption would evict the cached prefixes)
    cap_tokens = backend.kv_capacity_tokens() or default_capacity
    n = max(1, int(utilisation * cap_tokens // max(1, tokens_per_session)))
    n = min(n, cap)
    return min(n, requested) if requested > 0 else n


def session_tokens(examples: list[Example], cfg: EngineConfig | None = None, cot_max_new_tokens: int = 0,
                   sealed: bool = True) -> int:
    """Upper estimate of the KV tokens one live session pins (largest example)."""
    L = max((e.target_length or 0 for e in examples), default=0) or 8_000
    if not sealed:
        return int(L * 1.05) + cot_max_new_tokens + 1_024
    rounds = (cfg.R_max if cfg else 8)
    hist = rounds * ((cfg.reason_cap if cfg else 512) + 3 * 256 + 64) + 1_024
    return int(L * 1.05) + 2 * hist   # F (|C| + H+) and R (H)


def run_sessions(sessions: Iterable, backend: Backend, max_concurrent: int = 1,
                 on_done: Callable[[Transcript], None] | None = None) -> list[Transcript]:
    it: Iterator = iter(sessions)
    live: list[tuple[int, object, object, object]] = []   # (index, session, generator, pending request)
    results: dict[int, Transcript] = {}
    counter = 0

    def finish(idx: int, tr: Transcript) -> None:
        results[idx] = tr
        if on_done:
            on_done(tr)

    def advance(idx: int, s, g, value, first: bool = False) -> None:
        try:
            req = next(g) if first else g.send(value)
            live.append((idx, s, g, req))
        except StopIteration as stop:
            finish(idx, stop.value)
        except NotImplementedError:
            raise   # a configuration error (e.g. full frame on vLLM), not a protocol failure of one question
        except Exception as exc:  # noqa: BLE001 - protocol failure
            tr = getattr(s, "transcript", None) or Transcript(qid=getattr(s.ex, "qid", "?"))
            tr.valid = False
            tr.error = tr.error or f"{type(exc).__name__}: {exc}"
            finish(idx, tr)

    def start_next() -> bool:
        nonlocal counter
        try:
            s = next(it)
        except StopIteration:
            return False
        idx = counter
        counter += 1
        advance(idx, s, s.run(), None, first=True)
        return True

    while len(live) < max_concurrent and start_next():
        pass
    while live:
        batch, live = live, []
        gens = [x for x in batch if isinstance(x[3], GenerateRequest)]
        scos = [x for x in batch if isinstance(x[3], ScoreRequest)]
        if gens:
            outs = backend.generate([x[3] for x in gens])
            for (idx, s, g, _), o in zip(gens, outs):
                advance(idx, s, g, o)
        if scos:
            outs = backend.score([x[3] for x in scos])
            for (idx, s, g, _), o in zip(scos, outs):
                advance(idx, s, g, o)
        while len(live) < max_concurrent and start_next():
            pass
    return [results[k] for k in range(counter)]


def run_sealedread(examples: list[Example], backend: Backend, cfg: EngineConfig, selector: Selector | None = None,
                   layout: Layout | None = None, seed: int = 1, system: str = "SR", max_concurrent: int = 1,
                   samples_per_question: int = 1, on_done=None) -> list[Transcript]:
    """Run SealedRead / NM / B3-like systems (depending on ``cfg.mode`` and ``selector``)."""
    layout = layout or sealed_layout()
    tok = backend.tokenizer
    selector = selector or ModelSelector()

    def gen():
        for i, ex in enumerate(examples):
            prompt = encode_prompt(tok, layout, ex)
            for k in range(samples_per_question):
                rng = random.Random(stable_hash(f"{seed}|{ex.qid}|{k}"))
                s = Session(ex, prompt, backend, cfg, selector=selector, rng=rng, system=system)
                s.transcript.stats["sample"] = k
                yield s

    t0 = time.time()
    out = run_sessions(gen(), backend, max_concurrent=max_concurrent, on_done=on_done)
    for tr in out:
        tr.stats.setdefault("wall_time_batch", time.time() - t0)
    return out


def run_cot(examples: list[Example], backend: Backend, layout: Layout, max_new_tokens: int = 4096,
            temperature: float = 0.0, seed: int = 1, system: str = "B0", samples_per_question: int = 1,
            include_context: bool = True, max_concurrent: int = 1, on_done=None, top_p: float = 1.0,
            max_context_tokens: int | None = None) -> list[Transcript]:
    tok = backend.tokenizer

    def gen():
        for ex in examples:
            prompt = encode_prompt(tok, layout, ex, max_context_tokens=max_context_tokens)
            for k in range(samples_per_question):
                rng = random.Random(stable_hash(f"{seed}|{ex.qid}|{k}"))
                s = CoTSession(ex, prompt, backend, max_new_tokens=max_new_tokens, temperature=temperature,
                               rng=rng, system=system, include_context=include_context, top_p=top_p)
                s.transcript.stats["sample"] = k
                yield s

    return run_sessions(gen(), backend, max_concurrent=max_concurrent, on_done=on_done)


def engine_config_for(system: str, base: EngineConfig) -> EngineConfig:
    """Engine settings of each protocol system (Mục 6.2)."""
    system = system.upper()
    if system in ("SR", "SR-3.5", "B3", "B3-BM25", "SR-ORACLE", "SR-RMAX1", "SR-LASTREASON", "SR-GREEDY"):
        return replace(base, mode="sealed", frame="compact")
    if system == "SR-FULL":
        return replace(base, mode="sealed", frame="full")
    if system in ("NM", "NM-BM25", "NM-R", "NM-ORACLE"):
        return replace(base, mode="nm", frame="compact")
    raise KeyError(system)
