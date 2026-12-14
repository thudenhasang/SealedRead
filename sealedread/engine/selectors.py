"""Selectors: who fills <locate> (Mục 6.6, selector swap table).

| selector                      | sealed reasoning | reasoning sees C (NM) |
|-------------------------------|------------------|-----------------------|
| BM25 retriever                | B3-BM25          | NM-BM25               |
| dense + reranker              | B3 (RQ3)         | NM-R                  |
| trained <locate> (``model``)  | SealedRead       | NM                    |
| oracle (engine pastes G)      | SealedRead-oracle| NM-oracle             |

A retriever never sees C jointly: it scores chunks independently against the query
Q + the latest ``Look up:`` line, and picks the top-K chunks not yet pasted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..data.types import Example
from ..retrieval.bm25 import BM25


@dataclass
class SelectionState:
    example: Example
    pasted: set[int]
    lookups: list[str] = field(default_factory=list)
    round: int = 0

    @property
    def query(self) -> str:
        q = self.example.question
        return f"{q} {self.lookups[-1]}" if self.lookups else q

    def available(self) -> list[int]:
        return [c.cid for c in self.example.chunks if c.cid not in self.pasted]


class Selector(Protocol):
    name: str
    is_model: bool

    def select(self, state: SelectionState, k: int) -> list[int]: ...

    def exhausted(self, state: SelectionState) -> bool: ...


class ModelSelector:
    """The trained <locate> head: decoding happens on the F stream inside the session."""

    name = "model"
    is_model = True

    def select(self, state: SelectionState, k: int) -> list[int]:  # pragma: no cover - handled in session
        raise RuntimeError("ModelSelector is decoded by the session")

    def exhausted(self, state: SelectionState) -> bool:
        return not state.available()


class BM25Selector:
    name = "bm25"
    is_model = False

    def __init__(self) -> None:
        self._cache: dict[str, BM25] = {}

    def _index(self, ex: Example) -> BM25:
        idx = self._cache.get(ex.qid)
        if idx is None:
            idx = BM25([f"{c.title} {c.text}" for c in ex.chunks])
            self._cache = {ex.qid: idx}  # keep only the current example
        return idx

    def ranking(self, state: SelectionState) -> list[int]:
        ex = state.example
        avail_pos = [i for i, c in enumerate(ex.chunks) if c.cid not in state.pasted]
        ranked = self._index(ex).rank_all(state.query, avail_pos)
        return [ex.chunks[i].cid for i in ranked]

    def select(self, state: SelectionState, k: int) -> list[int]:
        return self.ranking(state)[:k]

    def exhausted(self, state: SelectionState) -> bool:
        return not state.available()


class DenseRerankSelector:
    """bge-large retriever + bge-reranker (B3). Encoders are loaded lazily."""

    name = "dense_rerank"
    is_model = False

    def __init__(self, retriever, reranker=None, first_stage_k: int = 50) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.first_stage_k = first_stage_k

    def ranking(self, state: SelectionState) -> list[int]:
        ex = state.example
        avail = [c for c in ex.chunks if c.cid not in state.pasted]
        texts = [f"{c.title}: {c.text}" for c in avail]
        order = self.retriever.rank(state.query, texts, key=ex.qid, ids=[c.cid for c in avail])
        order = order[: self.first_stage_k]
        if self.reranker is not None:
            sub = [texts[i] for i in order]
            rr = self.reranker.rerank(state.query, sub)
            order = [order[i] for i in rr]
        return [avail[i].cid for i in order]

    def select(self, state: SelectionState, k: int) -> list[int]:
        return self.ranking(state)[:k]

    def exhausted(self, state: SelectionState) -> bool:
        return not state.available()


class OracleSelector:
    """Engine pastes the gold chunks of the next unsatisfied hop (in hop order)."""

    name = "oracle"
    is_model = False

    def select(self, state: SelectionState, k: int) -> list[int]:
        ex = state.example
        pos = ex.position_of()
        remaining = [c for c in ex.chunks if c.kind == "gold" and c.cid not in state.pasted]
        if not remaining:
            return []
        step = min(c.step or 1 for c in remaining)
        cur = sorted([c for c in remaining if (c.step or 1) == step], key=lambda c: pos[c.cid])
        return [c.cid for c in cur[:k]]

    def exhausted(self, state: SelectionState) -> bool:
        ex = state.example
        return not any(c.kind == "gold" and c.cid not in state.pasted for c in ex.chunks)


class ReplaySelector:
    """Replays the rounds of a previous transcript (dependency / ID-permutation tests)."""

    name = "replay"
    is_model = False

    def __init__(self, rounds: list[list[int]], id_map: dict[int, int] | None = None) -> None:
        self.rounds = rounds
        self.id_map = id_map or {}

    def select(self, state: SelectionState, k: int) -> list[int]:
        if state.round >= len(self.rounds):
            return []
        return [self.id_map.get(i, i) for i in self.rounds[state.round]][:k]

    def exhausted(self, state: SelectionState) -> bool:
        return state.round >= len(self.rounds)


def make_selector(name: str, **kw) -> Selector:
    name = name.lower()
    if name in ("model", "locate", "sealedread"):
        return ModelSelector()
    if name == "bm25":
        return BM25Selector()
    if name in ("dense", "dense_rerank", "b3"):
        from ..retrieval.dense import DenseRetriever, Reranker

        return DenseRerankSelector(DenseRetriever(kw.get("retriever", "BAAI/bge-large-en-v1.5")),
                                   Reranker(kw.get("reranker", "BAAI/bge-reranker-large")))
    if name == "oracle":
        return OracleSelector()
    raise KeyError(name)
