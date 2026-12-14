"""LM backend interface used by the orchestrator.

A *stream* is a token sequence (plus position IDs). Sessions only manipulate token
lists; backends lazily synchronise their KV state with the list (longest-common-prefix
reuse), which gives prefix caching for free and lets the engine canonicalise generated
pieces without bookkeeping.

Two request types are batched by the driver across concurrent sessions:
- ``GenerateRequest`` — sample/greedy-decode until a stop string, EOS or a token cap.
  The generated tokens are returned, *not* appended (the session appends the canonical form).
- ``ScoreRequest`` — full log-probability of each candidate continuation of the stream
  (used by the ID decoder and the <locate>/<answer> decision). The stream is unchanged.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence


class Stream:
    def __init__(self, name: str = "") -> None:
        self.name = name
        self.ids: list[int] = []
        self.positions: list[int] = []
        self._next_pos = 0
        self.has_gap = False

    def extend(self, ids: Sequence[int]) -> None:
        ids = list(ids)
        self.ids.extend(ids)
        self.positions.extend(range(self._next_pos, self._next_pos + len(ids)))
        self._next_pos += len(ids)

    def add_gap(self, n: int) -> None:
        """Skip ``n`` position IDs (full frame: reserve |C| positions without tokens)."""
        if n:
            self._next_pos += n
            self.has_gap = True

    def truncate(self, n: int) -> None:
        self.ids = self.ids[:n]
        self.positions = self.positions[:n]
        self._next_pos = (self.positions[-1] + 1) if self.positions else 0

    @property
    def next_position(self) -> int:
        return self._next_pos

    def __len__(self) -> int:
        return len(self.ids)


@dataclass
class GenerateRequest:
    stream: Stream
    max_new_tokens: int
    stop_strings: list[str] = field(default_factory=list)
    temperature: float = 0.0
    seed: int | None = None
    top_p: float = 1.0


@dataclass
class ScoreRequest:
    stream: Stream
    candidates: list[list[int]]
    kind: str = "ids"                 # "ids" (ID slot on F) | "decision" (<locate>/<answer> on R) | "greedy"
    labels: list | None = None        # what each candidate means (cid, "close", "locate", "answer")


@dataclass
class BackendStats:
    prefill_tokens: int = 0
    generated_tokens: int = 0
    scored_tokens: int = 0
    forward_calls: int = 0
    reprefills: int = 0          # times a stream had to be re-prefilled from scratch
    reprefill_tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)

    def reset(self) -> None:
        for k in self.__dict__:
            setattr(self, k, 0)


class Backend(ABC):
    tokenizer = None
    supports_position_gaps = False
    batches_requests = False      # True if one call processes many sessions in parallel (vLLM)

    def __init__(self) -> None:
        self.stats = BackendStats()

    def open_stream(self, name: str = "") -> Stream:
        return Stream(name)

    def close_stream(self, stream: Stream) -> None:  # release KV memory
        pass

    def kv_capacity_tokens(self) -> int | None:
        """Tokens that fit in the KV cache (None = unknown)."""
        return None

    def extra_stats(self) -> dict:
        """Backend-specific cost information (e.g. vLLM prefix-cache hit rate)."""
        return {}

    @abstractmethod
    def generate(self, requests: list[GenerateRequest]) -> list[list[int]]: ...

    @abstractmethod
    def score(self, requests: list[ScoreRequest]) -> list[list[float]]: ...


def common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class TokenTrie:
    """Trie over candidate token sequences (shared prefixes are scored once)."""

    def __init__(self, seqs: Sequence[Sequence[int]]) -> None:
        self.tokens: list[int] = []
        self.parent: list[int] = []
        self.depth: list[int] = []
        self.children: list[dict[int, int]] = []
        self.root_children: dict[int, int] = {}
        self.leaf_of: list[int] = []   # node index of the last token of each candidate
        for s in seqs:
            if len(s) == 0:
                raise ValueError("empty candidate")
            cur_children = self.root_children
            parent = -1
            node = -1
            for d, t in enumerate(s):
                node = cur_children.get(t, -1)
                if node < 0:
                    node = len(self.tokens)
                    self.tokens.append(int(t))
                    self.parent.append(parent)
                    self.depth.append(d)
                    self.children.append({})
                    cur_children[t] = node
                cur_children = self.children[node]
                parent = node
            self.leaf_of.append(node)

    def __len__(self) -> int:
        return len(self.tokens)

    def ancestors(self, i: int) -> list[int]:
        out = []
        while i >= 0:
            out.append(i)
            i = self.parent[i]
        return out[::-1]
