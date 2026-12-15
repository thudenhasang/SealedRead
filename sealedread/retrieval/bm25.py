"""Okapi BM25 with an inverted index (postings scored with numpy).

Used for (a) mining the 8 BM25 hard distractors per question, (b) storing the
BM25 rank of each gold chunk (stratification by lexical overlap), (c) the
BM25 selector baselines (B3-BM25, NM-BM25) and (d) the hop-jump baseline.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Iterable, Sequence

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """a an the of in on at to for from by with and or but is are was were be been being it its this that these
    those as which who whom whose what when where why how did does do done has have had not no yes than then
    there their they he she his her him we you your i me my our us also into over under about after before""".split()
)


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


class BM25:
    """Ranking ties are broken by document index (deterministic); documents sharing no query term
    with the query score 0 and only appear when ``candidates`` asks for them."""

    def __init__(self, docs: Sequence[str] | None = None, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len: list[int] = []
        self.n_docs = 0
        self.avgdl = 0.0
        self._idf: dict[str, float] = {}
        self._np: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._norm: np.ndarray | None = None
        if docs is not None:
            self.add(docs)

    def add(self, docs: Iterable[str]) -> None:
        for text in docs:
            toks = tokenize(text)
            idx = self.n_docs
            for term, tf in Counter(toks).items():
                self.postings[term].append((idx, tf))
            self.doc_len.append(len(toks))
            self.n_docs += 1
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self._idf = {}
        self._np = {}
        self._norm = None

    def idf(self, term: str) -> float:
        v = self._idf.get(term)
        if v is None:
            df = len(self.postings.get(term, ()))
            v = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            self._idf[term] = v
        return v

    def _arrays(self, term: str):
        a = self._np.get(term)
        if a is None:
            pl = self.postings.get(term)
            if not pl:
                return None
            idx = np.fromiter((p[0] for p in pl), dtype=np.int64, count=len(pl))
            tf = np.fromiter((p[1] for p in pl), dtype=np.float64, count=len(pl))
            a = self._np[term] = (idx, tf)
        return a

    def score_array(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        """(scores of all documents, mask of documents that share ≥ 1 query term)."""
        if self._norm is None:
            dl = np.asarray(self.doc_len, dtype=np.float64)
            self._norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
        out = np.zeros(self.n_docs, dtype=np.float64)
        hit = np.zeros(self.n_docs, dtype=bool)
        for term in sorted(set(tokenize(query))):
            a = self._arrays(term)
            if a is None:
                continue
            idx, tf = a
            out[idx] += self.idf(term) * tf * (self.k1 + 1) / (tf + self._norm[idx])
            hit[idx] = True
        return out, hit

    def scores(self, query: str, candidates: Iterable[int] | None = None) -> dict[int, float]:
        sc, hit = self.score_array(query)
        ids = np.nonzero(hit)[0]
        if candidates is not None:
            cand = np.fromiter(set(candidates), dtype=np.int64)
            ids = cand[hit[cand]] if len(cand) else cand
        return {int(i): float(sc[i]) for i in ids}

    def top_k(self, query: str, k: int, exclude: set[int] | None = None,
              candidates: Iterable[int] | None = None) -> list[int]:
        sc, hit = self.score_array(query)
        cand_list = list(candidates) if candidates is not None else None
        if cand_list is not None:
            ids = np.asarray(sorted(set(cand_list)), dtype=np.int64)
            ids = ids[hit[ids]] if len(ids) else ids
        else:
            ids = np.nonzero(hit)[0]
        if exclude:
            ids = ids[~np.isin(ids, np.fromiter(exclude, dtype=np.int64, count=len(exclude)))]
        if len(ids) > k:
            # keep everything scoring at least the k-th best (ties at the boundary stay deterministic)
            kth = np.partition(sc[ids], len(ids) - k)[len(ids) - k]
            ids = ids[sc[ids] >= kth]
        order = np.lexsort((ids, -sc[ids]))
        ranked = [int(i) for i in ids[order][:k]]
        if len(ranked) < k and cand_list is not None:
            # pad with zero-score candidates in their original order (deterministic)
            seen = set(ranked) | (exclude or set())
            for i in cand_list:
                if len(ranked) >= k:
                    break
                if i not in seen:
                    ranked.append(i)
                    seen.add(i)
        return ranked

    def rank_all(self, query: str, candidates: Sequence[int]) -> list[int]:
        """Full ranking of ``candidates`` (zero-score ties broken by candidate order)."""
        sc, _ = self.score_array(query)
        cands = np.asarray(list(candidates), dtype=np.int64)
        if not len(cands):
            return []
        order = np.lexsort((np.arange(len(cands)), -sc[cands]))
        return [int(cands[j]) for j in order]
