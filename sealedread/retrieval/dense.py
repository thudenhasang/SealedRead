"""Dense retriever (bge-large) + cross-encoder reranker (bge-reranker) for baseline B3.

Uses plain ``transformers`` so no extra dependency is needed. Passage embeddings are
cached per example (key) because B3 queries the same C once per round.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class DenseRetriever:
    def __init__(self, name: str = "BAAI/bge-large-en-v1.5", device: str | None = None, batch_size: int = 64,
                 max_length: int = 512) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()
        self.batch_size = batch_size
        self.max_length = max_length
        self._cache_key = None
        self._cache_emb: dict[int, np.ndarray] = {}

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for s in range(0, len(texts), self.batch_size):
                batch = self.tok(list(texts[s:s + self.batch_size]), padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt").to(self.device)
                h = self.model(**batch).last_hidden_state[:, 0]       # CLS pooling (bge)
                h = torch.nn.functional.normalize(h, dim=-1)
                out.append(h.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)

    def rank(self, query: str, texts: Sequence[str], key: str | None = None,
             ids: Sequence[int] | None = None) -> list[int]:
        """Indices of ``texts`` sorted by similarity to ``query``."""
        if key is not None and ids is not None:
            if key != self._cache_key:
                self._cache_key, self._cache_emb = key, {}
            missing = [j for j, i in enumerate(ids) if i not in self._cache_emb]
            if missing:
                emb = self.encode([texts[j] for j in missing])
                for j, e in zip(missing, emb):
                    self._cache_emb[ids[j]] = e
            P = np.stack([self._cache_emb[i] for i in ids])
        else:
            P = self.encode(texts)
        q = self.encode([BGE_QUERY_INSTRUCTION + query])[0]
        sims = P @ q
        return list(np.argsort(-sims, kind="stable"))


class Reranker:
    def __init__(self, name: str = "BAAI/bge-reranker-large", device: str | None = None, batch_size: int = 32,
                 max_length: int = 512) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        self.batch_size = batch_size
        self.max_length = max_length

    def scores(self, query: str, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for s in range(0, len(texts), self.batch_size):
                pairs = [[query, t] for t in texts[s:s + self.batch_size]]
                batch = self.tok(pairs, padding=True, truncation=True, max_length=self.max_length,
                                 return_tensors="pt").to(self.device)
                out.append(self.model(**batch).logits.view(-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def rerank(self, query: str, texts: Sequence[str]) -> list[int]:
        return list(np.argsort(-self.scores(query, texts), kind="stable"))
