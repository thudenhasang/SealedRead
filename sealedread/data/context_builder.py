"""Build long contexts C at a target length and noise level (Mục 3.1, Mục 4).

Ingredients for one question:
- gold documents G (every chunk with ≥ 1 supporting sentence is in G; other chunks of a gold
  document that still state the answer or the bridge fact are G+ / also_ok);
- hard level: the question's original distractors + 8 BM25 distractors mined from the pool;
- easy level (evaluation only): padding only;
- padding: random Wikipedia lead paragraphs from the pool, leak-filtered like distractors,
  with the "section" field matched to the gold distribution;
- documents are shuffled as units so that the evidence position is random;
- random IDs 1–9999 avoid numbers that occur in C;
- the BM25 rank of each gold chunk inside C (query = question) is stored.

Pool separation: train contexts must be built from a train-only pool; dev/test contexts
from the train+dev pool (``DocumentPool`` is constructed by the caller accordingly).

Counterfactual questions: documents that mention an *original* (pre-renaming) name or carry an
original title are excluded too, so the real answer cannot reach C through padding or BM25.
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from ..retrieval.bm25 import BM25
from ..text import contains_answer, normalize_answer
from ..tokenization import Tokenizer, count_tokens
from .chunking import chunk_document
from .ids import assign_ids
from .leakage import leaks_answer
from .types import (ALSO_OK, ANS_YESNO, BM25_NOISE, GOLD, HARD, OTHER, PAD, Chunk, Document, Example, RawExample)

LABEL_OVERHEAD_TOKENS = 14  # "[[S_1234]] (Title) ... [[/S_1234]]\n" overhead beyond the title


@dataclass
class DocumentPool:
    """A pool of documents usable as BM25 distractors and padding.

    ``max_docs`` > 0 keeps a deterministic random subsample (faster data building on small machines).
    """

    docs: list[Document]
    max_docs: int = 0
    seed: int = 0
    bm25: BM25 = field(init=False)
    by_title: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        # de-duplicate by title, keep first
        seen: dict[str, int] = {}
        uniq: list[Document] = []
        for d in self.docs:
            if d.title not in seen and d.sentences:
                seen[d.title] = len(uniq)
                uniq.append(d)
        if self.max_docs and len(uniq) > self.max_docs:
            keep = sorted(random.Random(f"{self.seed}|pool").sample(range(len(uniq)), self.max_docs))
            uniq = [uniq[i] for i in keep]
            seen = {d.title: i for i, d in enumerate(uniq)}
        self.docs = uniq
        self.by_title = seen
        self.bm25 = BM25([f"{d.title} {d.text}" for d in self.docs])

    @classmethod
    def from_raw(cls, examples: Iterable[RawExample], pools: Sequence[str] | None = None, max_docs: int = 0,
                 seed: int = 0) -> "DocumentPool":
        docs = []
        for r in examples:
            for d in r.docs:
                if pools is None or d.pool in pools:
                    docs.append(d)
        return cls(docs, max_docs=max_docs, seed=seed)


class SectionSampler:
    """Match the distribution of the 'section' field of padding to gold chunks."""

    def __init__(self, gold_sections: Iterable[str] = ()) -> None:
        cnt = Counter(gold_sections)
        self.values = list(cnt.keys()) or [""]
        tot = sum(cnt.values())
        self.weights = [cnt[v] / tot for v in self.values] if tot else [1.0]

    def sample(self, rng: random.Random) -> str:
        return rng.choices(self.values, weights=self.weights, k=1)[0]


class ContextBuilder:
    def __init__(self, tokenizer: Tokenizer, pool: DocumentPool, max_chunk_tokens: int = 256,
                 min_chunk_tokens: int = 32, n_bm25: int = 8, section_sampler: SectionSampler | None = None,
                 id_range: tuple[int, int] = (1, 9999), pad_docs: list[Document] | None = None) -> None:
        self.tok = tokenizer
        self.pool = pool
        self.pad_docs = pad_docs if pad_docs else pool.docs   # padding source (``context.padding_source``)
        self.max_chunk_tokens = max_chunk_tokens
        self.min_chunk_tokens = min_chunk_tokens
        self.n_bm25 = n_bm25
        self.sections = section_sampler or SectionSampler()
        self.id_range = id_range
        # chunk_document is a pure function of the sentences; a document comes back in many contexts
        # (distractors, padding), and re-chunking it dominated prepare-data
        self._pieces: dict[tuple[str, tuple[str, ...]], list] = {}

    # ------------------------------------------------------------------ helpers
    def _chunks_of(self, doc: Document, kind: str) -> list[Chunk]:
        key = (doc.title, tuple(doc.sentences))
        pieces = self._pieces.get(key)
        if pieces is None:
            pieces = self._pieces[key] = chunk_document(doc, self.tok, self.max_chunk_tokens, self.min_chunk_tokens)
        out = []
        for p in pieces:
            out.append(Chunk(cid=-1, title=doc.title, text=p.text, section=doc.section, doc_id=doc.doc_id or doc.title,
                             kind=kind, sent_ids=list(p.sent_ids), n_tokens=p.n_tokens))
        return out

    def _chunk_cost(self, c: Chunk) -> int:
        return c.n_tokens + count_tokens(self.tok, c.header()) + LABEL_OVERHEAD_TOKENS

    def _gold_chunks(self, raw: RawExample, doc: Document) -> list[Chunk]:
        sup = set(raw.supporting.get(doc.title, []))
        step = None
        for h in raw.hops:
            if doc.title in h.doc_titles:
                step = h.step if step is None else min(step, h.step)
        bridges = [h.bridge for h in raw.hops if h.bridge]
        chunks = self._chunks_of(doc, GOLD)
        for c in chunks:
            if sup.intersection(c.sent_ids):
                c.kind = GOLD
                c.step = step if step is not None else 1
            else:
                states_fact = (raw.answer_type != ANS_YESNO and contains_answer(c.text, raw.answer)) or any(
                    contains_answer(c.text, b) for b in bridges if normalize_answer(b) not in ("yes", "no"))
                c.kind = ALSO_OK if states_fact else OTHER
                c.step = None
        return chunks

    def _leaky(self, raw: RawExample, doc: Document) -> bool:
        text = f"{doc.title} {doc.text}"
        if leaks_answer(text, raw.answer, raw.answer_type, raw.aliases):
            return True
        # counterfactual question: the original answer / renamed entities must not appear either
        for orig in raw.meta.get("cf_mapping", {}) or {}:
            if normalize_answer(orig) not in ("", "yes", "no") and contains_answer(text, orig):
                return True
        for orig in raw.meta.get("cf_original_answers", []) or []:
            if leaks_answer(text, orig, raw.answer_type, []):
                return True
        return False

    def _padding_candidates(self, rng: random.Random):
        """Random padding documents without shuffling the whole pool (lazy sampling without replacement)."""
        n = len(self.pad_docs)
        if n == 0:
            return
        tried: set[int] = set()
        misses = 0
        while len(tried) < n:
            i = rng.randrange(n)
            if i in tried:
                misses += 1
                if misses > 50:   # mostly exhausted: fall back to a scan of the rest
                    rest = [j for j in range(n) if j not in tried]
                    rng.shuffle(rest)
                    yield from (self.pad_docs[j] for j in rest)
                    return
                continue
            misses = 0
            tried.add(i)
            yield self.pad_docs[i]

    # ------------------------------------------------------------------ main
    def build(self, raw: RawExample, target_tokens: int, noise_level: str, rng: random.Random,
              qid_suffix: str | None = None) -> Example:
        gold_titles = set(raw.supporting.keys())
        doc_by_title = {d.title: d for d in raw.docs}
        exclude_titles = set(doc_by_title) | set(raw.meta.get("cf_original_titles", []) or [])

        units: list[list[Chunk]] = []   # one unit = chunks of one document (kept contiguous)
        for t in raw.supporting:
            if t in doc_by_title:
                units.append(self._gold_chunks(raw, doc_by_title[t]))

        n_hard_docs = 0
        if noise_level == "hard":
            for d in raw.docs:
                if d.title in gold_titles or self._leaky(raw, d):
                    continue
                units.append(self._chunks_of(d, HARD))
                n_hard_docs += 1
            # 8 BM25 distractors from the pool (excluding the question's own documents)
            excl = {self.pool.by_title[t] for t in exclude_titles if t in self.pool.by_title}
            added = 0
            for idx in self.pool.bm25.top_k(raw.question, k=self.n_bm25 * 4 + 10, exclude=excl):
                d = self.pool.docs[idx]
                if d.title in exclude_titles or self._leaky(raw, d):
                    continue
                units.append(self._chunks_of(d, BM25_NOISE))
                exclude_titles.add(d.title)
                added += 1
                if added >= self.n_bm25:
                    break
        elif noise_level != "easy":
            raise ValueError(f"unknown noise level {noise_level}")

        used = sum(self._chunk_cost(c) for u in units for c in u)
        # padding: random lead paragraphs, leak-filtered, section matched
        for d in self._padding_candidates(rng):
            if used >= target_tokens:
                break
            if d.title in exclude_titles or self._leaky(raw, d):
                continue
            pad = Document(title=d.title, sentences=d.sentences, section=self.sections.sample(rng),
                           doc_id=d.doc_id, pool=d.pool)
            chunks = self._chunks_of(pad, PAD)
            if not chunks:
                continue
            # keep only the lead chunk(s) that fit when close to the target
            fitted = []
            for c in chunks:
                cost = self._chunk_cost(c)
                if used + cost > target_tokens * 1.02 and fitted:
                    break
                fitted.append(c)
                used += cost
            units.append(fitted)
            exclude_titles.add(d.title)

        rng.shuffle(units)  # evidence position is random
        chunks = [c for u in units for c in u]
        ids = assign_ids(len(chunks), [c.text for c in chunks] + [c.title for c in chunks] + [raw.question],
                         rng, *self.id_range)
        for c, i in zip(chunks, ids):
            c.cid = i

        # BM25 rank of each gold chunk inside C (stratification by lexical overlap)
        local = BM25([f"{c.title} {c.text}" for c in chunks])
        ranking = local.rank_all(raw.question, list(range(len(chunks))))
        rank_of = {chunks[j].cid: r for r, j in enumerate(ranking)}
        gold_rank = {c.cid: rank_of[c.cid] for c in chunks if c.kind == GOLD}

        # pre-training check (1): every supporting fact must map into a gold chunk
        n_facts = sum(len(v) for v in raw.supporting.values())
        mapped = 0
        for t, sids in raw.supporting.items():
            covered = {s for c in chunks if c.kind == GOLD and c.title == t for s in c.sent_ids}
            mapped += sum(1 for s in sids if s in covered)
        n_bm25_docs = len({c.doc_id for c in chunks if c.kind == BM25_NOISE})

        qid = raw.qid if qid_suffix is None else f"{raw.qid}@{qid_suffix}"
        return Example(
            qid=qid, cluster_id=raw.qid, question=raw.question, answer=raw.answer, chunks=chunks,
            dataset=raw.dataset, split=raw.split, aliases=list(raw.aliases), answer_type=raw.answer_type,
            qtype=raw.qtype, qa_type=raw.qa_type, hops=list(raw.hops), target_length=target_tokens,
            noise_level=noise_level, gold_bm25_rank=gold_rank,
            meta={**raw.meta, "n_hard_docs": n_hard_docs, "n_bm25_docs": n_bm25_docs, "context_tokens": used,
                  "n_support_facts": n_facts, "n_support_mapped": mapped},
        )


def length_label(n: int) -> str:
    return f"{n // 1000}K" if n % 1000 == 0 else str(n)
