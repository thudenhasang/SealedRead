"""External benchmarks (Mục 6.3) converted to :class:`Example` with labelled chunks.

| benchmark                     | lengths / size                          | systems |
|-------------------------------|-----------------------------------------|---------|
| HotpotQA (MemAgent file)      | 7K–112K, 128 questions per point        | SR, B0 (+ cited MemAgent, MemTrain+MemAgent); SR-3.5, B0-3.5 |
| 2Wiki (PARSER file)           | 7K–112K, 128 per point                  | SR-3.5, B0-3.5 (+ cited PARSER, ReMemR1, MemAgent) |
| LongBench multi-hop           | HotpotQA, 2Wiki, MuSiQue; 200 per task  | SR, B0, PC, LC (+ cited LongPAS, GRPO); 4 samples |
| FRAMES                        | 824 questions, 2–15 Wikipedia articles  | SR, B0 (+ cited LongPAS, GRPO); 4 samples |

Files are verified by SHA-256 against the values fixed at S0 (``verify_hash``). External contexts
have no gold labels (chunks are ``EXTERNAL``) unless ``label_gold`` maps them back to the source
questions (MemAgent's HotpotQA file is built from HotpotQA dev: supporting sentences → gold chunks,
needed for the oracle ceiling Q1 and locate recall).

Every example keeps the file's original context in ``meta["raw_context"]``: CoT baselines
(B0, PC, LC, B0-3.5) read that text exactly as the cited papers did (optionally with the
author prompt, ``--prompt-file``); SealedRead reads the same text split into labelled chunks.
Lengths come from the file name (``..._7K.json`` → 7,000) or a length field.
"""
from __future__ import annotations

import random
import re
import urllib.parse
from pathlib import Path
from typing import Iterable, Iterator

from ..data.chunking import chunk_document
from ..data.ids import assign_ids
from ..data.sources import split_sentences
from ..data.types import EXTERNAL, GOLD, OTHER, Chunk, Document, Example, RawExample
from ..text import normalize_answer
from ..tokenization import Tokenizer
from ..utils import read_json, read_jsonl, sha256_file

_DOC_SPLIT = re.compile(r"(?:^|\n)\s*(?:Passage|Document|Doc|Paragraph)\s*\d+\s*[:：]\s*", re.I)
_TITLE_LINE = re.compile(r"^(?:Title\s*[:：]\s*)?(.{1,120})$")


def verify_hash(path: str | Path, expected: str | None) -> bool:
    if not expected:
        return True
    return sha256_file(path) == expected


def split_raw_context(context: str) -> list[Document]:
    """Split a flat benchmark context into documents ("Passage k:" / "Document k:" markers, or blank lines)."""
    parts = [p for p in _DOC_SPLIT.split(context) if p.strip()]
    if len(parts) <= 1:
        parts = [p for p in re.split(r"\n\s*\n", context) if p.strip()]
    docs = []
    for k, p in enumerate(parts):
        lines = p.strip().split("\n")
        title = f"Document {k + 1}"
        body = p.strip()
        if len(lines) > 1:
            m = _TITLE_LINE.match(lines[0].strip())
            if m and len(lines[0].split()) <= 15:
                title = m.group(1).strip()
                body = "\n".join(lines[1:])
        docs.append(Document(title=title, sentences=split_sentences(body.replace("\n", " ")), doc_id=f"ext:{k}"))
    return docs


def example_from_docs(qid: str, question: str, answers: list[str], docs: list[Document], tok: Tokenizer,
                      rng: random.Random, dataset: str, target_length: int = 0, max_chunk_tokens: int = 256,
                      min_chunk_tokens: int = 32, cluster_id: str | None = None, meta: dict | None = None) -> Example:
    chunks: list[Chunk] = []
    for d in docs:
        for p in chunk_document(d, tok, max_chunk_tokens, min_chunk_tokens):
            chunks.append(Chunk(cid=-1, title=d.title, text=p.text, doc_id=d.doc_id, kind=EXTERNAL,
                                sent_ids=p.sent_ids, n_tokens=p.n_tokens))
    ids = assign_ids(len(chunks), [c.text for c in chunks] + [c.title for c in chunks] + [question], rng)
    for c, i in zip(chunks, ids):
        c.cid = i
    return Example(qid=qid, cluster_id=cluster_id or qid, question=question, answer=answers[0] if answers else "",
                   aliases=list(answers[1:]), chunks=chunks, dataset=dataset, split="external",
                   target_length=target_length, noise_level="external", meta=meta or {})


def _first(d: dict, keys: Iterable[str], default=None):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return default


def _answers(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    return [str(x) for x in v]


_LEN_RE = re.compile(r"(?<![0-9a-z])(\d+(?:\.\d+)?)\s*([kK])(?![a-z])")


def length_from_name(name: str) -> int:
    """``eval_7K.json`` / ``hotpotqa-112k.jsonl`` → 7000 / 112000 (0 if absent)."""
    m = None
    for m in _LEN_RE.finditer(Path(name).stem):
        pass
    return int(float(m.group(1)) * 1000) if m else 0


def _rows(path: str | Path) -> list[dict]:
    """Rows of a benchmark file: .jsonl, .json (list or {"data": [...]}), .tsv / .csv (FRAMES test.tsv)."""
    path = Path(path)
    if path.suffix in (".tsv", ".csv"):
        import csv

        csv.field_size_limit(1 << 30)
        with open(path, encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh, delimiter="\t" if path.suffix == ".tsv" else ","))
    rows = list(read_jsonl(path)) if path.suffix == ".jsonl" else read_json(path)
    if isinstance(rows, dict):
        rows = rows.get("data") or list(rows.values())
    return rows


def load_flat_file(path: str | Path, tok: Tokenizer, dataset: str, seed: int = 0, length_key: str | None = None,
                   question_keys=("input", "question", "query"), context_keys=("context", "documents", "ctx"),
                   answer_keys=("answers", "answer", "outputs"), id_keys=("_id", "id", "qid", "index"),
                   length: int | None = None, max_chunk_tokens: int = 256,
                   min_chunk_tokens: int = 32) -> Iterator[Example]:
    """Generic loader for MemAgent / PARSER / LongBench style files (json list or jsonl).

    ``length`` (tokens) overrides the per-row ``length_key`` and the length in the file name.
    """
    path = Path(path)
    rows = _rows(path)
    rng = random.Random(seed)
    file_len = length if length is not None else length_from_name(path.name)
    if length is None and not file_len and not length_key:
        # no length in the name (MemAgent: eval_50.json = 50 documents): label the file by its measured
        # median context length, rounded to 1K (≈ 7K / 14K / 28K / 56K / 112K for MemAgent)
        exs = list(load_flat_file(path, tok, dataset, seed, None, question_keys, context_keys, answer_keys,
                                  id_keys, length=0, max_chunk_tokens=max_chunk_tokens,
                                  min_chunk_tokens=min_chunk_tokens))
        sizes = sorted(sum(c.n_tokens for c in e.chunks) for e in exs)
        L = int(round(sizes[len(sizes) // 2] / 1000.0)) * 1000 if sizes else 0
        for e in exs:
            if L:
                e.qid = f"{e.qid}@{L}"
                e.target_length = L
                e.meta["length_tag"] = f"{L // 1000}K"
                e.meta["length_measured"] = True
            yield e
        return
    for k, r in enumerate(rows):
        q = _first(r, question_keys)
        ctx = _first(r, context_keys)
        if isinstance(ctx, list):
            ctx = "\n\n".join(f"Document {i + 1}:\n{x if isinstance(x, str) else ' '.join(map(str, x))}"
                              for i, x in enumerate(ctx))
        ans = _answers(_first(r, answer_keys))
        qid = str(_first(r, id_keys, k))
        L = file_len or (int(r.get(length_key, 0)) if length_key and r.get(length_key) else 0)
        yield example_from_docs(f"{dataset}-{qid}" + (f"@{L}" if L else ""), q, ans, split_raw_context(ctx or ""),
                                tok, rng, dataset, target_length=L, cluster_id=f"{dataset}-{qid}",
                                max_chunk_tokens=max_chunk_tokens, min_chunk_tokens=min_chunk_tokens,
                                meta={"source_file": str(path), "raw_context": ctx or "",
                                      "length_tag": f"{L // 1000}K" if L else ""})


def load_longbench(path: str | Path, tok: Tokenizer, task: str, seed: int = 0, **kw) -> Iterator[Example]:
    """LongBench jsonl (fields: input, context, answers, length, _id); tasks hotpotqa / 2wikimqa / musique.
    Lengths vary per question; ``target_length`` is the row's ``length`` field (words in LongBench)."""
    yield from load_flat_file(path, tok, f"longbench-{task}", seed, length=0, **kw)


def load_memagent_hotpotqa(path: str | Path, tok: Tokenizer, length_tag: str | None = None, seed: int = 0,
                           **kw) -> Iterator[Example]:
    """MemAgent's HotpotQA files (7K … 112K, 128 questions per point). Same question across files = one cluster."""
    L = length_from_name(length_tag) if length_tag else None
    for ex in load_flat_file(path, tok, "memagent-hotpotqa", seed, length=L, **kw):
        yield ex


def load_parser_2wiki(path: str | Path, tok: Tokenizer, length_tag: str | None = None, seed: int = 0,
                      **kw) -> Iterator[Example]:
    L = length_from_name(length_tag) if length_tag else None
    yield from load_flat_file(path, tok, "parser-2wiki", seed, length=L, **kw)


def label_gold(examples: Iterable[Example], sources: Iterable[RawExample], min_sent_chars: int = 20) -> dict:
    """Map external examples back to source questions (normalized question text) and mark the chunks
    that contain a supporting sentence as GOLD (with its hop step). Returns counts."""
    by_q: dict[str, RawExample] = {}
    for r in sources:
        by_q.setdefault(normalize_answer(r.question), r)
    n = matched = labelled = 0
    for ex in examples:
        n += 1
        r = by_q.get(normalize_answer(ex.question))
        if r is None:
            continue
        matched += 1
        docs = {d.title: d for d in r.docs}
        step_of: dict[str, int] = {}
        for h in r.hops:
            for t in h.doc_titles:
                step_of[t] = min(step_of.get(t, h.step), h.step)
        sups = []
        for t, sids in r.supporting.items():
            d = docs.get(t)
            if d is None:
                continue
            for sid in sids:
                if 0 <= sid < len(d.sentences):
                    sent = normalize_answer(d.sentences[sid])
                    if len(sent) >= min(min_sent_chars, len(normalize_answer(d.text))):
                        sups.append((t, sent))
        got = False
        for c in ex.chunks:
            body = normalize_answer(f"{c.title} {c.text}")
            hit = [t for t, sent in sups if sent and sent in body]
            if hit:
                c.kind = GOLD
                c.step = min(step_of.get(t, 1) for t in hit)
                got = True
            elif normalize_answer(c.title) in {normalize_answer(t) for t in r.supporting}:
                c.kind = OTHER
        if got:
            labelled += 1
            ex.hops = list(r.hops)
            ex.answer_type = r.answer_type
            ex.qa_type = r.qa_type
            ex.meta["gold_source"] = r.qid
    return {"examples": n, "matched": matched, "labelled": labelled}


def build_frames_contexts(frames_rows: list[dict], articles: dict[str, str], tok: Tokenizer,
                          seed: int = 0, **kw) -> Iterator[Example]:
    """FRAMES: the context is the set of linked Wikipedia articles (2–15). ``articles`` maps URL or title to text
    (downloaded once at S0; this construction is also checked against LongPAS's FRAMES numbers)."""
    from ..data.fetch import frames_links

    rng = random.Random(seed)
    for k, r in enumerate(frames_rows):
        links = frames_links([r])   # same link set as `fetch --what frames-articles` (wiki_links + wikipedia_link_N)
        docs = []
        for j, url in enumerate(links):
            title = urllib.parse.unquote(url.rstrip("/").split("/")[-1].split("#")[0]).replace("_", " ")
            text = articles.get(url) or articles.get(title)
            if not text:
                continue
            docs.append(Document(title=title, sentences=split_sentences(text.replace("\n", " ")), doc_id=f"frames:{j}"))
        q = r.get("Prompt") or r.get("question")
        ans = _answers(r.get("Answer") or r.get("answer"))
        raw = "\n\n".join(f"Document {i + 1}:\n{d.title}\n{d.text}" for i, d in enumerate(docs))
        yield example_from_docs(f"frames-{k}", q, ans, docs, tok, rng, "frames", **kw,
                                meta={"n_articles": len(docs), "raw_context": raw})


def question_set(paths: Iterable[str | Path], question_keys=("input", "question", "query", "Prompt")) -> list[str]:
    """All questions of external benchmark files (for the train-overlap check; must be 0 after removal)."""
    qs = []
    for p in paths:
        for r in _rows(p):
            q = _first(r, question_keys)
            if q:
                qs.append(q)
    return qs
