"""Loaders for HotpotQA, 2WikiMultihopQA and MuSiQue into :class:`RawExample`.

Expected files (official releases):
- HotpotQA distractor setting: ``hotpot_train_v1.1.json``, ``hotpot_dev_distractor_v1.json``
  (fields: _id, question, answer, supporting_facts [[title, sent_id]], context [[title, [sents]]], type, level)
- 2WikiMultihopQA: ``train.json``, ``dev.json``
  (fields: _id, question, answer, supporting_facts, context, type, evidences [[s, r, o]])
- MuSiQue answerable: ``musique_ans_v1.0_train.jsonl``, ``musique_ans_v1.0_dev.jsonl``
  (fields: id, question, answer, answer_aliases, paragraphs [{idx,title,paragraph_text,is_supporting}],
   question_decomposition [{id, question, answer, paragraph_support_idx}])

Hop order (needed for the hop-jump analysis) is recovered as follows:
HotpotQA bridge — the step-2 document is the gold document whose title is
mentioned in the other gold document's supporting sentences; 2Wiki — from the
evidence triples; MuSiQue — from ``question_decomposition``. Comparison
questions have parallel hops (both step 1).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

from .types import (ANS_COMPARISON, ANS_ENTITY, ANS_NUMBER, ANS_YESNO, Document, Hop, RawExample)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(\[])")


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def infer_answer_type(answer: str, qa_type: str = "", candidates: list[str] | None = None) -> str:
    a = answer.strip().lower()
    if a in ("yes", "no"):
        return ANS_YESNO
    if "comparison" in qa_type:
        return ANS_COMPARISON
    if re.fullmatch(r"[\d,.\s]+", a):
        return ANS_NUMBER
    return ANS_ENTITY


def _load_json_or_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        head = fh.read(1)
        fh.seek(0)
        if head == "[":
            return json.load(fh)
        return [json.loads(line) for line in fh if line.strip()]


# --------------------------------------------------------------------------- HotpotQA
def _hotpot_hops(question: str, answer: str, qa_type: str, docs: dict[str, Document],
                 supporting: dict[str, list[int]]) -> list[Hop]:
    titles = list(supporting.keys())
    if qa_type == "comparison" or len(titles) != 2:
        return [Hop(step=1, doc_titles=titles, bridge=None)]
    a, b = titles
    def mentions(src: str, target: str) -> bool:
        sents = [docs[src].sentences[i] for i in supporting[src] if i < len(docs[src].sentences)]
        return _norm(target) in _norm(" ".join(sents))
    a_mentions_b, b_mentions_a = mentions(a, b), mentions(b, a)
    if a_mentions_b and not b_mentions_a:
        first, second = a, b
    elif b_mentions_a and not a_mentions_b:
        first, second = b, a
    else:
        # fall back: the doc whose title appears in the question is step 1
        qa = _norm(question)
        first, second = (a, b) if _norm(a) in qa and _norm(b) not in qa else (b, a) if _norm(b) in qa else (a, b)
    return [Hop(step=1, doc_titles=[first], bridge=second), Hop(step=2, doc_titles=[second], bridge=answer)]


def load_hotpotqa(path: str | Path, split: str) -> Iterator[RawExample]:
    for row in _load_json_or_jsonl(path):
        docs = {}
        for title, sents in row["context"]:
            docs[title] = Document(title=title, sentences=list(sents), doc_id=f"hotpotqa:{title}", pool=split)
        supporting: dict[str, list[int]] = {}
        for title, sid in row.get("supporting_facts", []):
            supporting.setdefault(title, []).append(int(sid))
        qa_type = row.get("type", "")
        hops = _hotpot_hops(row["question"], row["answer"], qa_type, docs, supporting)
        yield RawExample(
            qid=f"hotpotqa-{row['_id']}", question=row["question"], answer=row["answer"],
            dataset="hotpotqa", split=split, docs=list(docs.values()), supporting=supporting, hops=hops,
            answer_type=infer_answer_type(row["answer"], qa_type), qa_type=qa_type,
            meta={"level": row.get("level", "")},
        )


# --------------------------------------------------------------------------- 2Wiki
def _wiki2_hops(row: dict, supporting: dict[str, list[int]]) -> list[Hop]:
    qa_type = row.get("type", "")
    titles = list(supporting.keys())
    ev = row.get("evidences") or []
    if qa_type in ("comparison",) or not ev:
        return [Hop(step=1, doc_titles=titles, bridge=None)]
    if qa_type == "bridge_comparison":
        # two parallel chains of length 2: step 1 = docs of the compared entities, step 2 = docs of bridges
        subj = {_norm(e[0]) for e in ev}
        objs = {_norm(e[2]) for e in ev}
        s1 = [t for t in titles if _norm(t) in subj and _norm(t) not in objs]
        s2 = [t for t in titles if t not in s1]
        hops = [Hop(step=1, doc_titles=s1 or titles, bridge=None)]
        if s2:
            hops.append(Hop(step=2, doc_titles=s2, bridge=row["answer"]))
        return hops
    # compositional / inference: chain of triples
    hops: list[Hop] = []
    used: set[str] = set()
    for k, (s, _r, o) in enumerate(ev, start=1):
        doc = [t for t in titles if _norm(t) == _norm(s) and t not in used]
        if not doc:
            doc = [t for t in titles if _norm(s) in _norm(t) and t not in used][:1]
        used.update(doc)
        hops.append(Hop(step=k, doc_titles=doc, bridge=o))
    leftover = [t for t in titles if t not in used]
    if leftover:
        if hops:
            hops[-1].doc_titles.extend(leftover)
        else:
            hops.append(Hop(step=1, doc_titles=leftover))
    return hops


def load_2wiki(path: str | Path, split: str) -> Iterator[RawExample]:
    for row in _load_json_or_jsonl(path):
        docs = {}
        for title, sents in row["context"]:
            docs[title] = Document(title=title, sentences=list(sents), doc_id=f"2wiki:{title}", pool=split)
        supporting: dict[str, list[int]] = {}
        for title, sid in row.get("supporting_facts", []):
            supporting.setdefault(title, []).append(int(sid))
        qa_type = row.get("type", "")
        yield RawExample(
            qid=f"2wiki-{row['_id']}", question=row["question"], answer=row["answer"], dataset="2wiki",
            split=split, docs=list(docs.values()), supporting=supporting, hops=_wiki2_hops(row, supporting),
            answer_type=infer_answer_type(row["answer"], qa_type), qa_type=qa_type,
        )


# --------------------------------------------------------------------------- MuSiQue
def load_musique(path: str | Path, split: str) -> Iterator[RawExample]:
    for row in _load_json_or_jsonl(path):
        if row.get("answerable") is False:
            continue
        docs: list[Document] = []
        supporting: dict[str, list[int]] = {}
        idx_to_title: dict[int, str] = {}
        seen_titles: dict[str, int] = {}
        for p in row["paragraphs"]:
            title = p["title"]
            # MuSiQue can contain two paragraphs with the same title: make titles unique
            if title in seen_titles:
                seen_titles[title] += 1
                title = f"{title} ({seen_titles[title]})"
            else:
                seen_titles[title] = 1
            sents = split_sentences(p["paragraph_text"])
            docs.append(Document(title=title, sentences=sents, doc_id=f"musique:{title}", pool=split))
            idx_to_title[p["idx"]] = title
            if p.get("is_supporting"):
                supporting[title] = list(range(len(sents)))
        hops: list[Hop] = []
        for k, sub in enumerate(row.get("question_decomposition", []), start=1):
            t = idx_to_title.get(sub.get("paragraph_support_idx"))
            hops.append(Hop(step=k, doc_titles=[t] if t else [], bridge=sub.get("answer"),
                            sub_question=sub.get("question")))
        n_hops = len(row.get("question_decomposition", [])) or 2
        yield RawExample(
            qid=f"musique-{row['id']}", question=row["question"], answer=row["answer"], dataset="musique",
            split=split, docs=docs, supporting=supporting, hops=hops, aliases=list(row.get("answer_aliases", [])),
            answer_type=infer_answer_type(row["answer"]), qa_type=f"{n_hops}hop",
        )


LOADERS = {"hotpotqa": load_hotpotqa, "2wiki": load_2wiki, "musique": load_musique}


def load_source(name: str, path: str | Path, split: str) -> Iterator[RawExample]:
    if name not in LOADERS:
        raise KeyError(f"unknown dataset {name}; known: {sorted(LOADERS)}")
    return LOADERS[name](path, split)
