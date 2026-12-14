"""Leak filtering (Mục 4).

- ``leaks_answer``: an answer leak in a non-gold passage depends on the answer type
  (entity/value: the answer string appears; yes/no: never filtered by string;
  comparison: the winning entity appears together with the compared attribute —
  approximated by the answer string).
- ``external_overlap``: counts train questions that also appear in an external benchmark
  file (MemAgent, PARSER, LongBench, FRAMES). The count must be 0: overlapping
  questions are removed from train.
- ``dev_article_overlap``: Wikipedia articles present in both train and dev pools
  (property of the source datasets; only reported).
"""
from __future__ import annotations

from typing import Iterable

from ..text import contains_answer, normalize_answer
from .types import ANS_YESNO, Document, RawExample


def leaks_answer(text: str, answer: str, answer_type: str, aliases: Iterable[str] = ()) -> bool:
    if answer_type == ANS_YESNO:
        return False
    for a in [answer, *aliases]:
        if a and normalize_answer(a) not in ("", "yes", "no") and contains_answer(text, a):
            return True
    return False


def filter_leaky_docs(docs: Iterable[Document], raw: RawExample) -> list[Document]:
    return [d for d in docs if not leaks_answer(f"{d.title} {d.text}", raw.answer, raw.answer_type, raw.aliases)]


def question_key(q: str) -> str:
    return normalize_answer(q)


def external_overlap(train_questions: Iterable[str], external_questions: Iterable[str]) -> set[str]:
    ext = {question_key(q) for q in external_questions}
    return {q for q in train_questions if question_key(q) in ext}


def remove_overlapping(train: list[RawExample], external_questions: Iterable[str]) -> tuple[list[RawExample], int]:
    ext = {question_key(q) for q in external_questions}
    kept = [r for r in train if question_key(r.question) not in ext]
    return kept, len(train) - len(kept)


def dev_article_overlap(train_docs: Iterable[Document], dev_docs: Iterable[Document]) -> int:
    tr = {d.title for d in train_docs}
    return len({d.title for d in dev_docs if d.title in tr})
