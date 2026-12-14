"""Question types of the train mix (Mục 4).

multi-hop 50%, paraphrased 15%, counterfactual entities 15%, needs-many-passages 10%,
no-context-needed 10%. Also the held-out counterfactual test set (64K, 500 questions),
which measures the parametric-memory channel (RQ5) and UCR.
"""
from __future__ import annotations

import copy
import random
import re
from typing import Callable, Iterable

from ..text import normalize_answer
from .types import (ANS_ENTITY, ANS_NUMBER, QT_COUNTERFACTUAL, QT_MANY, QT_MULTIHOP, QT_NO_CONTEXT,
                    QT_PARAPHRASE, RawExample)

_ONSETS = ["b", "br", "d", "dr", "f", "g", "k", "kr", "l", "m", "n", "p", "r", "s", "st", "t", "v", "z", "th", "sh"]
_NUCLEI = ["a", "e", "i", "o", "u", "ai", "ea", "io", "ou", "y"]
_CODAS = ["", "n", "r", "l", "s", "th", "m", "x", "nd", "rk"]

PARAPHRASE_PROMPT = (
    "Rewrite the question so that it asks exactly the same thing with different wording. Keep every entity "
    "name unchanged, do not add or remove information, and output only the rewritten question.\n\n"
    "Question: {question}\nRewritten:"
)


def fake_word(rng: random.Random, syllables: int = 2) -> str:
    w = "".join(rng.choice(_ONSETS) + rng.choice(_NUCLEI) + rng.choice(_CODAS) for _ in range(syllables))
    return w.capitalize()


def fake_name_like(original: str, rng: random.Random) -> str:
    """A fabricated entity with the same number of capitalised words (keeps the surface form)."""
    if re.fullmatch(r"\d{3,4}", original.strip()):
        y = int(original)
        return str(y + rng.choice([-1, 1]) * rng.randint(3, 40))
    words = original.split()
    out = []
    for w in words:
        if w[:1].isupper():
            out.append(fake_word(rng, syllables=rng.choice([1, 2, 2, 3])))
        else:
            out.append(w)
    name = " ".join(out)
    return name if name != original else fake_word(rng, 3)


def _replace_all(text: str, mapping: dict[str, str]) -> str:
    for old, new in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(r"(?<!\w)" + re.escape(old) + r"(?!\w)", new, text)
    return text


def make_counterfactual(raw: RawExample, rng: random.Random) -> RawExample | None:
    """Replace the answer entity and bridge entities by fabricated names consistently.

    Returns ``None`` if the answer does not occur verbatim in the gold documents (cannot be
    rewritten consistently) or the answer type is not an entity/number.
    """
    if raw.answer_type not in (ANS_ENTITY, ANS_NUMBER):
        return None
    gold_text = " ".join(d.text for d in raw.docs if d.title in raw.supporting)
    if raw.answer not in gold_text:
        return None
    mapping: dict[str, str] = {raw.answer: fake_name_like(raw.answer, rng)}
    for h in raw.hops:
        b = h.bridge
        if b and b != raw.answer and b in gold_text and normalize_answer(b) not in ("yes", "no") and len(b) > 2:
            mapping[b] = fake_name_like(b, rng)
    new = copy.deepcopy(raw)
    for d in new.docs:
        d.sentences = [_replace_all(s, mapping) for s in d.sentences]
        new_title = _replace_all(d.title, mapping)
        if new_title != d.title:
            if d.title in new.supporting:
                new.supporting[new_title] = new.supporting.pop(d.title)
            for h in new.hops:
                h.doc_titles = [new_title if t == d.title else t for t in h.doc_titles]
            d.title = new_title
            d.doc_id = d.doc_id + "#cf"
    new.question = _replace_all(new.question, mapping)
    new.answer = mapping[raw.answer]
    new.aliases = []
    for h in new.hops:
        if h.bridge:
            h.bridge = _replace_all(h.bridge, mapping)
    new.qid = raw.qid + "#cf"
    new.qtype = QT_COUNTERFACTUAL
    # the original names must not reach C through padding / BM25 distractors (leak of the real answer)
    new.meta = {**raw.meta, "cf_mapping": mapping, "cf_original_answers": [raw.answer, *raw.aliases],
                "cf_original_titles": [d.title for d in raw.docs]}
    return new


def clean_paraphrase(text: str) -> str:
    t = (text or "").strip().split("\n")[0].strip()
    t = re.sub(r"^(?:rewritten(?: question)?|question)\s*[:：]\s*", "", t, flags=re.I).strip().strip('"').strip()
    return t


def make_paraphrase(raw: RawExample, paraphraser: Callable[[str], str] | None = None,
                    text: str | None = None) -> RawExample:
    new = copy.deepcopy(raw)
    q = clean_paraphrase(text if text is not None else paraphraser(PARAPHRASE_PROMPT.format(question=raw.question)))
    new.question = q or raw.question
    new.qid = raw.qid + "#para"
    new.qtype = QT_PARAPHRASE
    new.meta = {**raw.meta, "original_question": raw.question}
    return new


def is_many_passages(raw: RawExample) -> bool:
    return len(raw.supporting) >= 3


def compose_train_mix(candidates: list[RawExample], n: int, mix: dict[str, float], rng: random.Random,
                      closed_book_correct: dict[str, bool] | None = None,
                      paraphraser: Callable[[str], str] | None = None,
                      paraphrases: dict[str, str] | None = None) -> list[RawExample]:
    """Sample the train set according to the type mix.

    ``closed_book_correct`` maps qid -> whether the base model answers correctly without C.
    Questions answered correctly closed-book are excluded from every type except no_context
    (and form the no_context pool). Paraphrases come from ``paraphrases`` (qid → rewritten
    question, file of ``sealedread paraphrase``) or a ``paraphraser`` callable; without either,
    the paraphrase quota is filled with plain multi-hop questions.
    """
    cb = closed_book_correct or {}
    pool = list(candidates)
    rng.shuffle(pool)
    known = [r for r in pool if cb.get(r.qid, False)]
    unknown = [r for r in pool if not cb.get(r.qid, False)]
    quotas = {k: int(round(v * n)) for k, v in mix.items()}
    diff = n - sum(quotas.values())
    quotas[QT_MULTIHOP] = quotas.get(QT_MULTIHOP, 0) + diff

    out: list[RawExample] = []
    used: set[str] = set()

    def take(src: Iterable[RawExample], k: int, pred=lambda r: True) -> list[RawExample]:
        got = []
        for r in src:
            if len(got) >= k:
                break
            if r.qid in used or not pred(r):
                continue
            used.add(r.qid)
            got.append(r)
        return got

    # no_context: known closed-book
    for r in take(known, quotas.get(QT_NO_CONTEXT, 0)):
        r = copy.deepcopy(r)
        r.qtype = QT_NO_CONTEXT
        out.append(r)
    # many passages
    for r in take(unknown, quotas.get(QT_MANY, 0), is_many_passages):
        r = copy.deepcopy(r)
        r.qtype = QT_MANY
        out.append(r)
    # counterfactual
    k_cf = quotas.get(QT_COUNTERFACTUAL, 0)
    got = 0
    for r in unknown:
        if got >= k_cf:
            break
        if r.qid in used:
            continue
        cf = make_counterfactual(r, rng)
        if cf is None:
            continue
        used.add(r.qid)
        out.append(cf)
        got += 1
    # paraphrase
    k_para = quotas.get(QT_PARAPHRASE, 0)
    if paraphrases:
        for r in take(unknown, k_para, lambda r: bool(clean_paraphrase(paraphrases.get(r.qid, "")))):
            out.append(make_paraphrase(r, text=paraphrases[r.qid]))
    elif paraphraser is not None:
        for r in take(unknown, k_para):
            out.append(make_paraphrase(r, paraphraser))
    else:
        quotas[QT_MULTIHOP] += k_para
    # multihop (fills the remainder)
    remaining = n - len(out)
    for r in take(unknown, remaining):
        r = copy.deepcopy(r)
        r.qtype = QT_MULTIHOP
        out.append(r)
    rng.shuffle(out)
    return out
