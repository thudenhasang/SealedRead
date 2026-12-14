"""Answer normalization shared by data filtering and metrics (SQuAD/HotpotQA style)."""
from __future__ import annotations

import re
import string
import unicodedata

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation) | {"‘", "’", "“", "”", "–", "—", "…"}


def normalize_answer(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def contains_answer(text: str, answer: str) -> bool:
    """Whole-word containment of the normalized answer in the normalized text."""
    a = normalize_answer(answer)
    if not a:
        return False
    t = normalize_answer(text)
    return re.search(r"(?:^|\s)" + re.escape(a) + r"(?:\s|$)", t) is not None
