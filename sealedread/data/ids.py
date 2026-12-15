"""Random chunk IDs (Mục 3.1.3).

IDs are drawn without replacement from 1–9999 and avoid every number that
already appears in the text of C, so <locate> has to *copy labels* rather than
learn positions or confuse a label with a year/quantity in the passage.
"""
from __future__ import annotations

import random
import re
from typing import Iterable

_NUM_RE = re.compile(r"\d+")


def numbers_in_text(texts: Iterable[str], low: int = 1, high: int = 9999, windows: bool = False) -> set[int]:
    """Numbers present in the texts. With ``windows=True`` also every 1–4 digit window of a
    digit string (e.g. "19611" bans 1961 and 9611 too) — stricter, off by default."""
    out: set[int] = set()
    for t in texts:
        for m in _NUM_RE.findall(t):
            if windows:
                for L in range(1, 5):
                    for i in range(0, max(0, len(m) - L) + 1):
                        v = int(m[i:i + L])
                        if low <= v <= high:
                            out.add(v)
            else:
                v = int(m) if len(m) <= 5 else -1
                if low <= v <= high:
                    out.add(v)
    return out


def assign_ids(n: int, texts: Iterable[str], rng: random.Random, low: int = 1, high: int = 9999,
               windows: bool = False) -> list[int]:
    """Sample ``n`` distinct IDs in [low, high] avoiding numbers present in ``texts`` (no repeats)."""
    texts = list(texts)
    banned = numbers_in_text(texts, low, high, windows=windows)
    pool = [i for i in range(low, high + 1) if i not in banned]
    if len(pool) < n:
        raise ValueError(f"cannot draw {n} distinct IDs: only {len(pool)} numbers in [{low},{high}] are free")
    return rng.sample(pool, n)
