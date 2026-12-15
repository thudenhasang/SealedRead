"""Sentence-boundary chunking (Mục 3.1.2).

Rules: chunks follow sentence boundaries with a 256-token cap; chunks under 32
tokens are merged with an adjacent chunk *of the same document* when the merged
chunk stays within the cap. A single sentence longer than the cap is split on
word boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..tokenization import Tokenizer, count_tokens
from .types import Document


@dataclass
class TextPiece:
    text: str
    sent_ids: list[int]
    n_tokens: int


def _split_long_sentence(sent: str, tok: Tokenizer, max_tokens: int) -> list[str]:
    words = sent.split()
    out: list[str] = []
    cur: list[str] = []
    for w in words:
        cand = " ".join(cur + [w])
        if cur and count_tokens(tok, cand) > max_tokens:
            out.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_document(doc: Document, tok: Tokenizer, max_tokens: int = 256, min_tokens: int = 32) -> list[TextPiece]:
    # 1) expand sentences, splitting sentences longer than the cap
    units: list[tuple[str, int]] = []
    for sid, s in enumerate(doc.sentences):
        s = s.strip()
        if not s:
            continue
        if count_tokens(tok, s) > max_tokens:
            units.extend((part, sid) for part in _split_long_sentence(s, tok, max_tokens))
        else:
            units.append((s, sid))
    if not units:
        return []
    # 2) greedy packing under the cap
    pieces: list[TextPiece] = []
    cur_text: list[str] = []
    cur_ids: list[int] = []
    for s, sid in units:
        cand = " ".join(cur_text + [s])
        if cur_text and count_tokens(tok, cand) > max_tokens:
            t = " ".join(cur_text)
            pieces.append(TextPiece(t, sorted(set(cur_ids)), count_tokens(tok, t)))
            cur_text, cur_ids = [s], [sid]
        else:
            cur_text.append(s)
            cur_ids.append(sid)
    if cur_text:
        t = " ".join(cur_text)
        pieces.append(TextPiece(t, sorted(set(cur_ids)), count_tokens(tok, t)))
    # 3) merge pieces shorter than min_tokens with a neighbour of the same document, but only if the
    #    merged piece stays under the cap (prefer the shorter neighbour that fits; otherwise keep it short)
    i = 0
    while i < len(pieces) and len(pieces) > 1:
        p = pieces[i]
        if p.n_tokens >= min_tokens:
            i += 1
            continue
        opts = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(pieces):
                a, b = (pieces[j], p) if j < i else (p, pieces[j])
                t = a.text + " " + b.text
                n = count_tokens(tok, t)
                if n <= max_tokens:
                    opts.append((pieces[j].n_tokens, j, t, sorted(set(a.sent_ids + b.sent_ids)), n))
        if not opts:
            i += 1
            continue
        _, j, t, ids, n = min(opts)
        lo = min(i, j)
        pieces[lo:lo + 2] = [TextPiece(t, ids, n)]
        i = max(0, lo - 1)
    return pieces
