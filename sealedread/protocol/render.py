"""Token-level rendering of the two streams (Mục 3.3) — shared by inference and training.

Locate stream  F = A ⊕ Q ⊕ C ⊕ Q' ⊕ T' ⊕ H+   (H+ = H with the ID tokens of earlier rounds)
Reason stream  R = A ⊕ Q ⊕ Q' ⊕ T' ⊕ H        (no token of C and no ID token; position IDs
                                                 contiguous from 0 — the *compact frame*)
NM stream      = A ⊕ Q ⊕ C ⊕ Q' ⊕ T' ⊕ H+      (single causal stream, reasoning sees C)

Full frame (analysis only): position IDs of Q' and everything after it in R start at
|A| + |Q| + |C| instead of |A| + |Q|; C is still masked.

Every piece is tokenized on its own so the engine (which appends pieces one at a time)
and the training renderer produce identical token sequences. Labels mark which tokens
carry loss: ``ID`` (ID tokens and </locate> of the locate stream) and ``REASON`` (tokens
produced in the reasoning phase: reason contents, </reason>, the decision to open
<locate> or <answer>, and the answer).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ..data.types import Example
from ..tokenization import Tokenizer, tokenizer_fingerprint
from .prompts import EncodedPrompt
from .tags import (ANSWER_CLOSE, ANSWER_OPEN, KNOWLEDGE_CLOSE, KNOWLEDGE_OPEN, LOCATE_CLOSE, LOCATE_OPEN,
                   REASON_CLOSE, REASON_OPEN, id_label)
from .transcript import Transcript

NONE, ID, REASON = 0, 1, 2


@dataclass
class RenderedSequence:
    ids: list[int]
    labels: list[int]          # NONE / ID / REASON per token (the label applies to *predicting* this token)
    positions: list[int]

    def __len__(self) -> int:
        return len(self.ids)

    def n(self, kind: int) -> int:
        return sum(1 for l in self.labels if l == kind)


class Pieces:
    """Tokenized protocol pieces (cached)."""

    def __init__(self, tok: Tokenizer, sep: str = "\n") -> None:
        self.tok = tok
        self.sep = sep
        self._enc = lru_cache(maxsize=100_000)(lambda s: tuple(tok.encode(s)))

    def enc(self, s: str) -> list[int]:
        return list(self._enc(s))

    # tags
    def reason_open(self) -> list[int]:
        return self.enc(REASON_OPEN)

    def reason_close(self) -> list[int]:
        return self.enc(REASON_CLOSE)

    def decision(self, tag: str) -> list[int]:
        assert tag in ("locate", "answer")
        return self.enc(self.sep + (LOCATE_OPEN if tag == "locate" else ANSWER_OPEN))

    def id_piece(self, cid: int, first: bool) -> list[int]:
        return self.enc(("" if first else " ") + id_label(cid))

    def locate_close(self) -> list[int]:
        return self.enc(LOCATE_CLOSE)

    def answer_close(self) -> list[int]:
        return self.enc(ANSWER_CLOSE)

    def knowledge_block(self, example: Example, ids_in_c_order: list[int]) -> list[int]:
        by_id = example.chunk_by_id()
        body = "\n".join(by_id[i].render() for i in ids_in_c_order)
        return self.enc(f"{self.sep}{KNOWLEDGE_OPEN}{body}{KNOWLEDGE_CLOSE}{self.sep}")

    def content(self, text: str) -> list[int]:
        return self.enc(text)

    @property
    def fingerprint(self) -> str:
        fp = getattr(self, "_fp", None)
        if fp is None:
            fp = self._fp = tokenizer_fingerprint(self.tok)
        return fp

    def event_content(self, e: dict, transcript: Transcript) -> list[int]:
        """Tokens of a reason/answer event.

        Recorded ``token_ids`` are reused only when the transcript was produced with the *same*
        tokenizer (``stats["tokenizer"]``); otherwise (e.g. teacher traces from another model
        family, or old transcripts without the field) the text is re-encoded with this tokenizer.
        """
        ids = e.get("token_ids")
        if ids is not None and transcript.stats.get("tokenizer") == self.fingerprint:
            return list(ids)
        return self.content(e["text"])


class StreamRenderer:
    def __init__(self, tok: Tokenizer, sep: str = "\n") -> None:
        self.p = Pieces(tok, sep)

    def render(self, prompt: EncodedPrompt, transcript: Transcript, example: Example, stream: str,
               frame: str = "compact", truncate_f_after_last_locate: bool = True) -> RenderedSequence:
        """stream ∈ {"F", "R", "NM"}."""
        assert stream in ("F", "R", "NM")
        ids: list[int] = []
        labels: list[int] = []
        positions: list[int] = []
        pos = 0

        def add(toks: list[int], lab: int) -> None:
            nonlocal pos
            ids.extend(toks)
            labels.extend([lab] * len(toks))
            positions.extend(range(pos, pos + len(toks)))
            pos += len(toks)

        add(prompt.A + prompt.Q, NONE)
        if stream == "R":
            if frame == "full":
                pos += len(prompt.C)
        else:
            add(prompt.C, NONE)
        add(prompt.Qp + prompt.Tp, NONE)

        see_ids = stream in ("F", "NM")
        reason_lab = REASON if stream in ("R", "NM") else NONE
        id_lab = ID if stream in ("F", "NM") else NONE
        last_locate_end = None
        for e in transcript.events:
            t = e["t"]
            if t == "reason":
                add(self.p.reason_open(), NONE)
                add(self.p.event_content(e, transcript), reason_lab)
                add(self.p.reason_close(), reason_lab)
            elif t == "locate":
                add(self.p.decision("locate"), reason_lab)
                if see_ids:
                    for j, cid in enumerate(e["ids"]):
                        add(self.p.id_piece(cid, first=(j == 0)), id_lab)
                    add(self.p.locate_close(), id_lab)
                    last_locate_end = len(ids)
                else:
                    add(self.p.locate_close(), NONE)
            elif t == "knowledge":
                pos_in_c = example.position_of()
                order = sorted(e["ids"], key=lambda i: pos_in_c[i])
                add(self.p.knowledge_block(example, order), NONE)
            elif t == "answer":
                add(self.p.decision("answer"), reason_lab)
                add(self.p.event_content(e, transcript), reason_lab)
                add(self.p.answer_close(), reason_lab)
        if stream == "F" and truncate_f_after_last_locate and last_locate_end is not None:
            ids, labels, positions = ids[:last_locate_end], labels[:last_locate_end], positions[:last_locate_end]
        return RenderedSequence(ids, labels, positions)
