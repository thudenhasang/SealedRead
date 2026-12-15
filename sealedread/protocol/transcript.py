"""Solution transcript: the history H of one solution (events in order)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .tags import ANSWER_CLOSE, ANSWER_OPEN, KNOWLEDGE_CLOSE, KNOWLEDGE_OPEN, LOCATE_CLOSE, LOCATE_OPEN, \
    REASON_CLOSE, REASON_OPEN, extract_lookup, id_label


@dataclass
class Transcript:
    qid: str
    system: str = "SR"
    events: list[dict[str, Any]] = field(default_factory=list)
    answer: str | None = None
    valid: bool = True
    error: str | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    # ---- event constructors ------------------------------------------------
    def add_reason(self, text: str, token_ids: list[int] | None = None, capped: bool = False) -> None:
        self.events.append({"t": "reason", "text": text, "token_ids": token_ids, "capped": capped})

    def add_locate(self, ids: list[int], by: str = "model") -> None:
        self.events.append({"t": "locate", "ids": list(ids), "by": by})

    def add_knowledge(self, ids: list[int], injected: list[int] | None = None) -> None:
        self.events.append({"t": "knowledge", "ids": list(ids), "injected": list(injected or [])})

    def add_answer(self, text: str, token_ids: list[int] | None = None, capped: bool = False) -> None:
        self.events.append({"t": "answer", "text": text, "token_ids": token_ids, "capped": capped})
        self.answer = text.strip()

    # ---- views ------------------------------------------------------------
    @property
    def rounds(self) -> int:
        return sum(1 for e in self.events if e["t"] == "locate")

    def locate_rounds(self) -> list[list[int]]:
        return [e["ids"] for e in self.events if e["t"] == "locate"]

    @property
    def selected_ids(self) -> list[int]:
        """S: union of IDs chosen in <locate> (injected noise is *not* part of S)."""
        out: list[int] = []
        for e in self.events:
            if e["t"] == "locate":
                for i in e["ids"]:
                    if i not in out:
                        out.append(i)
        return out

    @property
    def pasted_ids(self) -> list[int]:
        out: list[int] = []
        for e in self.events:
            if e["t"] == "knowledge":
                out.extend(e["ids"])
        return out

    @property
    def injected_ids(self) -> list[int]:
        return [i for e in self.events if e["t"] == "knowledge" for i in e.get("injected", [])]

    def reasons(self) -> list[str]:
        return [e["text"] for e in self.events if e["t"] == "reason"]

    def lookups(self) -> list[str]:
        out = []
        for r in self.reasons():
            lk = extract_lookup(r)
            if lk:
                out.append(lk)
        return out

    def reasoning_text(self) -> str:
        return "\n".join(self.reasons())

    def opened_locate(self) -> bool:
        return self.rounds > 0

    def to_text(self, chunk_render: dict[int, str] | None = None, with_ids: bool = True) -> str:
        """Human-readable rendering (debugging / CoT conversion)."""
        parts = []
        for e in self.events:
            t = e["t"]
            if t == "reason":
                parts.append(f"{REASON_OPEN}{e['text']}{REASON_CLOSE}")
            elif t == "locate":
                inner = " ".join(id_label(i) for i in e["ids"]) if with_ids else ""
                parts.append(f"{LOCATE_OPEN}{inner}{LOCATE_CLOSE}")
            elif t == "knowledge":
                body = "\n".join(chunk_render[i] for i in e["ids"]) if chunk_render else " ".join(
                    id_label(i) for i in e["ids"])
                parts.append(f"{KNOWLEDGE_OPEN}{body}{KNOWLEDGE_CLOSE}")
            elif t == "answer":
                parts.append(f"{ANSWER_OPEN}{e['text']}{ANSWER_CLOSE}")
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Transcript":
        return cls(**d)
