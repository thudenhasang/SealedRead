"""Core data structures shared by the data pipeline, the engine and evaluation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# chunk kinds
GOLD = "gold"            # thuộc G: chứa ít nhất một câu hỗ trợ
ALSO_OK = "also_ok"      # G+: ngoài G nhưng vẫn nêu đáp án hay sự kiện cầu nối
HARD = "hard"            # đoạn nhiễu gốc của câu hỏi
BM25_NOISE = "bm25"      # đoạn nhiễu BM25
PAD = "pad"              # đoạn đệm
EXTERNAL = "external"    # benchmark ngoài: không có nhãn G
OTHER = "other"          # phần còn lại của tài liệu chuẩn (không hỗ trợ, không nêu đáp án)
DISTRACTOR_KINDS = (HARD, BM25_NOISE)

# answer types
ANS_ENTITY = "entity"
ANS_YESNO = "yesno"
ANS_COMPARISON = "comparison"
ANS_NUMBER = "number"

# question types (train mix)
QT_MULTIHOP = "multihop"
QT_PARAPHRASE = "paraphrase"
QT_COUNTERFACTUAL = "counterfactual"
QT_MANY = "many_passages"
QT_NO_CONTEXT = "no_context"


@dataclass
class Document:
    title: str
    sentences: list[str]
    section: str = ""
    doc_id: str = ""
    pool: str = "train"      # which official split the document came from

    @property
    def text(self) -> str:
        return " ".join(s.strip() for s in self.sentences if s.strip())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Document":
        return cls(**d)


@dataclass
class Hop:
    step: int                 # 1-based hop index
    doc_titles: list[str]     # documents that hold this hop's evidence
    bridge: str | None = None # entity/value resolved by this hop (cầu nối)
    sub_question: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RawExample:
    """A question from HotpotQA / 2Wiki / MuSiQue in a unified format (before context building)."""

    qid: str
    question: str
    answer: str
    dataset: str
    split: str
    docs: list[Document]                       # gold documents + original distractors
    supporting: dict[str, list[int]]           # title -> supporting sentence indices
    hops: list[Hop] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    answer_type: str = ANS_ENTITY
    qa_type: str = ""                          # dataset-specific type (bridge, comparison, compositional...)
    qtype: str = QT_MULTIHOP
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def gold_titles(self) -> list[str]:
        return list(self.supporting.keys())

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RawExample":
        d = dict(d)
        d["docs"] = [Document.from_dict(x) for x in d["docs"]]
        d["hops"] = [Hop(**h) for h in d.get("hops", [])]
        return cls(**d)


@dataclass
class Chunk:
    cid: int                   # nhãn ID ngẫu nhiên (1–9999)
    title: str
    text: str
    section: str = ""
    doc_id: str = ""
    kind: str = PAD
    step: int | None = None    # hop index for gold chunks
    sent_ids: list[int] = field(default_factory=list)
    n_tokens: int = 0

    @property
    def label(self) -> str:
        return label_of(self.cid)

    def header(self) -> str:
        return f"({self.title} / {self.section})" if self.section else f"({self.title})"

    def render(self) -> str:
        """Verbatim form in C — also exactly what the engine pastes into <knowledge>."""
        return f"[[S_{self.cid}]] {self.header()} {self.text} [[/S_{self.cid}]]"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        return cls(**d)


def label_of(cid: int) -> str:
    return f"[[S_{cid}]]"


@dataclass
class Example:
    """A question with its fully built long context C (a list of labelled chunks in order)."""

    qid: str
    cluster_id: str            # câu hỏi gốc (cụm cho bootstrap)
    question: str
    answer: str
    chunks: list[Chunk]
    dataset: str = ""
    split: str = ""
    aliases: list[str] = field(default_factory=list)
    answer_type: str = ANS_ENTITY
    qtype: str = QT_MULTIHOP
    qa_type: str = ""
    hops: list[Hop] = field(default_factory=list)
    target_length: int = 0
    noise_level: str = "hard"
    gold_bm25_rank: dict[int, int] = field(default_factory=dict)  # cid -> BM25 rank (0-based) in C
    meta: dict[str, Any] = field(default_factory=dict)

    # ---- convenience views -------------------------------------------------
    @property
    def ids(self) -> list[int]:
        return [c.cid for c in self.chunks]

    @property
    def gold_ids(self) -> set[int]:
        return {c.cid for c in self.chunks if c.kind == GOLD}

    @property
    def also_ok_ids(self) -> set[int]:
        return {c.cid for c in self.chunks if c.kind == ALSO_OK}

    @property
    def distractor_ids(self) -> set[int]:
        return {c.cid for c in self.chunks if c.kind in DISTRACTOR_KINDS}

    def chunk_by_id(self) -> dict[int, Chunk]:
        return {c.cid: c for c in self.chunks}

    def position_of(self) -> dict[int, int]:
        return {c.cid: i for i, c in enumerate(self.chunks)}

    def gold_steps(self) -> dict[int, int]:
        return {c.cid: c.step for c in self.chunks if c.kind == GOLD and c.step is not None}

    def context_text(self) -> str:
        return "\n".join(c.render() for c in self.chunks)

    @property
    def n_steps(self) -> int:
        steps = [c.step for c in self.chunks if c.kind == GOLD and c.step is not None]
        return max(steps) if steps else 0

    @property
    def requires_full_recall(self) -> bool:
        """So sánh và có/không yêu cầu Rec = 1 vì đoán bừa đã đúng 50%."""
        return self.answer_type in (ANS_YESNO, ANS_COMPARISON)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["gold_bm25_rank"] = {str(k): v for k, v in self.gold_bm25_rank.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Example":
        d = dict(d)
        d["chunks"] = [Chunk.from_dict(c) for c in d["chunks"]]
        d["hops"] = [Hop(**h) for h in d.get("hops", [])]
        d["gold_bm25_rank"] = {int(k): v for k, v in d.get("gold_bm25_rank", {}).items()}
        return cls(**d)
