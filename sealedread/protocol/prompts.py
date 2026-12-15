"""Question-sandwich layout [A][Q][C][Q'][T'] (Mục 3.1.1).

A is the instruction (at the start of the sequence, acting as attention sink), Q comes
before C so that C is encoded with the question known, Q' brings the question back next
to the ID tokens, and T' is the template that opens the answer turn.

Each segment is tokenized *separately*; streams are concatenations of segment tokens, so
the reasoning stream R = A ⊕ Q ⊕ Q' ⊕ T' ⊕ H contains exactly the same A/Q/Q'/T' tokens as
the locate stream F = A ⊕ Q ⊕ C ⊕ Q' ⊕ T' ⊕ H+ (needed for the invariance test).

The chat-template pieces are taken from the tokenizer's *own* chat template
(``derive_chat_format``), so a teacher from another model family, or Qwen3.5 with
thinking off (empty think block in the assistant turn), gets its correct template.
ChatML is only the fallback for tokenizers without a template (unit tests).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

from ..data.types import Example
from ..tokenization import Tokenizer

SEALED_INSTRUCTION = (
    "You answer questions about a long context made of passages labelled [[S_k]]. "
    "Work only with these tags:\n"
    "<reason>...</reason> — reason about what you know, check pasted passages, discard irrelevant ones and say "
    "what is still missing. If you need evidence, end the block with a line 'Look up: <what to find>'.\n"
    "<locate>...</locate> — write 1 to 3 passage labels such as [[S_12]] that contain the missing evidence.\n"
    "<knowledge>...</knowledge> — written by the system: the passages you located, verbatim.\n"
    "<answer>...</answer> — the final answer, as short as possible.\n"
    "Always start with <reason>. After every </reason> open either <locate> or <answer>."
)

DEMONSTRATION = (
    "\n\nExample of the format:\n"
    "<reason>Need (1) the director of the film, (2) where that person was born.\n"
    "Look up: director of The Silent Harbor.</reason>\n"
    "<locate>[[S_2305]] [[S_871]]</locate>\n"
    "<knowledge>[[S_871]] (The Silent Harbor) ... is a 1998 film by Mara Elling ... [[/S_871]]\n"
    "[[S_2305]] (Harbor Lights) ... is a 2003 documentary by Tomas Riel ... [[/S_2305]]</knowledge>\n"
    "<reason>S_871: the director is Mara Elling; S_2305 is another film.\n"
    "Look up: birthplace of Mara Elling.</reason>\n"
    "<locate>[[S_5126]]</locate>\n"
    "<knowledge>[[S_5126]] (Mara Elling) Mara Elling (born 1961 in Porto) is ... [[/S_5126]]</knowledge>\n"
    "<reason>Check: S_871 -> director Mara Elling; S_5126 -> born in Porto.</reason>\n"
    "<answer>Porto</answer>"
)

ORACLE_TEACHER_NOTE = (
    "\nThe system will paste the relevant passages for you when you open <locate>; you may leave it empty."
)

COT_INSTRUCTION = (
    "You answer questions about a long context made of passages labelled [[S_k]]. Think step by step. "
    "For every fact you use, cite the label of its passage, e.g. [[S_12]]. "
    "Finish with a final line 'Answer: <short answer>'."
)

CLOSED_BOOK_INSTRUCTION = "Answer the question with a short answer only. Finish with 'Answer: <short answer>'."

# placeholders used to cut a rendered chat template into pieces
_SYS = "SYSPLACEHOLDERX7731"
_USR = "USRPLACEHOLDERX7731"
_AST = "ASTPLACEHOLDERX7731"


@dataclass(frozen=True)
class ChatFormat:
    """Chat-template pieces.

    With a system turn:   prompt = head + instruction + mid + <user content> + tail
    Without (user only):  prompt = user_head + <user content> + user_tail
    ``tail`` closes the user turn and opens the assistant turn (including the empty think block
    some templates insert when thinking is off). ``turn_end`` closes an assistant turn (SFT targets).
    """

    head: str
    mid: str
    tail: str
    user_head: str
    user_tail: str
    turn_end: str = "<|im_end|>"
    source: str = "chatml"

    @classmethod
    def chatml(cls, thinking: bool | None = False) -> "ChatFormat":
        tail = "<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n" if thinking else "")
        return cls(head="<|im_start|>system\n", mid="<|im_end|>\n<|im_start|>user\n", tail=tail,
                   user_head="<|im_start|>user\n", user_tail=tail, turn_end="<|im_end|>", source="chatml")


def derive_chat_format(hf_tok, thinking: bool | None = False) -> ChatFormat:
    """Cut the tokenizer's chat template into pieces with placeholder messages.

    ``thinking`` is passed as ``enable_thinking`` (Qwen3 / Qwen3.5 templates); ``None`` keeps the
    template default. Templates without a system role (e.g. Gemma) put the instruction at the start
    of the user turn. Raises if the tokenizer has no chat template.
    """
    if not getattr(hf_tok, "chat_template", None):
        raise ValueError("tokenizer has no chat template")
    kw = {} if thinking is None else {"enable_thinking": bool(thinking)}

    def render(msgs, gen=True) -> str:
        return hf_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, **kw)

    uo = render([{"role": "user", "content": _USR}])
    user_head, user_tail = uo.split(_USR, 1)
    turn_end = getattr(hf_tok, "eos_token", None) or "<|im_end|>"
    try:
        t = render([{"role": "user", "content": _USR}, {"role": "assistant", "content": _AST}], gen=False)
        after = t.split(_AST, 1)[1]
        if after.strip():
            turn_end = after.rstrip("\n ")
    except Exception:  # noqa: BLE001
        pass
    try:
        s = render([{"role": "system", "content": _SYS}, {"role": "user", "content": _USR}])
        head, rest = s.split(_SYS, 1)
        mid, tail = rest.split(_USR, 1)
        return ChatFormat(head, mid, tail, user_head, user_tail, turn_end, "template")
    except Exception:  # noqa: BLE001 - no system role: instruction opens the user turn
        return ChatFormat(user_head, "\n\n", user_tail, user_head, user_tail, turn_end, "template-no-system")


@dataclass
class Layout:
    instruction: str = SEALED_INSTRUCTION
    question_prefix: str = "Question: "
    context_header: str = "\n\nContext:\n"
    repeat_prefix: str = "\n\nQuestion (repeated): "
    chat: ChatFormat | None = None   # None → derived from the tokenizer's chat template
    sandwich: bool = True            # False → [A][C][Q][T'] (an alternative layout explored for B0 on dev)
    thinking: bool | None = False    # assistant turn with thinking off (default) / on (B0-3.5) / template default
    template: str | None = None      # author prompt (external benchmarks): user turn with {context} and {question}
    closed_book: bool = False        # [A][question][T'] (closed-book answers, no context)
    raw_context: bool = False        # C = example.meta["raw_context"] (author files, CoT baselines)

    def segments(self, question: str, chat: ChatFormat) -> dict[str, str]:
        if self.template is not None:
            i = self.template.find("{context}")
            if i < 0:
                raise ValueError("prompt template must contain {context}")
            before = self.template[:i].replace("{question}", question)
            after = self.template[i + len("{context}"):].replace("{question}", question)
            return {"A": chat.user_head, "Q": before, "Qp": after, "Tp": chat.user_tail}
        A = f"{chat.head}{self.instruction}{chat.mid}"
        if self.closed_book:
            return {"A": A, "Q": f"{self.question_prefix}{question}", "Qp": "", "Tp": chat.tail}
        if self.sandwich:
            Q = f"{self.question_prefix}{question}{self.context_header}"
            Qp = f"{self.repeat_prefix}{question}"
        else:
            Q = "Context:\n"
            Qp = f"\n\n{self.question_prefix}{question}"
        return {"A": A, "Q": Q, "Qp": Qp, "Tp": chat.tail}


@dataclass
class EncodedPrompt:
    A: list[int]
    Q: list[int]
    C: list[int]
    Qp: list[int]
    Tp: list[int]
    chunk_spans: list[tuple[int, int, int]]   # (cid, start, end) offsets inside C
    truncated: int = 0                        # tokens removed from the middle of C (raw context only)

    @property
    def F_prefix(self) -> list[int]:
        return self.A + self.Q + self.C + self.Qp + self.Tp

    @property
    def R_prefix_head(self) -> list[int]:
        return self.A + self.Q

    @property
    def R_prefix_tail(self) -> list[int]:
        return self.Qp + self.Tp


_warned_fallback: set[str] = set()


def resolve_chat(tok: Tokenizer, layout: Layout) -> ChatFormat:
    if layout.chat is not None:
        return layout.chat
    fn = getattr(tok, "chat_format", None)
    if fn is not None:
        try:
            return fn(layout.thinking)
        except Exception as exc:  # noqa: BLE001
            key = type(exc).__name__
            if key not in _warned_fallback:
                _warned_fallback.add(key)
                warnings.warn(f"chat template unavailable ({exc}); falling back to ChatML")
    return ChatFormat.chatml(layout.thinking)


def middle_truncate(ids: list[int], max_tokens: int | None) -> tuple[list[int], int]:
    """Keep the first and last halves (convention of LongBench / MemAgent harnesses)."""
    if not max_tokens or len(ids) <= max_tokens:
        return ids, 0
    h = max_tokens // 2
    return ids[:h] + ids[len(ids) - (max_tokens - h):], len(ids) - max_tokens


def encode_prompt(tok: Tokenizer, layout: Layout, example: Example,
                  max_context_tokens: int | None = None) -> EncodedPrompt:
    chat = resolve_chat(tok, layout)
    seg = layout.segments(example.question, chat)
    C: list[int] = []
    spans = []
    truncated = 0
    raw = example.meta.get("raw_context") if layout.raw_context else None
    if layout.closed_book:
        pass
    elif raw is not None:
        C, truncated = middle_truncate(tok.encode(raw), max_context_tokens)
    else:
        for i, c in enumerate(example.chunks):
            piece = c.render() + ("\n" if i + 1 < len(example.chunks) else "")
            ids = tok.encode(piece)
            spans.append((c.cid, len(C), len(C) + len(ids)))
            C.extend(ids)
        if max_context_tokens and len(C) > max_context_tokens:
            C, truncated = middle_truncate(C, max_context_tokens)
            spans = []
    return EncodedPrompt(A=tok.encode(seg["A"]), Q=tok.encode(seg["Q"]), C=C, Qp=tok.encode(seg["Qp"]),
                         Tp=tok.encode(seg["Tp"]), chunk_spans=spans, truncated=truncated)


def sealed_layout(teacher: bool = False, oracle: bool = False, thinking: bool | None = False) -> Layout:
    """``teacher=True`` adds the format demonstration (teacher traces and zero-shot rows G1/G2)."""
    instr = SEALED_INSTRUCTION + (DEMONSTRATION if teacher else "") + (ORACLE_TEACHER_NOTE if oracle else "")
    return Layout(instruction=instr, thinking=thinking)


def cot_layout(sandwich: bool = True, thinking: bool | None = False) -> Layout:
    """``thinking=True`` opens the assistant turn in thinking mode (Qwen3.5 / B0-3.5, PARSER setting)."""
    return Layout(instruction=COT_INSTRUCTION, sandwich=sandwich, thinking=thinking)


def closed_book_layout() -> Layout:
    return Layout(instruction=CLOSED_BOOK_INSTRUCTION, closed_book=True)


def author_layout(template: str, thinking: bool | None = False) -> Layout:
    """Author prompt of a cited paper (external benchmarks); context is the raw file context."""
    return Layout(instruction="", template=template, thinking=thinking, raw_context=True)


def layout_to_dict(layout: Layout) -> dict:
    d = dict(layout.__dict__)
    d["chat"] = None if layout.chat is None else dict(layout.chat.__dict__)
    return d


def layout_from_dict(d: dict) -> Layout:
    d = dict(d)
    chat = d.pop("chat", None)
    return Layout(chat=ChatFormat(**chat) if chat else None, **d)
