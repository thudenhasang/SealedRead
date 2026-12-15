"""Tokenizer adapter.

The engine only needs ``encode`` (without special tokens), ``decode`` and an
EOS id. ``HFTokenizer`` wraps a Hugging Face tokenizer (e.g. Qwen, whose
tokenizer splits numbers into single digits so an ID ``S_2305`` costs 4 digit
tokens). ``CharTokenizer`` is a tiny deterministic tokenizer used by the unit
tests and the CPU smoke pipeline.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Protocol, Sequence


class Tokenizer(Protocol):
    eos_token_id: int
    vocab_size: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...


class HFTokenizer:
    """Adapter over ``transformers.PreTrainedTokenizerBase``."""

    def __init__(self, tok) -> None:
        self.tok = tok
        self.eos_token_id = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
        self.vocab_size = len(tok)
        self._cached_encode = lru_cache(maxsize=200_000)(self._encode)

    @classmethod
    def from_pretrained(cls, name: str, **kw) -> "HFTokenizer":
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(name, **kw))

    def _encode(self, text: str) -> tuple[int, ...]:
        return tuple(self.tok.encode(text, add_special_tokens=False))

    def encode(self, text: str) -> list[int]:
        return list(self._cached_encode(text))

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def count(self, text: str) -> int:
        return len(self._cached_encode(text))

    @property
    def fingerprint(self) -> str:
        fp = getattr(self, "_fp", None)
        if fp is None:
            fp = self._fp = probe_fingerprint(self)
        return fp

    @property
    def stop_token_ids(self) -> set[int]:
        """EOS plus end-of-turn tokens of common chat templates that exist in this vocabulary."""
        out = {self.eos_token_id} if self.eos_token_id is not None else set()
        vocab = self.tok.get_vocab()
        for s in END_MARKERS:
            if s in vocab:
                out.add(vocab[s])
        return out

    def chat_format(self, thinking: bool | None = False):
        """Chat format derived from the tokenizer's own chat template (cached per thinking flag)."""
        cache = self.__dict__.setdefault("_chat_cache", {})
        if thinking not in cache:
            from .protocol.prompts import derive_chat_format

            cache[thinking] = derive_chat_format(self.tok, thinking)
        return cache[thinking]


class CharTokenizer:
    """Character-level tokenizer with a few multi-char special tokens.

    Special tokens (ChatML markers) are matched greedily, everything else is one
    token per character (unknown characters map to ``<unk>``). Digits are single
    tokens, mirroring the Qwen behaviour the ID decoder relies on.
    """

    SPECIALS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<unk>")

    def __init__(self, extra_chars: str = "") -> None:
        chars = [chr(i) for i in range(32, 127)] + ["\n", "\t"] + list(extra_chars)
        chars += list("àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ")
        chars += list("ÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴĐ–—’“”…")
        seen: dict[str, int] = {}
        for s in self.SPECIALS:
            seen[s] = len(seen)
        for c in chars:
            if c not in seen:
                seen[c] = len(seen)
        self.stoi = seen
        self.itos = {i: s for s, i in seen.items()}
        self.vocab_size = len(seen)
        self.eos_token_id = self.stoi["<|endoftext|>"]
        self.unk_id = self.stoi["<unk>"]

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i] == "<":
                matched = False
                for s in self.SPECIALS:
                    if text.startswith(s, i):
                        out.append(self.stoi[s])
                        i += len(s)
                        matched = True
                        break
                if matched:
                    continue
            out.append(self.stoi.get(text[i], self.unk_id))
            i += 1
        return out

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.itos.get(int(i), "") for i in ids)

    def count(self, text: str) -> int:
        return len(self.encode(text))

    fingerprint = "char-v1"

    @property
    def stop_token_ids(self) -> set[int]:
        return {self.eos_token_id, self.stoi["<|im_end|>"]}


# end-of-turn markers of common chat templates (generation is cut at the first one)
END_MARKERS = ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<|eot_id|>", "<|end|>", "</s>")

_PROBE = ("Question (repeated): Who directed [[S_2305]] and [[S_871]]?\n<reason>Mara Elling (born 1961 in Porto) "
          "– “quoted” Đà Nẵng, naïve café; 0123456789.</reason>\n<locate> [[S_5126]]</locate> Look up: x")


def probe_fingerprint(tok) -> str:
    """Identity of a tokenizer: vocab size + hash of the encoding of a fixed probe string.

    Two models that share a tokenizer (e.g. Qwen3-4B and a larger Qwen3) get the same
    fingerprint, so token IDs recorded with one are valid for the other; a different
    tokenizer (e.g. a teacher from another family) gets a different one.
    """
    try:
        ids = tok.encode(_PROBE)
    except Exception:  # noqa: BLE001 - counting-only tokenizers
        return type(tok).__name__
    h = hashlib.md5(",".join(map(str, ids)).encode()).hexdigest()[:16]
    return f"{type(tok).__name__}:{getattr(tok, 'vocab_size', 0)}:{h}"


def tokenizer_fingerprint(tok) -> str:
    fp = getattr(tok, "fingerprint", None)
    return fp if isinstance(fp, str) and fp else probe_fingerprint(tok)


def stop_token_ids(tok) -> set[int]:
    ids = getattr(tok, "stop_token_ids", None)
    if ids:
        return set(ids)
    eos = getattr(tok, "eos_token_id", None)
    return {eos} if eos is not None else set()


def count_tokens(tokenizer: Tokenizer, text: str) -> int:
    fn = getattr(tokenizer, "count", None)
    if fn is not None:
        return fn(text)
    return len(tokenizer.encode(text))


class WhitespaceCounter:
    """Cheap token *counter* (≈ 1.3 tokens / word) for data building without a tokenizer."""

    eos_token_id = 0
    vocab_size = 0
    fingerprint = "words"

    def count(self, text: str) -> int:
        return int(round(len(text.split()) * 1.3)) + 1

    def encode(self, text: str) -> list[int]:  # pragma: no cover - counting only
        return [0] * self.count(text)

    def decode(self, ids: Sequence[int]) -> str:  # pragma: no cover
        raise NotImplementedError
