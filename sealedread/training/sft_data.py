"""Turn traces into training sequences (Mục 3.6 "Huấn luyện").

Each SealedRead trace yields two sequences that match inference token-for-token:
- F (loss on ID tokens and </locate>),
- R (loss on reasoning-phase tokens).
F has a few dozen target tokens while R has hundreds, so the loss is averaged per stream
before summing:  L = ℓ̄_F + ℓ̄_R.
NM uses a single causal sequence with the same per-type normalisation (mean over ID tokens
+ mean over reasoning tokens). B1 uses the original CoT trace on full attention.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..data.types import Example
from ..protocol.prompts import Layout, cot_layout, encode_prompt, resolve_chat, sealed_layout
from ..protocol.render import ID, NONE, REASON, RenderedSequence, StreamRenderer
from ..protocol.transcript import Transcript
from ..tokenization import Tokenizer


@dataclass
class TrainItem:
    qid: str
    system: str
    sequences: list[RenderedSequence] = field(default_factory=list)

    @property
    def n_tokens(self) -> int:
        return sum(len(s) for s in self.sequences)

    def n_targets(self) -> dict[int, int]:
        return {k: sum(s.n(k) for s in self.sequences) for k in (ID, REASON)}


def build_sealed_item(ex: Example, tr: Transcript, tok: Tokenizer, layout: Layout | None = None,
                      frame: str = "compact") -> TrainItem:
    layout = layout or sealed_layout()
    prompt = encode_prompt(tok, layout, ex)
    rd = StreamRenderer(tok)
    seqs = []
    if tr.rounds > 0:
        seqs.append(rd.render(prompt, tr, ex, "F"))
    seqs.append(rd.render(prompt, tr, ex, "R", frame=frame))
    return TrainItem(qid=ex.qid, system="SR", sequences=seqs)


def build_nm_item(ex: Example, tr: Transcript, tok: Tokenizer, layout: Layout | None = None) -> TrainItem:
    layout = layout or sealed_layout()
    prompt = encode_prompt(tok, layout, ex)
    seq = StreamRenderer(tok).render(prompt, tr, ex, "NM")
    return TrainItem(qid=ex.qid, system="NM", sequences=[seq])


def build_cot_item(ex: Example, cot_text: str, tok: Tokenizer, layout: Layout | None = None,
                   eos: str | None = None) -> TrainItem:
    """``eos`` defaults to the end-of-turn marker of the tokenizer's chat template."""
    layout = layout or cot_layout()
    prompt = encode_prompt(tok, layout, ex)
    if eos is None:
        eos = resolve_chat(tok, layout).turn_end
    ids = list(prompt.F_prefix)
    labels = [NONE] * len(ids)
    tgt = tok.encode(cot_text.rstrip() + eos)
    ids += tgt
    labels += [REASON] * len(tgt)
    return TrainItem(qid=ex.qid, system="B1", sequences=[RenderedSequence(ids, labels, list(range(len(ids))))])


def build_items(system: str, pairs: list[tuple[Example, Transcript | str]], tok: Tokenizer) -> list[TrainItem]:
    system = system.upper()
    out = []
    for ex, tr in pairs:
        if system == "SR":
            out.append(build_sealed_item(ex, tr, tok))
        elif system == "NM":
            out.append(build_nm_item(ex, tr, tok))
        elif system == "B1":
            out.append(build_cot_item(ex, tr if isinstance(tr, str) else tr.reasoning_text(), tok))
        else:
            raise KeyError(system)
    return out
