"""End-to-end dataset construction (Mục 4, bảng các tập).

| set                 | |C|                 | size / role |
|---------------------|---------------------|-------------|
| train               | 16K–24K             | 7,000 (trace source 3,000 + ReST-EM) |
| validation          | 16K–24K             | 1,500 (early stopping) |
| reserve             | 16K–24K             | 3,000 |
| dev                 | 8K, 32K, 64K, 128K  | 1,000 (500 at 8K and 32K) |
| test, hard noise    | 8K, 32K, 64K, 128K  | 1,000 shared over the four lengths (128K: up to 1,500/2,000) |
| test, easy noise    | 32K, 128K           | 1,000 at 32K, 500 at 128K (subset of the shared test) |
| counterfactual test | 64K                 | 500, fictional versions of test questions |

Train / validation / reserve come from the official *train* splits; dev and test from
the official *dev* splits (the official test sets have no public answers).

Closed-book filter (S0). ``train_candidates`` draws a deterministic, source-balanced sample of
the official train questions; ``sealedread closed-book --train ...`` runs the base model on
exactly these questions *without C*, and ``prepare-data --closed-book`` then
- excludes the questions the base model already answers from train (except the no-context
  type, which is built from them) and from validation / reserve;
- only uses questions that were actually tested.
One ``prepare-data`` run is enough (the candidate sample does not depend on the built contexts).

Source balance. ``data.sources`` lists the datasets used; with ``data.dataset_balance = "equal"``
every split is drawn round-robin over the sources (2Wiki alone would otherwise be ≈ 60% of
the train pool); ``"natural"`` keeps the pooled distribution.
"""
from __future__ import annotations

import math
import random
import sys
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..config import SealedReadConfig
from ..tokenization import Tokenizer
from ..utils import write_jsonl
from .augment import compose_train_mix, make_counterfactual
from .context_builder import ContextBuilder, DocumentPool, SectionSampler, length_label
from .types import Document, Example, RawExample


@dataclass
class BuiltSplits:
    train: list[Example] = field(default_factory=list)
    val: list[Example] = field(default_factory=list)
    reserve: list[Example] = field(default_factory=list)
    dev: list[Example] = field(default_factory=list)
    test_hard: list[Example] = field(default_factory=list)
    test_easy: list[Example] = field(default_factory=list)
    test_cf: list[Example] = field(default_factory=list)
    test_extra_128k: list[Example] = field(default_factory=list)   # questions 1001–2000 at 128K (sample-size rule)
    info: dict = field(default_factory=dict)

    NAMES = ("train", "val", "reserve", "dev", "test_hard", "test_easy", "test_cf", "test_extra_128k")

    def save(self, out_dir: str | Path) -> dict[str, int]:
        out = Path(out_dir)
        counts = {}
        for name in self.NAMES:
            rows = getattr(self, name)
            if rows:
                counts[name] = write_jsonl(out / f"{name}.jsonl", rows)
        return counts


def _uniform_len(rng: random.Random, lo_hi: tuple[int, ...]) -> int:
    lo, hi = (lo_hi[0], lo_hi[-1])
    return rng.randint(lo, hi)


def select_sources(raws: list[RawExample], sources: tuple[str, ...] | list[str] | None) -> list[RawExample]:
    if not sources:
        return list(raws)
    keep = [r for r in raws if r.dataset in sources]
    present = {r.dataset for r in raws}
    missing = [s for s in sources if s not in present]
    if missing and raws:
        warnings.warn(f"data.sources lists {missing} but no such questions were loaded")
    return keep


def balanced_order(raws: list[RawExample], balance: str, rng: random.Random) -> list[RawExample]:
    """Shuffle; with ``balance == "equal"`` interleave the sources round-robin so that every prefix of
    the list is balanced (a source that runs out simply stops contributing)."""
    if balance not in ("equal", "natural"):
        raise ValueError(f"unknown dataset_balance {balance}")
    if balance == "natural":
        out = list(raws)
        rng.shuffle(out)
        return out
    groups: dict[str, list[RawExample]] = defaultdict(list)
    for r in raws:
        groups[r.dataset].append(r)
    names = sorted(groups)
    for n in names:
        rng.shuffle(groups[n])
    out = []
    i = 0
    while any(i < len(groups[n]) for n in names):
        for n in names:
            if i < len(groups[n]):
                out.append(groups[n][i])
        i += 1
    return out


def train_candidates(raw_train: list[RawExample], cfg: SealedReadConfig, seed: int | None = None) -> list[RawExample]:
    """Deterministic candidate sample for train / val / reserve (the closed-book run uses the same)."""
    seed = cfg.seed if seed is None else seed
    dc = cfg.data
    tr = balanced_order(select_sources(raw_train, dc.sources), dc.dataset_balance, random.Random(f"{seed}|train"))
    n = int(math.ceil((dc.n_train + dc.n_val + dc.n_reserve) * dc.candidate_factor))
    return tr[:n]


def eval_order(raw_dev: list[RawExample], cfg: SealedReadConfig, seed: int | None = None) -> list[RawExample]:
    seed = cfg.seed if seed is None else seed
    return balanced_order(select_sources(raw_dev, cfg.data.sources), cfg.data.dataset_balance,
                          random.Random(f"{seed}|dev"))


class _BuildLog:
    """Prints how far each split is (a full prepare-data run takes hours on one core)."""

    def __init__(self, every: float = 60.0) -> None:
        self.every = every
        self.t0 = self.last = time.monotonic()
        self.split, self.total, self.n = "", 0, 0

    def _print(self, msg: str) -> None:
        print(f"prepare-data: {msg} ({(time.monotonic() - self.t0) / 60:.1f} phút)", file=sys.stderr, flush=True)

    def start(self, split: str, total: int) -> None:
        self.split, self.total, self.n = split, total, 0
        self._print(f"dựng {split}: {total} ví dụ")

    def step(self) -> None:
        self.n += 1
        if time.monotonic() - self.last >= self.every:
            self.last = time.monotonic()
            self._print(f"{self.split} {self.n}/{self.total}")


class _Logged:
    """A ContextBuilder that counts the examples it builds."""

    def __init__(self, builder, log: _BuildLog) -> None:
        self.builder, self.log = builder, log

    def build(self, *a, **kw):
        self.log.step()
        return self.builder.build(*a, **kw)


def build_splits(cfg: SealedReadConfig, tokenizer: Tokenizer, raw_train: list[RawExample],
                 raw_dev: list[RawExample], closed_book_correct: dict[str, bool] | None = None,
                 paraphraser: Callable[[str], str] | None = None, seed: int | None = None,
                 extra_main: int | None = None, paraphrases: dict[str, str] | None = None,
                 pad_docs: list[Document] | None = None) -> BuiltSplits:
    seed = cfg.seed if seed is None else seed
    rng = random.Random(seed)
    dc = cfg.data
    ctx = cfg.context

    log = _BuildLog()
    log.start("kho tài liệu", len(raw_train) + len(raw_dev))
    # --- pools: train contexts only from train documents; dev/test from train + dev
    train_pool = DocumentPool.from_raw(raw_train, pools=("train",), max_docs=ctx.pool_max_docs, seed=seed)
    eval_pool = DocumentPool.from_raw(raw_train + raw_dev, max_docs=ctx.pool_max_docs, seed=seed)
    gold_sections = [d.section for r in raw_train for d in r.docs if d.title in r.supporting]
    sections = SectionSampler(gold_sections)
    kw = dict(max_chunk_tokens=cfg.chunk.max_tokens, min_chunk_tokens=cfg.chunk.min_tokens,
              n_bm25=ctx.n_bm25_distractors, section_sampler=sections, id_range=(cfg.chunk.id_low, cfg.chunk.id_high))
    train_pad = [d for d in pad_docs if d.pool == "train"] if pad_docs is not None else None
    train_builder = _Logged(ContextBuilder(tokenizer, train_pool, pad_docs=train_pad, **kw), log)
    eval_builder = _Logged(ContextBuilder(tokenizer, eval_pool, pad_docs=pad_docs, **kw), log)

    out = BuiltSplits()
    # --- train / val / reserve from official train (closed-book tested candidates only)
    cands = train_candidates(raw_train, cfg, seed)
    cb = closed_book_correct
    if cb is not None:
        tested = [r for r in cands if r.qid in cb]
        if len(tested) < len(cands):
            warnings.warn(f"closed-book results cover {len(tested)}/{len(cands)} train candidates; "
                          f"untested questions are not used (re-run `closed-book --train ...`)")
    else:
        warnings.warn("no closed-book results: questions the base model already knows are not excluded "
                      "and the no-context type is empty (run `closed-book --train ...` at S0)")
        tested = list(cands)
    cbd = cb or {}
    unknown = [r for r in tested if not cbd.get(r.qid, False)]
    n_val, n_res = dc.n_val, dc.n_reserve
    val_raw = unknown[:n_val]
    res_raw = unknown[n_val:n_val + n_res]
    held = {r.qid for r in val_raw + res_raw}
    train_cands = [r for r in tested if r.qid not in held]
    train_raw = compose_train_mix(train_cands, dc.n_train, dc.train_type_mix, rng, cb, paraphraser,
                                  paraphrases=paraphrases)
    out.info = {"train_candidates": len(cands), "tested_closed_book": len(tested),
                "known_closed_book": sum(1 for r in tested if cbd.get(r.qid, False)),
                "train_types": _count(r.qtype for r in train_raw),
                "train_sources": _count(r.dataset for r in train_raw)}
    log.start("train", len(train_raw))
    for raw in train_raw:
        out.train.append(train_builder.build(raw, _uniform_len(rng, ctx.train_lengths), "hard", rng))
    log.start("val", len(val_raw))
    for raw in val_raw:
        out.val.append(train_builder.build(raw, _uniform_len(rng, ctx.train_lengths), "hard", rng))
    log.start("reserve", len(res_raw))
    for raw in res_raw:
        out.reserve.append(train_builder.build(raw, _uniform_len(rng, ctx.train_lengths), "hard", rng))

    # --- dev / test from official dev
    dv = eval_order(raw_dev, cfg, seed)
    n_dev, n_test, n_cf = dc.n_dev, dc.n_test_hard, dc.n_counterfactual
    dev_raw = dv[:n_dev]
    test_raw = dv[n_dev:n_dev + n_test]
    rest = dv[n_dev + n_test:]

    lengths = ctx.eval_lengths
    half = n_dev // 2
    log.start("dev", sum(1 for i in range(len(dev_raw)) for L in lengths
                         if not (L in ctx.dev_half_lengths and i >= half)))
    for i, raw in enumerate(dev_raw):
        for L in lengths:
            if L in ctx.dev_half_lengths and i >= half:
                continue  # 500 of 1,000 at 8K and 32K
            out.dev.append(eval_builder.build(raw, L, "hard", rng, qid_suffix=f"{length_label(L)}-hard"))
    log.start("test_hard", len(test_raw) * len(lengths))
    for raw in test_raw:
        for L in lengths:
            out.test_hard.append(eval_builder.build(raw, L, "hard", rng, qid_suffix=f"{length_label(L)}-hard"))
    # easy noise: 1,000 at the first length, 500 at the second (one value = only the first)
    easy = list(dict.fromkeys(ctx.easy_lengths))
    n_easy = len(test_raw[: dc.n_test_easy])
    log.start("test_easy", n_easy + (min(n_easy, dc.n_test_easy // 2) if len(easy) > 1 else 0))
    for i, raw in enumerate(test_raw[: dc.n_test_easy]):
        out.test_easy.append(eval_builder.build(raw, easy[0], "easy", rng, qid_suffix=f"{length_label(easy[0])}-easy"))
        if len(easy) > 1 and i < dc.n_test_easy // 2:
            out.test_easy.append(eval_builder.build(raw, easy[1], "easy", rng,
                                                    qid_suffix=f"{length_label(easy[1])}-easy"))
    # counterfactual test: fictional versions of test questions (cluster = the original question)
    log.start("test_cf", n_cf)
    for raw in test_raw:
        if len(out.test_cf) >= n_cf:
            break
        cf = make_counterfactual(raw, rng)
        if cf is None:
            continue
        ex = eval_builder.build(cf, ctx.cf_length, "hard", rng, qid_suffix=f"{length_label(ctx.cf_length)}-hard")
        ex.cluster_id = raw.qid
        out.test_cf.append(ex)
    if len(out.test_cf) < n_cf:
        warnings.warn(f"only {len(out.test_cf)} test questions could be made counterfactual (wanted {n_cf})")
    n_extra = dc.n_test_extra_main if extra_main is None else extra_main
    log.start("test_extra_128k", len(rest[:n_extra]))
    for raw in rest[:n_extra]:
        out.test_extra_128k.append(eval_builder.build(raw, ctx.main_length, "hard", rng,
                                                      qid_suffix=f"{length_label(ctx.main_length)}-hard"))
    log._print("xong")
    return out


def _count(xs) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for x in xs:
        out[x] += 1
    return dict(out)
