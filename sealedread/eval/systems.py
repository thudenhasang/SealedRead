"""Systems (Mục 6.2) and how each is run.

Main backbone Qwen3-4B-Instruct-2507:
  SR    SealedRead — two streams, T = 0
  B0    base model — full attention, zero-shot, reason step by step then answer (prompt space includes
        the question-after-C layout and the sandwich layout; chosen on dev with the same number of trials)
  B1    conventional training — full attention on [A][Q][C][Q'][T']; teacher CoT with [[S_k]] citations;
        same SFT, ReST-EM, seed rule
  NM    no mask — same protocol and traces; reasoning sees C (RecaLLM-style), same backbone
  B3    retriever + sealed reasoning — bge-large + bge-reranker pick top-K per round with query
        Q + Look-up line; reasoning is the SealedRead checkpoint of the same seed; same K, R_max
  PC    ProxyCoT-RL public checkpoint (RL on HotpotQA from Qwen3-4B-Instruct-2507), author prompt
  LC    long-context RL control checkpoint of the ProxyCoT authors
Hybrid backbone Qwen3.5-4B:
  SR-3.5  SFT + one ReST-EM round, 1 seed, HotpotQA traces
  B0-3.5  thinking on, T = 0 (PARSER setting); also the calibration row (Q3)
  Q1-oracle  Qwen3.5-4B answers from the gold chunks only (oracle ceiling, gate Q1)
Analysis rows: SR-full (full frame), SR-oracle, NM-oracle, B3-BM25, NM-BM25, NM-R.
Ablations: SR-Rmax1, SR-lastreason (<locate> sees only the last <reason>), SR-greedy (greedy ID decoding).
S0 gates (zero-shot base model, format demonstration in the instruction):
  G1-b / G1-b' / G1-d   oracle pasting, <locate> forced until all gold chunks are pasted
  G2-full / G2-greedy   <locate> forced in round 1 (R_max = 1): Recall@3 of the model's own IDs
  G2-bm25 / G2-dense    Recall@3 of the retrievers in round 1 (query = Q; no LM)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from ..config import SealedReadConfig
from ..data.types import GOLD, Example
from ..engine.backend import Backend
from ..engine.runner import run_cot, run_sealedread
from ..engine.selectors import BM25Selector, ModelSelector, OracleSelector, SelectionState, Selector
from ..protocol.prompts import Layout, cot_layout, sealed_layout
from ..protocol.transcript import Transcript
from ..utils import write_jsonl
from .metrics import ranking_recall_at_k, score_example


@dataclass(frozen=True)
class SystemSpec:
    name: str
    kind: str                 # "protocol" | "cot" | "selector" (retriever only, no LM)
    mode: str = "sealed"      # protocol: sealed | nm
    frame: str = "compact"
    selector: str = "model"   # model | bm25 | dense | oracle
    weights: str = "sr"       # which checkpoint: base | sr | nm | b1 | pc | lc | sr35 | base35
    tier: int = 1
    note: str = ""
    zero_shot: bool = False   # base model: instruction with the format demonstration
    engine: tuple = ()        # engine overrides, e.g. (("R_max", 1),)
    context: str = "full"     # cot: full | gold (only gold chunks) | none
    thinking: bool = False    # cot: open the assistant turn in thinking mode

    @property
    def needs_hf(self) -> bool:
        return self.frame == "full"


SYSTEMS: dict[str, SystemSpec] = {s.name: s for s in [
    SystemSpec("SR", "protocol", weights="sr", note="main system"),
    SystemSpec("B0", "cot", weights="base", note="RQ1"),
    SystemSpec("B1", "cot", weights="b1", note="RQ1"),
    SystemSpec("NM", "protocol", mode="nm", weights="nm", note="RQ2"),
    SystemSpec("B3", "protocol", selector="dense", weights="sr", note="RQ3"),
    SystemSpec("PC", "cot", weights="pc", tier=2, note="ProxyCoT-RL"),
    SystemSpec("LC", "cot", weights="lc", tier=2, note="long-context RL control"),
    SystemSpec("SR-full", "protocol", frame="full", weights="sr", note="mask vs position"),
    SystemSpec("SR-oracle", "protocol", selector="oracle", weights="sr", note="RQ2(a), locate headroom"),
    SystemSpec("NM-oracle", "protocol", mode="nm", selector="oracle", weights="nm", note="RQ2(a)"),
    SystemSpec("B3-BM25", "protocol", selector="bm25", weights="sr", note="selector swap"),
    SystemSpec("NM-BM25", "protocol", mode="nm", selector="bm25", weights="nm", note="selector swap"),
    SystemSpec("NM-R", "protocol", mode="nm", selector="dense", weights="nm", note="selector swap"),
    # ablations (S5a)
    SystemSpec("SR-Rmax1", "protocol", weights="sr", engine=(("R_max", 1),), note="ablation R_max = 1"),
    SystemSpec("SR-lastreason", "protocol", weights="sr", engine=(("locate_view", "last_reason"),),
               note="ablation: <locate> sees only the last <reason>"),
    SystemSpec("SR-greedy", "protocol", weights="sr", engine=(("id_decoding", "greedy"),),
               note="ablation: greedy ID decoding"),
    # hybrid backbone
    SystemSpec("SR-3.5", "protocol", weights="sr35", note="hybrid backbone"),
    SystemSpec("B0-3.5", "cot", weights="base35", thinking=True, note="hybrid backbone, thinking on (Q3)"),
    SystemSpec("Q1-oracle", "cot", weights="base35", thinking=True, context="gold",
               note="gate Q1: answer from the gold chunks only"),
    # zero-shot rows of gate G1 (base model, oracle pasting until all of G is pasted)
    SystemSpec("G1-b", "protocol", selector="oracle", weights="base", zero_shot=True,
               engine=(("force_locate", "until_exhausted"),), note="sealed, compact frame"),
    SystemSpec("G1-b'", "protocol", frame="full", selector="oracle", weights="base", zero_shot=True,
               engine=(("force_locate", "until_exhausted"),), note="sealed, full frame"),
    SystemSpec("G1-d", "protocol", mode="nm", selector="oracle", weights="base", zero_shot=True,
               engine=(("force_locate", "until_exhausted"),), note="no mask"),
    # gate G2 (zero-shot <locate> Recall@3 in round 1)
    SystemSpec("G2-full", "protocol", weights="base", zero_shot=True,
               engine=(("force_locate", "first"), ("R_max", 1), ("id_decoding", "full")),
               note="zero-shot locate, full ID scoring"),
    SystemSpec("G2-greedy", "protocol", weights="base", zero_shot=True,
               engine=(("force_locate", "first"), ("R_max", 1), ("id_decoding", "greedy")),
               note="zero-shot locate, greedy ID decoding"),
    SystemSpec("G2-bm25", "selector", selector="bm25", weights="none", note="BM25 Recall@3, round 1"),
    SystemSpec("G2-dense", "selector", selector="dense", weights="none", note="dense + reranker Recall@3, round 1"),
    # gate Q2 (record only): zero-shot locate recall on Qwen3.5
    SystemSpec("Q2-full", "protocol", weights="base35", zero_shot=True,
               engine=(("force_locate", "first"), ("R_max", 1), ("id_decoding", "full")),
               note="zero-shot locate on Qwen3.5 (record only)"),
]}


def make_selector(name: str, cfg: SealedReadConfig) -> Selector:
    if name == "model":
        return ModelSelector()
    if name == "bm25":
        return BM25Selector()
    if name == "oracle":
        return OracleSelector()
    if name == "dense":
        from ..engine.selectors import DenseRerankSelector
        from ..retrieval.dense import DenseRetriever, Reranker

        return DenseRerankSelector(DenseRetriever(cfg.model.dense_retriever), Reranker(cfg.model.reranker))
    raise KeyError(name)


def gold_only_example(ex: Example) -> Example:
    """The same question with only its gold chunks in C (oracle ceiling, gate Q1)."""
    ex2 = copy.copy(ex)
    ex2.chunks = [c for c in ex.chunks if c.kind == GOLD]
    ex2.meta = {k: v for k, v in ex.meta.items() if k != "raw_context"}
    if not ex2.chunks:
        raise ValueError(f"{ex.qid}: no gold chunks (label the file with `build-external --label-gold`)")
    return ex2


def engine_for(spec: SystemSpec, cfg: SealedReadConfig, temperature: float, overrides: dict | None = None):
    ecfg = replace(cfg.engine, mode=spec.mode, frame=spec.frame, temperature=temperature, noise_injection_prob=0.0)
    ecfg = replace(ecfg, **dict(spec.engine))
    if overrides:
        ecfg = replace(ecfg, **overrides)
    return ecfg


def run_system(spec: SystemSpec, examples: list[Example], backend: Backend | None, cfg: SealedReadConfig,
               seed: int = 1, samples: int = 1, temperature: float | None = None, layout: Layout | None = None,
               max_new_tokens: int = 8192, max_concurrent: int = 1, selector: Selector | None = None,
               on_done: Callable[[Transcript], None] | None = None, top_p: float = 1.0,
               max_context_tokens: int | None = None, engine_overrides: dict | None = None) -> list[Transcript]:
    T = cfg.eval.temperature if temperature is None else temperature
    if spec.kind == "selector":
        raise ValueError(f"{spec.name} has no transcripts: use selector_records()")
    if spec.kind == "protocol":
        ecfg = engine_for(spec, cfg, T, engine_overrides)
        sel = selector or make_selector(spec.selector, cfg)
        lay = layout or sealed_layout(teacher=spec.zero_shot)
        return run_sealedread(examples, backend, ecfg, selector=sel, layout=lay, seed=seed,
                              system=spec.name, samples_per_question=samples, max_concurrent=max_concurrent,
                              on_done=on_done)
    lay = layout or cot_layout(thinking=spec.thinking)
    exs = [gold_only_example(e) for e in examples] if spec.context == "gold" else examples
    return run_cot(exs, backend, lay, max_new_tokens=max_new_tokens, temperature=T, seed=seed,
                   system=spec.name, samples_per_question=samples, max_concurrent=max_concurrent, on_done=on_done,
                   top_p=top_p, include_context=spec.context != "none", max_context_tokens=max_context_tokens)


def selector_records(spec: SystemSpec, examples: list[Example], cfg: SealedReadConfig, tag: str = "",
                     seed: int = 1, selector: Selector | None = None) -> list[dict]:
    """Round-1 Recall@3 of a retriever (query = Q), one record per question (gate G2)."""
    sel = selector or make_selector(spec.selector, cfg)
    recs = []
    for ex in examples:
        if not ex.gold_ids:
            continue
        ranking = sel.ranking(SelectionState(example=ex, pasted=set()))
        r3 = ranking_recall_at_k(ex.gold_ids, ranking, 3)
        recs.append({"qid": ex.qid, "cluster": ex.cluster_id, "system": spec.name, "length": ex.target_length,
                     "noise": ex.noise_level, "dataset": ex.dataset, "set": tag, "seed": seed, "sample": 0,
                     "recall3_r1": r3, "recall3": r3, "em": None})
    return recs


def output_stem(name: str, tag: str, seed: int) -> str:
    """``{system}.{set}.seed{seed}`` — one file per (system, data set, seed): nothing is overwritten."""
    safe = name.replace("'", "p").replace("/", "_")
    return f"{safe}.{tag}.seed{seed}" if tag else f"{safe}.seed{seed}"


def evaluate(spec: SystemSpec, examples: list[Example], transcripts: list[Transcript], out_dir: str | Path | None = None,
             answer_metric: str = "em", judge=None, seed: int = 1, tag: str = "") -> list[dict]:
    """Score transcripts (several samples per question are averaged by the report)."""
    by_qid = {e.qid: e for e in examples}
    stem = output_stem(spec.name, tag, seed)
    if out_dir is not None:   # transcripts first: they survive a failure of the judge
        write_jsonl(Path(out_dir) / f"{stem}.transcripts.jsonl", transcripts)
    grades: list[float] | None = None
    if judge is not None:   # one HTTP call per answer: grade in parallel (the judge server batches them)
        from concurrent.futures import ThreadPoolExecutor

        def _grade(tr):
            ex = by_qid[tr.qid]
            return float(judge.grade(ex.question, golds_for_judge(ex), tr.answer))

        with ThreadPoolExecutor(max_workers=getattr(judge, "workers", 16)) as pool:
            grades = list(pool.map(_grade, transcripts))
    recs = []
    for i, tr in enumerate(transcripts):
        ex = by_qid[tr.qid]
        r = score_example(ex, tr, answer_metric=answer_metric)
        r["system"] = spec.name
        r["seed"] = seed
        r["sample"] = tr.stats.get("sample", 0)
        r["set"] = tag
        if grades is not None:
            r["judge"] = grades[i]
        recs.append(r)
    if out_dir is not None:
        write_jsonl(Path(out_dir) / f"{stem}.scores.jsonl", recs)
    return recs


def golds_for_judge(ex: Example) -> str:
    return " | ".join([ex.answer, *ex.aliases])


def b0_prompt_search(dev: list[Example], backend: Backend, cfg: SealedReadConfig, n_trials: int,
                     metric: str = "em", max_new_tokens: int = 8192, max_concurrent: int = 1,
                     thinking: bool = False) -> tuple[Layout, list[dict]]:
    """Tune B0's prompt on dev with the same number of trials as SealedRead (rule 3 of Mục 6.4).

    Same decoding budget (``max_new_tokens``) as the evaluation, so the chosen prompt is not picked
    under a different truncation regime.
    """
    from .metrics import score_example as _score

    candidates = [cot_layout(sandwich=True, thinking=thinking), cot_layout(sandwich=False, thinking=thinking)]
    variants = []
    for base in candidates:
        variants.append(base)
        variants.append(replace(base, instruction=base.instruction + " Read the whole context carefully before answering."))
        variants.append(replace(base, instruction=base.instruction + " Be concise in the final answer."))
    variants = variants[:max(1, n_trials)]
    results = []
    best, best_score = variants[0], -1.0
    for i, lay in enumerate(variants):
        trs = run_cot(dev, backend, lay, temperature=0.0, system=f"B0-trial{i}", max_new_tokens=max_new_tokens,
                      max_concurrent=max_concurrent)
        by = {e.qid: e for e in dev}
        recs = [_score(by[t.qid], t) for t in trs]
        sc = sum(r[metric] for r in recs) / max(1, len(recs))
        results.append({"trial": i, "sandwich": lay.sandwich, "instruction": lay.instruction, metric: sc})
        if sc > best_score:
            best, best_score = lay, sc
    return best, results
