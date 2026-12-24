"""Teacher traces (Mục 5).

Protocol traces (SealedRead, NM): a ≈27B teacher (FP8, thinking off) runs *exactly* the two
streams of Mục 3.3 at T = 0.7 with noise injection (p = 0.3). Filter: valid protocol; EM
correct; Rec = |G ∩ S| / |G| ≥ 0.5 (comparison and yes/no require Rec = 1 because guessing is
already right 50% of the time); no-context questions: correct and no <locate>. At most 4
samples per question; stop at 3,000 train + 300 validation traces.

Teacher gate: pilot on 200 train questions; if ≥ 30% of questions get a passing trace within
4 samples the teacher locates by itself. Otherwise *oracle locate*: the engine pastes the gold
chunks of each step (noise still injected) and the teacher only writes <reason> and <answer>.

Original CoT traces (B1): the same teacher on full attention over [A][Q][C][Q'][T'], told to
reason step by step and cite [[S_k]] for each fact used. Filter: EM correct and
Rec_cite = |G ∩ S_cite| / |G| ≥ 0.5 (same exceptions). Same questions, same max samples and the
same 30% gate; if B1's gate fails, protocol traces are converted to CoT (concatenate the
<reason> blocks, drop the Look-up lines) and this is flagged in every table.
"""
from __future__ import annotations

import inspect
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable

from ..config import EngineConfig, TraceConfig
from ..data.types import QT_NO_CONTEXT, Example
from ..engine.backend import Backend
from ..engine.runner import run_cot, run_sealedread
from ..engine.selectors import ModelSelector, OracleSelector
from ..eval.metrics import exact_match, golds_of, locate_scores, rec_cite
from ..protocol.prompts import cot_layout, sealed_layout
from ..protocol.tags import strip_lookup
from ..protocol.transcript import Transcript


def rec_threshold_for(ex: Example, base: float = 0.5) -> float:
    return 1.0 if ex.requires_full_recall else base


def passes_protocol_filter(ex: Example, tr: Transcript, rec_threshold: float = 0.5) -> tuple[bool, str]:
    if not tr.valid or tr.answer is None:
        return False, "invalid_protocol"
    if not exact_match(tr.answer, golds_of(ex)):
        return False, "wrong_answer"
    if ex.qtype == QT_NO_CONTEXT:
        return (tr.rounds == 0, "ok" if tr.rounds == 0 else "opened_locate_on_no_context")
    if any(e.get("capped") for e in tr.events if e["t"] in ("reason", "answer")):
        return False, "tag_cap_hit"
    rec = locate_scores(ex, tr).R
    if rec < rec_threshold_for(ex, rec_threshold):
        return False, "low_recall"
    return True, "ok"


def passes_cot_filter(ex: Example, tr: Transcript, rec_threshold: float = 0.5) -> tuple[bool, str]:
    if tr.answer is None:
        return False, "no_answer"
    if not exact_match(tr.answer, golds_of(ex)):
        return False, "wrong_answer"
    if ex.qtype == QT_NO_CONTEXT:
        return True, "ok"
    if rec_cite(ex, tr.reasoning_text()) < rec_threshold_for(ex, rec_threshold):
        return False, "low_rec_cite"
    return True, "ok"


def protocol_to_cot(tr: Transcript, answer: str | None = None) -> str:
    """Fallback for B1: concatenate the <reason> blocks, drop Look-up lines, end with 'Answer:'."""
    body = "\n".join(strip_lookup(r) for r in tr.reasons() if strip_lookup(r))
    return f"{body}\nAnswer: {answer if answer is not None else tr.answer}"


@dataclass
class TraceRun:
    kept: list[tuple[Example, Transcript]] = field(default_factory=list)
    attempts: int = 0
    questions_tried: int = 0
    questions_with_trace: int = 0
    reject_reasons: dict[str, int] = field(default_factory=dict)
    mode: str = "teacher_locate"
    tried_qids: list[str] = field(default_factory=list)
    seconds: float = 0.0           # sampling time so far (for the pilot's time estimate)

    @property
    def gate_rate(self) -> float:
        return self.questions_with_trace / self.questions_tried if self.questions_tried else 0.0

    def copy(self, mode: str | None = None) -> "TraceRun":
        return TraceRun(kept=list(self.kept), attempts=self.attempts, questions_tried=self.questions_tried,
                        questions_with_trace=self.questions_with_trace, reject_reasons=dict(self.reject_reasons),
                        mode=mode or self.mode, tried_qids=list(self.tried_qids), seconds=self.seconds)


class TraceStore:
    """Progress of a trace run on disk, saved after every block of questions.

    A run that stops (crash, power cut, Ctrl-C) starts again from the last saved block with the
    same traces, because each sample's randomness only depends on (seed, question, k)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, name: str) -> Path:
        return self.root / f"{name}.json"

    def save(self, name: str, run: TraceRun) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        d = {"mode": run.mode, "attempts": run.attempts, "questions_tried": run.questions_tried,
             "questions_with_trace": run.questions_with_trace, "reject_reasons": run.reject_reasons,
             "tried_qids": run.tried_qids, "seconds": run.seconds, "kept": [tr.to_dict() for _, tr in run.kept]}
        tmp = self._path(name).with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
        os.replace(tmp, self._path(name))           # never leaves a half-written file

    def load(self, name: str, examples: list[Example]) -> TraceRun | None:
        p = self._path(name)
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        exs = {e.qid: e for e in examples}
        kept = [(exs[t.qid], t) for t in map(Transcript.from_dict, d["kept"]) if t.qid in exs]
        return TraceRun(kept=kept, attempts=d["attempts"], questions_tried=d["questions_tried"],
                        questions_with_trace=d["questions_with_trace"], reject_reasons=d["reject_reasons"],
                        mode=d["mode"], tried_qids=d["tried_qids"], seconds=d.get("seconds", 0.0))

    def saver(self, name: str) -> Callable[[TraceRun], None]:
        return lambda run: self.save(name, run)

    def samples(self, name: str) -> "SampleLog":
        return SampleLog(self.root / f"{name}.samples.json")


class SampleLog:
    """Samples of the block in progress, saved as each one finishes.

    One block (64 questions × up to 4 samples) takes 12–18 hours with the 27B teacher on 24 GB cards,
    so saving only at block ends loses up to a block. A sample's randomness only depends on
    (seed, question, k), so a sample saved here is the one a rerun would draw again."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.data: dict[str, dict] = {}

    @staticmethod
    def _key(qid: str, k: int) -> str:
        return f"{k}|{qid}"

    def load(self, qids: set[str]) -> dict[tuple[str, int], Transcript]:
        """Saved samples of these questions (samples of other questions are dropped)."""
        self.data = {}
        if self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.data = {key: t for key, t in d.items() if key.split("|", 1)[1] in qids}
        return {(key.split("|", 1)[1], int(key.split("|", 1)[0])): Transcript.from_dict(t)
                for key, t in self.data.items()}

    def add(self, k: int, tr: Transcript) -> None:
        self.data[self._key(tr.qid, k)] = tr.to_dict()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    def clear(self) -> None:
        self.data = {}
        self.path.unlink(missing_ok=True)


def _resume(store: TraceStore | None, name: str, examples: list[Example], start: TraceRun | None):
    """Saved progress if any, else ``start``; the per-block save callback; the per-sample log."""
    if store is None:
        return start, None, None
    return (store.load(name, examples) or start), store.saver(name), store.samples(name)


def _as_batch(sample_fn):
    """Accept ``fn(ex, k)`` (one question) or ``fn.batch(exs, k[, on_done])`` (many questions at once).

    The returned ``batch(exs, k, on_done)`` calls ``on_done(transcript)`` as each sample finishes."""
    b = getattr(sample_fn, "batch", None)
    if b is None:
        def one_by_one(exs, k, on_done=None):
            out = []
            for ex in exs:
                out.append(sample_fn(ex, k))
                if on_done is not None:
                    on_done(out[-1])
            return out
        return one_by_one
    try:
        takes_on_done = "on_done" in inspect.signature(b).parameters
    except (TypeError, ValueError):
        takes_on_done = False
    if takes_on_done:
        return b

    def no_hook(exs, k, on_done=None):
        out = b(exs, k)
        for tr in out if on_done is not None else ():
            on_done(tr)
        return out
    return no_hook


def _log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + msg, file=sys.stderr, flush=True)


def _generate(examples: Iterable[Example], sample_fn, filter_fn, cfg: TraceConfig, target: int | None,
              mode: str, start: TraceRun | None = None, block: int = 256,
              on_block: Callable[[TraceRun], None] | None = None, samples: SampleLog | None = None,
              log_every: float = 300.0) -> TraceRun:
    """Up to ``max_samples_per_question`` samples per question, in question order, until ``target`` traces.

    Questions are processed in blocks: sample k of every still-failing question of the block is
    drawn in one batch (vLLM batches them), which gives the same traces as one question at a time
    because each sample's randomness only depends on (seed, question, k). ``start`` continues a
    previous run (the pilot's traces are reused, its questions are skipped). ``on_block`` is called
    after every block (used to save progress); ``samples`` keeps each finished sample of the block in
    progress, so a stop mid-block only loses the samples still running. Progress is printed after every
    round and at most every ``log_every`` seconds while a round runs.
    """
    run = start.copy(mode) if start is not None else TraceRun(mode=mode)
    done = set(run.tried_qids)
    batch = _as_batch(sample_fn)
    todo = [ex for ex in examples if ex.qid not in done]
    goal = "" if target is None else f"/{target}"
    i = 0
    n_block = 0
    while i < len(todo) and (target is None or len(run.kept) < target):
        need = None if target is None else target - len(run.kept)
        blk = todo[i:i + (block if need is None else max(1, min(block, need * 2)))]
        i += len(blk)
        n_block += 1
        got: dict[str, Transcript] = {}
        attempts: dict[str, int] = {ex.qid: 0 for ex in blk}
        reasons: dict[str, list[str]] = {ex.qid: [] for ex in blk}
        saved = samples.load({ex.qid for ex in blk}) if samples is not None else {}
        if saved:
            _log(f"[{mode}] khối {n_block}: dùng lại {len(saved)} mẫu đã lưu")
        pending = list(blk)
        t0 = time.monotonic()
        for k in range(cfg.max_samples_per_question):
            if not pending:
                break
            fresh_exs = [ex for ex in pending if (ex.qid, k) not in saved]
            state = {"n": 0, "last": time.monotonic()}

            def on_done(tr, k=k, n_total=len(fresh_exs), state=state):
                state["n"] += 1
                if samples is not None:
                    samples.add(k, tr)
                if time.monotonic() - state["last"] >= log_every:
                    state["last"] = time.monotonic()
                    _log(f"[{mode}] khối {n_block}, lượt {k + 1}: {state['n']}/{n_total} mẫu xong, "
                         f"{(time.monotonic() - t0) / 3600:.1f} giờ")

            fresh = batch(fresh_exs, k, on_done) if fresh_exs else []
            by_qid = {ex.qid: tr for ex, tr in zip(fresh_exs, fresh)}
            trs = [saved[(ex.qid, k)] if (ex.qid, k) in saved else by_qid[ex.qid] for ex in pending]
            nxt = []
            for ex, tr in zip(pending, trs):
                attempts[ex.qid] += 1
                ok, why = filter_fn(ex, tr, cfg.rec_threshold)
                reasons[ex.qid].append(why)
                if ok:
                    got[ex.qid] = tr
                else:
                    nxt.append(ex)
            pending = nxt
            _log(f"[{mode}] khối {n_block}, lượt {k + 1}/{cfg.max_samples_per_question} xong: "
                 f"{len(got)}/{len(blk)} câu đạt, còn {len(pending)} câu, {(time.monotonic() - t0) / 3600:.1f} giờ")
        run.seconds += time.monotonic() - t0
        for ex in blk:
            if target is not None and len(run.kept) >= target:
                break
            run.questions_tried += 1
            run.tried_qids.append(ex.qid)
            run.attempts += attempts[ex.qid]
            for why in reasons[ex.qid]:
                run.reject_reasons[why] = run.reject_reasons.get(why, 0) + 1
            if ex.qid in got:
                tr = got[ex.qid]
                tr.stats["trace_mode"] = mode
                run.kept.append((ex, tr))
                run.questions_with_trace += 1
        if on_block is not None:
            on_block(run)
        if samples is not None:
            samples.clear()
        _log(f"[{mode}] xong khối {n_block}: {len(run.kept)}{goal} trace, {run.questions_tried} câu đã thử, "
             f"tổng {run.seconds / 3600:.1f} giờ")
    return run


class _Sampler:
    def __init__(self, fn_batch) -> None:
        self.batch = fn_batch

    def __call__(self, ex: Example, k: int) -> Transcript:
        return self.batch([ex], k)[0]


def protocol_sampler(teacher: Backend, engine: EngineConfig, cfg: TraceConfig, oracle: bool, seed: int = 1,
                     max_concurrent: int = 1):
    ecfg = replace(engine, temperature=cfg.temperature, noise_injection_prob=cfg.noise_injection_prob,
                   mode="sealed", frame="compact", force_locate="none", locate_view="full")
    layout = sealed_layout(teacher=True, oracle=oracle)
    selector = OracleSelector() if oracle else ModelSelector()

    def batch(exs: list[Example], k: int, on_done=None) -> list[Transcript]:
        return run_sealedread(exs, teacher, ecfg, selector=selector, layout=layout, seed=seed * 1000 + k,
                              system="teacher", max_concurrent=max_concurrent, on_done=on_done)

    return _Sampler(batch)


def cot_sampler(teacher: Backend, cfg: TraceConfig, max_new_tokens: int = 2048, seed: int = 1,
                max_concurrent: int = 1):
    layout = cot_layout()

    def batch(exs: list[Example], k: int, on_done=None) -> list[Transcript]:
        return run_cot(exs, teacher, layout, max_new_tokens=max_new_tokens, temperature=cfg.temperature,
                       seed=seed * 1000 + k, system="teacher_cot", max_concurrent=max_concurrent, on_done=on_done)

    return _Sampler(batch)


def estimate_hours(pilot: TraceRun, cfg: TraceConfig, reuse_pilot: bool = True) -> float | None:
    """Rough time to reach n_train + n_val traces at the pilot's speed and pass rate."""
    if not pilot.attempts or not pilot.questions_with_trace:
        return None
    sec_per_q = pilot.seconds / pilot.questions_tried
    questions = (cfg.n_train_traces + cfg.n_val_traces) / pilot.gate_rate
    if reuse_pilot:
        questions -= pilot.questions_tried
    return max(0.0, questions) * sec_per_q / 3600


def pilot_gate(examples: list[Example], sample_fn, filter_fn, cfg: TraceConfig,
               store: TraceStore | None = None) -> TraceRun:
    exs = examples[: cfg.pilot_questions]
    start, save, samples = _resume(store, "pilot", exs, None)
    return _generate(exs, sample_fn, filter_fn, cfg, target=None, mode="pilot", start=start, on_block=save,
                     block=64, samples=samples)


def generate_protocol_traces(train: list[Example], val: list[Example], teacher: Backend, engine: EngineConfig,
                             cfg: TraceConfig, seed: int = 1, force_mode: str | None = None,
                             max_concurrent: int = 1, store: TraceStore | None = None,
                             pilot_only: bool = False) -> dict:
    """Run the 200-question pilot, choose teacher-locate or oracle-locate, then generate traces.

    When the teacher locates by itself, the pilot's traces are kept and its 200 questions are not
    sampled again (the pilot is the beginning of the main run). With ``store`` every step saves its
    progress and a new call continues from it; ``pilot_only`` stops after the pilot."""
    report: dict = {}
    pilot = None
    if force_mode is None:
        pilot = pilot_gate(train, protocol_sampler(teacher, engine, cfg, oracle=False, seed=seed,
                                                   max_concurrent=max_concurrent), passes_protocol_filter, cfg,
                           store=store)
        report["pilot_gate_rate"] = pilot.gate_rate
        report["pilot"] = pilot
        oracle = pilot.gate_rate < cfg.pilot_gate
    else:
        oracle = force_mode == "oracle"
    mode = "oracle_locate" if oracle else "teacher_locate"
    report["mode"] = mode
    if pilot_only:
        return report
    sampler = protocol_sampler(teacher, engine, cfg, oracle=oracle, seed=seed, max_concurrent=max_concurrent)
    start, save, samples = _resume(store, "train", train, pilot if (pilot is not None and not oracle) else None)
    tr_run = _generate(train, sampler, passes_protocol_filter, cfg, cfg.n_train_traces, mode, start=start,
                       on_block=save, samples=samples)
    start, save, samples = _resume(store, "val", val, None)
    va_run = _generate(val, sampler, passes_protocol_filter, cfg, cfg.n_val_traces, mode, start=start, on_block=save,
                      samples=samples)
    report.update({"train": tr_run, "val": va_run})
    return report


def generate_cot_traces(train: list[Example], val: list[Example], teacher: Backend, cfg: TraceConfig,
                        protocol_fallback: dict | None = None, seed: int = 1, max_new_tokens: int = 2048,
                        max_concurrent: int = 1, store: TraceStore | None = None,
                        pilot_only: bool = False) -> dict:
    sampler = cot_sampler(teacher, cfg, max_new_tokens=max_new_tokens, seed=seed, max_concurrent=max_concurrent)
    pilot = pilot_gate(train, sampler, passes_cot_filter, cfg, store=store)
    report: dict = {"pilot_gate_rate": pilot.gate_rate, "pilot": pilot}
    passed = pilot.gate_rate >= cfg.pilot_gate
    report["mode"] = "cot" if passed else "protocol_converted_to_cot"
    if pilot_only:
        return report
    if passed:
        start, save, samples = _resume(store, "train", train, pilot)
        report["train"] = _generate(train, sampler, passes_cot_filter, cfg, cfg.n_train_traces, "cot", start=start,
                                    on_block=save, samples=samples)
        start, save, samples = _resume(store, "val", val, None)
        report["val"] = _generate(val, sampler, passes_cot_filter, cfg, cfg.n_val_traces, "cot", start=start,
                                  on_block=save, samples=samples)
    else:
        if protocol_fallback is None:
            raise ValueError("CoT gate failed: pass the protocol traces to convert (flag this in every table)")
        for split in ("train", "val"):
            run = TraceRun(mode="protocol_converted_to_cot")
            for ex, tr in protocol_fallback[split].kept:
                t2 = Transcript(qid=tr.qid, system="B1-converted")
                t2.add_reason(protocol_to_cot(tr))
                t2.answer = tr.answer
                t2.stats["converted_from_protocol"] = True
                run.kept.append((ex, t2))
            report[split] = run
    return report


# ----------------------------------------------------------------------------- synthetic oracle traces
def synthetic_oracle_trace(ex: Example, rng: random.Random | None = None, k: int = 3,
                           noise_injection_prob: float = 0.0) -> Transcript:
    """Template trace built from gold labels (no teacher): used for tests and the CPU smoke pipeline.

    Rounds follow hop order; each reason names what is missing and ends with a Look-up line,
    and the final reason cites the passages that support the answer.
    """
    rng = rng or random.Random(0)
    tr = Transcript(qid=ex.qid, system="synthetic")
    pos = ex.position_of()
    by = ex.chunk_by_id()
    steps: dict[int, list[int]] = {}
    for cid, s in ex.gold_steps().items():
        steps.setdefault(s, []).append(cid)
    if ex.qtype == QT_NO_CONTEXT or not steps:
        tr.add_reason(f"I already know this. The answer to '{ex.question}' is {ex.answer}.")
        tr.add_answer(ex.answer)
        return tr
    bridges = {h.step: h.bridge for h in ex.hops}
    pasted: set[int] = set()
    first = True
    notes = []
    for s in sorted(steps):
        want = sorted(steps[s], key=lambda c: pos[c])[:k]
        target = ex.question if first else f"{bridges.get(s - 1) or 'the bridge entity'}"
        prefix = "Need the facts step by step." if first else f"{'; '.join(notes)}."
        tr.add_reason(f"{prefix}\nLook up: {target}")
        tr.add_locate(want, by="oracle")
        injected = []
        if noise_injection_prob and rng.random() < noise_injection_prob:
            pool = [c.cid for c in ex.chunks if c.kind in ("hard", "bm25") and c.cid not in pasted]
            if pool:
                injected = [rng.choice(pool)]
        shown = sorted(set(want) | set(injected), key=lambda c: pos[c])
        pasted.update(shown)
        tr.add_knowledge(shown, injected)
        for c in want:
            b = bridges.get(s)
            notes.append(f"S_{c}: {by[c].title} -> {b}" if b else f"S_{c}: {by[c].title}")
        first = False
    tr.add_reason("Check: " + "; ".join(notes) + ".")
    tr.add_answer(ex.answer)
    return tr


def tag_caps_p99(traces: Iterable[Transcript], tok, q: float = 0.99) -> dict[str, int]:
    """Token cap of each tag = 99th percentile over the S0 teacher traces (defaults: reason 512, answer 64).

    Lengths are counted with ``tok`` (the *student* tokenizer: the caps bound what the student generates);
    recorded token IDs are only used when they come from the same tokenizer."""
    import numpy as np

    from ..tokenization import tokenizer_fingerprint

    fp = tokenizer_fingerprint(tok)
    lens: dict[str, list[int]] = {"reason": [], "answer": []}
    for tr in traces:
        same = tr.stats.get("tokenizer") == fp
        for e in tr.events:
            if e["t"] in lens:
                ids = e.get("token_ids") if same else None
                lens[e["t"]].append(len(ids) if ids is not None else len(tok.encode(e["text"])))
    return {k: int(np.ceil(np.quantile(v, q))) if v else 0 for k, v in lens.items()}


def over_cap(tr: Transcript, tok, reason_cap: int, answer_cap: int) -> bool:
    """True if a reason / answer block of the trace exceeds the caps in the student's tokens (such a trace
    would teach the student blocks the engine cuts at inference)."""
    from ..tokenization import tokenizer_fingerprint

    same = tr.stats.get("tokenizer") == tokenizer_fingerprint(tok)
    for e in tr.events:
        if e["t"] in ("reason", "answer"):
            ids = e.get("token_ids") if same else None
            n = len(ids) if ids is not None else len(tok.encode(e["text"]))
            if n > (reason_cap if e["t"] == "reason" else answer_cap):
                return True
    return False
