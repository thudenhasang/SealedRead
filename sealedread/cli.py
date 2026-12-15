"""Command line: ``python -m sealedread <command>`` (or ``sealedread <command>``).

Stages (Mục 7): S0 → S1 → S2 → S3 → S4 → S5
  closed-book    base-model answers without C: train candidates (filter) or built sets (check (2)) (S0)
  paraphrase     paraphrased questions for the train mix (15%)                               (S0)
  prepare-data   build train/val/reserve/dev/test sets from HotpotQA, 2Wiki, MuSiQue      (S0)
  check-data     pre-training checks (1)–(5)                                                 (S0)
  build-external MemAgent / PARSER / LongBench / FRAMES files → examples (gold labels)       (S0)
  gen-traces     teacher protocol traces (SR/NM) or CoT traces (B1), with pilot gate         (S0 pilot, S1)
  caps           token caps per tag = p99 of the pilot traces → caps.yaml                    (S0)
  sft            SFT LoRA for SR / NM / B1                                                   (S2, S4 M-step)
  merge-adapter  merge a LoRA adapter into the base weights (vLLM serving of all-linear LoRA)
  sample         sample solutions (ReST-EM E-step)                                           (S4)
  rest-em-select select ReST-EM samples (1–3/4 → ≤ 2 by F2, 4/4 → 1, ≤ 4,000)               (S4)
  b0-search      B0 prompt search on dev (same number of trials as SealedRead)               (S3)
  evaluate       run one system on one set and score it                                      (S0, S3, S5)
  report         stage reports: S0 gates, S3 decision, S5 criteria, Q1–Q3, calibration      (all)
  analyze        invariance / dependency / ID-permutation tests                              (S5b)
  info-bound     table of B(N, K) (Appendix A)
  mde            MDE / power table (Mục 6.8)
  smoke          CPU end-to-end run on synthetic data with a tiny random model

Global options: ``--config`` (repeatable, merged in order, e.g. ``--config configs/default.yaml
--config runs/caps.yaml``), ``--set key.path=value`` (repeatable, YAML value), ``--backend vllm|hf``.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

from .config import SealedReadConfig, load_config


def _load_examples(paths):
    from .data.types import Example
    from .utils import read_jsonl

    if isinstance(paths, (str, Path)):
        paths = [paths]
    return [Example.from_dict(d) for p in paths for d in read_jsonl(p)]


def _load_transcripts(paths):
    from .protocol.transcript import Transcript
    from .utils import read_jsonl

    if isinstance(paths, (str, Path)):
        paths = [paths]
    return [Transcript.from_dict(d) for p in paths for d in read_jsonl(p)]


def _load_raw(specs: list[str], split: str):
    from .data.sources import load_source

    out = []
    for spec in specs or []:
        name, path = spec.split("=", 1)
        out += list(load_source(name, path, split))
    return out


def _tag_of(path: str) -> str:
    """Data-set tag = file stem (``data/test_hard.jsonl`` → ``test_hard``)."""
    return Path(path).name.split(".")[0]


def _backend(a, cfg: SealedReadConfig, model: str, adapter: str | None = None, frame: str = "compact"):
    from .factory import backend_for_system, make_backend

    return make_backend(cfg, model, adapter=adapter, backend=backend_for_system(cfg, frame, a.backend))


def _concurrency(a, be, examples, cfg: SealedReadConfig, sealed: bool = True, cot_tokens: int = 0) -> int:
    from .engine.runner import session_tokens, suggest_concurrency

    req = getattr(a, "max_concurrent", 0) or 0
    n = suggest_concurrency(be, session_tokens(examples, cfg.engine, cot_tokens, sealed), requested=req)
    if req > 1 and n == 1 and not getattr(be, "batches_requests", False):
        warnings.warn("HF backend processes one session at a time: --max-concurrent ignored (would only add "
                      "KV memory); use --backend vllm for batched runs")
    return n


INTERNAL_SOURCES = ("hotpotqa", "2wiki", "musique")


def _sources(exs, cfg):
    """Keep internal questions of ``data.sources`` only (e.g. HotpotQA for the Qwen3.5 branch);
    external benchmark examples are never dropped."""
    srcs = set(cfg.data.sources or ())
    if not srcs or srcs >= set(INTERNAL_SOURCES):
        return exs
    return [e for e in exs if e.dataset not in INTERNAL_SOURCES or e.dataset in srcs]


def _filter(exs, a):
    if getattr(a, "length", None):
        exs = [e for e in exs if e.target_length in a.length]
    if getattr(a, "noise", None):
        exs = [e for e in exs if e.noise_level == a.noise]
    if getattr(a, "limit", 0):
        seen: list[str] = []
        keep = set()
        for e in exs:          # limit = number of questions (clusters), all their variants kept
            if e.cluster_id not in keep:
                if len(keep) >= a.limit:
                    continue
                keep.add(e.cluster_id)
            seen.append(e.qid)
        ids = set(seen)
        exs = [e for e in exs if e.qid in ids]
    return exs


# ----------------------------------------------------------------------------- commands
def cmd_prepare_data(a, cfg) -> None:
    from .data.leakage import remove_overlapping
    from .data.pipeline import build_splits
    from .eval.benchmarks import question_set
    from .factory import make_tokenizer
    from .utils import write_json

    tok = make_tokenizer(a.tokenizer or cfg.model.backbone)
    raw_train, raw_dev = _load_raw(a.train, "train"), _load_raw(a.dev, "dev")
    info = {}
    if a.external:
        raw_train, n_removed = remove_overlapping(raw_train, question_set(a.external))
        info["removed_external_overlap"] = n_removed
    cb = json.load(open(a.closed_book)) if a.closed_book else None
    para = json.load(open(a.paraphrases)) if a.paraphrases else None
    pad = _load_pad_docs(cfg.context.padding_source)
    splits = build_splits(cfg, tok, raw_train, raw_dev, closed_book_correct=cb, seed=cfg.seed, paraphrases=para,
                          pad_docs=pad)
    counts = splits.save(a.out)
    write_json(Path(a.out) / "splits_info.json", {**info, **splits.info, "counts": counts})
    print(json.dumps(counts, indent=2))


def _load_pad_docs(source: str):
    """``context.padding_source``: "pool" (corpus lead paragraphs) or a jsonl of documents."""
    if not source or source == "pool":
        return None
    from .data.sources import split_sentences
    from .data.types import Document
    from .utils import read_jsonl

    docs = []
    for i, d in enumerate(read_jsonl(source)):
        sents = d.get("sentences") or split_sentences(d.get("text", ""))
        docs.append(Document(title=d["title"], sentences=sents, section=d.get("section", ""),
                             doc_id=d.get("doc_id", f"pad:{i}"), pool=d.get("pool", "train")))
    return docs


def _closed_book_examples(raws):
    from .data.types import Example

    return [Example(qid=r.qid, cluster_id=r.qid, question=r.question, answer=r.answer, chunks=[],
                    dataset=r.dataset, split=r.split, aliases=list(r.aliases), answer_type=r.answer_type)
            for r in raws]


def cmd_closed_book(a, cfg) -> None:
    """Without C. ``--train``: the train candidates of prepare-data (keyed by question id; used to exclude
    known questions and form the no-context type). ``--data``: built sets (check (2), keyed by cluster)."""
    from .data.pipeline import train_candidates
    from .engine.runner import run_cot
    from .eval.metrics import exact_match, golds_of
    from .protocol.prompts import closed_book_layout

    if a.train:
        exs = _closed_book_examples(train_candidates(_load_raw(a.train, "train"), cfg, cfg.seed))
        key = "qid"
    else:
        seen = {}
        for e in _load_examples(a.data):
            seen.setdefault(e.cluster_id, e)
        exs = list(seen.values())
        key = "cluster_id"
    be = _backend(a, cfg, a.model or cfg.model.backbone)
    n = _concurrency(a, be, exs, cfg, sealed=False, cot_tokens=128)
    trs = run_cot(exs, be, closed_book_layout(), max_new_tokens=a.max_new_tokens, include_context=False,
                  system="closed-book", max_concurrent=n)
    res = {getattr(e, key): bool(exact_match(t.answer, golds_of(e))) for e, t in zip(exs, trs)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"n": len(res), "closed_book_acc": sum(res.values()) / max(1, len(res))}))


def cmd_paraphrase(a, cfg) -> None:
    """Paraphrased questions (entity names kept) for the 15% paraphrase type of the train mix."""
    from .data.augment import PARAPHRASE_PROMPT, clean_paraphrase
    from .data.pipeline import train_candidates
    from .engine.runner import run_cot
    from .protocol.prompts import Layout

    raws = train_candidates(_load_raw(a.train, "train"), cfg, cfg.seed)
    if a.closed_book:
        cb = json.load(open(a.closed_book))
        raws = [r for r in raws if r.qid in cb and not cb[r.qid]]
    if a.limit:
        raws = raws[: a.limit]
    exs = _closed_book_examples(raws)
    instr, _, _ = PARAPHRASE_PROMPT.partition("\n\nQuestion:")
    layout = Layout(instruction=instr, closed_book=True)
    be = _backend(a, cfg, a.model or cfg.model.teacher)
    n = _concurrency(a, be, exs, cfg, sealed=False, cot_tokens=128)
    trs = run_cot(exs, be, layout, max_new_tokens=96, include_context=False, system="paraphrase", max_concurrent=n)
    out = {}
    for r, t in zip(raws, trs):
        text = clean_paraphrase(t.events[0]["text"] if t.events else "")
        if text and text.lower() != r.question.lower():
            out[r.qid] = text
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({"questions": len(raws), "paraphrased": len(out)}))


def cmd_check_data(a, cfg) -> None:
    from .data.checks import run_all_checks

    exs = _load_examples(a.data)
    cbd = list(json.load(open(a.closed_book_dev)).values()) if a.closed_book_dev else None
    cbc = list(json.load(open(a.closed_book_cf)).values()) if a.closed_book_cf else None
    res = run_all_checks(exs, cbd, cbc)
    for r in res:
        print(r)
    if not all(r.passed for r in res):
        sys.exit(1)


def cmd_build_external(a, cfg) -> None:
    """External benchmark files → examples (chunked + raw context); optional gold labels from HotpotQA dev."""
    from .eval.benchmarks import (_rows, build_frames_contexts, label_gold, load_longbench, load_memagent_hotpotqa,
                                  load_parser_2wiki, verify_hash)
    from .factory import make_tokenizer
    from .utils import read_json, sha256_file, write_jsonl

    tok = make_tokenizer(a.tokenizer or cfg.model.backbone)
    kw = dict(max_chunk_tokens=cfg.chunk.max_tokens, min_chunk_tokens=cfg.chunk.min_tokens)
    exs, hashes = [], {}
    for f in a.file:
        hashes[f] = sha256_file(f)
        if a.sha256 and not verify_hash(f, a.sha256.get(Path(f).name) if isinstance(a.sha256, dict) else None):
            raise SystemExit(f"hash mismatch for {f}")
        if a.kind == "memagent":
            exs += list(load_memagent_hotpotqa(f, tok, seed=cfg.seed, **kw))
        elif a.kind == "parser":
            exs += list(load_parser_2wiki(f, tok, seed=cfg.seed, **kw))
        elif a.kind == "longbench":
            task = a.task or Path(f).stem
            exs += list(load_longbench(f, tok, task, seed=cfg.seed, **kw))
        elif a.kind == "frames":
            rows = _rows(f)
            arts = read_json(a.articles) if a.articles else {}
            exs += list(build_frames_contexts(rows, arts, tok, seed=cfg.seed, **kw))
    from collections import Counter

    info = {"examples": len(exs), "sha256": hashes,
            "per_length": dict(sorted(Counter(e.target_length for e in exs).items()))}
    if exs:   # eyeball the field mapping once (benchmark copies differ)
        e = exs[0]
        info["first_example"] = {"qid": e.qid, "question": (e.question or "")[:160], "answers": [e.answer, *e.aliases][:4],
                                 "chunks": len(e.chunks), "context_tokens": sum(c.n_tokens for c in e.chunks)}
        bad = sum(1 for x in exs if not x.question or not x.answer or not x.chunks)
        if bad:
            info["examples_missing_question_answer_or_context"] = bad
    if a.label_gold:
        name, path = a.label_gold.split("=", 1) if "=" in a.label_gold else ("hotpotqa", a.label_gold)
        info["gold"] = label_gold(exs, _load_raw([f"{name}={path}"], "dev"))
    write_jsonl(a.out, exs)
    print(json.dumps(info, indent=2))


def cmd_fetch(a, cfg) -> None:
    from .data import fetch as F

    if a.what == "raw":
        F.fetch_raw(a.out or "raw")
    elif a.what == "external":
        F.fetch_external(a.out or "external")
    else:
        from .eval.benchmarks import _rows

        ua = a.user_agent or F.USER_AGENT
        F.fetch_frames_articles(_rows(a.tsv or "external/frames/test.tsv"), a.out or "external/frames/articles.json",
                                fetch=lambda t: F.wiki_extract(t, user_agent=ua), sleep=a.sleep)


def cmd_gen_traces(a, cfg) -> None:
    from .training.traces import TraceRun, TraceStore, estimate_hours, generate_cot_traces, generate_protocol_traces
    from .utils import write_jsonl

    train, val = _sources(_load_examples(a.train), cfg), _sources(_load_examples(a.val), cfg)
    teacher = _backend(a, cfg, a.teacher or cfg.model.teacher)
    n = _concurrency(a, teacher, train, cfg, sealed=a.kind == "protocol", cot_tokens=a.max_new_tokens)
    out = Path(a.out)
    store = TraceStore(out / "_progress")      # chạy lại cùng lệnh = chạy tiếp từ khối câu đã lưu
    if a.kind == "protocol":
        rep = generate_protocol_traces(train, val, teacher, cfg.engine, cfg.traces, seed=cfg.seed,
                                       force_mode=a.force_mode, max_concurrent=n, store=store,
                                       pilot_only=a.pilot_only)
    else:
        fb = None
        if a.protocol_fallback:
            fb = {}
            for split in ("train", "val"):
                exs = {e.qid: e for e in (train if split == "train" else val)}
                trs = _load_transcripts(str(Path(a.protocol_fallback) / f"{split}.jsonl"))
                fb[split] = TraceRun(kept=[(exs[t.qid], t) for t in trs if t.qid in exs])
        rep = generate_cot_traces(train, val, teacher, cfg.traces, protocol_fallback=fb, seed=cfg.seed,
                                  max_new_tokens=a.max_new_tokens, max_concurrent=n, store=store,
                                  pilot_only=a.pilot_only)
    for split in ("train", "val"):
        if rep.get(split) is not None:
            write_jsonl(out / f"{split}.jsonl", [t for _, t in rep[split].kept])
    if rep.get("pilot") is not None:
        write_jsonl(out / "pilot.jsonl", [t for _, t in rep["pilot"].kept])
    summary = {k: v for k, v in rep.items() if k not in ("train", "val", "pilot")}
    for split in ("train", "val", "pilot"):
        r = rep.get(split)
        if r is not None:
            summary[split] = {"kept": len(r.kept), "attempts": r.attempts, "questions": r.questions_tried,
                              "gate_rate": r.gate_rate, "rejects": r.reject_reasons, "hours": r.seconds / 3600}
    p = rep.get("pilot")
    if p is not None:
        reuse = rep["mode"] in ("teacher_locate", "cot")
        h = estimate_hours(p, cfg.traces, reuse_pilot=reuse)
        summary["estimated_hours_for_all_traces"] = h
        print(f">> pilot: {p.questions_tried} câu, {p.seconds / 3600:.2f} giờ, qua cổng {p.gate_rate:.0%}, chế độ {rep['mode']}")
        if h is not None:
            print(f">> ước tính sinh đủ {cfg.traces.n_train_traces}+{cfg.traces.n_val_traces} trace: ~{h:.1f} giờ"
                  + ("" if reuse else " (chế độ oracle: tỉ lệ qua thường cao hơn, số này là mức trên)"))
    summary["pilot_only"] = bool(a.pilot_only)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / ("pilot_summary.json" if a.pilot_only else "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


def cmd_caps(a, cfg) -> None:
    """Token cap per tag = p99 over the pilot teacher traces, in the student's tokens → YAML for --config."""
    import yaml

    from .factory import make_tokenizer
    from .training.traces import tag_caps_p99

    tok = make_tokenizer(a.tokenizer or cfg.model.backbone)
    caps = tag_caps_p99(_load_transcripts(a.traces), tok, q=a.quantile)
    out = {"engine": {"reason_cap": max(caps["reason"], a.min_reason), "answer_cap": max(caps["answer"], a.min_answer)}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(yaml.safe_dump(out))
    print(json.dumps({"p99": caps, **out}))


def _items(system, ex_paths, tr_paths, tok, cfg, report: dict):
    from .training.sft_data import build_items
    from .training.traces import over_cap

    exs = {e.qid: e for e in _load_examples(ex_paths)}
    trs = [t for t in _load_transcripts(tr_paths) if t.qid in exs]
    n0 = len(trs)
    srcs = set(cfg.data.sources)
    trs = [t for t in trs if not srcs or exs[t.qid].dataset in srcs]
    n_src = len(trs)
    if system.upper() != "B1":
        trs = [t for t in trs if not over_cap(t, tok, cfg.engine.reason_cap, cfg.engine.answer_cap)]
    report.update({"traces": n0, "after_source_filter": n_src, "after_cap_filter": len(trs)})
    return build_items(system, [(exs[t.qid], t) for t in trs], tok)


def cmd_sft(a, cfg) -> None:
    from dataclasses import replace

    from .engine.hf_backend import load_hf_model
    from .factory import make_tokenizer
    from .training.sft import SFTTrainer

    base = a.model or cfg.model.backbone
    tok = make_tokenizer(base)
    rep_tr, rep_va = {}, {}
    tr_items = _items(a.system, a.train_examples, a.train_traces, tok, cfg, rep_tr)
    va_items = _items(a.system, a.val_examples, a.val_traces, tok, cfg, rep_va) if a.val_traces else []
    print(json.dumps({"train_items": rep_tr, "val_items": rep_va}))
    model = load_hf_model(base, dtype=cfg.model.dtype, attn_implementation=a.attn)
    sft_cfg = replace(cfg.sft, seed=a.seed or cfg.sft.seed)
    if a.init_adapter:
        # ReST-EM M-step: continue training the SFT adapter itself (one adapter over the base weights)
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        trainer = SFTTrainer(model, sft_cfg, None)
    else:
        trainer = SFTTrainer(model, sft_cfg, cfg.lora, all_linear=a.all_linear)
    summ = trainer.train(tr_items, va_items, a.out)
    print(json.dumps({k: v for k, v in summ.items() if k != "history"}, indent=2))


def cmd_merge_adapter(a, cfg) -> None:
    """Merge LoRA into the base weights and save a full checkpoint (vLLM cannot load LoRA on Gated DeltaNet)."""
    from transformers import AutoTokenizer

    from .engine.hf_backend import load_hf_model

    base = a.model or cfg.model.backbone
    m = load_hf_model(base, dtype=cfg.model.dtype, adapter=a.adapter, device="cpu")
    m.save_pretrained(a.out)
    AutoTokenizer.from_pretrained(base).save_pretrained(a.out)
    print(json.dumps({"merged": a.out}))


def cmd_sample(a, cfg) -> None:
    from dataclasses import replace

    from .engine.runner import run_cot, run_sealedread
    from .protocol.prompts import cot_layout
    from .utils import write_jsonl

    exs = _sources(_load_examples(a.data), cfg)
    be = _backend(a, cfg, a.model or cfg.model.backbone, adapter=a.adapter)
    rc = cfg.rest_em
    if a.system.upper() == "B1":
        n = _concurrency(a, be, exs, cfg, sealed=False, cot_tokens=cfg.eval.max_new_tokens)
        trs = run_cot(exs, be, cot_layout(), temperature=rc.temperature, seed=a.seed, system="B1",
                      samples_per_question=rc.samples_per_question, max_concurrent=n,
                      max_new_tokens=cfg.eval.max_new_tokens)
    else:
        n = _concurrency(a, be, exs, cfg)
        ecfg = replace(cfg.engine, mode="nm" if a.system.upper() == "NM" else "sealed", temperature=rc.temperature,
                       noise_injection_prob=rc.noise_injection_prob)
        trs = run_sealedread(exs, be, ecfg, seed=a.seed, system=a.system.upper(),
                             samples_per_question=rc.samples_per_question, max_concurrent=n)
    write_jsonl(a.out, trs)
    print(json.dumps({"samples": len(trs), "max_concurrent": n, "inference_cost": be.stats.as_dict()}))


def cmd_rest_em_select(a, cfg) -> None:
    from .training.rest_em import select_samples
    from .utils import write_jsonl

    exs = {e.qid: e for e in _load_examples(a.data)}
    sel = select_samples(exs, _load_transcripts(a.samples), cfg.rest_em, system=a.system.upper(), seed=cfg.seed)
    write_jsonl(a.out, [t for _, t in sel.kept])
    print(json.dumps({"kept": len(sel.kept), "questions": sel.n_questions, "questions_kept": sel.n_questions_kept,
                      "pass_hist": sel.pass_hist, "capped": sel.capped}, indent=2))


def cmd_b0_search(a, cfg) -> None:
    from .eval.systems import b0_prompt_search
    from .protocol.prompts import layout_to_dict

    exs = _filter(_sources(_load_examples(a.data), cfg), a)
    be = _backend(a, cfg, a.model or cfg.model.backbone)
    n = _concurrency(a, be, exs, cfg, sealed=False, cot_tokens=cfg.eval.max_new_tokens)
    best, results = b0_prompt_search(exs, be, cfg, a.trials, metric=a.metric, max_new_tokens=cfg.eval.max_new_tokens,
                                     max_concurrent=n, thinking=a.thinking)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"layout": layout_to_dict(best), "trials": results}, open(a.out, "w"), indent=2)
    print(json.dumps(results, indent=2))


def _layout_for(a, spec, exs):
    """Layout override: ``--layout-file`` (b0-search result), ``--prompt-file`` (author template, raw context);
    CoT systems on external files read the file's raw context."""
    from dataclasses import replace

    from .protocol.prompts import author_layout, cot_layout, layout_from_dict

    lay = None
    if a.layout_file:
        d = json.load(open(a.layout_file))
        lay = layout_from_dict(d.get("layout", d))
    if a.prompt_file:
        lay = author_layout(Path(a.prompt_file).read_text(), thinking=spec.thinking)
    if spec.kind == "cot" and exs and all("raw_context" in e.meta for e in exs):
        lay = replace(lay or cot_layout(thinking=spec.thinking), raw_context=True)
    return lay


def cmd_evaluate(a, cfg) -> None:
    from .eval.systems import SYSTEMS, evaluate, output_stem, run_system, selector_records
    from .factory import WEIGHTS
    from .utils import write_jsonl

    spec = SYSTEMS[a.system]
    exs = _filter(_sources(_load_examples(a.data), cfg), a)
    tag = a.tag or _tag_of(a.data)
    name = a.name or spec.name
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = output_stem(name, tag, a.seed)
    if spec.kind == "selector":
        recs = selector_records(spec, exs, cfg, tag=tag, seed=a.seed)
        for r in recs:
            r["system"] = name
        write_jsonl(out / f"{stem}.scores.jsonl", recs)
        acc = sum(r["recall3_r1"] for r in recs) / max(1, len(recs))
        print(json.dumps({"system": name, "set": tag, "n": len(recs), "recall3_r1": acc}))
        return
    model = a.model or (WEIGHTS[spec.weights](cfg) if spec.weights in WEIGHTS else cfg.model.backbone)
    be = _backend(a, cfg, model, adapter=a.adapter, frame=spec.frame)
    judge = None
    if a.judge:
        from .eval.judge import JudgeConfig, LLMJudge

        jc = JudgeConfig(base_url=a.judge, model=a.judge_model or cfg.model.judge)
        if a.judge_prompt_file:
            jc.prompt = Path(a.judge_prompt_file).read_text()
        judge = LLMJudge(jc)
    if a.metric == "judge" and judge is None:
        raise SystemExit("--metric judge needs --judge <OpenAI-compatible URL>")
    sampled = a.sampled
    samples = a.samples or (cfg.eval.n_samples_sampled_benchmarks if sampled else 1)
    temperature = cfg.eval.sampled_temperature if sampled else None
    top_p = cfg.eval.sampled_top_p if sampled else 1.0
    max_new = a.max_new_tokens or (cfg.eval.max_new_tokens_sampled if sampled else cfg.eval.max_new_tokens)
    max_ctx = cfg.eval.max_input_tokens_sampled if sampled else max(1024, cfg.model.max_model_len - max_new - 2048)
    lay = _layout_for(a, spec, exs)
    n = _concurrency(a, be, exs, cfg, sealed=spec.kind == "protocol", cot_tokens=max_new)
    trs = run_system(spec, exs, be, cfg, seed=a.seed, samples=samples, temperature=temperature, layout=lay,
                     max_new_tokens=max_new, max_concurrent=n, top_p=top_p, max_context_tokens=max_ctx,
                     engine_overrides=None)
    for t in trs:
        t.system = name
    from dataclasses import replace as _r

    recs = evaluate(_r(spec, name=name), exs, trs, out, answer_metric="em" if a.metric == "judge" else a.metric,
                    judge=judge, seed=a.seed, tag=tag)
    acc = sum((r.get(a.metric) or 0.0) for r in recs) / max(1, len(recs))
    summary = {"system": name, "set": tag, "data": a.data, "n": len(recs), "samples": samples, a.metric: acc,
               "max_concurrent": n, "inference_cost": be.stats.as_dict(), "backend": be.extra_stats()}
    json.dump(summary, open(out / f"{stem}.cost.json", "w"), indent=2)
    print(json.dumps(summary))


def cmd_report(a, cfg) -> None:
    from .eval import report as R
    from .utils import read_jsonl

    recs = []
    for d in a.results:
        for p in sorted(Path(d).glob("*.scores.jsonl")):
            recs += list(read_jsonl(p))
    stage = a.stage
    main_L = a.main_length or cfg.context.main_length
    if stage == "S0":
        bs = R.by_system(R.filter_sets(recs, a.sets or ["dev"]))
        g2_L = sorted({r["length"] for x, rs in bs.items() if x.startswith("G2") for r in rs}) or (64_000, 128_000)
        text = R.s0_report(bs, cfg.eval, main_length=main_L, g2_lengths=g2_L, metric=a.metric)
    elif stage == "S3":
        bs = R.by_system(R.filter_sets(recs, a.sets or ["dev"]))
        text = "\n\n".join([R.s3_report(bs, cfg.eval, main_length=main_L, metric=a.metric),
                            "## Dev accuracy (hard)", R.accuracy_table(bs, a.metric, "hard", cfg.context.eval_lengths)])
    elif stage == "Q":
        bs = R.by_system(R.filter_sets(recs, a.sets))
        text = R.q_report(bs, cfg.eval, metric=a.metric if a.metric != "em" else "sub_em")
    elif stage == "calib":
        bs = R.by_system(R.filter_sets(recs, a.sets))
        text = "\n\n".join([R.calibration_report(bs, cfg.eval, metric=a.metric if a.metric != "em" else "judge"),
                            "## External benchmarks", R.external_table(bs, a.metric if a.metric != "em" else "judge")])
    elif stage == "external":
        bs = R.by_system(R.filter_sets(recs, a.sets))
        text = "## External benchmarks\n\n" + R.external_table(bs, a.metric)
    else:  # S5
        main = R.by_system(R.filter_sets(recs, a.sets or ["test_hard", "test_easy", "test_extra"]))
        cf = R.by_system(R.filter_sets(recs, ["test_cf"]))
        easy_L = tuple(dict.fromkeys(cfg.context.easy_lengths))
        parts = ["# SealedRead results", f"## Accuracy ({a.metric}, hard noise)",
                 R.accuracy_table(main, a.metric, "hard", cfg.context.eval_lengths),
                 f"## Accuracy ({a.metric}, easy noise)", R.accuracy_table(main, a.metric, "easy", easy_L),
                 f"## Locate / behaviour @{main_L // 1000}K hard", R.locate_table(main, main_L, "hard"),
                 "## Stratified by BM25 rank of the hardest gold chunk", R.stratified_table(main, a.metric),
                 R.criteria_report(main, cfg.eval, main_length=main_L, metric=a.metric, minimal=a.minimal,
                                   short_length=min(cfg.context.eval_lengths),
                                   mid_length=easy_L[0])]
        if cf:
            parts += [f"## Counterfactual test ({cfg.context.cf_length // 1000}K): accuracy and UCR",
                      R.accuracy_table(cf, a.metric, "hard", (cfg.context.cf_length,)),
                      R.locate_table(cf, cfg.context.cf_length, "hard")]
        text = "\n\n".join(parts)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


def cmd_analyze(a, cfg) -> None:
    from dataclasses import replace

    from .eval.analysis import dependency_test, id_permutation_test, invariance_test
    from .factory import make_backend

    exs = {e.qid: e for e in _load_examples(a.data)}
    trs = [t for t in _load_transcripts(a.transcripts) if t.qid in exs][: a.limit or None]
    be = make_backend(cfg, a.model or cfg.model.backbone, adapter=a.adapter, backend="hf")
    ecfg = replace(cfg.engine, mode="nm" if a.mode == "nm" else "sealed", frame=a.frame)
    out = []
    if a.kind == "invariance":
        for t in trs:
            r = invariance_test(exs[t.qid], t, be, ecfg)
            out.append({"qid": t.qid, **r.__dict__, "passed": r.passed()})
    elif a.kind == "dependency":
        cands = sorted({e.answer for e in exs.values()})
        for t in trs:
            out.append({"qid": t.qid, **dependency_test(exs[t.qid], t, be, ecfg, cands)})
    elif a.kind == "permutation":
        out.append(id_permutation_test([exs[t.qid] for t in trs], trs, be, ecfg))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


def cmd_info_bound(a, cfg) -> None:
    from .eval.info_bound import bound_table

    for r in bound_table(cfg.engine.K, cfg.engine.R_max):
        print(r)


def cmd_mde(a, cfg) -> None:
    from .eval.stats import mde_table

    for r in mde_table(a.d):
        print(r)


def cmd_smoke(a, cfg) -> None:
    from .smoke import run_smoke

    run_smoke(a.out, n_train=a.n_train, n_test=a.n_test, steps_epochs=a.epochs)


def _parse_set(items: list[str]) -> dict:
    """``--set engine.R_max=1 --set context.easy_lengths=[32000]`` → nested override dict."""
    import yaml

    out: dict = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--set expects key.path=value, got {it!r}")
        key, val = it.split("=", 1)
        cur = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(val)
    return out


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def build_config(paths: list[str] | None, sets: list[str] | None) -> SealedReadConfig:
    import yaml

    merged: dict = {}
    for p in paths or []:
        with open(p, encoding="utf-8") as fh:
            merged = _deep_merge(merged, yaml.safe_load(fh) or {})
    merged = _deep_merge(merged, _parse_set(sets))
    return load_config(None, merged or None)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sealedread", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", action="append", default=None, help="YAML config (repeatable; defaults = proposal v3.5)")
    p.add_argument("--set", action="append", default=None, help="override, e.g. --set engine.R_max=1 (repeatable)")
    p.add_argument("--backend", choices=("vllm", "hf"), default=None,
                   help="override model.backend (full frame and analyses always use hf)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def conc(s):
        s.add_argument("--max-concurrent", type=int, default=0,
                       help="live sessions (0 = auto from the KV-cache size; HF always 1)")

    s = sub.add_parser("prepare-data")
    s.add_argument("--train", nargs="+", required=True, help="name=path, e.g. hotpotqa=hotpot_train_v1.1.json")
    s.add_argument("--dev", nargs="+", required=True)
    s.add_argument("--external", nargs="*", default=[], help="external benchmark files (train overlap removal)")
    s.add_argument("--closed-book", default=None, help="json {qid: correct} from `closed-book --train ...`")
    s.add_argument("--paraphrases", default=None, help="json {qid: question} from `paraphrase`")
    s.add_argument("--tokenizer", default=None)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_prepare_data)

    s = sub.add_parser("fetch", help="download raw data / external benchmark files / FRAMES articles")
    s.add_argument("--what", choices=("raw", "external", "frames-articles"), required=True)
    s.add_argument("--out", default=None, help="raw → raw/; external → external/; frames-articles → "
                                               "external/frames/articles.json")
    s.add_argument("--tsv", default=None, help="frames-articles: FRAMES test.tsv (default external/frames/test.tsv)")
    s.add_argument("--user-agent", default=None, help="frames-articles: Wikipedia asks for a contact in the UA")
    s.add_argument("--sleep", type=float, default=0.2)
    s.set_defaults(fn=cmd_fetch)

    s = sub.add_parser("closed-book")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--train", nargs="+", help="name=path: test the train candidates (before prepare-data)")
    g.add_argument("--data", nargs="+", help="built sets (check (2): dev, test_cf)")
    s.add_argument("--model", default=None)
    s.add_argument("--max-new-tokens", type=int, default=64)
    conc(s)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_closed_book)

    s = sub.add_parser("paraphrase")
    s.add_argument("--train", nargs="+", required=True)
    s.add_argument("--closed-book", default=None, help="only questions the base model does not know")
    s.add_argument("--model", default=None, help="paraphraser (default: the teacher)")
    s.add_argument("--limit", type=int, default=0)
    conc(s)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_paraphrase)

    s = sub.add_parser("check-data")
    s.add_argument("--data", nargs="+", required=True)
    s.add_argument("--closed-book-dev", default=None)
    s.add_argument("--closed-book-cf", default=None)
    s.set_defaults(fn=cmd_check_data)

    s = sub.add_parser("build-external")
    s.add_argument("--kind", choices=("memagent", "parser", "longbench", "frames"), required=True)
    s.add_argument("--file", nargs="+", required=True, help="benchmark files (length read from the name, e.g. _7K)")
    s.add_argument("--task", default=None, help="LongBench task (hotpotqa / 2wikimqa / musique)")
    s.add_argument("--articles", default=None, help="FRAMES: json {url or title: text}")
    s.add_argument("--label-gold", default=None, help="hotpotqa=hotpot_dev_distractor_v1.json: gold chunks")
    s.add_argument("--sha256", type=json.loads, default=None, help='json {"file name": "sha256"} fixed at S0')
    s.add_argument("--tokenizer", default=None)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_build_external)

    s = sub.add_parser("gen-traces")
    s.add_argument("--kind", choices=("protocol", "cot"), required=True)
    s.add_argument("--train", required=True)
    s.add_argument("--val", required=True)
    s.add_argument("--teacher", default=None)
    s.add_argument("--force-mode", choices=("teacher", "oracle"), default=None)
    s.add_argument("--protocol-fallback", default=None, help="dir with protocol traces (B1 fallback)")
    s.add_argument("--max-new-tokens", type=int, default=2048, help="CoT traces")
    s.add_argument("--pilot-only", action="store_true", help="run only the 200-question pilot (speed, gate)")
    conc(s)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_gen_traces)

    s = sub.add_parser("caps")
    s.add_argument("--traces", nargs="+", required=True, help="pilot traces (gen-traces writes pilot.jsonl)")
    s.add_argument("--tokenizer", default=None, help="student tokenizer (default: model.backbone)")
    s.add_argument("--quantile", type=float, default=0.99)
    s.add_argument("--min-reason", type=int, default=64)
    s.add_argument("--min-answer", type=int, default=16)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_caps)

    s = sub.add_parser("sft")
    s.add_argument("--system", choices=("SR", "NM", "B1"), required=True)
    s.add_argument("--train-examples", nargs="+", required=True)
    s.add_argument("--train-traces", nargs="+", required=True)
    s.add_argument("--val-examples", nargs="+", default=None)
    s.add_argument("--val-traces", nargs="+", default=None)
    s.add_argument("--model", default=None)
    s.add_argument("--init-adapter", default=None, help="ReST-EM M-step: start from (and keep training) this SFT adapter")
    s.add_argument("--all-linear", action="store_true", help="Qwen3.5-4B: LoRA on every linear layer")
    s.add_argument("--attn", default="sdpa")
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_sft)

    s = sub.add_parser("merge-adapter")
    s.add_argument("--model", default=None)
    s.add_argument("--adapter", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_merge_adapter)

    s = sub.add_parser("sample")
    s.add_argument("--system", choices=("SR", "NM", "B1"), required=True)
    s.add_argument("--data", nargs="+", required=True)
    s.add_argument("--model", default=None)
    s.add_argument("--adapter", default=None)
    s.add_argument("--seed", type=int, default=1)
    conc(s)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_sample)

    s = sub.add_parser("rest-em-select")
    s.add_argument("--system", choices=("SR", "NM", "B1"), required=True)
    s.add_argument("--data", nargs="+", required=True)
    s.add_argument("--samples", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_rest_em_select)

    s = sub.add_parser("b0-search")
    s.add_argument("--data", required=True)
    s.add_argument("--model", default=None)
    s.add_argument("--trials", type=int, required=True, help="same number of trials as SealedRead's dev runs")
    s.add_argument("--metric", default="em")
    s.add_argument("--length", type=int, nargs="*", default=None)
    s.add_argument("--noise", default=None)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--thinking", action="store_true")
    conc(s)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_b0_search)

    s = sub.add_parser("evaluate")
    s.add_argument("--system", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--model", default=None)
    s.add_argument("--adapter", default=None)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--samples", type=int, default=0, help="samples per question (default 1; --sampled: 4)")
    s.add_argument("--sampled", action="store_true",
                   help="LongBench / FRAMES protocol: 4 samples, T = eval.sampled_temperature, 10K output, 120K input")
    s.add_argument("--metric", default="em", choices=("em", "f1", "sub_em", "judge"))
    s.add_argument("--judge", default=None, help="OpenAI-compatible URL of the judge (LongBench, FRAMES)")
    s.add_argument("--judge-model", default=None)
    s.add_argument("--judge-prompt-file", default=None, help="exact LongPAS judge prompt ({question} {reference} {prediction})")
    s.add_argument("--length", type=int, nargs="*", default=None, help="keep only these target lengths")
    s.add_argument("--noise", default=None, choices=(None, "hard", "easy"))
    s.add_argument("--limit", type=int, default=0, help="number of questions (all their variants are kept)")
    s.add_argument("--tag", default=None, help="data-set tag in file names (default: data file stem)")
    s.add_argument("--name", default=None, help="system name in outputs (default: --system)")
    s.add_argument("--layout-file", default=None, help="B0 layout chosen by b0-search")
    s.add_argument("--prompt-file", default=None, help="author prompt template with {context} and {question}")
    s.add_argument("--max-new-tokens", type=int, default=0)
    conc(s)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("report")
    s.add_argument("--results", nargs="+", required=True)
    s.add_argument("--stage", default="S5", choices=("S0", "S3", "S5", "Q", "calib", "external"))
    s.add_argument("--sets", nargs="*", default=None, help="data-set tag prefixes to include")
    s.add_argument("--metric", default="em")
    s.add_argument("--main-length", type=int, default=0)
    s.add_argument("--minimal", action="store_true", help="minimal version (stopped at SFT, one seed)")
    s.add_argument("--out", default="report.md")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("analyze")
    s.add_argument("--kind", choices=("invariance", "dependency", "permutation"), required=True)
    s.add_argument("--data", nargs="+", required=True)
    s.add_argument("--transcripts", nargs="+", required=True)
    s.add_argument("--mode", choices=("sealed", "nm"), default="sealed")
    s.add_argument("--frame", choices=("compact", "full"), default="compact")
    s.add_argument("--model", default=None)
    s.add_argument("--adapter", default=None)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--out", default=None)
    s.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("info-bound")
    s.set_defaults(fn=cmd_info_bound)

    s = sub.add_parser("mde")
    s.add_argument("--d", type=float, default=0.2)
    s.set_defaults(fn=cmd_mde)

    s = sub.add_parser("smoke")
    s.add_argument("--out", default="runs/smoke")
    s.add_argument("--n-train", type=int, default=48)
    s.add_argument("--n-test", type=int, default=12)
    s.add_argument("--epochs", type=int, default=2)
    s.set_defaults(fn=cmd_smoke)

    a = p.parse_args(argv)
    cfg = build_config(a.config, a.set)
    if a.backend:
        from dataclasses import replace

        cfg = replace(cfg, model=replace(cfg.model, backend=a.backend))
    a.fn(a, cfg)


if __name__ == "__main__":
    main()
