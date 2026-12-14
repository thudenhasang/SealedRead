"""CPU end-to-end smoke run of the whole pipeline on synthetic data with a tiny random Qwen3.

It exercises every stage at toy scale (char tokenizer, contexts of a few thousand tokens):
data building + checks → (template) traces with noise injection → SFT LoRA for SR, NM, B1 →
evaluation of SR, NM, B0, B1, B3-BM25, SR-oracle, NM-oracle, SR-full, the three ablations and the
zero-shot gate rows G1/G2 → stage reports (S0 gates, criteria) → invariance test through the real
ID path (SR must be exactly invariant; NM shows the leak). Accuracy numbers are meaningless here;
the run checks that the system is wired correctly.
"""
from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path

from .config import EngineConfig, LoRAConfig, SealedReadConfig, SFTConfig
from .data.checks import check_hard_distractors, check_no_leak, check_support_mapping, check_surface_classifier
from .data.context_builder import ContextBuilder, DocumentPool
from .data.synthetic import make_synthetic
from .eval.analysis import invariance_test
from .eval.report import accuracy_table, by_system, criteria_report, locate_table, s0_report
from .eval.systems import SYSTEMS, evaluate, output_stem, run_system, selector_records
from .tokenization import CharTokenizer
from .training.sft import SFTTrainer
from .training.sft_data import build_cot_item, build_nm_item, build_sealed_item
from .training.traces import protocol_to_cot, synthetic_oracle_trace
from .utils import write_json, write_jsonl


def tiny_model(vocab_size: int, seed: int = 0):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=65536,
                      tie_word_embeddings=False)
    return Qwen3ForCausalLM(cfg).float().eval()


def run_smoke(out_dir: str = "runs/smoke", n_train: int = 48, n_test: int = 12, steps_epochs: int = 2,
              lengths: tuple[int, int] = (2000, 4000)) -> dict:
    from .engine.hf_backend import HFBackend

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = CharTokenizer()
    rng = random.Random(0)
    raw_train = make_synthetic(n_train + 8, seed=1, split="train")
    raw_dev = make_synthetic(n_test, seed=2, split="dev")
    kw = dict(max_chunk_tokens=200, min_chunk_tokens=20, n_bm25=3)
    tb = ContextBuilder(tok, DocumentPool.from_raw(raw_train), **kw)
    eb = ContextBuilder(tok, DocumentPool.from_raw(raw_train + raw_dev), **kw)
    train = [tb.build(r, rng.randint(1500, 2500), "hard", rng) for r in raw_train[:n_train]]
    val = [tb.build(r, 2000, "hard", rng) for r in raw_train[n_train:]]
    test = []
    for r in raw_dev:
        for L in lengths:
            test.append(eb.build(r, L, "hard", rng, qid_suffix=f"{L}-hard"))
        test.append(eb.build(r, lengths[0], "easy", rng, qid_suffix=f"{lengths[0]}-easy"))
    write_jsonl(out / "data/train.jsonl", train)
    write_jsonl(out / "data/test.jsonl", test)

    checks = [check_support_mapping(train + test), check_surface_classifier(train)] + check_no_leak(test) + \
        check_hard_distractors(test, expected_bm25=3)
    print("== data checks")
    for c in checks:
        print(" ", c)

    # traces (template oracle traces stand in for the teacher)
    tr_train = [synthetic_oracle_trace(e, random.Random(i), noise_injection_prob=0.3) for i, e in enumerate(train)]
    tr_val = [synthetic_oracle_trace(e) for e in val]
    write_jsonl(out / "traces/train.jsonl", tr_train)

    sft_cfg = SFTConfig(lr=3e-3, traces_per_step=8, max_epochs=steps_epochs, warmup_steps=2,
                        gradient_checkpointing=False, bf16=False)
    lora = LoRAConfig(r=8, alpha=16)
    models = {}
    for system, build in (("SR", build_sealed_item), ("NM", build_nm_item)):
        items = [build(e, t, tok) for e, t in zip(train, tr_train)]
        vitems = [build(e, t, tok) for e, t in zip(val, tr_val)]
        m = tiny_model(tok.vocab_size)
        trainer = SFTTrainer(m, sft_cfg, lora, log=lambda d: None)
        s = trainer.train(items, vitems, out / f"ckpt/{system}")
        print(f"== SFT {system}: steps={s['steps']} best_val_loss={s['best_val_loss']:.3f}")
        models[system] = trainer.model.eval()
    items = [build_cot_item(e, protocol_to_cot(t), tok) for e, t in zip(train, tr_train)]
    vitems = [build_cot_item(e, protocol_to_cot(t), tok) for e, t in zip(val, tr_val)]
    m = tiny_model(tok.vocab_size)
    trainer = SFTTrainer(m, sft_cfg, lora, log=lambda d: None)
    s = trainer.train(items, vitems, out / "ckpt/B1")
    print(f"== SFT B1: steps={s['steps']} best_val_loss={s['best_val_loss']:.3f}")
    models["B1"] = trainer.model.eval()
    models["base"] = tiny_model(tok.vocab_size)

    cfg = SealedReadConfig()
    cfg = replace(cfg, engine=EngineConfig(reason_cap=48, answer_cap=12, R_max=3))
    weights = {"SR": "SR", "SR-full": "SR", "SR-oracle": "SR", "B3-BM25": "SR", "NM": "NM", "NM-oracle": "NM",
               "B1": "B1", "B0": "base", "SR-Rmax1": "SR", "SR-lastreason": "SR", "SR-greedy": "SR",
               "G1-b": "base", "G1-b'": "base", "G1-d": "base", "G2-full": "base", "G2-greedy": "base"}
    recs = []
    for name, w in weights.items():
        be = HFBackend(models[w], tok)
        spec = SYSTEMS[name]
        trs = run_system(spec, test, be, cfg, max_new_tokens=96)
        rs = evaluate(spec, test, trs, out / "results", tag="test")
        valid = sum(t.valid for t in trs) / len(trs)
        print(f"== {name:10s} valid={valid:.2f} EM={sum(r['em'] for r in rs) / len(rs):.3f} "
              f"rounds={sum(t.rounds for t in trs) / len(trs):.2f} "
              f"prefill={be.stats.prefill_tokens} gen={be.stats.generated_tokens}")
        recs += rs
    recs += selector_records(SYSTEMS["G2-bm25"], test, cfg, tag="test")
    # B3 in the report = dense retriever; in the smoke run it is stood in for by BM25
    for r in recs:
        if r["system"] == "B3-BM25":
            recs.append({**r, "system": "B3"})
    bs = by_system(recs)
    report = "\n\n".join([accuracy_table(bs, "em", "hard", lengths), locate_table(bs, lengths[-1], "hard"),
                          criteria_report(bs, cfg.eval, main_length=lengths[-1], short_length=lengths[0],
                                          mid_length=lengths[0]),
                          s0_report(bs, cfg.eval, main_length=lengths[-1], g2_lengths=lengths)])
    (out / "report.md").write_text(report)
    print(report)

    # invariance test: SR exactly invariant, NM leaks
    from .utils import read_jsonl
    from .protocol.transcript import Transcript

    inv = {}
    for name, mode in (("SR", "sealed"), ("NM", "nm")):
        trs = [Transcript.from_dict(d) for d in read_jsonl(out / f"results/{output_stem(name, 'test', 1)}.transcripts.jsonl")]
        ex_by = {e.qid: e for e in test}
        t = next(t for t in trs if t.pasted_ids and t.valid)
        be = HFBackend(models[name], tok)
        r = invariance_test(ex_by[t.qid], t, be, replace(cfg.engine, mode=mode))
        inv[name] = {**r.__dict__, "passed": r.passed()}
        print(f"== invariance {name}: max|Δlogp|={r.max_abs_diff:.2e} floor={r.noise_floor:.2e} "
              f"KL={r.mean_kl:.2e} id_path={r.id_path} id_slots={r.id_slots} passed={r.passed()}")
    summary = {"checks": [str(c) for c in checks], "invariance": inv}
    write_json(out / "summary.json", summary)
    return summary
