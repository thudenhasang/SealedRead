
import pytest

from sealedread.config import LoRAConfig, RestEMConfig, SFTConfig
from sealedread.protocol.render import ID, NONE, REASON
from sealedread.protocol.transcript import Transcript
from sealedread.training.rest_em import select_samples
from sealedread.training.sft_data import build_cot_item, build_nm_item, build_sealed_item
from sealedread.training.traces import (passes_protocol_filter, protocol_to_cot, synthetic_oracle_trace)


def test_label_masks(examples, tok):
    ex = examples[0]
    tr = synthetic_oracle_trace(ex, noise_injection_prob=0.0)
    item = build_sealed_item(ex, tr, tok)
    F, R = item.sequences
    assert set(F.labels) == {NONE, ID} and set(R.labels) == {NONE, REASON}
    # F's targets decode to exactly the ID labels and </locate>
    f_txt = tok.decode([t for t, l in zip(F.ids, F.labels) if l == ID])
    for cid in tr.selected_ids:
        assert f"[[S_{cid}]]" in f_txt
    assert f_txt.count("</locate>") == tr.rounds
    r_txt = tok.decode([t for t, l in zip(R.ids, R.labels) if l == REASON])
    assert "<locate>" in r_txt and "<answer>" in r_txt and "[[S_" not in r_txt   # no ID tokens in R targets
    assert "</locate>" not in r_txt and "<knowledge>" not in r_txt
    nm = build_nm_item(ex, tr, tok).sequences[0]
    assert nm.n(ID) == F.n(ID) and nm.n(REASON) == R.n(REASON)
    cot = build_cot_item(ex, protocol_to_cot(tr), tok).sequences[0]
    assert set(cot.labels) == {NONE, REASON}


def test_trace_filter(examples):
    ex = examples[0]
    tr = synthetic_oracle_trace(ex)
    assert passes_protocol_filter(ex, tr) == (True, "ok")
    bad = Transcript(qid=ex.qid)
    bad.add_reason("x"); bad.add_answer("wrong")
    assert passes_protocol_filter(ex, bad)[0] is False
    half = Transcript(qid=ex.qid)
    g = sorted(ex.gold_ids)
    half.add_reason("x"); half.add_locate([g[0]]); half.add_knowledge([g[0]]); half.add_reason("y"); half.add_answer(ex.answer)
    assert passes_protocol_filter(ex, half)[0] is True        # Rec = 0.5 ≥ 0.5
    ex_yn = ex.__class__(**{**ex.__dict__, "answer_type": "yesno"})
    assert passes_protocol_filter(ex_yn, half)[0] is False    # yes/no requires Rec = 1


def test_rest_em_selection(examples):
    exs = {e.qid: e for e in examples[:3]}
    samples = []
    e0, e1, e2 = examples[:3]
    # e0: 4/4 pass → keep 1
    for _ in range(4):
        samples.append(synthetic_oracle_trace(e0))
    # e1: 2/4 pass, one with an extra non-gold ID (lower precision → lower F2)
    good = synthetic_oracle_trace(e1)
    noisy = synthetic_oracle_trace(e1)
    extra = next(c.cid for c in e1.chunks if c.kind == "pad")
    noisy.events[1]["ids"].append(extra)
    for t in (noisy, good):
        samples.append(t)
    for _ in range(2):
        t = Transcript(qid=e1.qid); t.add_reason("x"); t.add_answer("no idea"); samples.append(t)
    # e2: 0/4
    for _ in range(4):
        t = Transcript(qid=e2.qid); t.add_reason("x"); t.add_answer("no idea"); samples.append(t)
    sel = select_samples(exs, samples, RestEMConfig())
    kept = [(e.qid, t) for e, t in sel.kept]
    assert sum(q == e0.qid for q, _ in kept) == 1
    k1 = [t for q, t in kept if q == e1.qid]
    assert len(k1) == 2 and k1[0] is good
    assert all(q != e2.qid for q, _ in kept)
    assert sel.pass_hist == {4: 1, 2: 1, 0: 1}
    capped = select_samples(exs, samples, RestEMConfig(max_total=2))
    assert len(capped.kept) == 2 and capped.capped


def test_sft_reduces_loss(examples, tok):
    pytest.importorskip("torch")
    from sealedread.smoke import tiny_model
    from sealedread.training.sft import SFTTrainer, item_loss

    items = [build_sealed_item(e, synthetic_oracle_trace(e), tok) for e in examples[:4]]
    m = tiny_model(tok.vocab_size, seed=1)
    tr = SFTTrainer(m, SFTConfig(lr=1e-2, traces_per_step=4, max_epochs=6, warmup_steps=1, gradient_checkpointing=False,
                                 bf16=False), LoRAConfig(r=8, alpha=16), log=lambda d: None)
    before = sum(float(item_loss(tr.model, it, tr.device)[0].detach()) for it in items)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tr.train(items, None, d)
    after = sum(float(item_loss(tr.model, it, tr.device)[0].detach()) for it in items)
    assert after < before - 1.0


def test_rest_em_m_step_continues_sft_adapter(examples, tok, tmp_path):
    pytest.importorskip("torch")
    from peft import PeftModel

    from sealedread.smoke import tiny_model
    from sealedread.training.sft import SFTTrainer

    items = [build_sealed_item(e, synthetic_oracle_trace(e), tok) for e in examples[:2]]
    cfg = SFTConfig(lr=1e-3, traces_per_step=2, max_epochs=1, warmup_steps=1, gradient_checkpointing=False, bf16=False)
    t1 = SFTTrainer(tiny_model(tok.vocab_size, seed=3), cfg, LoRAConfig(r=4, alpha=8), log=lambda d: None)
    t1.train(items, None, tmp_path / "sft")
    base = tiny_model(tok.vocab_size, seed=3)
    m = PeftModel.from_pretrained(base, str(tmp_path / "sft/adapter"), is_trainable=True)
    n_trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n_trainable > 0
    t2 = SFTTrainer(m, cfg, None, log=lambda d: None)
    t2.train(items, None, tmp_path / "rest")
    assert (tmp_path / "rest/adapter/adapter_config.json").exists()
