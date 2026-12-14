import random
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from sealedread.config import EngineConfig
from sealedread.engine.backend import ScoreRequest, TokenTrie
from sealedread.engine.hf_backend import HFBackend
from sealedread.engine.runner import run_sealedread, run_sessions
from sealedread.engine.selectors import BM25Selector, OracleSelector, ReplaySelector
from sealedread.engine.session import Session, parse_cot_answer
from sealedread.eval.analysis import id_permutation_test, invariance_test
from sealedread.protocol.prompts import encode_prompt, sealed_layout
from sealedread.protocol.render import StreamRenderer

CFG = EngineConfig(reason_cap=24, answer_cap=6, R_max=3)


@pytest.fixture()
def backend(tiny_model, tok):
    return HFBackend(tiny_model, tok)


def test_trie():
    t = TokenTrie([[1, 2, 3], [1, 2, 4], [5]])
    assert len(t) == 5 and t.ancestors(t.leaf_of[1]) == [0, 1, 3]


def test_tree_scoring_equals_sequential(backend, examples, tok):
    ex = examples[0]
    p = encode_prompt(tok, sealed_layout(), ex)
    s = backend.open_stream()
    s.extend(p.F_prefix)
    cands = [tok.encode(f" [[S_{c}]]") for c in ex.ids] + [tok.encode("</locate>")]
    backend.score_mode = "tree"
    a = backend.score([ScoreRequest(s, cands)])[0]
    backend.score_mode = "sequential"
    b = backend.score([ScoreRequest(s, cands)])[0]
    backend.score_mode = "tree"
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-4
    # the stream / cache is unchanged by scoring
    c = backend.score([ScoreRequest(s, cands[:3])])[0]
    assert max(abs(x - y) for x, y in zip(a[:3], c)) < 1e-4


@pytest.mark.parametrize("mode,frame", [("sealed", "compact"), ("sealed", "full"), ("nm", "compact")])
def test_session_grammar_and_render_consistency(backend, examples, tok, mode, frame):
    ex = examples[1]
    cfg = replace(CFG, mode=mode, frame=frame, temperature=0.9, noise_injection_prob=0.5)
    prompt = encode_prompt(tok, sealed_layout(), ex)
    s = Session(ex, prompt, backend, cfg, rng=random.Random(5))
    tr = run_sessions([s], backend)[0]
    assert tr.valid and tr.answer is not None
    seen: set[int] = set()
    for e in tr.events:
        if e["t"] == "locate":
            assert 1 <= len(e["ids"]) <= cfg.K
            assert len(set(e["ids"])) == len(e["ids"])
            assert set(e["ids"]) <= set(ex.ids) and not set(e["ids"]) & seen
        if e["t"] == "knowledge":
            pos = ex.position_of()
            assert e["ids"] == sorted(e["ids"], key=lambda i: pos[i])   # pasted in C order
            seen.update(e["ids"])
    assert tr.rounds <= cfg.R_max
    rd = StreamRenderer(tok)
    if mode == "nm":
        assert rd.render(prompt, tr, ex, "NM").ids == s.R.ids
    else:
        F = rd.render(prompt, tr, ex, "F", truncate_f_after_last_locate=False)
        R = rd.render(prompt, tr, ex, "R", frame=frame)
        assert F.ids == s.F.ids and R.ids == s.R.ids and R.positions == s.R.positions
        # the reasoning stream never contains a token of C beyond pasted text
        assert len(s.R.ids) < len(s.F.ids)
        if frame == "full":
            assert s.R.positions[len(prompt.A) + len(prompt.Q)] == len(prompt.A) + len(prompt.Q) + len(prompt.C)
        else:
            assert s.R.positions == list(range(len(s.R.ids)))


def test_greedy_id_decoding(backend, examples):
    tr = run_sealedread([examples[2]], backend, replace(CFG, id_decoding="greedy"))[0]
    assert tr.valid and all(set(r) <= set(examples[2].ids) for r in tr.locate_rounds())


def test_batched_equals_sequential(backend, examples):
    a = run_sealedread(examples[:3], backend, CFG, max_concurrent=1)
    b = run_sealedread(examples[:3], backend, CFG, max_concurrent=3)
    assert [t.qid for t in a] == [e.qid for e in examples[:3]]
    assert [t.to_dict()["events"] for t in a] == [t.to_dict()["events"] for t in b]


def test_external_selectors(backend, examples):
    ex = examples[3]
    tr = run_sealedread([ex], backend, CFG, selector=OracleSelector())[0]
    assert set(tr.selected_ids) == ex.gold_ids and tr.rounds == 2
    tr = run_sealedread([ex], backend, CFG, selector=BM25Selector())[0]
    assert tr.valid and all(len(r) == 3 for r in tr.locate_rounds())
    tr = run_sealedread([ex], backend, CFG, selector=ReplaySelector([[ex.ids[0]], [ex.ids[1]]]))[0]
    assert tr.locate_rounds() == [[ex.ids[0]], [ex.ids[1]]]


def test_invariance_sealed_exact_nm_leaks(backend, examples):
    ex = examples[4]
    tr = run_sealedread([ex], backend, CFG)[0]
    r = invariance_test(ex, tr, backend, CFG)
    assert r.max_abs_diff == 0.0 and r.passed() and r.n_positions > 0
    nm_cfg = replace(CFG, mode="nm")
    tr_nm = run_sealedread([ex], backend, nm_cfg)[0]
    r_nm = invariance_test(ex, tr_nm, backend, nm_cfg)
    assert r_nm.max_abs_diff > 1e-3 and not r_nm.passed()


def test_id_permutation_runs(backend, examples):
    trs = run_sealedread(examples[:2], backend, CFG)
    res = id_permutation_test(examples[:2], trs, backend, CFG)
    assert res["n"] == 2


def test_parse_cot_answer():
    assert parse_cot_answer("step 1 ... \nAnswer: Porto") == "Porto"
    assert parse_cot_answer("blah <answer>Lyon</answer>") == "Lyon"
    assert parse_cot_answer("nothing") is None
