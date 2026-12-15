import random

import pytest

from sealedread.eval import criteria as C
from sealedread.eval.info_bound import bits_per_round, bound_table
from sealedread.eval.metrics import (exact_match, f1_score, hop_jump, is_noise_stuck, locate_prf,
                                     recall_at_3_per_round, sub_exact_match, ucr)
from sealedread.eval.stats import (DeltaCI, cluster_bootstrap_delta, holm, mde, power_for, sample_size_rule)
from sealedread.protocol.transcript import Transcript


def test_answer_metrics():
    assert exact_match("The Porto", ["porto"]) == 1.0
    assert f1_score("city of Porto", ["Porto"]) == pytest.approx(0.5)
    assert sub_exact_match("It is Porto, Portugal", ["Porto"]) == 1.0
    assert f1_score("yes", ["no"]) == 0.0


def test_locate_prf_formula():
    s = locate_prf(gold={1, 2}, also_ok={3}, selected=[1, 3, 9])
    assert s.P == pytest.approx(2 / 3) and s.R == pytest.approx(0.5)
    assert s.F2 == pytest.approx(5 * (2 / 3) * 0.5 / (4 * (2 / 3) + 0.5))


def test_info_bound_matches_appendix():
    assert bits_per_round(256, 3) == pytest.approx(21.4, abs=0.05)
    assert bits_per_round(512, 3) == pytest.approx(24.4, abs=0.05)
    totals = [r["total_bits"] for r in bound_table()]
    assert totals == [147, 171, 195, 171, 195, 219]


def test_mde_and_power_match_proposal():
    assert mde(0.2, 1000) == pytest.approx(4.0, abs=0.05)
    assert mde(0.2, 1500) == pytest.approx(3.2, abs=0.05)
    assert mde(0.2, 2000) == pytest.approx(2.8, abs=0.05)
    assert power_for(3, 0.2, 1000) == pytest.approx(0.56, abs=0.01)
    assert power_for(3, 0.2, 2000) == pytest.approx(0.85, abs=0.01)
    assert sample_size_rule(0.2) == 1500
    assert sample_size_rule(0.1) == 1000
    assert sample_size_rule(0.5) == 2000


def test_cluster_bootstrap_and_holm():
    rng = random.Random(0)
    a = {f"q{i}@{L}": float(rng.random() < 0.7) for i in range(300) for L in (8, 128)}
    b = {k: float(rng.random() < 0.5) for k in a}
    cl = {k: k.split("@")[0] for k in a}
    ci = cluster_bootstrap_delta(a, b, cl, n_boot=2000)
    assert ci.lo < ci.delta < ci.hi and ci.lo > 0 and ci.n_clusters == 300
    assert holm({"a": 0.01, "b": 0.02, "c": 0.04}) == {"a": True, "b": True, "c": True}
    assert holm({"a": 0.01, "b": 0.04, "c": 0.04}) == {"a": True, "b": False, "c": False}


def test_criteria_logic():
    good = DeltaCI(4.0, 1.0, 7.0, 1000)
    bad = DeltaCI(1.0, -2.0, 4.0, 1000)
    assert C.rq1(good, good).passed and not C.rq1(bad, good).passed
    assert not C.rq1(DeltaCI(1.5, 0.2, 3.0, 1000), good).passed   # needs ≥ +2
    assert C.rq3(good).passed and not C.rq3(bad).passed
    assert C.needs_more_seeds(bad, good, good)
    assert not C.needs_more_seeds(DeltaCI(10, 6, 14, 1), DeltaCI(10, 6, 14, 1), DeltaCI(10, 6, 14, 1))
    assert not C.s3_decision(DeltaCI(-3, -5, -1, 1), good).passed
    assert not C.s3_decision(good, DeltaCI(0, -2, 2, 1)).passed
    assert C.s3_decision(good, good).passed
    assert C.gate_q3(78.5).passed and not C.gate_q3(70.0).passed
    assert C.harness_calibration({"a": 60, "b": 70}, {"a": 63.3, "b": 67.6}).passed


def test_behaviour_metrics(examples):
    ex = examples[0]
    steps = ex.gold_steps()
    s1 = [c for c, s in steps.items() if s == 1][0]
    s2 = [c for c, s in steps.items() if s == 2][0]
    bridge = ex.hops[0].bridge
    t = Transcript(qid=ex.qid)
    t.add_reason("Look up: film")
    t.add_locate([s2])                      # step-2 chunk before the bridge was mentioned → jump
    t.add_knowledge([s2])
    t.add_reason("x")
    t.add_answer(ex.answer)
    assert hop_jump(ex, t) is True
    t2 = Transcript(qid=ex.qid)
    t2.add_reason("Look up: film")
    t2.add_locate([s1]); t2.add_knowledge([s1])
    t2.add_reason(f"The director is {bridge}.\nLook up: {bridge}")
    t2.add_locate([s2]); t2.add_knowledge([s2])
    t2.add_reason("ok"); t2.add_answer(ex.answer)
    assert hop_jump(ex, t2) is False
    assert recall_at_3_per_round(ex, t2) == [0.5, 1.0]
    assert ucr(ex, t2, True) is False          # the answer is in the pasted text
    t3 = Transcript(qid=ex.qid); t3.add_reason("x"); t3.add_answer(ex.answer)
    assert ucr(ex, t3, True) is True
    noise_city = next(c for c in ex.chunks if c.kind in ("hard", "bm25") and "born" in c.text)
    city = noise_city.text.split(" in ")[1].split(")")[0]
    t4 = Transcript(qid=ex.qid); t4.add_reason("x"); t4.add_answer(city)
    assert is_noise_stuck(ex, t4, correct=False) is True
