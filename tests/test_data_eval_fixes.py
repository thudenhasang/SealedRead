"""Data / retrieval / report / CLI fixes."""
import math
import random
import warnings
from collections import Counter

import pytest

from sealedread.config import TraceConfig, load_config
from sealedread.data.augment import make_counterfactual
from sealedread.data.chunking import chunk_document
from sealedread.data.pipeline import balanced_order, build_splits, train_candidates
from sealedread.data.synthetic import make_synthetic
from sealedread.data.types import GOLD, PAD, QT_NO_CONTEXT, Document
from sealedread.eval.benchmarks import label_gold, length_from_name
from sealedread.eval.report import by_system, criteria_report, s0_report, s3_report
from sealedread.eval.systems import output_stem
from sealedread.protocol.transcript import Transcript
from sealedread.retrieval.bm25 import BM25, tokenize
from sealedread.text import contains_answer
from sealedread.training.traces import _generate


# ----------------------------------------------------------------------------- chunking
def test_chunk_cap_is_strict_after_merge(tok):
    rng = random.Random(3)
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
    for trial in range(30):
        sents = [" ".join(rng.choice(words) for _ in range(rng.randint(1, 30))) + "." for _ in range(rng.randint(1, 25))]
        pieces = chunk_document(Document(title=f"T{trial}", sentences=sents), tok, max_tokens=120, min_tokens=40)
        assert all(p.n_tokens <= 120 for p in pieces)
        # a sentence longer than the cap is split over several pieces (same sent_id)
        assert sorted({s for p in pieces for s in p.sent_ids}) == list(range(len(sents)))


# ----------------------------------------------------------------------------- counterfactual
def test_counterfactual_context_has_no_original_answer(builder, raws):
    rng = random.Random(0)
    made = 0
    for raw in raws:
        cf = make_counterfactual(raw, rng)
        if cf is None:
            continue
        made += 1
        ex = builder.build(cf, 2500, "hard", rng)
        olds = cf.meta["cf_original_answers"]
        renamed = set(cf.meta["cf_original_titles"]) - {d.title for d in cf.docs}
        assert renamed   # the answer entity is a title in the synthetic data
        for c in ex.chunks:
            assert not any(contains_answer(f"{c.title} {c.text}", a) for a in olds), (c.kind, c.title)
            assert c.title not in renamed, (c.kind, c.title)   # the real documents never come back via the pool
    assert made > 0


# ----------------------------------------------------------------------------- splits
def _two_sources(n_a, n_b, seed=1, split="train"):
    rs = make_synthetic(n_a + n_b, seed=seed, split=split)
    for i, r in enumerate(rs):
        r.dataset = "hotpotqa" if i < n_a else "2wiki"
    return rs


def test_balanced_order_round_robin():
    rs = _two_sources(30, 10)
    out = balanced_order(rs, "equal", random.Random(0))
    head = [r.dataset for r in out[:20]]
    assert Counter(head) == {"hotpotqa": 10, "2wiki": 10}
    assert len(out) == 40 and {r.qid for r in out} == {r.qid for r in rs}
    with pytest.raises(ValueError):
        balanced_order(rs, "weird", random.Random(0))


def _small_cfg(**ctx):
    context = {"train_lengths": [1500, 2500], "eval_lengths": [1500, 3000], "dev_half_lengths": [1500],
               "easy_lengths": [1500, 3000], "cf_length": 3000, "main_length": 3000, "n_bm25_distractors": 3}
    context.update(ctx)
    return load_config(None, {
        "data": {"n_train": 10, "n_val": 4, "n_reserve": 4, "n_dev": 4, "n_test_hard": 4, "n_test_easy": 4,
                 "n_counterfactual": 3, "n_test_extra_main": 0, "sources": ["hotpotqa", "2wiki"],
                 "candidate_factor": 2.0},
        "context": context, "chunk": {"max_tokens": 200, "min_tokens": 20}})


def test_closed_book_restricts_splits(tok):
    cfg = _small_cfg()
    raw_train, raw_dev = _two_sources(30, 30, seed=1), _two_sources(10, 10, seed=2, split="dev")
    cands = train_candidates(raw_train, cfg)
    assert len(cands) == math.ceil((10 + 4 + 4) * 2.0)
    known = {r.qid for r in cands[::3]}
    cb = {r.qid: (r.qid in known) for r in cands}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp = build_splits(cfg, tok, raw_train, raw_dev, closed_book_correct=cb)
    root = lambda e: e.qid.split("@")[0].split("#")[0] if "#" in e.qid else e.cluster_id.split("#")[0]  # noqa: E731
    val_q = {root(e) for e in sp.val + sp.reserve}
    assert not val_q & known
    kinds = Counter()
    for e in sp.train:
        q = root(e)
        assert q in {r.qid for r in cands}
        kinds[e.qtype] += 1
        if e.qtype == QT_NO_CONTEXT:
            assert q in known
        else:
            assert q not in known, (e.qtype, e.qid)
    assert kinds[QT_NO_CONTEXT] > 0 and len(kinds) >= 2
    assert sp.info["known_closed_book"] == len(known)
    assert sp.test_cf and all(e.cluster_id in {x.cluster_id for x in sp.test_hard} for e in sp.test_cf)


def test_single_easy_length(tok):
    cfg = _small_cfg(easy_lengths=[3000])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp = build_splits(cfg, tok, _two_sources(30, 30), _two_sources(10, 10, seed=2, split="dev"))
    assert len(sp.test_easy) == cfg.data.n_test_easy
    assert {e.target_length for e in sp.test_easy} == {3000}


# ----------------------------------------------------------------------------- BM25
def _brute(docs, query, k1=1.2, b=0.75):
    toks = [tokenize(d) for d in docs]
    N = len(docs)
    avg = sum(map(len, toks)) / N
    out = {}
    q = set(tokenize(query))
    for i, t in enumerate(toks):
        tf = Counter(t)
        s, hit = 0.0, False
        for term in q:
            if tf[term]:
                hit = True
                df = sum(1 for x in toks if term in x)
                idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
                s += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(t) / avg))
        if hit:
            out[i] = s
    return out


def test_bm25_matches_brute_force():
    rng = random.Random(7)
    vocab = [f"w{i}" for i in range(40)]
    docs = [" ".join(rng.choice(vocab) for _ in range(rng.randint(3, 40))) for _ in range(120)]
    bm = BM25(docs)
    for _ in range(25):
        q = " ".join(rng.choice(vocab) for _ in range(rng.randint(1, 5)))
        ref = _brute(docs, q)
        got = bm.scores(q)
        assert set(got) == set(ref) and all(abs(got[i] - ref[i]) < 1e-9 for i in ref)
        want = sorted(ref, key=lambda i: (-ref[i], i))[:5]
        assert bm.top_k(q, 5) == want
        excl = set(want[:2])
        assert bm.top_k(q, 3, exclude=excl) == [i for i in sorted(ref, key=lambda i: (-ref[i], i)) if i not in excl][:3]
        cands = list(range(0, 120, 7))
        assert bm.rank_all(q, cands)[:3] == sorted(cands, key=lambda i: (-ref.get(i, 0.0), cands.index(i)))[:3]


# ----------------------------------------------------------------------------- external benchmarks
def test_length_from_name():
    assert length_from_name("eval_7K.json") == 7000
    assert length_from_name("hotpotqa-112k.jsonl") == 112000
    assert length_from_name("data/eval_0.5K.json") == 500
    assert length_from_name("dev.json") == 0


def test_label_gold(builder, raws):
    ex = builder.build(raws[5], 2500, "hard", random.Random(1))
    gold = set(ex.gold_ids)
    for c in ex.chunks:
        c.kind, c.step = PAD, None
    ex.question = "  " + raws[5].question.upper() + " "
    res = label_gold([ex], raws)
    assert res == {"examples": 1, "matched": 1, "labelled": 1}
    assert gold <= {c.cid for c in ex.chunks if c.kind == GOLD}
    assert ex.meta["gold_source"] == raws[5].qid


# ----------------------------------------------------------------------------- reports
def test_output_stem_unique():
    assert output_stem("SR", "test_hard", 1) == "SR.test_hard.seed1"
    assert output_stem("SR", "dev", 1) != output_stem("SR", "test_hard", 1)
    assert output_stem("G1-b'", "dev", 2) == "G1-bp.dev.seed2"


def _recs(system, vals, length=128_000, noise="hard", metric="em"):
    return [{"system": system, "qid": f"q{i}", "cluster": f"c{i // 2}", "length": length, "noise": noise,
             metric: v, "seed": 1} for i, v in enumerate(vals)]


def test_s0_report_gates():
    rng = random.Random(0)
    n = 60
    recs = _recs("G1-b", [rng.random() < 0.7 for _ in range(n)]) + \
        _recs("G1-b'", [rng.random() < 0.7 for _ in range(n)]) + \
        _recs("G1-d", [rng.random() < 0.4 for _ in range(n)])
    for L in (64_000, 128_000):
        recs += _recs("G2-full", [0.8] * n, L, metric="recall3_r1") + _recs("G2-greedy", [0.5] * n, L, metric="recall3_r1")
        recs += _recs("G2-bm25", [0.3] * n, L, metric="recall3_r1")
    text = s0_report(by_system(recs))
    assert "G1 sealing headroom" in text and "G1 frame" in text and "sample-size rule" in text
    assert "| G2-bm25 | 30.0 | 30.0 |" in text and "G2 ID decoding" in text and "→ full" in text


def test_partial_criteria_and_s3():
    recs = _recs("SR", [1, 0, 1, 1] * 10) + _recs("B1", [1, 0, 0, 1] * 10)
    text = criteria_report(by_system(recs))
    assert "missing systems" in text and "B0" in text and "discordance" in text
    assert "RQ1" not in text      # needs B0
    s3 = s3_report(by_system(recs))
    assert "missing" in s3
    s3 = s3_report(by_system(recs + _recs("B0", [0, 0, 1, 1] * 10)))
    assert "S3 decision" in s3 and "sample-size rule" in s3


# ----------------------------------------------------------------------------- traces
def test_pilot_traces_are_reused():
    from sealedread.data.types import Example

    exs = [Example(qid=f"q{i}", cluster_id=f"q{i}", question="?", answer="a", chunks=[]) for i in range(12)]
    calls = []

    def sample(ex, k):
        calls.append((ex.qid, k))
        return Transcript(qid=ex.qid)

    ok = lambda ex, tr, thr: (int(ex.qid[1:]) % 2 == 0, "ok" if int(ex.qid[1:]) % 2 == 0 else "bad")  # noqa: E731
    cfg = TraceConfig(max_samples_per_question=2)
    pilot = _generate(exs[:4], sample, ok, cfg, None, "pilot")
    assert pilot.questions_tried == 4 and len(pilot.kept) == 2 and len(calls) == 6
    calls.clear()
    run = _generate(exs, sample, ok, cfg, 5, "teacher_locate", start=pilot)
    assert [ex.qid for ex, _ in run.kept] == ["q0", "q2", "q4", "q6", "q8"]
    assert not {q for q, _ in calls} & {"q0", "q1", "q2", "q3"}          # pilot questions are not sampled again
    assert run.questions_tried == 9 and all(tr.stats["trace_mode"] for _, tr in run.kept)


def test_trace_run_resumes_after_crash(tmp_path):
    """A run stopped mid-way continues from the last saved block and ends with the same traces."""
    from sealedread.data.types import Example
    from sealedread.training.traces import TraceStore, estimate_hours

    exs = [Example(qid=f"q{i}", cluster_id=f"q{i}", question="?", answer="a", chunks=[]) for i in range(20)]
    calls = []

    def sample(ex, k):
        calls.append(ex.qid)
        tr = Transcript(qid=ex.qid)
        tr.answer = f"{ex.qid}-{k}"
        return tr

    ok = lambda ex, tr, thr: (int(ex.qid[1:]) % 3 != 0, "ok")  # noqa: E731
    cfg = TraceConfig(max_samples_per_question=2)
    full = _generate(exs, sample, ok, cfg, 10, "teacher_locate", block=4)

    store = TraceStore(tmp_path / "_progress")
    saves = []

    def save_then_crash(run):
        store.save("train", run)
        saves.append(run.questions_tried)
        if len(saves) == 2:
            raise KeyboardInterrupt                                    # power cut after the 2nd block

    with pytest.raises(KeyboardInterrupt):
        _generate(exs, sample, ok, cfg, 10, "teacher_locate", block=4, on_block=save_then_crash)
    calls.clear()
    start = store.load("train", exs)
    assert start.questions_tried == 8 and not (tmp_path / "_progress" / "train.tmp").exists()
    run = _generate(exs, sample, ok, cfg, 10, "teacher_locate", start=start, block=4, on_block=store.saver("train"))
    assert not set(calls) & {f"q{i}" for i in range(8)}               # saved questions are not sampled again
    assert [(ex.qid, tr.answer) for ex, tr in run.kept] == [(ex.qid, tr.answer) for ex, tr in full.kept]
    assert run.questions_tried == full.questions_tried and run.attempts == full.attempts
    assert store.load("train", exs).questions_tried == run.questions_tried
    # pilot time estimate: 10 questions in 1 hour, 50% pass → (3000+300)/0.5 - 10 questions
    from sealedread.training.traces import TraceRun
    p = TraceRun(attempts=15, questions_tried=10, questions_with_trace=5, seconds=3600.0)
    assert estimate_hours(p, TraceConfig()) == pytest.approx((3300 / 0.5 - 10) / 10)
    assert estimate_hours(TraceRun(), TraceConfig()) is None


def test_frames_tsv(tmp_path, tok):
    from sealedread.eval.benchmarks import _rows, build_frames_contexts, question_set

    p = tmp_path / "test.tsv"
    p.write_text("\tPrompt\tAnswer\twiki_links\n"
                 "0\tWho founded X Corp?\tAlice\t['https://en.wikipedia.org/wiki/X_Corp', "
                 "'https://en.wikipedia.org/wiki/Alice']\n")
    rows = _rows(p)
    assert rows[0]["Prompt"] == "Who founded X Corp?" and question_set([p]) == ["Who founded X Corp?"]
    arts = {"X Corp": "X Corp is a company. It was founded by Alice in 1990.", "Alice": "Alice is a person."}
    ex = next(build_frames_contexts(rows, arts, tok, max_chunk_tokens=200, min_chunk_tokens=20))
    assert ex.meta["n_articles"] == 2 and "founded by Alice" in ex.meta["raw_context"]


def test_trace_run_resumes_mid_block(tmp_path, capsys):
    """A stop inside a block keeps the samples that finished; the rerun draws only the rest."""
    from sealedread.data.types import Example
    from sealedread.training.traces import TraceStore

    exs = [Example(qid=f"q{i}", cluster_id=f"q{i}", question="?", answer="a", chunks=[]) for i in range(8)]
    calls = []

    class Sampler:
        def batch(self, exs, k, on_done=None):
            out = []
            for ex in exs:
                if crash["at"] is not None and len(calls) == crash["at"]:
                    raise KeyboardInterrupt
                calls.append((ex.qid, k))
                tr = Transcript(qid=ex.qid)
                tr.answer = f"{ex.qid}-{k}"
                out.append(tr)
                if on_done is not None:
                    on_done(tr)
            return out

    ok = lambda ex, tr, thr: (tr.answer.endswith("-1") or int(ex.qid[1:]) % 2 == 0, "ok")  # noqa: E731
    cfg = TraceConfig(max_samples_per_question=3)
    crash = {"at": None}
    full = _generate(exs, Sampler(), ok, cfg, None, "pilot", block=8)
    n_full = len(calls)

    store = TraceStore(tmp_path / "_progress")
    calls.clear()
    crash["at"] = 10                                   # stop during round 2 of the only block
    with pytest.raises(KeyboardInterrupt):
        _generate(exs, Sampler(), ok, cfg, None, "pilot", block=8, on_block=store.saver("pilot"),
                  samples=store.samples("pilot"))
    assert store.load("pilot", exs) is None            # no block finished
    first = list(calls)
    calls.clear()
    crash["at"] = None
    run = _generate(exs, Sampler(), ok, cfg, None, "pilot", block=8, on_block=store.saver("pilot"),
                    samples=store.samples("pilot"))
    assert not set(calls) & set(first)                 # finished samples are not drawn again
    assert len(first) + len(calls) == n_full
    assert [(ex.qid, tr.answer) for ex, tr in run.kept] == [(ex.qid, tr.answer) for ex, tr in full.kept]
    assert run.attempts == full.attempts and run.reject_reasons == full.reject_reasons
    assert not (tmp_path / "_progress" / "pilot.samples.json").exists()   # cleared once the block is saved
    out = capsys.readouterr().err
    assert "dùng lại 10 mẫu đã lưu" in out and "xong khối 1" in out
