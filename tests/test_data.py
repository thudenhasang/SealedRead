import json
import random

from sealedread.data.checks import check_hard_distractors, check_no_leak, check_support_mapping
from sealedread.data.chunking import chunk_document
from sealedread.data.ids import assign_ids, numbers_in_text
from sealedread.data.leakage import leaks_answer, remove_overlapping
from sealedread.data.augment import compose_train_mix, make_counterfactual
from sealedread.data.sources import load_2wiki, load_hotpotqa, load_musique
from sealedread.data.types import BM25_NOISE, GOLD, HARD, PAD, Document, Example
from sealedread.text import contains_answer


def test_chunking_respects_cap_and_merges_small(tok):
    sents = ["Short one."] + ["This sentence has quite a few words in it to fill the chunk up nicely."] * 12 + ["Tiny."]
    doc = Document(title="T", sentences=sents)
    pieces = chunk_document(doc, tok, max_tokens=200, min_tokens=32)
    assert all(p.n_tokens <= 200 + 40 for p in pieces)        # merge may exceed slightly, never by much
    assert all(p.n_tokens >= 32 for p in pieces) or len(pieces) == 1
    covered = sorted(s for p in pieces for s in p.sent_ids)
    assert covered == list(range(len(sents)))


def test_long_sentence_split(tok):
    doc = Document(title="T", sentences=["word " * 400])
    pieces = chunk_document(doc, tok, max_tokens=100, min_tokens=10)
    assert len(pieces) >= 4 and all(p.n_tokens <= 100 for p in pieces)


def test_ids_avoid_numbers_and_are_distinct():
    texts = ["born in 1961 in Porto", "has 23 chapters and 4500 pages"]
    banned = numbers_in_text(texts)
    assert {1961, 23, 4500} <= banned
    ids = assign_ids(500, texts, random.Random(0))
    assert len(set(ids)) == 500 and not set(ids) & banned
    assert all(1 <= i <= 9999 for i in ids)


def test_context_builder_hard_and_easy(builder, raws, tok):
    r = raws[0]
    ex = builder.build(r, 3000, "hard", random.Random(0))
    kinds = {c.kind for c in ex.chunks}
    assert GOLD in kinds and HARD in kinds and BM25_NOISE in kinds
    assert len(ex.gold_ids) == 2
    assert set(ex.gold_steps().values()) == {1, 2}
    assert ex.meta["context_tokens"] >= 3000 * 0.9
    assert len(set(ex.ids)) == len(ex.ids)
    assert set(ex.gold_bm25_rank) == ex.gold_ids
    for c in ex.chunks:
        if c.kind in (HARD, BM25_NOISE, PAD):
            assert not contains_answer(c.text, r.answer)
    easy = builder.build(r, 3000, "easy", random.Random(0))
    assert {c.kind for c in easy.chunks} <= {GOLD, PAD, "also_ok", "other"}
    # serialisation round trip
    ex2 = Example.from_dict(json.loads(json.dumps(ex.to_dict())))
    assert ex2.gold_ids == ex.gold_ids and ex2.context_text() == ex.context_text()


def test_pretraining_checks(examples):
    assert check_support_mapping(examples).passed
    assert all(c.passed for c in check_no_leak(examples))
    assert all(c.passed for c in check_hard_distractors(examples, expected_bm25=3))


def test_leak_rules():
    assert leaks_answer("He was born in Porto.", "Porto", "entity")
    assert not leaks_answer("Yes, it is.", "yes", "yesno")
    assert not leaks_answer("Portobello road", "Porto", "entity")


def test_counterfactual_rewrites_consistently(raws):
    cf = make_counterfactual(raws[0], random.Random(0))
    assert cf is not None and cf.answer != raws[0].answer
    gold_text = " ".join(d.text for d in cf.docs if d.title in cf.supporting)
    assert cf.answer in gold_text and raws[0].answer not in gold_text
    assert set(cf.supporting) == {t for h in cf.hops for t in h.doc_titles}


def test_train_mix(raws):
    cb = {r.qid: (i % 5 == 0) for i, r in enumerate(raws)}
    mix = compose_train_mix(raws, 20, {"multihop": 0.5, "paraphrase": 0.15, "counterfactual": 0.15,
                                        "many_passages": 0.1, "no_context": 0.1}, random.Random(0), cb)
    assert len(mix) == 20
    assert sum(r.qtype == "no_context" for r in mix) == 2
    assert all(not cb.get(r.qid, False) for r in mix if r.qtype != "no_context")


def test_external_overlap_removed(raws):
    kept, n = remove_overlapping(raws, [raws[0].question.upper() + "  "])
    assert n == 1 and len(kept) == len(raws) - 1


def test_loaders(tmp_path):
    hp = [{"_id": "a1", "question": "Where was the director of Film X born?", "answer": "Porto", "type": "bridge",
           "level": "hard", "supporting_facts": [["Film X", 0], ["Ann Lee", 0]],
           "context": [["Film X", ["Film X is directed by Ann Lee.", "It is long."]],
                       ["Ann Lee", ["Ann Lee was born in Porto."]], ["Other", ["Nothing here."]]]}]
    p = tmp_path / "hp.json"
    p.write_text(json.dumps(hp))
    r = next(load_hotpotqa(p, "train"))
    assert [h.doc_titles for h in r.hops] == [["Film X"], ["Ann Lee"]] and r.hops[0].bridge == "Ann Lee"

    w = [{"_id": "b1", "question": "Who is the father of the director of Film Y?", "answer": "Bob", "type": "compositional",
          "supporting_facts": [["Film Y", 0], ["Cid", 0]], "evidences": [["Film Y", "director", "Cid"], ["Cid", "father", "Bob"]],
          "context": [["Film Y", ["Film Y is by Cid."]], ["Cid", ["Cid's father is Bob."]]]}]
    p2 = tmp_path / "w.json"
    p2.write_text(json.dumps(w))
    r2 = next(load_2wiki(p2, "train"))
    assert [h.doc_titles for h in r2.hops] == [["Film Y"], ["Cid"]]

    m = {"id": "c1", "question": "q?", "answer": "Z", "answer_aliases": ["z"], "answerable": True,
         "paragraphs": [{"idx": 0, "title": "A", "paragraph_text": "A is B. Next.", "is_supporting": True},
                        {"idx": 1, "title": "B", "paragraph_text": "B is Z.", "is_supporting": True},
                        {"idx": 2, "title": "A", "paragraph_text": "Dup.", "is_supporting": False}],
         "question_decomposition": [{"id": 1, "question": "a?", "answer": "B", "paragraph_support_idx": 0},
                                    {"id": 2, "question": "b?", "answer": "Z", "paragraph_support_idx": 1}]}
    p3 = tmp_path / "m.jsonl"
    p3.write_text(json.dumps(m) + "\n")
    r3 = next(load_musique(p3, "train"))
    assert r3.hops[1].doc_titles == ["B"] and len({d.title for d in r3.docs}) == 3 and r3.supporting["A"] == [0, 1]


def test_hard_distractor_check_pools_random_train_lengths():
    """Train lengths are drawn from a range: one miss among 200 must not fail a one-example bucket."""
    from sealedread.data.types import Chunk

    def ex(i, L, ok=True):
        chunks = [Chunk(cid=1, title="g", text="gold", doc_id="g", kind=GOLD)]
        chunks += [Chunk(cid=10 + k, title=f"b{k}", text="x", doc_id=f"b{k}", kind=BM25_NOISE) for k in range(8)]
        if ok:
            chunks.append(Chunk(cid=99, title="h", text="y", doc_id="h", kind=HARD))
        return Example(qid=f"q{i}", cluster_id=f"q{i}", question="?", answer="a", chunks=chunks, target_length=L)

    rng = random.Random(0)
    train = [ex(i, rng.randint(16000, 24000), ok=i != 0) for i in range(200)]
    evals = [ex(1000 + i, 32000, ok=i != 0) for i in range(50)]
    res = {r.name: r for r in check_hard_distractors(train + evals)}
    assert res["(5) hard-distractor design @ train-range/hard"].passed       # 199/200 = 0.995
    assert not res["(5) hard-distractor design @ 32000/hard"].passed           # 49/50 = 0.98: eval lengths stay strict
    assert len(res) == 2
