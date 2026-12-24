"""Download helpers (offline: fake hub / fake Wikipedia) and the length of MemAgent files."""
import json
import zipfile

import pytest

from sealedread.data import fetch as F
from sealedread.data.sources import load_source


def _hf_rows(dataset):
    rows = []
    for i in range(3):
        r = {"id": f"q{i}", "question": f"Where was person {i} born?", "answer": f"City{i}", "type": "bridge",
             "supporting_facts": {"title": [f"Doc{i}", f"Doc{i}b"], "sent_id": [0, 1]},
             "context": {"title": [f"Doc{i}", f"Doc{i}b", "Noise"],
                         "sentences": [[f"Person {i} is a writer.", f"Person {i} lives in Town{i}."],
                                       [f"Town{i} is near City{i}.", f"Person {i} was born in City{i}."],
                                       ["Unrelated text.", "More text."]]}}
        if dataset == "hotpotqa":
            r["level"] = "hard"
        else:
            r["evidences"] = [[f"Person {i}", "place of birth", f"City{i}"]]
        rows.append(r)
    return rows


def test_fetch_raw_writes_official_format(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    src = tmp_path / "hub"
    src.mkdir()
    files = {}
    for name, (repo, rev, train_files, dev_files) in F.RAW_SOURCES.items():
        for f in train_files + dev_files:
            p = src / f"{name}_{f.replace('/', '_')}"
            if name == "musique":
                p.write_text(json.dumps({"id": "m1", "question": "q?", "answer": "a", "answerable": True,
                                         "paragraphs": [], "question_decomposition": []}) + "\n")
            else:
                pd.DataFrame(_hf_rows(name)).to_parquet(p)
            files[(repo, f)] = str(p)
    counts = F.fetch_raw(tmp_path / "raw", download=lambda repo, f, rev: files[(repo, f)])
    assert counts[str(tmp_path / "raw/hotpot_train_v1.1.json")] == 6          # two train shards × 3
    assert counts[str(tmp_path / "raw/2wiki/dev.json")] == 3
    assert counts[str(tmp_path / "raw/musique_ans_v1.0_dev.jsonl")] == 1
    rec = json.loads((tmp_path / "raw/hotpot_dev_distractor_v1.json").read_text())[0]
    assert rec["supporting_facts"] == [["Doc0", 0], ["Doc0b", 1]] and rec["context"][0][0] == "Doc0"
    # the new loaders read what was written
    hp = list(load_source("hotpotqa", tmp_path / "raw/hotpot_dev_distractor_v1.json", "dev"))
    wk = list(load_source("2wiki", tmp_path / "raw/2wiki/dev.json", "dev"))
    assert len(hp) == 3 and len(wk) == 3
    assert set(hp[0].supporting) == {"Doc0", "Doc0b"} and hp[0].answer == "City0"


def test_fetch_external_layout(tmp_path):
    hub = tmp_path / "hub"
    (hub / "mem" / "sub").mkdir(parents=True)
    for f in F.MEMAGENT_FILES[:4]:
        (hub / "mem" / "sub" / f).write_text("[]")
    (hub / "lb").mkdir()
    with zipfile.ZipFile(hub / "lb" / "data.zip", "w") as z:
        for t in F.LONGBENCH_TASKS + ("qasper",):
            z.writestr(f"data/{t}.jsonl", "{}\n")
    (hub / "fr").mkdir()
    (hub / "fr" / "test.tsv").write_text("Prompt\tAnswer\n")
    where = {F.MEMAGENT_REPO: hub / "mem", F.LONGBENCH_REPO: hub / "lb", F.FRAMES_REPO: hub / "fr"}
    got = F.fetch_external(tmp_path / "external", snapshot=lambda repo, pats: str(where[repo]))
    out = tmp_path / "external"
    assert sorted(p.name for p in (out / "memagent_hotpotqa").iterdir()) == sorted(F.MEMAGENT_FILES[:4])
    assert sorted(p.name for p in (out / "longbench").iterdir()) == ["2wikimqa.jsonl", "hotpotqa.jsonl", "musique.jsonl"]
    assert (out / "frames" / "test.tsv").exists() and (out / "parser_2wiki").is_dir()
    assert len(got["memagent"]) == 4


def test_frames_articles_resumable(tmp_path):
    rows = [{"Prompt": "q1", "wiki_links": "['https://en.wikipedia.org/wiki/Caf%C3%A9_Society', "
                                           "'https://en.wikipedia.org/wiki/Paris#History']"},
            {"Prompt": "q2", "wiki_links": "[]", "wikipedia_link_1": "https://en.wikipedia.org/wiki/Gone_Page",
             "wikipedia_link_2": "https://en.wikipedia.org/wiki/Paris#History"}]
    links = F.frames_links(rows)
    assert len(links) == 3 and F.title_of(links[0]) == "Café Society" and F.title_of(links[1]) == "Paris"
    asked = []

    def fake(title):
        asked.append(title)
        return None if title == "Gone Page" else f"{title} is an article."

    out = tmp_path / "articles.json"
    rep = F.fetch_frames_articles(rows, out, fetch=fake, sleep=0)
    assert rep == {"links": 3, "articles": 2, "missing": 1}
    assert json.loads((tmp_path / "articles.json.missing.json").read_text()) == [links[2]]
    asked.clear()
    F.fetch_frames_articles(rows, out, fetch=fake, sleep=0)
    assert asked == ["Gone Page"]          # only the missing one is asked again

    from sealedread.eval.benchmarks import build_frames_contexts
    from sealedread.tokenization import CharTokenizer

    ex = next(build_frames_contexts(rows, json.loads(out.read_text()), CharTokenizer(), max_chunk_tokens=200,
                                    min_chunk_tokens=20))
    assert ex.meta["n_articles"] == 2 and {c.title for c in ex.chunks} == {"Café Society", "Paris"}


def test_frames_articles_back_off_on_429(tmp_path):
    """HTTP 429 waits (Retry-After, else doubling) and retries instead of marking the article missing."""
    import urllib.error

    rows = [{"Prompt": "q", "wiki_links": "['https://en.wikipedia.org/wiki/Paris']"}]
    calls, waits = [], []

    def flaky(title):
        calls.append(title)
        if len(calls) == 1:
            raise urllib.error.HTTPError("u", 429, "Too Many Requests", {"Retry-After": "7"}, None)
        if len(calls) == 2:
            raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None)
        return "Paris is a city."

    rep = F.fetch_frames_articles(rows, tmp_path / "a.json", fetch=flaky, sleep=0, backoff=5, sleep_fn=waits.append)
    assert rep == {"links": 1, "articles": 1, "missing": 0} and waits == [7.0, 10.0]

    def gone(title):
        raise urllib.error.HTTPError("u", 404, "Not Found", {}, None)

    rep = F.fetch_frames_articles(rows, tmp_path / "b.json", fetch=gone, sleep=0, sleep_fn=waits.append)
    assert rep["missing"] == 1 and waits == [7.0, 10.0]      # other HTTP errors: no waiting


def test_memagent_length_from_measured_tokens(tmp_path, tok):
    from sealedread.eval.benchmarks import load_memagent_hotpotqa

    ctx = " ".join(f"Document {i}: " + "word " * 60 for i in range(10))     # ≈ 3,1K characters
    rows = [{"input": f"Question {i}?", "context": ctx, "answers": [f"A{i}"]} for i in range(5)]
    p = tmp_path / "eval_50.json"
    p.write_text(json.dumps(rows))
    exs = list(load_memagent_hotpotqa(p, tok, max_chunk_tokens=200, min_chunk_tokens=20))
    L = exs[0].target_length
    assert L in (3000, 4000) and all(e.target_length == L and e.qid.endswith(f"@{L}") for e in exs)
    assert exs[0].meta["length_tag"] == f"{L // 1000}K" and exs[0].cluster_id == "memagent-hotpotqa-0"
    p2 = tmp_path / "eval_7K.json"            # an explicit length in the name wins
    p2.write_text(json.dumps(rows))
    assert {e.target_length for e in load_memagent_hotpotqa(p2, tok)} == {7000}


def test_frames_context_uses_link_columns():
    from sealedread.eval.benchmarks import build_frames_contexts
    from sealedread.tokenization import CharTokenizer

    rows = [{"Prompt": "Q?", "Answer": "A", "wiki_links": "",
             "wikipedia_link_1": "https://en.wikipedia.org/wiki/Paris",
             "wikipedia_link_2": "https://en.wikipedia.org/wiki/Lyon"}]
    arts = {"https://en.wikipedia.org/wiki/Paris": "Paris is a city. It is big.",
            "https://en.wikipedia.org/wiki/Lyon": "Lyon is a city. It is old."}
    ex = next(build_frames_contexts(rows, arts, CharTokenizer()))
    assert ex.meta["n_articles"] == 2 and {c.title for c in ex.chunks} == {"Paris", "Lyon"}


def test_judge_grades_in_parallel_and_transcripts_saved_first(tmp_path, examples):
    import threading

    from sealedread.eval.systems import SYSTEMS, evaluate
    from sealedread.protocol.transcript import Transcript

    seen = set()

    class Judge:
        workers = 4

        def grade(self, q, ref, pred):
            seen.add(threading.get_ident())
            return pred == "yes"

    trs = []
    for i, ex in enumerate(examples[:6]):
        t = Transcript(qid=ex.qid, system="B0")
        t.answer = "yes" if i % 2 == 0 else "no"
        trs.append(t)
    recs = evaluate(SYSTEMS["B0"], examples[:6], trs, out_dir=tmp_path, judge=Judge(), tag="x")
    assert [r["judge"] for r in recs] == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    assert (tmp_path / "B0.x.seed1.transcripts.jsonl").exists() and (tmp_path / "B0.x.seed1.scores.jsonl").exists()

    class Broken:
        def grade(self, *a):
            raise RuntimeError("judge down")

    with pytest.raises(RuntimeError):
        evaluate(SYSTEMS["B0"], examples[:6], trs, out_dir=tmp_path / "b", judge=Broken(), tag="x")
    assert (tmp_path / "b" / "B0.x.seed1.transcripts.jsonl").exists()
