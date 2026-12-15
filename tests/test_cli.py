import json

from sealedread.cli import main
from sealedread.data.synthetic import make_synthetic


def _to_hotpot(raws):
    rows = []
    for r in raws:
        rows.append({"_id": r.qid, "question": r.question, "answer": r.answer, "type": "bridge", "level": "hard",
                     "supporting_facts": [[t, s] for t, ss in r.supporting.items() for s in ss],
                     "context": [[d.title, d.sentences] for d in r.docs]})
    return rows


def test_prepare_and_check(tmp_path, capsys):
    tr = tmp_path / "hp_train.json"
    dv = tmp_path / "hp_dev.json"
    tr.write_text(json.dumps(_to_hotpot(make_synthetic(40, seed=1, split="train"))))
    dv.write_text(json.dumps(_to_hotpot(make_synthetic(30, seed=2, split="dev"))))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("""
data: {n_train: 10, n_val: 4, n_reserve: 4, n_dev: 4, n_test_hard: 4, n_test_easy: 4, n_counterfactual: 3}
context: {train_lengths: [1500, 2500], eval_lengths: [1500, 3000], dev_half_lengths: [1500], easy_lengths: [1500, 3000], cf_length: 3000, main_length: 3000, n_bm25_distractors: 3}
chunk: {max_tokens: 200, min_tokens: 20}
""")
    out = tmp_path / "data"
    main(["--config", str(cfg), "prepare-data", "--train", f"hotpotqa={tr}", "--dev", f"hotpotqa={dv}",
          "--tokenizer", "char", "--out", str(out)])
    counts = json.loads(capsys.readouterr().out)
    assert counts["train"] == 10 and counts["val"] == 4 and counts["test_hard"] == 8
    assert counts["test_cf"] == 3 and counts["test_easy"] == 6 and counts["dev"] == 6
    main(["info-bound"])
    main(["mde"])


def test_config_layers_and_set(tmp_path):
    from sealedread.cli import build_config

    a = tmp_path / "a.yaml"
    a.write_text("engine: {K: 2, R_max: 4}\ndata: {n_dev: 7}\n")
    b = tmp_path / "b.yaml"
    b.write_text("engine: {R_max: 5}\n")
    cfg = build_config([str(a), str(b)], ["engine.reason_cap=100", "context.easy_lengths=[32000]",
                                          "model.backend=hf"])
    assert (cfg.engine.K, cfg.engine.R_max, cfg.engine.reason_cap, cfg.data.n_dev) == (2, 5, 100, 7)
    assert tuple(cfg.context.easy_lengths) == (32000,) and cfg.model.backend == "hf"


def test_selector_rows_and_s0_report(tmp_path, capsys):
    tr = tmp_path / "hp_train.json"
    dv = tmp_path / "hp_dev.json"
    tr.write_text(json.dumps(_to_hotpot(make_synthetic(40, seed=1, split="train"))))
    dv.write_text(json.dumps(_to_hotpot(make_synthetic(30, seed=2, split="dev"))))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("""
data: {n_train: 10, n_val: 4, n_reserve: 4, n_dev: 6, n_test_hard: 4, n_test_easy: 4, n_counterfactual: 3, sources: [hotpotqa]}
context: {train_lengths: [1500, 2500], eval_lengths: [1500, 3000], dev_half_lengths: [], easy_lengths: [3000], cf_length: 3000, main_length: 3000, n_bm25_distractors: 3}
chunk: {max_tokens: 200, min_tokens: 20}
""")
    out = tmp_path / "data"
    main(["--config", str(cfg), "prepare-data", "--train", f"hotpotqa={tr}", "--dev", f"hotpotqa={dv}",
          "--tokenizer", "char", "--out", str(out)])
    capsys.readouterr()
    res = tmp_path / "res"
    for L in ("1500", "3000"):
        main(["--config", str(cfg), "evaluate", "--system", "G2-bm25", "--data", str(out / "dev.jsonl"),
              "--length", L, "--tag", f"dev_{L}", "--out", str(res)])
    files = sorted(p.name for p in res.glob("*.scores.jsonl"))
    assert files == ["G2-bm25.dev_1500.seed1.scores.jsonl", "G2-bm25.dev_3000.seed1.scores.jsonl"]
    rows = [json.loads(x) for x in (res / files[0]).read_text().splitlines()]
    assert len(rows) == 6 and all(r["set"] == "dev_1500" and 0 <= r["recall3_r1"] <= 1 for r in rows)
    rep = tmp_path / "s0.md"
    main(["--config", str(cfg), "report", "--results", str(res), "--stage", "S0", "--main-length", "3000",
          "--out", str(rep)])
    text = rep.read_text()
    assert "| Recall@3 (round 1) | 1K | 3K |" in text and "| G2-bm25 |" in text
    assert "G1: need" in text and "G2: need G2-full and G2-greedy" in text


def test_source_filter_keeps_external():
    from types import SimpleNamespace

    from sealedread.cli import _sources
    from sealedread.config import load_config

    exs = [SimpleNamespace(dataset=d) for d in ("hotpotqa", "2wiki", "musique", "memagent-hotpotqa", "frames")]
    assert len(_sources(exs, load_config())) == 5
    cfg = load_config(None, {"data": {"sources": ["hotpotqa"]}})
    assert [e.dataset for e in _sources(exs, cfg)] == ["hotpotqa", "memagent-hotpotqa", "frames"]


def test_gen_traces_pilot_only_then_resume(tmp_path, capsys, monkeypatch, tok, tiny_model):
    """--pilot-only saves the pilot and an estimate; the full run then reuses the saved pilot."""
    import sealedread.cli as cli
    from sealedread.engine.hf_backend import HFBackend

    tr = tmp_path / "hp_train.json"
    dv = tmp_path / "hp_dev.json"
    tr.write_text(json.dumps(_to_hotpot(make_synthetic(40, seed=1, split="train"))))
    dv.write_text(json.dumps(_to_hotpot(make_synthetic(30, seed=2, split="dev"))))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("""
data: {n_train: 6, n_val: 2, n_reserve: 2, n_dev: 2, n_test_hard: 2, n_test_easy: 2, n_counterfactual: 1}
context: {train_lengths: [800, 1000], eval_lengths: [1000], dev_half_lengths: [], easy_lengths: [1000], cf_length: 1000, main_length: 1000, n_bm25_distractors: 2}
chunk: {max_tokens: 200, min_tokens: 20}
engine: {R_max: 2, reason_cap: 8, answer_cap: 4}
traces: {pilot_questions: 3, n_train_traces: 5, n_val_traces: 1, max_samples_per_question: 1, pilot_gate: 0.0}
""")
    data = tmp_path / "data"
    main(["--config", str(cfg), "prepare-data", "--train", f"hotpotqa={tr}", "--dev", f"hotpotqa={dv}",
          "--tokenizer", "char", "--out", str(data)])
    built = []
    monkeypatch.setattr(cli, "_backend", lambda *a, **k: built.append(1) or HFBackend(tiny_model, tok))
    monkeypatch.setattr("sealedread.training.traces.passes_protocol_filter", lambda ex, t, thr: (True, "ok"))
    out = tmp_path / "traces"
    args = ["--config", str(cfg), "gen-traces", "--kind", "protocol", "--train", str(data / "train.jsonl"),
            "--val", str(data / "val.jsonl"), "--teacher", "x", "--out", str(out)]
    capsys.readouterr()
    main(args + ["--pilot-only"])
    printed = capsys.readouterr().out
    assert "ước tính" in printed and (out / "pilot.jsonl").exists() and not (out / "train.jsonl").exists()
    s = json.loads((out / "pilot_summary.json").read_text())
    assert s["pilot"]["questions"] == 3 and s["pilot_only"] and s["estimated_hours_for_all_traces"] is not None
    assert (out / "_progress" / "pilot.json").exists()
    main(args)
    s = json.loads((out / "summary.json").read_text())
    assert s["train"]["kept"] == 5 and s["train"]["questions"] == 5 and s["val"]["kept"] == 1 and s["mode"] == "teacher_locate"
    assert (out / "_progress" / "train.json").exists() and (out / "train.jsonl").exists()
