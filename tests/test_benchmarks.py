import json

from sealedread.eval.benchmarks import load_flat_file, split_raw_context
from sealedread.eval.judge import parse_verdict
from sealedread.config import load_config


def test_split_raw_context():
    ctx = "Passage 1:\nFilm X\nFilm X is a film by Ann.\nPassage 2:\nAnn Lee\nAnn was born in Porto. She is old."
    docs = split_raw_context(ctx)
    assert [d.title for d in docs] == ["Film X", "Ann Lee"] and len(docs[1].sentences) == 2


def test_load_flat_file(tmp_path, tok):
    rows = [{"_id": "x", "input": "Where was Ann born?", "answers": ["Porto"],
             "context": "Passage 1:\nAnn Lee\nAnn was born in Porto in 1961."}]
    p = tmp_path / "lb.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    ex = next(load_flat_file(p, tok, "longbench-hotpotqa"))
    assert ex.answer == "Porto" and ex.chunks and 1961 not in ex.ids


def test_judge_parse():
    assert parse_verdict("CORRECT") and not parse_verdict("INCORRECT") and not parse_verdict("hmm")


def test_config_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("engine:\n  K: 2\n  R_max: 5\ncontext:\n  eval_lengths: [8000, 128000]\n")
    cfg = load_config(p)
    assert cfg.engine.K == 2 and cfg.engine.R_max == 5 and cfg.context.eval_lengths == (8000, 128000)
