"""Engine fixes: chat format from the template, token-ID reuse, forced <locate> (G1/G2), the
last-reason ablation, invariance through the real ID path, answer parsing."""
from dataclasses import replace

import pytest

from sealedread.config import EngineConfig
from sealedread.protocol.transcript import Transcript
from sealedread.engine.session import parse_cot_answer
from sealedread.protocol.prompts import ChatFormat, derive_chat_format, encode_prompt, sealed_layout
from sealedread.protocol.render import Pieces
from sealedread.tokenization import CharTokenizer, tokenizer_fingerprint

CFG = EngineConfig(reason_cap=24, answer_cap=6, R_max=3)

QWEN_LIKE = (
    "{%- for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
    "{%- endif %}")
NO_SYSTEM = (
    "{%- if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{%- endif %}"
    "{%- for m in messages %}{{ '<start_of_turn>' + m['role'] + '\\n' + m['content'] + '<end_of_turn>\\n' }}"
    "{%- endfor %}{%- if add_generation_prompt %}{{ '<start_of_turn>model\\n' }}{%- endif %}")


def _hf_tokenizer(template):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 3, "<end_of_turn>": 4,
             "hello": 5, "world": 6}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    hf = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<|endoftext|>")
    hf.chat_template = template
    return hf


# ----------------------------------------------------------------------------- chat format
def test_chat_format_from_template_thinking_flag():
    hf = _hf_tokenizer(QWEN_LIKE)
    off = derive_chat_format(hf, thinking=False)
    on = derive_chat_format(hf, thinking=True)
    assert off.source == "template"
    assert off.head == "<|im_start|>system\n"
    assert off.mid == "<|im_end|>\n<|im_start|>user\n"
    assert off.tail == "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert on.tail == "<|im_end|>\n<|im_start|>assistant\n"
    assert off.turn_end == "<|im_end|>"
    # the hand-written ChatML fallback (Qwen3-4B-Instruct-2507: no empty think block) shares the turns
    ref = ChatFormat.chatml(False)
    assert (ref.head, ref.mid) == (off.head, off.mid) and ref.tail == on.tail


def test_chat_format_without_system_role():
    hf = _hf_tokenizer(NO_SYSTEM)
    cf = derive_chat_format(hf, thinking=None)
    assert cf.source == "template-no-system"
    assert cf.head == "<start_of_turn>user\n" and cf.tail.endswith("<start_of_turn>model\n")
    assert cf.turn_end == "<end_of_turn>"


def test_hf_tokenizer_stops_and_fingerprint():
    from sealedread.tokenization import HFTokenizer

    t = HFTokenizer(_hf_tokenizer(QWEN_LIKE))
    assert {2, 3} <= t.stop_token_ids and 4 in t.stop_token_ids
    assert t.chat_format(False).tail.endswith("</think>\n\n")
    assert tokenizer_fingerprint(t) != tokenizer_fingerprint(CharTokenizer())
    assert tokenizer_fingerprint(t) == tokenizer_fingerprint(HFTokenizer(_hf_tokenizer(QWEN_LIKE)))


# ----------------------------------------------------------------------------- token-ID reuse
def test_token_ids_reused_only_for_same_tokenizer(tok):
    P = Pieces(tok)
    e = {"t": "reason", "text": "abc", "token_ids": [7, 7, 7]}
    same = Transcript(qid="q")
    same.stats["tokenizer"] = tokenizer_fingerprint(tok)
    other = Transcript(qid="q")
    other.stats["tokenizer"] = "HFTokenizer:151669:deadbeef"
    legacy = Transcript(qid="q")
    assert P.event_content(e, same) == [7, 7, 7]
    assert P.event_content(e, other) == P.content("abc")
    assert P.event_content(e, legacy) == P.content("abc")


# ----------------------------------------------------------------------------- forced locate, views
@pytest.fixture()
def rec_backend(tiny_model, tok):
    from sealedread.engine.hf_backend import HFBackend

    be = HFBackend(tiny_model, tok)
    be.log = []
    inner = be.score

    def score(reqs):
        for r in reqs:
            be.log.append((r.kind, list(r.stream.ids)))
        return inner(reqs)

    be.score = score
    return be


@pytest.mark.parametrize("mode", ["sealed", "nm"])
def test_g1_rows_paste_all_gold(rec_backend, examples, mode):
    from sealedread.engine.runner import run_sealedread
    from sealedread.engine.selectors import OracleSelector

    ex = examples[3]
    cfg = replace(CFG, mode=mode, R_max=8, force_locate="until_exhausted")
    tr = run_sealedread([ex], rec_backend, cfg, selector=OracleSelector())[0]
    assert tr.valid and set(tr.selected_ids) == ex.gold_ids
    assert tr.stats["forced_locate"] == tr.rounds
    assert not [k for k, _ in rec_backend.log if k == "decision"]     # the model never chose


def test_g2_row_single_forced_round(rec_backend, examples):
    from sealedread.engine.runner import run_sealedread
    from sealedread.eval.metrics import score_example

    ex = examples[2]
    tr = run_sealedread([ex], rec_backend, replace(CFG, force_locate="first", R_max=1))[0]
    assert tr.valid and tr.rounds == 1 and tr.stats["forced_locate"] == 1
    assert 1 <= len(tr.locate_rounds()[0]) <= CFG.K
    rec = score_example(ex, tr)
    assert rec["recall3_r1"] is not None and 0.0 <= rec["recall3_r1"] <= 1.0


def test_bad_engine_options_rejected(rec_backend, examples):
    from sealedread.engine.runner import run_sealedread

    with pytest.raises(ValueError):
        run_sealedread([examples[0]], rec_backend, replace(CFG, force_locate="always"))
    with pytest.raises(ValueError):
        run_sealedread([examples[0]], rec_backend, replace(CFG, locate_view="nothing"))


def _count(seq, sub):
    return sum(1 for i in range(len(seq) - len(sub) + 1) if seq[i:i + len(sub)] == sub)


def test_last_reason_view(rec_backend, examples, tok):
    from sealedread.engine.runner import run_sealedread

    ex = examples[1]
    p = encode_prompt(tok, sealed_layout(), ex)
    opener = Pieces(tok).reason_open()
    cfg = replace(CFG, locate_view="last_reason", force_locate="until_exhausted")
    tr = run_sealedread([ex], rec_backend, cfg)[0]
    assert tr.valid and tr.rounds >= 2
    slots = [ids for k, ids in rec_backend.log if k == "ids"]
    assert slots
    for ids in slots:
        assert ids[:len(p.F_prefix)] == p.F_prefix
        assert _count(ids[len(p.F_prefix):], opener) == 1     # only the last <reason> is visible

    rec_backend.log.clear()
    run_sealedread([ex], rec_backend, replace(cfg, locate_view="full"))
    tails = [ids[len(p.F_prefix):] for k, ids in rec_backend.log if k == "ids"]
    assert max(_count(t, opener) for t in tails) >= 2           # the full view sees every round


def test_invariance_goes_through_id_path(rec_backend, examples):
    from sealedread.engine.runner import run_sealedread
    from sealedread.eval.analysis import invariance_test

    ex = examples[4]
    tr = run_sealedread([ex], rec_backend, CFG)[0]
    r = invariance_test(ex, tr, rec_backend, CFG)
    assert r.id_path and r.id_slots > 0 and r.replay_mismatches == 0
    assert r.max_abs_diff == 0.0 and r.passed()


# ----------------------------------------------------------------------------- answer parsing
@pytest.mark.parametrize("text,want", [
    ("**Answer:** Porto", "Porto"),
    ("**Final Answer**: Porto", "Porto"),
    ("Some steps.\nThe answer is Porto.", "Porto"),
    ("<think>maybe Lyon</think>\nAnswer: Porto", "Porto"),
    ("so \\boxed{Porto}", "Porto"),
    ("Answer: the U.S.", "the U.S."),
    ("nothing", None),
    ("Answer:\n", None),
])
def test_parse_cot_answer_variants(text, want):
    assert parse_cot_answer(text) == want
