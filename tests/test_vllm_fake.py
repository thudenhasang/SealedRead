"""The vLLM backend against a fake ``vllm`` module that runs the tiny HF model.

No GPU is needed: the fake ``LLM.generate`` computes everything with full forward passes, and the
three ``SamplingParams`` variants mimic vLLM >= 0.31 (prompt_logprob_start), 0.20–0.30
(logprob_token_ids only) and older releases. Scores of every method must equal the exact HF tree
scores, and the new method must only ask for the candidate rows (the rest comes from the cache).
"""
import dataclasses
import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from sealedread.config import EngineConfig  # noqa: E402
from sealedread.engine.backend import ScoreRequest, TokenTrie  # noqa: E402
from sealedread.engine.hf_backend import HFBackend  # noqa: E402
from sealedread.engine.runner import run_sealedread, suggest_concurrency  # noqa: E402
from sealedread.factory import adapter_needs_merge  # noqa: E402
from sealedread.protocol.prompts import encode_prompt, sealed_layout  # noqa: E402

CFG = EngineConfig(reason_cap=24, answer_cap=6, R_max=3)

_BASE = [("max_tokens", int, 16), ("temperature", float, 1.0), ("top_p", float, 1.0), ("seed", object, None),
         ("stop", object, None), ("stop_token_ids", object, None), ("include_stop_str_in_output", bool, False),
         ("skip_special_tokens", bool, True), ("prompt_logprobs", object, None), ("logprobs", object, None)]
_EXTRA = {
    "new": [("logprob_token_ids", object, None), ("prompt_logprob_start", object, None),
            ("skip_reading_prefix_cache", object, None)],
    "mid": [("logprob_token_ids", object, None)],
    "old": [],
}


def _sampling_params(variant):
    fields = [(n, t, dataclasses.field(default=d)) for n, t, d in _BASE + _EXTRA[variant]]
    return dataclasses.make_dataclass(f"SamplingParams_{variant}", fields)


class _Logprob:
    def __init__(self, v):
        self.logprob = v


class FakeLLM:
    def __init__(self, model, tok):
        self.model, self.tok = model, tok
        self.calls: list[tuple[list[int], object]] = []
        cache = types.SimpleNamespace(num_gpu_blocks=100, block_size=16)
        self.llm_engine = types.SimpleNamespace(vllm_config=types.SimpleNamespace(cache_config=cache))
        self._memo: dict[tuple, torch.Tensor] = {}
        self.truncate_plp = False   # True: prompt_logprobs begins at prompt_logprob_start (other vLLM builds)

    def _logp(self, ids):
        key = tuple(ids)
        if key not in self._memo:
            with torch.no_grad():
                out = self.model(torch.tensor([ids])).logits[0].float()
            self._memo[key] = out.log_softmax(-1)
        return self._memo[key]

    def get_metrics(self):
        return []

    def generate(self, prompts, params, use_tqdm=False, lora_request=None):
        if not isinstance(params, list):
            params = [params] * len(prompts)
        return [self._one(list(p["prompt_token_ids"]), sp) for p, sp in zip(prompts, params)]

    def _one(self, ids, sp):
        self.calls.append((ids, sp))
        plp = None
        if sp.prompt_logprobs is not None:
            lp = self._logp(ids)
            start = getattr(sp, "prompt_logprob_start", None)
            plp = [None]
            for j in range(1, len(ids)):
                plp.append(None if start is not None and j <= start else {ids[j]: _Logprob(float(lp[j - 1, ids[j]]))})
            if self.truncate_plp and start is not None:
                plp = plp[start + 1:]
        wanted = getattr(sp, "logprob_token_ids", None)
        if wanted:
            last = self._logp(ids)[-1]
            out = types.SimpleNamespace(token_ids=[int(last.argmax())],
                                        logprobs=[{t: _Logprob(float(last[t])) for t in wanted}])
            return types.SimpleNamespace(prompt_token_ids=ids, prompt_logprobs=plp, outputs=[out])
        gen: list[int] = []
        stop_ids = set(sp.stop_token_ids or [])
        for _ in range(sp.max_tokens):
            t = int(self._logp(ids + gen)[-1].argmax())
            gen.append(t)
            if t in stop_ids:
                break
            if sp.stop and any(s in self.tok.decode(gen) for s in sp.stop):
                break
        return types.SimpleNamespace(prompt_token_ids=ids, prompt_logprobs=plp,
                                     outputs=[types.SimpleNamespace(token_ids=gen, logprobs=None)])


@pytest.fixture()
def fake_vllm(monkeypatch):
    def install(variant):
        mod = types.ModuleType("vllm")
        mod.SamplingParams = _sampling_params(variant)
        mod.LLM = None
        inputs = types.ModuleType("vllm.inputs")
        inputs.TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}
        mod.inputs = inputs
        monkeypatch.setitem(sys.modules, "vllm", mod)
        monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)
        return mod
    return install


def _backend(variant, fake_vllm, tiny_model, tok):
    fake_vllm(variant)
    from sealedread.engine.vllm_backend import VLLMBackend

    llm = FakeLLM(tiny_model, tok)
    return VLLMBackend("fake", tokenizer=tok, llm=llm), llm


def test_pick_score_method(fake_vllm):
    from sealedread.engine.vllm_backend import pick_score_method

    assert pick_score_method(_sampling_params("new")) == "prompt_logprob_start"
    assert pick_score_method(_sampling_params("mid")) == "trie"
    with pytest.warns(UserWarning):
        assert pick_score_method(_sampling_params("old")) == "prompt_logprobs"
    with pytest.raises(ValueError):
        pick_score_method(_sampling_params("mid"), "prompt_logprob_start")
    assert pick_score_method(_sampling_params("new"), "trie") == "trie"


@pytest.mark.parametrize("variant,method", [("new", "prompt_logprob_start"), ("mid", "trie"),
                                            ("old", "prompt_logprobs")])
def test_scores_equal_hf(variant, method, fake_vllm, tiny_model, tok, examples):
    import warnings

    ex = examples[0]
    p = encode_prompt(tok, sealed_layout(), ex)
    cands = [tok.encode(f" [[S_{c}]]") for c in ex.ids] + [tok.encode("</locate>")]
    hf = HFBackend(tiny_model, tok)
    s = hf.open_stream()
    s.extend(p.F_prefix)
    ref = hf.score([ScoreRequest(s, cands)])[0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        be, llm = _backend(variant, fake_vllm, tiny_model, tok)
    assert be.score_method == method
    got = be.score([ScoreRequest(s, cands)])[0]
    assert max(abs(a - b) for a, b in zip(ref, got)) < 1e-3
    assert [int(x) for x in sorted(range(len(ref)), key=ref.__getitem__)] == \
        [int(x) for x in sorted(range(len(got)), key=got.__getitem__)]

    n = len(p.F_prefix)
    if method == "prompt_logprob_start":
        assert len(llm.calls) == len(cands) and be.stats.reprefills == 0
        for ids, sp in llm.calls:
            # rows before the start come from the prefix cache: only the candidate rows are computed
            assert sp.prompt_logprob_start == n - 1 and sp.skip_reading_prefix_cache is False
            assert len(ids) - sp.prompt_logprob_start <= max(len(c) for c in cands) + 1
    elif method == "trie":
        trie = TokenTrie(cands)
        internal = 1 + sum(1 for i in range(len(trie)) if trie.children[i])
        assert len(llm.calls) == internal and be.stats.reprefills == 0
        assert all(sp.prompt_logprobs is None and sp.max_tokens == 1 for _, sp in llm.calls)
    else:
        assert be.stats.reprefills == len(cands) and be.stats.reprefill_tokens == n * len(cands)


@pytest.mark.parametrize("variant", ["new", "mid"])
def test_session_on_vllm_equals_hf(variant, fake_vllm, tiny_model, tok, examples):
    ex = examples[2]
    ref = run_sealedread([ex], HFBackend(tiny_model, tok), CFG)[0]
    be, _ = _backend(variant, fake_vllm, tiny_model, tok)
    got = run_sealedread([ex], be, CFG, max_concurrent=4)[0]
    assert got.valid and got.to_dict()["events"] == ref.to_dict()["events"]


def test_full_frame_needs_hf(fake_vllm, tiny_model, tok, examples):
    from dataclasses import replace

    be, _ = _backend("new", fake_vllm, tiny_model, tok)
    with pytest.raises(NotImplementedError):
        run_sealedread([examples[0]], be, replace(CFG, frame="full"))


def test_concurrency_from_kv_capacity(fake_vllm, tiny_model, tok):
    be, _ = _backend("new", fake_vllm, tiny_model, tok)
    assert be.kv_capacity_tokens() == 1600
    assert suggest_concurrency(be, tokens_per_session=400) == 3          # 0.85 × 1600 / 400
    assert suggest_concurrency(be, tokens_per_session=400, requested=2) == 2
    assert suggest_concurrency(HFBackend(tiny_model, tok), tokens_per_session=400, requested=64) == 1
    assert be.extra_stats()["score_method"] == "prompt_logprob_start"


def test_adapter_needs_merge(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    (a / "adapter_config.json").write_text(json.dumps({"target_modules": ["q_proj", "v_proj", "down_proj"]}))
    assert not adapter_needs_merge(str(a))
    (a / "adapter_config.json").write_text(json.dumps({"target_modules": ["q_proj", "in_proj_qkvz"]}))
    assert adapter_needs_merge(str(a))
    (a / "adapter_config.json").write_text(json.dumps({"target_modules": "all-linear"}))
    assert adapter_needs_merge(str(a))
    assert not adapter_needs_merge(None)


def test_prompt_logprobs_list_from_start_row(fake_vllm, tiny_model, tok, examples):
    """Same scores whether vLLM returns the full prompt-logprob list or only the rows from the start row."""
    ex = examples[0]
    p = encode_prompt(tok, sealed_layout(), ex)
    cands = [tok.encode(f" [[S_{c}]]") for c in ex.ids] + [tok.encode("</locate>")]
    be, llm = _backend("new", fake_vllm, tiny_model, tok)
    s = be.open_stream()
    s.extend(p.F_prefix)
    full = be.score([ScoreRequest(s, cands)])[0]
    llm.truncate_plp = True
    short = be.score([ScoreRequest(s, cands)])[0]
    assert max(abs(a - b) for a, b in zip(full, short)) < 1e-6


def test_concurrency_unknown_capacity_is_conservative():
    class NoCap:
        batches_requests = True

        def kv_capacity_tokens(self):
            return None

    assert suggest_concurrency(NoCap(), tokens_per_session=158_000) == 2       # 128K sessions: 0.85 × 400K
    assert suggest_concurrency(NoCap(), tokens_per_session=10_000) == 34


def test_vllm_max_len_capped_at_model_limit(tmp_path):
    from sealedread.config import SealedReadConfig
    from sealedread.factory import native_max_len, vllm_max_len

    m = tmp_path / "m"
    m.mkdir()
    cfg = {"model_type": "qwen3", "max_position_embeddings": 40960, "vocab_size": 64, "hidden_size": 16,
           "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
           "head_dim": 8}
    (m / "config.json").write_text(json.dumps(cfg))
    c = SealedReadConfig()
    assert native_max_len(str(m)) == 40960
    with pytest.warns(UserWarning):
        assert vllm_max_len(c, str(m)) == 40960
    cfg["rope_scaling"] = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
    (m / "config.json").write_text(json.dumps(cfg))
    assert native_max_len(str(m)) is None and vllm_max_len(c, str(m)) == c.model.max_model_len
    assert vllm_max_len(c, str(tmp_path / "missing")) == c.model.max_model_len


def test_vllm_engine_args_reach_llm(fake_vllm, monkeypatch):
    """``--set model.vllm_engine_args={...}`` ends up in the LLM() call (KV FP8, CPU offload on 24 GB cards)."""
    from sealedread.cli import _parse_set
    from sealedread.config import load_config
    from sealedread.factory import make_backend

    fake_vllm("new")
    seen = {}

    class Stop(Exception):
        pass

    def llm(**kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(sys.modules["vllm"], "LLM", llm, raising=False)
    cfg = load_config(overrides=_parse_set(["model.vllm_engine_args={kv_cache_dtype: fp8, cpu_offload_gb: 14}"]))
    with pytest.raises(Stop):
        make_backend(cfg, "missing-model", backend="vllm")
    assert seen["kv_cache_dtype"] == "fp8" and seen["cpu_offload_gb"] == 14 and seen["enable_prefix_caching"]


def _engine_args_cls():
    return dataclasses.make_dataclass("EngineArgs", [("prefix_match_unit", object, dataclasses.field(default=None)),
                                                     ("enable_mamba_shared_prefix_checkpoint", bool,
                                                      dataclasses.field(default=False))])


@pytest.mark.parametrize("layer_types,user,expect", [
    (["linear_attention", "full_attention"], {}, {"prefix_match_unit": 16, "enable_mamba_shared_prefix_checkpoint": True}),
    (["linear_attention", "full_attention"], {"prefix_match_unit": 64},
     {"prefix_match_unit": 64, "enable_mamba_shared_prefix_checkpoint": True}),
    (["full_attention"], {}, {}),
])
def test_hybrid_model_gets_fine_prefix_matching(layer_types, user, expect, fake_vllm, monkeypatch, tmp_path):
    """Hybrid backbones cache prefixes per 576–832-token block; ID scoring needs finer cache hits."""
    from sealedread.engine.vllm_backend import VLLMBackend

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": len(layer_types),
                                                       "layer_types": layer_types}))
    fake_vllm("new")
    monkeypatch.setattr(sys.modules["vllm"], "EngineArgs", _engine_args_cls(), raising=False)
    seen = {}

    class Stop(Exception):
        pass

    def llm(**kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(sys.modules["vllm"], "LLM", llm, raising=False)
    with pytest.raises(Stop):
        VLLMBackend(str(tmp_path), extra_engine_args=user)
    got = {k: seen[k] for k in ("prefix_match_unit", "enable_mamba_shared_prefix_checkpoint") if k in seen}
    assert got == expect
