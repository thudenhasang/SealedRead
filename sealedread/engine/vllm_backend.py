"""Production backend on stock vLLM (no kernel changes).

Both streams are ordinary causal sequences, so the engine is just an orchestrator around
vLLM: requests from many concurrent sessions are batched into one ``LLM.generate`` call,
and automatic prefix caching keeps the shared prefix [A][Q][C] of F (and the reasoning
stream R) resident across rounds. The scheduler pins the prefixes of running questions by
bounding the number of concurrent sessions (``max_concurrent`` in the runner, chosen from the
KV-cache capacity by ``suggest_concurrency``) so the batch fits in memory.

Scoring (ID slots and the <locate>/<answer> decision) must *reuse* the cached prefix: a 128K
prefix re-prefilled for each of ~1,000 candidate IDs would cost more than the whole run.
Note that vLLM turns prefix-cache *reads off* for any request with ``prompt_logprobs`` unless
told otherwise (``skip_reading_prefix_cache`` defaults to True). Three methods, picked
automatically from the installed vLLM:

``prompt_logprob_start`` (vLLM ≥ 0.31)
    one prompt ``stream + candidate`` per candidate with ``prompt_logprobs=0``,
    ``prompt_logprob_start = len(stream) - 1`` and ``skip_reading_prefix_cache=False``: rows
    before the start are read from the prefix cache, only the candidate tokens are computed.
``trie`` (vLLM ≥ 0.20, has ``logprob_token_ids``)
    walk the token trie of the candidates: every internal node is one generation request
    ``stream + path`` with ``max_tokens=1`` and ``logprob_token_ids = children``; ordinary
    generation requests read the prefix cache. log p(candidate) = sum over its path.
``prompt_logprobs`` (older vLLM)
    the old path; it re-prefills the whole stream for every candidate. A warning is raised —
    upgrade vLLM before S0.

Hybrid backbones (Qwen3.5 / Qwen3.6: Gated DeltaNet + attention) keep prefix-cache states only per
physical block, which vLLM sizes to the Mamba state (576 tokens for the 2B, 832 for the 27B teacher).
Every candidate then re-prefills the tail of the stream after the last block boundary (about half a
block, i.e. ~400 tokens attending over 128K) before its own ~8 tokens, for each of ~1,000 IDs per slot:
this dominated S1. For such models the backend sets a finer ``prefix_match_unit`` (cache hits land on
16-token boundaries) and ``enable_mamba_shared_prefix_checkpoint`` (a state is kept where sibling
candidates branch off), unless ``extra_engine_args`` sets them. Scores stay the same up to vLLM's
batch-order noise (measured with scripts/bench_id_scoring.py).

Position gaps (full frame) are not supported here — use the HF backend for SR-full / G1-b′.
For hybrid backbones (Qwen3.5) check at S0 whether the installed vLLM caches prefixes for
Gated DeltaNet layers; the hit rate is reported by ``prefix_cache_stats``.
"""
from __future__ import annotations

import inspect
import warnings
from typing import Any

from ..tokenization import Tokenizer, stop_token_ids
from .backend import Backend, GenerateRequest, ScoreRequest, Stream, TokenTrie

SCORE_METHODS = ("auto", "prompt_logprob_start", "trie", "prompt_logprobs")


def _param_names(cls) -> set[str]:
    names: set[str] = set(getattr(cls, "__struct_fields__", ()) or ())
    names |= set(getattr(cls, "__dataclass_fields__", {}) or {})
    try:
        names |= set(inspect.signature(cls).parameters)
    except (TypeError, ValueError):
        pass
    return names


def pick_score_method(sampling_params_cls, requested: str = "auto") -> str:
    names = _param_names(sampling_params_cls)
    if requested != "auto":
        if requested == "prompt_logprob_start" and "prompt_logprob_start" not in names:
            raise ValueError("this vLLM has no prompt_logprob_start (needs vLLM >= 0.31)")
        if requested == "trie" and "logprob_token_ids" not in names:
            raise ValueError("this vLLM has no logprob_token_ids")
        return requested
    if "prompt_logprob_start" in names and "skip_reading_prefix_cache" in names:
        return "prompt_logprob_start"
    if "logprob_token_ids" in names:
        return "trie"
    warnings.warn("installed vLLM supports neither prompt_logprob_start nor logprob_token_ids: every ID "
                  "candidate re-prefills the whole stream (very slow at 128K). Upgrade vLLM (>= 0.31).")
    return "prompt_logprobs"


# finest hit boundary that divides every hybrid block size vLLM picks (multiples of 16); the teacher
# block is 832 tokens, so 64 also works there and hashes less (set it via vllm_engine_args)
HYBRID_PREFIX_MATCH_UNIT = 16


def is_hybrid_model(model: str) -> bool:
    """True for backbones with linear-attention (Gated DeltaNet) layers, read from the HF config."""
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model)
    except Exception:  # noqa: BLE001 - unknown or offline model: keep vLLM defaults
        return False
    text = getattr(cfg, "text_config", None) or cfg
    return "linear_attention" in (getattr(text, "layer_types", None) or ())


def hybrid_cache_args(engine_args_cls) -> dict[str, Any]:
    """Engine arguments that let ID candidates hit the prefix cache near the end of the stream."""
    names = _param_names(engine_args_cls) if engine_args_cls is not None else set()
    out: dict[str, Any] = {}
    if "prefix_match_unit" in names:
        out["prefix_match_unit"] = HYBRID_PREFIX_MATCH_UNIT
        if "enable_mamba_shared_prefix_checkpoint" in names:
            out["enable_mamba_shared_prefix_checkpoint"] = True
    return out


def _lp(entry, token: int) -> float:
    v = entry[token]
    return float(getattr(v, "logprob", v))


class VLLMBackend(Backend):
    supports_position_gaps = False
    batches_requests = True

    def __init__(self, model: str, tokenizer: Tokenizer | None = None, max_model_len: int = 262_144,
                 gpu_memory_utilization: float = 0.90, tensor_parallel_size: int = 1, dtype: str = "bfloat16",
                 enable_lora: bool = False, lora_path: str | None = None, max_lora_rank: int = 64,
                 extra_engine_args: dict[str, Any] | None = None, score_method: str = "auto",
                 llm=None) -> None:
        super().__init__()
        from vllm import SamplingParams

        if llm is None:
            from vllm import LLM

            # disable_log_stats=False: offline LLM() turns stat collection off by default, and then
            # get_metrics() has no prefix-cache counters (the S0v check needs the hit rate)
            args = dict(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                        tensor_parallel_size=tensor_parallel_size, dtype=dtype, enable_prefix_caching=True,
                        disable_log_stats=False)
            if enable_lora or lora_path:
                args.update(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=1)
            args.update(extra_engine_args or {})
            if is_hybrid_model(model):
                import vllm

                for k, v in hybrid_cache_args(getattr(vllm, "EngineArgs", None)).items():
                    args.setdefault(k, v)
            llm = LLM(**args)
        self.llm = llm
        self.lora_request = None
        if lora_path:
            from vllm.lora.request import LoRARequest

            self.lora_request = LoRARequest("sealedread", 1, lora_path)
        if tokenizer is None:
            from ..tokenization import HFTokenizer

            tokenizer = HFTokenizer(self.llm.get_tokenizer())
        self.tokenizer = tokenizer
        self.score_method = pick_score_method(SamplingParams, score_method)
        self._sp_names = _param_names(SamplingParams)

    # ------------------------------------------------------------------ helpers
    def _check(self, stream: Stream) -> None:
        if stream.has_gap:
            raise NotImplementedError("position gaps (full frame) need the HF backend")

    def _run(self, prompts, params):
        kw = {"use_tqdm": False}
        if self.lora_request is not None:
            kw["lora_request"] = self.lora_request
        return self.llm.generate(prompts, params, **kw)

    def kv_capacity_tokens(self) -> int | None:
        """Tokens that fit in the KV cache (None if vLLM does not expose it)."""
        try:
            cc = self.llm.llm_engine.vllm_config.cache_config
            if cc.num_gpu_blocks:
                return int(cc.num_gpu_blocks) * int(cc.block_size)
        except AttributeError:
            pass
        return None

    def prefix_cache_stats(self) -> dict[str, float]:
        """Prefix-cache queries / hits (tokens) from vLLM metrics, if available."""
        out: dict[str, float] = {}
        try:
            metrics = self.llm.get_metrics()
        except Exception:  # noqa: BLE001 - older vLLM or metrics disabled
            return out
        for m in metrics:
            name = getattr(m, "name", "")
            if "prefix_cache_queries" in name or "prefix_cache_hits" in name:
                out[name.split(":")[-1]] = float(getattr(m, "value", 0) or 0)
        q = next((v for k, v in out.items() if "queries" in k), 0.0)
        h = next((v for k, v in out.items() if "hits" in k), 0.0)
        if q:
            out["prefix_cache_hit_rate"] = h / q
        return out

    def extra_stats(self) -> dict[str, Any]:
        return {"score_method": self.score_method, **self.prefix_cache_stats()}

    # ------------------------------------------------------------------ generate
    def generate(self, requests: list[GenerateRequest]) -> list[list[int]]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        prompts, params = [], []
        stops = sorted(stop_token_ids(self.tokenizer))   # end of turn as well as EOS
        for r in requests:
            self._check(r.stream)
            prompts.append(TokensPrompt(prompt_token_ids=list(r.stream.ids)))
            params.append(SamplingParams(
                temperature=r.temperature, top_p=r.top_p if r.temperature > 0 else 1.0,
                max_tokens=r.max_new_tokens, stop=list(r.stop_strings) or None,
                stop_token_ids=stops or None, include_stop_str_in_output=True,
                seed=r.seed if r.temperature > 0 else None, skip_special_tokens=False))
            self.stats.prefill_tokens += len(r.stream.ids)
        outs = self._run(prompts, params)
        res = []
        for o in outs:
            ids = list(o.outputs[0].token_ids)
            self.stats.generated_tokens += len(ids)
            res.append(ids)
        self.stats.forward_calls += 1
        return res

    # ------------------------------------------------------------------ score
    def score(self, requests: list[ScoreRequest]) -> list[list[float]]:
        for r in requests:
            self._check(r.stream)
        if self.score_method == "trie":
            return self._score_trie(requests)
        return self._score_prompt_logprobs(requests, cached=self.score_method == "prompt_logprob_start")

    def _score_prompt_logprobs(self, requests: list[ScoreRequest], cached: bool) -> list[list[float]]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        prompts, params, index = [], [], []
        for ri, r in enumerate(requests):
            base = list(r.stream.ids)
            if cached:
                # row len(base)-1 predicts the first candidate token; earlier rows come from the cache
                sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0,
                                    prompt_logprob_start=max(0, len(base) - 1), skip_reading_prefix_cache=False)
            else:
                sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
            for ci, c in enumerate(r.candidates):
                prompts.append(TokensPrompt(prompt_token_ids=base + list(c)))
                params.append(sp)
                index.append((ri, ci, len(base), len(c)))
        outs = self._run(prompts, params)
        res: list[list[float]] = [[0.0] * len(r.candidates) for r in requests]
        for o, (ri, ci, start, n) in zip(outs, index):
            plp = list(o.prompt_logprobs or [])
            toks = list(o.prompt_token_ids)
            if len(plp) < n or len(toks) != start + n:
                raise RuntimeError(f"vLLM returned {len(plp)} prompt-logprob rows for a {n}-token candidate "
                                   f"(prompt {len(toks)} tokens, expected {start + n})")
            # right-aligned: the last n rows score the n candidate tokens (works for a full-length list
            # with None before the start row and for a list that begins at prompt_logprob_start)
            off = len(plp) - n
            res[ri][ci] = sum(_lp(plp[off + j], toks[start + j]) for j in range(n))
            self.stats.scored_tokens += n
            if not cached:
                self.stats.reprefills += 1
                self.stats.reprefill_tokens += start
        self.stats.forward_calls += 1
        return res

    def _score_trie(self, requests: list[ScoreRequest]) -> list[list[float]]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        prompts, params, jobs = [], [], []
        tries = []
        for ri, r in enumerate(requests):
            trie = TokenTrie(r.candidates)
            tries.append(trie)
            base = list(r.stream.ids)
            # internal "positions": the root (-1) and every node with children
            nodes = [-1] + [i for i in range(len(trie)) if trie.children[i]]
            for node in nodes:
                kids = trie.root_children if node < 0 else trie.children[node]
                path = [] if node < 0 else [trie.tokens[a] for a in trie.ancestors(node)]
                toks = sorted(kids)
                prompts.append(TokensPrompt(prompt_token_ids=base + path))
                params.append(SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=toks))
                jobs.append((ri, node, kids))
        outs = self._run(prompts, params)
        node_lp: list[dict[int, float]] = [dict() for _ in requests]
        for o, (ri, node, kids) in zip(outs, jobs):
            entry = o.outputs[0].logprobs[0]
            for tok, child in kids.items():
                node_lp[ri][child] = _lp(entry, tok)
            self.stats.scored_tokens += 1
        res = []
        for ri, r in enumerate(requests):
            trie = tries[ri]
            res.append([sum(node_lp[ri][a] for a in trie.ancestors(leaf)) for leaf in trie.leaf_of])
        self.stats.forward_calls += 1
        return res
