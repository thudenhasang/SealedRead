"""Reference backend on Hugging Face ``transformers`` (exact, single-GPU / CPU).

- KV caches per stream, synchronised with the stream's token list by longest common prefix
  (prefix reuse; the shared prefix [A][Q][C] of F is prefilled once per question).
- Chunked prefill with ``logits_to_keep=1`` (a 128K prefill never materialises 128K×|V| logits).
- ``score`` evaluates *all* candidate continuations in one pass using tree attention over a token
  trie (each trie node attends to the cached prefix and to its ancestors only; position = depth),
  so the full log-probability of every valid ID is exact and shared prefixes are computed once.
- Hybrid backbones (linear-attention layers such as Gated DeltaNet in Qwen3.5) cannot use tree
  masks nor crop their recurrent state: scoring falls back to sequential evaluation with cache
  snapshots, and any divergence forces a re-prefill (counted in ``stats.reprefills``).
- Position gaps (full frame) are supported by passing explicit position IDs.
"""
from __future__ import annotations

import copy
import inspect
import math
from typing import Any

import torch

from ..tokenization import Tokenizer, stop_token_ids
from .backend import Backend, GenerateRequest, ScoreRequest, Stream, TokenTrie, common_prefix_len


class _State:
    __slots__ = ("cache", "ids", "pos", "last_logits")

    def __init__(self) -> None:
        self.cache = None
        self.ids: list[int] = []
        self.pos: list[int] = []
        self.last_logits: torch.Tensor | None = None   # logits after the last cached token


class HFBackend(Backend):
    """Processes requests one after another: run it with ``max_concurrent=1`` (every live session
    keeps its own KV cache, so more concurrent sessions only add memory, not speed)."""

    supports_position_gaps = True
    batches_requests = False

    def __init__(self, model, tokenizer: Tokenizer, prefill_chunk: int = 8192, tree_chunk: int = 1024,
                 score_mode: str = "auto") -> None:
        super().__init__()
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.prefill_chunk = prefill_chunk
        self.tree_chunk = tree_chunk
        cfg = model.config
        layer_types = getattr(cfg, "layer_types", None) or []
        self.hybrid = any("linear" in str(t) or "mamba" in str(t) or "delta" in str(t) for t in layer_types)
        self.score_mode = ("sequential" if self.hybrid else "tree") if score_mode == "auto" else score_mode
        params = inspect.signature(model.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"
        self._logits_kw = "logits_to_keep" if "logits_to_keep" in params else (
            "num_logits_to_keep" if "num_logits_to_keep" in params else None)

    # ------------------------------------------------------------------ utils
    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    def _state(self, stream: Stream) -> _State:
        st = getattr(stream, "_hf_state", None)
        if st is None or getattr(stream, "_hf_owner", None) is not self:
            st = _State()
            stream._hf_state = st
            stream._hf_owner = self
        return st

    def close_stream(self, stream: Stream) -> None:
        stream._hf_state = None   # release the KV cache

    def _new_cache(self):
        from transformers import DynamicCache

        try:
            return DynamicCache(config=self.model.config)
        except TypeError:  # older transformers
            return DynamicCache()

    def _crop(self, st: _State, new_len: int) -> None:
        cur = len(st.ids)
        if new_len >= cur:
            return
        if self.hybrid or st.cache is None:
            st.cache, st.ids, st.pos, st.last_logits = None, [], [], None
            return
        removed = cur - new_len
        try:
            st.cache.crop(-removed)
        except (ValueError, TypeError):
            st.cache.crop(new_len)  # legacy API: absolute length
        st.ids, st.pos, st.last_logits = st.ids[:new_len], st.pos[:new_len], None

    @torch.no_grad()
    def _forward(self, st: _State, ids: list[int], pos: list[int], all_logits: bool = False,
                 mask: torch.Tensor | None = None) -> torch.Tensor:
        if st.cache is None:
            st.cache = self._new_cache()
        dev = self.device
        kwargs: dict[str, Any] = {self._cache_kw: st.cache, "use_cache": True,
                                  "position_ids": torch.tensor([pos], device=dev)}
        if mask is not None:
            kwargs["attention_mask"] = mask
        if not all_logits and self._logits_kw:
            kwargs[self._logits_kw] = 1
        out = self.model(input_ids=torch.tensor([ids], device=dev), **kwargs)
        self.stats.forward_calls += 1
        return out.logits[0].float()

    def _sync(self, stream: Stream) -> torch.Tensor:
        """Make the cache hold exactly ``stream`` and return the next-token logits."""
        st = self._state(stream)
        target_ids, target_pos = stream.ids, stream.positions
        if not target_ids:
            raise ValueError("cannot score/generate from an empty stream")
        lcp = min(common_prefix_len(st.ids, target_ids), common_prefix_len(st.pos, target_pos))
        if lcp == len(target_ids) == len(st.ids) and st.last_logits is not None:
            return st.last_logits
        keep = min(lcp, len(target_ids) - 1)
        if keep < len(st.ids):
            had = len(st.ids)
            self._crop(st, keep)
            if not st.ids and had:
                self.stats.reprefills += 1
                self.stats.reprefill_tokens += len(target_ids)
        start = len(st.ids)
        logits = None
        for s in range(start, len(target_ids), self.prefill_chunk):
            e = min(len(target_ids), s + self.prefill_chunk)
            logits = self._forward(st, target_ids[s:e], target_pos[s:e])[-1]
            st.ids.extend(target_ids[s:e])
            st.pos.extend(target_pos[s:e])
            self.stats.prefill_tokens += e - s
        st.last_logits = logits
        return logits

    # ------------------------------------------------------------------ generate
    @torch.no_grad()
    def _generate_one(self, req: GenerateRequest) -> list[int]:
        stream = req.stream
        st = self._state(stream)
        logits = self._sync(stream)
        gen: list[int] = []
        g = None
        if req.temperature > 0:
            g = torch.Generator(device="cpu")
            g.manual_seed(req.seed if req.seed is not None else 0)
        stop_ids = stop_token_ids(self.tokenizer)
        next_pos = stream.next_position
        stops = req.stop_strings or []
        max_stop = max((len(s) for s in stops), default=0)
        tail = ""
        for step in range(req.max_new_tokens):
            if req.temperature > 0:
                probs = torch.softmax(logits / req.temperature, dim=-1).cpu()
                if req.top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    keep = torch.cumsum(sp, 0) - sp <= req.top_p
                    probs = torch.zeros_like(probs).scatter(0, si[keep], sp[keep])
                    probs = probs / probs.sum()
                tok = int(torch.multinomial(probs, 1, generator=g).item())
            else:
                tok = int(torch.argmax(logits).item())
            gen.append(tok)
            self.stats.generated_tokens += 1
            if tok in stop_ids:
                break
            if stops:
                tail = (tail + self.tokenizer.decode([tok]))[-(max_stop + 32):]
                if any(s in tail for s in stops):
                    break
            if step + 1 < req.max_new_tokens:
                logits = self._forward(st, [tok], [next_pos])[-1]
                st.ids.append(tok)
                st.pos.append(next_pos)
                st.last_logits = logits
                next_pos += 1
        return gen

    def generate(self, requests: list[GenerateRequest]) -> list[list[int]]:
        return [self._generate_one(r) for r in requests]

    # ------------------------------------------------------------------ score
    @torch.no_grad()
    def _score_tree(self, stream: Stream, cands: list[list[int]]) -> list[float]:
        st = self._state(stream)
        root_logits = self._sync(stream)
        root_lp = torch.log_softmax(root_logits, dim=-1)
        trie = TokenTrie(cands)
        n = len(trie)
        base_len = len(st.ids)
        base_pos = stream.next_position
        node_lp = torch.zeros(n, dtype=torch.float32)   # log p(token of node | ancestors)
        for i, t in enumerate(trie.tokens):
            if trie.parent[i] < 0:
                node_lp[i] = root_lp[t]
        dtype = self.dtype
        neg = torch.finfo(dtype).min
        dev = self.device
        # nodes whose children must be scored (internal nodes)
        try:
            for s in range(0, n, self.tree_chunk):
                e = min(n, s + self.tree_chunk)
                q = e - s
                kv = base_len + e
                mask = torch.full((q, kv), neg, dtype=dtype, device=dev)
                mask[:, :base_len] = 0
                for qi, node in enumerate(range(s, e)):
                    anc = trie.ancestors(node)
                    mask[qi, [base_len + a for a in anc]] = 0
                ids = trie.tokens[s:e]
                pos = [base_pos + trie.depth[i] for i in range(s, e)]
                logits = self._forward(st, ids, pos, all_logits=True, mask=mask[None, None])
                st.ids.extend(ids)   # temporarily (cropped below)
                st.pos.extend(pos)
                lp = torch.log_softmax(logits, dim=-1)
                for qi, node in enumerate(range(s, e)):
                    for tok, child in trie.children[node].items():
                        node_lp[child] = lp[qi, tok]
                self.stats.scored_tokens += q
        finally:
            self._crop(st, base_len)
            st.last_logits = root_logits
        out = []
        for leaf in trie.leaf_of:
            out.append(float(sum(node_lp[a] for a in trie.ancestors(leaf))))
        return out

    @torch.no_grad()
    def _score_sequential(self, stream: Stream, cands: list[list[int]]) -> list[float]:
        st = self._state(stream)
        root_logits = self._sync(stream)
        root_lp = torch.log_softmax(root_logits, dim=-1)
        base_len = len(st.ids)
        base_pos = stream.next_position
        snapshot = copy.deepcopy(st.cache) if self.hybrid else None
        out = []
        for c in cands:
            total = float(root_lp[c[0]])
            if len(c) > 1:
                logits = self._forward(st, list(c[:-1]), list(range(base_pos, base_pos + len(c) - 1)),
                                       all_logits=True)
                lp = torch.log_softmax(logits, dim=-1)
                total += float(sum(lp[j, c[j + 1]] for j in range(len(c) - 1)))
                self.stats.scored_tokens += len(c) - 1
                if self.hybrid:
                    st.cache = copy.deepcopy(snapshot)
                else:
                    st.ids.extend(c[:-1])
                    st.pos.extend(range(base_pos, base_pos + len(c) - 1))
                    self._crop(st, base_len)
            out.append(total)
        st.last_logits = root_logits
        return out

    @torch.no_grad()
    def continuation_logprobs(self, stream: Stream, ids: list[int]) -> torch.Tensor:
        """Next-token log-prob vectors at the end of ``stream`` and after each of ``ids[:-1]``
        (teacher forcing; the stream is unchanged). Shape (len(ids), |V|)."""
        st = self._state(stream)
        root = self._sync(stream)
        rows = [torch.log_softmax(root, dim=-1)]
        if len(ids) > 1:
            base_len = len(st.ids)
            base_pos = stream.next_position
            logits = self._forward(st, list(ids[:-1]), list(range(base_pos, base_pos + len(ids) - 1)),
                                   all_logits=True)
            rows.extend(torch.log_softmax(logits, dim=-1))
            st.ids.extend(ids[:-1])
            st.pos.extend(range(base_pos, base_pos + len(ids) - 1))
            self._crop(st, base_len)
            st.last_logits = root
        return torch.stack(rows)

    def score(self, requests: list[ScoreRequest]) -> list[list[float]]:
        fn = self._score_tree if self.score_mode == "tree" else self._score_sequential
        return [fn(r.stream, r.candidates) for r in requests]


def load_hf_model(name_or_path: str, dtype: str = "bfloat16", device: str | None = None,
                  adapter: str | None = None, attn_implementation: str | None = "sdpa"):
    """Load a causal LM (optionally with a LoRA adapter merged for inference)."""
    from transformers import AutoModelForCausalLM

    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    kw: dict[str, Any] = {"dtype": torch_dtype}
    if attn_implementation:
        kw["attn_implementation"] = attn_implementation
    try:
        model = AutoModelForCausalLM.from_pretrained(name_or_path, **kw)
    except TypeError:
        kw["torch_dtype"] = kw.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(name_or_path, **kw)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval()


def log_softmax_logsumexp(xs: list[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))
