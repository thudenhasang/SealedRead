"""Build tokenizers/backends from the config."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

from .config import SealedReadConfig
from .engine.backend import Backend
from .tokenization import HFTokenizer

# standard attention/MLP projections that every vLLM LoRA kernel supports
STANDARD_LORA_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def make_tokenizer(name: str):
    """HF tokenizer by name; ``char`` = CharTokenizer (tests), ``words`` = word-count estimate (data building only)."""
    if name == "char":
        from .tokenization import CharTokenizer

        return CharTokenizer()
    if name == "words":
        from .tokenization import WhitespaceCounter

        return WhitespaceCounter()
    return HFTokenizer.from_pretrained(name)


def native_max_len(model: str) -> int | None:
    """``max_position_embeddings`` of a checkpoint without rope scaling (None if unknown or scaled:
    then vLLM derives the limit itself)."""
    try:
        from transformers import AutoConfig

        c = AutoConfig.from_pretrained(model)
    except Exception:  # noqa: BLE001 - offline, custom architecture, local path without config
        return None
    for obj in (getattr(c, "text_config", None), c):
        if obj is None:
            continue
        rs = getattr(obj, "rope_scaling", None) or getattr(obj, "rope_parameters", None) or {}
        if isinstance(rs, dict) and (rs.get("factor") or rs.get("rope_type", rs.get("type", "default"))
                                     not in ("default", None)):
            return None   # scaled rope (YaRN, ...): vLLM works out the longer window itself
        v = getattr(obj, "max_position_embeddings", None)
        if v:
            return int(v)
    return None


def vllm_max_len(cfg: SealedReadConfig, model: str) -> int:
    """``model.max_model_len`` capped at the checkpoint's own limit (one value serves the 4B student
    with 256K and a teacher with a shorter window; vLLM refuses a longer max_model_len)."""
    L = cfg.model.max_model_len
    m = native_max_len(model)
    if m and L > m:
        warnings.warn(f"{model}: max_model_len {L} > the model's limit {m}; using {m}")
        return m
    return L


def adapter_needs_merge(adapter: str | None) -> bool:
    """True if a LoRA adapter targets modules outside the standard projections (e.g. ``--all-linear``
    on Qwen3.5, which includes Gated DeltaNet projections): serve it in vLLM after ``merge-adapter``."""
    if not adapter:
        return False
    p = Path(adapter) / "adapter_config.json"
    if not p.exists():
        return False
    tm = json.loads(p.read_text()).get("target_modules")
    if isinstance(tm, str):
        return tm == "all-linear" or tm not in STANDARD_LORA_MODULES
    return any(m not in STANDARD_LORA_MODULES for m in (tm or []))


def make_backend(cfg: SealedReadConfig, model: str, adapter: str | None = None, backend: str | None = None,
                 **kw) -> Backend:
    """``backend`` overrides ``cfg.model.backend`` (vllm by default; hf for the full frame and analyses)."""
    backend = backend or cfg.model.backend
    if backend == "hf":
        from .engine.hf_backend import HFBackend, load_hf_model

        tok = make_tokenizer(model)
        m = load_hf_model(model, dtype=cfg.model.dtype, adapter=adapter)
        return HFBackend(m, tok, **kw)
    if backend == "vllm":
        from .engine.vllm_backend import VLLMBackend

        if adapter_needs_merge(adapter):
            raise ValueError(f"adapter {adapter} targets non-standard modules (all-linear / Gated DeltaNet); "
                             f"run `sealedread merge-adapter --adapter {adapter} --out <dir>` and pass the merged "
                             f"model with --model <dir> (no --adapter)")
        return VLLMBackend(model, max_model_len=vllm_max_len(cfg, model), dtype=cfg.model.dtype, lora_path=adapter,
                           max_lora_rank=cfg.lora.r, score_method=cfg.model.vllm_score_method,
                           gpu_memory_utilization=cfg.model.gpu_memory_utilization,
                           tensor_parallel_size=cfg.model.tensor_parallel_size,
                           extra_engine_args=dict(cfg.model.vllm_engine_args), **kw)
    raise KeyError(backend)


def backend_for_system(cfg: SealedReadConfig, frame: str = "compact", requested: str | None = None) -> str:
    """vLLM cannot skip position IDs: the full frame (SR-full, G1-b′) always runs on HF."""
    if frame == "full":
        if requested == "vllm":
            warnings.warn("full frame needs position gaps: using the HF backend")
        return "hf"
    return requested or cfg.model.backend


WEIGHTS = {
    "base": lambda cfg: cfg.model.backbone,
    "base35": lambda cfg: cfg.model.backbone_hybrid,
    "sr35": lambda cfg: cfg.model.backbone_hybrid,      # SR-3.5: pass --model <merged dir> for vLLM
    "pc": lambda cfg: cfg.model.proxycot_rl,
    "lc": lambda cfg: cfg.model.longctx_rl,
    "teacher": lambda cfg: cfg.model.teacher,
}
