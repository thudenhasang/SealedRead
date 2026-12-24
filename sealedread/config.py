"""Configuration dataclasses (all defaults follow the proposal, v3.5).

Every value that the proposal fixes in advance ("chốt trước") lives here so that
experiments are reproducible from one YAML file. ``load_config`` merges a YAML
file over these defaults.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ChunkConfig:
    max_tokens: int = 256          # trần 256 token / đoạn
    min_tokens: int = 32           # đoạn dưới 32 token gộp với đoạn kề cùng tài liệu
    id_low: int = 1                # ID ngẫu nhiên trong 1–9999
    id_high: int = 9999


@dataclass
class ContextConfig:
    # độ dài mục tiêu (token) của C cho từng tập
    train_lengths: tuple[int, int] = (16_000, 24_000)
    eval_lengths: tuple[int, ...] = (8_000, 32_000, 64_000, 128_000)
    dev_half_lengths: tuple[int, ...] = (8_000, 32_000)   # dev: only 500 questions at these lengths
    # easy test: 1,000 at the first length, 500 at the second; one value = only the first (bản gọn: [32000])
    easy_lengths: tuple[int, ...] = (32_000, 128_000)
    cf_length: int = 64_000                                # counterfactual test set
    main_length: int = 128_000
    n_bm25_distractors: int = 8    # 8 đoạn nhiễu BM25 (mức khó)
    # "pool" = lead paragraphs from the corpus; or a jsonl of documents ({"title", "text"|"sentences", "pool"})
    padding_source: str = "pool"
    pool_max_docs: int = 0         # 0 = whole pool; >0 = deterministic subsample (faster data building)


@dataclass
class EngineConfig:
    K: int = 3                     # tối đa K ID mỗi vòng
    R_max: int = 8                 # tối đa R_max vòng
    reason_cap: int = 512          # trần token <reason> (p99 trace teacher ở S0)
    answer_cap: int = 64           # trần token <answer>
    temperature: float = 0.0
    noise_injection_prob: float = 0.0   # 0.3 khi sinh trace / ReST-EM
    id_decoding: str = "full"      # "full" (chấm log-prob mọi ID hợp lệ) | "greedy" (tham lam từng chữ số)
    frame: str = "compact"         # "compact" (khung rút gọn) | "full" (khung đầy đủ, chỉ để phân tích)
    mode: str = "sealed"           # "sealed" (hai luồng) | "nm" (không che, một luồng)
    block_separator: str = "\n"
    # zero-shot rows: "first" = vòng đầu buộc mở <locate> (G2, Recall@3 vòng 1);
    # "until_exhausted" = buộc <locate> tới khi bộ chọn cạn (G1: oracle dán hết G rồi mới trả lời)
    force_locate: str = "none"     # "none" | "first" | "until_exhausted"
    # ablation "<locate> chỉ thấy <reason> cuối": F = A ⊕ Q ⊕ C ⊕ Q' ⊕ T' ⊕ <reason>cuối</reason><locate>
    locate_view: str = "full"      # "full" | "last_reason"


@dataclass
class DataConfig:
    n_train: int = 7_000
    n_val: int = 1_500
    n_reserve: int = 3_000
    n_dev: int = 1_000
    n_test_hard: int = 1_000
    n_test_easy: int = 1_000
    n_counterfactual: int = 500
    n_test_extra_main: int = 1_000     # questions 1001–2000 at 128K for the sample-size rule
    train_type_mix: dict[str, float] = field(default_factory=lambda: {
        "multihop": 0.50, "paraphrase": 0.15, "counterfactual": 0.15,
        "many_passages": 0.10, "no_context": 0.10,
    })
    sources: tuple[str, ...] = ("hotpotqa", "2wiki", "musique")
    dataset_balance: str = "equal"     # "equal" (round-robin over sources) | "natural"
    candidate_factor: float = 1.5      # train candidates = factor × (train + val + reserve), closed-book tested


@dataclass
class TraceConfig:
    temperature: float = 0.7
    noise_injection_prob: float = 0.3
    max_samples_per_question: int = 4
    n_train_traces: int = 3_000
    n_val_traces: int = 300
    rec_threshold: float = 0.5     # Rec >= 0.5; so sánh và có/không yêu cầu Rec = 1
    pilot_questions: int = 200
    pilot_gate: float = 0.30       # >= 30% câu có trace trong tối đa 4 mẫu


@dataclass
class LoRAConfig:
    r: int = 64
    alpha: int = 128
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class SFTConfig:
    lr: float = 1e-4
    warmup_steps: int = 10
    min_lr_ratio: float = 0.10     # cosine xuống 10%
    traces_per_step: int = 32
    max_epochs: int = 3
    early_stopping_patience: int = 1
    eval_every_steps: int = 0      # 0 = mỗi epoch
    bf16: bool = True
    gradient_checkpointing: bool = True
    max_seq_len: int = 32_768
    seed: int = 1


@dataclass
class RestEMConfig:
    samples_per_question: int = 4
    temperature: float = 0.7
    max_kept_per_question: int = 2
    max_total: int = 4_000
    noise_injection_prob: float = 0.3


@dataclass
class EvalConfig:
    temperature: float = 0.0
    n_samples_sampled_benchmarks: int = 4      # LongBench, FRAMES: 4 mẫu
    sampled_temperature: float = 0.7           # nhiệt độ khi lấy 4 mẫu (LongBench, FRAMES)
    sampled_top_p: float = 0.95
    max_new_tokens: int = 8192                 # CoT (B0, B1, PC, LC) — cũng dùng khi chọn prompt B0
    max_new_tokens_sampled: int = 10_000       # LongBench / FRAMES: đầu ra tối đa 10K
    max_input_tokens_sampled: int = 120_000    # LongBench / FRAMES: đầu vào tối đa 120K (cắt giữa)
    harness_tolerance: float = 3.0             # chênh lệch tối đa khi hiệu chuẩn harness
    bootstrap_samples: int = 10_000
    alpha: float = 0.05
    power: float = 0.80
    mde_target: float = 3.5                    # luật cỡ mẫu ở 128K
    sample_size_options: tuple[int, ...] = (1_000, 1_500, 2_000)


@dataclass
class ModelConfig:
    backbone: str = "Qwen/Qwen3-4B-Instruct-2507"
    backbone_hybrid: str = "Qwen/Qwen3.5-4B"
    teacher: str = "TEACHER_27B_FP8"           # tên checkpoint chốt ở S0
    judge: str = "openai/gpt-oss-120b"
    dense_retriever: str = "BAAI/bge-large-en-v1.5"
    reranker: str = "BAAI/bge-reranker-large"
    proxycot_rl: str = "oaimli/longtune_hotpotqa_grounding_reinforcement_qwen_5_225"
    longctx_rl: str = "oaimli/longtune_hotpotqa_simple_rl_qwen"
    # vLLM cho mọi bước chạy nhiều câu (S0 G2, S1, S3–S5); HF tự được dùng cho khung đầy đủ
    # (SR-full, G1-b′) và các phép phân tích (bất biến, phụ thuộc, hoán vị). Ghi đè: --backend.
    backend: str = "vllm"                      # "vllm" | "hf"
    dtype: str = "bfloat16"
    max_model_len: int = 262_144
    gpu_memory_utilization: float = 0.90
    tensor_parallel_size: int = 1              # số GPU cho một mô hình vLLM (teacher 27B có thể cần 2)
    vllm_score_method: str = "auto"            # auto | prompt_logprob_start (vLLM ≥ 0.31) | trie | prompt_logprobs
    # thêm cho LLM() của vLLM, vd {kv_cache_dtype: fp8} (4B ở 128K trên 1 card 24 GB), {cpu_offload_gb: 14} (teacher)
    vllm_engine_args: dict = field(default_factory=dict)


@dataclass
class SealedReadConfig:
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    data: DataConfig = field(default_factory=DataConfig)
    traces: TraceConfig = field(default_factory=TraceConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    rest_em: RestEMConfig = field(default_factory=RestEMConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    seed: int = 1
    output_dir: str = "runs/default"


def _merge(dc: Any, overrides: dict[str, Any]) -> Any:
    """Recursively merge a dict into a dataclass instance (returns a new instance)."""
    if not dataclasses.is_dataclass(dc):
        raise TypeError(f"expected dataclass, got {type(dc)}")
    kwargs = {}
    names = {f.name for f in dataclasses.fields(dc)}
    for key in overrides:
        if key not in names:
            raise KeyError(f"unknown config key '{key}' for {type(dc).__name__}")
    for f in dataclasses.fields(dc):
        cur = getattr(dc, f.name)
        if f.name in overrides:
            new = overrides[f.name]
            if dataclasses.is_dataclass(cur) and isinstance(new, dict):
                kwargs[f.name] = _merge(cur, new)
            elif isinstance(cur, tuple) and isinstance(new, list):
                kwargs[f.name] = tuple(new)
            else:
                kwargs[f.name] = new
        else:
            kwargs[f.name] = cur
    return type(dc)(**kwargs)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> SealedReadConfig:
    cfg = SealedReadConfig()
    if path is not None:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        cfg = _merge(cfg, data)
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg


def config_to_dict(cfg: Any) -> dict[str, Any]:
    return dataclasses.asdict(cfg)
