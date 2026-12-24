"""Đo chi phí chấm ID trên vLLM: cấu hình cache mặc định so với cache khớp mịn.

Mô phỏng một bước <locate>: vài luồng dài (mỗi luồng là một câu hỏi), mỗi luồng chấm N ứng viên
"[[S_i]]" bằng VLLMBackend.score. Chạy mỗi cấu hình trong một tiến trình riêng (vLLM giữ GPU đến khi
thoát), ghi thời gian và điểm ra JSON; lệnh `compare` so điểm giữa hai lần chạy.

  python scripts/bench_id_scoring.py run --model Qwen/Qwen3.5-2B --out a.json
  python scripts/bench_id_scoring.py run --model Qwen/Qwen3.5-2B --out b.json \
      --engine-args '{"prefix_match_unit":16,"enable_mamba_shared_prefix_checkpoint":true}'
  python scripts/bench_id_scoring.py compare a.json b.json
"""
from __future__ import annotations

import argparse
import json
import time


def _texts(path: str, n: int) -> list[str]:
    out = []
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            out.append(ex.get("context") or json.dumps(ex, ensure_ascii=False))
            if len(out) >= n:
                break
    return out


def run(a) -> None:
    from sealedread.engine.backend import ScoreRequest, Stream
    from sealedread.engine.vllm_backend import VLLMBackend
    from sealedread.protocol.render import id_label

    be = VLLMBackend(a.model, max_model_len=a.ctx + 4096, gpu_memory_utilization=a.gpu_mem,
                     extra_engine_args=json.loads(a.engine_args))
    tok = be.tokenizer
    texts = _texts(a.data, a.streams * 40)
    streams = []
    for s in range(a.streams):
        ids: list[int] = []
        for t in texts[s::a.streams]:
            ids += tok.encode(t)
            if len(ids) >= a.ctx:
                break
        # độ dài lẻ, không trùng ranh giới khối cache
        streams.append(ids[: a.ctx - 1 - 97 * s] + tok.encode("\n<locate>"))
    cands = [tok.encode(id_label(i)) for i in range(1, a.n_ids + 1)]

    # nạp sẵn prefix (giống phiên thật: luồng đã được sinh trước khi chấm)
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    be.llm.generate([TokensPrompt(prompt_token_ids=s) for s in streams],
                    SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)

    reqs = []
    for s in streams:
        st = Stream("F")
        st.extend(s)
        reqs.append(ScoreRequest(st, cands, kind="ids"))
    times, scores = [], None
    for _ in range(a.reps):
        t0 = time.perf_counter()
        scores = be.score(reqs)
        times.append(time.perf_counter() - t0)
    res = dict(model=a.model, engine_args=json.loads(a.engine_args), ctx=a.ctx, streams=a.streams,
               n_ids=a.n_ids, times=times, scores=scores, stats=be.extra_stats(),
               argmax=[max(range(len(s)), key=s.__getitem__) for s in scores])
    json.dump(res, open(a.out, "w"))
    print(f"{a.out}: {a.streams} luồng × {a.n_ids} ID, ctx {a.ctx}: "
          + ", ".join(f"{t:.1f}s" for t in times) + f"  argmax {res['argmax']}")


def compare(a) -> None:
    x, y = json.load(open(a.a)), json.load(open(a.b))
    diff = max(abs(p - q) for sx, sy in zip(x["scores"], y["scores"]) for p, q in zip(sx, sy))
    rank = []
    for sx, sy in zip(x["scores"], y["scores"]):
        top = lambda s: sorted(range(len(s)), key=s.__getitem__, reverse=True)[:5]
        rank.append(top(sx) == top(sy))
    print(f"thời gian (lần cuối): {x['times'][-1]:.1f}s -> {y['times'][-1]:.1f}s "
          f"(nhanh hơn {x['times'][-1] / y['times'][-1]:.1f} lần)")
    print(f"chênh log-prob lớn nhất {diff:.4f}; argmax giống nhau {x['argmax'] == y['argmax']}; "
          f"top-5 giống nhau {sum(rank)}/{len(rank)} luồng")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--engine-args", default="{}")
    r.add_argument("--data", default="external/longbench/hotpotqa.jsonl")
    r.add_argument("--ctx", type=int, default=32_000)
    r.add_argument("--streams", type=int, default=4)
    r.add_argument("--n-ids", type=int, default=600)
    r.add_argument("--reps", type=int, default=2)
    r.add_argument("--gpu-mem", type=float, default=0.85)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else compare(a)


if __name__ == "__main__":
    main()
