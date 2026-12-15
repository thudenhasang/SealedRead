#!/usr/bin/env bash
# Nhánh backbone phụ Qwen3.5-4B (hybrid: Gated DeltaNet + full attention) — chỉ SR-3.5 và B0-3.5,
# SFT + 1 vòng ReST-EM, 1 seed, câu HotpotQA (config qwen35: data.sources = [hotpotqa]).
# Dùng lại dữ liệu và trần token của nhánh chính (cùng ngữ cảnh, cùng ID đoạn); văn bản được
# tokenize lại bằng tokenizer Qwen3.5 (token_ids của trace chỉ dùng lại khi cùng tokenizer).
#   Q   : cổng Q1 (trần oracle ≥ 88), Q2 (Recall@3 zero-shot, chỉ ghi nhận), Q3 (B0-3.5 = 77,7 ± 3)
#   T   : trace HotpotQA của teacher (~2.000)
#   S2  : SFT LoRA mọi lớp tuyến tính (--all-linear) → gộp adapter (vLLM không nạp LoRA trên Gated DeltaNet)
#   S4  : một vòng ReST-EM
#   S5  : SR-3.5 và B0-3.5 trên test (HotpotQA) và benchmark HotpotQA ngoài
# Chạy:  STAGE=Q bash scripts/run_qwen35.sh   (chia card: MODEL_GPUS, TEACHER_GPUS, GPUS — xem scripts/gpu_jobs.sh)
set -euo pipefail

MAIN=${MAIN:-runs/qwen3-4b}     # thư mục của nhánh chính (data/, traces/, caps)
OUT=${OUT:-runs/qwen35-4b}
B35=${B35:-Qwen/Qwen3.5-4B}
EXT=${EXT:-external}
RAW=${RAW:-raw}
TEACHER=${TEACHER:?đặt TEACHER=<checkpoint teacher, cùng checkpoint với nhánh chính>}
STAGE=${STAGE:-all}
D=$MAIN/data
CAPS=$OUT/caps.yaml

run() { [[ "$STAGE" == "all" || "$STAGE" == "$1" ]]; }
sr() {
  local extra=()
  [[ -f $CAPS ]] && extra=(--config "$CAPS")
  $(gpu_env) python -m sealedread --config configs/default.yaml --config configs/qwen35.yaml $(gpu_tp) \
      --set model.backbone=$B35 --set model.backbone_hybrid=$B35 "${extra[@]}" "$@"
}
mkdir -p $OUT
source "$(dirname "$0")/gpu_jobs.sh"   # MODEL_GPUS, TEACHER_GPUS, GPUS: on_gpu, wait_gpus, teacher

# ---------------------------------------------------------------- Q: cổng của nhánh (S0)
if run Q; then
  # MemAgent HotpotQA (5 độ dài) với nhãn đoạn chuẩn (Q1 dán đúng các đoạn G)
  sr build-external --kind memagent --file $EXT/memagent_hotpotqa/*.json \
      --label-gold hotpotqa=$RAW/hotpot_dev_distractor_v1.json --tokenizer $B35 --out $OUT/ext/memagent.jsonl
  on_gpu Q_Q1-oracle sr evaluate --system Q1-oracle --data $OUT/ext/memagent.jsonl --metric sub_em --out $OUT/q
  on_gpu Q_B0-3.5    sr evaluate --system B0-3.5    --data $OUT/ext/memagent.jsonl --metric sub_em --out $OUT/q
  # Q2: Recall@3 vòng 1 zero-shot (so với G2-full của nhánh chính; chỉ ghi nhận)
  on_gpu Q_Q2-full sr evaluate --system Q2-full --data $D/dev.jsonl --length 64000 128000 --limit 500 --tag dev --out $OUT/q
  wait_gpus
  cp -f $MAIN/s0/gates/G2-full.dev.seed1.scores.jsonl $OUT/q/ 2>/dev/null || \
      echo ">> chưa có G2-full của nhánh chính: Q2 chỉ in phía Qwen3.5"
  sr report --results $OUT/q --stage Q --out $OUT/q/report.md
fi

# ---------------------------------------------------------------- T: trace HotpotQA
if run T; then
  # trần token: p99 của trace pilot nhánh chính (sau S1 của nhánh chính), đo bằng tokenizer Qwen3.5
  sr caps --traces $MAIN/traces/protocol/pilot.jsonl --tokenizer $B35 --out $CAPS
  MODE=$(python -c "import json,sys; m=json.load(open(sys.argv[1]))['mode']; print('oracle' if 'oracle' in m else 'teacher')" \
         $MAIN/traces/protocol/summary.json)
  teacher --set model.max_model_len=65536 gen-traces --kind protocol --train $D/train.jsonl --val $D/val.jsonl --teacher $TEACHER --force-mode $MODE \
      --out $OUT/traces
fi

# ---------------------------------------------------------------- S2: SFT (mọi lớp tuyến tính) → gộp adapter
if run S2; then
  sr sft --system SR --all-linear --model $B35 --train-examples $D/train.jsonl --train-traces $OUT/traces/train.jsonl \
      --val-examples $D/val.jsonl --val-traces $OUT/traces/val.jsonl --seed 1 --out $OUT/ckpt/sft/SR.seed1
  sr merge-adapter --model $B35 --adapter $OUT/ckpt/sft/SR.seed1/adapter --out $OUT/merged/sft
fi

# ---------------------------------------------------------------- S4: một vòng ReST-EM
if run S4; then
  sr sample --system SR --data $D/train.jsonl --model $OUT/merged/sft --seed 1 --out $OUT/rest_em/samples.jsonl
  sr rest-em-select --system SR --data $D/train.jsonl --samples $OUT/rest_em/samples.jsonl --out $OUT/rest_em/kept.jsonl
  sr sft --system SR --model $B35 --train-examples $D/train.jsonl --train-traces $OUT/rest_em/kept.jsonl \
      --val-examples $D/val.jsonl --val-traces $OUT/traces/val.jsonl \
      --init-adapter $OUT/ckpt/sft/SR.seed1/adapter --seed 1 --out $OUT/ckpt/rest/SR.seed1
  sr merge-adapter --model $B35 --adapter $OUT/ckpt/rest/SR.seed1/adapter --out $OUT/merged/rest
fi

# ---------------------------------------------------------------- S5: đánh giá
if run S5; then
  for SET in test_hard test_easy; do
    on_gpu "S5_SR-3.5.$SET" sr evaluate --system SR-3.5 --data $D/$SET.jsonl --model $OUT/merged/rest --out $OUT/s5
    on_gpu "S5_B0-3.5.$SET" sr evaluate --system B0-3.5 --data $D/$SET.jsonl --out $OUT/s5
  done
  on_gpu S5c_SR-3.5 sr evaluate --system SR-3.5 --data $OUT/ext/memagent.jsonl --model $OUT/merged/rest --metric sub_em \
      --out $OUT/s5c
  on_gpu S5c_B0-3.5 sr evaluate --system B0-3.5 --data $OUT/ext/memagent.jsonl --metric sub_em --out $OUT/s5c
  wait_gpus
  sr report --results $OUT/s5 --stage external --out $OUT/s5/report.md
  sr report --results $OUT/s5c --stage external --metric sub_em --out $OUT/s5c/report.md
fi
