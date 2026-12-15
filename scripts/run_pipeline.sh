#!/usr/bin/env bash
# SealedRead — lộ trình S0 → S5 trên backbone chính Qwen3-4B-Instruct-2507 (đề xuất v3.5).
# Chạy từng giai đoạn:  STAGE=S0 bash scripts/run_pipeline.sh   (mặc định: tất cả)
# Yêu cầu: GPU B200/H100 (128K), vllm >= 0.31 (prompt_logprob_start), transformers, peft.
# Tên file kết quả: {hệ}.{tập}.seed{seed}.scores.jsonl — không bao giờ ghi đè lẫn nhau.
set -euo pipefail

CFG=${CFG:-configs/default.yaml}
RAW=${RAW:-raw}                 # HotpotQA / 2Wiki / MuSiQue gốc
EXT=${EXT:-external}            # MemAgent, PARSER, LongBench, FRAMES
OUT=${OUT:-runs/qwen3-4b}
BASE=${BASE:-Qwen/Qwen3-4B-Instruct-2507}
TEACHER=${TEACHER:?đặt TEACHER=<checkpoint teacher ~27B FP8, chốt ở S0>}
JUDGE=${JUDGE:-}                # URL OpenAI-compatible của giám khảo (LongBench, FRAMES); trống = bỏ qua
B0_TRIALS=${B0_TRIALS:-6}       # = số lần thử SealedRead đã dùng trên dev (quy tắc công tâm)
SEEDS=${SEEDS:-1}               # luật seed: chạy 1 trước; thêm "2 3" nếu report báo cần
EXTRA=${EXTRA:-auto}            # test_extra_128k: auto = theo luật cỡ mẫu ở S3; 1 = luôn chạy; 0 = không
STAGE=${STAGE:-all}
D=$OUT/data
CAPS=$OUT/caps.yaml
B0L=$OUT/s0/b0_layout.json

run() { [[ "$STAGE" == "all" || "$STAGE" == "$1" ]]; }
sr() {   # mọi lệnh dùng config chính + trần token đo ở pilot (nếu đã có)
  local extra=()
  [[ -f $CAPS ]] && extra=(--config "$CAPS")
  python -m sealedread --config "$CFG" "${extra[@]}" "$@"
}
b0l() { [[ -f $B0L ]] && echo "--layout-file $B0L" || true; }

TRAIN=(hotpotqa=$RAW/hotpot_train_v1.1.json 2wiki=$RAW/2wiki/train.json musique=$RAW/musique_ans_v1.0_train.jsonl)
DEV=(hotpotqa=$RAW/hotpot_dev_distractor_v1.json 2wiki=$RAW/2wiki/dev.json musique=$RAW/musique_ans_v1.0_dev.jsonl)
EXTFILES=($EXT/memagent_hotpotqa/*.json $EXT/parser_2wiki/*.json $EXT/longbench/*.jsonl $EXT/frames/*.tsv)

# ---------------------------------------------------------------- S0: dữ liệu, cổng G1/G2, hiệu chuẩn
if run S0; then
  mkdir -p $D $OUT/s0 $OUT/ext
  # (a) closed-book trên đúng mẫu câu ứng viên train (trước khi dựng ngữ cảnh), rồi viết lại câu (paraphrase)
  sr closed-book --train "${TRAIN[@]}" --model $BASE --out $D/closed_book_train.json
  sr paraphrase --train "${TRAIN[@]}" --closed-book $D/closed_book_train.json --model $TEACHER \
      --out $D/paraphrases.json
  # (b) dựng dữ liệu một lần: loại câu đã biết, nhóm không cần ngữ cảnh, cân bằng nguồn, test_cf, test_extra_128k
  sr prepare-data --train "${TRAIN[@]}" --dev "${DEV[@]}" --external "${EXTFILES[@]}" \
      --closed-book $D/closed_book_train.json --paraphrases $D/paraphrases.json --tokenizer $BASE --out $D
  sr closed-book --data $D/dev.jsonl --model $BASE --out $D/closed_book_dev.json
  sr closed-book --data $D/test_cf.jsonl --model $BASE --out $D/closed_book_cf.json
  sr check-data --data $D/train.jsonl $D/dev.jsonl $D/test_hard.jsonl $D/test_easy.jsonl $D/test_cf.jsonl \
      --closed-book-dev $D/closed_book_dev.json --closed-book-cf $D/closed_book_cf.json
  # (c) G1: zero-shot, dán oracle hết G rồi mới trả lời, 500 câu dev ở 128K. (b′) tự chạy HF (khung đầy đủ)
  for S in "G1-b" "G1-b'" "G1-d"; do
    sr evaluate --system "$S" --data $D/dev.jsonl --length 128000 --limit 500 --tag dev --out $OUT/s0/gates
  done
  # (d) G2: Recall@3 vòng 1 của <locate> zero-shot (đầy đủ vs tham lam) so với BM25 và dense + reranker
  for S in G2-full G2-greedy G2-bm25 G2-dense; do
    sr evaluate --system $S --data $D/dev.jsonl --length 64000 128000 --limit 500 --tag dev --out $OUT/s0/gates
  done
  sr report --results $OUT/s0/gates --stage S0 --out $OUT/s0/gates_report.md
  # (e) benchmark ngoài: dựng một lần (khóa sha256 ghi trong cost/summary)
  sr build-external --kind memagent --file $EXT/memagent_hotpotqa/*.json \
      --label-gold hotpotqa=$RAW/hotpot_dev_distractor_v1.json --tokenizer $BASE --out $OUT/ext/memagent.jsonl
  sr build-external --kind parser --file $EXT/parser_2wiki/*.json --tokenizer $BASE --out $OUT/ext/parser.jsonl
  for T in hotpotqa 2wikimqa musique; do
    sr build-external --kind longbench --task $T --file $EXT/longbench/$T.jsonl --tokenizer $BASE \
        --out $OUT/ext/longbench_$T.jsonl
  done
  sr build-external --kind frames --file $EXT/frames/*.tsv --articles $EXT/frames/articles.json \
      --tokenizer $BASE --out $OUT/ext/frames.jsonl
  # (f) hiệu chuẩn harness: B0 theo đúng giao thức của bài trích (4 mẫu, 10K output, 120K input, giám khảo)
  if [[ -n "$JUDGE" ]]; then
    for F in $OUT/ext/longbench_*.jsonl $OUT/ext/frames.jsonl; do
      sr evaluate --system B0 --data $F --sampled --metric judge --judge $JUDGE --out $OUT/s0/calib
    done
    sr report --results $OUT/s0/calib --stage calib --metric judge --out $OUT/s0/calib_report.md
  else
    echo ">> bỏ qua hiệu chuẩn harness: đặt JUDGE=<url giám khảo>"
  fi
  # (g) dò prompt B0 trên dev với cùng số lần thử như SealedRead (quy tắc công tâm)
  sr b0-search --data $D/dev.jsonl --model $BASE --trials $B0_TRIALS --length 128000 --limit 500 --out $B0L
fi

# ---------------------------------------------------------------- S1: trace teacher, trần token
if run S1; then
  sr gen-traces --kind protocol --train $D/train.jsonl --val $D/val.jsonl --teacher $TEACHER --out $OUT/traces/protocol
  sr gen-traces --kind cot --train $D/train.jsonl --val $D/val.jsonl --teacher $TEACHER \
      --protocol-fallback $OUT/traces/protocol --out $OUT/traces/cot
  # trần token mỗi thẻ = p99 trên trace pilot, đo bằng tokenizer của học viên → caps.yaml (tự nạp ở các bước sau)
  sr caps --traces $OUT/traces/protocol/pilot.jsonl --tokenizer $BASE --out $CAPS
fi

# ---------------------------------------------------------------- S2: SFT LoRA cho SR, NM, B1
if run S2; then
  for seed in $SEEDS; do
    for SYS in SR NM B1; do
      K=$([[ $SYS == B1 ]] && echo cot || echo protocol)
      sr sft --system $SYS --train-examples $D/train.jsonl --train-traces $OUT/traces/$K/train.jsonl \
          --val-examples $D/val.jsonl --val-traces $OUT/traces/$K/val.jsonl --model $BASE --seed $seed \
          --out $OUT/ckpt/sft/$SYS.seed$seed
    done
  done
fi

# ---------------------------------------------------------------- S3: dev, điểm quyết định, luật cỡ mẫu
if run S3; then
  A=$OUT/ckpt/sft
  for SYS in SR NM B1; do
    sr evaluate --system $SYS --data $D/dev.jsonl --adapter $A/$SYS.seed1/adapter --out $OUT/s3
  done
  sr evaluate --system B0 --data $D/dev.jsonl $(b0l) --out $OUT/s3
  sr report --results $OUT/s3 --stage S3 --out $OUT/s3/report.md
  echo ">> Đọc 'S3 decision' và 'sample-size rule' trong $OUT/s3/report.md"
fi

# ---------------------------------------------------------------- S4: một vòng ReST-EM
if run S4; then
  for seed in $SEEDS; do
    for SYS in SR NM B1; do
      K=$([[ $SYS == B1 ]] && echo cot || echo protocol)
      sr sample --system $SYS --data $D/train.jsonl --adapter $OUT/ckpt/sft/$SYS.seed$seed/adapter --seed $seed \
          --out $OUT/rest_em/$SYS.seed$seed.samples.jsonl          # --max-concurrent tự chọn theo KV cache
      sr rest-em-select --system $SYS --data $D/train.jsonl --samples $OUT/rest_em/$SYS.seed$seed.samples.jsonl \
          --out $OUT/rest_em/$SYS.seed$seed.kept.jsonl
      # bước M: tiếp tục huấn luyện chính adapter SFT, chỉ trên mẫu tự sinh
      sr sft --system $SYS --train-examples $D/train.jsonl --train-traces $OUT/rest_em/$SYS.seed$seed.kept.jsonl \
          --val-examples $D/val.jsonl --val-traces $OUT/traces/$K/val.jsonl --model $BASE \
          --init-adapter $OUT/ckpt/sft/$SYS.seed$seed/adapter --seed $seed --out $OUT/ckpt/rest/$SYS.seed$seed
    done
  done
fi

# ---------------------------------------------------------------- S5: test, ablation, phân tích, benchmark ngoài
if run S5; then
  A=$OUT/ckpt/rest
  R=$OUT/s5
  # luật cỡ mẫu (S3): chạy thêm câu 1001–2000 ở 128K khi report S3 yêu cầu
  RUN_EXTRA=0
  if [[ "$EXTRA" == 1 ]] || { [[ "$EXTRA" == auto ]] && grep -q "run test_extra_128k" $OUT/s3/report.md 2>/dev/null; }; then
    RUN_EXTRA=1
  fi
  SETS=(test_hard test_easy test_cf)
  MAIN=(test_hard)
  if [[ $RUN_EXTRA == 1 ]]; then SETS+=(test_extra_128k); MAIN+=(test_extra_128k); fi
  for seed in $SEEDS; do
    for SET in "${SETS[@]}"; do
      F=$D/$SET.jsonl
      sr evaluate --system SR --data $F --adapter $A/SR.seed$seed/adapter --seed $seed --out $R
      sr evaluate --system NM --data $F --adapter $A/NM.seed$seed/adapter --seed $seed --out $R
      sr evaluate --system B1 --data $F --adapter $A/B1.seed$seed/adapter --seed $seed --out $R
    done
    for SET in "${MAIN[@]}"; do
      F=$D/$SET.jsonl
      sr evaluate --system B3        --data $F --adapter $A/SR.seed$seed/adapter --seed $seed --out $R
      sr evaluate --system SR-oracle --data $F --adapter $A/SR.seed$seed/adapter --seed $seed --out $R
      sr evaluate --system NM-oracle --data $F --adapter $A/NM.seed$seed/adapter --seed $seed --out $R
    done
  done
  for SET in "${SETS[@]}"; do
    sr evaluate --system B0 --data $D/$SET.jsonl $(b0l) --out $R
  done
  # ablation (128K, test khó): R_max = 1; <locate> chỉ thấy <reason> cuối; giải mã ID tham lam
  for S in SR-Rmax1 SR-lastreason SR-greedy; do
    sr evaluate --system $S --data $D/test_hard.jsonl --length 128000 --tag test_hard_128k \
        --adapter $A/SR.seed1/adapter --out $R
  done
  # hoán đổi bộ chọn (6.6)
  sr evaluate --system B3-BM25 --data $D/test_hard.jsonl --adapter $A/SR.seed1/adapter --out $R
  sr evaluate --system NM-BM25 --data $D/test_hard.jsonl --adapter $A/NM.seed1/adapter --out $R
  sr evaluate --system NM-R    --data $D/test_hard.jsonl --adapter $A/NM.seed1/adapter --out $R
  # bậc 2: ProxyCoT-RL và đối chứng RL ngữ cảnh dài (checkpoint đặt trong config: model.proxycot_rl / longctx_rl)
  sr evaluate --system PC --data $D/test_hard.jsonl --out $OUT/s5_tier2
  sr evaluate --system LC --data $D/test_hard.jsonl --out $OUT/s5_tier2
  # S5b: tách che / vị trí (khung đầy đủ, HF) + phép thử cấu trúc
  sr evaluate --system SR-full --data $D/test_hard.jsonl --adapter $A/SR.seed1/adapter --out $R
  sr analyze --kind invariance --mode sealed --data $D/test_hard.jsonl \
      --transcripts $R/SR.test_hard.seed1.transcripts.jsonl --adapter $A/SR.seed1/adapter --limit 50 \
      --out $OUT/analysis/invariance_SR.json
  sr analyze --kind invariance --mode nm --data $D/test_hard.jsonl \
      --transcripts $R/NM.test_hard.seed1.transcripts.jsonl --adapter $A/NM.seed1/adapter --limit 50 \
      --out $OUT/analysis/invariance_NM.json
  sr analyze --kind dependency --data $D/test_hard.jsonl --transcripts $R/SR.test_hard.seed1.transcripts.jsonl \
      --adapter $A/SR.seed1/adapter --limit 200 --out $OUT/analysis/dependency.json
  sr analyze --kind permutation --data $D/test_hard.jsonl --transcripts $R/SR.test_hard.seed1.transcripts.jsonl \
      --adapter $A/SR.seed1/adapter --limit 500 --out $OUT/analysis/permutation.json
  sr report --results $R --stage S5 --out $R/report.md
  # S5c: benchmark ngoài (MemAgent HotpotQA, PARSER 2Wiki: sub-EM; LongBench, FRAMES: giám khảo)
  for F in $OUT/ext/memagent.jsonl $OUT/ext/parser.jsonl; do
    sr evaluate --system SR --data $F --adapter $A/SR.seed1/adapter --metric sub_em --out $OUT/s5c
    sr evaluate --system B1 --data $F --adapter $A/B1.seed1/adapter --metric sub_em --out $OUT/s5c
    sr evaluate --system B0 --data $F $(b0l) --metric sub_em --out $OUT/s5c
  done
  if [[ -n "$JUDGE" ]]; then
    for F in $OUT/ext/longbench_*.jsonl $OUT/ext/frames.jsonl; do
      sr evaluate --system SR --data $F --adapter $A/SR.seed1/adapter --sampled --metric judge --judge $JUDGE --out $OUT/s5c
      sr evaluate --system B1 --data $F --adapter $A/B1.seed1/adapter --sampled --metric judge --judge $JUDGE --out $OUT/s5c
    done
  fi
  sr report --results $OUT/s5c --stage external --metric sub_em --out $OUT/s5c/report_sub_em.md
  if [[ -n "$JUDGE" ]]; then
    sr report --results $OUT/s5c --stage external --metric judge --out $OUT/s5c/report_judge.md
  fi
fi
