#!/usr/bin/env bash
# SealedRead — lộ trình S0 → S5 trên backbone chính Qwen3-4B-Instruct-2507 (đề xuất v3.5).
# Hướng dẫn từng bước: HUONG_DAN_S0.md.
#   STAGE=fetch  tải dữ liệu gốc và file benchmark ngoài (một lần)
#   STAGE=S0a    dựng dữ liệu (closed-book, paraphrase, prepare-data, check-data)
#   STAGE=S0v    kiểm tra vLLM trên 20 câu (bắt buộc trước S0b)
#   STAGE=S0b    cổng G1, G2          STAGE=S0c  benchmark ngoài + hiệu chuẩn     STAGE=S0d  dò prompt B0
#   STAGE=S0     chạy S0a → S0d       STAGE=S1 … S5                                STAGE=all  tất cả
# Yêu cầu: GPU 80 GB trở lên (128K), vllm >= 0.31, transformers, peft.
#   STAGE=S1p    chỉ chạy pilot 200 câu của teacher (đo tốc độ, cổng 30%); STAGE=S1 chạy tiếp từ đó
# Chia card (xem scripts/gpu_jobs.sh): MODEL_GPUS="0,1" (mô hình 4B, TP=2), TEACHER_GPUS="0,1,2,3" (teacher, TP=4),
#   GPUS="0 1 2 3 4 5 6 7" hoặc "0,1 2,3": các lệnh độc lập chạy song song, mỗi lệnh một ô (log trong $OUT/logs).
# Tên file kết quả: {hệ}.{tập}.seed{seed}.scores.jsonl — không bao giờ ghi đè lẫn nhau.
set -euo pipefail
shopt -s nullglob               # file benchmark nào chưa có thì bỏ qua, không làm hỏng lệnh

CFG=${CFG:-configs/default.yaml}
RAW=${RAW:-raw}                 # HotpotQA / 2Wiki / MuSiQue gốc
EXT=${EXT:-external}            # MemAgent, PARSER, LongBench, FRAMES
OUT=${OUT:-runs/qwen3-4b}
BASE=${BASE:-Qwen/Qwen3-4B-Instruct-2507}
TEACHER=${TEACHER:-}            # checkpoint teacher ~27B FP8 (chốt ở S0); cần cho S0a (paraphrase) và S1
JUDGE=${JUDGE:-}                # URL OpenAI-compatible của giám khảo (LongBench, FRAMES); trống = bỏ qua
B0_TRIALS=${B0_TRIALS:-6}       # = số lần thử SealedRead đã dùng trên dev (quy tắc công tâm)
SEEDS=${SEEDS:-1}               # luật seed: chạy 1 trước; thêm "2 3" nếu report báo cần
EXTRA=${EXTRA:-auto}            # test_extra_128k: auto = theo luật cỡ mẫu ở S3; 1 = luôn chạy; 0 = không
NG=${NG:-500}                   # số câu dev cho cổng G1/G2 (đề xuất: 500)
STAGE=${STAGE:-all}
S0B_SKIP=${S0B_SKIP:-}          # hàng S0b bỏ qua, vd "G1-b'" trên card 24 GB (HF 128K không vừa); chạy ở máy khác
SR_SET=${SR_SET:-}              # cờ thêm cho mọi lệnh, vd "--set model.vllm_score_method=trie"
TEACHER_SET=${TEACHER_SET:-}    # cờ thêm riêng cho teacher (ngữ cảnh đã tự đặt: 32K paraphrase, 64K trace)
CALIB_PROMPT=${CALIB_PROMPT:-}  # prompt của bài trích cho hiệu chuẩn B0 ({context}, {question}); trống = prompt CoT của mã
JUDGE_PROMPT=${JUDGE_PROMPT:-}  # prompt giám khảo của bài trích; trống = prompt mặc định
D=$OUT/data
CAPS=$OUT/caps.yaml
B0L=$OUT/s0/b0_layout.json

# STAGE=S0 chạy S0a, S0v, S0b, S0c, S0d; STAGE=all chạy mọi giai đoạn
run() { [[ "$STAGE" == "all" || "$STAGE" == "$1" || ( "$1" == "$STAGE"? && "$STAGE" == S0 ) ]]; }
sr() {   # mọi lệnh dùng config chính + trần token đo ở pilot (nếu đã có)
  local extra=()
  [[ -f $CAPS ]] && extra=(--config "$CAPS")
  $(gpu_env) python -m sealedread --config "$CFG" "${extra[@]}" $(gpu_tp) $SR_SET "$@"
}
b0l() { [[ -f $B0L ]] && echo "--layout-file $B0L" || true; }
need_teacher() { [[ -n "$TEACHER" ]] || { echo "!! đặt TEACHER=<checkpoint teacher ~27B FP8>"; exit 1; }; }

source "$(dirname "$0")/gpu_jobs.sh"   # MODEL_GPUS, TEACHER_GPUS, GPUS: on_gpu, wait_gpus, teacher

TRAIN=(hotpotqa=$RAW/hotpot_train_v1.1.json 2wiki=$RAW/2wiki/train.json musique=$RAW/musique_ans_v1.0_train.jsonl)
DEV=(hotpotqa=$RAW/hotpot_dev_distractor_v1.json 2wiki=$RAW/2wiki/dev.json musique=$RAW/musique_ans_v1.0_dev.jsonl)
scan_ext() {
  MEM=($EXT/memagent_hotpotqa/*.json)
  PARSER=($EXT/parser_2wiki/*.json)
  LB=($EXT/longbench/*.jsonl)
  FR=($EXT/frames/*.tsv)
  EXTFILES=("${MEM[@]}" "${PARSER[@]}" "${LB[@]}" "${FR[@]}")
}
scan_ext

# ---------------------------------------------------------------- tải dữ liệu (một lần)
if run fetch; then
  [[ -f $RAW/hotpot_dev_distractor_v1.json ]] || sr fetch --what raw --out $RAW
  [[ -d $EXT/longbench ]] || sr fetch --what external --out $EXT
  if (( ${#FR[@]} )) || [[ -d $EXT/frames ]]; then
    sr fetch --what frames-articles --tsv $EXT/frames/test.tsv --out $EXT/frames/articles.json
  fi
  scan_ext
fi

# ---------------------------------------------------------------- S0a: dựng dữ liệu
if run S0a; then
  need_teacher
  mkdir -p $D
  (( ${#EXTFILES[@]} )) || echo "!! chưa có file benchmark ngoài trong $EXT: không loại được câu trùng (chạy STAGE=fetch)"
  # closed-book trên đúng mẫu câu ứng viên train (trước khi dựng ngữ cảnh), rồi viết lại câu (paraphrase)
  [[ -f $D/closed_book_train.json ]] || sr closed-book --train "${TRAIN[@]}" --model $BASE --out $D/closed_book_train.json
  [[ -f $D/paraphrases.json ]] || teacher --set model.max_model_len=32768 paraphrase --train "${TRAIN[@]}" --closed-book $D/closed_book_train.json \
      --model $TEACHER --out $D/paraphrases.json
  # dựng dữ liệu một lần: loại câu đã biết, nhóm không cần ngữ cảnh, cân bằng nguồn, test_cf, test_extra_128k
  sr prepare-data --train "${TRAIN[@]}" --dev "${DEV[@]}" --external "${EXTFILES[@]}" \
      --closed-book $D/closed_book_train.json --paraphrases $D/paraphrases.json --tokenizer $BASE --out $D
  sr closed-book --data $D/dev.jsonl --model $BASE --out $D/closed_book_dev.json
  sr closed-book --data $D/test_cf.jsonl --model $BASE --out $D/closed_book_cf.json
  # FAIL ở đây là kết quả cần bàn (vd closed-book dev > 15%), không phải lỗi chạy: dữ liệu đã dựng xong
  if ! sr check-data --data $D/train.jsonl $D/dev.jsonl $D/test_hard.jsonl $D/test_easy.jsonl $D/test_cf.jsonl \
      --closed-book-dev $D/closed_book_dev.json --closed-book-cf $D/closed_book_cf.json | tee $OUT/s0_check_data.txt; then
    echo "!! check-data có mục FAIL: xem $OUT/s0_check_data.txt và gửi lại (các bước sau vẫn chạy được)"
  fi
fi

# ---------------------------------------------------------------- S0v: kiểm tra vLLM (20 câu)
if run S0v; then
  V=$OUT/s0/vllm_check
  mkdir -p $V
  # (1) 128K trên vLLM: phương pháp chấm ID phải đọc prefix cache
  sr evaluate --system G2-full --data $D/dev.jsonl --length 128000 --limit 20 --tag check128k --out $V
  # (2) 8K: vLLM và HF phải chọn cùng ID
  sr evaluate --system G2-full --data $D/dev.jsonl --length 8000 --limit 20 --tag check8k_vllm --out $V
  sr --backend hf evaluate --system G2-full --data $D/dev.jsonl --length 8000 --limit 20 --tag check8k_hf --out $V
  python - "$V" <<'PY' | tee $V/verdict.txt
import json, sys
from pathlib import Path
V = Path(sys.argv[1])
cost = json.load(open(V / "G2-full.check128k.seed1.cost.json"))
st = {**cost.get("backend", {}), **cost}
method = st.get("score_method"); hit = st.get("prefix_cache_hit_rate")
def rounds(tag):
    out = {}
    for line in open(V / f"G2-full.{tag}.seed1.transcripts.jsonl"):
        t = json.loads(line)
        out[t["qid"]] = [e["ids"] for e in t["events"] if e["t"] == "locate"]
    return out
a, b = rounds("check8k_vllm"), rounds("check8k_hf")
same = sum(a[q] == b.get(q) for q in a)
print(f"score_method = {method}; prefix_cache_hit_rate = {hit}")
print(f"8K: vLLM và HF chọn cùng ID ở {same}/{len(a)} câu")
if hit is None:
    print("CẢNH BÁO: vLLM không báo tỉ lệ trúng prefix cache; so thời gian chạy 128K với 8K trong log")
ok = len(a) > 0 and method in ("prompt_logprob_start", "trie") and (hit is None or hit > 0.9) and same >= 0.9 * len(a)
print("VLLM_CHECK_PASS" if ok else "VLLM_CHECK_FAIL: xem mục 'Nếu S0v không qua' trong HUONG_DAN_S0.md")
sys.exit(0 if ok else 3)
PY
fi

# ---------------------------------------------------------------- S0b: cổng G1, G2 (dev, zero-shot)
if run S0b; then
  [[ -f $OUT/s0/vllm_check/verdict.txt ]] && grep -q VLLM_CHECK_PASS $OUT/s0/vllm_check/verdict.txt || \
      { [[ "${FORCE:-0}" == 1 ]] || { echo "!! chạy STAGE=S0v trước (hoặc FORCE=1)"; exit 1; }; }
  # G1: dán oracle hết G rồi mới trả lời, NG câu dev ở 128K; (b′) tự chạy HF (khung đầy đủ)
  for S in "G1-b" "G1-b'" "G1-d"; do
    [[ " $S0B_SKIP " == *" $S "* ]] && { echo ">> bỏ qua $S (S0B_SKIP)"; continue; }
    on_gpu "S0b_${S//\'/p}" sr evaluate --system "$S" --data $D/dev.jsonl --length 128000 --limit $NG --tag dev \
        --out $OUT/s0/gates
  done
  # G2: Recall@3 vòng 1 của <locate> zero-shot (đầy đủ vs tham lam) so với BM25 và dense + reranker
  for S in G2-full G2-greedy G2-bm25 G2-dense; do
    [[ " $S0B_SKIP " == *" $S "* ]] && { echo ">> bỏ qua $S (S0B_SKIP)"; continue; }
    on_gpu "S0b_$S" sr evaluate --system $S --data $D/dev.jsonl --length 64000 128000 --limit $NG --tag dev \
        --out $OUT/s0/gates
  done
  wait_gpus
  sr report --results $OUT/s0/gates --stage S0 --out $OUT/s0/gates_report.md
fi

# ---------------------------------------------------------------- S0c: benchmark ngoài, hiệu chuẩn harness
if run S0c; then
  mkdir -p $OUT/ext
  if (( ${#MEM[@]} )); then
    sr build-external --kind memagent --file "${MEM[@]}" \
        --label-gold hotpotqa=$RAW/hotpot_dev_distractor_v1.json --tokenizer $BASE --out $OUT/ext/memagent.jsonl
  else
    echo ">> bỏ qua MemAgent: chưa có $EXT/memagent_hotpotqa/*.json (STAGE=fetch)"
  fi
  if (( ${#PARSER[@]} )); then
    sr build-external --kind parser --file "${PARSER[@]}" --tokenizer $BASE --out $OUT/ext/parser.jsonl
  else
    echo ">> bỏ qua PARSER 2Wiki: chưa có file trong $EXT/parser_2wiki/ (đặt tay, xem HUONG_DAN_S0.md)"
  fi
  for F in "${LB[@]}"; do
    T=$(basename $F .jsonl)
    sr build-external --kind longbench --task $T --file $F --tokenizer $BASE --out $OUT/ext/longbench_$T.jsonl
  done
  if (( ${#FR[@]} )) && [[ -f $EXT/frames/articles.json ]]; then
    sr build-external --kind frames --file "${FR[@]}" --articles $EXT/frames/articles.json \
        --tokenizer $BASE --out $OUT/ext/frames.jsonl
  else
    echo ">> bỏ qua FRAMES: thiếu $EXT/frames/test.tsv hoặc articles.json (STAGE=fetch)"
  fi
  # hiệu chuẩn: B0 theo đúng giao thức của bài trích (4 mẫu, 10K output, 120K input, giám khảo)
  CAL=($OUT/ext/longbench_*.jsonl $OUT/ext/frame[s].jsonl)     # [s]: nullglob bỏ file chưa có
  if [[ -n "$JUDGE" ]] && (( ${#CAL[@]} )); then
    for F in "${CAL[@]}"; do
      on_gpu "S0c_calib_$(basename $F .jsonl)" sr evaluate --system B0 --data $F --sampled --metric judge --judge $JUDGE \
          ${CALIB_PROMPT:+--prompt-file $CALIB_PROMPT} ${JUDGE_PROMPT:+--judge-prompt-file $JUDGE_PROMPT} \
          --out $OUT/s0/calib
    done
    wait_gpus
      sr report --results $OUT/s0/calib --stage calib --metric judge --out $OUT/s0/calib_report.md
  else
    echo ">> bỏ qua hiệu chuẩn harness: cần JUDGE=<url giám khảo> và file LongBench/FRAMES"
  fi
fi

# ---------------------------------------------------------------- S0d: dò prompt B0 (quy tắc công tâm)
if run S0d; then
  sr b0-search --data $D/dev.jsonl --model $BASE --trials $B0_TRIALS --length 128000 --limit $NG --out $B0L
fi

# ---------------------------------------------------------------- S1p: pilot của teacher (vài giờ)
# 200 câu cho mỗi loại trace: tỉ lệ qua cổng, chế độ (teacher/oracle), ước tính thời gian sinh đủ trace.
# Tiến độ lưu trong traces/*/_progress: S1 dùng lại pilot này, không chạy lại.
if run S1p; then
  need_teacher
  for K in protocol cot; do
    teacher --set model.max_model_len=65536 gen-traces --kind $K --pilot-only --train $D/train.jsonl --val $D/val.jsonl \
        --teacher $TEACHER --out $OUT/traces/$K
  done
  echo ">> xem $OUT/traces/protocol/pilot_summary.json và $OUT/traces/cot/pilot_summary.json"
fi

# ---------------------------------------------------------------- S1: trace teacher, trần token
# Bị ngắt (mất điện, Ctrl-C, lỗi) thì chạy lại đúng lệnh này: nó tiếp tục từ khối câu đã lưu.
if run S1; then
  need_teacher
  teacher --set model.max_model_len=65536 gen-traces --kind protocol --train $D/train.jsonl --val $D/val.jsonl --teacher $TEACHER --out $OUT/traces/protocol
  teacher --set model.max_model_len=65536 gen-traces --kind cot --train $D/train.jsonl --val $D/val.jsonl --teacher $TEACHER \
      --protocol-fallback $OUT/traces/protocol --out $OUT/traces/cot
  # trần token mỗi thẻ = p99 trên trace pilot, đo bằng tokenizer của học viên → caps.yaml (tự nạp ở các bước sau)
  sr caps --traces $OUT/traces/protocol/pilot.jsonl --tokenizer $BASE --out $CAPS
fi

# ---------------------------------------------------------------- S2: SFT LoRA cho SR, NM, B1
if run S2; then
  for seed in $SEEDS; do
    for SYS in SR NM B1; do
      K=$([[ $SYS == B1 ]] && echo cot || echo protocol)
      on_gpu "S2_$SYS.seed$seed" sr sft --system $SYS --train-examples $D/train.jsonl --train-traces $OUT/traces/$K/train.jsonl \
          --val-examples $D/val.jsonl --val-traces $OUT/traces/$K/val.jsonl --model $BASE --seed $seed \
          --out $OUT/ckpt/sft/$SYS.seed$seed
    done
  done
  wait_gpus
fi

# ---------------------------------------------------------------- S3: dev, điểm quyết định, luật cỡ mẫu
if run S3; then
  A=$OUT/ckpt/sft
  for SYS in SR NM B1; do
    on_gpu "S3_$SYS" sr evaluate --system $SYS --data $D/dev.jsonl --adapter $A/$SYS.seed1/adapter --out $OUT/s3
  done
  on_gpu S3_B0 sr evaluate --system B0 --data $D/dev.jsonl $(b0l) --out $OUT/s3
  wait_gpus
  sr report --results $OUT/s3 --stage S3 --out $OUT/s3/report.md
  echo ">> Đọc 'S3 decision' và 'sample-size rule' trong $OUT/s3/report.md"
fi

# ---------------------------------------------------------------- S4: một vòng ReST-EM
rest_em_round() {   # một vòng ReST-EM cho một hệ, một seed: lấy mẫu → chọn → huấn luyện tiếp
  local SYS=$1 seed=$2 K
  K=$([[ $SYS == B1 ]] && echo cot || echo protocol)
  sr sample --system $SYS --data $D/train.jsonl --adapter $OUT/ckpt/sft/$SYS.seed$seed/adapter --seed $seed \
      --out $OUT/rest_em/$SYS.seed$seed.samples.jsonl          # --max-concurrent tự chọn theo KV cache
  sr rest-em-select --system $SYS --data $D/train.jsonl --samples $OUT/rest_em/$SYS.seed$seed.samples.jsonl \
      --out $OUT/rest_em/$SYS.seed$seed.kept.jsonl
  # bước M: tiếp tục huấn luyện chính adapter SFT, chỉ trên mẫu tự sinh
  sr sft --system $SYS --train-examples $D/train.jsonl --train-traces $OUT/rest_em/$SYS.seed$seed.kept.jsonl \
      --val-examples $D/val.jsonl --val-traces $OUT/traces/$K/val.jsonl --model $BASE \
      --init-adapter $OUT/ckpt/sft/$SYS.seed$seed/adapter --seed $seed --out $OUT/ckpt/rest/$SYS.seed$seed
}
if run S4; then
  for seed in $SEEDS; do
    for SYS in SR NM B1; do
      on_gpu "S4_$SYS.seed$seed" rest_em_round $SYS $seed
    done
  done
  wait_gpus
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
      for S in SR NM B1; do
        on_gpu "S5_$S.$SET.seed$seed" sr evaluate --system $S --data $F --adapter $A/$S.seed$seed/adapter --seed $seed --out $R
      done
    done
    for SET in "${MAIN[@]}"; do
      F=$D/$SET.jsonl
      on_gpu "S5_B3.$SET.seed$seed" sr evaluate --system B3 --data $F --adapter $A/SR.seed$seed/adapter --seed $seed --out $R
      on_gpu "S5_SR-oracle.$SET.seed$seed" sr evaluate --system SR-oracle --data $F --adapter $A/SR.seed$seed/adapter \
          --seed $seed --out $R
      on_gpu "S5_NM-oracle.$SET.seed$seed" sr evaluate --system NM-oracle --data $F --adapter $A/NM.seed$seed/adapter \
          --seed $seed --out $R
    done
  done
  for SET in "${SETS[@]}"; do
    on_gpu "S5_B0.$SET" sr evaluate --system B0 --data $D/$SET.jsonl $(b0l) --out $R
  done
  # ablation (128K, test khó): R_max = 1; <locate> chỉ thấy <reason> cuối; giải mã ID tham lam
  for S in SR-Rmax1 SR-lastreason SR-greedy; do
    on_gpu "S5_$S" sr evaluate --system $S --data $D/test_hard.jsonl --length 128000 --tag test_hard_128k \
        --adapter $A/SR.seed1/adapter --out $R
  done
  # hoán đổi bộ chọn (6.6)
  on_gpu S5_B3-BM25 sr evaluate --system B3-BM25 --data $D/test_hard.jsonl --adapter $A/SR.seed1/adapter --out $R
  on_gpu S5_NM-BM25 sr evaluate --system NM-BM25 --data $D/test_hard.jsonl --adapter $A/NM.seed1/adapter --out $R
  on_gpu S5_NM-R sr evaluate --system NM-R    --data $D/test_hard.jsonl --adapter $A/NM.seed1/adapter --out $R
  # bậc 2: ProxyCoT-RL và đối chứng RL ngữ cảnh dài (checkpoint đặt trong config: model.proxycot_rl / longctx_rl)
  on_gpu S5_PC sr evaluate --system PC --data $D/test_hard.jsonl --out $OUT/s5_tier2
  on_gpu S5_LC sr evaluate --system LC --data $D/test_hard.jsonl --out $OUT/s5_tier2
  # S5b: tách che / vị trí (khung đầy đủ, HF) + phép thử cấu trúc
  on_gpu S5_SR-full sr evaluate --system SR-full --data $D/test_hard.jsonl --adapter $A/SR.seed1/adapter --out $R
  wait_gpus      # các phân tích dưới đây đọc transcript SR/NM test_hard vừa chạy
  on_gpu S5_inv_SR sr analyze --kind invariance --mode sealed --data $D/test_hard.jsonl \
      --transcripts $R/SR.test_hard.seed1.transcripts.jsonl --adapter $A/SR.seed1/adapter --limit 50 \
      --out $OUT/analysis/invariance_SR.json
  on_gpu S5_inv_NM sr analyze --kind invariance --mode nm --data $D/test_hard.jsonl \
      --transcripts $R/NM.test_hard.seed1.transcripts.jsonl --adapter $A/NM.seed1/adapter --limit 50 \
      --out $OUT/analysis/invariance_NM.json
  on_gpu S5_dependency sr analyze --kind dependency --data $D/test_hard.jsonl --transcripts $R/SR.test_hard.seed1.transcripts.jsonl \
      --adapter $A/SR.seed1/adapter --limit 200 --out $OUT/analysis/dependency.json
  on_gpu S5_permutation sr analyze --kind permutation --data $D/test_hard.jsonl --transcripts $R/SR.test_hard.seed1.transcripts.jsonl \
      --adapter $A/SR.seed1/adapter --limit 500 --out $OUT/analysis/permutation.json
  wait_gpus
  sr report --results $R --stage S5 --out $R/report.md
  # S5c: benchmark ngoài (MemAgent HotpotQA, PARSER 2Wiki: sub-EM; LongBench, FRAMES: giám khảo)
  for F in $OUT/ext/memagent.jsonl $OUT/ext/parser.jsonl; do
    [[ -f $F ]] || { echo ">> bỏ qua $F (chưa dựng ở S0c)"; continue; }
    N=$(basename $F .jsonl)
    on_gpu "S5c_SR.$N" sr evaluate --system SR --data $F --adapter $A/SR.seed1/adapter --metric sub_em --out $OUT/s5c
    on_gpu "S5c_B1.$N" sr evaluate --system B1 --data $F --adapter $A/B1.seed1/adapter --metric sub_em --out $OUT/s5c
    on_gpu "S5c_B0.$N" sr evaluate --system B0 --data $F $(b0l) --metric sub_em --out $OUT/s5c
  done
  if [[ -n "$JUDGE" ]]; then
    for F in $OUT/ext/longbench_*.jsonl $OUT/ext/frame[s].jsonl; do
      N=$(basename $F .jsonl)
      on_gpu "S5c_SR.$N" sr evaluate --system SR --data $F --adapter $A/SR.seed1/adapter --sampled --metric judge \
          --judge $JUDGE --out $OUT/s5c
      on_gpu "S5c_B1.$N" sr evaluate --system B1 --data $F --adapter $A/B1.seed1/adapter --sampled --metric judge \
          --judge $JUDGE --out $OUT/s5c
    done
  fi
  wait_gpus
  sr report --results $OUT/s5c --stage external --metric sub_em --out $OUT/s5c/report_sub_em.md
  if [[ -n "$JUDGE" ]]; then
    sr report --results $OUT/s5c --stage external --metric judge --out $OUT/s5c/report_judge.md
  fi
fi
