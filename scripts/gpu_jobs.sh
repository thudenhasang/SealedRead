# Dùng chung cho run_pipeline.sh và run_qwen35.sh (source sau khi đã có biến OUT).
# Chia card. Một nhóm card = danh sách cách nhau bằng dấu phẩy, vd "0,1"; mô hình chạy trên nhóm đó
# với tensor parallel = số card trong nhóm (tự đặt).
#   MODEL_GPUS="0,1"            card cho các lệnh mô hình chạy lần lượt (trống = card mặc định, TP=1)
#   TEACHER_GPUS="0,1,2,3"      card cho teacher (trống = như MODEL_GPUS)
#   GPUS="0 1 2 3 4 5 6 7"      các lệnh độc lập chạy song song, mỗi lệnh một "ô"; ô có thể là nhóm:
#   GPUS="0,1 2,3"              hai ô, mỗi ô 2 card (TP=2). Trống = chạy lần lượt.
MODEL_GPUS=${MODEL_GPUS:-}
TEACHER_GPUS=${TEACHER_GPUS:-}
GPUS=${GPUS:-}
TEACHER_SET=${TEACHER_SET:-}
SLOT_GPUS=""                    # nhóm card của lệnh đang chạy (on_gpu / teacher đặt)

# gpu_args: tiền tố "env CUDA_VISIBLE_DEVICES=..." và cờ tensor parallel cho lệnh python hiện tại
gpu_env() { local g=${SLOT_GPUS:-$MODEL_GPUS}; [[ -n "$g" ]] && echo "env CUDA_VISIBLE_DEVICES=$g" || true; }
gpu_tp() {
  local g=${SLOT_GPUS:-$MODEL_GPUS}
  [[ -n "$g" ]] || return 0
  local IFS=,; local a=($g)
  echo "--set model.tensor_parallel_size=${#a[@]}"
}

# on_gpu <tên> <lệnh...>: không có GPUS thì chạy ngay; có GPUS thì chạy nền trên ô đang rảnh
declare -A BUSY=() JOB=()
LOGS=$OUT/logs
gpu_failed() {   # một lệnh nền lỗi: dừng các lệnh nền còn lại rồi thoát
  echo "!! $1 lỗi (card $2), xem $LOGS/$1.log; dừng các lệnh nền khác"
  kill $(jobs -p) 2>/dev/null || true
  exit 1
}
on_gpu() {
  local name=$1; shift
  if [[ -z "$GPUS" ]]; then "$@"; return; fi
  mkdir -p "$LOGS"
  local g pid
  while :; do
    for g in $GPUS; do
      pid=${BUSY[$g]:-}
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then continue; fi
      if [[ -n "$pid" ]]; then wait "$pid" || gpu_failed "${JOB[$g]}" "$g"; fi
      ( SLOT_GPUS=$g; "$@" ) > "$LOGS/$name.log" 2>&1 &
      BUSY[$g]=$!
      JOB[$g]=$name
      echo ">> $name → card $g (log: $LOGS/$name.log)"
      return
    done
    sleep 10
  done
}
wait_gpus() {   # chờ mọi lệnh nền xong; một lệnh lỗi là dừng
  local g
  for g in "${!BUSY[@]}"; do
    wait "${BUSY[$g]}" || gpu_failed "${JOB[$g]}" "$g"
  done
  BUSY=() JOB=()
}
teacher() {   # lệnh teacher: chạy trên TEACHER_GPUS (TP = số card); trống = như MODEL_GPUS
  local old=$SLOT_GPUS
  SLOT_GPUS=${TEACHER_GPUS:-$MODEL_GPUS}
  sr $TEACHER_SET "$@" || { local rc=$?; SLOT_GPUS=$old; return $rc; }
  SLOT_GPUS=$old
}
