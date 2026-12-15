# Hướng dẫn chạy S0 và sinh trace teacher (máy 2× 3090 + 2× 4090)

Máy này làm hai việc:

- **Chạy thử nhanh S0:** dựng dữ liệu, kiểm tra vLLM, chạy thử hai cổng G1, G2 trên 50 câu. Mục đích là biết code chạy đúng trên GPU thật và có số G1/G2 sơ bộ.
- **S1:** teacher sinh trace để huấn luyện. Trace sinh trên server thì không mang ra được, nên làm ở đây.

S0 đầy đủ (G1/G2 500 câu, hiệu chuẩn có giám khảo, dò prompt B0) và huấn luyện chạy trên server, dùng dữ liệu và trace mang từ máy này sang.

Mọi lệnh chạy từ thư mục gốc của repo. Script chính là `scripts/run_pipeline.sh`; chọn bước bằng biến `STAGE`.

| Thứ tự | Lệnh | Chạy trên | Thời gian ước | Ra gì |
|---|---|---|---|---|
| 0 | cài đặt | | 30 phút | `pytest` xanh |
| 1 | `STAGE=fetch` | mạng | 1–2 giờ | `raw/`, `external/` |
| 2 | `STAGE=S0a` | 3090 (4B) + cả 4 card (teacher) | nửa ngày | `data/`, `s0_check_data.txt` |
| 3 | `STAGE=S0v` | 3090 | 1–2 giờ | `verdict.txt` (phải PASS) |
| 4 | `STAGE=S0b` (50 câu) | 2 cặp card song song | vài giờ | `s0/gates_report.md` (sơ bộ) |
| 5 | `STAGE=S1p` | cả 4 card | vài giờ | pilot teacher + ước tính thời gian |
| 6 | `STAGE=S1` | cả 4 card | khoảng 1–2 ngày | `traces/`, `caps.yaml` |
| 7 | `STAGE=S0c` | CPU | dưới 1 giờ | `ext/*.jsonl` |

Thời gian là ước rất thô. S0v và S1p sẽ cho số thật. **Chạy từng bước**, xem kết quả xong mới chạy bước sau.

---

## Máy và cách chia card

Mỗi card 24 GB, nên không card nào chạy một mình được việc nặng:

- **Mô hình 4B ở 128K cần khoảng 27 GB:** ghép 2 card 3090 (tensor parallel = 2).
- **Teacher 27B FP8 có khoảng 30 GB trọng số:** dùng cả 4 card (tensor parallel = 4). Phần bộ nhớ còn lại dành cho ngữ cảnh, nên teacher chạy được nhiều câu cùng lúc. Đó là chỗ quyết định tốc độ sinh trace.
- **S0b (chạy thử):** chia thành 2 cặp card, cặp 3090 và cặp 4090; mỗi cặp chạy một hàng.
- **G1-b′** (chạy HF ở 128K) không vừa card 24 GB, nên bỏ qua ở máy này và chạy trên server.

Xem số thứ tự card:

```bash
nvidia-smi -L
```

Hướng dẫn này giả sử 3090 là card 0, 1 và 4090 là card 2, 3. **Nếu thứ tự khác thì đổi số trong các biến bên dưới cho đúng.**

Cần thêm:

- Python ≥ 3.10, CUDA chạy được vLLM ≥ 0.31.
- Ổ đĩa trống ≥ 150 GB.
- Chạy trong `tmux` hoặc `screen`, vì S1 chạy 1–2 ngày.
- Không có tiến trình nào khác trên các card (xem `nvidia-smi`). Nếu một card đang nối màn hình thì thêm `--set model.gpu_memory_utilization=0.85` vào `SR_SET`.

---

## Bước 0. Cài đặt và tự kiểm

```bash
git clone https://github.com/thudenhasang/sealedread
cd sealedread
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train,serve,retrieval,judge,fetch,dev]"
```

Kiểm phiên bản vLLM (phải ≥ 0.31):

```bash
python -c "import vllm; print(vllm.__version__)"
```

Chạy test, phải ra `93 passed`:

```bash
pytest -q
```

Chạy thử cả pipeline bằng mô hình tí hon trên CPU (vài phút, chỉ để biết mã chạy được):

```bash
python -m sealedread smoke --out runs/smoke
```

Tạo thư mục log:

```bash
mkdir -p logs
```

Nếu Hugging Face báo giới hạn lượt tải, đăng nhập bằng `huggingface-cli login` (hoặc đặt `HF_TOKEN`).

---

## Biến môi trường (đặt một lần cho cả phiên tmux)

```bash
export TEACHER=<tên checkpoint teacher ~27B FP8>
export MODEL_GPUS=0,1                                 # mô hình 4B: cặp 3090
export TEACHER_GPUS=0,1,2,3                           # teacher: cả 4 card
export SR_SET="--set model.max_model_len=160000"      # 4B trên 2 card 24 GB: đủ cho 128K, vừa bộ nhớ
```

- Script tự đặt tensor parallel theo số card trong mỗi biến (2 cho `MODEL_GPUS`, 4 cho `TEACHER_GPUS`).
- Ngữ cảnh teacher cũng tự đặt: 32K khi viết lại câu hỏi, 64K khi sinh trace. `SR_SET` ở trên không ảnh hưởng tới teacher.
- **Không đặt `JUDGE`.** Giám khảo chạy trên server.
- **TEACHER:** hai anh em chốt tên với nhau. Ứng viên trong repo là `Qwen/Qwen3.6-27B-FP8`, **chưa kiểm là có thật**. Kiểm bằng lệnh dưới: in ra tên là có, báo lỗi `RepositoryNotFound` là không có.

```bash
python -c "from huggingface_hub import model_info; print(model_info('Qwen/Qwen3.6-27B-FP8').id)"
```

---

## Bước 1. Tải dữ liệu: `STAGE=fetch`

```bash
STAGE=fetch bash scripts/run_pipeline.sh 2>&1 | tee logs/fetch.log
```

Lệnh này tải:

- `raw/`: HotpotQA, 2WikiMultihopQA, MuSiQue (train + dev).
- `external/`: MemAgent HotpotQA, LongBench, FRAMES, và các bài Wikipedia của FRAMES.
  - Phần Wikipedia mất khoảng 10–30 phút. Bị ngắt thì cứ chạy lại, nó tải tiếp từ chỗ dừng.

File PARSER 2Wiki không tự tải được và S0 không cần, script tự bỏ qua.

---

## Bước 2. Dựng dữ liệu: `STAGE=S0a`

```bash
STAGE=S0a bash scripts/run_pipeline.sh 2>&1 | tee logs/S0a.log
```

Các việc chạy theo thứ tự:

1. closed-book trên câu train: mô hình 4B trả lời không cần ngữ cảnh, để loại những câu nó đã biết;
2. teacher viết lại câu hỏi (cả 4 card);
3. `prepare-data`: dựng các tập;
4. closed-book trên dev và test_cf;
5. `check-data`: kiểm tra các mục (1)–(5).

Bước 1 và 2 chạy xong là có file; chạy lại S0a sẽ bỏ qua hai bước đó.

**Xem kết quả:**

- `runs/qwen3-4b/s0_check_data.txt`:
  - Có mục `FAIL` thì script **vẫn chạy tiếp**. Đây là kết quả cần gửi lại, không phải lỗi máy.
  - (1), (4), (5) FAIL: có thể là lỗi dữ liệu, báo ngay.
  - (2), (3) FAIL: ghi lại để bàn, không cần dừng.
- Xem 5 câu teacher viết lại: phải là câu hỏi tiếng Anh gọn, giữ tên riêng, không có `<think>`.

```bash
python -c "import json,itertools; d=json.load(open('runs/qwen3-4b/data/paraphrases.json')); print(len(d)); [print(v) for v in itertools.islice(d.values(), 5)]"
```

---

## Bước 3. Kiểm tra vLLM trên 20 câu: `STAGE=S0v`

```bash
STAGE=S0v bash scripts/run_pipeline.sh 2>&1 | tee logs/S0v.log
```

Bước này chạy hàng `G2-full` trên 20 câu dev ba lần: 128K trên vLLM, 8K trên vLLM, 8K trên HF.

Kết quả ở `runs/qwen3-4b/s0/vllm_check/verdict.txt`. **Phải có dòng `VLLM_CHECK_PASS`**. Điều kiện để qua:

- `score_method` là `prompt_logprob_start` (hoặc `trie`).
- `prefix_cache_hit_rate` > 0,9. Nếu in `None` kèm `CẢNH BÁO` thì không xét, nhưng nhớ báo lại thời gian chạy.
- Ở 8K, vLLM và HF chọn cùng ID ở ít nhất 18/20 câu.

**Ghi lại thời gian chạy phần 128K** (xem log). Mỗi hàng S0b 50 câu mất khoảng 2–3 lần thời gian đó.

### Nếu S0v không qua

- **`score_method = prompt_logprobs`:** vLLM cũ hơn 0.31. Nâng vLLM, hoặc thêm `--set model.vllm_score_method=trie` vào `SR_SET`, rồi chạy lại S0v. **Giữ `SR_SET` đó cho mọi bước sau.**
- **`prefix_cache_hit_rate` thấp:** thử `trie` như trên. Vẫn thấp thì gửi file `G2-full.check128k.seed1.cost.json`.
- **vLLM và HF chọn khác ID ở nhiều câu:** dừng, gửi hai file `G2-full.check8k_*.seed1.transcripts.jsonl`.

---

## Bước 4. Chạy thử hai cổng G1, G2: `STAGE=S0b` (vài giờ)

```bash
GPUS="0,1 2,3" NG=50 S0B_SKIP="G1-b'" STAGE=S0b bash scripts/run_pipeline.sh 2>&1 | tee logs/S0b.log
```

- `GPUS="0,1 2,3"`: hai cặp card, mỗi cặp chạy một hàng, xong hàng thì nhận hàng tiếp theo.
- `NG=50`: 50 câu dev mỗi hàng, chỉ để chạy thử. Bản 500 câu chạy trên server.
- `S0B_SKIP="G1-b'"`: bỏ G1-b′ vì không vừa card 24 GB; chạy trên server.
- Mỗi hàng ghi log riêng ở `runs/qwen3-4b/logs/S0b_<hàng>.log`. Xem tiến độ:

```bash
tail -f runs/qwen3-4b/logs/S0b_G2-full.log
```

- Một hàng lỗi thì script dừng hàng còn lại và báo tên hàng lỗi. **Gửi ngay file log của hàng đó**: lỗi ở đây cũng sẽ xảy ra trên server.
- Kết quả gộp ở `runs/qwen3-4b/s0/gates_report.md`. Với 50 câu thì số còn dao động nhiều, chỉ để xem sơ bộ.

---

## Bước 5. Pilot của teacher: `STAGE=S1p` (vài giờ)

```bash
STAGE=S1p bash scripts/run_pipeline.sh 2>&1 | tee logs/S1p.log
```

Teacher chạy 200 câu cho mỗi loại trace (protocol và CoT). Cuối mỗi loại, log in ra:

```
>> pilot: 200 câu, 1.50 giờ, qua cổng 45%, chế độ teacher_locate
>> ước tính sinh đủ 3000+300 trace: ~20.0 giờ
```

- **Qua cổng ≥ 30%** thì chế độ là `teacher_locate`; dưới 30% thì là `oracle_locate`. Cả hai đều chạy tiếp được.
- **Gửi ngay hai file** `runs/qwen3-4b/traces/protocol/pilot_summary.json` và `runs/qwen3-4b/traces/cot/pilot_summary.json` để hai anh em quyết có chạy S1 không.
- Pilot đã lưu lại, nên S1 dùng tiếp, không chạy lại.

---

## Bước 6. Sinh trace: `STAGE=S1` (khoảng 1–2 ngày)

```bash
STAGE=S1 bash scripts/run_pipeline.sh 2>&1 | tee -a logs/S1.log
```

- Sinh 3.000 + 300 trace protocol, rồi 3.000 + 300 trace CoT. Cuối cùng đo trần token, ghi ra `caps.yaml`.
- **Bị ngắt** (mất điện, Ctrl-C, lỗi) **thì chạy lại đúng lệnh trên.** Tiến độ được lưu sau mỗi khối câu trong `traces/*/_progress/`, nên nó chạy tiếp từ chỗ dừng và cho ra đúng các trace như khi chạy một mạch.
  - Đừng xóa thư mục `_progress` khi chưa xong.
- Xong thì có `runs/qwen3-4b/traces/protocol/summary.json` và `traces/cot/summary.json`.

---

## Bước 7. Dựng benchmark ngoài: `STAGE=S0c`

```bash
STAGE=S0c bash scripts/run_pipeline.sh 2>&1 | tee logs/S0c.log
```

Bước này chỉ dựng các file trong `runs/qwen3-4b/ext/` (MemAgent, LongBench, FRAMES). Phần hiệu chuẩn tự bỏ qua vì không có `JUDGE`. Xem trong log rằng mỗi file có số câu khác 0.

---

## Gửi lại kết quả

**Gói kết quả S0 (nhỏ):**

```bash
tar czf s0_ketqua.tgz --exclude='*/gates/*.transcripts.jsonl' logs \
    runs/qwen3-4b/s0_check_data.txt runs/qwen3-4b/data/splits_info.json runs/qwen3-4b/s0 \
    runs/qwen3-4b/traces/protocol/pilot_summary.json runs/qwen3-4b/traces/cot/pilot_summary.json
```

**Gói chuyển sang server (lớn, để huấn luyện):** gồm dữ liệu đã dựng, trace, trần token, file benchmark ngoài.

```bash
tar czf sang_server.tgz --exclude='*/_progress' runs/qwen3-4b/data runs/qwen3-4b/traces \
    runs/qwen3-4b/caps.yaml runs/qwen3-4b/ext runs/qwen3-4b/s0
```

Trên server, giải nén ở thư mục gốc của repo (`tar xzf sang_server.tgz`) là các bước sau dùng được ngay.

Kèm thêm: bản vLLM, thời gian chạy phần 128K ở S0v, và thứ tự card (`nvidia-smi -L`).

---

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `!! đặt TEACHER=...` | Chưa `export TEACHER=...` (cần cho S0a, S1p, S1). |
| Teacher lỗi khi nạp trên 4 card (báo số head không chia hết cho 4, hoặc lỗi FP8 trên 3090) | Chỉ dùng 2 card 4090: `export TEACHER_GPUS=2,3`. Chậm hơn, nhưng 4090 có FP8 phần cứng. |
| Bị treo lúc khởi động vLLM nhiều card | `export NCCL_P2P_DISABLE=1` rồi chạy lại. Card tiêu dùng thường không có kết nối trực tiếp giữa các card. |
| vLLM báo không đủ KV cache cho `max_model_len` (mô hình 4B) | Hạ trong `SR_SET`: `--set model.max_model_len=140000`. |
| Hết bộ nhớ GPU | Xem `nvidia-smi`: card không được có tiến trình khác. Card nối màn hình: thêm `--set model.gpu_memory_utilization=0.85` vào `SR_SET`. |
| S1 dừng giữa chừng | Chạy lại đúng lệnh S1, nó chạy tiếp từ chỗ dừng. |
| `!! check-data có mục FAIL` | Không phải lỗi máy. Gửi lại `s0_check_data.txt`. |
| `!! S0b_... lỗi (card ...)` | Xem `runs/qwen3-4b/logs/S0b_....log`, gửi file đó. |
| Cảnh báo `max_model_len ... > the model's limit` | Teacher có cửa sổ ngắn hơn mức đặt; mã tự hạ xuống. Chỉ cần ghi lại. |
| `!! chạy STAGE=S0v trước` | S0b cần `VLLM_CHECK_PASS` trong `verdict.txt`. |
| `>> bỏ qua ...` | File benchmark đó chưa có (chạy lại `STAGE=fetch`), hoặc hàng nằm trong `S0B_SKIP`. |

Biến môi trường khác: `OUT` (thư mục kết quả, mặc định `runs/qwen3-4b`), `RAW`, `EXT` (thư mục dữ liệu), `TEACHER_SET` (cờ thêm riêng cho teacher). Chi tiết chia card ở đầu file `scripts/gpu_jobs.sh`.
