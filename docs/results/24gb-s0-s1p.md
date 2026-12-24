# Kết quả S0 và S1p trên card 24 GB (18–21/12/2026)

Chạy theo `HUONG_DAN_S0.md` trên hai loại máy:

- **Máy 4 card** (GPU0 4090, GPU1 3090, GPU2 3090, GPU3 4090): S0a, S1p.
- **Máy 1 card** (1 × 4090 24 GB): S0v, S0b, S0c, S0d.

Teacher `Qwen/Qwen3.6-27B-FP8`, model chính `Qwen/Qwen3-4B`, vLLM 0.35.0. Giờ ghi theo giờ Việt Nam (UTC+7).

## Kết quả

| Bước | Máy | Kết quả |
|---|---|---|
| S0a | 4 card | 14.017 câu teacher viết lại (không có `<think>`). `check-data`: (1), (4), (5) PASS sau khi sửa cách gộp nhóm độ dài train (xem mục sửa lỗi 3); **(3) FAIL, AUC 0,6205 > 0,6**, cần nhóm quyết |
| S0v | 1 card | **Không đạt ngưỡng ID**: vLLM chọn cùng ID với HF ở 16/20 câu khi KV FP8, 17/20 khi KV bf16 (ngưỡng 18/20). `score_method` và prefix cache đạt (tỉ lệ trúng cache 0,9994) |
| S0b | 1 card | `FORCE=1`, 50 câu, bỏ G1-b′ (HF ở 128K không vừa 24 GB). Recall@3 vòng 1 (64K / 128K): G2-full 60,0 / 60,3; G2-greedy 57,7 / 50,3; G2-bm25 44,0 / 45,7; G2-dense 79,0 / 78,0. Cổng giải mã ID PASS. G1-b EM 0,40, G1-d EM 0,28 (128K) |
| S0c | 1 card | MemAgent 640, LongBench 3 × 200, FRAMES 824 câu (2.525/2.544 bài Wikipedia, 19 bài không còn trên Wikipedia) |
| S0d | 1 card | Bố cục B0 tốt nhất: kẹp câu hỏi hai đầu, instruction mặc định, EM 0,40 (50 câu, 128K); bỏ kẹp chỉ còn 0,12–0,16 |
| S1p | 4 card | 3/4 khối pilot protocol (khối 4 bị dừng vì hết giờ mượn máy). 109/192 câu có trace đạt (**56,8 %**, trên ngưỡng 30 % nên dùng `teacher_locate`), 480 lượt thử, 42,0 giờ (khối 1: 18,1 giờ, 31/64; khối 2: 12,0 giờ, 35/64; khối 3: 11,8 giờ, 43/64). Lý do loại: sai đáp án 280, mở `<locate>` ở câu không cần ngữ cảnh 56, chạm trần token 31, recall thấp 4. Teacher chia tầng trên GPU 0, 1, 3 (PP=3). Tiến độ nằm trong `traces/protocol/_progress/pilot.json`, chạy lại sẽ tiếp từ khối 4 |
| S1 | | Chưa chạy. Theo 3 khối pilot: cần khoảng 5.300 câu để có 3.000 trace, tức khoảng 83 khối × 12 giờ, gần 40 ngày trên 3 card 24 GB (hướng dẫn ước 1–2 ngày). Xem mục sửa lỗi 4 |

## Lỗi đã sửa trong PR này

1. **`fetch`**: Wikipedia trả 429 thì bài bị bỏ luôn, không chờ. Đã thêm chờ theo `Retry-After` (không có thì chờ gấp đôi mỗi lần) rồi thử lại (`_with_backoff` trong `sealedread/data/fetch.py`). Sau khi sửa, FRAMES lấy được 2.525/2.544 bài.
2. **Không truyền được tham số vLLM** (KV FP8, CPU offload, `max_num_seqs`, `pipeline_parallel_size`). Đã thêm `model.vllm_engine_args` (dict, đi thẳng vào `LLM()`), dùng được qua `--set 'model.vllm_engine_args={"kv_cache_dtype":"fp8"}'`.
3. **`check-data` mục (4), (5) FAIL giả**: hai mục này chia nhóm theo đúng từng độ dài. Độ dài train rút ngẫu nhiên, nên ra hàng nghìn nhóm 1–2 câu. Đã gộp mọi độ dài không phải bội 1.000 thành một nhóm `train-range` (`_length_bucket` trong `sealedread/data/checks.py`); train gộp đạt 0,9921.
4. **Chấm ID của `<locate>` chậm với model lai**: đây là nút thắt của S1p, khoảng 1 triệu request vLLM cho 64 câu. Nguyên nhân chính không phải số request. Với model lai (Qwen3.5/3.6, có lớp Gated DeltaNet), vLLM chỉ lưu trạng thái cache theo khối 832 token (teacher), nên mỗi ứng viên phải tính lại trung bình khoảng 400 token cuối luồng (chú ý trên 128K) trước 8 token của nó. Đã sửa: với model lai, `VLLMBackend` tự bật `prefix_match_unit=16` và `enable_mamba_shared_prefix_checkpoint` (giữ nguyên nếu `vllm_engine_args` đã đặt). Với teacher nên đặt `prefix_match_unit=64` (832 = 13 × 64).
   - Đo bằng `scripts/bench_id_scoring.py` trên Qwen3.5-2B, ngữ cảnh 32K, 4 luồng × 600 ID: 19,7 giây xuống 10,9 giây (đơn vị 64) hoặc 15,0 giây (đơn vị 16).
   - Điểm lệch tối đa 0,37 log-prob, ngang nhiễu giữa hai lần chạy cấu hình cũ (0,34); ID điểm cao nhất không đổi.
   - **Chưa đo với teacher 27B.** Phần tính lại chiếm tỉ trọng lớn hơn với 27B nên dự kiến lợi nhiều hơn 1,8 lần, nhưng cần chạy lại một khối pilot để biết. Nếu chỉ được 1,8 lần thì S1 vẫn mất khoảng 3 tuần trên 3 card 24 GB.
   - Dựng trie không giúp: với nhãn `[[S_n]]`, mỗi ID là một nút trong, vẫn cần khoảng N request.

5. **`gen-traces` chỉ lưu sau trọn khối 64 câu và không in tiến độ**: một khối mất 12–18 giờ, dừng giữa khối là mất cả khối. Đã sửa: mỗi mẫu xong được lưu ngay vào `_progress/<tên>.samples.json`; chạy lại sẽ dùng lại các mẫu đó và chỉ sinh phần còn thiếu. Vì độ ngẫu nhiên của một mẫu chỉ phụ thuộc (seed, câu, k), trace giữ nguyên như khi chạy một mạch. Tiến độ in ra stderr sau mỗi lượt, và 5 phút một lần trong lượt.
6. **`prepare-data` chậm và không in tiến độ** (hơn 4 giờ trên máy 4 card): phần lớn thời gian là tách đoạn lại cùng một tài liệu mỗi lần nó xuất hiện làm nhiễu hay đệm. Đã lưu kết quả tách đoạn theo tài liệu; đầu ra trùng khít từng byte với bản cũ (kiểm ở hai cỡ). Cỡ vừa (1.500 train) giảm từ 13,9 xuống 10,4 phút; cỡ đầy đủ chưa đo lại. Tiến độ từng tập in ra stderr. Chưa song song hoá: mọi tập dùng chung một bộ sinh ngẫu nhiên, nên chia luồng sẽ làm dữ liệu khác bản S0a đã dựng.

Test: 100 passed (`pytest -q tests`).

## Cần nhóm quyết

- `check-data` mục (3): AUC 0,6205 vượt ngưỡng 0,6. Sửa dữ liệu hay nới ngưỡng?
- S0v: vLLM khớp HF 16–17/20 câu, dưới ngưỡng 18/20. Nới ngưỡng, hay dùng HF cho bước cần khớp chính xác?

## Cấu hình cho card 24 GB (không phải lỗi code)

| Việc | Cài đặt |
|---|---|
| 4B ở 128K trên 1 card | `max_model_len=140000`, `vllm_engine_args={"kv_cache_dtype":"fp8"}` (160K cần 10,99 GiB KV, card chỉ còn khoảng 10,8 GiB) |
| Teacher trên 1 card | `vllm_engine_args={"cpu_offload_gb":16,"limit_mm_per_prompt":{"image":0,"video":0},"max_num_seqs":128}`. Chạy được nhưng rất chậm, và cần nhiều RAM; không dùng cho S1p |
| Teacher trên nhiều card | Model lai: `max_num_seqs` ≤ 186 trên 2 card (đặt 128). Trên 2 card KV chỉ còn 2,06 GiB, không đủ 64K, nên dùng PP=3 trên 3 card (TP=1), KV 9,63 GiB |
| Thứ tự card | Đặt `CUDA_DEVICE_ORDER=PCI_BUS_ID`, nếu không CUDA xếp card nhanh lên trước và số card lệch với `nvidia-smi` |
| FlashInfer | Cần nvcc cùng đời với torch (CUDA 13.0); nvcc cũ báo lỗi `--compress-mode` |
| Venv dựng trên Python của conda | Nạp `libstdc++` hệ thống (`LD_PRELOAD`), nếu không kernel FlashInfer vừa biên dịch không chạy |
