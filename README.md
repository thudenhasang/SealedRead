# SealedRead — Đọc toàn bộ để định vị, suy luận trong luồng kín

Mã nguồn cho đề xuất nghiên cứu **SealedRead (bản 3.5)**: huấn luyện mô hình ngôn ngữ nhỏ (4B)
suy luận đa bước và chống nhiễu trên ngữ cảnh dài bằng cách **tách việc tìm bằng chứng khỏi việc suy luận**.

- Thẻ `<locate>` là phần duy nhất đọc ngữ cảnh `C`. Nó đọc toàn bộ `C` trong một lần prefill, đã biết câu hỏi
  và toàn bộ lịch sử lời giải, và chỉ được xuất 1–3 ID đoạn. Engine dán nguyên văn các đoạn đó vào `<knowledge>`.
- Phần suy luận (`<reason>`, `<answer>`) chạy trong một **luồng niêm kín** không chứa token nào của `C`
  và dùng khung vị trí rút gọn. Hai luồng đều là chuỗi nhân quả thường, nên mã chạy trên vLLM gốc
  hoặc transformers mà không phải sửa kernel.

Mã đã được kiểm thử trên CPU (93 test, một lần chạy smoke end-to-end, chạy khô hai script pipeline).
Các phép chạy thật (teacher 27B, Qwen3-4B ở 128K) cần GPU; xem
[Những gì đã và chưa kiểm chứng](#những-gì-đã-và-chưa-kiểm-chứng) và **danh sách việc phải kiểm ở S0**.

---

## Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train,dev]"          # torch, transformers, peft (+ pytest)
pip install -e ".[serve]"              # vLLM >= 0.31 (backend sản xuất, GPU)
pip install -e ".[retrieval,judge]"    # bge-large/bge-reranker; openai client cho giám khảo
pip install -e ".[fetch]"              # huggingface_hub, pandas: tải dữ liệu (sealedread fetch)
```

Chạy test và chạy thử toàn bộ pipeline trên CPU (dữ liệu tổng hợp, mô hình tí hon, vài phút):

```bash
pytest -q
python -m sealedread smoke --out runs/smoke
```

---

## Bản sửa này thay đổi những gì

### Lỗi có thể làm sai kết quả

| # | Vấn đề ở bản tải lên | Đã sửa | Mã |
|---|---|---|---|
| 1 | Prompt ChatML viết tay, không bật/tắt được thinking, sai với template không có vai trò system | Lấy định dạng từ chính chat template của tokenizer (`enable_thinking`), ChatML chỉ là dự phòng có cảnh báo | `protocol/prompts.py` (`derive_chat_format`) |
| 2 | `token_ids` của trace teacher (họ tokenizer khác) bị dùng thẳng cho học viên | Chỉ dùng lại khi cùng tokenizer (dấu vân tay ghi trong transcript), ngược lại tokenize lại văn bản | `protocol/render.py`, `tokenization.py` |
| 3 | Chỉ dừng sinh ở EOS, chạy quá `<\|im_end\|>` | Dừng ở mọi token kết thúc lượt, cả HF và vLLM | `tokenization.stop_token_ids` |
| 4 | vLLM chấm mỗi ID bằng `prompt_logprobs`: prefill lại cả 128K cho từng ID (vLLM tắt đọc prefix cache khi có `prompt_logprobs`) | Tự chọn: `prompt_logprob_start` + `skip_reading_prefix_cache=False` (vLLM ≥ 0.31), hoặc đi theo trie với `logprob_token_ids` (0.20–0.30); bản cũ hơn thì cảnh báo. Tỉ lệ trúng cache ghi vào `*.cost.json` | `engine/vllm_backend.py` |
| 5 | `--max-concurrent 64` cả với HF (mỗi phiên giữ KV cache riêng ⇒ hàng trăm GB) | Số phiên tự chọn theo dung lượng KV cache của vLLM; HF luôn 1 | `engine/runner.suggest_concurrency` |
| 6 | Hàng G1/G2 dùng engine thường nên mô hình zero-shot có thể không mở `<locate>` | G1: buộc `<locate>` tới khi oracle dán hết G; G2: buộc mở ở vòng 1, `R_max = 1`, đọc Recall@3 vòng 1 (`recall3_r1`) | `config.EngineConfig.force_locate`, `eval/systems.py` |
| 7 | Phép thử bất biến phát lại ID bằng bộ chọn replay, bỏ qua luồng F | Phát lại qua đường ID thật trên F (ép đúng ID đã chọn, vẫn chấm log-prob); báo `id_path`, `id_slots` | `eval/analysis.py` (`ForcingBackend`) |
| 8 | File kết quả `{hệ}.seed{n}`: test_hard và test_easy ghi đè nhau | `{hệ}.{tập}.seed{n}.*` (tập lấy từ tên file hoặc `--tag`) | `eval/systems.output_stem` |
| 9 | Đọc đáp án CoT hỏng với `<think>`, markdown, `\boxed{}`, "The answer is" | Bộ đọc mới (có test) | `engine/session.parse_cot_answer` |
| 10 | Lỗi cấu hình (khung đầy đủ trên vLLM, giá trị sai) bị nuốt thành "invalid" từng câu | Báo lỗi ngay khi tạo phiên | `engine/session.Session._validate` |

### Dữ liệu

- **Closed-book đúng chỗ:** `closed-book --train …` chạy trên đúng mẫu ứng viên train (cân bằng nguồn,
  tất định) *trước* `prepare-data`; chỉ dùng câu đã kiểm; câu mô hình gốc đã biết bị loại khỏi val/reserve và
  mọi loại train trừ *no_context*. Chỉ cần **một** lần `prepare-data`.
- **Cân bằng nguồn** (`data.dataset_balance: equal`): rút vòng tròn qua HotpotQA/2Wiki/MuSiQue (2Wiki không còn ≈ 60%).
- **Nhiễu dễ:** `context.easy_lengths` (1 hoặc 2 độ dài; bản gọn dùng `[32000]`) thay cho `noise_levels`.
- **Chia đoạn:** chỉ gộp khi đoạn gộp không vượt trần 256.
- **Phản thực tế:** lọc cả đáp án gốc và tên thực thể gốc khỏi C; tài liệu gốc không quay lại qua kho đoạn;
  `test_cf` là bản hư cấu của **câu test** (cụm = câu gốc) và có bảng riêng trong báo cáo.
- **`test_extra_128k`:** câu 1001–2000 ở 128K cho luật cỡ mẫu.
- **Viết lại câu hỏi** bằng teacher (`paraphrase`), file `{qid: câu mới}` truyền vào `prepare-data --paraphrases`.
- **BM25 bằng numpy:** kết quả trùng khít bản cũ (0/300 truy vấn khác), nhanh hơn ~13× trên 200K tài liệu.
- Kho đoạn có thể lấy mẫu con (`context.pool_max_docs`); đoạn đệm lấy ngẫu nhiên kiểu lười.

### Đánh giá, huấn luyện, CLI

- **Báo cáo theo giai đoạn:** `report --stage S0 | S3 | S5 | Q | calib | external`. S0: cổng G1 (kèm Π và ước lượng
  sớm d), bảng Recall@3 vòng 1 cho G2; S3: điểm quyết định + luật cỡ mẫu; S5: bảng chính, tiêu chí RQ1–RQ3,
  bảng phản thực tế riêng. Tiêu chí tính được phần nào báo phần đó và liệt kê hệ còn thiếu.
- **Benchmark ngoài:** `build-external --kind memagent | parser | longbench | frames` (độ dài đọc từ tên file
  như `eval_7K.json`, FRAMES đọc thẳng `test.tsv`, gán nhãn đoạn chuẩn bằng `--label-gold`, khóa `--sha256`);
  `evaluate --sampled` = 4 mẫu, T = 0,7, 10K token ra, cắt 120K token vào; `--metric judge --judge <url>`.
- **Hiệu chuẩn harness** so với số của bài trích (LongBench 63,3/67,6/28,8; FRAMES 46,8; dung sai 3).
- **Cổng nhánh Qwen3.5:** Q1 (trần oracle trên MemAgent ≥ 88), Q2 (chỉ ghi nhận), Q3 (B0-3.5 = 77,7 ± 3).
- **Ablation:** `SR-Rmax1`, `SR-lastreason` (`<locate>` chỉ thấy `<reason>` cuối), `SR-greedy`; hoán đổi bộ chọn
  `B3-BM25`, `NM-BM25`, `NM-R`.
- **`b0-search`** ghi bố cục tốt nhất ra JSON, dùng lại bằng `evaluate --layout-file`.
- **`caps`:** trần token mỗi thẻ = p99 trên trace pilot, đo bằng tokenizer học viên → `caps.yaml`
  (nạp thêm bằng `--config`); `sft` loại trace vượt trần.
- **`merge-adapter`:** gộp LoRA `--all-linear` của Qwen3.5 (có lớp Gated DeltaNet) để vLLM nạp được.
- **Trace:** pilot 200 câu được dùng lại (không lấy mẫu lại); sinh theo khối để vLLM gom lô.
- **`data.sources`** lọc câu nội bộ ở `gen-traces`, `sample`, `evaluate`, `sft` (nhánh Qwen3.5 chỉ HotpotQA;
  benchmark ngoài không bị lọc).
- **Config nhiều lớp:** `--config a.yaml --config b.yaml --set engine.R_max=1 --backend hf`.

---

## Chạy theo lộ trình S0 → S5

**Chia việc giữa hai máy:**

- **Máy 4 card 24 GB (2× 3090 + 2× 4090):** chạy thử nhanh S0 (fetch, S0a, S0v, S0b 50 câu) và sinh trace teacher (S1p, S1). Từng bước ở **[HUONG_DAN_S0.md](HUONG_DAN_S0.md)**.
- **Server 8 GPU:** S0 đầy đủ (S0b 500 câu có G1-b′, hiệu chuẩn S0c, S0d) và S2–S5. Dùng đúng `data/`, `traces/`, `caps.yaml`, `ext/` mang từ máy kia sang, **không dựng lại dữ liệu** (câu teacher viết lại có yếu tố ngẫu nhiên, dựng lại sẽ không khớp trace).

```bash
export TEACHER=<checkpoint teacher ~27B FP8, chốt ở S0>
export JUDGE=<url giám khảo OpenAI-compatible>      # tùy chọn: LongBench, FRAMES
STAGE=fetch bash scripts/run_pipeline.sh            # tải dữ liệu gốc + benchmark ngoài (một lần)
STAGE=S0a bash scripts/run_pipeline.sh              # dựng dữ liệu
STAGE=S0v bash scripts/run_pipeline.sh              # kiểm tra vLLM trên 20 câu (phải PASS)
STAGE=S0b bash scripts/run_pipeline.sh              # cổng G1, G2
STAGE=S0c bash scripts/run_pipeline.sh              # benchmark ngoài, hiệu chuẩn
STAGE=S0d bash scripts/run_pipeline.sh              # dò prompt B0
STAGE=S1p bash scripts/run_pipeline.sh              # pilot teacher 200 câu: cổng 30%, ước tính thời gian
STAGE=S1 bash scripts/run_pipeline.sh               # sinh trace (bị ngắt thì chạy lại: tiếp tục từ chỗ dừng)
```

**Chia card** (đầu file `scripts/gpu_jobs.sh`). Một nhóm card viết cách nhau bằng dấu phẩy; mô hình chạy trên nhóm đó với tensor parallel = số card (tự đặt).

| Biến | Ví dụ | Dùng cho |
|---|---|---|
| `MODEL_GPUS` | `0,1` | các lệnh mô hình chạy lần lượt (4B ở 128K trên 2 card 24 GB) |
| `TEACHER_GPUS` | `0,1,2,3` | teacher (paraphrase, gen-traces) |
| `GPUS` | `"0 1 2 3 4 5 6 7"` hoặc `"0,1 2,3"` | các lệnh độc lập chạy song song, mỗi lệnh một ô; xong ô nào thì ô đó nhận lệnh tiếp |

- Không đặt biến nào thì mọi lệnh chạy lần lượt trên card mặc định, như cũ.
- **Server 8 GPU:** `export GPUS="0 1 2 3 4 5 6 7"`.
  - Chạy song song: S0b (7 hàng), hiệu chuẩn S0c, S2 (SR, NM, B1 × seed), S3 (4 lượt dev), S4 (mỗi hệ một chuỗi lấy mẫu → chọn → huấn luyện), S5 (mọi lượt test, ablation, phân tích, benchmark ngoài).
  - Giám khảo chạy server riêng: bỏ card của nó khỏi `GPUS`, ví dụ `GPUS="0 1 2 3 4 5 6"`.
- Log từng lệnh song song ở `$OUT/logs/<tên>.log`. Một lệnh lỗi thì các lệnh khác dừng và script báo tên lệnh lỗi.
- `S0B_SKIP="G1-b'"` bỏ hàng S0b không vừa máy (G1-b′ chạy HF ở 128K, cần card ≥ 40 GB).
- Nhánh Qwen3.5 (`scripts/run_qwen35.sh`) dùng cùng các biến này.

| Giai đoạn | Việc chính (`scripts/run_pipeline.sh`) |
|---|---|
| **fetch** | `fetch --what raw` (HotpotQA/2Wiki/MuSiQue, revision HF đã khóa) → `fetch --what external` (MemAgent, LongBench, FRAMES) → `fetch --what frames-articles` (bài Wikipedia của FRAMES, tải tiếp được) |
| **S0a** | `closed-book --train` → `paraphrase` → `prepare-data` (một lần) → `closed-book --data` dev, test_cf → `check-data` |
| **S0v** | `G2-full` 20 câu: 128K trên vLLM (phương pháp chấm ID, tỉ lệ trúng prefix cache) và 8K vLLM so với HF → `verdict.txt` |
| **S0b** | G1 (`G1-b`, `G1-b'`, `G1-d`, 500 câu dev 128K) → G2 (`G2-full`, `G2-greedy`, `G2-bm25`, `G2-dense` ở 64K/128K) → `report --stage S0` |
| **S0c** | `build-external` (file nào chưa có thì bỏ qua) → hiệu chuẩn (`report --stage calib`, cần `JUDGE`) |
| **S0d** | `b0-search` |
| **S1p** | `gen-traces --pilot-only` cho protocol và CoT: tỉ lệ qua cổng, chế độ, ước tính thời gian (`pilot_summary.json`) |
| **S1** | `gen-traces --kind protocol` (dùng lại pilot; dưới 30% thì định vị oracle) → `gen-traces --kind cot` → `caps`; tiến độ lưu sau mỗi khối câu trong `traces/*/_progress`, chạy lại là tiếp tục |
| **S2** | `sft --system SR | NM | B1` |
| **S3** | `evaluate` dev → `report --stage S3` (điểm quyết định, luật cỡ mẫu) |
| **S4** | `sample` → `rest-em-select` → `sft --init-adapter` (bước M) |
| **S5** | test khó/dễ/phản thực tế (+ `test_extra_128k` nếu luật cỡ mẫu yêu cầu), ablation, hoán đổi bộ chọn, PC/LC, `SR-full`, `analyze`, `report --stage S5`; S5c benchmark ngoài |

Nhánh Qwen3.5-4B: `scripts/run_qwen35.sh` (giai đoạn `Q`, `T`, `S2`, `S4`, `S5`; cần `MAIN=<thư mục nhánh chính>`).

Một số lệnh hữu ích:

```bash
python -m sealedread info-bound          # bảng B(N,K) của Phụ lục A
python -m sealedread mde --d 0.2         # MDE 4,0 / 3,2 / 2,8 điểm; power 0,56 / 0,85
python -m sealedread evaluate --system SR --data runs/x/data/test_hard.jsonl --length 128000 \
       --adapter runs/x/ckpt/rest/SR.seed1/adapter --out runs/x/s5
python -m sealedread report --results runs/x/s5 --stage S5 --out report.md
```

Backend mặc định là **vLLM** (`model.backend`). `SR-full`, `G1-b'` và các phép `analyze` tự chuyển sang **HF**
(cần lệch position ID và log-prob đầy đủ). Mỗi lần `evaluate` ghi `{hệ}.{tập}.seed{n}.cost.json` gồm số token
prefill/sinh, phương pháp chấm ID và tỉ lệ trúng prefix cache.

---

## Ánh xạ đề xuất → mã nguồn

| Mục trong đề xuất | Nội dung | Mã |
|---|---|---|
| 3.1 Đầu vào | bố cục kẹp `[A][Q][C][Q'][T']` theo chat template, chia đoạn theo câu (trần 256, gộp đoạn < 32 khi không vượt trần), ID ngẫu nhiên 1–9999 tránh số có trong văn bản | `protocol/prompts.py`, `data/chunking.py`, `data/ids.py` |
| 3.2 Giao thức bốn thẻ | máy trạng thái, K = 3, R_max = 8, trần token mỗi thẻ, đoạn đã dán bị loại khỏi ngữ pháp, dán theo thứ tự trong C | `engine/session.py`, `protocol/tags.py`, `protocol/transcript.py` |
| 3.3 Hai luồng và niêm kín | F = A⊕Q⊕C⊕Q'⊕T'⊕H⁺, R = A⊕Q⊕Q'⊕T'⊕H (vị trí liền từ 0); khung đầy đủ để phân tích | `protocol/render.py`, `engine/session.py` (`frame="full"`) |
| 3.4 Giải mã ID | log-prob đầy đủ của mọi ID hợp lệ (HF: tree attention; vLLM: đọc prefix cache), so `</locate>` với tổng xác suất mở ID tiếp; đối chứng tham lam | `engine/hf_backend.py`, `engine/vllm_backend.py`, `engine/session.py` |
| 3.5 Bảo đảm cấu trúc | B(N, K), phép thử bất biến (qua đường ID thật), phụ thuộc, hoán vị ID, nhảy bước có mức nền | `eval/info_bound.py`, `eval/analysis.py`, `eval/metrics.py` |
| 3.6 Backbone, engine, huấn luyện | HF backend (chuẩn, khung đầy đủ, hybrid → chấm tuần tự), vLLM backend (prefix caching, gom lô, số phiên theo KV cache); loss ℓ̄_F + ℓ̄_R | `engine/*`, `training/sft.py` |
| 4 Dữ liệu | nguồn, G và G⁺, hai mức nhiễu, đoạn đệm, lọc rò, closed-book, cân bằng nguồn, cơ cấu loại câu, phản thực tế, các tập, kiểm tra (1)–(5) | `data/*` |
| 5 Huấn luyện | trace giao thức + cổng pilot 30%, trace CoT (B1) và phương án chuyển đổi, trần p99, SFT LoRA r = 64, α = 128, ReST-EM | `training/*` |
| 6.1–6.4 Đánh giá | SR, B0, B1, NM, B3, PC, LC, SR-3.5, B0-3.5, hàng oracle/BM25/khung đầy đủ, ablation; benchmark ngoài; giám khảo; hiệu chuẩn; dò prompt B0 cùng số lần thử | `eval/systems.py`, `eval/benchmarks.py`, `eval/judge.py` |
| 6.5–6.6 Chỉ số, phân tích | EM/F1/sub-EM; P, R, F₂, Recall@3 (+ vòng 1); bị nhiễu dắt; nhảy bước; UCR; hợp lệ; số vòng; R_max; hoán đổi bộ chọn; ΔNM; phân tầng BM25 | `eval/metrics.py`, `eval/report.py` |
| 6.7–6.8 Tiêu chí, thống kê | RQ1–RQ3, luật seed, bản tối thiểu, câu kết luận khi không đạt; MDE, luật cỡ mẫu, bootstrap theo cụm, Holm | `eval/criteria.py`, `eval/stats.py` |
| 7 Cổng | G1 (kèm Π), G2, Q1–Q3, quyết định sau S3 | `eval/criteria.py`, `eval/report.py` (`s0_report`, `s3_report`, `q_report`) |
| Phụ lục A | Tính chất 1, bảng chặn trên | `eval/info_bound.py` |

```
sealedread/
  config.py            # mọi siêu tham số chốt trước (YAML ghi đè được, nhiều lớp)
  tokenization.py      # adapter tokenizer HF (dấu vân tay, token dừng, chat format) + CharTokenizer cho test
  data/                # nguồn, chia đoạn, ID, dựng ngữ cảnh, tăng cường, rò rỉ, kiểm tra, pipeline
  protocol/            # thẻ, bố cục prompt, transcript, render hai luồng (dùng chung train/infer)
  engine/              # backend (HF, vLLM), phiên hai luồng, bộ chọn, driver gom lô
  retrieval/           # BM25 (numpy), bge-large + bge-reranker
  training/            # trace teacher, dữ liệu SFT, trainer LoRA, ReST-EM
  eval/                # chỉ số, thống kê, tiêu chí, phân tích, benchmark, giám khảo, các hệ, báo cáo
  factory.py           # chọn tokenizer/backend/trọng số
  cli.py, smoke.py     # dòng lệnh; pipeline CPU end-to-end
configs/               # default (Qwen3-4B), qwen35 (nhánh hybrid), compact (bản gọn), smoke
scripts/run_pipeline.sh, scripts/run_qwen35.sh, scripts/gpu_jobs.sh (chia lệnh cho nhiều GPU)
tests/
```

---

## Những gì đã và chưa kiểm chứng

**Đã chạy trong môi trường này (CPU, mô hình Qwen3 tí hon):**
- 93 test: dữ liệu, giao thức, engine HF, giải mã ID, phép thử bất biến qua đường ID thật (SR đúng tuyệt đối,
  NM rò), G1/G2 buộc `<locate>`, ablation `last_reason`, chat format từ template kiểu Qwen (thinking bật/tắt)
  và template không có system, BM25 so với tính tay, báo cáo S0/S3, CLI.
- **vLLM giả lập:** một module `vllm` giả chạy bằng mô hình tí hon, với ba đời `SamplingParams`. Điểm ID của cả
  ba phương pháp khớp HF (sai lệch < 1e-3), cả phiên chạy trên vLLM giả trùng từng sự kiện với HF, và phương
  pháp mới chỉ yêu cầu tính các hàng của ứng viên (phần còn lại lấy từ cache).
- Smoke end-to-end (16 hệ, báo cáo S0, phép thử bất biến) và chạy khô hai script pipeline với argparse thật.

**Chưa chạy được ở đây (cần GPU hoặc tải mô hình) — phải kiểm ở S0:**
1. `python -c "import vllm; print(vllm.__version__)"` ≥ 0.31. `STAGE=S0v` tự kiểm: `score_method` phải là
   `prompt_logprob_start` (hoặc `trie`), `prefix_cache_hit_rate` > 0,9. Nếu không, đặt
   `SR_SET="--set model.vllm_score_method=trie"` và chạy lại.
2. `STAGE=S0v` cũng so ID mà vLLM và HF chọn ở 8K (tên API giữa các bản vLLM có thể đổi).
2b. `fetch`: đường dẫn file trong các repo Hugging Face (MemAgent `eval_*.json`, LongBench `data.zip`,
   FRAMES `test.tsv`) và API Wikipedia mới kiểm bằng dữ liệu giả; file PARSER 2Wiki phải đặt tay vào
   `external/parser_2wiki/` (chỉ nhánh Qwen3.5 cần).
3. Qwen3.5-4B: vLLM có cache prefix cho lớp Gated DeltaNet không (xem tỉ lệ trúng cache như trên);
   adapter `--all-linear` phải qua `merge-adapter` trước khi nạp vào vLLM.
4. Chat template thật của Qwen3-4B-Instruct-2507 / Qwen3.5-4B (mã đã test với template giả lập cùng dạng).
5. `retrieval/dense.py` (bge-large, bge-reranker), prompt giám khảo LongPAS (`--judge-prompt-file`), teacher 27B.

**Các lựa chọn cài đặt mà đề xuất không ghi rõ (có thể chỉnh):**
- Trong luồng R, `<locate>` hiện ra dạng `<locate></locate>` (không có ID); `<knowledge>` dán đúng chuỗi của đoạn trong C.
- Recall@3 mỗi vòng = |top-3 ∩ (G chưa dán)| / min(3, |G chưa dán|); `recall3_r1` = vòng 1 (0 nếu không định vị).
- Bộ chọn oracle dán các đoạn chuẩn của bước kế tiếp theo thứ tự hop.
- Ablation `last_reason` chỉ áp dụng lúc suy luận (mô hình huấn luyện với góc nhìn đầy đủ).
- Dò prompt B0: 2 bố cục × 3 biến thể chỉ dẫn, cắt theo số lần thử của SealedRead (`B0_TRIALS`).

## Ngân sách (nhắc lại từ đề xuất)

Khoảng 320 GPU-giờ B200 cho bản đầy đủ (174–535), khoảng 263 cho bản gọn (`configs/compact.yaml`), khoảng
200 nếu không cần thêm seed, khoảng 183 nếu dừng ở SFT sau S3; 5,5–7,5 tuần-người.
