# Khối 1 — Lượng tử hóa & Chuẩn bị mô hình

> Đề bài: [debai1.md](../../de_bai/debai1.md) · Phần cứng đích: Raspberry Pi 5 (CPU ARMv8, không GPU)
>
> *Đây là Khối 1 trong phần Nhiệm vụ Thiết kế. Phần "Câu hỏi giải trình" (Câu 1–4) được trả lời riêng ở [part_4_documentation](../../part_4_documentation/) sau khi hoàn thành cả 3 khối.*

## 1. Nhiệm vụ

Chuyển **Whisper-Tiny gốc** (PyTorch `.pt`, FP32) sang **định dạng tối ưu cho CPU ARMv8**.

## 2. Ràng buộc — đây là một bài toán TỐI ƯU

> **Chọn mức lượng tử NHANH NHẤT, với điều kiện ΔWER ≤ 2% so với bản gốc.**

Tức là: tốc độ là **mục tiêu cần tối đa hóa**, còn "ΔWER ≤ 2%" là **ràng buộc chặn**. Không phải "chọn mức chính xác nhất", mà là **mức nhanh nhất trong số những mức còn đủ chính xác**.

---

## 3. ✅ CHỐT HẠ

> **Chọn lượng tử 8-bit: `Q8_0` (whisper.cpp) ≡ `INT8` (CTranslate2/sherpa-onnx).**
> Đã đo thực nghiệm: đây là **mức nhanh nhất trong nhóm đạt ≤ 2%**.

| | Giá trị đo được |
|---|---|
| ΔWER | ~0% (trong nhiễu) — **đạt** ≤ 2% |
| RTF | **0.116 — nhanh nhất trong các mức hợp lệ** |
| Kích thước | 78 MB → **44 MB** (giảm ~44%) |

**Đường chuyển đổi (.pt → định dạng chạy):**
```bash
# whisper.cpp / GGUF (khuyến nghị cho Pi 5):
bash ./models/download-ggml-model.sh tiny             # .pt → ggml F16
./whisper-quantize ggml-tiny.bin ggml-tiny-q8_0.bin q8_0   # F16 → 8-bit
./whisper-cli -m ggml-tiny-q8_0.bin -f audio.wav -l vi     # chạy (NEON tự bật)

# hoặc CTranslate2 (nếu giữ hệ Python):
ct2-transformers-converter --model openai/whisper-tiny \
  --output_dir whisper-tiny-int8 --quantization int8
```

---

## 4. Kết quả thực đo (20 mẫu tiếng Việt, CPU x86_64)

### 4.1 whisper.cpp — đo TỐC ĐỘ công bằng (model nạp 1 lần) · [benchmark_gguf.py](benchmark_gguf.py)

| Mức   | WER %  | ΔWER vs F16 | RTF   | Size  | Đạt ≤ 2% |
|-------|-------:|------------:|------:|------:|:--------:|
| F16 (gốc) | 37.94 |    +0.00 | 0.142 | 78 MB |    —     |
| **Q8_0**  | 38.41 | **+0.47** | **0.116** | 44 MB | ✅ **← chọn** |
| Q5_1      | 34.66 |    −3.28 | 0.128 | 32 MB |    ✅    |
| Q4_0      | 43.56 |    +5.62 | 0.092 | 25 MB | ❌ **vượt 2%** |

**Hai kết luận bền (lặp lại qua nhiều lần chạy):**
1. **Q4_0 luôn vi phạm** (ΔWER +5~7% > 2%) → loại. Model tiny quá nhỏ, ít phần dư để nén tới 4-bit.
2. **Q8_0 là nhanh nhất trong nhóm đạt** (0.116 < Q5_1 0.128) — xem mục 4.3.

### 4.2 CTranslate2 / faster-whisper · [benchmark_quantization.py](benchmark_quantization.py)

| compute_type | WER %  | ΔWER vs gốc | RTF   | Đạt ≤ 2% |
|--------------|-------:|------------:|------:|:--------:|
| float32 (gốc)| 32.08  |       +0.00 | 0.207 |    —     |
| **int8**     | 33.02  |   **+0.94** | 0.150 | ✅ **← chọn** |
| float16/int16|   —    |      —      |   —   | CPU x86 không chạy được (cần GPU/ARM) |

→ INT8 đạt ≤2%, nhanh ~1.37×. FP16/INT16 không phải lựa chọn trên CPU.

### 4.3 Vì sao Q8_0 nhanh hơn Q5_1 dù TO hơn? (điểm mấu chốt)

Trực giác "nén mạnh hơn = nhanh hơn" **không đúng** ở đây. Yếu tố quyết định là **chi phí giải nén weights (dequantization) mỗi lần tính**, chứ không chỉ là kích thước:
- **Q8_0** giải nén rẻ nhất — chỉ `scale × int8` (kiểu type-0, đối xứng).
- **Q5_1** là kiểu type-1 (bất đối xứng): phải **tách bit dưới byte + áp `scale × q + min` theo từng block 32 phần tử** → tốn CPU hơn mỗi weight `[6]`.
- Phần tiết kiệm băng thông do nhỏ hơn **không bù lại** phần CPU tốn thêm để tách bit → Q8_0 ra **nhanh hơn**. Tài liệu llama.cpp xác nhận: *"Q8_0 … remains the fastest option for CPU inference due to its simple dequantization path"* `[6]`.

> Bài học: với model **rất lớn** (nghẽn băng thông bộ nhớ) thì Q4/Q5 mới đáng đổi tốc độ lấy kích thước; với model nhỏ như tiny, **Q8_0 là điểm ngọt cả độ chính xác lẫn tốc độ**.

---

## 5. Lưu ý đọc số

- **20 mẫu là ít** → ΔWER lệch ±1~3% giữa các lần chạy là **nhiễu**. Vì vậy Q8_0/Q5_1/F16 chênh nhau vài % chỉ nghĩa là "tương đương F16"; **lượng tử hóa không thể vượt bản gốc thật sự** (nó là nén mất mát). Điều **bền vững** là: Q4_0 luôn fail, Q8_0 luôn nhanh nhất nhóm đạt.
- **Không so WER tuyệt đối GIỮA 2 bảng** (32% vs 38%): khác engine, khác mặc định decode/chuẩn hóa. Chỉ so trong cùng bảng.
- **INT8/FP16 ↔ CTranslate2; Q4/Q5/Q8 ↔ whisper.cpp** — khác runtime nên phải dựng cả hai.
- **RTF đo trên x86, không phải Pi 5.** Tốc độ tuyệt đối trên ARM sẽ khác; cái **chuyển được** là thứ tự xếp hạng và kết luận Q4_0 fail.

---

## 6. Tài liệu tham khảo

**Mô hình & kiến trúc**
1. A. Radford et al., *"Robust Speech Recognition via Large-Scale Weak Supervision"* (Whisper), OpenAI, 2022 — arXiv: [2212.04356](https://arxiv.org/abs/2212.04356). → kiến trúc encoder–decoder, 680k giờ, đa ngôn ngữ.
2. OpenAI Whisper (mã nguồn & model card): [github.com/openai/whisper](https://github.com/openai/whisper).

**Runtime suy luận (2 hệ đã dùng)**
3. *whisper.cpp* — port C/C++ của Whisper trên ggml: [github.com/ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp). → toàn bộ logic nằm ở `whisper.h` + `src/whisper.cpp`, phần còn lại là thư viện ggml.
4. *CTranslate2 — Quantization*: [opennmt.net/CTranslate2/quantization.html](https://opennmt.net/CTranslate2/quantization.html). → INT8 giảm ~4× kích thước, ít mất chính xác.
5. *faster-whisper* (SYSTRAN, dùng CTranslate2): [github.com/SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper). → nhanh ~4× so với openai-whisper, hỗ trợ 8-bit trên CPU.

**Lượng tử hóa — lý thuyết & định dạng**
6. *llama.cpp — Quantize / các kiểu Q4_0, Q5_1, Q8_0* (block 32, type-0 vs type-1): [llama.cpp quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) · [thảo luận #2094](https://github.com/ggml-org/llama.cpp/discussions/2094). → "Q8_0 … fastest option for CPU due to simple dequantization path" (mục 4.3).
7. B. Jacob et al., *"Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference"*, CVPR 2018 — arXiv: [1712.05877](https://arxiv.org/abs/1712.05877). → nền tảng `số_thực ≈ scale × (int − zero_point)`.

**Phần cứng đích (Raspberry Pi 5 / ARM)**
8. Arm Developer, *"Exploring the Arm dot product instructions"* (SDOT/UDOT tăng tốc int8): [community.arm.com](https://community.arm.com/arm-community-blogs/b/tools-software-ides-blog/posts/exploring-the-arm-dot-product-instructions). → vì sao 8-bit nhanh trên Cortex-A76.
9. Raspberry Pi — *Processors / BCM2712* (Cortex-A76 4 nhân 2.4GHz, L2 512KB/nhân, L3 2MB): [raspberrypi.com/documentation/.../processors](https://www.raspberrypi.com/documentation/computers/processors.html). → đặc tả phần cứng đề yêu cầu.

---
*Script: [benchmark_gguf.py](benchmark_gguf.py) · [benchmark_quantization.py](benchmark_quantization.py) · [build_whispercpp.sh](build_whispercpp.sh) · [inspect_pipeline.py](inspect_pipeline.py) — Số liệu thô: [results_gguf.json](results_gguf.json), [results.json](results.json)*
