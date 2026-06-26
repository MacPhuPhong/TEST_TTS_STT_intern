# Khối 2 — Tối ưu hóa Backend (Inference Engine)

> Đề bài: [debai1.md](../../de_bai/debai1.md) · Phần cứng đích: Raspberry Pi 5 (4× Cortex-A76 ARMv8.2, không GPU)
>
> *Đây là Khối 2 trong phần Nhiệm vụ Thiết kế. Tiếp nối [Khối 1](../khoi_1/luong_tu_hoa_va_chuan_bi_mo_hinh.md) (đã chọn lượng tử **Q8_0/INT8**). Phần "Câu hỏi giải trình" (Câu 1, Câu 2) được trả lời ở [part_4_documentation](../../part_4_documentation/) dựa trên số đo của khối này.*

## 1. Nhiệm vụ

Cấu hình **Backend** (thư viện thực thi suy luận) để tận dụng **tập lệnh vector ARM NEON SIMD** có trên vi xử lý Cortex-A76, và chọn số luồng (`num_threads`) tối ưu.

**Ràng buộc:** *Không* dùng thư viện Python thuần chạy **tuần tự (scalar)**. Phải **biên dịch (build)** hoặc dùng bản build có **tăng tốc phần cứng nội tại** của Pi 5.

---

## 2. Hiểu rõ thuật ngữ (giải nghĩa trước khi giải)

| Thuật ngữ | Nghĩa ngắn gọn | Vì sao quan trọng ở bài này |
|---|---|---|
| **Backend / Inference Engine** | Thư viện thực sự *chạy* phép tính của model (matmul, conv...). PyTorch, whisper.cpp, ONNX Runtime đều là backend. | Cùng 1 model, đổi backend → tốc độ khác hàng *lần*. |
| **SIMD** (Single Instruction, Multiple Data) | 1 lệnh CPU xử lý **nhiều số cùng lúc** (ví dụ cộng 4 cặp float trong 1 nhịp thay vì 4 nhịp). | Là cách CPU "song song hóa trong 1 nhân". |
| **NEON** | Bộ lệnh SIMD của kiến trúc **ARM** (rộng 128-bit). Trên x86 thứ tương đương là SSE/**AVX**. | Đề yêu cầu khai thác NEON của Cortex-A76. |
| **`dotprod` (SDOT/UDOT)** | Lệnh NEON mở rộng (ARMv8.2): tính **tích vô hướng 4 số int8 → 1 int32 trong 1 lệnh**. | Đây là thứ làm INT8/Q8_0 (đã chọn ở Khối 1) chạy nhanh trên Pi 5. |
| **Cortex-A76 / BCM2712** | 4 nhân CPU của Pi 5, kiến trúc **ARMv8.2-A**, có NEON + dotprod + fp16; **không SMT** (1 luồng/nhân). | Quyết định trần `num_threads` = 4. |
| **`num_threads`** | Số luồng CPU mà backend dùng để chia nhỏ phép tính. | Câu 2 của đề: đặt bao nhiêu, vì sao 4 đôi khi chậm hơn 2. |
| **RTF** (Real-Time Factor) | thời_gian_xử_lý ÷ thời_lượng_audio. RTF < 1 = nhanh hơn thời gian thực. | KPI của đề: cả luồng phải < 0.3. |
| **Memory-bound vs Compute-bound** | Tác vụ bị nghẽn ở *băng thông bộ nhớ* (chờ nạp weight) hay ở *sức tính CPU*. | Lý do cốt lõi vì sao thêm luồng không còn nhanh thêm. |
| **Dequantization** | Bước giải nén weight nén (int8/q5...) về số thực ngay trước khi nhân. | Chi phí này quyết định lệnh SIMD nào "đáng dùng". |

---

## 3.  CHỐT HẠ

> **(1) Backend: `whisper.cpp` (ggml)**, build từ nguồn với cờ ARM:
> `-DGGML_NATIVE=ON` *hoặc* `-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16` → bật NEON + SDOT/UDOT.
>
> **(2) `num_threads = 3`** trên Pi 5 (để **chừa 1 nhân** cho HĐH + thu/phát audio + TTS). Nếu ASR chạy *một mình* thì 4; **tuyệt đối không vượt 4** (Pi 5 không có SMT).

| Quyết định | Bằng chứng đo được (máy x86 ghim **4 nhân** = mô phỏng Pi 5, model Q8_0) |
|---|---|
| Bật SIMD vs tắt SIMD | **nhanh ~2.8×** (RTF 0.174 vs 0.493) — mục 4.A |
| Khi ASR chạy **một mình** trên 4 nhân | 1→4 luồng nhanh **2.4×**, đỉnh ở `num_threads=4` — mục 4.B |
| Khi 4 nhân bị **chia sẻ** (HĐH+audio+TTS) | `num_threads=4` **chậm hơn `=2` tới +949%** → phải chừa nhân, chọn **3** — mục 4.C |

---

## 4. Kết quả thực đo (20 mẫu tiếng Việt · model `ggml-tiny-q8_0.bin` · whisper.cpp)

> Cách đo công bằng (giống Khối 1): mỗi cấu hình chạy **cả 20 file trong 1 lần gọi** (model nạp đúng 1 lần) → RTF phản ánh đúng suy luận. Lấy **RTF tốt nhất qua 3 lần** để giảm nhiễu lịch CPU. Scripts: [benchmark_threads.py](benchmark_threads.py) (SIMD A/B) · [benchmark_contention.py](benchmark_contention.py) (threads + tranh chấp).

### 4.A — SIMD bật vs tắt (yêu cầu lõi của đề) · `num_threads=4`

Build **2 bản** cùng mã nguồn (script [build_whispercpp_simd.sh](build_whispercpp_simd.sh)):
`build-simd` (bật vector hóa) vs `build-nosimd` (tắt AVX/AVX2/FMA/F16C → vòng lặp **vô hướng scalar**, chính là "Python thuần tuần tự" mà đề cấm).

| Build | Vector hóa | RTF ↓ | WER % | Kết luận |
|-------|-----------|------:|------:|---|
| `build-nosimd` (scalar) | ❌ tắt | 0.493 | 34.43 | bản "tuần tự" — chậm |
| **`build-simd` (AVX2/FMA)** | ✅ bật | **0.174** | 38.41 | **nhanh hơn ~2.8×** |

> Trên máy đo, `system_info` xác nhận: bản simd có `AVX2=1 FMA=1 F16C=1`, bản nosimd trống. **Trên Pi 5 thật, vai trò của AVX2 do NEON+dotprod đảm nhiệm** — bản chất "1 lệnh xử lý cả vector" là như nhau. → Đây là minh chứng định lượng cho yêu cầu *"tận dụng tập lệnh vector"*.
>
> *(WER bản scalar nhỉnh hơn vài % chỉ là nhiễu thống kê của 20 mẫu — xem Khối 1 mục 5; điều bền vững là chênh lệch **tốc độ**.)*

> **Vì sao chỉ quét `num_threads` 1→4?** Pi 5 có **đúng 4 nhân Cortex-A76, KHÔNG có SMT** → trần hữu ích là 4 luồng; đặt hơn 4 là vô nghĩa trên phần cứng này. Để mô phỏng sát nhất, ta **ghim tiến trình vào đúng 4 nhân vật lý** bằng `taskset -c 0,2,4,6` (4 nhân khác nhau, bỏ qua luồng SMT anh em). Script: [benchmark_contention.py](benchmark_contention.py).

### 4.B — Quét `num_threads` 1→4 khi ASR **chạy một mình** trên 4 nhân

| threads | RTF ↓ | tăng tốc vs t=1 | ghi chú |
|--------:|------:|----------------:|---|
| 1 | 0.334 | 1.00× | |
| 2 | 0.193 | 1.73× | lời lớn |
| 3 | 0.158 | 2.11× | lời giảm dần |
| **4** | **0.140** | **2.39×** | ✅ **nhanh nhất = số nhân** |

→ Khi whisper **độc chiếm** 4 nhân: nhanh dần tới `num_threads=4`, và t=4 **nhanh hơn t=2 ~28%**. *Nhưng* lợi ích **giảm dần** (1→2 lời 73%; 3→4 chỉ thêm ~13%) vì băng thông RAM dần bão hòa. Lưu ý: đây là cảnh **lý tưởng** — thực tế Pi 5 không bao giờ rảnh đến vậy → xem 4.C.

### 4.C — ⭐ Thí nghiệm TRANH CHẤP: vì sao `num_threads=4` lại chậm hơn `=2` (Câu 2)

Giữ **đúng 4 nhân & num_threads ≤ 4**, nhưng cho chạy song song **2 luồng tải nền** (vòng lặp bận CPU, ghim cùng 4 nhân) để **giả lập HĐH + luồng thu âm ALSA + TTS** cũng đang ăn CPU — đúng cảnh một robot voice-to-voice thật.

| num_threads | RTF (độc chiếm) | **RTF (2 nhân đang bận)** | tải nền làm gì |
|------------:|----------------:|--------------------------:|---|
| 1 | 0.334 | 0.358 | 1 whisper + 2 nền = 3/4 nhân — ổn |
| **2** | 0.193 | **0.234** ✅ | 2 whisper + 2 nền = **4/4 nhân — vừa khít** |
| 3 | 0.158 | 0.881 ❌ | 3+2 = 5 luồng / 4 nhân — bắt đầu quá tải |
| 4 | **0.140** | **2.456** ❌❌ | 4+2 = 6 luồng / 4 nhân — **kẹt cứng** |

→ Khi 4 nhân **bị chia sẻ**: đỉnh tụt về **`num_threads=2`**, còn **`num_threads=4` chậm hơn `=2` tới +949%** (RTF 2.456 — *chậm hơn cả thời gian thực*). Lý do: 4 luồng whisper + 2 luồng nền = 6 luồng tranh 4 nhân → cứ 1 luồng whisper bị HĐH cướp nhịp là **cả nhóm kẹt ở hàng rào đồng bộ** (mục 5.2). **Đây chính xác là hiện tượng "4 < 2" đề hỏi**, và là lý do ta chọn **`num_threads=3`** (chừa 1 nhân) thay vì 4.

---

## 5. Giải thích sâu (phần "dạy cách xử lý")

### 5.1 Vì sao bật SIMD nhanh hơn (2.8×)?

Phép tính nặng nhất của Whisper là **nhân ma trận (matmul)** trong các lớp attention/feed-forward — bản chất là hàng triệu phép **nhân-cộng dồn (multiply-accumulate)**.
- **Không SIMD (scalar):** CPU nhân **từng cặp số một**, mỗi nhịp 1 phép.
- **Có SIMD (NEON/AVX):** 1 lệnh nạp cả **vector** rồi nhân-cộng song song nhiều phần tử/nhịp. Với INT8, lệnh **SDOT/UDOT** của Cortex-A76 còn gộp *"nhân 4 cặp int8 + cộng dồn vào int32"* trong **đúng 1 lệnh** → đây là lý do mức **Q8_0/INT8** đã chọn ở Khối 1 và backend NEON **bổ trợ nhau**: chọn 8-bit ở Khối 1 chỉ phát huy khi backend ở Khối 2 có lệnh dot-product int8.
- Đó là vì sao "thư viện Python thuần tuần tự" bị cấm: nó chạy vòng lặp scalar, bỏ phí khối vector của CPU.

### 5.2 Vì sao thêm luồng KHÔNG nhanh thêm mãi — và đôi khi `num_threads=4` chậm hơn `=2`?

Có **3 cơ chế** cộng dồn (xếp theo mức độ chi phối):

1. **Nghẽn băng thông bộ nhớ (memory-bound) — gốc rễ.**
   Matmul của model lượng tử là tác vụ *đọc weight nhiều, tính trên mỗi byte ít* (arithmetic intensity thấp). 4 nhân Cortex-A76 **dùng chung một bộ điều khiển RAM (LPDDR4X) và một L3 cache 2MB**. Khi 2 luồng đã hút gần cạn băng thông, thêm luồng thứ 3–4 **không có thêm dữ liệu để tính** — chúng *chờ RAM* chứ không *thiếu CPU*. Tăng tốc bão hòa.

2. **Chi phí đồng bộ hàng rào (barrier sync).**
   whisper.cpp/ggml chia mỗi op cho N luồng rồi **chờ tất cả xong** (barrier) mới sang op kế. Model **tiny rất nhỏ** → phần việc mỗi luồng tí xíu, trong khi chi phí dựng/gom luồng + chờ barrier là **cố định và tăng theo N**. Càng nhiều luồng, phần "chờ nhau" càng lấn phần "tính".

3. **Quá tải nhân + đói tài nguyên hệ thống (oversubscription) — thủ phạm của "4 < 2".**
   Pi 5 chỉ 4 nhân **không SMT**. Nếu đặt `num_threads=4`, whisper đòi trọn 4 nhân → nhưng **HĐH, luồng thu âm (ALSA), luồng chính Python, và TTS cũng cần nhân** → tổng số luồng *muốn chạy* > 4. Vì ggml dùng **hàng rào đồng bộ** (cơ chế 2): chỉ cần **1 trong 4 luồng whisper bị HĐH cướp nhịp**, thì 3 luồng kia phải **đứng chờ ở barrier** cho tới khi nó được xếp lịch lại → một lần preempt làm **cả nhóm khựng**. Càng nhiều luồng whisper thì xác suất "có 1 luồng bị cướp nhịp" càng cao → đổ vỡ dây chuyền. Thí nghiệm 4.C đo thẳng: khi 2 nhân đang bận, `num_threads=4` cho RTF **2.456** so với `=2` chỉ **0.234** — **chậm gấp ~10×**, đúng tình huống "`=4` hoá ra chậm hơn `=2`".

> **Kết luận hành động:** đặt `num_threads ≈ số nhân vật lý`, và **chừa 1 nhân** cho phần còn lại của pipeline voice-to-voice. Với Pi 5 → **3** (an toàn) hoặc 4 (nếu ASR chạy cô lập). Quy tắc vàng: **dùng số nhân vật lý, không tính luồng SMT**.

### 5.3 Cách BUILD đúng trên Raspberry Pi 5 (ARM thật)

```bash
# Pi OS Bookworm 64-bit, kernel >= 6.6 (Bullseye thiếu kernel NEON tối ưu)
sudo apt install -y build-essential cmake git
git clone https://github.com/ggml-org/whisper.cpp && cd whisper.cpp

# Cách 1 — để cmake tự dò CPU (khuyến nghị, đơn giản):
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build build -j4 --target whisper-cli

# Cách 2 — ép tường minh tập lệnh của Cortex-A76 (chắc ăn có dotprod+fp16):
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16
cmake --build build -j4 --target whisper-cli

# Chạy: -t 3 (chừa 1 nhân), model Q8_0 đã chuẩn bị ở Khối 1
./build/bin/whisper-cli -m ggml-tiny-q8_0.bin -t 3 -l vi -f audio.wav
# Kiểm tra dòng system_info phải thấy: NEON = 1 | ... (xác nhận SIMD đã bật)
```

---

## 6. Lưu ý đọc số (giữ tính trung thực như Khối 1)

- **Máy đo là x86_64 (AMD Ryzen, AVX2), KHÔNG phải Pi 5 (NEON).** Vì vậy:
  - Số RTF **tuyệt đối** sẽ khác trên ARM (Pi 5 chậm hơn x86 nhiều lần).
  - Cái **chuyển được** sang Pi 5 là **bản chất & thứ hạng**: (a) SIMD nhanh hơn scalar *nhiều lần*; (b) khi nhân bị chia sẻ thì **đặt `num_threads` quá tay sụp đổ hiệu năng** — đỉnh nằm ở *(số nhân − số nhân đang bận)*. Đây là tính chất kiến trúc (hàng rào đồng bộ + tranh nhân), không phụ thuộc x86 hay ARM.
- **AVX2 đóng vai "đại diện" cho NEON** trong thí nghiệm SIMD: cả hai đều là bộ lệnh vector 128/256-bit; ý nghĩa "1 lệnh ↔ nhiều phần tử" giống nhau. Trên Pi 5, hãy xác nhận bằng `system_info: ... NEON = 1`.
- **Đừng so số tuyệt đối GIỮA các bảng khác setup:** 4.A đo `num_threads=4` **không ghim** (toàn máy) ra 0.174; 4.B đo `num_threads=4` **ghim đúng 4 nhân** ra 0.140 — hai con số này khác nhau chỉ vì *cách ghim nhân khác nhau*, không mâu thuẫn. Mỗi bảng chỉ so **trong nội bộ** nó (4.A so SIMD on/off; 4.B/4.C so theo số luồng).
- **20 mẫu là ít** → chênh WER vài % giữa các cấu hình là **nhiễu** (xem Khối 1 mục 5). Ở khối này ta chỉ đọc cột **RTF**; WER chỉ để chứng minh đổi backend/threads **không phá độ chính xác** (luôn ~38%).
- **Mức độ "tải nền = 2" là để minh họa cơ chế**, không phải đo chính xác tải thật của Pi 5. Trên Pi 5 thật, tải nền (HĐH + ALSA + TTS) thường nhẹ hơn 2 nhân full-load, nên **đỉnh thực dụng là `num_threads=3`** (chừa 1 nhân) — an toàn giữa "4 khi rảnh" và "2 khi bận". Điều bền vững: **đừng để whisper đòi hết số nhân**.

---

## 7. Tài liệu tham khảo

**Backend & runtime**
1. *whisper.cpp* (ggml) — port C/C++ chạy CPU, hỗ trợ NEON/dotprod: [github.com/ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp). → backend được chọn; tham số `-t/--threads` mặc định **4**.
2. *sherpa-onnx* (k2-fsa, nền ONNX Runtime) — backend thay thế, hỗ trợ Raspberry Pi/ARM, INT8: [github.com/k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) · [tài liệu](https://k2-fsa.github.io/sherpa/onnx/index.html). → so sánh ở Câu 1 (part_4).
3. *ggml — hướng dẫn build CPU ARM* (`GGML_NATIVE`, `GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`): [whisper.cpp build docs](https://github.com/ggml-org/whisper.cpp/blob/master/docs/build.md).

**SIMD / NEON / dot-product**
4. Arm Developer — *"Exploring the Arm dot product instructions"* (SDOT/UDOT tăng tốc int8): [community.arm.com](https://community.arm.com/arm-community-blogs/b/tools-software-ides-blog/posts/exploring-the-arm-dot-product-instructions). → vì sao Q8_0/INT8 nhanh trên Cortex-A76 (mục 5.1).
5. Arm — *NEON Programmer's Guide / Architecture* (SIMD 128-bit): [developer.arm.com/architectures/instruction-sets/intrinsics](https://developer.arm.com/architectures/instruction-sets/intrinsics/). → khái niệm "1 lệnh, nhiều dữ liệu".

**Số luồng / hiệu năng đa nhân**
6. whisper.cpp issue #200 — *"Diminishing returns with increasing number of threads"*: [github.com/ggml-org/whisper.cpp/issues/200](https://github.com/ggml-org/whisper.cpp/issues/200). → xác nhận thực nghiệm lợi ích threads giảm dần rồi tụt (mục 4.B/4.C, 5.2).
7. Khái niệm *Roofline / memory-bound vs compute-bound* (vì sao tác vụ băng-thông-thấp không scale theo nhân): S. Williams et al., *"Roofline: An Insightful Visual Performance Model"*, CACM 2009 — [doi.org/10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785).

**Phần cứng đích**
8. Raspberry Pi — *Processors / BCM2712* (4× Cortex-A76 2.4GHz, L2 512KB/nhân, **L3 2MB dùng chung**, không SMT): [raspberrypi.com/documentation/.../processors](https://www.raspberrypi.com/documentation/computers/processors.html).
9. Arm — *Cortex-A76* (ARMv8.2-A, NEON + dotprod + fp16): [developer.arm.com/Processors/Cortex-A76](https://developer.arm.com/Processors/Cortex-A76).

---
*Scripts: [build_whispercpp_simd.sh](build_whispercpp_simd.sh) (build 2 biến thể SIMD on/off) · [benchmark_threads.py](benchmark_threads.py) (đo SIMD A/B) · [benchmark_contention.py](benchmark_contention.py) (sweep 4 nhân 1→4 + thí nghiệm tranh chấp) — Số liệu thô: [results_threads.json](results_threads.json) (SIMD), [results_contention.json](results_contention.json) (threads + tranh chấp)*
