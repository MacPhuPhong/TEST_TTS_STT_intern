# Phần 4 — Câu hỏi giải trình (Documentation)

> Đề bài: [debai1.md](../de_bai/debai1.md) — Mục 4.
>
> **Quy ước:** phần này trả lời **sau khi hoàn thành đủ 3 khối thiết kế** (Khối 1 ✅, Khối 2 ✅, Khối 3 ✅), vì các câu hỏi gắn với từng khối:
> - Câu 4 ← Khối 1 (lượng tử hóa) — **đã trả lời**
> - Câu 1, 2 ← Khối 2 (backend, threads) — **đã trả lời**
> - Câu 3 ← Khối 3 (quản lý bộ nhớ / I/O) — **đã trả lời**

---

## Câu 1 — Lựa chọn Backend  ✅ *(có lời giải từ Khối 2)*

> Dùng `whisper.cpp` hay `sherpa-onnx` để triển khai Whisper trên Raspberry Pi 5?

**Chọn `whisper.cpp` (ggml).** Lý do — đo & phân tích ở [Khối 2](../part_2_design_task/khoi_2/toi_uu_hoa_backend.md):

- **Khớp đường lượng tử của Khối 1:** ta đã chọn **Q8_0** (định dạng ggml). whisper.cpp chạy thẳng Q8_0, khai thác lệnh **SDOT/UDOT (NEON)** của Cortex-A76 cho matmul int8.
- **Build gọn, ít phụ thuộc:** chỉ cần cmake + gcc, ra 1 binary tĩnh; bật NEON bằng `-DGGML_NATIVE=ON` hoặc `-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`. sherpa-onnx kéo theo cả ONNX Runtime (nặng hơn) và **khởi tạo recognizer chậm hơn nhiều** (whisper.cpp nạp model ~vài giây, sherpa-onnx có báo cáo tới ~24s với model lớn) — bất lợi cho ràng buộc "load 1 lần lúc warm-up" của Khối 3.
- **Cùng hệ định dạng:** binary `whisper-quantize` của chính whisper.cpp tạo ra Q8_0 ở Khối 1 → không cần convert chéo runtime.

> **sherpa-onnx khi nào hợp lý?** Khi cần **một runtime chung cho cả STT + TTS + VAD** (sherpa hỗ trợ sẵn), hoặc cần ràng buộc ngôn ngữ/nền tảng đa dạng. Cho bài Push-to-Talk Whisper-only trên Pi 5, **whisper.cpp tối giản và nhanh đường khởi tạo hơn**.

**Bảng chốt:**

| Tiêu chí | **whisper.cpp** ✅ | sherpa-onnx |
|---|---|---|
| Khớp Q8_0 (Khối 1) | ✅ định dạng gốc ggml | cần model ONNX riêng (INT8) |
| NEON/dotprod int8 | ✅ kernel ggml tối ưu | ✅ qua ONNX Runtime |
| Phụ thuộc | nhẹ (cmake+gcc) | nặng (ONNX Runtime) |
| Cold-start nạp model | nhanh (~vài giây) | chậm hơn |
| Hợp khi... | Whisper-only, nhúng tối giản | cần STT+TTS+VAD chung 1 SDK |

---

## Câu 2 — Cấu hình luồng (Thread Allocation)  ✅ *(có lời giải từ Khối 2)*

> Pi 5 có 4 nhân. Set `num_threads` bao nhiêu? Vì sao đôi khi `num_threads=4` lại chậm hơn `num_threads=2`?

**Đặt `num_threads = 3`** (chừa 1 nhân cho HĐH + thu/phát audio + TTS); chỉ đặt 4 khi ASR chạy **cô lập**. **Không vượt 4** vì Cortex-A76 **không có SMT** (1 luồng/nhân) — Pi 5 chỉ 4 nhân nên quét tới 4 là đủ. Số đo ở [Khối 2](../part_2_design_task/khoi_2/toi_uu_hoa_backend.md) (ghim đúng 4 nhân = mô phỏng Pi 5, model Q8_0):

**(a) Khi ASR chạy MỘT MÌNH trên 4 nhân** → 4 là tốt nhất:

| num_threads | 1 | 2 | 3 | **4** |
|---|---|---|---|---|
| RTF ↓ | 0.334 | 0.193 | 0.158 | **0.140** ✅ |

**(b) Khi 4 nhân BỊ CHIA SẺ với HĐH+audio+TTS** (mô phỏng bằng 2 luồng tải nền) → đỉnh tụt về 2, và **4 chậm hơn 2**:

| num_threads | 1 | **2** | 3 | 4 |
|---|---|---|---|---|
| RTF ↓ | 0.358 | **0.234** ✅ | 0.881 ❌ | **2.456** ❌❌ |

→ **`num_threads=4` chậm hơn `=2` tới +949%** (2.456 vs 0.234). Đây chính là hiện tượng đề hỏi.

**Vì sao `=4` chậm hơn `=2`?** — ba cơ chế cộng dồn (chi tiết mục 5.2 Khối 2):

1. **Nghẽn băng thông bộ nhớ (memory-bound):** matmul model lượng tử đọc weight nhiều / tính ít; 4 nhân **chung 1 bộ điều khiển RAM + L3 2MB**. 2 luồng đã gần hút cạn băng thông → luồng 3–4 *chờ RAM* chứ không thiếu CPU → lợi ích giảm dần (thấy ở bảng a: 3→4 chỉ thêm ~13%).
2. **Chi phí đồng bộ barrier:** ggml chia mỗi op cho N luồng rồi **chờ tất cả xong** mới sang op kế; model **tiny quá nhỏ** nên phần "chờ nhau" tăng theo N lại lấn phần "tính".
3. **Quá tải nhân / đói hệ thống (thủ phạm chính của "4<2"):** đặt 4 = đòi trọn 4 nhân, nhưng HĐH + thu âm + TTS cũng cần nhân → tổng luồng *muốn chạy* > 4. Vì cơ chế barrier (#2), chỉ cần **1 luồng whisper bị HĐH cướp nhịp là cả 3 luồng kia đứng chờ** → đổ vỡ dây chuyền. Bảng (b) đo thẳng: 2 nhân bận thì `=4` cho RTF 2.456 còn `=2` chỉ 0.234 — **chậm gấp ~10×**.

**Câu bảo vệ thiết kế:** *"Trên Pi 5 tôi đặt num_threads=3, chừa 1 nhân cho hệ thống và TTS. num_threads=4 không phải lúc nào cũng nhanh hơn: khi ASR chạy một mình thì 4 tốt nhất, nhưng khi 4 nhân bị chia sẻ với HĐH/audio/TTS thì 4 luồng whisper + tải nền vượt 4 nhân → kẹt hàng rào đồng bộ, đo được chậm hơn num_threads=2 gần 10 lần. Vì tác vụ vốn memory-bound (4 nhân chung một bus RAM) nên qua 2–3 luồng băng thông đã bão hòa, đặt 3 vừa gần kịch tốc độ vừa để dành nhân cho phần còn lại của pipeline."*

---

## Câu 3 — Xử lý I/O độ trễ thấp  ✅ *(có lời giải từ Khối 3)*

> Nếu bắt buộc ghi PCM ra file cho process khác dùng, lưu ở thư mục nào trên Linux để đọc/ghi tức thời và không làm mòn thẻ nhớ?

**Lưu vào `tmpfs` — cụ thể `/dev/shm`** (hoặc `/run`, hoặc `/tmp` nếu được mount tmpfs). Đây là hệ tập tin **nằm trong RAM**: ghi/đọc tốc độ RAM và **không ghi 1 byte nào xuống thẻ MicroSD → không gây mòn (wear)**.

**Thứ tự ưu tiên (đo thật ở [Khối 3](../part_2_design_task/khoi_3/README.md) mục 4.D, payload PCM ~0.14 MB):**

| Cách | Thời gian ghi+đọc | So với ổ đĩa |
|---|---:|---:|
| **Tốt nhất: KHÔNG ghi file** — đẩy thẳng numpy/bytes trong RAM | **1.5 µs** | **~1000× nhanh hơn** |
| **Nếu BUỘC có file: `tmpfs` /dev/shm** | **0.13 ms** | **~12× nhanh hơn** |
| (Tránh) ghi ra thẻ/SSD thật | 1.54 ms | mốc — **và làm mòn thẻ** |

- **Vì sao `/dev/shm`?** Là tmpfs chuẩn POSIX cho bộ nhớ chia sẻ giữa các process → đúng tình huống "process khác dùng". Dữ liệu chỉ sống trong RAM, mất khi reboot — không sao vì đây là **file tạm**.
- **Vì sao KHÔNG ghi xuống thẻ?** MicroSD/SSD có **giới hạn số lần ghi**; trợ lý ghi file mỗi câu nói sẽ **bào mòn thẻ** và còn **chậm** (ghi ngẫu nhiên trên SD chậm hơn tmpfs nhiều lần — khoảng cách trên Pi còn lớn hơn số đo x86 ở trên).
- **Tốt hơn cả là không sinh file:** thiết kế ở [Phần 3](../part_3_coding/code.py) truyền thẳng mảng PCM (RAM) giữa ASR → TTS → loa, chỉ rơi xuống nhánh `/dev/shm` khi *bắt buộc* chia sẻ cho process ngoài.

**Câu bảo vệ thiết kế:** *"Tôi không ghi file tạm; PCM đi thẳng trong RAM giữa các khối. Nếu buộc phải xuất file cho process khác, tôi ghi vào `/dev/shm` (tmpfs — RAM), nhanh ~12× so với ghi thẻ và quan trọng hơn là **không ghi xuống MicroSD nên không làm mòn thẻ** của robot. Tuyệt đối không dùng thư mục trên thẻ nhớ cho dữ liệu tạm tần suất cao."*

---

## Câu 4 — Chọn mức lượng tử hóa  ✅ *(đã có lời giải từ Khối 1)*

> Chọn `FP16` | `INT8` | `Q8` | `Q5` | `Q4` cho Whisper-Tiny trên Pi 5? Giải thích tốc độ, RAM, độ chính xác và vì sao không chọn các mức còn lại.

**Chọn 8-bit: `Q8_0` (whisper.cpp) ≡ `INT8` (CTranslate2/sherpa-onnx).** Lý do theo đúng thứ tự ưu tiên *tốc-độ-trong-ràng-buộc ≤2%* — đã đo thực nghiệm ([Khối 1](../part_2_design_task/khoi_1/README.md)):

- **Q4_0 — loại:** nhanh nhất (RTF 0.092) nhưng **đo thật ΔWER +5.62% > 2%**, vi phạm ràng buộc. Model tiny quá nhỏ, ít phần dư để nén tới 4-bit.
- **Q5_1 — không chọn:** đạt ≤2% nhưng **chậm hơn Q8_0** (RTF 0.128 > 0.116, do dequant 5-bit đắt hơn), lại sát mép 2% → rủi ro khi gặp data khó.
- **Q8_0 / INT8 — CHỌN:** nhanh nhất trong nhóm đạt (RTF 0.116); khai thác lệnh **SDOT/UDOT (NEON)** của Cortex-A76 cho matmul int8; RAM giảm ~4× (78→44 MB); ΔWER ≈ 0.
- **FP16 — loại:** không nhanh hơn 8-bit trên CPU, RAM gấp đôi, còn **không chạy được** trên CPU x86 (CTranslate2 từ chối).

**Bảng tổng kết:**

| Mức | Tốc độ (RTF↓) | RAM/Size | ΔWER | Kết luận |
|---|---|---|---|---|
| Q4_0 | 0.092 (nhanh nhất) | 25 MB | +5.62% | ❌ vượt 2% |
| Q5_1 | 0.128 | 32 MB | ~0 (nhiễu) | ⚠ đạt nhưng chậm hơn & sát mép |
| **Q8_0 / INT8** | **0.116** | **44 MB** | **~0** | ✅ **chọn** |
| FP16 | — | 78 MB | ~0 | ❌ không chạy trên CPU |

**Câu bảo vệ thiết kế:** *"Tôi chọn 8-bit (Q8_0/INT8) vì đo thực nghiệm cho thấy nó là mức NHANH NHẤT vẫn giữ ΔWER ≤ 2%. Q4_0 tuy nhanh hơn nhưng làm WER tăng >5% — vi phạm. Đáng chú ý: với model tiny, Q8_0 còn nhanh hơn cả Q5_1 vì chi phí giải nén thấp hơn, nên 8-bit là điểm tối ưu cả tốc độ lẫn độ chính xác."*

→ Chi tiết số liệu, script và tài liệu tham khảo: [part_2_design_task/khoi_1/](../part_2_design_task/khoi_1/README.md).
