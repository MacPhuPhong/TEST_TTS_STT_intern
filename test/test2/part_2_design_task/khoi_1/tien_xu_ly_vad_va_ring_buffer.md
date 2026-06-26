# Khối 1 — Tầng tiền xử lý VAD & Quản lý Bộ đệm vòng (Ring Buffer)

> Đề bài: [debai2.md](../../de_bai/debai2.md) · Phần cứng đích: Raspberry Pi 5 (BCM2712, 4× Cortex-A76 ARM64, không GPU)
>
> *Đây là Khối 1 phần Nhiệm vụ Thiết kế của **Bài kiểm tra AI Edge số 2** (trợ lý giọng nói always-on trên xe điện). Thiết kế ở khối này được dùng lại trực tiếp ở **Khối 2** (Producer-Consumer: VadGate đẩy đoạn nói vào Queue) và **Phần 3** (Coding). Các câu hỏi giải trình trả lời riêng ở [part_4_documentation](../../part_4_documentation/).*

## 1. Nhiệm vụ

Thiết kế **module thu âm liên tục (always-on)** từ micro cho trợ lý trên bảng điều khiển xe điện. Vì xe chạy ngoài đường, dòng âm thanh đầy **tiếng ồn môi trường: gió, còi xe, tiếng động cơ**. Module phải:

1. **Tích hợp một VAD siêu nhẹ** để **lọc bỏ tiếng ồn** — chỉ giữ lại đoạn có **tiếng người nói** thật.
2. **Quản lý audio thô bằng Ring Buffer kích thước CỐ ĐỊNH** (ví dụ 3 giây gần nhất).

## 2. Ràng buộc — đọc kĩ trước khi giải

Đây là một bài toán **tối ưu có ràng buộc kép** (vừa CPU, vừa bộ nhớ), không phải "chọn VAD chính xác nhất":

| # | Ràng buộc (trích đề) | Ý nghĩa kỹ thuật |
|---|---|---|
| **R1** | Khi **chờ** (Background Listening): Audio + VAD **≤ 40% CPU** | Đây là **trần** cho luồng always-on — phải nhường nhịp cho điều khiển motor + dashboard. Luồng này chạy **24/7** nên chi phí phải cực nhỏ và **ổn định**. |
| **R2** | Khi **thực thi** (ASR + TTS): **≤ 70% CPU** | VAD là **cổng** quyết định *bao lâu một lần* tầng đắt tiền (ASR SenseVoiceSmall + TTS) được kích hoạt. **VAD sai (kêu nhầm) → ASR chạy oan → vỡ trần 70%.** ⇒ R1 và R2 **liên đới** qua chất lượng VAD. |
| **R3** | Audio thô quản lý bằng **Ring Buffer cố định** (vd 3s). **Cấm mảng/list vô tận** gây **tràn RAM sau vài giờ** | Always-on = chạy liên tục nhiều giờ. Mọi cấu trúc **tăng theo thời gian** sẽ OOM trên Pi 5 (RAM 4/8 GB). RAM phải **phẳng vĩnh viễn**. |
| **R4** | Lọc **gió / còi xe / động cơ** | Đây là 3 loại nhiễu **phi-dừng / có-tông** — chính là tử huyệt của VAD dựa-năng-lượng. Là phép thử thật cho "khả năng lọc nhiễu". |

> **Nhận định cốt lõi (rút ra sau khi đo):** R1 (40% CPU) **cả hai** ứng viên VAD đều vượt qua dễ dàng → **không phải** yếu tố quyết định. Yếu tố quyết định là **R4 (chống nhiễu)**, và nó **kéo theo R2** (VAD kêu nhầm thì ASR chạy oan). Vì vậy phải chọn VAD theo **độ chống nhiễu**, miễn là còn lọt R1 — và Silero lọt R1 rất thoải mái.

---

## 3. Hiểu rõ thuật ngữ (giải nghĩa trước khi giải)

| Thuật ngữ | Nghĩa ngắn gọn | Vì sao quan trọng ở bài này |
|---|---|---|
| **VAD** (Voice Activity Detection) | Bộ phân loại nhị phân **từng khung ngắn**: "có tiếng người" hay "không". | Cổng vào của cả hệ — quyết định khi nào đánh thức ASR. |
| **WebRTC VAD** | VAD kinh điển của Google, mô hình **GMM trên đặc trưng năng lượng theo băng tần**. Cực nhẹ (C thuần). 4 mức "khó tính" (mode 0–3). | Ứng viên 1. Nhẹ nhưng **giả định nhiễu "dừng" (stationary)** → yếu với nhiễu tông/phi-dừng. |
| **Silero VAD** | VAD **mạng nơ-ron** nhỏ (~1.8 MB ONNX), học đặc trưng tiếng nói. Cửa sổ 512 mẫu (32 ms) @16kHz. | Ứng viên 2. Nặng hơn ~20× nhưng vẫn tí hon, **chống nhiễu tốt hơn hẳn**. |
| **Stationary vs Non-stationary noise** | Nhiễu **dừng** = phổ ổn định theo thời gian (quạt). **Phi-dừng** = thay đổi (gió giật, còi bíp). | Động cơ/gió/còi đều **phi-dừng hoặc có tông** → tách "dừng" cổ điển thất bại. |
| **False trigger (dương tính giả)** | VAD kêu "có tiếng" trong khi **chỉ có nhiễu**. | Tốn kém nhất: mỗi lần kêu nhầm → đánh thức ASR (SenseVoiceSmall) chạy oan → đốt CPU/pin, dễ vỡ trần 70% (R2). |
| **Recall (độ nhạy)** | Trong các khung **thật sự có tiếng**, bao nhiêu % được bắt. | Thiếu recall → mất chữ đầu/cuối câu → ASR nghe cụt. |
| **Ring Buffer (bộ đệm vòng)** | Mảng **cố định**; ghi vòng, đầy thì **đè mẫu cũ nhất**. RAM **phẳng mãi mãi**. | Cốt lõi R3 — chống tràn RAM cho hệ chạy nhiều giờ. |
| **Pre-roll** | Lấy thêm một ít audio **trước** mốc VAD phát hiện. | Người nói thường vào tiếng trước khi VAD "chắc cú" → pre-roll chống **cụt âm đầu**. |
| **Hangover** | Chờ thêm N khung im **trước khi** chốt "hết câu". | Người nói ngừng lấy hơi giữa câu — hangover tránh cắt vụn câu. |
| **CPU-time / audio-time** | Giây CPU bỏ ra ÷ giây audio xử lý = **% của 1 nhân**. | Đây chính là con số đem so với trần **40%** (R1). |
| **RTF / Real-time factor** | Nhanh gấp mấy lần thời gian thực. RT×200 = xử lý 1 s audio mất 5 ms. | Cho thấy dư địa real-time của luồng always-on. |
| **VmRSS** | RAM vật lý tiến trình đang giữ (đọc `/proc/self/status`). | Thước đo phát hiện rò rỉ (R3) — không cần thư viện ngoài. |

---

## 4. ✅ CHỐT HẠ

> **(1) Chọn VAD: Silero VAD** (ngưỡng `threshold = 0.5`, **giới hạn 1 luồng** onnxruntime), **không** dùng WebRTC VAD.
> **(2) Bộ đệm: Ring Buffer cố định 3 giây** (numpy cấp phát **đúng 1 lần**, ghi vòng), kèm **VadGate** (state machine pre-roll + hangover) để cắt ra từng đoạn nói rồi đẩy sang Khối 2.

| Quyết định | Bằng chứng đo được (máy x86, 1 nhân) | Ràng buộc |
|---|---|---|
| **Silero thay vì WebRTC** | WebRTC **kêu nhầm 98–100%** trên nhiễu động cơ/còi; Silero **0%** mà recall vẫn 86% — mục 5.B | **R4** (và kéo theo **R2**) |
| Cả hai đều **lọt 40% CPU** dễ dàng → CPU không phải yếu tố quyết định | Silero **0.48%/1 nhân**, WebRTC 0.02% — mục 5.A | **R1** |
| Trả thêm ~20× CPU cho Silero là **đáng** | 0.48% vẫn tí hon; bù lại **không đánh thức ASR oan** (chặn vỡ R2) | R1 ↔ R2 |
| **Ring Buffer cố định, không list vô tận** | Ring: trôi **+0.02 MB / 1.8 h** (≈ phẳng). List vô tận: **+233 MB/giờ** → OOM — mục 5.C | **R3** |
| Giới hạn VAD **1 luồng** | Đã đủ **RT×206**; không giành nhân của motor/dashboard | **R1** |

---

## 5. Kết quả thực đo

> Máy đo: **x86_64 AMD Ryzen 7 5700U**, **ghim 1 nhân** (`taskset -c 0`), onnxruntime **1 luồng**, best-of-3. Silero v5 ONNX chạy bằng `onnxruntime` (KHÔNG cần PyTorch). Nguồn speech: **400 file VIVOS tiếng Việt** 16kHz mono. Nhiễu: **tổng hợp đúng bản chất** động cơ/gió/còi (xem mục 7 — Lưu ý đọc số).
> Scripts: [benchmark_vad_cpu.py](benchmark_vad_cpu.py) · [benchmark_vad_accuracy.py](benchmark_vad_accuracy.py) · [benchmark_ringbuffer.py](benchmark_ringbuffer.py). Số thô: [results_vad_cpu.json](results_vad_cpu.json) · [results_vad_accuracy.json](results_vad_accuracy.json) · [results_ringbuffer.json](results_ringbuffer.json).

### 5.A — Chi phí CPU (ràng buộc R1: ≤ 40%) · luồng audio liên tục 64.7 s

| VAD | Cửa sổ | **CPU (% của 1 nhân)** | Lat p50 | Lat p95 | Lat max | RTF |
|---|---:|---:|---:|---:|---:|---:|
| **Silero VAD** | 32 ms | **0.48 %** | 0.137 ms | 0.231 ms | 0.603 ms | **×206** |
| WebRTC mode 0 | 30 ms | 0.021 % | 0.0047 ms | 0.0057 ms | 0.018 ms | ×4825 |
| WebRTC mode 1 | 30 ms | 0.020 % | 0.0043 ms | 0.0052 ms | 0.018 ms | ×5020 |
| WebRTC mode 2 | 30 ms | 0.020 % | 0.0043 ms | 0.0049 ms | 0.019 ms | ×5110 |
| WebRTC mode 3 | 30 ms | 0.021 % | 0.0043 ms | 0.0076 ms | 0.020 ms | ×4795 |

**Đọc kết quả:**
1. **Cả hai đều bé hơn trần 40% tới ~2–3 bậc** (0.48% và 0.02% trên *một* nhân). Quy đổi thận trọng sang Pi 5 (giả định chậm **×8**, NEON hẹp hơn AVX2): Silero ≈ **3.9%/1 nhân**, WebRTC ≈ **0.17%/1 nhân** — **vẫn lọt R1 rất xa**. ⇒ R1 **không** phân định được hai VAD.
2. Latency mỗi cửa sổ **p95 = 0.23 ms ≪ 32 ms** ngân sách real-time → kịp thừa, không nghẽn luồng audio.
3. Silero "đắt" hơn WebRTC ~24× **nhưng giá trị tuyệt đối vẫn tí hon** → chênh lệch này **không đáng để đánh đổi độ chính xác** (mục 5.B).

### 5.B — ⭐ ĐỘ CHÍNH XÁC & CHỐNG NHIỄU (thí nghiệm QUYẾT ĐỊNH · R4) · TB trên 30 file + 5 seed nhiễu

| Cấu hình | Speech detect ↑ | False-trig **động cơ** ↓ | **gió** ↓ | **còi** ↓ | Recall @SNR 5dB | @0dB |
|---|---:|---:|---:|---:|---:|---:|
| **Silero @0.5** ✅ | 86.2 % | **0.0 %** | **0.0 %** | **0.0 %** | 84.6 % | 84.6 % |
| Silero @0.3 | 87.2 % | **0.0 %** | **0.0 %** | **0.0 %** | 86.0 % | 85.9 % |
| WebRTC mode 0 | 93.9 % | **100 %** | 99.4 % | **100 %** | 100 %\* | 100 %\* |
| WebRTC mode 1 | 93.5 % | **100 %** | 96.9 % | **100 %** | 100 %\* | 100 %\* |
| WebRTC mode 2 | 91.0 % | **100 %** | 94.1 % | **100 %** | 100 %\* | 100 %\* |
| WebRTC mode 3 (gắt nhất) | 85.3 % | 99.3 % | 17.0 % | **100 %** | 89.8 % | 99.4 %\* |

> \* Recall của WebRTC = 100% là **vô nghĩa**: nó gắn nhãn "có tiếng" cho *gần như mọi thứ*, kể cả nhiễu thuần → "đúng" với speech chỉ vì nó **luôn luôn kêu**.

**Đọc kết quả — đây là lý do chọn Silero:**
1. **WebRTC kêu nhầm 94–100% trên nhiễu** động cơ và còi. Tăng độ gắt (mode 3) vẫn **không cứu được**: động cơ 99.3%, còi **100%** — chỉ gió giảm còn 17% (mà lại bắt đầu mất recall). Lý do bản chất: WebRTC phân loại bằng **năng lượng theo băng tần** + giả định nhiễu "dừng"; **tông còi và hài động cơ là tín hiệu "có cấu trúc"** → nó tưởng là tiếng người.
2. **Silero kêu nhầm 0.0%** trên **cả ba** loại nhiễu, mà recall speech sạch vẫn **86%** và **gần như không tụt khi xe chạy** (động cơ @0dB: 84.6%). Vì nó học **đặc trưng tiếng nói**, không chỉ năng lượng.
3. **Hệ quả tới R2:** giả sử trên đường, động cơ rền **liên tục**. WebRTC sẽ trigger ~**100% thời gian** → Thread ASR (SenseVoiceSmall — tầng **đắt nhất**) bị đánh thức **không ngừng** → **chắc chắn vỡ trần 70% CPU** và đốt pin. Silero giữ cổng đóng khi chỉ có động cơ → ASR chỉ chạy khi **thật sự có người nói**. **Đây mới là cách thực sự tiết kiệm CPU toàn hệ**, không phải chọn VAD rẻ nhất.

### 5.C — Ring Buffer cố định KHÔNG rò rỉ vs list vô tận (R3)

Nạp các chunk 32 ms liên tục (mô phỏng always-on), lấy mẫu **VmRSS**:

| Thiết kế | Khối lượng | RSS đầu→cuối | Trôi/Tăng | **Ngoại suy / giờ** |
|---|---|---:|---:|---:|
| **Ring Buffer 3 s** (đúng) | 200 000 chunk (**~1.8 h** audio) | 67.88 → 67.91 MB | **+0.02 MB** | **≈ 0.01 MB/giờ** ✅ |
| `list.append` (sai) | 120 000 chunk (~1 h audio) | 68.86 → 306.32 MB | **+237 MB** | **≈ 233 MB/giờ** ❌ (lý thuyết 230) |

**Throughput ghi Ring Buffer (C3):** **1.306.250 ghi/giây** = **0.77 µs/ghi** = **×41.800 real-time** → chi phí CPU của bản thân ring buffer **≈ 0**.

**Kiểm tra chức năng VadGate (C0):** trên 1 file VIVOS 10.03 s, VadGate cắt đúng **3 đoạn nói**, tổng **6.98 s** (phần còn lại là khoảng lặng đầu/cuối/giữa câu bị loại) → đúng kỳ vọng.

**Đọc kết quả:**
1. Ring buffer **phẳng tuyệt đối**: sau ~1.8 giờ audio chỉ trôi **0.02 MB** (nhiễu đo). Ngoại suy **0.01 MB/giờ ≈ 0** → chạy **nhiều ngày** vẫn không tràn.
2. List vô tận tăng **233 MB mỗi giờ** (khớp lý thuyết: 1 chunk 512×4 B ÷ 32 ms = 64 KB/s ≈ 230 MB/h). Trên Pi 5 RAM 4 GB → **OOM sau ~15–30 phút** nếu giữ float, **đúng y nguyên cái đề cảnh báo**.

---

## 6. Giải thích sâu (phần "dạy cách xử lý")

### 6.1 Vì sao always-on lại đổi tiêu chí so với push-to-talk?

Ở Bài 1 (push-to-talk) người dùng **bấm nút** mới thu — không cần VAD, không lo nhiễu nền. Ở Bài 2 **micro luôn mở**, nên xuất hiện 2 sức ép mới: (a) một luồng chạy **24/7** ăn CPU/pin liên tục → phải **cực nhẹ và ổn định** (R1); (b) **không có nút** để phân định "khi nào là lệnh" → **VAD trở thành cổng**, và **chất lượng cổng quyết định chi phí toàn hệ** (R2). Vì thế bài này **không** hỏi "VAD nào nhẹ nhất" mà hỏi "**VAD nào đủ nhẹ VÀ không kêu nhầm**".

### 6.2 Vì sao WebRTC thất bại với gió/còi/động cơ (gốc rễ thuật toán)

WebRTC VAD tính **năng lượng theo 6 dải tần** rồi cho qua một **GMM 2 lớp** (speech / non-speech) huấn luyện với giả định **nhiễu là nền dừng, năng lượng thấp**. Cơ chế đó **sụp** khi:
- **Còi xe**: tín hiệu **tông thuần + hài** (440 Hz…) — phổ "có cấu trúc, năng lượng cao" giống đặc trưng hữu thanh của tiếng nói → GMM nghiêng về "speech". Đo được: **kêu nhầm 100%, mọi mode**.
- **Động cơ**: **hài bậc thấp + rền dải rộng** năng lượng lớn → vượt ngưỡng năng lượng → "speech". Kêu nhầm **99–100%**.
- **Gió giật**: **phi-dừng** (điều biên chậm) phá vỡ giả định "nền dừng" → kêu nhầm 94–100% (mode 3 mới ép xuống 17% nhưng đánh đổi recall).

Tăng `mode` chỉ **nâng ngưỡng năng lượng**, không cho GMM khả năng **phân biệt cấu trúc phổ** → không thể vừa loại còi/động cơ vừa giữ tiếng người.

### 6.3 Vì sao Silero thắng — và "đắt hơn 20×" vẫn là lựa chọn rẻ hơn

Silero là **mạng nơ-ron** học trực tiếp **dấu hiệu tiếng nói người** (formant, điều chế thời-tần đặc thù), không chỉ năng lượng → **0% kêu nhầm** trên cả 3 nhiễu. Bài toán chi phí thật là **chi phí toàn hệ**, không phải chi phí riêng tầng VAD:

```
Chi_phí_hệ ≈ Chi_phí_VAD(24/7)  +  P(trigger) × Chi_phí_ASR_TTS(mỗi lần)
                ~0.5% / nhân          ↑↑↑ tầng ĐẮT NHẤT (SenseVoiceSmall + TTS)
```
WebRTC tiết kiệm 0.46%/nhân ở số hạng đầu, nhưng **đẩy `P(trigger)` lên ~1.0 vì động cơ** → số hạng sau **bùng nổ** → vỡ R2. Silero trả thêm 0.46%/nhân để kéo `P(trigger)` về đúng tỉ lệ người nói thật → **tổng chi phí thấp hơn nhiều**. Đây là một ví dụ kinh điển: **tối ưu cục bộ (VAD rẻ nhất) ≠ tối ưu toàn cục**.

> Vì sao chọn `threshold = 0.5` chứ không 0.3: ở 0.3 recall nhỉnh +1% nhưng dễ trigger hơn với năng lượng biên; 0.5 là điểm cân bằng tiêu chuẩn của Silero, vẫn 0% false-trigger và recall 86%. Có thể dán nhãn lại theo môi trường thực địa nếu cần.

### 6.4 Ring Buffer: vì sao "cố định" là cách CHỐNG rò rỉ tận gốc

Mấu chốt: **cấp phát đúng 1 lần** (`np.zeros(capacity)`), mọi `write` chỉ **copy tại chỗ + dịch con trỏ**, đầy thì **đè vòng**. Không có thao tác nào **cấp phát thêm theo thời gian** ⇒ RSS phẳng vĩnh viễn (đo: 0.01 MB/giờ). Ngược lại `list.append` giữ **mọi** chunk → bộ nhớ tăng tuyến tính → OOM. Đây cùng tinh thần "load-once, không tích lũy tham chiếu" của Khối 3 Bài 1, áp cho **dòng audio vô hạn**.

Vì sao **3 giây**: đủ để (a) chứa **pre-roll** vài trăm ms chống cụt âm đầu, (b) bao trọn một cụm lệnh ngắn, mà vẫn nhỏ (3s×16k×4B = **192 KB**, hằng số). Khi VAD báo bắt đầu nói, ta **đọc ngược** ring buffer lấy cả phần *trước* mốc phát hiện → không mất chữ đầu.

### 6.5 Đường đi dữ liệu (cầu nối sang Khối 2 & Phần 3)

```
                 luồng micro 16kHz (callback đẩy từng chunk 32ms)
                              │
                              ▼
   ┌──────────────────────────────────────────────┐
   │  RingBuffer 3s (cố định) ── ghi vòng, RAM phẳng │   ← R3
   └──────────────────────────────────────────────┘
                              │  mỗi chunk 32ms
                              ▼
        Silero VAD (1 luồng, 0.48%/nhân) ── prob ≥ 0.5 ?   ← R1, R4
                              │
                              ▼
   VadGate: SILENCE→(start_frames)→SPEECH→(hangover)→CHỐT đoạn
            + PRE-ROLL (đọc ngược ring buffer, chống cụt âm đầu)
                              │  on_segment(pcm)
                              ▼
        ▓ queue.put_nowait(pcm) ▓  ──►  Thread 2 (ASR)         ← KHỐI 2
        (chỉ đánh thức ASR khi CÓ TIẾNG NGƯỜI THẬT → giữ R2)
```
Mã hiện thực: [ring_buffer.py](ring_buffer.py) (`RingBuffer` + `VadGate`). Phần đẩy vào `queue.Queue` thread-safe và đánh thức Thread ASR là **Khối 2**; bản pseudo-code Producer-Consumer là **Phần 3**.

---

## 7. Lưu ý đọc số (giữ tính trung thực như Bài 1)

- **Máy đo là x86_64 (Ryzen, AVX2), KHÔNG phải Pi 5 (Cortex-A76, NEON).** Cái **chuyển được** là **thứ hạng & bản chất**, không phải số tuyệt đối:
  - CPU: Pi 5 chậm hơn (NEON 128-bit hẹp hơn AVX2 256-bit). Ngay cả khi giả định **chậm ×8**, Silero ≈ 3.9%/nhân, WebRTC ≈ 0.17%/nhân → **vẫn lọt 40% rất xa**. Kết luận "cả hai lọt R1" **bền vững**.
  - Chống nhiễu (R4) là **tính chất thuật toán**, **không phụ thuộc CPU** → khoảng cách 0% vs ~100% **giữ nguyên trên Pi**.
- **Nhiễu là TỔNG HỢP bằng numpy, không phải thu thực địa.** Mục tiêu là tái tạo đúng *tính chất* gây khó (tông còi, hài + rền động cơ, gió giật phi-dừng). Số tuyệt đối có thể khác bản ghi thật, nhưng **cơ chế thất bại của WebRTC** (tông/năng-lượng-cao → kêu nhầm) là **đã được tài liệu hoá rộng rãi** (xem mục 8). Khuyến nghị: trước khi triển khai, **đo lại bằng bản ghi cabin xe thật** để chốt `threshold`.
- **"Recall 100%" của WebRTC là bẫy số.** Nó cao chỉ vì VAD **luôn kêu** → đọc kèm cột false-trigger mới đúng. Chỉ số đáng tin là **cặp (detect cao, false-trigger thấp)** — chỉ Silero đạt.
- **Speech-detect 86% (Silero) KHÔNG phải "mất 14% tiếng nói".** File VIVOS có khoảng lặng đầu/cuối và **ngắt giữa câu**; các khung đó **đúng ra phải = non-speech**. 86% là tỉ lệ khung-có-năng-lượng-nói trên *toàn* file; VadGate (hangover) mới là cái ghép chúng thành câu liền mạch (C0: cắt đúng 3 đoạn).
- **VmRSS tuyệt đối (~68 MB) gồm cả Python + numpy + onnxruntime**, không chỉ ring buffer. Cái **đáng đọc** là **ĐỘ DỐC ≈ 0** (không rò rỉ), không phải con số tuyệt đối. Trên Pi nên cân nhắc giữ buffer ở **int16** (một nửa RAM) thay vì float32.

---

## 8. Tài liệu tham khảo

**VAD — hai ứng viên của đề**
1. *Silero VAD* (mô hình + ONNX, mục "context 64 mẫu" cho v5, khuyến nghị ngưỡng): [github.com/snakers4/silero-vad](https://github.com/snakers4/silero-vad).
2. *WebRTC VAD* — thuật toán GMM theo băng tần (mã gốc): [webrtc.googlesource.com/.../common_audio/vad](https://webrtc.googlesource.com/src/+/refs/heads/main/common_audio/vad/) · binding Python: [github.com/wiseman/py-webrtcvad](https://github.com/wiseman/py-webrtcvad).
3. So sánh thực nghiệm **Silero vs WebRTC** (độ chính xác & chống nhiễu): bài đánh giá của Silero team trong README repo (mục *Quality Metrics*) — [github.com/snakers4/silero-vad#quality-metrics](https://github.com/snakers4/silero-vad).

**Cơ sở lý thuyết VAD / nhiễu phi-dừng**
4. J. Sohn, N. S. Kim, W. Sung — *A Statistical Model-Based Voice Activity Detection* (1999): nền tảng VAD thống kê và vì sao giả định nhiễu dừng hạn chế. [IEEE Signal Processing Letters](https://doi.org/10.1109/97.736233).
5. ITU-T **G.729 Annex B** — VAD dựa đặc trưng năng lượng/zero-crossing (họ hàng WebRTC), nêu rõ giả định nền: [itu.int/rec/T-REC-G.729](https://www.itu.int/rec/T-REC-G.729).

**Runtime & phần cứng**
6. *ONNX Runtime* — chạy Silero ONNX trên CPU, cấu hình `intra_op_num_threads` để **ghim 1 luồng** (R1): [onnxruntime.ai/docs/performance/tune-performance/threading.html](https://onnxruntime.ai/docs/performance/tune-performance/threading.html).
7. Linux `proc(5)` — trường **`VmRSS`** đo RAM thường trú không cần thư viện ngoài: [man7.org/linux/man-pages/man5/proc.5.html](https://man7.org/linux/man-pages/man5/proc.5.html).
8. *Ring buffer / circular buffer* — cấu trúc dữ liệu bộ đệm vòng (vì sao RAM cố định): [en.wikipedia.org/wiki/Circular_buffer](https://en.wikipedia.org/wiki/Circular_buffer).
9. Raspberry Pi 5 / BCM2712 (4× Cortex-A76, NEON, RAM 4/8 GB — ngân sách CPU & RAM): [raspberrypi.com/documentation/.../processors](https://www.raspberrypi.com/documentation/computers/processors.html).

**Mô hình hạ nguồn (bối cảnh R2)**
10. *SenseVoiceSmall* (ASR đa ngôn ngữ đề chỉ định — tầng "đắt" mà VAD bảo vệ): [github.com/FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice).

---
*Scripts: [benchmark_vad_cpu.py](benchmark_vad_cpu.py) · [benchmark_vad_accuracy.py](benchmark_vad_accuracy.py) · [benchmark_ringbuffer.py](benchmark_ringbuffer.py) — Số thô: [results_vad_cpu.json](results_vad_cpu.json) · [results_vad_accuracy.json](results_vad_accuracy.json) · [results_ringbuffer.json](results_ringbuffer.json) · Module nền cho Khối 2 & Phần 3: [ring_buffer.py](ring_buffer.py) · Tiện ích đo: [vad_common.py](vad_common.py)*
