# Khối 2 — Kiến trúc Đa luồng (Producer–Consumer)

> Đề bài: [debai2.md](../../de_bai/debai2.md) · Phần cứng đích: Raspberry Pi 5 (BCM2712, 4× Cortex-A76 ARM64, không GPU)
>
> *Đây là Khối 2 phần Nhiệm vụ Thiết kế của **Bài kiểm tra AI Edge số 2** (trợ lý always-on trên xe điện). Khối này **dùng lại nguyên xi** mã nền Khối 1 (Silero VAD + RingBuffer + VadGate) làm Thread 1, và là bản hiện thực trực tiếp cho **Phần 3 (Pseudo-code Producer-Consumer)** + cung cấp số thật cho **Phần 4 Câu 3 (Backpressure)**.*

## 1. Nhiệm vụ

**Tách biệt hoàn toàn việc THU ÂM và việc NHẬN DIỆN** thành hai luồng độc lập:

```
Thread 1 (Thu âm + VAD)  ──►  Thread-safe Queue  ──►  Thread 2 (Inference ASR)
   rẻ, chạy 24/7,                  hàng đợi an toàn        đắt (hàng trăm ms/câu),
   KHÔNG bao giờ bị chặn            giữa hai luồng          CHỈ thức dậy khi có đoạn nói
```

Ràng buộc cốt lõi của đề: **Thread 2 chỉ bị đánh thức (wake up) khi Queue nhận được chunk âm thanh có chứa tiếng người từ Thread 1** — tức consumer phải **ngủ** (không tốn CPU) suốt thời gian im lặng, chỉ tỉnh dậy đúng lúc có việc.

## 2. Ràng buộc — đọc kĩ trước khi giải

| # | Ràng buộc (trích đề) | Ý nghĩa kỹ thuật |
|---|---|---|
| **D1** | Tách biệt **hoàn toàn** thu âm khỏi nhận diện | ASR mất hàng trăm ms/câu. Nếu chạy **chung luồng** với thu âm, trong lúc ASR bận, mic **không được đọc** → đệm driver tràn → **rơi frame** → cụt câu kế tiếp. Hai việc phải ở **hai luồng**. |
| **D2** | Queue **thread-safe** | Hai luồng đọc/ghi chung một hàng đợi → phải có khoá. Dùng `queue.Queue` của Python (đã khoá sẵn + hỗ trợ block/notify). |
| **D3** | Thread 2 **chỉ thức khi có tiếng người** | Consumer **không được busy-poll** (quay vòng đốt CPU). Phải **block** trên `queue.get()` → ngủ trong kernel, hệ điều hành đánh thức khi có item. Giữ CPU chờ ~0%. |
| **R1** | Khi **chờ**: Audio + VAD **≤ 40% CPU** | Luồng producer chạy 24/7. (Khối 1 đã chốt; ở đây đo lại trong ngữ cảnh đa luồng.) |
| **R2** | Khi **thực thi**: ASR + TTS **≤ 70% CPU** | Tổng tải lúc consumer chạy ASR (cộng producer nền) phải ≤ 70% của **4 nhân** Pi 5 (≈ 2.8 nhân). |
| **C3** | (Phần 4 Câu 3) Producer đẩy nhanh hơn consumer → Queue **không được tràn**, hệ **không treo** | Câu quá dài / nhiễu trigger liên tục. Cần cơ chế **backpressure / drop-frame**. Queue **vô tận** = OOM (vi phạm R3 của Khối 1). |

> **Nhận định cốt lõi (rút ra sau khi đo):** Giá trị của kiến trúc đa luồng **KHÔNG** phải để "chạy nhanh hơn" (ASR vẫn mất từng ấy CPU), mà để **tách độ trễ của ASR ra khỏi nhịp thời-gian-thực của mic** — nhờ đó **không rơi một frame nào** dù ASR bận, và **consumer ngủ 0% CPU** khi im lặng. Đây là điều một thiết kế đơn luồng **không thể** đạt (đo được: đơn luồng **mất 2432 ms audio** trong cùng kịch bản).

---

## 3. Hiểu rõ thuật ngữ (giải nghĩa trước khi giải)

| Thuật ngữ | Nghĩa ngắn gọn | Vì sao quan trọng ở bài này |
|---|---|---|
| **Producer–Consumer** | Mẫu thiết kế: một luồng *sinh* dữ liệu, một luồng *tiêu thụ*, nối nhau qua hàng đợi. | Đúng mô hình đề yêu cầu: producer = thu âm+VAD, consumer = ASR. |
| **Thread-safe Queue** | Hàng đợi có khoá nội bộ → nhiều luồng dùng chung an toàn. `queue.Queue` còn **block + notify**. | Vừa là kênh truyền dữ liệu, vừa là **cơ chế đánh thức** consumer (D2, D3). |
| **Blocking `get()` vs busy-poll** | `get()` block = luồng **ngủ trong kernel** tới khi có item. Busy-poll = vòng `while` liên tục hỏi "có chưa?". | Block → CPU ~0% khi chờ (đúng D3). Busy-poll → đốt **100% một nhân** vô ích. |
| **Overrun (input overflow)** | Mic/driver sinh frame theo nhịp; nếu app **không đọc kịp**, đệm đầy → frame **bị mất**. | Đây là hậu quả của D1 nếu để ASR chặn luồng thu. Đo bằng **số frame rơi**. |
| **Latency end-to-end** | Từ lúc **nói xong câu** (VAD chốt đoạn) đến lúc **có chữ** (ASR xong). | Trải nghiệm người dùng. Gồm: chờ-trong-queue + thời gian ASR. |
| **Backpressure** | Khi consumer chậm hơn producer, "đẩy áp lực ngược" về nguồn để nó **chậm lại** (hoặc bỏ bớt). | C3: chống tràn queue khi nói dài / nhiễu liên tục. |
| **Drop-frame / drop-old** | Khi queue đầy, **bỏ bớt** đoạn (cũ nhất) thay vì giữ tất cả. | Giữ RAM phẳng + luôn xử lý audio **mới nhất** (quan trọng cho real-time). |
| **Staleness (độ cũ)** | Một đoạn nằm trong queue bao lâu trước khi được xử lý. | Đo "phản hồi trễ bao lâu". Queue vô tận → staleness phình theo thời gian. |
| **GIL (Global Interpreter Lock)** | Khoá khiến tại một thời điểm chỉ **một** luồng Python chạy bytecode. | Ảnh hưởng cách chọn luồng: I/O & native code (ASR CTranslate2) **nhả GIL**, nên đa luồng vẫn lợi. |
| **`thread_time` / `process_time`** | CPU-time của **một luồng** / của **cả tiến trình**. | Đo CPU đúng: consumer chờ (thread_time≈0); ASR native-threads phải đo bằng process_time. |

> **Lưu ý GIL (quan trọng để khỏi hiểu lầm):** CPython có GIL nên hai luồng Python **thuần** không chạy song song thật. Nhưng kiến trúc này **vẫn đúng và vẫn lợi** vì: (a) producer phần lớn thời gian **block** chờ mic (nhả GIL); (b) VAD (onnxruntime) và ASR (**CTranslate2**) là **native code nhả GIL** khi tính → chạy song song thật trên nhiều nhân; (c) cái ta cần ở đây **không** phải "2× thông lượng" mà là **tách độ trễ ASR khỏi nhịp mic** — việc này GIL không cản. (Nếu sau này cần song song CPU-thuần thật sự, đổi `threading` → `multiprocessing`; xem mục 6.4.)

---

## 4. ✅ CHỐT HẠ

> **(1) Hai luồng** `threading.Thread`: Producer (mic→Silero VAD→VadGate) và Consumer (ASR), nối bằng **`queue.Queue(maxsize=N)`** — consumer **block** trên `get()` để ngủ 0% CPU khi im lặng.
> **(2) Đánh thức theo sự kiện:** VadGate (Khối 1) chốt xong một đoạn nói → `queue.put()` → consumer tỉnh dậy. Tuyệt đối **không busy-poll**.
> **(3) Backpressure = Queue CÓ BIÊN + chính sách `drop_old`** (bỏ đoạn cũ nhất khi đầy). Không dùng queue vô tận (OOM), không dùng `block` (vì sẽ đẩy nghẽn ngược về mic → rơi frame).
> **(4) Giới hạn ASR ≤ 2 luồng** để tổng tải lúc active ở mức ~59% của 4 nhân (lọt R2).

| Quyết định | Bằng chứng đo được (máy x86) | Ràng buộc |
|---|---|---|
| **2 luồng** thay vì 1 luồng (ASR inline) | Đơn luồng **rơi 76 frame = 2432 ms audio**, 2/6 câu bị cụt 1.15–1.28 s; **2 luồng rơi 0** — mục 5.A | **D1** |
| Consumer **block `get()`**, không busy-poll | Block = **0.058%** một nhân khi chờ; busy-poll = **99.8%** — mục 5.B | **D3** |
| Producer (Audio+VAD) đa luồng vẫn **lọt 40%** | **3.07%/nhân** (x86) → Pi ×8 ≈ **24.5%** | **R1** |
| **ASR ≤ 2 luồng** | 2 luồng = **59%** của 4 nhân (3 luồng chạm 68%) | **R2** |
| Queue **có biên + drop_old** | Vô tận: **+39.8 MB/5 s** & trễ **3.75 s**; drop_old: **+1.6 MB** & trễ **40 ms** — mục 5.D | **C3** |

---

## 5. Kết quả thực đo

> Máy đo: **x86_64 AMD Ryzen 7 5700U** (8 nhân/16 luồng), Python `threading`, ASR = **faster-whisper tiny INT8 (CTranslate2)** làm "tải nhận diện" đại diện cho SenseVoiceSmall (xem mục 7 — Lưu ý đọc số). Nguồn audio: ghép **câu VIVOS tiếng Việt** 16kHz mono + khoảng lặng + (tuỳ chọn) nhiễu cabin của Khối 1. Mic real-time = luồng nền đẩy frame theo **đồng hồ thật** vào đệm driver giới hạn (đếm overrun).
> Scripts: [benchmark_decoupling.py](benchmark_decoupling.py) · [benchmark_wakeup_cpu.py](benchmark_wakeup_cpu.py) · [benchmark_backpressure.py](benchmark_backpressure.py). Số thô: [results_decoupling.json](results_decoupling.json) · [results_wakeup_cpu.json](results_wakeup_cpu.json) · [results_backpressure.json](results_backpressure.json). Lõi kiến trúc: [pipeline.py](pipeline.py) · nguồn audio: [audio_source.py](audio_source.py) · ASR: [asr_worker.py](asr_worker.py).

### 5.A — ⭐ TÁCH BIỆT thu/nhận: đơn-luồng RƠI FRAME, hai-luồng KHÔNG (thí nghiệm QUYẾT ĐỊNH · D1)

Cùng một kịch bản: **6 câu nói**, gap 0.3 s, tổng **25.1 s**, đệm driver mic = **8 frame (256 ms)**.

| Thiết kế | Frame tạo | Frame đọc được | **Frame RƠI** | **Audio MẤT** | Đệm đỉnh |
|---|---:|---:|---:|---:|---:|
| **Đơn luồng** (ASR inline) | 785 | 709 | **76** | **2432 ms** | 8 (tràn) |
| **Producer–Consumer** (2 luồng) ✅ | 785 | **785** | **0** | **0 ms** | 1 |

**Cụt onset/giữa câu — ms tiếng nói thật bị mất (chiếu frame rơi lên nhãn câu):**

| Câu | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Đơn luồng | 0 | 0 | **1280 ms** | 0 | 0 | **1152 ms** |
| Producer–Consumer | 0 | 0 | **0** | 0 | 0 | **0** |

**Đọc kết quả:**
1. **Đơn luồng đánh mất 2432 ms audio** chỉ trong 25 s: trong lúc ASR câu trước chạy (hàng trăm ms), vòng lặp **ngừng đọc mic** → đệm 256 ms tràn → frame bị đè. Hậu quả cụ thể: **câu 2 mất 1.28 s, câu 5 mất 1.15 s** phần đầu/giữa → ASR nghe **cụt, sai**. Thậm chí số đoạn cắt được cũng lệch (đơn luồng chỉ ra 3 đoạn, hai luồng ra 4 — vì audio mất làm vỡ phân đoạn của VadGate).
2. **Producer–Consumer rơi 0 frame, đệm đỉnh chỉ 1**: producer **chưa bao giờ ngừng đọc mic** vì việc đắt (ASR) đã sang luồng khác. Đây chính là điều D1 đòi hỏi.
3. **Đây là lý do kiến trúc đa luồng tồn tại** — không phải để nhanh hơn, mà để **mic không bao giờ bị ASR làm nghẽn**.

### 5.B — Đánh thức theo sự kiện: block vs busy-poll (D3) · chờ 3 s, best-of-3

| Cách consumer chờ | **CPU (% của 1 nhân)** | Hành vi |
|---|---:|---|
| **`queue.get()` block** ✅ | **0.058 %** | Ngủ trong kernel; OS đánh thức khi có `put()`. |
| Busy-poll (`get_nowait` vòng lặp) | **99.8 %** | Quay vòng vô ích, đốt trọn 1 nhân dù **không có việc**. |

**Đọc kết quả:** chênh lệch **~1720×**. Một trợ lý always-on im lặng phần lớn thời gian; nếu consumer busy-poll, nó **một mình đã ngốn 1 nhân (25% của Pi 5) khi chẳng làm gì** → vỡ ngân sách + nóng máy + hao pin. `queue.get()` block đưa CPU chờ của consumer về **~0** — đúng yêu cầu "chỉ thức khi có tiếng người".

### 5.C — Ngân sách CPU R1 (chờ) & R2 (thực thi)

**R1 — Producer (Audio+VAD) khi chờ (trần 40%):**

| Đo trên x86 (1 nhân) | Quy đổi Pi 5 (×8 thận trọng) | Trần | Kết luận |
|---:|---:|---:|---|
| **3.07 %** | **≈ 24.5 %** | 40 % | **LỌT** ✅ |

**R2 — Active Inference: ASR ăn mấy nhân (trần 70% của 4 nhân = 2.8 nhân):**

| ASR | RTF | Nhân ASR bão hoà | + VAD nền | Tổng | **% của 4 nhân** | Trần 70% |
|---|---:|---:|---:|---:|---:|---|
| 1 luồng | 0.312 | 1.41 | 0.03 | 1.44 | **36.1 %** | LỌT ✅ |
| **2 luồng** ✅ | 0.245 | 2.33 | 0.03 | 2.36 | **59.0 %** | LỌT ✅ |
| 3 luồng | 0.245 | 2.70 | 0.03 | 2.73 | **68.3 %** | sát trần ⚠ |

**Latency end-to-end (Producer–Consumer, kịch bản 5.A):** các câu xong sau **1042–1516 ms** kể từ lúc nói xong (gồm thời gian ASR). Trong đó **một câu chờ trong queue 364 ms** vì consumer đang bận câu trước — đúng vai trò "đệm" của queue: **producer vẫn thu không rơi frame**, consumer xử lý tuần tự, không câu nào bị bỏ.

**Đọc kết quả:**
1. RTF **0.245–0.312 < 1** → ASR chạy **nhanh hơn thời gian thực**, không tích luỹ trễ.
2. **Chốt ASR = 2 luồng:** lọt R2 với biên (59%), còn dư nhân cho TTS xen vào. 3 luồng chạm 68% (sát trần), 4 luồng sẽ vỡ. Đây là **núm vặn** quan trọng để giữ R2 trên Pi.
3. Producer + consumer **cộng lại** lúc active ≈ 59% < 70% → cả hệ lọt R2.

### 5.D — Backpressure: Queue có biên vs vô tận (C3) · producer nhanh 4× consumer, 5 s

| Chính sách | Tạo | Xử lý | Drop | Queue đỉnh | **RAM tăng** | Độ cũ p50 | p95 | **max** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Vô tận** (maxsize=0) | 1002 | 248 | 0 | **754** | **+39.8 MB** | 1884 ms | 3570 ms | **3753 ms** |
| **Có biên + drop_old** ✅ | 1002 | 248 | 746 | 8 | **+1.6 MB** | 37 ms | 40 ms | **40 ms** |
| Có biên + block | 256 | 247 | 0 | 8 | +0.0 MB | 182 ms | 183 ms | 184 ms |

**Đọc kết quả:**
1. **Queue vô tận = thảm hoạ:** chỉ trong 5 s đã ùn **754 đoạn**, RAM **+39.8 MB** (và **tăng tuyến tính mãi** → OOM, đúng R3 Khối 1 cảnh báo) và độ trễ phình tới **3.75 s** (xử lý audio cũ mèm). Người dùng nói xong **4 giây mới phản hồi**, càng lúc càng tệ.
2. **drop_old (chốt):** RAM **phẳng (+1.6 MB)**, độ trễ luôn **~40 ms** vì luôn xử lý đoạn **mới nhất**. Tác dụng phụ: 746 đoạn **cũ** bị bỏ — chấp nhận được vì với trợ lý xe, **lệnh mới nhất** mới đáng giá; audio cũ đã lỗi thời.
3. **block** giữ RAM phẳng & không drop, nhưng **ghìm producer về tốc độ consumer** (chỉ tạo 256 thay vì 1002) → trong thực tế nghĩa là **mic không được đọc kịp → rơi frame** (quay lại đúng lỗi 5.A). Vì vậy với always-on, **drop ở tầng queue tốt hơn block ở tầng mic**.

---

## 6. Giải thích sâu (phần "dạy cách xử lý")

### 6.1 Vì sao tách luồng — gốc rễ của vấn đề "real-time vs đắt tiền"

Mic là **nguồn thời-gian-thực cứng**: cứ 32 ms phải có người lấy frame ra, nếu không driver tràn và **mất dữ liệu vĩnh viễn** (overrun). ASR là **tải đắt, thời gian thay đổi** (0.5–1.5 s/câu). Ghép chung một luồng nghĩa là **bắt một việc nhịp-cứng chờ một việc nhịp-không-đều** → cứ mỗi lần ASR chạy là mic "mù" vài trăm ms. Số 5.A (2432 ms mất) là hệ quả định lượng. Đa luồng cắt sợi dây phụ thuộc đó: producer giữ đúng nhịp 32 ms, ASR "lề mề" bao lâu cũng được ở luồng kia, **queue làm đệm hấp thụ chênh lệch**.

### 6.2 Queue làm hai việc cùng lúc: kênh dữ liệu + đồng bộ hoá

`queue.Queue` không chỉ là "ống dẫn". Nó còn là **cơ chế đánh thức**: `get()` rỗng → luồng **ngủ** (chờ trên `threading.Condition` nội bộ, hệ điều hành không cấp CPU); `put()` → kernel **đánh thức** đúng luồng đang chờ. Nhờ vậy consumer đạt đúng yêu cầu D3 ("chỉ thức khi có tiếng người") mà **không cần một dòng code "kiểm tra xem có việc chưa"** — đó là việc của OS, và nó miễn phí (5.B: 0.058%). Đây là lý do **không bao giờ** nên busy-poll trong hệ always-on chạy pin.

### 6.3 VadGate (Khối 1) chính là "Producer logic"

Mảnh nối Khối 1 → Khối 2 nằm ở callback `on_segment` của `VadGate`: khi máy trạng thái (SILENCE→SPEECH→hangover) chốt xong một đoạn nói, nó gọi `on_segment(pcm)` — ở Khối 2 ta cắm thẳng vào đó một `queue.put()`. Vì VadGate đã lọc nhiễu (Silero 0% false-trigger ở Khối 1) nên **chỉ đoạn có tiếng người thật mới vào queue** → consumer chỉ thức đúng lúc → giữ R2. Tức **chất lượng VAD ở Khối 1 quyết định tần suất đánh thức ở Khối 2**.

### 6.4 GIL: vì sao `threading` vẫn đúng ở đây (và khi nào phải đổi)

Có thể hỏi: "CPython có GIL, hai luồng đâu chạy song song thật, tách luồng để làm gì?". Trả lời: mục tiêu **không** phải tăng thông lượng CPU mà là **tách độ trễ**. Producer phần lớn **block chờ mic** (nhả GIL → consumer chạy). Khi VAD/ASR tính, chúng ở **native code (onnxruntime, CTranslate2) nhả GIL** → chạy song song thật trên nhiều nhân (5.C đo ASR ăn 2.33 nhân — bằng chứng nó vượt khỏi GIL). Cái GIL **không** cho phép là chạy song song hai đoạn **Python thuần** nặng — và ta không có nhu cầu đó. *Nếu* sau này tầng ASR là Python thuần nặng, hoặc cần cô lập lỗi/đo CPU sạch, thì nâng cấp `threading` → `multiprocessing` (đổi `queue.Queue` → `multiprocessing.Queue`, trả giá copy dữ liệu giữa tiến trình). Với SenseVoiceSmall/CTranslate2 (native), `threading` là đủ và rẻ nhất.

### 6.5 Ba lựa chọn backpressure và vì sao chọn drop_old

```
Producer (có thể bùng nổ: nói dài / nhiễu trigger)  ─►  Queue(maxsize=N)  ─►  Consumer (ASR, chậm hơn)
```
- **Vô tận:** không bao giờ chặn producer, nhưng backlog → **RAM ∞ → OOM** + độ trễ ∞ (5.D: 3.75 s và tăng). **Loại.**
- **block:** đầy thì producer dừng. RAM phẳng nhưng **đẩy nghẽn ngược lên mic** → overrun (lỗi 5.A). Với always-on, **không được để mic mù**. **Loại** (trừ khi nguồn có thể chậm lại an toàn — mic thì không).
- **drop_old (chọn):** đầy thì bỏ đoạn **cũ nhất**. RAM phẳng (5.D: +1.6 MB), luôn xử lý audio **mới nhất** (độ trễ ~40 ms). Tác dụng phụ lên UX: nếu người dùng nói lan man quá tải, **đoạn giữa có thể bị bỏ**, nhưng **lệnh gần nhất luôn được nghe** — đúng kỳ vọng của một trợ lý điều khiển bằng giọng (ưu tiên *lệnh hiện tại*, không phải *toàn bộ lịch sử*).

> Bổ sung thực tế (nên kết hợp ở tầng VAD): **VAD timeout / max-utterance** — VadGate đã có `max_frames` (chốt cứng độ dài đoạn) để câu nói dài bất tận vẫn được cắt thành đoạn có hạn, tránh một đoạn khổng lồ làm nghẽn. drop_old (queue) + max_frames (VAD) là hai lớp phòng thủ bổ trợ nhau cho C3.

---

## 7. Lưu ý đọc số (giữ tính trung thực như Bài 1)

- **Máy đo là x86_64 (Ryzen), KHÔNG phải Pi 5 (Cortex-A76).** Cái **chuyển được** là **bản chất kiến trúc & thứ hạng**, không phải số tuyệt đối:
  - *Tách luồng (5.A), đánh thức block (5.B), backpressure (5.D)* là **tính chất kiến trúc/HĐH** — **không phụ thuộc CPU** → kết luận giữ nguyên trên Pi (frame vẫn rơi ở đơn luồng, block vẫn 0%, queue vô tận vẫn OOM).
  - *CPU tuyệt đối (5.C)* mới phụ thuộc phần cứng: đã quy đổi R1 thận trọng ×8 (24.5% < 40%). R2 phụ thuộc **số luồng ASR ta cấu hình** (chốt ≤ 2) — đây là núm vặn, không phải hằng số phần cứng.
- **ASR dùng faster-whisper tiny INT8 thay cho SenseVoiceSmall** (đề chỉ định) vì SenseVoiceSmall cần `funasr`+`torch` chưa cài. Điều này **không đổi kết luận Khối 2** vì Khối 2 kiểm tra **tính chất kiến trúc** (độc lập model), và về chi phí SenseVoiceSmall là encoder **non-autoregressive** thường **nhẹ/ngang** Whisper-tiny giải mã tuần tự → dùng Whisper-tiny là ước lượng tải **công bằng, hơi thiên về nặng** (kết luận an toàn). Khi triển khai thật, thay `asr_worker.ASR` bằng wrapper SenseVoiceSmall, đo lại 5.C.
- **Mic là mô phỏng real-time, không phải card âm thanh thật.** Nhưng cơ chế **overrun khi không đọc kịp** là **đúng y nguyên** hành vi ALSA/PortAudio (`input overflow`); con số "256 ms đệm" chọn nhỏ để hiện tượng lộ rõ — đệm thật lớn hơn sẽ **trì hoãn** chứ không **xoá bỏ** lỗi đơn-luồng (ASR đủ dài vẫn tràn).
- **Latency 1.0–1.5 s** gồm phần lớn là **thời gian ASR** trên x86; trên Pi sẽ lớn hơn (RTF cao hơn) nhưng cấu trúc chờ-trong-queue không đổi. Đây là độ trễ *sau khi nói xong*, không phải độ trễ thu âm.
- **`thread_time` của consumer không bắt được CPU của CTranslate2** (nó ở native threads riêng) → CPU ASR phải đo bằng `process_time` (toàn tiến trình), đã làm ở 5.C. Đừng đọc nhầm `cpu_consumer_s` (chỉ phần Python) thành "ASR rẻ".

---

## 8. Tài liệu tham khảo

**Mẫu Producer–Consumer & hàng đợi**
1. Python `queue` — hàng đợi **thread-safe**, ngữ nghĩa block/`put`/`get`/`maxsize`: [docs.python.org/3/library/queue.html](https://docs.python.org/3/library/queue.html).
2. Python `threading` — `Thread`, `Condition`, mô hình luồng: [docs.python.org/3/library/threading.html](https://docs.python.org/3/library/threading.html).
3. Mẫu **Producer–Consumer** (lý thuyết đồng bộ hoá, bounded buffer): [en.wikipedia.org/wiki/Producer–consumer_problem](https://en.wikipedia.org/wiki/Producer%E2%80%93consumer_problem).

**GIL & khi nào dùng process**
4. *What Is the Python Global Interpreter Lock (GIL)?* — vì sao I/O & C-extension nhả GIL, khi nào nên `multiprocessing`: [realpython.com/python-gil](https://realpython.com/python-gil/).
5. Python `multiprocessing` (đường nâng cấp nếu cần song song CPU-thuần): [docs.python.org/3/library/multiprocessing.html](https://docs.python.org/3/library/multiprocessing.html).

**Audio real-time & overrun**
6. ALSA *underrun/overrun* (xrun) — cơ chế mất dữ liệu khi không đọc/ghi kịp: [alsa-project.org/wiki/XRUN_Debug](https://www.alsa-project.org/wiki/XRUN_Debug).
7. *python-sounddevice* — callback mic, `CallbackFlags.input_overflow` (overrun trong thực tế): [python-sounddevice.readthedocs.io](https://python-sounddevice.readthedocs.io/).

**Backpressure**
8. *Backpressure explained* (Reactive Streams) — chiến lược drop/buffer/block khi consumer chậm: [medium.com/@jayphelps/backpressure-explained](https://medium.com/@jayphelps/backpressure-explained-the-flow-of-data-through-software-2350b3e77ce7).

**Đo CPU không cần thư viện ngoài**
9. Python `time` — `thread_time()` (CLOCK_THREAD_CPUTIME_ID) & `process_time()`: [docs.python.org/3/library/time.html](https://docs.python.org/3/library/time.html).

**Mô hình & phần cứng (bối cảnh)**
10. *SenseVoiceSmall* (ASR đề chỉ định, encoder non-autoregressive): [github.com/FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice) · *faster-whisper / CTranslate2* (ASR đại diện đã dùng, native nhả GIL): [github.com/SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper).
11. Raspberry Pi 5 / BCM2712 (4× Cortex-A76 — ngân sách 4 nhân cho R1/R2): [raspberrypi.com/documentation/.../processors](https://www.raspberrypi.com/documentation/computers/processors.html).

---
*Lõi kiến trúc: [pipeline.py](pipeline.py) (`AlwaysOnPipeline` + `SingleThreadPipeline` đối chứng) · Nguồn audio real-time: [audio_source.py](audio_source.py) · ASR: [asr_worker.py](asr_worker.py) — Scripts đo: [benchmark_decoupling.py](benchmark_decoupling.py) · [benchmark_wakeup_cpu.py](benchmark_wakeup_cpu.py) · [benchmark_backpressure.py](benchmark_backpressure.py) — Số thô: [results_decoupling.json](results_decoupling.json) · [results_wakeup_cpu.json](results_wakeup_cpu.json) · [results_backpressure.json](results_backpressure.json) — Mã nền Khối 1: [../khoi_1/ring_buffer.py](../khoi_1/ring_buffer.py)*
