# Khối 3 — Quản lý Bộ nhớ (Memory Management)

> Đề bài: [debai1.md](../../de_bai/debai1.md) · Phần cứng đích: Raspberry Pi 5 (4× Cortex-A76 ARMv8.2, không GPU)
>
> *Đây là Khối 3 — khối cuối phần Nhiệm vụ Thiết kế. Tiếp nối [Khối 1](../khoi_1/README.md) (chọn lượng tử **Q8_0/INT8**) và [Khối 2](../khoi_2/README.md) (backend NEON, `num_threads=3`). Thiết kế ở khối này được hiện thực hóa thành mã ở [part_3_coding](../../part_3_coding/code.py) và bảo vệ ở **Câu 3** trong [part_4_documentation](../../part_4_documentation/README.md).*

## 1. Nhiệm vụ

Thiết kế **cấu trúc khởi tạo mô hình** cho trợ lý giọng nói. Trong ứng dụng push-to-talk, nếu **đọc model từ thẻ MicroSD/SSD mỗi lần bấm nút** thì mỗi lần phải chịu **độ trễ khởi động (cold-start)** rất lớn.

**Ràng buộc:**
- Model ASR **và** TTS chỉ được **nạp vào RAM ĐÚNG 1 LẦN** lúc khởi động chương trình (**warm-up**).
- Các lần bấm nút sau **chỉ truyền dữ liệu qua lại trong RAM**, không nạp lại model.
- KPI của đề: **RAM không được tăng dần theo thời gian (No Memory Leak)**.

---

## 2. Hiểu rõ thuật ngữ (giải nghĩa trước khi giải)

| Thuật ngữ | Nghĩa ngắn gọn | Vì sao quan trọng ở bài này |
|---|---|---|
| **Cold-start** | Độ trễ lần chạy "lạnh": phải **đọc file model từ ổ đĩa → giải tuần tự → cấp phát RAM** trước khi suy luận. | Đây chính là chi phí đề cảnh báo nếu nạp model mỗi lần bấm nút. |
| **Warm-start / Warm-up** | Model đã nằm sẵn trong RAM (nạp 1 lần lúc khởi động) → lần bấm nút chỉ còn việc suy luận. | Là thiết kế đề **bắt buộc**. |
| **RSS (Resident Set Size)** | Lượng **RAM vật lý** tiến trình đang thực sự giữ (đọc ở `/proc/<pid>/status: VmRSS`). | Thước đo để phát hiện rò rỉ bộ nhớ (KPI #2). |
| **Memory leak (rò rỉ)** | RAM **tăng dần không hoàn lại** sau mỗi vòng lặp (quên giải phóng buffer, giữ tham chiếu thừa…). | KPI cấm hiện tượng này — robot chạy nhiều giờ sẽ OOM nếu rò rỉ. |
| **`mmap`** | Ánh xạ file model vào không gian địa chỉ; trang nhớ chỉ **nạp vật lý khi bị chạm tới** (lazy). | Lý do RSS sau khi nạp model tăng từ từ, và vì sao nên "chạm" model 1 lần (warm-up). |
| **tmpfs** | Hệ tập tin nằm **trong RAM** (`/dev/shm`, thường cả `/run`, `/tmp`). Ghi vào đây **không chạm thẻ nhớ**. | Cốt lõi của Câu 3: ghi file tạm mà vẫn nhanh và **không mòn thẻ**. |
| **PCM (raw audio)** | Mảng mẫu âm thanh thô (vd `int16`/`float32` @16kHz), chưa đóng gói WAV. | Đề Phần 3 cấm ghi `temp.wav`; phải đẩy thẳng PCM trong RAM vào ASR. |
| **Wear (mòn thẻ)** | Bộ nhớ NAND (MicroSD/SSD) có **số lần ghi hữu hạn**; ghi liên tục làm hỏng thẻ. | Vì sao tránh ghi file tạm xuống thẻ trên robot. |
| **RTF** (Real-Time Factor) | thời_gian_xử_lý ÷ thời_lượng_audio; KPI cả luồng < 0.3. | Cold-start ăn thẳng vào ngân sách RTF này. |

---

## 3. ✅ CHỐT HẠ

> **(1) Kiến trúc: một tiến trình sống lâu (long-lived service).** Nạp **cả ASR và TTS đúng 1 lần** trong hàm khởi tạo (`__init__`), kèm **1 lần "chạy nháp" (warm-up inference)** để cấp phát sẵn buffer nội bộ. Sau đó vào **vòng lặp sự kiện** xử lý push-to-talk; model **thường trú trong RAM**.
>
> **(2) Truyền âm thanh bằng PCM trong RAM** (mảng `numpy`/`bytes`) thẳng từ micro → ASR → TTS → loa. **Không ghi `temp.wav` xuống ổ.** Nếu *bắt buộc* phải ghi file cho process khác → ghi vào **tmpfs (`/dev/shm`)**, tuyệt đối không ghi xuống thẻ nhớ (Câu 3).

| Quyết định | Bằng chứng đo được (máy x86, model tiny INT8) |
|---|---|
| Nạp 1 lần thay vì mỗi lần bấm | Cold-start **chậm 1.86×/lần bấm** (1475 ms vs 792 ms); riêng phần nạp model = **595 ms** lãng phí mỗi lần — mục 4.A |
| Thiết kế load-once không rò rỉ RAM | RSS **phẳng**: trôi **−0.38 MB sau 120 lần bấm**, độ dốc ≈ **−2.3 MB/1000 lần** (≈ 0) — mục 4.C |
| Truyền PCM trong RAM, tránh ghi thẻ | in-RAM nhanh **~1000×** so với ghi đĩa; nếu phải ghi file thì tmpfs nhanh **~12×** so với ổ đĩa — mục 4.D |

---

## 4. Kết quả thực đo (model `tiny` INT8 · faster-whisper/CTranslate2 · `cpu_threads=4`)

> Vì sao dùng faster-whisper/CTranslate2 ở khối này: nó cho **API tách bạch rõ "nạp model" và "suy luận"** nên đo cold-start sạch nhất; đây cũng chính là đường chạy **CPU INT8** đã chọn ở Khối 1. Script: [benchmark_memory.py](benchmark_memory.py). Số thô: [results_memory.json](results_memory.json).

### 4.A — ⭐ COLD-START vs WARM-START (yêu cầu lõi của đề) · best-of-3, 10 "lần bấm nút"

Mô phỏng đúng 2 cách thiết kế:
- **WARM** = nạp model **1 lần**, mỗi lần bấm chỉ `transcribe()`.
- **COLD** = mỗi lần bấm **nạp lại model từ đĩa** (`WhisperModel(...)`) rồi mới `transcribe()` (đúng cái đề cảnh báo).

| Chỉ số | WARM (load-once) | COLD (load mỗi lần) |
|---|---:|---:|
| Thời gian **nạp model** / lần | **0 ms** (đã nạp sẵn) | **~646 ms** |
| Thời gian **suy luận** / lần | 792 ms | ~829 ms |
| **Tổng/lần bấm** | **792 ms** | **1475 ms** |
| **RTF** (audio TB ~5.7s) | **0.139** ✅ | **0.258** ⚠ |
| So sánh | mốc | **chậm 1.86×** |

> *Đo nạp model **cô lập** (best-of-3, không kèm suy luận) = **595 ms** — đây là hình phạt cold-start tối thiểu mà thiết kế WARM xóa bỏ hoàn toàn.*

**Đọc kết quả:**
1. **Cold-start lãng phí ~0.6 s mỗi lần bấm** chỉ để đọc lại model đã có sẵn — vô nghĩa với một trợ lý thường trực.
2. KPI của đề là **RTF < 0.3 cho CẢ luồng ASR + TTS**. Bản WARM dùng hết 0.139 cho ASR → **còn dư địa cho TTS**. Bản COLD đã ngốn **0.258 chỉ riêng ASR** → gần như **không còn chỗ cho TTS → vỡ KPI**. Trên Pi 5 (đọc thẻ chậm hơn, tính chậm hơn) khoảng cách này **giãn rộng nữa**.

### 4.B — Hiệu ứng WARM-UP (lần suy luận đầu vs các lần sau)

| | Thời gian |
|---|---:|
| Lần suy luận **đầu tiên** (ngay sau nạp) | 747 ms |
| Suy luận **các lần sau** (ổn định, TB) | 792 ms |

> **Trung thực:** trên **máy x86 này, lần đầu KHÔNG chậm hơn các lần sau** — chênh lệch nằm trong nhiễu (file model đã ở page-cache, CTranslate2 cấp phát thread-pool gần như tức thì). **Nhưng** đề vẫn đáng làm 1 lần *chạy nháp* lúc khởi động vì: lần bấm THẬT đầu tiên sau khi bật máy gặp **page-cache lạnh** (trang model chưa nạp vật lý do `mmap` lười) + **cấp phát buffer/arena lần đầu** → trễ hơn. Warm-up **dời** chi phí đó về lúc khởi động (người dùng không bấm nút), thay vì để rơi vào lần tương tác đầu tiên. Đây là **bảo hiểm độ trễ**, không phải tăng tốc trung bình.

### 4.C — ⭐ KIỂM TRA RÒ RỈ BỘ NHỚ (KPI #2) · 120 lần bấm liên tục, model warm

Lấy mẫu **VmRSS** sau **mỗi** lần bấm (đọc `/proc/self/status`, không cần psutil):

| Mốc | RSS |
|---|---:|
| Trước khi nạp model | 343.6 MB |
| Sau khi nạp model + warm-up | 344.4 MB |
| Trung bình **20 lần đầu** | 344.6 MB |
| Trung bình **20 lần cuối** | 344.2 MB |
| **Trôi (drift) sau 120 lần** | **−0.38 MB** |
| **Độ dốc** | **−0.0023 MB/lần ≈ −2.3 MB / 1000 lần** |
| Dao động (min–max) | 343.7 – 345.5 MB |

> Đường RSS **phẳng** (độ dốc âm nhẹ = nhiễu đo, **không** phải tăng) → **không rò rỉ bộ nhớ**, đạt KPI. Điều kiện then chốt để phẳng: (a) model nạp **1 lần** rồi giữ; (b) **duyệt hết** generator `segments` mỗi lần (giải phóng trạng thái decode); (c) không tích lũy tham chiếu giữa các lần bấm. *(Ghi chú: RSS tuyệt đối ~344 MB gồm cả Python + thư viện CTranslate2/numpy + buffer audio đã giải mã, KHÔNG chỉ riêng model; bản thân model tiny INT8 ~40 MB và được `mmap` nên nạp vào RSS lười — xem mục 5.3.)*

### 4.D — Truyền PCM: trong RAM vs tmpfs vs ổ đĩa (nền tảng cho Câu 3 & Phần 3)

Ghi+đọc 1 đoạn PCM **0.14 MB** (~5s mono 16kHz int16), 100 vòng:

| Cách truyền dữ liệu | Thời gian (ghi+đọc) | So với ổ đĩa |
|---|---:|---:|
| **Giữ thẳng trong RAM** (numpy/bytes, 0 syscall) | **0.0015 ms** (1.5 µs) | **~1000× nhanh hơn** |
| **tmpfs `/dev/shm`** (file nhưng nằm trong RAM) | **0.13 ms** | **~12× nhanh hơn** |
| Ổ đĩa SSD dự án (có `fsync`) | 1.54 ms | mốc |

> **Bậc thang rõ rệt:** không-ghi-file (in-RAM) ≫ tmpfs ≫ ổ đĩa. → (1) Tốt nhất là **không ghi file**, đẩy thẳng mảng PCM vào ASR/TTS (đúng yêu cầu Phần 3). (2) Nếu *buộc* phải có file cho process khác → **tmpfs** vừa nhanh vừa **không ghi 1 byte nào xuống thẻ nhớ → không gây mòn** (Câu 3). Trên Pi 5, ổ là **thẻ MicroSD** (ghi ngẫu nhiên chậm hơn SSD nhiều lần và có giới hạn số lần ghi) nên khoảng cách này **còn lớn hơn nhiều** và lý do "chống mòn thẻ" càng nặng ký.

---

## 5. Giải thích sâu (phần "dạy cách xử lý")

### 5.1 Cold-start gồm những gì, vì sao đắt?

Một lần "nạp model" không chỉ là đọc byte:
1. **Đọc file model từ ổ** (MicroSD/SSD) — chậm nhất, lại đụng I/O ngẫu nhiên.
2. **Giải tuần tự (parse) cấu trúc** trọng số → dựng các tensor trong bộ nhớ.
3. **Cấp phát RAM + sắp xếp layout** cho weight (và với INT8 còn chuẩn bị bảng/scale).
4. **Dựng thread-pool, KV-cache, buffer trung gian** của engine.

Cả 4 bước này **độc lập với nội dung câu nói** — làm lại mỗi lần bấm nút là lãng phí thuần túy. Đo được **595 ms/lần** trên x86; trên Pi 5 còn lâu hơn. Vì thế đề bắt **nạp 1 lần lúc warm-up** rồi tái dùng: thiết kế đúng là **một tiến trình sống lâu** giữ model thường trú, không phải gọi 1 script mới mỗi lần bấm.

### 5.2 Vì sao "nạp 1 lần" cũng là cách CHỐNG rò rỉ tốt nhất

Nghịch lý: cách thiết kế *sai* (nạp lại mỗi lần) không chỉ chậm mà còn **dễ rò rỉ hơn**:
- Mỗi lần `WhisperModel(...)` rồi bỏ đi đòi hỏi giải phóng **đúng và đủ** mọi buffer/handle ở tầng C++ (CTranslate2/ggml). Chỉ cần một tham chiếu Python còn sót (vd giữ lại danh sách `segments` chưa duyệt) là buffer **không được thu hồi** → RAM bò lên.
- Cấp phát/giải phóng khối lớn lặp đi lặp lại gây **phân mảnh allocator (arena)**: RSS có thể **không trả lại HĐH** dù đã `free`, nên nhìn như rò rỉ.

Thiết kế **load-once** loại bỏ gốc rễ: cấp phát **một lần**, sau đó mỗi lần bấm chỉ tái dùng vùng nhớ cũ. Số đo 4.C xác nhận: **RSS phẳng tuyệt đối qua 120 lần**. Quy tắc để giữ phẳng:
- **Duyệt hết** generator `segments` mỗi lần (faster-whisper chỉ chạy khi ta tiêu thụ) → trạng thái decode được dọn.
- **Không** append kết quả/đối tượng audio vào biến toàn cục giữa các lần.
- Dùng lại **một** đối tượng model + **một** buffer thu âm (ring buffer), không tạo mới mỗi lần.

### 5.3 `mmap` và ý nghĩa của "RSS nạp lười"

CTranslate2/ggml thường **`mmap`** file model: ánh xạ vào không gian địa chỉ nhưng **trang nhớ chỉ vào RAM vật lý khi bị chạm**. Hệ quả:
- Ngay sau khi "nạp", RSS **chưa** nhảy đủ kích thước model; nó tăng dần khi suy luận chạm tới từng phần weight.
- Đây là lý do thứ hai nên **warm-up bằng 1 lần chạy nháp**: ép chạm hết các trang weight + cấp phát buffer **trước khi** người dùng bấm nút thật, để lần bấm đầu tiên không gánh "page fault + cấp phát lần đầu".
- Lợi ích phụ của `mmap`: nếu lỡ chạy 2 tiến trình cùng model, các **trang model là read-only và được chia sẻ** giữa chúng → tiết kiệm RAM trên thiết bị 4–8 GB.

### 5.4 Đường đi của dữ liệu (không có `temp.wav`)

```
[Nút bấm]──▶ thu âm vào ring buffer (numpy int16/float32, trong RAM)
                          │  (nhả nút)
                          ▼
            ASR.transcribe(pcm_array)        ← truyền THẲNG mảng, KHÔNG ghi file
                          │  text
                          ▼
            TTS.synthesize(text) → pcm_out (numpy, trong RAM)
                          │
                          ▼
            phát ra loa (ALSA/sounddevice)   ← hoặc nếu buộc lưu file: /dev/shm (tmpfs)
```

Mọi khối **dùng lại cùng vùng RAM**; ổ đĩa chỉ bị chạm **một lần lúc khởi động** (đọc model), không bao giờ bị chạm trong vòng lặp tương tác. Cấu trúc mã cụ thể ở [part_3_coding/code.py](../../part_3_coding/code.py).

---

## 6. Lưu ý đọc số (giữ tính trung thực như Khối 1/2)

- **Máy đo là x86_64 (AMD Ryzen, SSD NVMe), KHÔNG phải Pi 5 (ARM, MicroSD).** Cái **chuyển được** sang Pi là **bản chất & thứ hạng**, không phải số tuyệt đối:
  - Cold-start **luôn** đắt hơn warm-start, và trên SD/ARM còn đắt hơn nữa → kết luận "nạp 1 lần" càng đúng.
  - tmpfs **luôn** nhanh hơn ổ lưu trữ thật; trên MicroSD khoảng cách giãn rộng và thêm lý do **chống mòn thẻ**.
- **Hiệu ứng warm-up (4.B) không hiện rõ trên x86** vì page-cache đã nóng và thread-pool dựng nhanh. Ta báo cáo trung thực: trên máy này lần đầu ~bằng các lần sau. Warm-up vẫn nên làm như **bảo hiểm** cho lần bấm đầu khi cache lạnh trên Pi — không tô vẽ thành "tăng tốc".
- **RSS tuyệt đối ~344 MB không phải kích thước model.** Nó gồm Python + CTranslate2 + numpy + audio đã giải mã. Điều **bền vững và đáng đọc** là **ĐỘ DỐC ≈ 0** (không rò rỉ), không phải con số tuyệt đối. Trên Pi, dùng whisper.cpp (C/C++, không Python) footprint sẽ nhỏ hơn nhiều, nhưng **tính phẳng** thì giữ nguyên.
- **Độ dốc âm nhẹ (−2.3 MB/1000 lần)** là **nhiễu đo** (page-cache co giãn, GC), không phải RAM giảm thật. Đọc là "**không tăng**".
- **Cold-start ở đây còn LẠC QUAN:** vì các lần đo trước đã làm nóng page-cache nên đọc model nhanh hơn lần khởi động nguội thật. Hình phạt cold-start thực tế (lần đầu sau khi bật nguồn) **lớn hơn** 595 ms.

---

## 7. Tài liệu tham khảo

**Runtime & cách nạp model**
1. *CTranslate2* — engine chạy Whisper INT8 trên CPU (API tách bạch load/infer, hỗ trợ `mmap`): [opennmt.net/CTranslate2](https://opennmt.net/CTranslate2/) · [github.com/OpenNMT/CTranslate2](https://github.com/OpenNMT/CTranslate2).
2. *faster-whisper* (SYSTRAN) — lớp Whisper trên CTranslate2 đã dùng để đo: [github.com/SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper).
3. *whisper.cpp* — đường triển khai C/C++ trên Pi (đã chọn ở Khối 2), nạp model `mmap`, footprint nhỏ: [github.com/ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp).

**Bộ nhớ / mmap / đo RSS**
4. Linux `proc(5)` — trường **`VmRSS`** trong `/proc/<pid>/status` (cách đo RAM thường trú không cần thư viện ngoài): [man7.org/linux/man-pages/man5/proc.5.html](https://man7.org/linux/man-pages/man5/proc.5.html).
5. `mmap(2)` — ánh xạ file vào bộ nhớ, **nạp trang lười** & **chia sẻ trang read-only** giữa tiến trình: [man7.org/linux/man-pages/man2/mmap.2.html](https://man7.org/linux/man-pages/man2/mmap.2.html).
6. glibc malloc / **arena & phân mảnh** (vì sao `free` không luôn trả RAM về HĐH): [sourceware.org/glibc/wiki/MallocInternals](https://sourceware.org/glibc/wiki/MallocInternals).

**tmpfs / I/O độ trễ thấp (Câu 3)**
7. Kernel docs — **tmpfs** (hệ tập tin trong RAM: `/dev/shm`, `/run`, thường `/tmp`): [docs.kernel.org/filesystems/tmpfs.html](https://docs.kernel.org/filesystems/tmpfs.html).
8. Linux **FHS** — vai trò `/dev/shm`, `/run`, `/tmp` (bộ nhớ tạm dùng chung): [refspecs.linuxfoundation.org/FHS_3.0](https://refspecs.linuxfoundation.org/FHS_3.0/fhs/index.html).
9. Raspberry Pi — **độ bền & tốc độ thẻ microSD** (vì sao tránh ghi nhiều, ưu tiên ghi vào RAM/tmpfs): [raspberrypi.com/documentation/.../sd-cards](https://www.raspberrypi.com/documentation/computers/configuration.html#sd-cards).

**Phần cứng đích**
10. Raspberry Pi 5 / BCM2712 (RAM 4/8 GB LPDDR4X — ngân sách bộ nhớ cho model thường trú): [raspberrypi.com/documentation/.../processors](https://www.raspberrypi.com/documentation/computers/processors.html).

---
*Script: [benchmark_memory.py](benchmark_memory.py) (cold/warm + warm-up + rò rỉ + tmpfs/disk) — Số liệu thô: [results_memory.json](results_memory.json) · Mã hiện thực thiết kế: [part_3_coding/code.py](../../part_3_coding/code.py)*
