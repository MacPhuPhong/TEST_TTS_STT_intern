# Phần 4 — Câu hỏi giải trình (Bài kiểm tra AI Edge số 2)

> Đề bài: [debai2.md](../de_bai/debai2.md). Mỗi câu trả lời dựa trên **số thực đo** ở các Khối thiết kế, có trỏ link tới script & kết quả thô.

---

## Câu 1 — Xử lý đa ngôn ngữ (Code-switching)

> *Đọc trộn Anh–Việt trên TTS nhỏ: nghiêng về Text-normalization (Regex/Rules, vd "BMS"→"bi em ét") hay can thiệp Lexicon/Tokenizer? Phân tích ưu nhược điểm về tốc độ xử lý CPU.*

**Chọn: Text-normalization bằng luật/từ-điển-nhỏ, đặt TRƯỚC phonemizer.** (Lời giải đầy đủ + thực nghiệm ở [Khối 3](../part_2_design_task/khoi_3/toi_uu_code_switching_tts.md).)

**Lý do gốc rễ (đo được).** Tôi đã chẩn đoán *vì sao* TTS Việt nhỏ đọc hỏng tiếng Anh, và phát hiện chẩn đoán "thiếu âm vị" là SAI:
- Mô hình (Piper/VITS, đại diện cho Valtec/VieNeu < 100M) **có sẵn id cho cả IPA tiếng Anh** → **OOV = 0%**.
- Vấn đề thật là **OOD (out-of-distribution)**: âm `/ɹ/`, `/θ/`, `/æ/`, `/ʌ/`… **xuất hiện 0 lần** trong tiếng Việt → mô hình *có id nhưng chưa tập phát âm* → ngọng. Đo trên 20 câu cảnh báo thật: pipeline RAW có **5.04%** âm vị OOD; sau text-norm còn **0.27%** (sạch hơn ~19×). [results_phoneme_coverage.json](../part_2_design_task/khoi_3/results_phoneme_coverage.json)

⇒ Vì acoustic model **chưa học** âm Anh, "đọc đúng IPA Anh" (việc mà can thiệp lexicon hướng tới) là **vô ích** — nó vẫn OOD. Cách đúng là **Việt-hoá cách đọc ngay ở văn bản** để mọi âm vị rơi vào vùng mô hình biết đọc.

**Phân tích tốc độ CPU (trọng tâm câu hỏi).**

| Phương án | Chi phí CPU / câu | Kích thước thêm | Ghi chú |
|---|---:|---:|---|
| **Text-norm (chọn)** ✅ | **66.8 µs** (=**0.022%** thời gian TTS, 1/4567) | **+2.9 KB** (139 mục) | Regex + tra bảng O(1); chạy đồng bộ ngay trước TTS, không thành nút thắt |
| Can thiệp Lexicon/Tokenizer | Tra G2P tiếng Anh mỗi token (lớn hơn nhiều) | +164 KB–3.6 MB (espeak en / CMUdict) | Vẫn OOD nếu không retrain acoustic → vẫn méo; phình model (vi phạm R2) |

Số đo: [results_norm_cpu.json](../part_2_design_task/khoi_3/results_norm_cpu.json) · [results_dict_size.json](../part_2_design_task/khoi_3/results_dict_size.json).

**Ưu / nhược của Text-normalization (Regex/Rules):**
- **Ưu:** (1) CPU ≈ 0 (66.8µs); (2) **không phình model** — bảng luật 2.9KB nhỏ hơn CMUdict **~1244×**; (3) sửa/thêm thuật ngữ chỉ cần 1 dòng, **không retrain**; (4) tự chủ phát âm "kiểu Việt" mà người dùng nội địa nghe quen; (5) kiêm luôn chuẩn-hoá số/đơn-vị ("24V"→"hai mươi tư vôn") mà lexicon mô hình không lo.
- **Nhược:** (1) phát âm Anh là **xấp xỉ**, không chuẩn bản ngữ; (2) phụ thuộc độ phủ từ điển — token Anh lạ phải **đánh vần dự phòng** (trên 20 câu chỉ 4 token rơi vào nhánh này); (3) cần heuristic phân biệt Việt/Anh — tôi dùng **quy tắc cấu âm tiếng Việt** (phonotactics), không cần từ điển Việt.

**Cách triển khai 4 lớp luật** (cụ thể→tổng quát): ① số+đơn vị → ② viết tắt IN HOA đánh vần ("BMS"→"bi em ét") → ③ từ điển thuật ngữ Anh→phiên âm Việt → ④ fallback đánh vần. Mã: [text_norm.py](../part_2_design_task/khoi_3/text_norm.py).

> **Khi nào tôi sẽ chọn can thiệp Lexicon thay vào đó:** nếu chạy trên server (không ràng buộc 100M), cần phát âm Anh chuẩn bản ngữ, và **có dữ liệu song ngữ để retrain** acoustic model thoát OOD. Trên Pi 5 với model nhỏ, điều kiện đó không thỏa → text-norm là tối ưu đúng.

---

## Câu 2 — Kiểm soát Ngữ điệu (Prosody Control)

> *Cảnh báo khẩn cấp cần nói nhanh & cao giọng hơn. Điều khiển Pitch/Speed của Valtec/VieNeu **theo thời gian thực mà không tăng thời gian suy luận** như thế nào?*

**Nguyên tắc:** prosody phải là **tham số đầu vào / hậu xử lý O(n)**, KHÔNG phải một lần suy luận thứ hai. Ba tầng, đi từ rẻ-nhất:

**(1) Tốc độ (Speed) — qua tham số NATIVE của mô hình, MIỄN PHÍ.**
Các TTS họ VITS (Valtec/VieNeu/Piper) nhận **`length_scale`** — hệ số thời lượng, là **vô hướng đầu vào**. Đổi nó là đổi tốc độ ngay trong **đúng một** lần forward. Đo thật (cùng câu, đổi length_scale):

| `length_scale` | Ngữ cảnh | Thời lượng audio | Thời gian suy luận |
|---:|---|---:|---:|
| **0.8** | khẩn cấp / nhanh | 2.90 s | 404.8 ms |
| 1.0 | bình thường | 3.20 s | 361.1 ms |
| 1.25 | chậm / nhấn | 3.36 s | 411.9 ms |

→ Thời lượng đổi theo length_scale; thời gian suy luận **không phát sinh thêm pass nào** (dao động 361–412ms là nhiễu + số mẫu). [results_synthesis.json](../part_2_design_task/khoi_3/results_synthesis.json)

**(2) Cao độ (Pitch) — hai đường, đều không cần inference lại:**
- **Ưu tiên — nếu model có điều kiện pitch tường minh** (FastPitch / một số cấu hình VieNeu có pitch predictor): **nhân/cộng contour pitch** ở đầu vào trước decoder → cao giọng mà vẫn 1 lần suy luận. Miễn phí như length_scale.
- **Tổng quát — nếu model KHÔNG hở pitch** (Piper/VITS thuần): **hậu xử lý DSP** trên waveform (pitch-shift bằng phase-vocoder / WSOLA, hoặc resample). Đây là phép O(n) trên mẫu audio, **không đụng mô hình**. Đo thật một pitch/speed-shift bằng numpy trên clip 3.12s: **0.606 ms** = **0.2%** thời gian một lần inference (1/502) → coi như miễn phí, và **chạy được trên luồng phát audio (streaming)**.

**(3) Năng lượng/biểu cảm:** `noise_scale`/`noise_w` (đầu vào VITS) tăng nhấn nhá — cũng miễn phí.

**Kết luận:** "nhanh + cao giọng" cho cảnh báo khẩn = **length_scale 0.8** (native, 0 chi phí) **+** pitch (contour native nếu có, hoặc DSP 0.6ms). Tổng phụ phí ≈ **0% thời gian suy luận** → đạt yêu cầu "real-time không tăng inference". Tránh tuyệt đối cách sai: tổng hợp lại nhiều lần để dò pitch (nhân đôi/ba inference).

---

## Câu 3 — Quản lý Hàng đợi & Backpressure

> *Người nói quá dài / môi trường ồn khiến VAD trigger liên tục → Thread 1 đẩy Queue nhanh hơn Thread 2 xử lý. Thiết kế Drop frame / VAD Timeout / Backpressure ra sao để Queue không tràn & hệ không treo? Tác dụng phụ lên UX?*

**Chọn: hàng đợi CÓ CHẶN + chính sách `drop_old` (giữ lệnh MỚI NHẤT), kèm VAD timeout cắt câu.** (Thực nghiệm ở [Khối 2](../part_2_design_task/khoi_2/kien_truc_da_luong.md).)

**So sánh 3 chính sách — đo thật** (producer 200 fps, consumer 50 fps, ép quá tải 5s): [results_backpressure.json](../part_2_design_task/khoi_2/results_backpressure.json)

| Chính sách | Queue tối đa | RAM tăng | Trễ (staleness) p50 / max | Hệ quả |
|---|---:|---:|---:|---|
| **Hàng đợi vô tận** (maxsize=0) | 754 | **+39.8 MB / 5s** | **1884 / 3753 ms** | → OOM nhiều giờ; trả lời lệnh **cũ mèm** |
| **`drop_old`** (maxsize=8) ✅ | 8 | **+1.6 MB** | **37 / 40 ms** | RAM phẳng; luôn xử lý audio **mới nhất** |
| `block` (chặn producer) | 8 | +0.0 MB | 182 / 184 ms | RAM phẳng nhưng **producer bị ghìm → mic rơi frame** |

**Thiết kế chốt:**
1. **Bounded queue** `queue.Queue(maxsize=N)` — chặn tràn RAM tận gốc (nối tiếp tinh thần Ring Buffer cố định ở [Khối 1](../part_2_design_task/khoi_1/tien_xu_ly_vad_va_ring_buffer.md)).
2. **`drop_old`**: khi đầy, **bỏ chunk CŨ nhất**, nạp chunk mới (không bao giờ block producer → mic không rơi frame). Trợ lý lái xe cần phản hồi **lệnh vừa nói**, không phải lệnh 3s trước → drop_old đúng UX.
3. **VAD timeout / max-utterance**: nếu VAD mở liên tục quá ngưỡng (vd > 10–15s, hoặc do ồn), **cưỡng bức cắt câu** đẩy sang ASR + reset gate → tránh "một câu vô tận" làm nghẽn.
4. **Hangover + ngưỡng** (Khối 1) lọc bớt trigger ồn ngay từ cổng để giảm áp lực lên queue.

**Tác dụng phụ lên UX (nêu trung thực):**
- `drop_old` có thể **bỏ một phần đầu** câu nói rất dài → mất ngữ cảnh đầu. Giảm thiểu bằng pre-roll + maxsize đủ để chứa trọn một cụm lệnh thông thường.
- VAD timeout cắt giữa câu dài → ASR có thể nhận **2 mảnh**; bù bằng ghép kết quả ở tầng ngôn ngữ.
- Khi quá tải kéo dài, người dùng cảm nhận trợ lý "ưu tiên cái mới, lướt cái cũ" — chấp nhận được cho lệnh thoại điều khiển xe (tính thời sự > tính đầy đủ).

---

*Khối tham chiếu: [Khối 1 — VAD & Ring Buffer](../part_2_design_task/khoi_1/tien_xu_ly_vad_va_ring_buffer.md) · [Khối 2 — Đa luồng Producer–Consumer](../part_2_design_task/khoi_2/kien_truc_da_luong.md) · [Khối 3 — Code-switching TTS](../part_2_design_task/khoi_3/toi_uu_code_switching_tts.md). Pseudo-code: [part_3_coding/code.py](../part_3_coding/code.py).*
