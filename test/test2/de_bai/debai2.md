# BÀI KIỂM TRA NĂNG LỰC AI EDGE - SỐ 2

**Chủ đề:** Tối ưu hóa tài nguyên Always-on và Tái tạo giọng đọc tự nhiên, đa ngôn ngữ (Code-switching).

**Mục tiêu:** Đánh giá khả năng thiết kế luồng xử lý bất đồng bộ, quản lý bộ đệm và xử lý bài toán phát âm đa ngôn ngữ (Anh - Việt) trong giới hạn phần cứng nhúng khắt khe.

---

## 1. BỐI CẢNH DỰ ÁN & YÊU CẦU KỸ THUẬT (SPECIFICATIONS)

Bạn đang đảm nhiệm việc phát triển hệ thống trợ lý ảo giám sát tích hợp trên bảng điều khiển xe điện thông minh. Hệ thống yêu cầu microphone luôn mở (Always-on) để nhận lệnh rảnh tay khi người dùng đang lái xe, đồng thời có khả năng đọc các cảnh báo kỹ thuật trộn lẫn tiếng Anh và tiếng Việt.

**Phần cứng đích:** Raspberry Pi 5 (SoC Broadcom BCM2712, 4 nhân Cortex-A76, RAM 4GB/8GB, HĐH Linux ARM64).

**Mô hình chỉ định:**
- VAD: Silero VAD (hoặc WebRTC VAD).
- ASR: SenseVoiceSmall.
- TTS: Valtec-TTS (zero-shot cloning ~74.8M parameters) hoặc VieNeu-TTS v2-Turbo.

**Ràng buộc tài nguyên (CPU Constraints):**
- Khi ở chế độ chờ (Background Listening): Luồng Audio + VAD không được chiếm quá **40%** tổng tài nguyên CPU để nhường xung nhịp cho các tiến trình điều khiển motor và hiển thị dashboard.
- Khi đang thực thi (Active Inference ASR + TTS): Không vượt quá **70%** CPU.

---

## 2. NHIỆM VỤ THIẾT KẾ (DESIGN TASKS)

**Khối 1: Tầng tiền xử lý VAD (Voice Activity Detection) và Quản lý bộ đệm vòng (Ring Buffer)**

- **Nhiệm vụ:** Thiết kế module thu âm liên tục từ micro. Tích hợp mô hình VAD siêu nhẹ để lọc bỏ tiếng ồn môi trường (tiếng gió, tiếng còi xe, tiếng động cơ).
- **Ràng buộc:** Dữ liệu âm thanh thô phải được quản lý bằng cơ chế Ring Buffer có kích thước cố định (ví dụ: buffer lưu trữ tối đa 3 giây âm thanh gần nhất). Tuyệt đối không dùng mảng (array/list) dài vô tận gây tràn RAM (Memory Leak) sau vài giờ hoạt động.

**Khối 2: Kiến trúc Đa luồng (Producer-Consumer)**

- **Nhiệm vụ:** Tách biệt hoàn toàn việc thu âm và việc nhận diện.
- **Ràng buộc:** Xây dựng mô hình: Thread 1 (Thu âm + VAD) → Thread-safe Queue → Thread 2 (Inference ASR). Thread 2 chỉ bị đánh thức (wake up) khi Queue nhận được chunk âm thanh có chứa tiếng người từ Thread 1.

**Khối 3: Tối ưu Code-switching TTS (Đa ngôn ngữ trong cùng một câu)**

- **Nhiệm vụ:** Hệ thống TTS phải đọc mượt mà và đúng ngữ điệu các câu thoại chứa thuật ngữ kỹ thuật. Ví dụ: *"Hệ thống đang kiểm tra BMS, phát hiện lỗi Overcurrent trên đường nguồn 24V"* hoặc *"Mã lỗi CAN bus communication timeout."*
- **Ràng buộc:** Với dung lượng mô hình TTS nhỏ (dưới 100M parameters), không được nhúng toàn bộ từ điển tiếng Anh khổng lồ vào làm phình to model. Ứng viên phải đưa ra giải pháp xử lý linh hoạt tại tầng phân tách âm vị (Phonemizer) hoặc Text-normalization.

---

## 3. THỬ THÁCH CODING & CẤU TRÚC (PSEUDO-CODE)

Hãy viết phác thảo mã giả (Pseudo-code) bằng C++ hoặc Python để thiết kế luồng Producer-Consumer cho Khối 1 và Khối 2.

**Yêu cầu trong code phải thể hiện rõ:**
- Cách khởi tạo vòng lặp thu âm và đưa dữ liệu qua VAD.
- Cách đẩy dữ liệu vào Queue một cách an toàn (Thread-safe) khi VAD trả kết quả `True`.
- Cách Thread 2 (ASR) lấy dữ liệu từ Queue ra để xử lý mà không bị "block" cứng toàn bộ hệ thống.

```python
# Ứng viên trình bày cấu trúc class/hàm quản lý Queue và Thread tại đây
# Ví dụ:
import threading
import queue

class AlwaysOnPipeline:
    def __init__(self):
        self.audio_queue = queue.Queue(maxsize=100)
        # Khởi tạo mô hình, VAD, v.v.

    def producer_audio_vad_thread(self):
        # ... Xử lý thu âm và VAD ...

    def consumer_asr_thread(self):
        # ... Lấy dữ liệu và chạy Inference ...
```

---

## 4. CÂU HỎI GIẢI TRÌNH (DOCUMENTATION)

Ứng viên trình bày ngắn gọn lý do chọn giải pháp kiến trúc của mình:

**Câu 1 - Xử lý đa ngôn ngữ (Code-switching):**
Bạn sẽ giải quyết bài toán đọc trộn lẫn tiếng Anh và tiếng Việt trên một mô hình TTS nhỏ như thế nào? Bạn nghiêng về phương án xử lý Text-normalization bằng Regex/Rules ở tầng phần mềm (ví dụ: chuyển đổi tự động "BMS" thành "bi em ét") hay can thiệp thẳng vào bộ Lexicon/Tokenizer của mô hình? Hãy phân tích ưu nhược điểm về tốc độ xử lý CPU của cách bạn chọn.

**Câu 2 - Kiểm soát Ngữ điệu (Prosody Control):**
Trong trường hợp trợ lý ảo cần đưa ra câu nói cảnh báo khẩn cấp (cần nói nhanh và cao giọng hơn bình thường), làm thế nào để điều khiển các thông số ngữ điệu (Pitch, Speed) của các mô hình Valtec-TTS hoặc VieNeu-TTS theo thời gian thực mà không làm tăng thời gian suy luận (Inference time)?

**Câu 3 - Quản lý Hàng đợi & Backpressure:**
Nếu người dùng nói một câu quá dài không ngắt quãng (hoặc môi trường quá ồn khiến VAD liên tục bị trigger mở), Thread 1 sẽ đẩy dữ liệu vào Queue nhanh hơn tốc độ phân tích của Thread 2. Bạn thiết kế cơ chế "Drop frame", "VAD Timeout", hay "Backpressure" như thế nào để Queue không bị tràn và hệ thống không bị treo? Tác dụng phụ của cơ chế bảo vệ đó lên trải nghiệm người dùng là gì?
