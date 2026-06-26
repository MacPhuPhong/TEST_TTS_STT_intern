"""Khối 1 — RING BUFFER cố định + VAD GATE (state machine).

Hai mảnh lõi của "tầng tiền xử lý" đề yêu cầu:

  • RingBuffer — vùng nhớ VÒNG, kích thước CỐ ĐỊNH (vd 3 giây). Mic chảy vào liên tục;
    khi đầy thì GHI ĐÈ mẫu cũ nhất. Nhờ vậy RAM phẳng MÃI MÃI -> không bao giờ tràn,
    đúng ràng buộc "không dùng mảng/list vô tận gây tràn RAM sau vài giờ".

  • VadGate — máy trạng thái dùng VAD để cắt RA TỪNG ĐOẠN có tiếng người:
    SILENCE → (đủ frame speech) → SPEECH → (đủ frame im, hangover) → emit segment.
    Có PRE-ROLL: lấy thêm một ít audio TRƯỚC mốc phát hiện (đọc ngược từ ring buffer)
    để không cắt cụt âm đầu. Đây chính là cầu nối sang Khối 2 (đẩy segment vào Queue).

Thiết kế này được Benchmark C chứng minh KHÔNG rò rỉ, và là mã nền cho Phần 3 (Coding).

Tài liệu tham khảo (citation đầy đủ ở tien_xu_ly_vad_va_ring_buffer.md mục 8):
    Ring Buffer (circular buffer): mẫu thiết kế kinh điển — en.wikipedia.org/wiki/Circular_buffer
    Pre-roll / hangover VAD: kỹ thuật tiêu chuẩn trong xử lý tiếng nói — xem Silero VAD examples
    [Ref 1] Silero VAD v5: github.com/snakers4/silero-vad
"""
from __future__ import annotations

from collections import deque

import numpy as np


class RingBuffer:
    """Bộ đệm vòng 1 chiều, dung lượng cố định `capacity` mẫu (float32 mặc định).

    Bất biến (invariant): bộ nhớ cấp phát ĐÚNG 1 LẦN (`np.empty(capacity)`); mọi thao
    tác `write` chỉ COPY tại chỗ + dịch con trỏ. KHÔNG cấp phát thêm theo thời gian
    -> RSS phẳng vĩnh viễn (xem Benchmark C).
    """

    def __init__(self, capacity_samples: int, dtype=np.float32):
        self.capacity = int(capacity_samples)
        self._buf   = np.zeros(self.capacity, dtype=dtype)  # cấp phát DUY NHẤT 1 lần → RAM phẳng
        self._head   = 0   # vị trí ghi tiếp theo (con trỏ vòng)
        self._filled = 0   # số mẫu hợp lệ đang chứa (<= capacity)

    def write(self, chunk: np.ndarray) -> None:
        """Ghi `chunk` vào buffer (O(len(chunk)), KHÔNG cấp phát thêm). Đầy thì đè mẫu cũ.
        Mẫu thiết kế circular buffer: en.wikipedia.org/wiki/Circular_buffer
        """
        n = chunk.shape[0]
        if n >= self.capacity:
            # chunk dài hơn cả buffer -> chỉ giữ phần đuôi vừa đủ
            self._buf[:] = chunk[-self.capacity:]
            self._head = 0
            self._filled = self.capacity
            return
        end = self._head + n
        if end <= self.capacity:
            self._buf[self._head:end] = chunk
        else:                                   # vòng qua mép -> tách 2 đoạn
            first = self.capacity - self._head
            self._buf[self._head:] = chunk[:first]
            self._buf[: n - first] = chunk[first:]
        self._head = end % self.capacity
        self._filled = min(self._filled + n, self.capacity)

    def get_last(self, n: int) -> np.ndarray:
        """Trả về BẢN SAO `n` mẫu gần nhất theo đúng thứ tự thời gian."""
        n = min(n, self._filled)
        start = (self._head - n) % self.capacity
        if start + n <= self.capacity:
            return self._buf[start:start + n].copy()
        first = self.capacity - start
        return np.concatenate([self._buf[start:], self._buf[: n - first]])

    def __len__(self) -> int:
        return self._filled


class VadGate:
    """Máy trạng thái biến chuỗi cờ VAD thành CÁC ĐOẠN tiếng nói (có pre-roll + hangover).

    Tham số (theo frame; 1 frame Silero = 32 ms):
      • start_frames : cần liên tiếp bao nhiêu frame 'speech' mới CHỐT là bắt đầu nói
                       (lọc nhiễu xung ngắn, vd 1 tiếng "tách").
      • end_frames   : cần liên tiếp bao nhiêu frame 'im' mới CHỐT là hết câu (hangover)
                       -> không cắt giữa câu khi người nói ngừng lấy hơi.
      • preroll_frames: lấy thêm bao nhiêu frame TRƯỚC mốc bắt đầu (chống cụt âm đầu).
    Khi một đoạn kết thúc, gọi callback `on_segment(pcm)` — chỗ này ở Khối 2 sẽ là
    `queue.put_nowait(pcm)` để đánh thức Thread ASR.
    """

    def __init__(self, frame_samples: int, start_frames: int = 3,
                 end_frames: int = 12, preroll_frames: int = 8, max_frames: int = 300):
        self.frame_samples = frame_samples
        self.start_frames = start_frames
        self.end_frames = end_frames
        self.max_frames = max_frames                 # chốt cứng độ dài (chống "nói mãi")
        # pre-roll lưu trong 1 ring buffer nhỏ riêng -> luôn có sẵn audio quá khứ
        self._preroll = RingBuffer(preroll_frames * frame_samples)
        self._reset()

    def _reset(self):
        self._in_speech = False
        self._run_speech = 0
        self._run_silence = 0
        self._seg: list[np.ndarray] = []

    def push(self, frame: np.ndarray, is_speech: bool, on_segment) -> None:
        """Nạp 1 frame + cờ VAD. Khi gom đủ 1 đoạn nói -> gọi on_segment(pcm).

        on_segment ở Khối 2 sẽ là queue.put_nowait(pcm) — đánh thức Thread ASR.
        [Ref 1] Kỹ thuật pre-roll + hangover: github.com/snakers4/silero-vad examples
        """
        self._preroll.write(frame)
        if not self._in_speech:
            if is_speech:
                self._run_speech += 1
                if self._run_speech >= self.start_frames:
                    # BẮT ĐẦU: lấy pre-roll từ ring buffer nhỏ → có audio trước mốc phát hiện
                    # (chống cụt âm đầu câu — kỹ thuật pre-roll tiêu chuẩn)
                    self._in_speech = True
                    self._seg = [self._preroll.get_last(
                        (self.start_frames + 8) * self.frame_samples)]
                    self._run_silence = 0
            else:
                self._run_speech = 0
        else:
            self._seg.append(frame)
            if is_speech:
                self._run_silence = 0
            else:
                self._run_silence += 1           # đếm frame im (hangover)
            seg_len = sum(s.shape[0] for s in self._seg) // self.frame_samples
            if self._run_silence >= self.end_frames or seg_len >= self.max_frames:
                on_segment(np.concatenate(self._seg))  # phát ra đoạn nói → Khối 2
                self._reset()
