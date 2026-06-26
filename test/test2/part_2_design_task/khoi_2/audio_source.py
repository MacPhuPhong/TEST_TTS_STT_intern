"""Khối 2 — NGUỒN ÂM THANH real-time để đo kiến trúc đa luồng một cách TRUNG THỰC.

Vì máy dev không có (và không nên phụ thuộc) micro thật, ta MÔ PHỎNG đúng *hành vi*
của một mic/driver thật:

  • `RealtimeDevice` = một luồng "phần cứng" chạy theo ĐỒNG HỒ THẬT (wall-clock), cứ mỗi
    32 ms lại đẩy 1 frame 512 mẫu vào một **bộ đệm driver có giới hạn** (deque maxlen).
    Nếu ứng dụng KHÔNG kịp lấy frame ra trước khi đệm đầy → frame cũ bị **rơi (overrun)** —
    đây CHÍNH là sự cố `ALSA overrun` / `input overflow` của mic thật khi luồng xử lý bị nghẽn.
    Số frame rơi được đếm chính xác → đó là thước đo "kiến trúc có tách biệt được thu âm
    khỏi nhận diện hay không" (Khối 2).

  • `build_timeline()` ghép các câu nói VIVOS xen kẽ khoảng lặng/nhiễu thành 1 KỊCH BẢN
    có nhãn (ground-truth) các đoạn nói — để kiểm tra producer có bắt đủ đoạn không, và
    để dựng tình huống "câu sau tới khi ASR câu trước còn đang chạy".

Chỉ dùng stdlib + numpy. Mọi pacing dựa trên `time.perf_counter()` (lịch tuyệt đối, chống trôi).
"""
from __future__ import annotations

import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KHOI_1 = HERE.parent / "khoi_1"
sys.path.insert(0, str(KHOI_1))  # dùng lại vad_common của Khối 1

from vad_common import SAMPLE_RATE, load_wav, make_noise, mix_snr  # noqa: E402

FRAME = 512                      # 1 frame Silero = 512 mẫu @16kHz = 32 ms
FRAME_SEC = FRAME / SAMPLE_RATE  # 0.032 s


# ---------------------------------------------------------------------------
# Dựng kịch bản audio có nhãn (ground-truth các đoạn nói)
# ---------------------------------------------------------------------------
@dataclass
class GtSegment:
    """Một đoạn nói thật trong kịch bản (đơn vị: mẫu)."""
    start: int
    end: int


@dataclass
class Timeline:
    pcm: np.ndarray                       # float32 [-1,1] @16kHz, đã ghép
    segments: list[GtSegment] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return len(self.pcm) / SAMPLE_RATE


def _silence(sec: float) -> np.ndarray:
    return np.zeros(int(sec * SAMPLE_RATE), dtype=np.float32)


def build_timeline(wav_paths: list[str], gap_sec: float = 0.30,
                   lead_sec: float = 0.6, tail_sec: float = 0.6,
                   noise_kind: str | None = None, snr_db: float = 10.0,
                   seed: int = 0) -> Timeline:
    """Ghép các câu VIVOS thành 1 dòng audio: [lead im] câu1 [gap] câu2 ... [tail im].

    `gap_sec` NHỎ (0.3s) là cố ý: câu kế tiếp ập tới khi ASR câu trước CÒN ĐANG chạy →
    đây là tình huống bóc trần thiết kế đơn-luồng (mất onset câu sau).
    Nếu `noise_kind` != None thì trộn nhiễu cabin (engine/wind/horn) ở SNR cho trước.
    """
    parts: list[np.ndarray] = [_silence(lead_sec)]
    segs: list[GtSegment] = []
    cursor = len(parts[0])
    for i, p in enumerate(wav_paths):
        sp = load_wav(p)
        segs.append(GtSegment(cursor, cursor + len(sp)))
        parts.append(sp)
        cursor += len(sp)
        if i != len(wav_paths) - 1:
            parts.append(_silence(gap_sec))
            cursor += int(gap_sec * SAMPLE_RATE)
    parts.append(_silence(tail_sec))
    pcm = np.concatenate(parts).astype(np.float32)
    if noise_kind:
        noise = make_noise(noise_kind, len(pcm) / SAMPLE_RATE, seed=seed)
        pcm = mix_snr(pcm, noise, snr_db)
    return Timeline(pcm=pcm, segments=segs)


# ---------------------------------------------------------------------------
# Mic real-time có bộ đệm driver giới hạn (đếm overrun)
# ---------------------------------------------------------------------------
class RealtimeDevice:
    """Mô phỏng mic: 1 luồng nền đẩy frame theo wall-clock; đệm driver có hạn → đếm overrun.

    Tham số:
      • buffer_frames: dung lượng đệm driver (frame). Mic thật thường vài chục–vài trăm ms.
        Để nhỏ (vd 8 frame = 256 ms) cho thấy rõ hiện tượng rơi khi luồng xử lý nghẽn.
      • speed: hệ số tua (1.0 = thời gian thực). Giữ 1.0 để pacing trung thực.

    API: `start()`, `read(timeout)` -> frame hoặc None (hết dữ liệu), `stop()`.
    Thống kê: `produced`, `consumed`, `dropped` (frame), `buffer_max` (đỉnh đệm).
    """

    def __init__(self, pcm: np.ndarray, buffer_frames: int = 8, speed: float = 1.0,
                 record_drops: bool = False):
        # cắt thành các frame 512 mẫu (bỏ đuôi lẻ)
        n = (len(pcm) // FRAME) * FRAME
        self._frames = pcm[:n].reshape(-1, FRAME).astype(np.float32)
        self._n = self._frames.shape[0]
        self._buf: deque[tuple[int, np.ndarray]] = deque(maxlen=buffer_frames)
        self._buffer_frames = buffer_frames
        self._period = FRAME_SEC / speed
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._thread: threading.Thread | None = None
        self._done = False
        # thống kê
        self.produced = 0
        self.consumed = 0
        self.dropped = 0
        self.buffer_max = 0
        self._record_drops = record_drops
        self.drop_idx: list[int] = []     # chỉ số (frame) bị rơi — để đo "cụt onset"

    def _run(self):
        start = time.perf_counter()
        for idx in range(self._n):
            target = start + idx * self._period
            now = time.perf_counter()
            if target > now:
                time.sleep(target - now)
            with self._cv:
                if len(self._buf) == self._buffer_frames:
                    # đệm đầy: frame CŨ NHẤT chưa kịp đọc sẽ bị đè → overrun
                    self.dropped += 1
                    if self._record_drops:
                        self.drop_idx.append(self._buf[0][0])   # chỉ số frame bị đè
                self._buf.append((idx, self._frames[idx]))  # deque maxlen tự đẩy cái cũ ra
                self.produced += 1
                self.buffer_max = max(self.buffer_max, len(self._buf))
                self._cv.notify()
        with self._cv:
            self._done = True
            self._cv.notify_all()

    def start(self):
        self._thread = threading.Thread(target=self._run, name="mic-device", daemon=True)
        self._thread.start()

    def read(self, timeout: float = 1.0):
        """Lấy 1 frame (block tối đa `timeout`). Trả None khi đã hết toàn bộ kịch bản."""
        with self._cv:
            while not self._buf:
                if self._done:
                    return None
                if not self._cv.wait(timeout):
                    if self._done and not self._buf:
                        return None
            _, frame = self._buf.popleft()
            self.consumed += 1
            return frame

    def stop(self):
        if self._thread:
            self._thread.join(timeout=2.0)

    @property
    def lost_at_end(self) -> int:
        """Frame còn kẹt trong đệm khi kết thúc (chưa kịp đọc) — không tính là rơi."""
        return len(self._buf)
