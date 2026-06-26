"""Khối 2 — KIẾN TRÚC ĐA LUỒNG (Producer-Consumer) cho trợ lý always-on.

Hiện thực ĐÚNG mô hình đề yêu cầu:

    Thread 1 (Producer: Thu âm + VAD) ──► Thread-safe Queue ──► Thread 2 (Consumer: ASR)
       rẻ, chạy 24/7, KHÔNG bao giờ                         chỉ THỨC DẬY khi Queue có
       block vì tầng đắt tiền                               đoạn chứa TIẾNG NGƯỜI

Hai bất biến cốt lõi (Khối 2 phải chứng minh bằng số):
  1. TÁCH BIỆT: ASR (đắt, có thể mất hàng trăm ms) KHÔNG được làm producer ngừng đọc mic
     → không rơi frame, không cụt câu sau. (đối chứng: `SingleThreadPipeline` chạy ASR inline.)
  2. ĐÁNH THỨC THEO SỰ KIỆN: consumer nằm chờ trên `queue.get()` (block) → ~0% CPU khi im
     lặng; chỉ bị đánh thức khi producer `put()` một đoạn nói. (đối chứng: busy-poll = 100%.)

Cộng thêm BACKPRESSURE (đề Phần 4 Câu 3): Queue CÓ BIÊN (maxsize). Khi producer đẩy nhanh
hơn consumer xử lý (câu quá dài / nhiễu trigger liên tục), áp dụng chính sách tránh tràn:
'block' | 'drop_new' | 'drop_old' — giữ RAM phẳng, hệ không treo.

Producer dùng lại nguyên xi mã nền Khối 1: SileroVAD + RingBuffer + VadGate.

Tài liệu tham khảo (citation đầy đủ ở kien_truc_da_luong.md mục 8):
    [Ref 1] Python queue.Queue (thread-safe, block/get/put/maxsize): docs.python.org/3/library/queue.html
    [Ref 2] Python threading.Thread: docs.python.org/3/library/threading.html
    [Ref 3] Mẫu Producer-Consumer (bounded buffer): en.wikipedia.org/wiki/Producer-consumer_problem
"""
from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from audio_source import FRAME, RealtimeDevice

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "khoi_1"))
from ring_buffer import VadGate  # noqa: E402
from vad_common import SileroVAD  # noqa: E402


@dataclass
class Segment:
    """Đơn vị đi qua Queue: PCM một đoạn nói + dấu thời gian để đo latency."""
    pcm: np.ndarray
    idx: int                 # số thứ tự đoạn (producer phát ra)
    t_emit: float            # lúc VadGate chốt xong đoạn (perf_counter)


@dataclass
class Result:
    idx: int
    text: str
    t_emit: float
    t_dequeue: float         # lúc consumer lấy ra khỏi queue
    t_done: float            # lúc ASR xong
    asr: dict = field(default_factory=dict)

    @property
    def queue_wait_ms(self) -> float:
        return (self.t_dequeue - self.t_emit) * 1e3

    @property
    def latency_ms(self) -> float:   # end-to-end: hết câu → có chữ
        return (self.t_done - self.t_emit) * 1e3


# ---------------------------------------------------------------------------
# KIẾN TRÚC ĐÚNG: Producer-Consumer 2 luồng + queue có biên
# ---------------------------------------------------------------------------
class AlwaysOnPipeline:
    def __init__(self, asr, maxsize: int = 16, vad_threshold: float = 0.5,
                 backpressure: str = "drop_old"):
        assert backpressure in ("block", "drop_new", "drop_old")
        self.asr = asr
        self.q: queue.Queue[Segment] = queue.Queue(maxsize=maxsize)  # hàng đợi CÓ BIÊN, thread-safe [Ref 1]
        self.vad  = SileroVAD(threshold=vad_threshold, intra_threads=1)
        self.gate = VadGate(frame_samples=FRAME)
        self.backpressure = backpressure    # chính sách khi queue đầy: block/drop_new/drop_old [Ref 3]
        # kết quả & thống kê
        self.results: list[Result] = []
        self.enqueued = 0
        self.dropped_backpressure = 0
        self.qsize_max = 0
        self.cpu_producer = 0.0
        self.cpu_consumer = 0.0
        self._seg_idx = 0
        self._stop = threading.Event()

    # ---- Producer: thu âm + VAD --------------------------------------------
    def producer_audio_vad_thread(self, device: RealtimeDevice):
        c0 = time.thread_time()
        self.vad.reset()

        def on_segment(pcm: np.ndarray):
            seg = Segment(pcm=pcm, idx=self._seg_idx, t_emit=time.perf_counter())
            self._seg_idx += 1
            self._enqueue(seg)

        while not self._stop.is_set():
            frame = device.read(timeout=0.5)
            if frame is None:
                break                                   # hết kịch bản
            is_speech = self.vad.is_speech(frame)       # Silero ~0.5ms/frame ≪ 32ms
            self.gate.push(frame, is_speech, on_segment)
        self.q.put(None)                                # "thuốc độc" báo consumer dừng
        self.cpu_producer = time.thread_time() - c0

    def _enqueue(self, seg: Segment):
        """Đẩy an toàn vào queue theo chính sách backpressure đã chọn."""
        if self.backpressure == "block":
            self.q.put(seg)                             # producer chờ tới khi có chỗ
        else:
            try:
                self.q.put_nowait(seg)
            except queue.Full:
                if self.backpressure == "drop_old":
                    try:
                        self.q.get_nowait()             # bỏ đoạn CŨ NHẤT (giữ mới)
                        self.dropped_backpressure += 1
                        self.q.put_nowait(seg)
                    except queue.Empty:
                        self.q.put_nowait(seg)
                else:                                   # drop_new
                    self.dropped_backpressure += 1
                    return
        self.enqueued += 1
        self.qsize_max = max(self.qsize_max, self.q.qsize())

    # ---- Consumer: ASR -----------------------------------------------------
    def consumer_asr_thread(self):
        c0 = time.thread_time()
        while True:
            seg = self.q.get()                          # BLOCK → ngủ trong kernel, ~0% CPU [Ref 1]
            if seg is None:                             # None = "thuốc độc" báo dừng [Ref 3]
                self.q.task_done()
                break
            t_deq = time.perf_counter()
            out = self.asr.transcribe(seg.pcm)
            self.results.append(Result(idx=seg.idx, text=out["text"], t_emit=seg.t_emit,
                                       t_dequeue=t_deq, t_done=time.perf_counter(), asr=out))
            self.q.task_done()
        self.cpu_consumer = time.thread_time() - c0

    # ---- Chạy trọn 1 kịch bản ---------------------------------------------
    def run(self, device: RealtimeDevice) -> dict:
        device.start()
        cons = threading.Thread(target=self.consumer_asr_thread, name="asr", daemon=True)   # [Ref 2]
        prod = threading.Thread(target=self.producer_audio_vad_thread, args=(device,),
                                name="audio+vad", daemon=True)                              # [Ref 2]
        t0 = time.perf_counter()
        cons.start(); prod.start()
        prod.join(); cons.join()
        device.stop()
        wall = time.perf_counter() - t0
        return {
            "wall_s": wall,
            "device": {"produced": device.produced, "consumed": device.consumed,
                       "dropped": device.dropped, "buffer_max": device.buffer_max},
            "segments_emitted": self._seg_idx,
            "segments_transcribed": len(self.results),
            "enqueued": self.enqueued,
            "dropped_backpressure": self.dropped_backpressure,
            "qsize_max": self.qsize_max,
            "cpu_producer_s": self.cpu_producer,
            "cpu_consumer_s": self.cpu_consumer,
            "latency_ms": [round(r.latency_ms, 1) for r in self.results],
            "queue_wait_ms": [round(r.queue_wait_ms, 1) for r in self.results],
        }


# ---------------------------------------------------------------------------
# ĐỐI CHỨNG: ĐƠN LUỒNG — ASR chạy INLINE, chặn luôn việc đọc mic
# ---------------------------------------------------------------------------
class SingleThreadPipeline:
    """Thiết kế 'ngây thơ': 1 vòng lặp vừa đọc mic + VAD, vừa chạy ASR ngay tại chỗ.

    Hậu quả: trong lúc ASR chạy (hàng trăm ms) vòng lặp KHÔNG đọc mic → đệm driver tràn →
    RƠI FRAME → onset câu kế tiếp bị cụt. Đây là cái Khối 2 ra đời để tránh.
    """

    def __init__(self, asr, vad_threshold: float = 0.5):
        self.asr = asr
        self.vad = SileroVAD(threshold=vad_threshold, intra_threads=1)
        self.gate = VadGate(frame_samples=FRAME)
        self.results: list[Result] = []
        self._seg_idx = 0
        self.cpu_total = 0.0

    def run(self, device: RealtimeDevice) -> dict:
        self.vad.reset()
        device.start()
        c0 = time.thread_time()
        t0 = time.perf_counter()
        pending: list[Segment] = []

        def on_segment(pcm: np.ndarray):
            pending.append(Segment(pcm=pcm, idx=self._seg_idx, t_emit=time.perf_counter()))
            self._seg_idx += 1

        while True:
            frame = device.read(timeout=0.5)
            if frame is None:
                break
            is_speech = self.vad.is_speech(frame)
            self.gate.push(frame, is_speech, on_segment)
            if pending:                                 # ASR INLINE → chặn vòng đọc mic
                seg = pending.pop(0)
                t_deq = time.perf_counter()
                out = self.asr.transcribe(seg.pcm)
                self.results.append(Result(idx=seg.idx, text=out["text"], t_emit=seg.t_emit,
                                           t_dequeue=t_deq, t_done=time.perf_counter(), asr=out))
        device.stop()
        self.cpu_total = time.thread_time() - c0
        wall = time.perf_counter() - t0
        return {
            "wall_s": wall,
            "device": {"produced": device.produced, "consumed": device.consumed,
                       "dropped": device.dropped, "buffer_max": device.buffer_max},
            "segments_emitted": self._seg_idx,
            "segments_transcribed": len(self.results),
            "cpu_total_s": self.cpu_total,
            "latency_ms": [round(r.latency_ms, 1) for r in self.results],
        }
