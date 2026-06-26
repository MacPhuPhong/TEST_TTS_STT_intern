"""PHẦN 3 — PSEUDO-CODE Producer–Consumer cho Khối 1 (VAD + Ring Buffer) & Khối 2 (Đa luồng).

Đây là bản PHÁC THẢO CẤU TRÚC (đề yêu cầu) thể hiện rõ 3 điểm:
  (1) vòng lặp thu âm liên tục đưa dữ liệu qua VAD;
  (2) đẩy dữ liệu vào Queue MỘT CÁCH THREAD-SAFE khi VAD trả True;
  (3) Thread 2 (ASR) lấy dữ liệu ra xử lý mà KHÔNG block cứng toàn hệ.

Bản CHẠY THẬT (đã benchmark) ở: ../part_2_design_task/khoi_2/pipeline.py (class AlwaysOnPipeline).
Ở đây giữ phong cách pseudo-code: dùng micro thật qua sounddevice (production), lược phần đo.

Bản đồ sang đề:
  • Khối 1: RingBuffer cố định + Silero VAD + VadGate (pre-roll/hangover)  → trong producer.
  • Khối 2: Thread thu+VAD → queue.Queue(maxsize) → Thread ASR; consumer BLOCK trên get().
  • Backpressure (Phần 4 Câu 3): queue có biên + chính sách drop_old.

Tài liệu tham khảo:
    [Ref 1] Silero VAD v5 (cửa sổ 512, context 64): github.com/snakers4/silero-vad
    [Ref 2] Python queue.Queue (thread-safe, block/put/get): docs.python.org/3/library/queue.html
    [Ref 3] Python threading.Thread: docs.python.org/3/library/threading.html
    [Ref 4] Mẫu Producer-Consumer: en.wikipedia.org/wiki/Producer-consumer_problem
    [Ref 5] SenseVoiceSmall (ASR đề yêu cầu): github.com/FunAudioLLM/SenseVoice
"""
import queue       # [Ref 2] docs.python.org/3/library/queue.html
import threading   # [Ref 3] docs.python.org/3/library/threading.html

import numpy as np
import sounddevice as sd                      # mic thật (production)

from ring_buffer import RingBuffer, VadGate   # Khối 1 — Ring Buffer + VadGate
from vad_common import SileroVAD              # Khối 1 — Silero VAD v5 ONNX [Ref 1]

SAMPLE_RATE = 16_000
FRAME = 512                                   # 32 ms @16kHz — cửa sổ Silero v5  [Ref 1]
POISON = None                                 # "thuốc độc" (poison pill) báo consumer dừng  [Ref 4]


class AlwaysOnPipeline:
    def __init__(self, asr, maxsize: int = 16, backpressure: str = "drop_old"):
        # --- Queue thread-safe, CÓ BIÊN (chống tràn RAM khi consumer chậm) ---
        self.audio_queue: queue.Queue = queue.Queue(maxsize=maxsize)  # [Ref 2] thread-safe bounded queue
        self.backpressure = backpressure    # "drop_old" (chốt) / "drop_new" / "block"  [Ref 4]
        # --- Khối 1: VAD siêu nhẹ + ring buffer cố định + state machine cắt đoạn ---
        self.vad  = SileroVAD(threshold=0.5, intra_threads=1)  # [Ref 1] ngưỡng 0.5 khuyến nghị
        self.ring = RingBuffer(3 * SAMPLE_RATE)   # 3 s audio gần nhất, RAM phẳng (không rò rỉ)
        self.gate = VadGate(frame_samples=FRAME)  # pre-roll + hangover: cắt đoạn nói sạch
        self.asr  = asr                           # SenseVoiceSmall [Ref 5] / faster-whisper
        self._stop = threading.Event()            # [Ref 3] Event để dừng producer an toàn

    # ===================== THREAD 1 — PRODUCER (thu âm + VAD) =====================
    def producer_audio_vad_thread(self):
        """Vòng lặp thu âm liên tục: mỗi frame 32 ms → ring buffer → VAD → VadGate.
        Khi VadGate chốt xong một đoạn có tiếng người → đẩy an toàn vào Queue."""

        def on_segment(pcm: np.ndarray):
            # (2) VAD/Gate trả True cho cả đoạn → đẩy THREAD-SAFE vào queue
            self._safe_put(pcm)

        # sounddevice gọi callback này theo nhịp phần cứng → KHÔNG được block lâu ở đây
        def mic_callback(indata, frames, time_info, status):
            frame = indata[:, 0].astype(np.float32)    # mono float32
            self.ring.write(frame)                     # (1) audio thô → ring buffer cố định
            is_speech = self.vad.is_speech(frame)      # (1) Silero VAD ~0.5ms ≪ 32ms  [Ref 1]
            self.gate.push(frame, is_speech, on_segment)

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=FRAME, callback=mic_callback):
            self._stop.wait()                          # giữ stream sống; callback chạy nền
        self.audio_queue.put(POISON)                   # poison pill báo consumer kết thúc  [Ref 4]

    def _safe_put(self, pcm: np.ndarray):
        """Đẩy vào queue theo chính sách backpressure (chống tràn — C3)."""
        if self.backpressure == "block":
            self.audio_queue.put(pcm)                  # đầy thì chờ (đẩy nghẽn ngược)
            return
        try:
            self.audio_queue.put_nowait(pcm)
        except queue.Full:
            if self.backpressure == "drop_old":        # CHỐT: bỏ đoạn CŨ NHẤT, giữ MỚI
                try:
                    self.audio_queue.get_nowait()
                    self.audio_queue.put_nowait(pcm)
                except queue.Empty:
                    pass
            # else "drop_new": bỏ luôn đoạn mới đến

    # ===================== THREAD 2 — CONSUMER (ASR) =====================
    def consumer_asr_thread(self):
        """(3) BLOCK trên get() → ngủ ~0% CPU khi im lặng; CHỈ thức khi có đoạn nói.
        ASR chạy ở đây KHÔNG ảnh hưởng nhịp thu âm của Thread 1 (đã tách luồng).
        [Ref 2] queue.get() block: docs.python.org/3/library/queue.html#queue.Queue.get
        [Ref 4] mẫu consumer: en.wikipedia.org/wiki/Producer-consumer_problem
        """
        while True:
            pcm = self.audio_queue.get()               # BLOCK → ngủ trong kernel, 0% CPU  [Ref 2]
            if pcm is POISON:                          # poison pill → kết thúc  [Ref 4]
                break
            try:
                text = self.asr.transcribe(pcm)        # SenseVoiceSmall [Ref 5] — có thể mất hàng trăm ms
                self.on_result(text)                   # kết quả ASR → TTS / xử lý lệnh
            finally:
                self.audio_queue.task_done()

    def on_result(self, text):
        print("ASR:", text)                            # nơi nối sang Khối 3 (TTS code-switching)

    # ===================== Khởi động / dừng =====================
    def start(self):
        self.vad.reset()
        self.consumer = threading.Thread(target=self.consumer_asr_thread,
                                         name="asr", daemon=True)      # [Ref 3] threading.Thread
        self.producer = threading.Thread(target=self.producer_audio_vad_thread,
                                         name="audio+vad", daemon=True)  # [Ref 3]
        self.consumer.start()
        self.producer.start()

    def stop(self):
        self._stop.set()
        self.producer.join()
        self.consumer.join()


if __name__ == "__main__":
    # Pseudo-demo: trong thực tế `asr` là wrapper SenseVoiceSmall.
    class DummyASR:
        def transcribe(self, pcm):
            return f"<{len(pcm)/SAMPLE_RATE:.1f}s audio>"

    pipe = AlwaysOnPipeline(DummyASR(), maxsize=16, backpressure="drop_old")
    pipe.start()
    try:
        threading.Event().wait()                       # chạy tới khi Ctrl-C
    except KeyboardInterrupt:
        pipe.stop()
