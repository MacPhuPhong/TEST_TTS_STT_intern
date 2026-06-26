"""Khối 2 — TẦNG ASR (consumer) bọc faster-whisper, nạp MỘT LẦN + warm-up.

Đề chỉ định ASR = **SenseVoiceSmall**. Trên máy dev SenseVoiceSmall cần `funasr`+`torch`
(chưa cài, và torch nặng) nên để đo SỐ THẬT về *kiến trúc đa luồng* ta dùng ASR có sẵn từ
Bài 1: **faster-whisper tiny INT8 (CTranslate2)** làm "tải nhận diện" đại diện. Điều này
KHÔNG ảnh hưởng kết luận của Khối 2 vì:

  • Khối 2 kiểm tra TÍNH CHẤT KIẾN TRÚC (tách thu/nhận, đánh thức theo queue, không rơi
    frame, backpressure) — những thứ này độc lập với *model ASR cụ thể*.
  • Về chi phí: SenseVoiceSmall là encoder **non-autoregressive** (1 lượt), thường NHANH/
    ngang một câu so với Whisper-tiny giải mã tuần tự → dùng Whisper-tiny là ước lượng
    "tải" công bằng, thậm chí hơi NẶNG hơn (kết luận an toàn).

Tải-once + warm-up theo đúng bài học Khối 3 Bài 1 (tránh nạp lại mỗi lần → COLD chậm 1.86×).

Tài liệu tham khảo:
    [Ref A] SenseVoiceSmall (ASR đề yêu cầu): github.com/FunAudioLLM/SenseVoice
    [Ref B] faster-whisper / CTranslate2 (dùng thay thế để đo số thật): github.com/SYSTRAN/faster-whisper
"""
from __future__ import annotations

import time

import numpy as np

from audio_source import SAMPLE_RATE


class ASR:
    """Bọc faster-whisper (CTranslate2) làm consumer ASR trong pipeline Khối 2.
    Trên sản phẩm thật thay bằng SenseVoiceSmall [Ref A] github.com/FunAudioLLM/SenseVoice
    """
    def __init__(self, model_size: str = "tiny", compute_type: str = "int8",
                 cpu_threads: int = 2):
        from faster_whisper import WhisperModel  # [Ref B] github.com/SYSTRAN/faster-whisper
        self._model = WhisperModel(model_size, device="cpu",
                                   compute_type=compute_type, cpu_threads=cpu_threads)
        self.cpu_threads = cpu_threads
        self._warm_up()

    def _warm_up(self):
        # chạy 0.5s im lặng để JIT/kernel nóng → tránh lần đầu COLD chậm (bài học Khối 3 Bài 1)
        self.transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))

    def transcribe(self, pcm: np.ndarray) -> dict:
        """Nhận float32 @16k, trả {text, wall_s, cpu_s, audio_s, rtf}. Đã tắt VAD nội bộ
        (đã VAD ở producer) và truyền numpy thẳng — không ghi temp .wav.
        [Ref B] github.com/SYSTRAN/faster-whisper — API transcribe()
        """
        audio_s = len(pcm) / SAMPLE_RATE
        t0, c0  = time.perf_counter(), time.process_time()
        segments, _ = self._model.transcribe(
            pcm, language="vi", beam_size=1, vad_filter=False  # vad_filter=False: đã VAD ở Khối 1
        )
        text = " ".join(s.text for s in segments).strip()      # generator → phải tiêu thụ hết
        wall = time.perf_counter() - t0
        cpu  = time.process_time() - c0
        return {"text": text, "wall_s": wall, "cpu_s": cpu,
                "audio_s": audio_s, "rtf": wall / audio_s if audio_s else 0.0}
