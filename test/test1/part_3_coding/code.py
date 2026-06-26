"""PHẦN 3 — THỬ THÁCH CODING: cấu trúc luồng Voice-to-Voice (Push-to-Talk).

Đây là phần hiện thực hóa thiết kế của 3 khối:
  • Khối 1 → model lượng tử Q8_0/INT8 (whisper.cpp / sherpa-onnx).
  • Khối 2 → backend NEON, num_threads = 3 (chừa 1 nhân cho HĐH + audio + TTS).
  • Khối 3 → NẠP MODEL 1 LẦN lúc khởi tạo (warm-up); push-to-talk chỉ truyền PCM
             trong RAM; KHÔNG ghi temp.wav xuống thẻ nhớ.

Mã giả (pseudo-code) ở mức "chạy được về cấu trúc": tên thư viện và hàm là thật,
phần I/O thiết bị được tối giản để làm nổi 3 điểm đề yêu cầu thể hiện rõ:
  (1) Vị trí khởi tạo model — đảm bảo CHỈ load 1 lần.
  (2) Hàm xử lý sự kiện bấm/nhả nút (push-to-talk).
  (3) Truyền Raw PCM thẳng vào ASR, KHÔNG ghi temp.wav xuống ổ cứng.

Tài liệu tham khảo (citation đầy đủ ở phần tài liệu bài kiểm tra số 1):
    [Ref 1] whisper.cpp (GGUF, NEON/AVX, quantization): github.com/ggerganov/whisper.cpp
    [Ref 2] sherpa-onnx (chạy Whisper ONNX INT8 trên Pi): github.com/k2-fsa/sherpa-onnx
    [Ref 3] Piper TTS (VITS, espeak frontend, Python API): github.com/rhasspy/piper
    [Ref 4] VITS paper (length_scale, noise_scale): arxiv.org/abs/2106.06103
    Linux /dev/shm (tmpfs — RAM filesystem, không mòn thẻ): kernel.org/doc/html/latest/filesystems/tmpfs.html
"""
from __future__ import annotations

import sherpa_onnx   # [Ref 2] github.com/k2-fsa/sherpa-onnx — ASR ONNX runtime trên Pi
import piper         # [Ref 3] github.com/rhasspy/piper — TTS tiếng Việt
import numpy as np

SAMPLE_RATE = 16_000          # Whisper yêu cầu 16 kHz mono  [Ref 1]
NUM_THREADS = 3               # Khối 2: Pi 5 có 4 nhân, chừa 1 cho HĐH/audio/TTS
SHM_DIR = "/dev/shm"          # tmpfs (RAM) nếu BUỘC phải ghi file — không mòn thẻ nhớ


class VoicePipeline:
    """Một TIẾN TRÌNH SỐNG LÂU: model nạp 1 lần, phục vụ vô số lần bấm nút.

    Vòng đời:  __init__ (nạp + warm-up)  ──►  [start_recording → stop_and_process]*
    Model THƯỜNG TRÚ trong RAM suốt vòng đời; ổ đĩa chỉ bị chạm 1 lần lúc khởi tạo.
    """

    # =========================================================================
    # (1) KHỞI TẠO — chạy ĐÚNG 1 LẦN lúc bật chương trình (Khối 3: warm-up)
    # =========================================================================
    def __init__(self, asr_model_path: str, tts_model_path: str):
        # --- Nạp ASR (Whisper-Tiny Q8_0/INT8) MỘT LẦN từ đĩa vào RAM ---
        # Trên Pi 5 dùng whisper.cpp build NEON (Khối 2). Ví dụ với sherpa-onnx:
        
        self.asr = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=f"{asr_model_path}/encoder.int8.onnx",   # INT8 quantization (Khối 1)  [Ref 2]
            decoder=f"{asr_model_path}/decoder.int8.onnx",   # [Ref 1] whisper.cpp INT8 format
            tokens=f"{asr_model_path}/tokens.txt",
            num_threads=NUM_THREADS,                          # NEON backend Pi 5 (Khối 2)  [Ref 2]
        )

        # --- Nạp TTS (Piper tiếng Việt) cũng MỘT LẦN, thường trú trong RAM ---
        self.tts = piper.PiperVoice.load(tts_model_path, num_threads=NUM_THREADS)  # [Ref 3]

        # --- Bộ đệm thu âm dùng lại (ring buffer trong RAM), không cấp phát mỗi lần ---
        self._frames: list[np.ndarray] = []
        self._recording = False

        # --- WARM-UP: chạy nháp 1 lần để cấp phát sẵn buffer + nạp trang mmap ---
        # (Khối 3 mục 5.3) → lần bấm nút THẬT đầu tiên không gánh chi phí cold-cache.
        self._warm_up()

    def _warm_up(self) -> None:
        """Suy luận giả trên 0.5s tĩnh lặng để 'hâm nóng' ASR + TTS."""
        silence = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        self._asr_infer(silence)        # ép chạm trang weight + dựng thread-pool
        self._tts_infer("khởi động")    # cấp phát buffer TTS

    # =========================================================================
    # (2) SỰ KIỆN PUSH-TO-TALK
    # =========================================================================
    def start_recording(self) -> None:
        """BẤM nút: bắt đầu gom mẫu âm thanh vào RAM (không chạm ổ đĩa)."""
        self._frames.clear()            # tái dùng list cũ → không rò rỉ (Khối 3 mục 5.2)
        self._recording = True
        # mở luồng micro; mỗi callback ALSA/sounddevice đẩy 1 block PCM vào _frames:
        #   def _on_audio(indata, ...): self._frames.append(indata.copy())
        # (đăng ký callback ở đây, ví dụ sounddevice.InputStream(callback=_on_audio))

    def stop_and_process(self) -> bytes:
        """NHẢ nút: ghép PCM trong RAM → ASR → TTS → trả PCM ra loa. KHÔNG file tạm."""
        self._recording = False

        # (3) Gom toàn bộ mẫu đã thu thành MỘT mảng PCM thô NGAY TRONG RAM.
        #     KHÔNG ghi temp.wav: truyền thẳng numpy array vào ASR.
        pcm: np.ndarray = np.concatenate(self._frames).astype(np.float32)

        text = self._asr_infer(pcm)          # PCM (RAM) ──► text
        audio_out = self._tts_infer(text)    # text ──► PCM (RAM)

        self._play(audio_out)                # phát thẳng ra loa (đường nhanh nhất)
        return audio_out

    # =========================================================================
    # Lõi suy luận — tái dùng model đã nạp, truyền PCM bằng tham chiếu RAM
    # =========================================================================
    def _asr_infer(self, pcm: np.ndarray) -> str:
        stream = self.asr.create_stream()
        stream.accept_waveform(SAMPLE_RATE, pcm)   # ← nhận thẳng mảng, KHÔNG đọc file
        self.asr.decode_stream(stream)
        return stream.result.text

    def _tts_infer(self, text: str) -> bytes:
        # Piper sinh PCM ngay trong RAM dưới dạng generator → nối lại thành bytes
        # [Ref 3] github.com/rhasspy/piper — piper.PiperVoice.synthesize()
        return b"".join(chunk.audio_int16_bytes for chunk in self.tts.synthesize(text))

    def _play(self, pcm_bytes: bytes) -> None:
        # Đường tốt nhất: đẩy thẳng vào loa, KHÔNG qua file (Khối 3 mục 4.D).
        #   sounddevice.play(np.frombuffer(pcm_bytes, np.int16), SAMPLE_RATE)
        ...

    # -------------------------------------------------------------------------
    # Trường hợp BUỘC phải ghi file cho process khác (Câu 3): ghi vào tmpfs.
    # -------------------------------------------------------------------------
    @staticmethod
    def _dump_for_other_process(pcm_bytes: bytes) -> str:
        """Nếu bắt buộc lưu file → /dev/shm (tmpfs = RAM): nhanh ~12× SD, không mòn thẻ.
        kernel.org/doc/html/latest/filesystems/tmpfs.html
        """
        import os, tempfile
        fd, path = tempfile.mkstemp(suffix=".raw", dir=SHM_DIR)  # /dev/shm là tmpfs (RAM)
        with os.fdopen(fd, "wb") as f:
            f.write(pcm_bytes)
        return path


# === Vòng lặp ứng dụng: model nạp ĐÚNG 1 LẦN, phục vụ mọi lần bấm nút =========
if __name__ == "__main__":
    pipe = VoicePipeline("models/whisper-tiny-int8", "models/piper-vi.onnx")  # ← load 1 lần
    while True:                       # tiến trình sống lâu (long-lived service)
        wait_for_button_press()       # bấm
        pipe.start_recording()
        wait_for_button_release()     # nhả
        pipe.stop_and_process()       # ── chỉ truyền PCM trong RAM, không nạp lại model
