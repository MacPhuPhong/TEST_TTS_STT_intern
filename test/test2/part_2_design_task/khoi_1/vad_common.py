"""Tiện ích dùng chung cho các benchmark VAD (Khối 1 - Bài kiểm tra AI Edge số 2).

Gồm:
  • load_wav()         — đọc WAV 16k mono int16 -> numpy (chỉ dùng stdlib `wave` + numpy).
  • make_noise()       — sinh 3 loại nhiễu cabin xe ĐÚNG bản chất đề nêu:
                         "động cơ" (engine), "gió" (wind), "còi xe" (horn) + "white".
  • SileroVAD          — bọc model silero_vad.onnx (v5) chạy bằng onnxruntime (KHÔNG cần torch).
  • webrtc_is_speech() — gọi WebRTC VAD trên 1 frame int16.
  • frame_iter()       — cắt tín hiệu thành cửa sổ cố định.

LƯU Ý TRUNG THỰC: nhiễu ở đây là TỔNG HỢP bằng numpy (không phải thu thực địa). Mục tiêu
là tái tạo ĐÚNG *tính chất* gây khó cho VAD: nhiễu tông (tonal: còi), nhiễu tần thấp dải rộng
(động cơ), nhiễu phi dừng có điều biên (gió giật). Đây mới là cái phân biệt Silero (mạng nơ-ron)
với WebRTC (GMM giả định nhiễu "dừng"/stationary). Số tuyệt đối có thể khác field-recording,
nhưng THỨ HẠNG và BẢN CHẤT chuyển được. Xem mục "Lưu ý đọc số" trong tài liệu.

Tài liệu tham khảo (citation đầy đủ ở tien_xu_ly_vad_va_ring_buffer.md mục 8):
    [Ref 1] Silero VAD v5 (mô hình ONNX, context 64 mẫu, ngưỡng 0.5): github.com/snakers4/silero-vad
    [Ref 2] WebRTC VAD (GMM theo băng tần, gốc Google): github.com/wiseman/py-webrtcvad
    [Ref 3] So sánh Silero vs WebRTC (quality metrics): github.com/snakers4/silero-vad#quality-metrics
    [Ref 4] Dữ liệu VIVOS (tiếng Việt, dùng làm speech ground-truth): ailab.hcmus.edu.vn/vivos
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16_000
HERE = Path(__file__).resolve().parent
SILERO_ONNX = HERE / "models" / "silero_vad.onnx"  # model ONNX ~1.8 MB [Ref 1] github.com/snakers4/silero-vad


# ---------------------------------------------------------------------------
# Đọc WAV (chỉ stdlib + numpy, không cần soundfile/librosa)
# ---------------------------------------------------------------------------
def load_wav(path: str | Path) -> np.ndarray:
    """Trả về float32 trong [-1,1], mono, 16 kHz (giả định file đã đúng định dạng).
    Dùng tập VIVOS làm speech ground-truth [Ref 4] ailab.hcmus.edu.vn/vivos
    """
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SAMPLE_RATE, f"{path}: cần 16kHz"
        assert w.getnchannels() == 1, f"{path}: cần mono"
        assert w.getsampwidth() == 2, f"{path}: cần int16"
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def to_int16(x: np.ndarray) -> np.ndarray:
    """float32 [-1,1] -> int16 bytes-ready (cho WebRTC VAD nhận PCM int16)."""
    return np.clip(x * 32768.0, -32768, 32767).astype(np.int16)


# ---------------------------------------------------------------------------
# Sinh nhiễu cabin xe điện (đúng 3 loại đề nêu: gió, còi xe, động cơ)
# ---------------------------------------------------------------------------
def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _onepole_lowpass(x: np.ndarray, alpha: float) -> np.ndarray:
    """Lọc thông thấp 1 cực (IIR) -> dồn năng lượng về tần thấp như rền động cơ/gió."""
    y = np.empty_like(x)
    acc = 0.0
    for i in range(x.shape[0]):  # đơn giản, rõ ràng; chỉ chạy lúc tạo dữ liệu
        acc = alpha * x[i] + (1 - alpha) * acc
        y[i] = acc
    return y


def make_noise(kind: str, dur_s: float, sr: int = SAMPLE_RATE, seed: int = 0,
               level: float = 0.15) -> np.ndarray:
    """Sinh `dur_s` giây nhiễu loại `kind` ∈ {engine, wind, horn, white}, biên ±`level`."""
    n = int(dur_s * sr)
    t = np.arange(n) / sr
    g = _rng(seed)

    if kind == "white":
        x = g.standard_normal(n)

    elif kind == "engine":
        # Động cơ: hài bậc thấp (rền) + dải rộng tần thấp. ~50Hz fundamental + harmonics.
        f0 = 48.0
        x = np.zeros(n)
        for k, amp in [(1, 1.0), (2, 0.6), (3, 0.35), (4, 0.2), (6, 0.12)]:
            x += amp * np.sin(2 * np.pi * f0 * k * t + g.uniform(0, 2 * np.pi))
        x += 0.5 * _onepole_lowpass(g.standard_normal(n), alpha=0.05)  # rumble dải rộng
        # rung tải nhẹ (RPM thay đổi)
        x *= 1.0 + 0.2 * np.sin(2 * np.pi * 1.5 * t)

    elif kind == "wind":
        # Gió: dải rộng lọc thông thấp + ĐIỀU BIÊN chậm (giật gió) -> phi dừng.
        base = _onepole_lowpass(g.standard_normal(n), alpha=0.08)
        gust = 0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 0.3 * t + g.uniform(0, 1)))  # 0.3Hz giật
        gust *= 0.6 + 0.4 * np.abs(_onepole_lowpass(g.standard_normal(n), alpha=0.005))
        x = base * gust

    elif kind == "horn":
        # Còi xe: TÔNG mạnh, hài rõ (~440Hz + harmonics) -> dễ bị nhầm là "có cấu trúc".
        f0 = 440.0
        x = np.zeros(n)
        for k, amp in [(1, 1.0), (2, 0.7), (3, 0.5), (4, 0.3), (5, 0.2)]:
            x += amp * np.sin(2 * np.pi * f0 * k * t)
        x *= 0.9 + 0.1 * np.sin(2 * np.pi * 6 * t)  # rung nhẹ

    else:
        raise ValueError(f"kind lạ: {kind}")

    x = x / (np.max(np.abs(x)) + 1e-9) * level
    return x.astype(np.float32)


def mix_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Trộn speech + noise ở SNR cho trước (dB). Cắt/lặp noise cho khớp độ dài speech."""
    if noise.shape[0] < speech.shape[0]:
        reps = int(np.ceil(speech.shape[0] / noise.shape[0]))
        noise = np.tile(noise, reps)
    noise = noise[: speech.shape[0]]
    ps = np.mean(speech ** 2) + 1e-12
    pn = np.mean(noise ** 2) + 1e-12
    scale = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    y = speech + scale * noise
    peak = np.max(np.abs(y)) + 1e-9
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


# ---------------------------------------------------------------------------
# Cắt cửa sổ
# ---------------------------------------------------------------------------
def frame_iter(x: np.ndarray, win: int):
    """Sinh các cửa sổ kề nhau, độ dài `win` mẫu (bỏ đuôi lẻ cuối)."""
    n = (x.shape[0] // win) * win
    for i in range(0, n, win):
        yield x[i : i + win]


# ---------------------------------------------------------------------------
# Silero VAD v5 (onnxruntime) — cửa sổ 512 mẫu @16kHz (32 ms)
# [Ref 1] github.com/snakers4/silero-vad — thông số WINDOW, CONTEXT, state lấy từ README v5
# ---------------------------------------------------------------------------
class SileroVAD:
    WINDOW  = 512   # cửa sổ phân tích: 512 mẫu = 32ms @16kHz  [Ref 1] silero-vad README
    CONTEXT = 64    # Silero v5 BẮT BUỘC ghép 64 mẫu trước → input thực = 64+512 = 576  [Ref 1]
                    # (thiếu context → prob≈0, đây là lỗi hay gặp khi dùng v5 ONNX)

    def __init__(self, threshold: float = 0.5, intra_threads: int = 1):
        so = ort.SessionOptions()
        so.intra_op_num_threads = intra_threads  # giới hạn 1 luồng → đo "1 nhân" công bằng
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(SILERO_ONNX), sess_options=so,
                                         providers=["CPUExecutionProvider"])  # CPU only, không GPU
        self.threshold = threshold             # ngưỡng khuyến nghị 0.5  [Ref 1] silero-vad#usage
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        # state RNN (2,1,128) là trạng thái ẩn của mạng nơ-ron  [Ref 1] silero-vad model spec
        self._state   = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT), dtype=np.float32)

    def prob(self, window512: np.ndarray) -> float:
        """Xác suất 'có tiếng người' cho 1 cửa sổ 512 mẫu float32."""
        w = window512.reshape(1, -1).astype(np.float32)
        x = np.concatenate([self._context, w], axis=1)        # ghép 64 context + 512 → 576  [Ref 1]
        out, self._state = self.sess.run(
            None, {"input": x, "state": self._state, "sr": self._sr}
        )                                                      # tên input từ ONNX export  [Ref 1]
        self._context = w[:, -self.CONTEXT:]                   # lưu đuôi cho cửa sổ tiếp theo
        return float(out[0, 0])

    def is_speech(self, window512: np.ndarray) -> bool:
        return self.prob(window512) >= self.threshold


# ---------------------------------------------------------------------------
# WebRTC VAD — frame 10/20/30 ms (160/320/480 mẫu int16 @16kHz)
# GMM theo 6 băng tần, giả định nhiễu "dừng" → kém với gió/còi/động cơ  [Ref 2] [Ref 3]
# [Ref 2] github.com/wiseman/py-webrtcvad  [Ref 3] silero-vad#quality-metrics (so sánh)
# ---------------------------------------------------------------------------
def make_webrtc(mode: int):
    import webrtcvad                        # [Ref 2] github.com/wiseman/py-webrtcvad
    return webrtcvad.Vad(mode)             # mode 0..3 = mức "khó tính" (0=thoải mái, 3=gắt nhất)


def webrtc_is_speech(vad, frame_int16: np.ndarray, sr: int = SAMPLE_RATE) -> bool:
    return vad.is_speech(frame_int16.tobytes(), sr)  # nhận PCM int16 dạng bytes  [Ref 2]
