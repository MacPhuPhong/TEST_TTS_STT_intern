"""Tiện ích dùng chung cho Khối 3 — Code-switching TTS (Anh–Việt).

Gồm 3 mảnh, tất cả chạy được trên máy đo (chỉ cần numpy + onnxruntime + phonemizer):

  1. Phonemizer espeak-ng (bọc qua `phonemizer`, dùng espeak nhúng từ `espeakng-loader`
     -> KHÔNG cần cài espeak-ng cấp hệ thống). Đây chính là *tầng phân tách âm vị*
     mà đề bài nhắc tới. Hỗ trợ cả giọng `vi` và `en-us`.

  2. PiperTTS — chạy THẲNG mô hình Piper VITS (.onnx) bằng onnxruntime, không cần
     gói `piper-tts`. Piper là TTS nhỏ (~16M tham số, file 63MB) dùng espeak làm
     frontend -> đại diện CÔNG BẰNG cho lớp mô hình đề chỉ định (Valtec ~74.8M /
     VieNeu v2-Turbo, đều < 100M, đều phonemizer-based). Dùng để đo RTF thật trên
     CPU và tổng hợp audio raw-vs-normalized.

  3. Tải "kho âm vị tiếng Việt thực" bằng cách phonemize các transcript VIVOS thật
     -> phân bố âm vị mà mô hình tiếng Việt THỰC SỰ học (ground-truth cho Exp A).

Vì sao quan trọng: mô hình TTS tiếng Việt nhỏ học trên TEXT TIẾNG VIỆT. Dù bảng
phoneme_id_map của Piper có chứa cả ký hiệu IPA tiếng Anh (ɹ, θ, æ...), mô hình
hầu như KHÔNG gặp chúng khi train -> phát âm sai/méo. Ta đo "tỉ lệ âm vị lệch phân
bố" (out-of-distribution) so với corpus tiếng Việt thật, không chỉ đếm OOV thô.

Tài liệu tham khảo (citation đầy đủ ở toi_uu_code_switching_tts.md mục 8):
    [Ref 1] Piper TTS (VITS+espeak, phoneme_id_map): github.com/rhasspy/piper
    [Ref 2] VITS paper (nguồn noise_scale, length_scale, noise_w): arxiv.org/abs/2106.06103
    [Ref 3] espeak-ng (G2P engine, sinh IPA): github.com/espeak-ng/espeak-ng
    [Ref 4] phonemizer (Python wrapper của espeak): github.com/bootphon/phonemizer
    [Ref 7] OOD vs OOV (khái niệm phân bố âm vị): Taylor, Text-to-Speech Synthesis, CUP 2009
    VIVOS (corpus tiếng Việt, ground-truth phân bố âm vị): ailab.hcmus.edu.vn/vivos
"""
from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]                       # .../text_to_speech
MANIFEST = PROJECT / "data" / "manifests" / "all.jsonl"
MODEL = HERE / "models" / "vi_VN-vais1000-medium.onnx"
MODEL_CFG = Path(str(MODEL) + ".json")


# ───────────────────────── 1. PHONEMIZER (espeak-ng) ─────────────────────────

@lru_cache(maxsize=1)
def _init_espeak() -> None:
    """Trỏ phonemizer sang bản espeak-ng nhúng trong wheel espeakng-loader.
    [Ref 3] github.com/espeak-ng/espeak-ng  [Ref 4] github.com/bootphon/phonemizer
    """
    import espeakng_loader
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    EspeakWrapper.set_library(espeakng_loader.get_library_path())   # dùng espeak nhúng, không cài system
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())


@lru_cache(maxsize=4)
def _backend(language: str):
    _init_espeak()
    from phonemizer.backend import EspeakBackend  # [Ref 4] github.com/bootphon/phonemizer
    # Cấu hình giống Piper: giữ trọng âm, giữ dấu câu, gộp 1 dòng  [Ref 1] piper/src/phonemize.py
    return EspeakBackend(
        language=language,
        preserve_punctuation=True,
        with_stress=True,
        language_switch="remove-flags",
    )


def phonemize(text: str, language: str = "vi") -> str:
    """Văn bản -> chuỗi IPA (espeak). language: 'vi' hoặc 'en-us'.
    [Ref 3] espeak-ng: github.com/espeak-ng/espeak-ng
    """
    out = _backend(language).phonemize([text], strip=True)
    return out[0] if out else ""


# ───────────────────────── 2. PIPER TTS (raw onnxruntime) ────────────────────

class PiperTTS:
    """Chạy Piper VITS .onnx trực tiếp — phonemize (espeak) -> id -> waveform.
    [Ref 1] github.com/rhasspy/piper

    Tham số suy luận (đọc từ .onnx.json):
      - noise_scale, noise_w : kiểm soát ngẫu nhiên giọng  [Ref 2] arxiv.org/abs/2106.06103
      - length_scale: HỆ SỐ THỜI LƯỢNG = điều khiển TỐC ĐỘ (>1 chậm, <1 nhanh).
        Đây là núm prosody NATIVE của VITS dùng cho Câu 2 (Prosody), KHÔNG tốn
        thêm 1 lần suy luận nào.  [Ref 2] VITS paper: arxiv.org/abs/2106.06103
    """

    def __init__(self, model_path: Path = MODEL, intra_threads: int = 1):
        import onnxruntime as ort
        self.cfg = json.loads(MODEL_CFG.read_text())
        self.sample_rate = int(self.cfg["audio"]["sample_rate"])
        self.id_map: dict[str, list[int]] = self.cfg["phoneme_id_map"]  # [Ref 1] piper/voice format
        inf = self.cfg.get("inference", {})
        self.noise_scale = float(inf.get("noise_scale", 0.667))  # [Ref 2] VITS: σ điều chỉnh giọng
        self.length_scale = float(inf.get("length_scale", 1.0))  # [Ref 2] VITS: tốc độ nói
        self.noise_w = float(inf.get("noise_w", 0.8))            # [Ref 2] VITS: ngẫu nhiên thời lượng
        so = ort.SessionOptions()
        so.intra_op_num_threads = intra_threads  # ghim 1 luồng → đo RTF công bằng
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_path), sess_options=so,
                                         providers=["CPUExecutionProvider"])

    # -- phoneme -> dãy id (theo đúng format Piper: pad '_' xen giữa, bọc ^...$) --
    # [Ref 1] github.com/rhasspy/piper/blob/master/src/python_run/piper/voice.py
    def phonemes_to_ids(self, phonemes: str) -> tuple[list[int], int]:
        pad = self.id_map["_"]
        ids = list(self.id_map["^"]) + list(pad)  # ký tự bắt đầu câu
        n_oov = 0
        for ch in phonemes:
            if ch in self.id_map:
                ids += self.id_map[ch] + pad
            else:
                n_oov += 1                         # ký hiệu KHÔNG có trong id_map → bị bỏ qua
        ids += self.id_map["$"]                    # ký tự kết thúc câu
        return ids, n_oov

    def synth_from_phonemes(self, phonemes: str, length_scale: float | None = None):
        ids, n_oov = self.phonemes_to_ids(phonemes)
        x     = np.array([ids], dtype=np.int64)
        x_len = np.array([x.shape[1]], dtype=np.int64)
        scales = np.array(
            [self.noise_scale,
             self.length_scale if length_scale is None else length_scale,
             self.noise_w], dtype=np.float32)        # 3 scalar: noise_scale, length_scale, noise_w [Ref 2]
        audio = self.sess.run(None, {"input": x, "input_lengths": x_len,
                                     "scales": scales})[0]  # tên input từ ONNX export Piper [Ref 1]
        return audio.squeeze().astype(np.float32), n_oov

    def synth(self, text: str, language: str = "vi", length_scale: float | None = None):
        ph = phonemize(text, language)
        wav, n_oov = self.synth_from_phonemes(ph, length_scale)
        return wav, ph, n_oov


def write_wav(path: Path, wav: np.ndarray, sample_rate: int) -> None:
    """Ghi WAV PCM16 chỉ bằng thư viện chuẩn (không cần soundfile)."""
    import wave
    pcm = np.clip(wav, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


# ───────────────────── 3. KHO ÂM VỊ TIẾNG VIỆT THỰC ──────────────────────────

def vietnamese_phoneme_distribution(n_lines: int = 500) -> Counter:
    """Phonemize n_lines transcript VIVOS THẬT -> Counter{ký hiệu IPA: số lần}.

    Đây là phân bố âm vị mà mô hình tiếng Việt thực sự "thấy" khi train (gần đúng).
    Một âm vị trong câu code-switching được coi là OUT-OF-DISTRIBUTION nếu nó
    KHÔNG nằm trong phân bố này.
    """
    cnt: Counter = Counter()
    texts = []
    with open(MANIFEST, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_lines:
                break
            texts.append(json.loads(line)["text"])
    # phonemize hàng loạt cho nhanh
    out = _backend("vi").phonemize(texts, strip=True)
    for ph in out:
        for ch in ph:
            cnt[ch] += 1
    return cnt


_NON_CONTENT = set(" \t\nˈˌ.,!?;:()-'\"")


def is_phonetic(ch: str) -> bool:
    """Bỏ qua khoảng trắng / trọng âm / dấu câu khi đếm 'âm vị nội dung'."""
    return ch not in _NON_CONTENT and not ch.isspace()


def content_phonemes(ph: str) -> list[str]:
    """Chuỗi IPA -> list âm vị 'nội dung' (đã loại khoảng trắng/trọng âm/dấu câu).

    Dùng CHUNG cho mọi benchmark để định nghĩa OOD nhất quán."""
    return [c for c in ph if is_phonetic(c)]
