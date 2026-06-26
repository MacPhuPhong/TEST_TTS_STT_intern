"""BENCHMARK D — TỔNG HỢP THẬT raw-vs-normalized + minh hoạ điều khiển ngữ điệu.

Sinh file WAV để NGHE được bằng tai (bằng chứng cuối cùng, không chỉ con số):

  D1  Mỗi câu minh hoạ -> 2 file: *_raw.wav (đưa thẳng câu Anh-Việt vào frontend vi)
      và *_norm.wav (qua text_norm). Kèm chuỗi âm vị + số âm vị OOD + thời lượng.
  D2  Điều khiển NGỮ ĐIỆU không-cần-suy-luận-lại (cho Câu 2 Prosody): cùng một câu,
      đổi length_scale (tốc độ) -> đo độ trễ suy luận KHÔNG đổi, chỉ thời lượng audio
      đổi. length_scale<1 = nhanh/khẩn cấp, >1 = chậm.

File WAV lưu ở samples/ — mở nghe để kiểm chứng raw đọc sai, norm đọc đúng.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import tts_common as T
from text_norm import CodeSwitchNormalizer

HERE = Path(__file__).resolve().parent
SAMPLES = HERE / "samples"

DEMO = [
    ("01_bms_overcurrent",
     "Hệ thống đang kiểm tra BMS, phát hiện lỗi Overcurrent trên đường nguồn 24V."),
    ("02_can_bus_timeout", "Mã lỗi CAN bus communication timeout."),
    ("03_soc_charge", "SOC còn 20%, dòng charging vượt 100A."),
    ("04_overvoltage", "Cảnh báo Overvoltage trên bus 400V, ngắt sạc khẩn cấp."),
]

VI_DIST_LINES = 200


def main():
    SAMPLES.mkdir(exist_ok=True)
    tts = T.PiperTTS(intra_threads=1)
    norm = CodeSwitchNormalizer()
    vi_dist = T.vietnamese_phoneme_distribution(n_lines=VI_DIST_LINES)
    vi_set = {k for k in vi_dist if T.is_phonetic(k)}

    def ood(ph: str) -> int:
        return sum(1 for c in T.content_phonemes(ph) if c not in vi_set)

    tts.synth("khởi động")          # warm-up

    rows = []
    for name, text in DEMO:
        norm_text = norm.normalize(text)

        # RAW
        t0 = time.perf_counter()
        wav_r, ph_r, _ = tts.synth(text, "vi")
        ms_r = (time.perf_counter() - t0) * 1000
        T.write_wav(SAMPLES / f"{name}_raw.wav", wav_r, tts.sample_rate)

        # NORM
        t0 = time.perf_counter()
        wav_n, ph_n, _ = tts.synth(norm_text, "vi")
        ms_n = (time.perf_counter() - t0) * 1000
        T.write_wav(SAMPLES / f"{name}_norm.wav", wav_n, tts.sample_rate)

        rows.append({
            "name": name, "raw_text": text, "norm_text": norm_text,
            "raw":  {"audio_s": round(len(wav_r) / tts.sample_rate, 2),
                     "synth_ms": round(ms_r, 1), "ood_phonemes": ood(ph_r),
                     "phonemes": ph_r},
            "norm": {"audio_s": round(len(wav_n) / tts.sample_rate, 2),
                     "synth_ms": round(ms_n, 1), "ood_phonemes": ood(ph_n),
                     "phonemes": ph_n},
        })
        print(f"[{name}] OOD âm vị raw={rows[-1]['raw']['ood_phonemes']} "
              f"-> norm={rows[-1]['norm']['ood_phonemes']}  "
              f"(wav: {name}_raw.wav / {name}_norm.wav)")

    # D2 — prosody: đổi length_scale, đo độ trễ suy luận có đổi không
    prosody_text = norm.normalize("Cảnh báo Overvoltage trên bus 400V, ngắt sạc khẩn cấp.")
    ph = T.phonemize(prosody_text, "vi")
    prosody = []
    for label, ls in [("nhanh/khẩn cấp", 0.8), ("bình thường", 1.0), ("chậm/rõ", 1.25)]:
        best = 1e9
        wav = None
        for _ in range(3):
            t0 = time.perf_counter()
            wav, _ = tts.synth_from_phonemes(ph, length_scale=ls)
            best = min(best, time.perf_counter() - t0)
        T.write_wav(SAMPLES / f"prosody_ls{ls}.wav", wav, tts.sample_rate)
        prosody.append({"label": label, "length_scale": ls,
                        "audio_s": round(len(wav) / tts.sample_rate, 2),
                        "synth_ms": round(best * 1000, 1)})
        print(f"  prosody ls={ls} ({label}): audio={prosody[-1]['audio_s']}s "
              f"synth={prosody[-1]['synth_ms']}ms")

    out = {"demo": rows, "prosody_length_scale": prosody,
           "sample_rate": tts.sample_rate,
           "note": "length_scale chỉ đổi thời lượng audio; thời gian suy luận ~không đổi "
                   "-> điều khiển tốc độ KHÔNG tốn thêm inference."}
    (HERE / "results_synthesis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n-> {HERE / 'results_synthesis.json'}  | WAV ở {SAMPLES}/")


if __name__ == "__main__":
    main()
