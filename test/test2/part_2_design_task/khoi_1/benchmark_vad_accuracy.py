"""BENCHMARK B — ĐỘ CHÍNH XÁC & CHỐNG NHIỄU (thí nghiệm QUYẾT ĐỊNH).

Vì Benchmark A cho thấy CẢ HAI VAD đều rẻ hơn ngân sách 40% CPU rất nhiều, yếu tố
quyết định chuyển sang đúng cái đề yêu cầu: "lọc bỏ tiếng ồn môi trường (gió, còi xe,
động cơ)". Ta đo 3 thứ, trung bình trên NHIỀU file + NHIỀU seed nhiễu:

  (1) SPEECH DETECT  — % frame bị gắn 'speech' trên speech SẠCH (VIVOS).  Cao = tốt.
  (2) FALSE TRIGGER  — % frame bị gắn 'speech' trên NHIỄU THUẦN (không có người nói).
                       Thấp = tốt. Đây là chỉ số lõi đề quan tâm.
  (3) RECALL DƯỚI NHIỄU — % frame 'speech' khi trộn speech + động cơ ở SNR 5dB / 0dB.
                       Đo độ bền khi xe đang chạy (động cơ rền liên tục).

Ground-truth rõ ràng nhất là (2): đầu vào là nhiễu thuần -> mọi nhãn 'speech' đều là
DƯƠNG TÍNH GIẢ. Đây là phép thử công bằng tuyệt đối cho "khả năng lọc nhiễu".
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

import vad_common as V

HERE = Path(__file__).resolve().parent


def _find_project_root(start: Path) -> Path:
    """Đi ngược lên thư mục cha đến khi gặp data/processed (bền vững hơn path tuyệt đối)."""
    for p in [start, *start.parents]:
        if (p / "data" / "processed").is_dir():
            return p
    raise RuntimeError("Không tìm thấy project root (thiếu data/processed/)")


DATA = str(_find_project_root(HERE) / "data" / "processed" / "*.wav")
N_FILES = 30          # số file VIVOS lấy trung bình
NOISE_SEEDS = [1, 2, 3, 4, 5]
NOISE_DUR = 6.0


# ---- bộ chạy frame-level cho từng loại VAD ---------------------------------
def silero_speech_frac(vad: V.SileroVAD, x: np.ndarray) -> float:
    vad.reset()
    c = t = 0
    for w in V.frame_iter(x, V.SileroVAD.WINDOW):
        t += 1
        c += vad.is_speech(w)
    return c / max(t, 1)


def webrtc_speech_frac(vad, x: np.ndarray) -> float:
    c = t = 0
    for w in V.frame_iter(x, 480):  # 30ms
        t += 1
        c += V.webrtc_is_speech(vad, V.to_int16(w))
    return c / max(t, 1)


def make_runner(name: str):
    if name.startswith("silero"):
        th = float(name.split("@")[1])
        vad = V.SileroVAD(threshold=th, intra_threads=1)
        return lambda x: silero_speech_frac(vad, x)
    else:
        mode = int(name.split("mode")[1])
        vad = V.make_webrtc(mode)
        return lambda x: webrtc_speech_frac(vad, x)


def main():
    files = sorted(glob.glob(DATA))[:N_FILES]
    speeches = [V.load_wav(f) for f in files]

    # nhiễu thuần: 3 loại x nhiều seed
    noises = {k: [V.make_noise(k, NOISE_DUR, seed=s, level=0.15)
                  for s in NOISE_SEEDS] for k in ("engine", "wind", "horn")}

    # speech + động cơ ở SNR thấp (xe đang chạy)
    eng = V.make_noise("engine", 12.0, seed=7, level=0.3)
    mixed_5 = [V.mix_snr(sp, eng, 5.0) for sp in speeches]
    mixed_0 = [V.mix_snr(sp, eng, 0.0) for sp in speeches]

    configs = ["silero@0.5", "silero@0.3",
               "webrtc_mode0", "webrtc_mode1", "webrtc_mode2", "webrtc_mode3"]

    results = []
    for cfg in configs:
        run = make_runner(cfg)
        detect = float(np.mean([run(sp) for sp in speeches]))
        ft = {k: float(np.mean([run(nz) for nz in noises[k]])) for k in noises}
        ft_avg = float(np.mean(list(ft.values())))
        rec5 = float(np.mean([run(m) for m in mixed_5]))
        rec0 = float(np.mean([run(m) for m in mixed_0]))
        row = {
            "config": cfg,
            "speech_detect_pct": round(detect * 100, 1),
            "false_trigger_engine_pct": round(ft["engine"] * 100, 1),
            "false_trigger_wind_pct": round(ft["wind"] * 100, 1),
            "false_trigger_horn_pct": round(ft["horn"] * 100, 1),
            "false_trigger_avg_pct": round(ft_avg * 100, 1),
            "recall_snr5_pct": round(rec5 * 100, 1),
            "recall_snr0_pct": round(rec0 * 100, 1),
        }
        results.append(row)
        print(f"{cfg:14s} detect={row['speech_detect_pct']:5.1f}%  "
              f"FALSE[eng={row['false_trigger_engine_pct']:5.1f} "
              f"wind={row['false_trigger_wind_pct']:5.1f} "
              f"horn={row['false_trigger_horn_pct']:5.1f} avg={row['false_trigger_avg_pct']:5.1f}]  "
              f"recall@5dB={row['recall_snr5_pct']:5.1f} @0dB={row['recall_snr0_pct']:5.1f}")

    out = HERE / "results_vad_accuracy.json"
    out.write_text(json.dumps({
        "n_files": N_FILES, "noise_seeds": NOISE_SEEDS,
        "note": "nhiễu tổng hợp đúng bản chất (tonal/phi-dừng); xem caveat trong tài liệu",
        "results": results}, ensure_ascii=False, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
