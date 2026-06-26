"""BENCHMARK A — CHI PHÍ CPU của tầng VAD (ràng buộc lõi: Background ≤ 40% CPU).

Câu hỏi đề đặt ra: luồng Audio + VAD chạy LIÊN TỤC (always-on) có nằm trong ngân sách
40% CPU không? Ta đo:
  • latency / cửa sổ (ms)  — p50/p95/max -> phải << độ dài cửa sổ thì mới real-time.
  • CPU-time / giây-audio   -> quy ra "% của 1 nhân" (đây là con số so với 40%).
  • throughput (× real-time)— xử lý nhanh gấp bao nhiêu lần thời gian thực.

Đo SẠCH: model nạp 1 lần (warm), GIỚI HẠN 1 luồng (đo đúng chi phí 1 nhân, vì luồng
audio+VAD là đơn luồng), best-of-3. Dùng `time.process_time()` (CPU-time) song song
`perf_counter()` (wall) — trong vòng lặp kín hai số xấp xỉ nhau.

Caveat: máy đo là x86 (Ryzen 5700U), KHÔNG phải Pi 5 (Cortex-A76). Số tuyệt đối khác;
ta quy đổi sang Pi bằng hệ số thận trọng và nêu rõ trong tài liệu.
"""
from __future__ import annotations

import glob
import json
import time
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
REPEATS = 3


def build_stream(target_s: float = 60.0) -> np.ndarray:
    """Ghép vài file VIVOS thành 1 luồng liên tục ~target_s giây (mô phỏng always-on)."""
    files = sorted(glob.glob(DATA))
    chunks, dur = [], 0.0
    for f in files:
        x = V.load_wav(f)
        chunks.append(x)
        dur += len(x) / V.SAMPLE_RATE
        if dur >= target_s:
            break
    return np.concatenate(chunks)


def pct(arr, p):
    return float(np.percentile(arr, p))


def bench_silero(stream: np.ndarray) -> dict:
    vad = V.SileroVAD(intra_threads=1)
    win = V.SileroVAD.WINDOW
    windows = list(V.frame_iter(stream, win))
    audio_s = len(windows) * win / V.SAMPLE_RATE
    # warm-up
    vad.reset()
    for w in windows[:20]:
        vad.prob(w)

    best = None
    for _ in range(REPEATS):
        vad.reset()
        lat = np.empty(len(windows))
        cpu0, wall0 = time.process_time(), time.perf_counter()
        for i, w in enumerate(windows):
            t0 = time.perf_counter()
            vad.prob(w)
            lat[i] = (time.perf_counter() - t0) * 1e3  # ms
        cpu = time.process_time() - cpu0
        wall = time.perf_counter() - wall0
        run = dict(cpu_s=cpu, wall_s=wall, lat=lat)
        if best is None or run["cpu_s"] < best["cpu_s"]:
            best = run
    return summarize("silero", best, audio_s, win, len(windows))


def bench_webrtc(stream: np.ndarray, mode: int) -> dict:
    vad = V.make_webrtc(mode)
    win = 480  # 30 ms @16kHz
    frames = [V.to_int16(w) for w in V.frame_iter(stream, win)]
    audio_s = len(frames) * win / V.SAMPLE_RATE
    for f in frames[:20]:
        V.webrtc_is_speech(vad, f)

    best = None
    for _ in range(REPEATS):
        lat = np.empty(len(frames))
        cpu0, wall0 = time.process_time(), time.perf_counter()
        for i, f in enumerate(frames):
            t0 = time.perf_counter()
            V.webrtc_is_speech(vad, f)
            lat[i] = (time.perf_counter() - t0) * 1e3
        cpu = time.process_time() - cpu0
        wall = time.perf_counter() - wall0
        run = dict(cpu_s=cpu, wall_s=wall, lat=lat)
        if best is None or run["cpu_s"] < best["cpu_s"]:
            best = run
    return summarize(f"webrtc_mode{mode}", best, audio_s, win, len(frames))


def summarize(name, run, audio_s, win, n_win) -> dict:
    lat = run["lat"]
    cpu_frac = run["cpu_s"] / audio_s          # CPU-time / audio-time = % của 1 nhân
    win_ms = win / V.SAMPLE_RATE * 1e3
    return {
        "vad": name,
        "window_ms": round(win_ms, 2),
        "n_windows": n_win,
        "audio_s": round(audio_s, 2),
        "cpu_s_total": round(run["cpu_s"], 4),
        "wall_s_total": round(run["wall_s"], 4),
        "cpu_frac_one_core": round(cpu_frac, 5),          # 0.05 = 5% của 1 nhân
        "cpu_pct_one_core": round(cpu_frac * 100, 3),
        "realtime_factor": round(audio_s / run["wall_s"], 1),  # x lần real-time (wall)
        "lat_mean_ms": round(float(lat.mean()), 4),
        "lat_p50_ms": round(pct(lat, 50), 4),
        "lat_p95_ms": round(pct(lat, 95), 4),
        "lat_max_ms": round(pct(lat, 100), 4),
        "lat_budget_ms": round(win_ms, 2),                # phải > p95 thì mới kịp real-time
    }


def main():
    print("Dựng luồng audio liên tục ...")
    stream = build_stream(60.0)
    print(f"  stream = {len(stream)/V.SAMPLE_RATE:.1f}s\n")

    results = []
    print("== Silero VAD (1 luồng) ==")
    r = bench_silero(stream)
    results.append(r)
    print(f"  CPU={r['cpu_pct_one_core']:.2f}% của 1 nhân | lat p50={r['lat_p50_ms']}ms "
          f"p95={r['lat_p95_ms']}ms max={r['lat_max_ms']}ms | RT×{r['realtime_factor']}")

    for mode in (0, 1, 2, 3):
        print(f"== WebRTC VAD mode {mode} ==")
        r = bench_webrtc(stream, mode)
        results.append(r)
        print(f"  CPU={r['cpu_pct_one_core']:.3f}% của 1 nhân | lat p50={r['lat_p50_ms']}ms "
              f"p95={r['lat_p95_ms']}ms max={r['lat_max_ms']}ms | RT×{r['realtime_factor']}")

    out = HERE / "results_vad_cpu.json"
    out.write_text(json.dumps(
        {"host": "x86_64 Ryzen 5700U (1 luồng)", "repeats_best_of": REPEATS, "results": results},
        ensure_ascii=False, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
