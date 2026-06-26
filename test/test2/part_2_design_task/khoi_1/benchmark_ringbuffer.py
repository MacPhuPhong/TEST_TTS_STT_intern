"""BENCHMARK C — RING BUFFER cố định KHÔNG rò rỉ vs LIST vô tận GÂY tràn RAM.

Đề cảnh báo thẳng: "Tuyệt đối không dùng mảng/list dài vô tận gây tràn RAM (Memory Leak)
sau vài giờ". Ta chứng minh bằng số:

  C1  RingBuffer (đúng)  — nạp hàng trăm nghìn chunk (mô phỏng NHIỀU GIỜ always-on),
                           lấy mẫu VmRSS -> phải PHẲNG (độ dốc ≈ 0).
  C2  list.append (sai)  — nạp y hệt -> RSS TĂNG TUYẾN TÍNH, ngoại suy MB/giờ -> OOM.
  C3  Thông lượng ghi    — ring buffer ghi bao nhiêu chunk/giây (xác nhận O(1), CPU ~0).
  C0  Kiểm tra CHỨC NĂNG — VadGate cắt đúng đoạn nói trên file VIVOS thật.

VmRSS đọc trực tiếp từ /proc/self/status (không cần psutil — giống Khối 3 test1).
"""
from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import numpy as np

import vad_common as V
from ring_buffer import RingBuffer, VadGate

HERE = Path(__file__).resolve().parent


def _find_project_root(start: Path) -> Path:
    """Đi ngược lên thư mục cha đến khi gặp data/processed (bền vững hơn path tuyệt đối)."""
    for p in [start, *start.parents]:
        if (p / "data" / "processed").is_dir():
            return p
    raise RuntimeError("Không tìm thấy project root (thiếu data/processed/)")


DATA = str(_find_project_root(HERE) / "data" / "processed" / "*.wav")

CHUNK = 512                      # 32 ms @16kHz — đúng cửa sổ Silero
CHUNK_S = CHUNK / V.SAMPLE_RATE
RING_SECONDS = 3.0              # đề gợi ý: buffer giữ tối đa 3 giây gần nhất
N_CHUNKS = 200_000             # 200k chunk × 32ms ≈ 1h46m audio always-on


def vmrss_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0   # kB -> MB
    return -1.0


def slope_mb_per_chunk(xs, ys) -> float:
    a = np.polyfit(xs, ys, 1)[0]
    return float(a)


def exp_C1_ringbuffer() -> dict:
    rb = RingBuffer(int(RING_SECONDS * V.SAMPLE_RATE))
    chunk = np.random.standard_normal(CHUNK).astype(np.float32)
    rss0 = vmrss_mb()
    samples_idx, samples_rss = [], []
    for i in range(N_CHUNKS):
        rb.write(chunk)
        # thỉnh thoảng ĐỌC NGƯỢC (như lúc VAD trigger lấy 3s gần nhất)
        if i % 1000 == 0:
            _ = rb.get_last(rb.capacity)
            samples_idx.append(i)
            samples_rss.append(vmrss_mb())
    rss1 = vmrss_mb()
    sl = slope_mb_per_chunk(samples_idx, samples_rss)
    return {
        "design": "RingBuffer (fixed)",
        "ring_seconds": RING_SECONDS,
        "n_chunks": N_CHUNKS,
        "sim_audio_hours": round(N_CHUNKS * CHUNK_S / 3600, 2),
        "rss_before_mb": round(rss0, 2),
        "rss_after_mb": round(rss1, 2),
        "drift_mb": round(rss1 - rss0, 3),
        "slope_mb_per_1000chunks": round(sl * 1000, 5),
        "extrapolated_mb_per_hour": round(sl / CHUNK_S * 3600, 4),
    }


def exp_C2_unbounded_list() -> dict:
    """Thiết kế SAI: gom mọi chunk vào list -> RAM bò lên không hồi."""
    bad: list[np.ndarray] = []
    chunk = np.random.standard_normal(CHUNK).astype(np.float32)
    rss0 = vmrss_mb()
    samples_idx, samples_rss = [], []
    N = 120_000   # ~1 giờ; đủ thấy xu hướng mà không nuốt hết RAM máy đo
    for i in range(N):
        bad.append(chunk.copy())            # mỗi chunk giữ lại 1 bản -> rò rỉ thiết kế
        if i % 1000 == 0:
            samples_idx.append(i)
            samples_rss.append(vmrss_mb())
    rss1 = vmrss_mb()
    sl = slope_mb_per_chunk(samples_idx, samples_rss)
    chunk_bytes = CHUNK * 4
    return {
        "design": "list.append (unbounded)",
        "n_chunks": N,
        "sim_audio_hours": round(N * CHUNK_S / 3600, 2),
        "rss_before_mb": round(rss0, 2),
        "rss_after_mb": round(rss1, 2),
        "growth_mb": round(rss1 - rss0, 2),
        "slope_mb_per_1000chunks": round(sl * 1000, 4),
        "extrapolated_mb_per_hour": round(sl / CHUNK_S * 3600, 1),
        "theoretical_mb_per_hour": round(chunk_bytes / CHUNK_S * 3600 / 1e6, 1),
    }


def exp_C3_throughput() -> dict:
    rb = RingBuffer(int(RING_SECONDS * V.SAMPLE_RATE))
    chunk = np.random.standard_normal(CHUNK).astype(np.float32)
    N = 500_000
    t0 = time.perf_counter()
    for _ in range(N):
        rb.write(chunk)
    dt = time.perf_counter() - t0
    return {
        "writes": N,
        "wall_s": round(dt, 4),
        "writes_per_sec": int(N / dt),
        "us_per_write": round(dt / N * 1e6, 4),
        "realtime_headroom_x": round((N * CHUNK_S) / dt, 0),  # gấp ? lần real-time
    }


def exp_C0_functional() -> dict:
    """VadGate có cắt đúng đoạn nói trên file thật không?"""
    f = sorted(glob.glob(DATA))[0]
    x = V.load_wav(f)
    vad = V.SileroVAD(threshold=0.5, intra_threads=1)
    gate = VadGate(frame_samples=CHUNK, start_frames=3, end_frames=12, preroll_frames=8)
    segs = []
    vad.reset()
    for w in V.frame_iter(x, CHUNK):
        gate.push(w, vad.is_speech(w), lambda pcm: segs.append(pcm))
    return {
        "file_dur_s": round(len(x) / V.SAMPLE_RATE, 2),
        "n_segments": len(segs),
        "segment_durs_s": [round(s.shape[0] / V.SAMPLE_RATE, 2) for s in segs],
        "total_speech_s": round(sum(s.shape[0] for s in segs) / V.SAMPLE_RATE, 2),
    }


def main():
    print("C0 — kiểm tra chức năng VadGate trên file thật ...")
    c0 = exp_C0_functional()
    print(f"   {c0['n_segments']} đoạn nói, tổng {c0['total_speech_s']}s / file {c0['file_dur_s']}s")

    print(f"C1 — RingBuffer cố định ({RING_SECONDS}s), {N_CHUNKS} chunk "
          f"(~{N_CHUNKS*CHUNK_S/3600:.1f}h audio) ...")
    c1 = exp_C1_ringbuffer()
    print(f"   RSS {c1['rss_before_mb']}→{c1['rss_after_mb']} MB | "
          f"drift={c1['drift_mb']} MB | ~{c1['extrapolated_mb_per_hour']} MB/giờ")

    print("C2 — list vô tận (thiết kế SAI) ...")
    c2 = exp_C2_unbounded_list()
    print(f"   RSS {c2['rss_before_mb']}→{c2['rss_after_mb']} MB | "
          f"+{c2['growth_mb']} MB | ~{c2['extrapolated_mb_per_hour']} MB/giờ (lý thuyết "
          f"{c2['theoretical_mb_per_hour']})")

    print("C3 — thông lượng ghi RingBuffer ...")
    c3 = exp_C3_throughput()
    print(f"   {c3['writes_per_sec']:,} ghi/giây = {c3['us_per_write']}µs/ghi | "
          f"gấp {c3['realtime_headroom_x']:.0f}× real-time")

    out = HERE / "results_ringbuffer.json"
    out.write_text(json.dumps(
        {"chunk_samples": CHUNK, "functional": c0, "ringbuffer": c1,
         "unbounded_list": c2, "throughput": c3}, ensure_ascii=False, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
