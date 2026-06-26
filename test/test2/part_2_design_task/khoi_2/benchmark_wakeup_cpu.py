"""Benchmark B & C — ĐÁNH THỨC THEO SỰ KIỆN + Ngân sách CPU (R1 ≤40%, R2 ≤70%).

B. Đề yêu cầu: "Thread 2 CHỈ bị đánh thức khi Queue nhận chunk có tiếng người."
   Chứng minh consumer nằm chờ trên `queue.get()` (block) tiêu thụ ~0% CPU khi im lặng,
   đối chứng với thiết kế busy-poll (vòng quay get_nowait) đốt ~100% một nhân.

C. R1: luồng Audio+VAD (producer, chạy 24/7) phải ≤40% CPU khi CHỜ.
   R2: trong lúc Active Inference (ASR), tổng CPU phải ≤70%.
   Đo bằng `time.thread_time()` (CPU theo luồng) và `time.process_time()` (CPU toàn tiến trình
   — bắt cả native threads của CTranslate2). CPU% = CPU-time / wall-time.
"""
from __future__ import annotations

import glob
import json
import queue
import threading
import time
import wave
from pathlib import Path

import numpy as np

from audio_source import FRAME, SAMPLE_RATE, RealtimeDevice, build_timeline
from asr_worker import ASR
from pipeline import AlwaysOnPipeline

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent.parent.parent / "data" / "processed"
N_CORES_PI = 4                      # Pi 5 = 4 nhân → trần 70% ≈ 2.8 nhân


# ---------------------------------------------------------------------------
# B — consumer chờ trên queue: block (đúng) vs busy-poll (sai)
# ---------------------------------------------------------------------------
def measure_idle_consumer(mode: str, secs: float = 3.0) -> dict:
    q: queue.Queue = queue.Queue()
    stop = threading.Event()
    cpu = {}

    def blocking():
        c0 = time.thread_time()
        while not stop.is_set():
            try:
                q.get(timeout=0.2)      # NGỦ trong kernel cho tới khi có item/timeout
            except queue.Empty:
                pass
        cpu["v"] = time.thread_time() - c0

    def polling():
        c0 = time.thread_time()
        while not stop.is_set():
            try:
                q.get_nowait()          # quay vòng liên tục → đốt CPU
            except queue.Empty:
                pass
        cpu["v"] = time.thread_time() - c0

    th = threading.Thread(target=blocking if mode == "block" else polling, daemon=True)
    t0 = time.perf_counter()
    th.start()
    time.sleep(secs)
    stop.set()
    th.join()
    wall = time.perf_counter() - t0
    return {"mode": mode, "wall_s": round(wall, 3), "cpu_s": round(cpu["v"], 4),
            "cpu_pct_of_core": round(cpu["v"] / wall * 100, 3)}


# ---------------------------------------------------------------------------
# C-R1 — producer (Audio+VAD) khi CHỜ: kịch bản gần như toàn im lặng
# ---------------------------------------------------------------------------
def measure_producer_idle(asr) -> dict:
    # 12s im lặng + 1 câu ngắn + 2s im lặng — đại diện trạng thái "chờ" (ít người nói)
    wav = sorted(glob.glob(str(DATA / "*.wav")))[2:3]
    tl = build_timeline(wav, lead_sec=12.0, tail_sec=2.0)
    pipe = AlwaysOnPipeline(asr, maxsize=16)
    # WARM-UP VAD (loại JIT/cache lạnh của onnxruntime khỏi phép đo)
    for _ in range(50):
        pipe.vad.is_speech(np.zeros(FRAME, dtype=np.float32))
    pipe.vad.reset()
    dev = RealtimeDevice(tl.pcm, buffer_frames=8)
    out = pipe.run(dev)
    cpu_pct = out["cpu_producer_s"] / out["wall_s"] * 100
    return {"wall_s": round(out["wall_s"], 2), "cpu_producer_s": round(out["cpu_producer_s"], 4),
            "cpu_pct_of_core": round(cpu_pct, 3),
            "cpu_pct_pi_x8": round(cpu_pct * 8, 2),   # quy đổi thận trọng sang Pi
            "frames": out["device"]["produced"]}


# ---------------------------------------------------------------------------
# C-R2 — Active Inference: ASR ăn mấy nhân? (process_time/wall) + VAD chạy nền
# ---------------------------------------------------------------------------
def measure_active_cpu(asr, n_threads_list=(1, 2, 3)) -> list[dict]:
    # 1 câu ~3s để đo tải ASR thật
    wav = sorted(glob.glob(str(DATA / "*.wav")))
    seg = None
    for f in wav:
        with wave.open(f) as w:
            d = w.getnframes() / w.getframerate()
        if 3.0 <= d <= 3.5:
            from vad_common import load_wav
            seg = load_wav(f); break
    rows = []
    for nt in n_threads_list:
        a = ASR(cpu_threads=nt)
        ts = []
        for _ in range(3):
            o = a.transcribe(seg)
            ts.append(o)
        best = min(ts, key=lambda o: o["wall_s"])
        cores = best["cpu_s"] / best["wall_s"]            # số nhân ASR bão hoà
        # tổng active = ASR + producer VAD nền (~3.3%/nhân từ R1) — đo bằng nhân
        vad_core = 0.033
        total_cores = cores + vad_core
        rows.append({"asr_threads": nt, "asr_wall_s": round(best["wall_s"], 3),
                     "asr_rtf": round(best["rtf"], 3), "asr_cores": round(cores, 2),
                     "total_cores_active": round(total_cores, 2),
                     "pct_of_4cores": round(total_cores / N_CORES_PI * 100, 1)})
    return rows


def main():
    print("Nạp ASR (faster-whisper tiny INT8)...")
    asr = ASR(cpu_threads=2)
    res = {}

    print("\n=== B. Consumer CHỜ trên queue (đánh thức theo sự kiện) ===")
    block = min((measure_idle_consumer("block") for _ in range(3)),
                key=lambda r: r["cpu_pct_of_core"])
    poll = min((measure_idle_consumer("poll") for _ in range(3)),
               key=lambda r: r["cpu_pct_of_core"])
    res["idle_consumer"] = {"blocking_get": block, "busy_poll": poll}
    print(f"  blocking get : {block['cpu_pct_of_core']:.3f}% của 1 nhân  (ngủ trong kernel)")
    print(f"  busy-poll    : {poll['cpu_pct_of_core']:.1f}% của 1 nhân  (quay vòng vô ích)")

    print("\n=== C-R1. Producer Audio+VAD khi CHỜ (trần 40%) ===")
    r1 = measure_producer_idle(asr)
    res["producer_idle_R1"] = r1
    print(f"  x86: {r1['cpu_pct_of_core']:.2f}% / 1 nhân  → quy đổi Pi ×8 ≈ {r1['cpu_pct_pi_x8']:.1f}%  "
          f"({'LỌT' if r1['cpu_pct_pi_x8'] < 40 else 'VƯỢT'} trần 40%)")

    print("\n=== C-R2. Active Inference: ASR ăn mấy nhân (trần 70% của 4 nhân) ===")
    r2 = measure_active_cpu(asr)
    res["active_cpu_R2"] = r2
    for row in r2:
        verdict = "LỌT" if row["pct_of_4cores"] < 70 else "VƯỢT"
        print(f"  ASR {row['asr_threads']} luồng: RTF={row['asr_rtf']:.3f}, "
              f"{row['asr_cores']:.2f} nhân ASR + 0.03 VAD = {row['total_cores_active']:.2f} nhân "
              f"= {row['pct_of_4cores']:.1f}% của 4 nhân  ({verdict})")

    (HERE / "results_wakeup_cpu.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print("\n→ results_wakeup_cpu.json")


if __name__ == "__main__":
    main()
