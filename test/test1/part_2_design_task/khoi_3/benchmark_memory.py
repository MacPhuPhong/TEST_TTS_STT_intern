"""KHỐI 3 — Quản lý Bộ nhớ (Memory Management).

Đề bài: thiết kế CẤU TRÚC KHỞI TẠO mô hình. Đọc model từ thẻ MicroSD/SSD mỗi lần
bấm nút gây độ trễ khởi động (cold-start) cực lớn. Ràng buộc: ASR + TTS chỉ được
NẠP VÀO RAM ĐÚNG 1 LẦN lúc khởi động (warm-up); các lần bấm nút sau chỉ truyền dữ
liệu trong RAM. KPI: RAM không được tăng dần (No Memory Leak).

Script này ĐO THẬT 4 thí nghiệm (faster-whisper / CTranslate2 — chính con đường
chạy CPU INT8 trên Pi 5, đã chọn ở Khối 1):

  A. COLD-START vs WARM-START — nạp model mỗi lần bấm nút  vs  nạp 1 lần rồi tái dùng.
     Tách bạch thời gian "nạp model" và thời gian "suy luận" để lượng hóa hình phạt cold-start.
  B. HIỆU ỨNG WARM-UP — lần suy luận ĐẦU TIÊN sau khi nạp luôn chậm hơn các lần sau
     (cấp phát buffer nội bộ + dựng thread-pool). → cần 1 lần "chạy nháp" lúc khởi động.
  C. KIỂM TRA RÒ RỈ BỘ NHỚ — chạy pipeline warm N lần, lấy mẫu VmRSS mỗi lần,
     đo độ dốc (MB/lần). Phẳng = không rò rỉ (đạt KPI #2).
  D. TRUYỀN PCM TRONG RAM vs GHI temp.wav RA Ổ ĐĨA — đo chi phí I/O khi ghi/đọc
     audio ra ổ đĩa thật vs tmpfs (/dev/shm) vs giữ thẳng numpy trong RAM.
     → trả lời Câu 3 (part_4) và ràng buộc "không ghi temp.wav" của Phần 3 (coding).

RAM đo bằng /proc/self/status:VmRSS (thuần Python, không cần psutil).

Chạy (từ thư mục part_2_design_task, dùng venv chung):
    .venv/bin/python khoi_3/benchmark_memory.py
    .venv/bin/python khoi_3/benchmark_memory.py --presses 10 --reps 3 --leak 100
"""
import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio


# ----------------------------------------------------------------------------- helpers
def _find_repo_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "data" / "manifests").is_dir():
            return p
    raise RuntimeError("Không tìm thấy repo root (thiếu data/manifests)")


REPO_ROOT = _find_repo_root(Path(__file__).resolve())
HERE = Path(__file__).resolve().parent


def vmrss_mb() -> float:
    """RSS (Resident Set Size) hiện tại của tiến trình, đơn vị MB — RAM vật lý đang giữ."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0  # KiB -> MiB
    return -1.0


def load_rows(test_rel: str, limit: int) -> list[dict]:
    rows = [json.loads(l) for l in open(REPO_ROOT / test_rel, encoding="utf-8")]
    return rows[:limit] if limit else rows


def new_model(size: str, threads: int) -> WhisperModel:
    """Nạp model từ ĐĨA vào RAM (đây chính là chi phí cold-start mỗi lần làm)."""
    return WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=threads)


def transcribe(model: WhisperModel, audio, beam: int) -> float:
    """1 'lần bấm nút' = phiên âm 1 đoạn audio. Trả về thời gian xử lý (giây).
    Phải duyệt hết generator segments thì model mới thực sự chạy xong."""
    t0 = time.perf_counter()
    segs, _ = model.transcribe(audio, language="vi", beam_size=beam)
    _ = [s.text for s in segs]
    return time.perf_counter() - t0


# ----------------------------------------------------------------------------- A: cold vs warm
def exp_cold_vs_warm(rows, size, threads, presses, reps, beam):
    """So COLD (nạp model mỗi lần bấm) vs WARM (nạp 1 lần, tái dùng). Best-of-reps."""
    audios = [decode_audio(str(REPO_ROOT / r["audio"])) for r in rows]
    dur = [r["duration"] for r in rows]
    seq = [i % len(audios) for i in range(presses)]   # cùng chuỗi audio cho cả 2 chế độ
    audio_sec = sum(dur[i] for i in seq)

    warm_runs, cold_runs = [], []
    for _ in range(reps):
        # ---- WARM: nạp 1 lần, mỗi 'press' chỉ suy luận (load-time đo riêng bên dưới)
        m = new_model(size, threads)
        per = [transcribe(m, audios[i], beam) for i in seq]
        warm_runs.append(per)
        del m
        gc.collect()

        # ---- COLD: mỗi 'press' nạp lại model rồi mới suy luận
        loads, infers = [], []
        for i in seq:
            t0 = time.perf_counter()
            m = new_model(size, threads)
            loads.append(time.perf_counter() - t0)
            infers.append(transcribe(m, audios[i], beam))
            del m
            gc.collect()
        cold_runs.append((loads, infers))

    # đo riêng thời gian nạp model "sạch" (best-of) để báo cáo load-time chuẩn
    load_only = []
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        m = new_model(size, threads)
        load_only.append(time.perf_counter() - t0)
        del m
        gc.collect()

    # best-of-reps: lấy run có tổng thời gian nhỏ nhất
    warm_best = min(warm_runs, key=sum)
    cold_best = min(cold_runs, key=lambda lr: sum(lr[0]) + sum(lr[1]))
    cold_loads, cold_infers = cold_best

    warm_steady = statistics.mean(warm_best[1:]) if len(warm_best) > 1 else warm_best[0]
    cold_press = statistics.mean(l + i for l, i in zip(cold_loads, cold_infers))
    return {
        "presses": presses, "audio_sec_total": audio_sec,
        "model_load_sec": min(load_only),
        "warm_per_press": warm_best,
        "warm_first_press": warm_best[0],
        "warm_steady_press": warm_steady,
        "cold_loads": cold_loads,
        "cold_infers": cold_infers,
        "cold_per_press_mean": cold_press,
        "speedup_cold_over_warm": cold_press / warm_steady,
        "rtf_warm_steady": warm_steady / (audio_sec / presses),
        "rtf_cold": cold_press / (audio_sec / presses),
    }


# ----------------------------------------------------------------------------- C: memory leak
def exp_memory_leak(rows, size, threads, n_leak, beam):
    """Chạy pipeline WARM n_leak lần, lấy mẫu VmRSS mỗi lần → đo độ dốc rò rỉ."""
    audios = [decode_audio(str(REPO_ROOT / r["audio"])) for r in rows]
    gc.collect()
    rss_before = vmrss_mb()
    m = new_model(size, threads)
    rss_after_load = vmrss_mb()
    transcribe(m, audios[0], beam)              # 1 lần chạy nháp (warm-up)
    rss_after_warmup = vmrss_mb()

    series = []
    for k in range(n_leak):
        transcribe(m, audios[k % len(audios)], beam)
        series.append(vmrss_mb())

    # độ dốc tuyến tính MB/lần trên vùng ổn định (bỏ 10 lần đầu cho ổn định cấp phát)
    stable = series[10:] if len(series) > 20 else series
    xs = np.arange(len(stable))
    slope = float(np.polyfit(xs, stable, 1)[0]) if len(stable) > 2 else 0.0
    first20 = statistics.mean(series[:20])
    last20 = statistics.mean(series[-20:])
    del m
    gc.collect()
    return {
        "n_presses": n_leak,
        "rss_before_load": rss_before,
        "rss_after_load": rss_after_load,
        "rss_after_warmup": rss_after_warmup,
        "rss_first20_mean": first20,
        "rss_last20_mean": last20,
        "rss_drift_mb": last20 - first20,
        "rss_max": max(series),
        "rss_min": min(series),
        "slope_mb_per_press": slope,
        "slope_mb_per_1000": slope * 1000,
        "series_sampled": series[:: max(1, len(series) // 25)],  # ~25 điểm để vẽ
    }


# ----------------------------------------------------------------------------- D: tmpfs vs disk vs RAM
def exp_io_paths(rows, iters):
    """Đo chi phí GHI+ĐỌC mảng PCM ra: ổ đĩa thật vs tmpfs(/dev/shm) vs giữ trong RAM."""
    audio = decode_audio(str(REPO_ROOT / rows[0]["audio"]))       # float32 [-1,1]
    pcm16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    payload = pcm16.tobytes()
    size_mb = len(payload) / 1024 / 1024

    targets = {
        "disk_ssd (ổ dự án)": HERE / "_io_tmp.raw",
        "tmpfs /dev/shm (RAM)": Path("/dev/shm") / "_k3_io_tmp.raw",
    }
    out = {"payload_mb": size_mb, "iters": iters}
    for name, path in targets.items():
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            with open(path, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())          # ép xuống tầng lưu trữ (công bằng cho ổ đĩa)
            with open(path, "rb") as f:
                _ = f.read()
            ts.append((time.perf_counter() - t0) * 1000)   # ms
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        out[name] = {"ms_mean": statistics.mean(ts), "ms_median": statistics.median(ts),
                     "ms_min": min(ts), "ms_max": max(ts)}

    # in-RAM: chỉ giữ con trỏ tới mảng/bytes — KHÔNG syscall, không chạm ổ đĩa
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ref = payload            # truyền tham chiếu trong RAM
        _ = memoryview(_ref)[:1]  # chạm dữ liệu
        ts.append((time.perf_counter() - t0) * 1e6)        # µs
    out["in_RAM (numpy/bytes, 0 syscall)"] = {
        "us_mean": statistics.mean(ts), "note": "không ghi file, không fsync"}
    return out


# ----------------------------------------------------------------------------- main
def main(a):
    rows = load_rows(a.test, a.limit)
    print(f"Repo: {REPO_ROOT}")
    print(f"Dữ liệu: {len(rows)} mẫu | model=tiny int8 | cpu_threads={a.threads}\n")

    print("── A. COLD-START vs WARM-START ──────────────────────────")
    A = exp_cold_vs_warm(rows, a.model_size, a.threads, a.presses, a.reps, a.beam)
    print(f"  Thời gian NẠP model 1 lần (cold-start penalty): {A['model_load_sec']*1000:7.0f} ms")
    print(f"  WARM  — suy luận/lần (ổn định)               : {A['warm_steady_press']*1000:7.0f} ms  (RTF {A['rtf_warm_steady']:.3f})")
    print(f"  COLD  — nạp+suy luận/lần                      : {A['cold_per_press_mean']*1000:7.0f} ms  (RTF {A['rtf_cold']:.3f})")
    print(f"  → COLD chậm hơn WARM mỗi lần bấm: {A['speedup_cold_over_warm']:.1f}×\n")

    print("── B. HIỆU ỨNG WARM-UP (lần suy luận đầu vs sau) ─────────")
    print(f"  Lần suy luận ĐẦU (sau nạp): {A['warm_first_press']*1000:7.0f} ms")
    print(f"  Suy luận các lần SAU (ổn định): {A['warm_steady_press']*1000:7.0f} ms")
    print(f"  → Lần đầu chậm hơn {A['warm_first_press']/A['warm_steady_press']:.2f}× → cần 1 lần chạy nháp lúc khởi động\n")

    print("── C. KIỂM TRA RÒ RỈ BỘ NHỚ (warm, lấy mẫu VmRSS) ───────")
    C = exp_memory_leak(rows, a.model_size, a.threads, a.leak, beam=1)
    print(f"  RSS trước nạp model     : {C['rss_before_load']:7.1f} MB")
    print(f"  RSS sau nạp model       : {C['rss_after_load']:7.1f} MB")
    print(f"  RSS sau warm-up         : {C['rss_after_warmup']:7.1f} MB")
    print(f"  RSS 20 lần đầu / 20 cuối: {C['rss_first20_mean']:7.1f} / {C['rss_last20_mean']:.1f} MB")
    print(f"  Trôi (drift)            : {C['rss_drift_mb']:+7.2f} MB sau {C['n_presses']} lần")
    print(f"  Độ dốc                  : {C['slope_mb_per_press']:+.4f} MB/lần ({C['slope_mb_per_1000']:+.1f} MB / 1000 lần)\n")

    print("── D. TRUYỀN PCM: RAM vs tmpfs vs ổ đĩa ──────────────────")
    D = exp_io_paths(rows, a.io_iters)
    print(f"  Payload {D['payload_mb']:.2f} MB, {D['iters']} vòng ghi+đọc:")
    for k in ["disk_ssd (ổ dự án)", "tmpfs /dev/shm (RAM)"]:
        print(f"    {k:24}: {D[k]['ms_mean']:7.3f} ms (median {D[k]['ms_median']:.3f})")
    print(f"    {'in_RAM (0 syscall)':24}: {D['in_RAM (numpy/bytes, 0 syscall)']['us_mean']:7.3f} µs\n")

    out = HERE / "results_memory.json"
    out.write_text(json.dumps({"A_cold_vs_warm": A, "C_memory_leak": C, "D_io_paths": D,
                               "config": vars(a)}, ensure_ascii=False, indent=2))
    print(f"Đã lưu số liệu thô: {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_size", default="tiny")
    p.add_argument("--test", default="data/manifests/test.jsonl")
    p.add_argument("--limit", type=int, default=8, help="số audio dùng (cycle)")
    p.add_argument("--presses", type=int, default=10, help="số 'lần bấm nút' cho exp A")
    p.add_argument("--reps", type=int, default=3, help="lặp lấy best-of cho exp A")
    p.add_argument("--beam", type=int, default=5)
    p.add_argument("--leak", type=int, default=100, help="số lần bấm cho test rò rỉ")
    p.add_argument("--io_iters", type=int, default=50)
    p.add_argument("--threads", type=int, default=4)
    main(p.parse_args())
