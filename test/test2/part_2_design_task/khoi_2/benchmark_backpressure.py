"""Benchmark D — BACKPRESSURE: Queue có biên vs vô tận khi producer đẩy nhanh hơn consumer.

Tình huống đề (Phần 4 Câu 3): người nói câu quá dài KHÔNG ngắt, hoặc nhiễu khiến VAD trigger
liên tục → Thread 1 (producer) đẩy vào Queue nhanh hơn Thread 2 (ASR) xử lý. Nếu Queue VÔ TẬN
→ RAM phình → OOM (đúng tinh thần R3). Nếu chặn cứng → hệ treo.

Mô phỏng QUÁ TẢI có kiểm soát (cô lập hành vi QUEUE, không phụ thuộc ASR thật):
producer đẩy đoạn 3s (192 KB float32) đều đặn NHANH GẤP ~10× tốc độ consumer (consumer mất
`consume_ms`/đoạn). Chạy cùng thời lượng cho 3 chính sách:

  1. UNBOUNDED  (maxsize=0)            — queue giữ tất cả đoạn chưa xử lý → RAM tăng, latency phình.
  2. BOUNDED + drop_old (maxsize=8)    — đầy thì bỏ đoạn CŨ NHẤT → RAM phẳng, luôn xử lý đoạn MỚI.
  3. BOUNDED + block   (maxsize=8)     — đầy thì producer DỪNG (đẩy backpressure ngược về nguồn).

Đo: VmRSS (RAM) đầu→đỉnh, qsize đỉnh, số đoạn drop, số đoạn xử lý, và "độ cũ" (staleness =
lúc lấy ra − lúc tạo) p50/p95/max — cho thấy ảnh hưởng tới trải nghiệm (nói xong bao lâu mới phản hồi).
"""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import numpy as np

from audio_source import SAMPLE_RATE

HERE = Path(__file__).resolve().parent
SEG_SAMPLES = 3 * SAMPLE_RATE        # đoạn 3s float32 ≈ 188 KB
DURATION = 5.0                       # giây mô phỏng quá tải
PRODUCE_MS = 5.0                     # producer đẩy 1 đoạn mỗi 5 ms (≈ 200 đoạn/s)
CONSUME_MS = 20.0                    # consumer xử lý 1 đoạn mỗi 20 ms (≈ 50 đoạn/s) → producer nhanh 4×


def vmrss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return -1.0


def run_policy(policy: str, maxsize: int) -> dict:
    q: queue.Queue = queue.Queue(maxsize=maxsize)
    stop = threading.Event()
    stats = {"produced": 0, "dropped": 0, "processed": 0, "qsize_max": 0,
             "staleness_ms": [], "rss_peak": 0.0}
    rss0 = vmrss_mb()

    def producer():
        # PACED nhanh 4× consumer & LIÊN TỤC (mô phỏng nhiễu trigger liên tục / câu dài bất tận)
        i = 0
        next_t = time.perf_counter()
        while not stop.is_set():
            now = time.perf_counter()
            if now < next_t:
                time.sleep(next_t - now)
            next_t += PRODUCE_MS / 1e3
            seg = (np.zeros(SEG_SAMPLES, dtype=np.float32), time.perf_counter())
            stats["produced"] += 1
            if maxsize == 0:                         # UNBOUNDED → giữ tất cả
                q.put(seg)
            elif policy == "block":
                try:
                    q.put(seg, timeout=DURATION)     # đầy thì DỪNG (backpressure về nguồn)
                except queue.Full:
                    pass
            else:                                     # drop_old → bỏ đoạn cũ nhất
                try:
                    q.put_nowait(seg)
                except queue.Full:
                    try:
                        q.get_nowait(); stats["dropped"] += 1
                        q.put_nowait(seg)
                    except queue.Empty:
                        q.put_nowait(seg)
            stats["qsize_max"] = max(stats["qsize_max"], q.qsize())
            if i % 25 == 0:
                stats["rss_peak"] = max(stats["rss_peak"], vmrss_mb())
            i += 1
        stats["rss_peak"] = max(stats["rss_peak"], vmrss_mb())

    def consumer():
        while not stop.is_set():
            try:
                _, t_emit = q.get(timeout=0.1)
            except queue.Empty:
                continue
            stats["staleness_ms"].append((time.perf_counter() - t_emit) * 1e3)
            stats["processed"] += 1
            time.sleep(CONSUME_MS / 1e3)             # giả lập ASR bận (nhả GIL cho producer)

    pt = threading.Thread(target=producer, daemon=True)
    ct = threading.Thread(target=consumer, daemon=True)
    ct.start(); pt.start()
    time.sleep(DURATION)
    stop.set()
    pt.join(timeout=2); ct.join(timeout=2)

    st = sorted(stats["staleness_ms"])
    def pct(p):
        return round(st[min(len(st) - 1, int(len(st) * p))], 1) if st else 0.0
    return {"policy": f"{policy} (maxsize={maxsize})",
            "produced": stats["produced"], "processed": stats["processed"],
            "dropped": stats["dropped"], "qsize_max": stats["qsize_max"],
            "rss_start_mb": round(rss0, 1), "rss_peak_mb": round(stats["rss_peak"], 1),
            "rss_growth_mb": round(stats["rss_peak"] - rss0, 1),
            "staleness_p50_ms": pct(0.50), "staleness_p95_ms": pct(0.95),
            "staleness_max_ms": round(max(st), 1) if st else 0.0}


def main():
    print(f"Quá tải: producer {1000/PRODUCE_MS:.0f} đoạn/s vs consumer {1000/CONSUME_MS:.0f} đoạn/s "
          f"(chậm {PRODUCE_MS/CONSUME_MS*100:.0f}×... nghĩa là producer nhanh {CONSUME_MS/PRODUCE_MS:.0f}×), "
          f"đoạn 3s={SEG_SAMPLES*4/1024:.0f} KB, {DURATION}s\n")
    configs = [("unbounded", 0), ("drop_old", 8), ("block", 8)]
    rows = [run_policy(p, m) for p, m in configs]
    res = {"config": {"produce_per_s": 1000 / PRODUCE_MS, "consume_per_s": 1000 / CONSUME_MS,
                      "seg_kb": SEG_SAMPLES * 4 / 1024, "duration_s": DURATION}, "rows": rows}
    print(f"{'chính sách':<22}{'tạo':>6}{'xử lý':>7}{'drop':>7}{'qmax':>7}"
          f"{'RAM tăng':>10}{'cũ p50':>9}{'cũ p95':>9}{'cũ max':>9}")
    for r in rows:
        print(f"{r['policy']:<22}{r['produced']:>6}{r['processed']:>7}{r['dropped']:>7}"
              f"{r['qsize_max']:>7}{r['rss_growth_mb']:>8} MB{r['staleness_p50_ms']:>8}ms"
              f"{r['staleness_p95_ms']:>8}ms{r['staleness_max_ms']:>8}ms")
    (HERE / "results_backpressure.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print("\n→ results_backpressure.json")


if __name__ == "__main__":
    main()
