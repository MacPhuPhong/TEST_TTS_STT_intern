"""KHỐI 2 — Thí nghiệm TRANH CHẤP (vì sao num_threads=4 đôi khi CHẬM hơn 2 trên Pi 5).

Giữ ĐÚNG tinh thần Pi 5: chỉ 4 nhân, chỉ quét num_threads = 1..4 (KHÔNG vượt 4).
Khác benchmark_threads.py ở chỗ: ở đây whisper KHÔNG độc chiếm 4 nhân — ta cho chạy
song song một "tải nền" (vài luồng bận CPU) ghim cùng 4 nhân, để GIẢ LẬP việc HĐH +
luồng thu âm (ALSA) + TTS cũng đang ăn CPU trên Pi 5.

Kỳ vọng:
  - hogs=0 (whisper độc chiếm): 1->4 nhanh dần, đỉnh ở 4 (giống benchmark_threads).
  - hogs=2 (2 nhân đang bận): tổng nhu cầu = num_threads + 2 luồng nền.
      * num_threads=2 -> 2+2 = 4 luồng / 4 nhân: VỪA KHÍT, whisper chạy sạch.
      * num_threads=4 -> 4+2 = 6 luồng / 4 nhân: QUÁ TẢI, các luồng whisper bị
        cướp nhịp (preempt) -> kẹt ở hàng rào đồng bộ (barrier) -> CHẬM hơn cả =2.
  => Tái hiện trung thực "4 < 2" mà vẫn num_threads <= 4.

Chạy (ghim CẢ tiến trình python vào 4 nhân để whisper-cli kế thừa affinity):
    taskset -c 0,2,4,6 .venv/bin/python khoi_2/benchmark_contention.py --wcpp /tmp/wcpp
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import jiwer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "khoi_1"))
from benchmark_quantization import normalize, REPO_ROOT  # noqa: E402
from benchmark_threads import _resolve_cli, run_batch    # noqa: E402  (chỉ import hàm, không import path)

HERE = Path(__file__).resolve().parent
CORES = "0,2,4,6"   # 4 nhân vật lý — phải khớp taskset bọc ngoài


def start_hogs(n: int, cores: str) -> list[subprocess.Popen]:
    """Bật n luồng bận CPU thuần (while :; do :; done) ghim vào `cores`."""
    procs = []
    for _ in range(n):
        procs.append(subprocess.Popen(
            ["taskset", "-c", cores, "sh", "-c", "while :; do :; done"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid))   # nhóm riêng để giết sạch cả cây con
    time.sleep(0.5)   # cho tải nền vào guồng
    return procs


def stop_hogs(procs):
    for p in procs:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def sweep(cli, model, wavs, refs, total_audio, threads, repeats, n_hogs):
    procs = start_hogs(n_hogs, CORES) if n_hogs else []
    try:
        res = {}
        for t in threads:
            best, wer = float("inf"), None
            for _ in range(repeats):
                preds, proc = run_batch(cli, model, wavs, t)
                rtf = proc / total_audio
                if rtf < best:
                    best, wer = rtf, 100 * jiwer.wer(refs, preds)
            res[t] = {"rtf": best, "wer": wer}
    finally:
        stop_hogs(procs)
    return res


def main(args):
    wcpp = Path(args.wcpp)
    model = wcpp / "models" / "ggml-tiny-q8_0.bin"
    cli = _resolve_cli(wcpp / "build-simd" / "bin" / "whisper-cli")

    rows = [json.loads(l) for l in open(REPO_ROOT / "data/manifests/test.jsonl", encoding="utf-8")]
    wavs = [REPO_ROOT / r["audio"] for r in rows]
    refs = [normalize(r["text"]) for r in rows]
    total_audio = sum(r["duration"] for r in rows)
    print(f"Dữ liệu: {len(rows)} mẫu | {total_audio:.1f}s | 4 nhân (cores {CORES}) | "
          f"num_threads 1..4 (đúng trần Pi 5)\n")

    out = {"meta": {"cores": CORES, "machine": "x86_64 ghim 4 nhân (mô phỏng Pi 5)"}}
    for n_hogs in args.hogs:
        tag = "độc chiếm 4 nhân" if n_hogs == 0 else f"{n_hogs} nhân đang bận (HĐH/audio/TTS)"
        print(f"=== Tải nền = {n_hogs}  [{tag}] ===")
        res = sweep(cli, model, wavs, refs, total_audio, args.threads, args.repeats, n_hogs)
        print(f"{'threads':>8}{'RTF':>9}{'WER %':>9}")
        print("-" * 26)
        for t, r in res.items():
            print(f"{t:>8}{r['rtf']:>9.3f}{r['wer']:>9.2f}")
        best_t = min(res, key=lambda t: res[t]["rtf"])
        print(f"-> nhanh nhất: t={best_t} (RTF {res[best_t]['rtf']:.3f})")
        # so sánh trực diện 4 vs 2
        if 2 in res and 4 in res:
            d = 100 * (res[4]["rtf"] / res[2]["rtf"] - 1)
            verdict = f"CHẬM hơn {d:+.0f}% ❌" if d > 2 else f"nhanh hơn {-d:.0f}% ✅"
            print(f"   t=4 so với t=2: {verdict}")
        print()
        out[f"hogs_{n_hogs}"] = {str(k): v for k, v in res.items()}

    (HERE / "results_contention.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"Đã lưu: {HERE/'results_contention.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wcpp", default=os.getenv("WCPP", "/tmp/wcpp"),
                   help="Đường dẫn thư mục whisper.cpp đã build (mặc định từ env WCPP)")
    p.add_argument("--threads", nargs="+", type=int, default=[1, 2, 3, 4])
    p.add_argument("--hogs", nargs="+", type=int, default=[0, 2])
    p.add_argument("--repeats", type=int, default=3)
    main(p.parse_args())
