"""Đo WER/RTF các mức lượng tử GGUF (whisper.cpp): F16 vs Q8_0 vs Q5_1 vs Q4_0.

Mục tiêu của Khối 1 là CHỌN MỨC NHANH NHẤT mà ΔWER ≤ 2% -> tốc độ phải đo công bằng.
=> Mỗi model chạy TẤT CẢ file trong 1 lần gọi whisper-cli (model nạp đúng 1 lần),
   thay vì nạp lại mỗi file (kiểu cũ làm RTF bị thổi phồng, không phản ánh suy luận).

Bổ sung cho benchmark_quantization.py (đo phía CTranslate2: FP32/INT8).

Chuẩn bị whisper.cpp (build 1 lần, sau đó dùng lại):
    # Build vào /tmp/wcpp để tránh path dự án có ':' và ' ' làm vỡ GNU Make
    git clone https://github.com/ggerganov/whisper.cpp /tmp/wcpp
    cd /tmp/wcpp && cmake -B build -DWHISPER_BUILD_TESTS=OFF && cmake --build build -j4
    # Tải model
    bash models/download-ggml-model.sh tiny
    ./build/bin/quantize models/ggml-tiny.bin models/ggml-tiny-q8_0.bin q8_0
    ./build/bin/quantize models/ggml-tiny.bin models/ggml-tiny-q5_1.bin q5_1
    ./build/bin/quantize models/ggml-tiny.bin models/ggml-tiny-q4_0.bin q4_0

Chạy (từ thư mục part_2_design_task, dùng venv chung):
    .venv/bin/python khoi_1/benchmark_gguf.py --wcpp /tmp/wcpp
    # hoặc đặt biến môi trường:  export WCPP=/tmp/wcpp
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import jiwer
from benchmark_quantization import normalize, REPO_ROOT   # tái dùng

HERE = Path(__file__).resolve().parent

# ─── Cấu hình: đường dẫn thư mục whisper.cpp đã build ─────────────────────────
# Truyền --wcpp khi chạy, hoặc đặt biến môi trường:  export WCPP=/tmp/wcpp
WCPP = Path(os.getenv("WCPP", "/tmp/wcpp"))

MODELS = {
    "F16 (gốc)": "ggml-tiny.bin",
    "Q8_0": "ggml-tiny-q8_0.bin",
    "Q5_1": "ggml-tiny-q5_1.bin",
    "Q4_0": "ggml-tiny-q4_0.bin",
}
THREADS = 4


def _find_cli(wcpp: Path) -> Path:
    """Tìm whisper-cli trong thư mục build (vị trí có thể khác nhau tuỳ cmake)."""
    matches = list(wcpp.glob("build/**/whisper-cli"))
    if not matches:
        raise FileNotFoundError(
            f"Không tìm thấy whisper-cli trong {wcpp}/build/.\n"
            "Kiểm tra lại đường dẫn --wcpp hoặc biến môi trường WCPP.\n"
            "Hướng dẫn build xem phần docstring ở đầu file.")
    return matches[0]


def run_batch(cli: Path, model_path: Path, wavs: list[Path]) -> tuple[list[str], float]:
    """Chạy CẢ list file trong 1 lần gọi (model nạp 1 lần). Trả (preds, thời_gian)."""
    t0 = time.perf_counter()
    subprocess.run(
        [str(cli), "-m", str(model_path), "-l", "vi", "-nt", "-otxt",
         "-t", str(THREADS), *map(str, wavs)],
        capture_output=True, text=True)
    proc = time.perf_counter() - t0
    preds = []
    for w in wavs:                       # whisper-cli ghi <file>.wav.txt cạnh audio
        txt = Path(str(w) + ".txt")
        preds.append(normalize(txt.read_text(encoding="utf-8")) if txt.exists() else "")
        txt.unlink(missing_ok=True)      # dọn để không bẩn data/processed
    return preds, proc


def main(args):
    wcpp = Path(args.wcpp)
    cli = _find_cli(wcpp)

    test_path = REPO_ROOT / "data/manifests/test.jsonl"
    rows = [json.loads(l) for l in open(test_path, encoding="utf-8")]
    wavs = [REPO_ROOT / r["audio"] for r in rows]
    refs = [normalize(r["text"]) for r in rows]
    total_audio = sum(r["duration"] for r in rows)
    print(f"Dữ liệu: {len(rows)} mẫu | đo batch (nạp model 1 lần) | threads={THREADS}\n")

    results = {}
    mdir = wcpp / "models"
    for name, fname in MODELS.items():
        mp = mdir / fname
        if not mp.exists():
            print(f"⚠ thiếu {fname}, bỏ qua"); continue
        preds, proc = run_batch(cli, mp, wavs)
        results[name] = {
            "wer": 100 * jiwer.wer(refs, preds),
            "rtf": proc / total_audio,
            "size_mb": mp.stat().st_size / 1e6,
        }
        print(f"  {name:10} WER={results[name]['wer']:.2f}%  "
              f"RTF={results[name]['rtf']:.3f}  ({results[name]['size_mb']:.0f} MB)")

    base = "F16 (gốc)"
    bw = results[base]["wer"]
    print("\n" + "=" * 74)
    print(f"{'Mức':12}{'WER %':>9}{'ΔWER vs F16':>14}{'RTF':>9}{'Size MB':>10}{'≤2%':>8}")
    print("-" * 74)
    passing = []
    for name, r in results.items():
        d = r["wer"] - bw
        ok = name == base or d <= 2.0
        if name != base and ok:
            passing.append((name, r["rtf"]))
        mark = "—" if name == base else ("✅" if ok else "❌")
        print(f"{name:12}{r['wer']:>9.2f}{d:>+14.2f}{r['rtf']:>9.3f}{r['size_mb']:>10.0f}{mark:>8}")
    print("=" * 74)

    # CHỐT theo đúng bài toán: nhanh nhất trong nhóm ĐẠT ≤ 2%
    if passing:
        winner = min(passing, key=lambda x: x[1])
        print(f"\n→ Nhanh nhất trong nhóm đạt ≤2%: {winner[0]} (RTF {winner[1]:.3f})")

    (HERE / "results_gguf.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wcpp", default=str(WCPP),
                   help="Đường dẫn thư mục whisper.cpp đã build (mặc định từ env WCPP)")
    main(p.parse_args())
