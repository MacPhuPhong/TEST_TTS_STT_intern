"""KHỐI 2 — Tối ưu hóa Backend (Inference Engine).

Trả lời bằng SỐ ĐO cho 2 câu hỏi của Khối 2:

  (1) SIMD có thật sự nhanh hơn không? -> so build-simd (AVX2/FMA, ~NEON) với
      build-nosimd (scalar thuần). Đây chính là yêu cầu "tận dụng tập lệnh vector
      ARM NEON" và ràng buộc "không dùng Python thuần chạy tuần tự".

  (2) num_threads bao nhiêu là tối ưu? Vì sao 4 luồng đôi khi CHẬM hơn 2 luồng?
      -> quét num_threads = 1,2,3,4 trên cùng model q8_0 (Pi 5 = 4 nhân, không quét >4).

Cách đo CÔNG BẰNG (giống Khối 1): mỗi cấu hình chạy CẢ list file trong 1 lần gọi
whisper-cli (model nạp đúng 1 lần) -> RTF phản ánh đúng suy luận, không tính cả I/O nạp.

Lưu ý: máy đo là x86_64 (AVX2), KHÔNG phải Pi 5 (NEON). Số RTF tuyệt đối sẽ khác trên
ARM; cái CHUYỂN ĐƯỢC sang Pi 5 là (a) SIMD nhanh hơn scalar nhiều lần, và (b) hình
dạng đường cong threads (tăng rồi bão hòa/đi xuống) — đúng bản chất memory-bound + sync.

Chuẩn bị whisper.cpp (xem hướng dẫn trong benchmark_gguf.py). Cần 2 bản build:
    cmake -B build-simd  && cmake --build build-simd  -j4          # SIMD bật
    cmake -B build-nosimd -DWHISPER_NO_AVX=ON -DWHISPER_NO_AVX2=ON -DWHISPER_NO_FMA=ON
    cmake --build build-nosimd -j4                                  # SIMD tắt

Chạy (từ thư mục part_2_design_task, dùng venv chung):
    .venv/bin/python khoi_2/benchmark_threads.py --wcpp /tmp/wcpp
    .venv/bin/python khoi_2/benchmark_threads.py --wcpp /tmp/wcpp --threads 1 2 3 4
"""


import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import jiwer

# tái dùng normalize + REPO_ROOT của Khối 1 (cùng cách chuẩn hóa -> WER so sánh được)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "khoi_1"))
from benchmark_quantization import normalize, REPO_ROOT  # noqa: E402

HERE = Path(__file__).resolve().parent

# ─── Cấu hình: đường dẫn thư mục whisper.cpp đã build ─────────────────────────
# Truyền --wcpp khi chạy, hoặc đặt biến môi trường:  export WCPP=/tmp/wcpp
WCPP = Path(os.getenv("WCPP", "/tmp/wcpp"))
CLI_SIMD = WCPP / "build-simd" / "bin" / "whisper-cli"
CLI_NOSIMD = WCPP / "build-nosimd" / "bin" / "whisper-cli"
MODEL = WCPP / "models" / "ggml-tiny-q8_0.bin"


def _resolve_cli(p: Path) -> Path:
    """bin/ có thể nằm ở build-*/bin hoặc build-*/ tùy phiên bản cmake."""
    if p.exists():
        return p
    cands = list(p.parent.parent.glob("**/whisper-cli"))
    if not cands:
        raise FileNotFoundError(f"Không thấy whisper-cli trong {p.parent.parent}")
    return cands[0]


def run_batch(cli: Path, model: Path, wavs: list[Path], threads: int) -> tuple[list[str], float]:
    """Chạy CẢ list file 1 lần gọi (model nạp 1 lần). Trả (preds, giây_xử_lý)."""
    t0 = time.perf_counter()
    subprocess.run(
        [str(cli), "-m", str(model), "-l", "vi", "-nt", "-otxt",
         "-t", str(threads), *map(str, wavs)],
        capture_output=True, text=True)
    proc = time.perf_counter() - t0
    preds = []
    for w in wavs:                       # whisper-cli ghi <file>.wav.txt cạnh audio
        txt = Path(str(w) + ".txt")
        preds.append(normalize(txt.read_text(encoding="utf-8")) if txt.exists() else "")
        txt.unlink(missing_ok=True)
    return preds, proc


def measure(cli: Path, model: Path, wavs, refs, total_audio, threads, repeats) -> dict:
    """Lấy RTF tốt nhất qua `repeats` lần (giảm nhiễu do OS scheduling)."""
    best, wer = float("inf"), None
    for _ in range(repeats):
        preds, proc = run_batch(cli, model, wavs, threads)
        rtf = proc / total_audio
        if rtf < best:
            best, wer = rtf, 100 * jiwer.wer(refs, preds)
    return {"rtf": best, "wer": wer}


def main(args):
    # cập nhật đường dẫn toàn cục nếu --wcpp được truyền
    wcpp = Path(args.wcpp)
    global WCPP, CLI_SIMD, CLI_NOSIMD, MODEL
    WCPP = wcpp
    CLI_SIMD = wcpp / "build-simd" / "bin" / "whisper-cli"
    CLI_NOSIMD = wcpp / "build-nosimd" / "bin" / "whisper-cli"
    MODEL = wcpp / "models" / "ggml-tiny-q8_0.bin"

    cli_simd = _resolve_cli(CLI_SIMD)
    rows = [json.loads(l) for l in open(REPO_ROOT / "data/manifests/test.jsonl", encoding="utf-8")]
    wavs = [REPO_ROOT / r["audio"] for r in rows]
    refs = [normalize(r["text"]) for r in rows]
    total_audio = sum(r["duration"] for r in rows)
    print(f"Dữ liệu: {len(rows)} mẫu | {total_audio:.1f}s audio | model={MODEL.name}")
    print(f"Lấy RTF tốt nhất qua {args.repeats} lần chạy/cấu hình\n")

    out = {"meta": {"n": len(rows), "audio_sec": total_audio, "machine": "x86_64 (AVX2)"}}

    # --- Phần A: SIMD on vs off (cố định 4 threads) -------------------------
    a = {}
    if args.no_simd_test:
        print("(bỏ phần A — chỉ quét threads)\n")
    else:
        print("=== A. SIMD bật vs tắt (num_threads=4) ===")
        a["simd_on (AVX2/FMA)"] = measure(cli_simd, MODEL, wavs, refs, total_audio, 4, args.repeats)
        try:
            cli_nosimd = _resolve_cli(CLI_NOSIMD)
            a["simd_off (scalar)"] = measure(cli_nosimd, MODEL, wavs, refs, total_audio, 4, args.repeats)
        except FileNotFoundError:
            print("  ⚠ build-nosimd chưa có, bỏ qua phần A.off")
        for name, r in a.items():
            print(f"  {name:22} RTF={r['rtf']:.3f}  WER={r['wer']:.2f}%")
        if len(a) == 2:
            sp = a["simd_off (scalar)"]["rtf"] / a["simd_on (AVX2/FMA)"]["rtf"]
            print(f"  -> SIMD nhanh hơn scalar ~{sp:.1f}×")
        out["simd"] = a

    # --- Phần B: quét num_threads (build-simd) ------------------------------
    print("\n=== B. Quét num_threads (build-simd) ===")
    print(f"{'threads':>8}{'RTF':>9}{'WER %':>9}{'so với t=1':>12}")
    print("-" * 38)
    b, base_rtf = {}, None
    for t in args.threads:
        r = measure(cli_simd, MODEL, wavs, refs, total_audio, t, args.repeats)
        b[t] = r
        if base_rtf is None:
            base_rtf = r["rtf"]
        speedup = base_rtf / r["rtf"]
        print(f"{t:>8}{r['rtf']:>9.3f}{r['wer']:>9.2f}{speedup:>11.2f}×")
    out["threads"] = {str(k): v for k, v in b.items()}

    best_t = min(b, key=lambda t: b[t]["rtf"])
    print("-" * 38)
    print(f"-> Nhanh nhất: num_threads={best_t} (RTF {b[best_t]['rtf']:.3f})")
    # cảnh báo hiện tượng "thêm luồng -> chậm đi"
    for t in args.threads:
        if t > best_t and b[t]["rtf"] > b[best_t]["rtf"] * 1.02:
            print(f"   chú ý: t={t} CHẬM hơn t={best_t} "
                  f"(+{100*(b[t]['rtf']/b[best_t]['rtf']-1):.0f}%) — quá điểm bão hòa")
            break

    fname = f"results_threads{('_' + args.tag) if args.tag else ''}.json"
    (HERE / fname).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nĐã lưu: {HERE/fname}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wcpp", default=str(WCPP),
                   help="Đường dẫn thư mục whisper.cpp đã build (mặc định từ env WCPP)")
    p.add_argument("--threads", nargs="+", type=int, default=[1, 2, 3, 4],
                   help="Danh sách num_threads cần quét (Pi 5 = 4 nhân, không quét >4)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tag", default="", help="Hậu tố tên file kết quả (vd: '_pi5')")
    p.add_argument("--no-simd-test", action="store_true", help="Bỏ phần A (SIMD on/off)")
    main(p.parse_args())
