"""KHỐI 1 — Lượng tử hóa & Chuẩn bị mô hình.

Mục tiêu của bài: chuyển Whisper-Tiny gốc (FP32) sang định dạng tối ưu cho CPU
ARM, chọn mức lượng tử hóa NHANH NHẤT mà WER không giảm quá 2% so với bản gốc.

Script này đo trực tiếp bằng faster-whisper (backend CTranslate2 — chính là con
đường chạy CPU/INT8 mà ta sẽ dùng trên Raspberry Pi 5):

  1. Chạy Whisper-Tiny ở compute_type = float32  -> đây là MỐC GỐC (baseline).
  2. Chạy lại cùng model ở compute_type = int8    -> bản đã lượng tử hóa.
  3. So WER và RTF của 2 bản, kết luận có đạt ràng buộc ΔWER ≤ 2% không.

Chạy (từ thư mục part_2_design_task, dùng venv chung):
    .venv/bin/python khoi_1/benchmark_quantization.py
    .venv/bin/python khoi_1/benchmark_quantization.py --types float32 int8 --limit 20
"""
import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

from faster_whisper import WhisperModel


def _find_repo_root(start: Path) -> Path:
    """Đi ngược lên thư mục cha tới khi gặp data/manifests (bền vững dù đổi vị trí folder)."""
    for p in [start, *start.parents]:
        if (p / "data" / "manifests").is_dir():
            return p
    raise RuntimeError("Không tìm thấy repo root (thiếu data/manifests)")


REPO_ROOT = _find_repo_root(Path(__file__).resolve())


def normalize(text: str) -> str:
    """Chuẩn hóa để so WER công bằng: NFC, lowercase, bỏ dấu câu, gộp khoảng trắng.

    Tham chiếu trong manifest đã ở dạng thường, không dấu câu — nên ta đưa output
    của model về cùng dạng, tránh bị tính sai chỉ vì dấu chấm / viết hoa.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\wàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def evaluate(model: WhisperModel, rows: list[dict]) -> dict:
    """Phiên âm toàn bộ mẫu, trả về WER (%) và RTF."""
    import jiwer

    preds, refs = [], []
    total_audio, total_proc = 0.0, 0.0

    for r in rows:
        audio_path = REPO_ROOT / r["audio"]
        t0 = time.perf_counter()
        segments, _ = model.transcribe(str(audio_path), language="vi", beam_size=5)
        hyp = " ".join(seg.text for seg in segments)   # generator -> phải duyệt hết
        total_proc += time.perf_counter() - t0
        total_audio += r["duration"]

        preds.append(normalize(hyp))
        refs.append(normalize(r["text"]))

    return {
        "wer": 100 * jiwer.wer(refs, preds),
        "rtf": total_proc / total_audio,          # < 1 nghĩa là nhanh hơn thời gian thực
        "proc_sec": total_proc,
        "audio_sec": total_audio,
        "preds": preds,
        "refs": refs,
    }


def main(args):
    test_path = REPO_ROOT / args.test
    rows = [json.loads(l) for l in open(test_path, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    print(f"Dữ liệu: {len(rows)} mẫu từ {args.test}\n")

    results = {}
    skipped = {}
    for ctype in args.types:
        print(f"→ Nạp Whisper-{args.model_size} (compute_type={ctype}) ...")
        try:
            model = WhisperModel(args.model_size, device="cpu", compute_type=ctype)
        except ValueError as e:
            skipped[ctype] = str(e).split(".")[0]
            print(f"   ⚠ Bỏ qua: CPU này không hỗ trợ {ctype} (tính số thực 16-bit cần GPU/ARM).\n")
            continue
        res = evaluate(model, rows)
        results[ctype] = res
        print(f"   WER={res['wer']:.2f}%  RTF={res['rtf']:.3f}  "
              f"({res['proc_sec']:.1f}s xử lý / {res['audio_sec']:.1f}s audio)\n")

    # --- Bảng so sánh, lấy float32 làm mốc gốc nếu có ---
    baseline = "float32" if "float32" in results else args.types[0]
    base_wer = results[baseline]["wer"]
    print("=" * 64)
    print(f"{'compute_type':14}{'WER %':>9}{'ΔWER vs gốc':>14}{'RTF':>9}{'Đạt ≤2%':>10}")
    print("-" * 64)
    for ctype, res in results.items():
        d = res["wer"] - base_wer
        ok = "—" if ctype == baseline else ("✅" if d <= 2.0 else "❌")
        print(f"{ctype:14}{res['wer']:>9.2f}{d:>+14.2f}{res['rtf']:>9.3f}{ok:>10}")
    for ctype in skipped:
        print(f"{ctype:14}{'— (CPU không hỗ trợ)':>42}")
    print("=" * 64)

    speedup = results[baseline]["rtf"] / results.get("int8", results[baseline])["rtf"]
    if "int8" in results and baseline != "int8":
        print(f"\nINT8 nhanh hơn FP32 ~{speedup:.2f}× trên CPU này.")

    # Lưu lại chi tiết để giải trình
    out = Path(__file__).resolve().parent / "results.json"
    out.write_text(json.dumps(
        {c: {k: v for k, v in r.items() if k not in ("preds", "refs")} for c, r in results.items()}
        | {"detail": {c: list(zip(r["refs"], r["preds"])) for c, r in results.items()}},
        ensure_ascii=False, indent=2))
    print(f"\nĐã lưu chi tiết: {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_size", default="tiny")
    p.add_argument("--types", nargs="+", default=["float32", "int8"])
    p.add_argument("--test", default="data/manifests/test.jsonl")
    p.add_argument("--limit", type=int, default=0, help="0 = dùng hết")
    main(p.parse_args())
