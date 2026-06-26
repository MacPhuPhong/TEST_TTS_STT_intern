"""Benchmark A (QUYẾT ĐỊNH) — TÁCH BIỆT thu âm khỏi nhận diện.

Câu hỏi: khi ASR (đắt, chạy hàng trăm ms) đang bận, việc thu âm có bị NGHẼN → RƠI FRAME →
CỤT câu kế tiếp không? Đây là lý do tồn tại của Khối 2.

Dựng 1 kịch bản nhiều câu nói NGẮN, GAP 0.3s (câu sau ập tới khi ASR câu trước còn chạy),
mic real-time có đệm driver giới hạn 8 frame (256 ms). Chạy 2 thiết kế trên CÙNG kịch bản:

  • SingleThreadPipeline  — ASR INLINE (1 luồng): trong lúc ASR chạy, vòng lặp ngừng đọc mic.
  • AlwaysOnPipeline      — Producer-Consumer (2 luồng): producer luôn đọc mic, ASR song song.

Đo: frame produced/consumed/dropped, và CHIẾU các frame bị rơi lên nhãn câu nói (GT) để
tính "ASR câu sau bị cụt mất bao nhiêu ms onset".
"""
from __future__ import annotations

import glob
import json
import wave
from pathlib import Path

from audio_source import FRAME, SAMPLE_RATE, RealtimeDevice, build_timeline
from asr_worker import ASR
from pipeline import AlwaysOnPipeline, SingleThreadPipeline

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent.parent.parent / "data" / "processed"
BUFFER_FRAMES = 8                       # đệm driver 8×32ms = 256 ms


def pick_files(n: int, lo=2.5, hi=4.0) -> list[str]:
    """Chọn n file VIVOS có độ dài trong [lo,hi]s (câu ngắn → nhiều onset → rõ hiệu ứng)."""
    out = []
    for f in sorted(glob.glob(str(DATA / "*.wav"))):
        with wave.open(f) as w:
            d = w.getnframes() / w.getframerate()
        if lo <= d <= hi:
            out.append(f)
        if len(out) == n:
            break
    return out


def speech_loss_by_segment(drop_idx, segments):
    """Mỗi GT segment: bao nhiêu frame bị rơi rơi vào vùng tiếng nói của nó → ms mất."""
    rep = []
    drop_samples = [i * FRAME for i in drop_idx]
    for k, seg in enumerate(segments):
        lost = sum(1 for s in drop_samples if seg.start <= s < seg.end)
        rep.append({"utt": k, "dur_s": round((seg.end - seg.start) / SAMPLE_RATE, 2),
                    "frames_lost": lost, "ms_lost": round(lost * FRAME / SAMPLE_RATE * 1e3, 1)})
    return rep


def main():
    wavs = pick_files(6)
    tl = build_timeline(wavs, gap_sec=0.30)
    print(f"Kịch bản: {len(wavs)} câu, tổng {tl.duration:.1f}s, đệm driver {BUFFER_FRAMES} frame "
          f"({BUFFER_FRAMES*FRAME/SAMPLE_RATE*1e3:.0f} ms)\n")

    print("Nạp ASR (faster-whisper tiny INT8, 2 luồng)...")
    asr = ASR(cpu_threads=2)

    results = {"config": {"n_utt": len(wavs), "timeline_s": round(tl.duration, 2),
                          "gap_s": 0.30, "buffer_frames": BUFFER_FRAMES,
                          "asr": "faster-whisper tiny int8, 2 threads"}}

    # --- ĐƠN LUỒNG (đối chứng) ---
    print("\n[1/2] ĐƠN LUỒNG (ASR inline)...")
    dev1 = RealtimeDevice(tl.pcm, buffer_frames=BUFFER_FRAMES, record_drops=True)
    st = SingleThreadPipeline(asr)
    out1 = st.run(dev1)
    out1["speech_loss"] = speech_loss_by_segment(dev1.drop_idx, tl.segments)
    out1["total_ms_lost"] = round(dev1.dropped * FRAME / SAMPLE_RATE * 1e3, 1)
    results["single_thread"] = out1
    print(f"  produced={out1['device']['produced']} consumed={out1['device']['consumed']} "
          f"DROPPED={out1['device']['dropped']} (~{out1['total_ms_lost']} ms audio mất)")
    print(f"  buffer_max={out1['device']['buffer_max']}")

    # --- PRODUCER-CONSUMER (đúng) ---
    print("\n[2/2] PRODUCER-CONSUMER (2 luồng)...")
    dev2 = RealtimeDevice(tl.pcm, buffer_frames=BUFFER_FRAMES, record_drops=True)
    pc = AlwaysOnPipeline(asr, maxsize=16, backpressure="drop_old")
    out2 = pc.run(dev2)
    out2["speech_loss"] = speech_loss_by_segment(dev2.drop_idx, tl.segments)
    out2["total_ms_lost"] = round(dev2.dropped * FRAME / SAMPLE_RATE * 1e3, 1)
    results["producer_consumer"] = out2
    print(f"  produced={out2['device']['produced']} consumed={out2['device']['consumed']} "
          f"DROPPED={out2['device']['dropped']} (~{out2['total_ms_lost']} ms audio mất)")
    print(f"  buffer_max={out2['device']['buffer_max']} qsize_max={out2['qsize_max']}")

    # --- so sánh cụt onset từng câu ---
    print("\n=== Cụt onset theo câu (ms tiếng nói bị mất) ===")
    print(" câu |  đơn-luồng | producer-consumer")
    for a, b in zip(out1["speech_loss"], out2["speech_loss"]):
        print(f"  {a['utt']}  |   {a['ms_lost']:>6.0f} ms | {b['ms_lost']:>6.0f} ms")

    (HERE / "results_decoupling.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print("\n→ results_decoupling.json")


if __name__ == "__main__":
    main()
