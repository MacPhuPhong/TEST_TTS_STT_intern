"""BENCHMARK B — CHI PHÍ CPU của tầng chuẩn-hoá so với suy luận TTS.

Câu hỏi giải trình số 1 yêu cầu phân tích TỐC ĐỘ XỬ LÝ CPU của giải pháp. Ta đo:

  B1  Độ trễ & thông lượng của text_norm.normalize() — best-of-3, nhiều vòng lặp,
      ghim 1 nhân. Kỳ vọng: vài CHỤC micro-giây/câu -> ~0 chi phí.
  B2  RTF thật của Piper TTS trên CPU (1 luồng) cho cùng các câu (đã normalize).
  B3  TỈ LỆ chi phí: thời_gian_normalize / thời_gian_synth -> chứng minh tầng
      chuẩn-hoá là phần TRĂM-NGÀN không đáng kể của tổng pipeline.

Vì sao quan trọng: đây là bằng chứng cho luận điểm "xử lý ở tầng text-norm gần
như miễn phí về CPU", củng cố lựa chọn rule/lexicon thay vì phình mô hình.
"""
from __future__ import annotations

import json
import statistics as st
import time
from pathlib import Path

import numpy as np

import tts_common as T
from text_norm import CodeSwitchNormalizer, TEST_SENTENCES

HERE = Path(__file__).resolve().parent
REPEAT = 2000          # số lần normalize mỗi câu để đo ổn định
BEST_OF = 3


def bench_normalizer() -> dict:
    norm = CodeSwitchNormalizer()
    # warm-up (nạp regex, JIT cache của Python)
    for s in TEST_SENTENCES:
        norm.normalize(s)

    per_sentence = []
    all_us = []
    for s in TEST_SENTENCES:
        times = []
        for _ in range(BEST_OF):
            t0 = time.perf_counter_ns()
            for _ in range(REPEAT):
                norm.normalize(s)
            times.append((time.perf_counter_ns() - t0) / REPEAT / 1000.0)  # µs/câu
        us = min(times)
        all_us.append(us)
        per_sentence.append({"text": s, "chars": len(s), "us_per_call": round(us, 2)})

    return {
        "repeat_per_sentence": REPEAT,
        "best_of": BEST_OF,
        "median_us_per_sentence": round(st.median(all_us), 2),
        "mean_us_per_sentence": round(st.mean(all_us), 2),
        "max_us_per_sentence": round(max(all_us), 2),
        "throughput_sentences_per_sec": int(1e6 / st.mean(all_us)),
        "per_sentence": per_sentence,
    }


def bench_tts() -> dict:
    tts = T.PiperTTS(intra_threads=1)
    norm = CodeSwitchNormalizer()
    # warm-up suy luận (lần đầu nạp graph)
    tts.synth("khởi động")

    rows = []
    tot_wall = tot_audio = 0.0
    for s in TEST_SENTENCES:
        text = norm.normalize(s)
        ph = T.phonemize(text, "vi")
        best = 1e9
        wav = None
        for _ in range(BEST_OF):
            t0 = time.perf_counter()
            wav, _ = tts.synth_from_phonemes(ph)
            dt = time.perf_counter() - t0
            best = min(best, dt)
        audio_s = len(wav) / tts.sample_rate
        tot_wall += best
        tot_audio += audio_s
        rows.append({"text": s, "synth_ms": round(best * 1000, 1),
                     "audio_s": round(audio_s, 2), "rtf": round(best / audio_s, 3)})
    return {
        "best_of": BEST_OF,
        "total_synth_s": round(tot_wall, 3),
        "total_audio_s": round(tot_audio, 2),
        "mean_synth_ms_per_sentence": round(tot_wall / len(TEST_SENTENCES) * 1000, 1),
        "overall_rtf": round(tot_wall / tot_audio, 3),
        "per_sentence": rows,
    }


def main():
    print(f"B1 — đo CPU normalize() ({REPEAT}×/câu, best-of-{BEST_OF}, 1 nhân) ...")
    nb = bench_normalizer()
    print(f"   trung vị {nb['median_us_per_sentence']} µs/câu | "
          f"max {nb['max_us_per_sentence']} µs | "
          f"thông lượng {nb['throughput_sentences_per_sec']:,} câu/giây")

    print(f"B2 — đo RTF Piper TTS (1 luồng, best-of-{BEST_OF}) ...")
    tb = bench_tts()
    print(f"   {tb['mean_synth_ms_per_sentence']} ms/câu | RTF tổng {tb['overall_rtf']}")

    ratio = nb["mean_us_per_sentence"] / 1000.0 / tb["mean_synth_ms_per_sentence"]
    synth_over_norm = int(1 / ratio) if ratio > 0 else 0
    print(f"B3 — TỈ LỆ chi phí normalize / synth = {ratio*100:.4f}%  "
          f"(≈ 1/{synth_over_norm:,} thời gian suy luận)")

    out = HERE / "results_norm_cpu.json"
    out.write_text(json.dumps({
        "normalizer": nb, "tts": tb,
        "norm_over_synth_pct": round(ratio * 100, 4),
        "synth_over_norm_x": synth_over_norm,
    }, ensure_ascii=False, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
