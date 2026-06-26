"""BENCHMARK A — ĐỘ PHỦ ÂM VỊ: vì sao TTS tiếng Việt nhỏ ĐỌC HỎNG tiếng Anh,
và vì sao chuẩn-hoá-văn-bản chữa được — ĐO BẰNG SỐ.

Ý tưởng đo (ground-truth, không định tính):
  • Lấy phân bố âm vị mà mô hình tiếng Việt THỰC SỰ học, bằng cách phonemize
    (espeak `vi`) toàn bộ transcript VIVOS thật -> tập "âm vị tiếng Việt".
  • Một âm vị trong câu là OUT-OF-DISTRIBUTION (OOD) nếu nó KHÔNG nằm trong tập đó
    -> mô hình gần như chưa từng gặp -> phát âm méo/sai.
  • Đo trên 20 câu cảnh báo code-switching THẬT:
       A1  RAW  (đưa thẳng câu Anh-Việt vào frontend `vi`)        -> tỉ lệ OOD cao
       A2  NORM (qua text_norm.py rồi mới vào frontend `vi`)      -> tỉ lệ OOD ~0
  • Phụ: đếm âm vị mà mô hình Piper KHÔNG có id (OOV thực sự -> bị BỎ khi tổng hợp).

Kết luận kỳ vọng: chuẩn-hoá kéo tỉ lệ âm vị lệch-phân-bố từ cao về ~0, tức mọi
âm thanh sinh ra đều nằm trong "vùng" mô hình biết phát âm.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import tts_common as T
from text_norm import CodeSwitchNormalizer, TEST_SENTENCES

HERE = Path(__file__).resolve().parent
VI_DIST_LINES = 200          # phonemize toàn bộ manifest (200 câu VIVOS) -> phân bố VN
content_phonemes = T.content_phonemes        # dùng chung định nghĩa OOD


def main():
    print(f"Xây phân bố âm vị tiếng Việt thật từ {VI_DIST_LINES} câu VIVOS ...")
    vi_dist: Counter = T.vietnamese_phoneme_distribution(n_lines=VI_DIST_LINES)
    vi_set = {k for k in vi_dist if T.is_phonetic(k)}
    print(f"  -> {len(vi_set)} âm vị tiếng Việt phân biệt "
          f"(tổng {sum(vi_dist.values()):,} lượt)")

    # tập id của mô hình Piper (âm vị có id; ngoài tập này -> bị BỎ khi synth)
    tts = T.PiperTTS(intra_threads=1)
    model_inventory = set(tts.id_map.keys())

    norm = CodeSwitchNormalizer()

    rows = []
    agg = {"raw": {"tot": 0, "ood": 0, "oov": 0},
           "norm": {"tot": 0, "ood": 0, "oov": 0}}
    ood_symbols_raw: Counter = Counter()

    for s in TEST_SENTENCES:
        ph_raw = T.phonemize(s, "vi")
        norm_text = norm.normalize(s)
        ph_norm = T.phonemize(norm_text, "vi")

        cr, cn = content_phonemes(ph_raw), content_phonemes(ph_norm)
        ood_r = [c for c in cr if c not in vi_set]
        ood_n = [c for c in cn if c not in vi_set]
        oov_r = sum(1 for c in cr if c not in model_inventory)
        oov_n = sum(1 for c in cn if c not in model_inventory)
        ood_symbols_raw.update(ood_r)

        agg["raw"]["tot"] += len(cr); agg["raw"]["ood"] += len(ood_r); agg["raw"]["oov"] += oov_r
        agg["norm"]["tot"] += len(cn); agg["norm"]["ood"] += len(ood_n); agg["norm"]["oov"] += oov_n

        rows.append({
            "raw_text": s,
            "norm_text": norm_text,
            "phonemes_raw": len(cr), "ood_raw": len(ood_r),
            "ood_rate_raw_pct": round(100 * len(ood_r) / max(len(cr), 1), 1),
            "phonemes_norm": len(cn), "ood_norm": len(ood_n),
            "ood_rate_norm_pct": round(100 * len(ood_n) / max(len(cn), 1), 1),
            "ood_symbols_raw": sorted(set(ood_r)),
        })

    def rate(d):
        return round(100 * d["ood"] / max(d["tot"], 1), 2)

    summary = {
        "vi_distinct_phonemes": len(vi_set),
        "vi_phoneme_tokens": sum(vi_dist.values()),
        "model_inventory_size": len(model_inventory),
        "n_sentences": len(TEST_SENTENCES),
        "RAW": {**agg["raw"], "ood_rate_pct": rate(agg["raw"]),
                "oov_rate_pct": round(100 * agg["raw"]["oov"] / max(agg["raw"]["tot"], 1), 2)},
        "NORM": {**agg["norm"], "ood_rate_pct": rate(agg["norm"]),
                 "oov_rate_pct": round(100 * agg["norm"]["oov"] / max(agg["norm"]["tot"], 1), 2)},
        "top_ood_symbols_raw": ood_symbols_raw.most_common(15),
    }

    print("\n=== TỈ LỆ ÂM VỊ LỆCH PHÂN BỐ (OOD) ===")
    print(f"  RAW  : {summary['RAW']['ood']}/{summary['RAW']['tot']} âm vị OOD "
          f"= {summary['RAW']['ood_rate_pct']}%  | OOV (bị mô hình bỏ): "
          f"{summary['RAW']['oov_rate_pct']}%")
    print(f"  NORM : {summary['NORM']['ood']}/{summary['NORM']['tot']} âm vị OOD "
          f"= {summary['NORM']['ood_rate_pct']}%  | OOV: {summary['NORM']['oov_rate_pct']}%")
    print(f"  Âm vị OOD hay gặp nhất ở RAW (toàn là âm tiếng Anh): "
          f"{summary['top_ood_symbols_raw']}")

    out = HERE / "results_phoneme_coverage.json"
    out.write_text(json.dumps({"summary": summary, "per_sentence": rows},
                              ensure_ascii=False, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
