"""BENCHMARK C — "PHÌNH MÔ HÌNH": từ điển tiếng Anh ĐẦY ĐỦ tốn bao nhiêu so với
bảng luật CHỦ ĐÍCH của ta. Đo bằng byte thật.

Đề ràng buộc: mô hình TTS < 100M tham số, KHÔNG được nhúng "từ điển tiếng Anh
khổng lồ" làm phình model. Ta định lượng "khổng lồ" là bao nhiêu:

  C1  CMUdict — từ điển phát âm tiếng Anh chuẩn (dữ liệu): ~135k từ, ~3.6 MB.
  C2  espeak-ng en_dict — engine luật + ngoại lệ tiếng Anh (đã biên dịch): ~168 KB.
  C3  Bảng luật của ta (ENGLISH_LEXICON + LETTER_VI + UNITS) — vài KB, ~vài chục mục.

So sánh tỉ lệ. Kèm luận điểm: muốn mô hình ÂM HỌC phát âm đúng âm vị tiếng Anh
còn phải HUẤN LUYỆN LẠI trên dữ liệu song ngữ (xem Exp A: các âm /ɹ/,/θ/,/æ/...
nằm ngoài phân bố tiếng Việt) -> tốn hơn nhiều so với sửa ở tầng văn bản.
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import espeakng_loader

import text_norm as TN

HERE = Path(__file__).resolve().parent
CMU_URL = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"
CMU_CACHE = Path("/tmp/cmudict.dict")          # KHÔNG lưu vào repo (file 3.6MB)


def measure_cmudict() -> dict:
    if not CMU_CACHE.exists():
        try:
            data = urllib.request.urlopen(CMU_URL, timeout=30).read()
            CMU_CACHE.write_bytes(data)
        except Exception as e:
            return {"available": False, "error": repr(e)[:120]}
    data = CMU_CACHE.read_bytes()
    n = sum(1 for l in data.decode("utf-8", "ignore").splitlines()
            if l and not l.startswith(";;;"))
    return {"available": True, "bytes": len(data), "entries": n,
            "source": "cmusphinx/cmudict (chuẩn G2P tiếng Anh)"}


def measure_espeak() -> dict:
    dp = espeakng_loader.get_data_path()
    out = {}
    for name in ("en_dict", "vi_dict"):
        p = os.path.join(dp, name)
        out[name] = os.path.getsize(p) if os.path.exists(p) else None
    return out


def measure_rule_table() -> dict:
    # serialize đúng các bảng luật ta thật sự nhúng
    blob = json.dumps({
        "ENGLISH_LEXICON": TN.ENGLISH_LEXICON,
        "LETTER_VI": TN.LETTER_VI,
        "UNITS": TN.UNITS,
    }, ensure_ascii=False)
    n_entries = len(TN.ENGLISH_LEXICON) + len(TN.LETTER_VI) + len(TN.UNITS)
    return {
        "bytes_utf8": len(blob.encode("utf-8")),
        "entries_total": n_entries,
        "english_lexicon_entries": len(TN.ENGLISH_LEXICON),
        "letter_table_entries": len(TN.LETTER_VI),
        "unit_table_entries": len(TN.UNITS),
    }


def main():
    cmu = measure_cmudict()
    esp = measure_espeak()
    rule = measure_rule_table()

    print("=== KÍCH THƯỚC TÀI NGUYÊN PHÁT ÂM TIẾNG ANH ===")
    if cmu["available"]:
        print(f"  CMUdict (dữ liệu chuẩn) : {cmu['bytes']:,} B "
              f"(~{cmu['bytes']/1e6:.2f} MB), {cmu['entries']:,} từ")
    print(f"  espeak-ng en_dict       : {esp['en_dict']:,} B "
          f"(~{esp['en_dict']/1024:.0f} KB) — engine luật+ngoại lệ")
    print(f"  espeak-ng vi_dict       : {esp['vi_dict']:,} B (tham chiếu)")
    print(f"  >> BẢNG LUẬT CỦA TA      : {rule['bytes_utf8']:,} B "
          f"(~{rule['bytes_utf8']/1024:.1f} KB), {rule['entries_total']} mục")

    out = {"cmudict": cmu, "espeak": esp, "rule_table": rule}
    if cmu["available"]:
        out["ratio_cmudict_over_ruletable"] = round(cmu["bytes"] / rule["bytes_utf8"], 1)
        print(f"\n  CMUdict LỚN GẤP ~{out['ratio_cmudict_over_ruletable']:,.0f}× bảng luật của ta.")
    out["ratio_espeak_en_over_ruletable"] = round(esp["en_dict"] / rule["bytes_utf8"], 1)
    print(f"  espeak en_dict lớn gấp ~{out['ratio_espeak_en_over_ruletable']:.0f}× bảng luật.")

    (HERE / "results_dict_size.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n-> {HERE / 'results_dict_size.json'}")


if __name__ == "__main__":
    main()
