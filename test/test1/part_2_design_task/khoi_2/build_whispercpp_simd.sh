#!/bin/bash
# KHỐI 2 — Build whisper.cpp HAI biến thể để CHỨNG MINH lợi ích của SIMD:
#   (A) build-simd   : bật vector hóa native (trên x86 = AVX2/FMA; trên Pi 5 = NEON+dotprod)
#   (B) build-nosimd : tắt toàn bộ SIMD -> ggml rơi về vòng lặp vô hướng (scalar) thuần
# Cùng 1 model q8_0, đo RTF 2 bản -> thấy rõ "tận dụng tập lệnh vector" nhanh hơn bao nhiêu.
#
# Build trong SCRATCHPAD vì path dự án có ':' và ' ' làm vỡ GNU Make (giống Khối 1).
set -e
SCRATCH="/tmp/claude-1000/-media-pphong-D--AI-Engineer-Explorer-text-to-speech/813cd142-091e-4db8-ace5-7222ec2c1bdb/scratchpad"
WCPP="$SCRATCH/wcpp"
# cmake có sẵn trong venv dùng chung (part_2_design_task/.venv) -> tái dùng, khỏi cài lại
CMAKE="/media/pphong/D:/AI Engineer Explorer/text_to_speech/test/test1/part_2_design_task/.venv/bin/cmake"

echo "=== [0/6] cmake ==="; "$CMAKE" --version | head -1

echo "=== [1/6] Clone whisper.cpp (path sạch) ==="
[ -f "$WCPP/CMakeLists.txt" ] || git clone --depth 1 https://github.com/ggerganov/whisper.cpp.git "$WCPP"
cd "$WCPP"

echo "=== [2/6] Build A: build-simd (GGML_NATIVE=ON -> AVX2/FMA hoặc NEON) ==="
rm -rf build-simd
"$CMAKE" -B build-simd -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  >/tmp/k2_simd_cfg.log 2>&1
"$CMAKE" --build build-simd -j --target whisper-cli whisper-quantize \
  >/tmp/k2_simd_build.log 2>&1
echo "ok -> $(find build-simd -name whisper-cli | head -1)"

echo "=== [3/6] Build B: build-nosimd (tắt AVX/AVX2/FMA/F16C -> scalar) ==="
rm -rf build-nosimd
"$CMAKE" -B build-nosimd -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF \
  -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_SSE42=OFF -DGGML_BMI2=OFF \
  >/tmp/k2_nosimd_cfg.log 2>&1
"$CMAKE" --build build-nosimd -j --target whisper-cli \
  >/tmp/k2_nosimd_build.log 2>&1
echo "ok -> $(find build-nosimd -name whisper-cli | head -1)"

echo "=== [4/6] Tải ggml-tiny.bin (F16) ==="
[ -f models/ggml-tiny.bin ] || bash ./models/download-ggml-model.sh tiny >/tmp/k2_dl.log 2>&1
ls -la models/ggml-tiny.bin

echo "=== [5/6] Lượng tử hóa q8_0 (mức đã chọn ở Khối 1) ==="
Q="$(find build-simd -name whisper-quantize | head -1)"
[ -f models/ggml-tiny-q8_0.bin ] || "$Q" models/ggml-tiny.bin models/ggml-tiny-q8_0.bin q8_0 >/dev/null 2>&1
ls -la models/ggml-tiny-q8_0.bin

echo "=== [6/6] Cờ SIMD mà build-simd phát hiện được ==="
grep -iE "AVX|FMA|NEON|F16C|SSE" /tmp/k2_simd_cfg.log | head -20 || true
echo "WCPP_DIR=$WCPP"
echo "DONE_BUILD_K2"
