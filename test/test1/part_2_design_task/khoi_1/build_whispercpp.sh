#!/bin/bash
# Build whisper.cpp trong SCRATCHPAD (đường dẫn sạch) vì path dự án có ':' và ' '
# làm vỡ GNU Make. Sản phẩm: whisper-cli + các model ggml-tiny-*.bin nằm trong scratch.
set -e
SCRATCH="/tmp/claude-1000/-media-pphong-D--AI-Engineer-Explorer-text-to-speech/ce0a12a3-2570-4185-b9eb-4ced94613993/scratchpad"
WCPP="$SCRATCH/wcpp"

echo "=== [0/5] cmake sạch (venv trong scratch) ==="
[ -x "$SCRATCH/tools/bin/cmake" ] || { python3 -m venv "$SCRATCH/tools"; "$SCRATCH/tools/bin/pip" install -q cmake; }
CMAKE="$SCRATCH/tools/bin/cmake"
"$CMAKE" --version | head -1

echo "=== [1/5] Clone whisper.cpp vào scratch (path sạch, không ':'/' ') ==="
[ -f "$WCPP/CMakeLists.txt" ] || git clone --depth 1 https://github.com/ggerganov/whisper.cpp.git "$WCPP"
rm -rf "$WCPP/build"
cd "$WCPP"

echo "=== [2/5] Cấu hình + build (target whisper-cli, whisper-quantize) ==="
"$CMAKE" -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON >/tmp/wcpp_cfg.log 2>&1
"$CMAKE" --build build -j --target whisper-cli whisper-quantize >/tmp/wcpp_build.log 2>&1
echo "ok -> $(find build -name whisper-cli -o -name whisper-quantize | tr '\n' ' ')"

echo "=== [3/5] Tải ggml-tiny.bin (F16) ==="
bash ./models/download-ggml-model.sh tiny >/tmp/wcpp_dl.log 2>&1
ls -la models/ggml-tiny.bin

echo "=== [4/5] Lượng tử hóa q8_0 / q5_1 / q4_0 ==="
Q="$(find build -name whisper-quantize | head -1)"
for lvl in q8_0 q5_1 q4_0; do
  "$Q" models/ggml-tiny.bin "models/ggml-tiny-$lvl.bin" "$lvl" >/dev/null 2>&1
  echo "  -> ggml-tiny-$lvl.bin"
done

echo "=== [5/5] Kích thước model ==="
find models -name 'ggml-tiny*.bin' -printf '%10s  %f\n' | sort -k2
echo "WCPP_DIR=$WCPP"
echo "DONE_BUILD"
