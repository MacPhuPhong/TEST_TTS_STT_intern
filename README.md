# Vietnamese TTS / STT Service

Hệ thống chuyển đổi 2 chiều **giọng nói ↔ văn bản** cho tiếng Việt.

- **STT (Speech-to-Text)**: chạy local bằng [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — offline, tự chủ dữ liệu.
- **TTS (Text-to-Speech)**: gọi OpenAI TTS API — đọc tiếng Việt tự nhiên, không cần GPU.
- Đóng gói qua **FastAPI** + **Docker**.

## Cấu trúc

```
app/
├── stt/transcriber.py   # audio -> text (faster-whisper)
├── tts/synthesizer.py   # text -> audio (OpenAI TTS)
├── config.py            # cấu hình từ .env
└── api.py               # FastAPI: /stt, /tts, /health
pipelines/               # tiền xử lý & training (giai đoạn sau)
data/                    # dữ liệu audio
models/                  # checkpoint fine-tune
```

## Chạy local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # rồi điền OPENAI_API_KEY
uvicorn app.api:app --reload
```

Mở http://localhost:8000/docs để thử trực tiếp (Swagger UI).

## Chạy bằng Docker

```bash
docker build -t vn-tts-stt .
docker run -p 8000:8000 --env-file .env vn-tts-stt
```

## Gọi thử API

```bash
# STT: audio -> text
curl -X POST http://localhost:8000/stt -F "file=@sample.wav"

# TTS: text -> audio
curl -X POST http://localhost:8000/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Xin chào, đây là hệ thống chuyển văn bản thành giọng nói."}' \
  --output speech.wav
```

## Lộ trình tiếp theo (theo JD)

1. **Dữ liệu**: pipeline tiền xử lý audio (resample 16kHz, VAD, normalize text) trong `pipelines/`.
2. **Fine-tune**: huấn luyện Whisper trên dữ liệu domain; đánh giá **WER/CER**.
3. **TTS local**: thay/bổ sung Coqui XTTS-v2 hoặc Piper để tự chủ hoàn toàn + clone giọng.
4. **Tích hợp LLM**: nối STT → intent detection + LLM agent → TTS thành vòng hội thoại bằng giọng nói.
5. **Production**: CI/CD, đo latency/cost, autoscale.
```
# TEST_TTS_STT_intern
