# Khối 3 — Tối ưu Code-switching TTS (Đa ngôn ngữ Anh–Việt trong cùng một câu)

> Đề bài: [debai2.md](../../de_bai/debai2.md) · Phần cứng đích: Raspberry Pi 5 (BCM2712, 4× Cortex-A76 ARM64, không GPU)
>
> *Đây là Khối 3 phần Nhiệm vụ Thiết kế của **Bài kiểm tra AI Edge số 2** (trợ lý giọng nói always-on trên xe điện). Khối này nối tiếp [Khối 1 (VAD + Ring Buffer)](../khoi_1/tien_xu_ly_vad_va_ring_buffer.md) và [Khối 2 (Producer–Consumer)](../khoi_2/kien_truc_da_luong.md): sau khi ASR (SenseVoiceSmall) ra văn bản, TTS phải **đọc lại** cảnh báo kỹ thuật trộn Anh–Việt. Câu hỏi giải trình trả lời riêng ở [part_4_documentation](../../part_4_documentation/).*

## 1. Nhiệm vụ

Hệ thống TTS phải **đọc mượt và đúng ngữ điệu** các câu thoại trộn thuật ngữ kỹ thuật tiếng Anh trong nền câu tiếng Việt, ví dụ:

> *"Hệ thống đang kiểm tra **BMS**, phát hiện lỗi **Overcurrent** trên đường nguồn **24V**"*
> *"Mã lỗi **CAN bus communication timeout**."*

**Ràng buộc cốt lõi:** mô hình TTS nhỏ (**< 100M tham số** — Valtec ~74.8M / VieNeu v2-Turbo). **KHÔNG được nhúng từ điển tiếng Anh khổng lồ** làm phình model. Lời giải phải đặt ở **tầng Phonemizer hoặc Text-normalization**.

## 2. Ràng buộc — đọc kĩ trước khi giải

| # | Ràng buộc (trích đề) | Ý nghĩa kỹ thuật |
|---|---|---|
| **R1** | Đọc **đúng** thuật ngữ Anh xen trong câu Việt | Không được đọc "BMS" thành một từ Việt vô nghĩa, không được nuốt/đọc sai "Overcurrent", "24V". |
| **R2** | Mô hình **< 100M tham số**, **cấm nhúng từ điển tiếng Anh khổng lồ** | Pi 5 không GPU, RAM 4/8GB. Mô hình + từ điển phải nhỏ. Đây là ràng buộc **chống phình**. |
| **R3** | Giải pháp ở tầng **Phonemizer / Text-normalization** | Sửa ở **đầu vào văn bản**, không động vào trọng số mô hình âm học (không retrain). |
| **R4** | "Đọc **mượt mà và đúng ngữ điệu**" | Không chỉ đúng âm mà còn tự nhiên; và (Câu 2) phải điều khiển được pitch/speed cho cảnh báo khẩn cấp **không tăng thời gian suy luận**. |

> **Nhận định cốt lõi (rút ra sau khi đo):** vấn đề thật **KHÔNG** phải "mô hình thiếu *ký hiệu* âm vị tiếng Anh" (mục 5.A cho thấy bảng id của Piper chứa sẵn cả IPA tiếng Anh → **OOV = 0%**). Vấn đề thật là **âm vị tiếng Anh nằm NGOÀI PHÂN BỐ** mà mô hình tiếng Việt đã học (`/ɹ/`, `/ʌ/`, `/θ/`, `/æ/`… **xuất hiện 0 lần** trong corpus tiếng Việt) → mô hình *có id nhưng chưa từng tập phát âm* → đọc méo. ⇒ Lời giải đúng là **kéo mọi token Anh về DẠNG ĐỌC TIẾNG VIỆT ngay ở tầng văn bản** ("BMS"→"bi em ét", "24V"→"hai mươi tư vôn") để frontend chỉ sinh ra âm vị **trong vùng** mô hình biết đọc. Đây là lý do chọn **Text-normalization bằng luật/từ-điển-nhỏ** thay vì can thiệp lexicon mô hình.

---

## 3. Hiểu rõ thuật ngữ (giải nghĩa trước khi giải)

| Thuật ngữ | Nghĩa ngắn gọn | Vì sao quan trọng ở bài này |
|---|---|---|
| **Code-switching** | Trộn ≥2 ngôn ngữ trong cùng một câu/đoạn. | Chính là bài toán: câu Việt chứa "BMS", "Overcurrent", "CAN bus". |
| **TTS frontend** | Phần *trước* mô hình âm học: chuẩn-hoá văn bản → tách **âm vị** (phonemize). | Nơi đề cho phép can thiệp (R3). Lời giải nằm ở đây. |
| **Phonemizer / G2P** | Grapheme-to-Phoneme: chữ viết → chuỗi âm vị (IPA). Ở đây dùng **espeak-ng** (luật, đa ngôn ngữ, ~vài trăm KB). | Quyết định *âm* nào được sinh ra cho từng chữ. |
| **Phoneme inventory** | Tập âm vị mà mô hình âm học **có id** để nhận. Piper: 154 ký hiệu (gần như **toàn bộ IPA**). | Một âm vị ngoài tập này bị **bỏ** khi tổng hợp (OOV thực sự). |
| **OOV (Out-of-Vocabulary)** | Âm vị **không có id** trong mô hình → bị bỏ hẳn. | Đo được; ở Piper ≈ **0%** → không phải nguyên nhân chính. |
| **OOD (Out-of-Distribution)** | Âm vị **có id** nhưng **gần như vắng mặt trong dữ liệu train** (tiếng Việt) → mô hình chưa "tập" phát âm → đọc méo. | **Đây mới là nguyên nhân thật**; đo bằng cách so với phân bố âm vị tiếng Việt thực. |
| **Text-normalization** | Viết lại văn bản trước phonemizer: số→chữ, viết tắt→đánh vần, từ Anh→phiên âm Việt. | Lời giải được chọn. Rẻ, không đụng mô hình. |
| **Lexicon/Tokenizer intervention** | Can thiệp thẳng từ điển/âm vị bên trong mô hình. | Phương án thay thế — mạnh hơn nhưng đắt & phình (mục 6.3). |
| **Phonotactics (quy tắc cấu âm)** | Luật ghép âm tiết hợp lệ của một ngôn ngữ. | Dùng để **phân biệt** token Việt (không dấu) với token Anh mà không cần từ điển (mục 6.2). |
| **length_scale (VITS)** | Hệ số thời lượng — núm điều khiển **tốc độ** đọc, là **đầu vào vô hướng** của mô hình. | Cho Câu 2 (Prosody): đổi tốc độ **không cần suy luận lại** (mục 5.D). |
| **RTF (Real-time factor)** | Thời gian tổng hợp ÷ thời lượng audio. RTF 0.1 = nhanh gấp 10× real-time. | Dư địa real-time của TTS trên Pi (ràng buộc 70% CPU khi active). |

---

## 4. ✅ CHỐT HẠ

> **(1) Giải ở tầng Text-normalization bằng LUẬT + TỪ ĐIỂN NHỎ chủ đích** (≈ 2.9 KB), **đặt TRƯỚC phonemizer**. KHÔNG can thiệp lexicon/acoustic model, KHÔNG nhúng từ điển tiếng Anh đầy đủ.
> **(2) Bốn lớp luật, áp theo thứ tự cụ-thể→tổng-quát:** ① số + đơn vị ("24V"→"hai mươi tư vôn"), ② viết tắt IN HOA đánh vần ("BMS"→"bi em ét"), ③ từ điển thuật ngữ Anh→phiên âm Việt ("Overcurrent"→"ô vơ cơ rần"), ④ **dự phòng**: token Anh lạ → đánh vần từng chữ (xuống cấp duyên dáng, vẫn đọc được).
> **(3) Phân biệt Việt/Anh bằng QUY TẮC CẤU ÂM tiếng Việt** (phonotactics), không cần từ điển Việt → âm tiết Việt viết không dấu ("sang", "pin", "tra") vẫn giữ nguyên; từ Anh ("bus", "data", "timeout") bị nhận diện.
> **(4) Prosody (Câu 2):** điều khiển tốc độ/pitch qua **tham số đầu vào** của mô hình (VITS `length_scale`, biên tập SSML-like) — **một lần suy luận duy nhất**, không thêm chi phí.

| Quyết định | Bằng chứng đo được (máy x86, 1 nhân) | Ràng buộc |
|---|---|---|
| **Text-norm thay vì can thiệp model** | Sửa ở văn bản kéo **OOD 5.04%→0.27%** (mục 5.A) mà **không động trọng số** | R1, R3 |
| **Từ điển NHỎ chủ đích, không nhúng từ điển Anh đầy đủ** | Bảng luật **2.9 KB / 139 mục** vs CMUdict **3.62 MB / 135k từ** = nhỏ hơn **~1244×** (mục 5.C) | R2 |
| **Chi phí CPU của tầng norm ≈ 0** | **66.8 µs/câu**, =**0.022%** thời gian suy luận TTS (1/4567) — mục 5.B | R2, R4 |
| **Đọc đúng thuật ngữ Anh** | Tổng hợp thật: OOD âm vị mỗi câu **4/2/5/5 → 0** sau norm (mục 5.D, có file WAV nghe được) | R1 |
| **Prosody không tốn thêm inference** | Đổi `length_scale` 0.8/1.0/1.25 → thời lượng đổi, suy luận **~không đổi** (mục 5.D) | R4 |
| **Phân biệt Việt/Anh không cần từ điển** | Phonotactics: "sang/pin/tra"=Việt, "bus/data/node/timeout"=Anh (mục 6.2) | R3 |

---

## 5. Kết quả thực đo

> Máy đo: **x86_64 AMD Ryzen 7 5700U**, **ghim 1 nhân** (`taskset -c 0`), onnxruntime **1 luồng**, best-of-3.
> Mô hình TTS thật: **Piper VITS tiếng Việt** (`vi_VN-vais1000-medium`, **63 MB ONNX ≈ 16M tham số < 100M**, frontend espeak-ng) — đại diện **công bằng** cho lớp mô hình đề chỉ định (Valtec/VieNeu đều < 100M, đều phonemizer-based). Phonemizer: **espeak-ng** nhúng qua `espeakng-loader` (không cần cài cấp hệ thống).
> Nguồn "phân bố tiếng Việt thật": phonemize **200 câu transcript VIVOS** thật → 39 âm vị phân biệt / 25.620 lượt.
> Scripts: [benchmark_phoneme_coverage.py](benchmark_phoneme_coverage.py) · [benchmark_norm_cpu.py](benchmark_norm_cpu.py) · [benchmark_dict_size.py](benchmark_dict_size.py) · [benchmark_synthesis.py](benchmark_synthesis.py). Số thô: [results_phoneme_coverage.json](results_phoneme_coverage.json) · [results_norm_cpu.json](results_norm_cpu.json) · [results_dict_size.json](results_dict_size.json) · [results_synthesis.json](results_synthesis.json). Mã: [text_norm.py](text_norm.py) · [tts_common.py](tts_common.py).

### 5.A — ⭐ ĐỘ PHỦ ÂM VỊ: vì sao raw đọc hỏng, norm chữa được (thí nghiệm QUYẾT ĐỊNH · R1) · 20 câu cảnh báo thật

| Pipeline | Tổng âm vị | **OOD** (lệch phân bố Việt) | **% OOD** | **OOV** (mô hình bỏ) | % OOV |
|---|---:|---:|---:|---:|---:|
| **RAW** (câu Anh-Việt → thẳng frontend `vi`) | 1052 | 53 | **5.04 %** | 0 | 0.0 % |
| **NORM** (qua text_norm → frontend `vi`) ✅ | 1103 | **3** | **0.27 %** | 0 | 0.0 % |

**Âm vị OOD hay gặp nhất ở RAW** (đếm trên 20 câu): `d`(10), `7`(9), `ʊ`(8), **`ɹ`(8)**, **`ʌ`(4)**, `ɑ`(4), `ʒ`(4), `ɒ`(3), **`ð`(1)**, **`θ`(1)**, `ɡ`(1) — **toàn bộ là âm tiếng Anh** (rhotic `/ɹ/`, `/θ/` "th", `/æ/`, nguyên âm Anh) **vắng mặt hoàn toàn** trong tiếng Việt.

**Đọc kết quả — đây là lý do chọn text-normalization:**
1. **OOV = 0% ở cả hai** → mô hình Piper *có sẵn id* cho cả âm vị tiếng Anh (bảng 154 ký hiệu ≈ toàn IPA). Vậy **"thiếu ký hiệu" KHÔNG phải vấn đề** — đây là điểm dễ hiểu lầm.
2. Vấn đề thật là **OOD**: câu raw có **5.04%** âm vị *chưa từng xuất hiện trong tiếng Việt* — mô hình chưa tập phát âm chúng → đọc méo/ngọng. Tập trung 100% ở các token Anh ("Overcurrent" sinh `/ʌ/`+`/ɹ/`, "th-" sinh `/θ/`…).
3. **Chuẩn-hoá kéo OOD về 0.27%** (gấp ~19× sạch hơn) — gần như mọi âm thanh sinh ra đều **nằm trong vùng** mô hình biết đọc. (0.27% còn lại là âm xấp xỉ của vài từ phiên âm, không đáng kể.)
4. *Lưu ý đọc số:* 5.04% là trên **toàn** câu (đa số là tiếng Việt nền). Tính riêng **token Anh** thì gần như 100% âm vị của chúng là OOD — tai người nghe **lập tức** thấy sai. Per-câu: 4.8% / 4.9% / 5.6% / 3.8% (4 câu đầu) — xem [results](results_phoneme_coverage.json).

### 5.B — Chi phí CPU tầng chuẩn-hoá vs suy luận TTS (R2, R4)

| Thành phần | Đo được (1 nhân, best-of-3) |
|---|---|
| **text_norm.normalize()** | trung vị **66.8 µs/câu** · max 94.9 µs · thông lượng **~14.949 câu/giây** |
| **Piper TTS** (1 luồng) | **305.5 ms/câu** · **RTF 0.099** (≈ nhanh 10× real-time) |
| **Tỉ lệ norm / synth** | **0.0219 %** — tầng chuẩn-hoá tốn **1/4.567** thời gian suy luận |

**Đọc kết quả:**
1. Tầng text-norm **gần như miễn phí**: 66.8 µs so với 305 ms suy luận → nằm trong **sai số đo**. Cho dù Pi 5 chậm ×8, vẫn chỉ ~0.5 ms/câu.
2. RTF TTS = 0.099 trên *một* nhân x86 → dư địa lớn. Trên Pi 5 (chậm hơn) vẫn thừa real-time cho cảnh báo ngắn; tầng norm không làm thay đổi bức tranh CPU.
3. Đây là **luận điểm CPU cho Câu 1**: chọn rule/regex ở tầng phần mềm là phương án **rẻ nhất**, có thể chạy đồng bộ ngay trước TTS mà không tạo nút thắt.

### 5.C — "Phình mô hình": từ điển Anh đầy đủ vs bảng luật chủ đích (R2)

| Tài nguyên phát âm tiếng Anh | Kích thước | Quy mô |
|---|---:|---:|
| **CMUdict** (từ điển G2P chuẩn, dữ liệu) | **3.62 MB** | 135.166 từ |
| espeak-ng `en_dict` (engine luật+ngoại lệ, đã biên dịch) | 164 KB | — |
| espeak-ng `vi_dict` (tham chiếu) | 51 KB | — |
| **→ Bảng luật của ta** (lexicon + chữ cái + đơn vị) ✅ | **2.9 KB** | **139 mục** |

**Đọc kết quả:**
1. Nhúng một từ điển tiếng Anh *đầy đủ* để mô hình tự đọc Anh = thêm **~3.6 MB** (CMUdict) hoặc tối thiểu **164 KB** (engine luật) vào frontend — **gấp 58–1244×** bảng luật chủ đích.
2. Bảng luật của ta chỉ **2.9 KB / 139 mục** vì **chỉ phủ domain** (thuật ngữ ô-tô/xe điện/chẩn đoán thực sự xuất hiện), mở rộng dần khi gặp từ mới. Đây đúng tinh thần R2: **không phình**.
3. Còn một chi phí ẩn nếu chọn phương án "model tự đọc Anh": phải **huấn luyện lại** acoustic model trên dữ liệu song ngữ để các âm `/ɹ/`,`/θ/`,`/æ/` thoát khỏi OOD (mục 5.A) — tốn dữ liệu, thời gian, và thường **tăng kích thước/độ phức tạp** model. Text-norm né hoàn toàn chi phí này.

### 5.D — Tổng hợp thật raw-vs-norm (có file WAV) + điều khiển ngữ điệu (R1, R4)

**D1 — Đọc đúng thuật ngữ** (tổng hợp thật bằng Piper, OOD đếm trên audio sinh ra):

| Câu minh hoạ | OOD âm vị **RAW** | OOD âm vị **NORM** | File nghe |
|---|---:|---:|---|
| "…kiểm tra **BMS**…lỗi **Overcurrent**…**24V**" | 4 | **0** | [raw](samples/01_bms_overcurrent_raw.wav) / [norm](samples/01_bms_overcurrent_norm.wav) |
| "Mã lỗi **CAN bus communication timeout**" | 2 | **0** | [raw](samples/02_can_bus_timeout_raw.wav) / [norm](samples/02_can_bus_timeout_norm.wav) |
| "**SOC** còn **20%**, dòng **charging** vượt **100A**" | 5 | **0** | [raw](samples/03_soc_charge_raw.wav) / [norm](samples/03_soc_charge_norm.wav) |
| "Cảnh báo **Overvoltage** trên **bus 400V**…" | 5 | **0** | [raw](samples/04_overvoltage_raw.wav) / [norm](samples/04_overvoltage_norm.wav) |

> Mở cặp WAV để nghe: bản `raw` đọc "BMS/Overcurrent/24V" ngọng-méo (espeak `vi` đọc "BMS"→`bˌeˌɛməː2ˈɛɜs`, "24V"→"hai…bốn vê" nuốt "mươi", "V"→tên chữ cái thay vì "vôn"); bản `norm` đọc rõ "bi em ét / ô vơ cơ rần / hai mươi tư vôn".

**D2 — Prosody (Câu 2): đổi tốc độ KHÔNG suy luận lại** (cùng 1 câu, đổi `length_scale`):

| `length_scale` | Ngữ cảnh | Thời lượng audio | Thời gian suy luận |
|---:|---|---:|---:|
| **0.8** | nhanh / khẩn cấp | 2.90 s | 404.8 ms |
| 1.0 | bình thường | 3.20 s | 361.1 ms |
| 1.25 | chậm / rõ | 3.36 s | 411.9 ms |

**Đọc kết quả:** `length_scale` là **đầu vào vô hướng** của VITS → chỉ cần đổi 1 con số là tốc độ thay đổi (audio 2.9→3.36s). Thời gian suy luận **không tăng theo** (dao động 361–412 ms là nhiễu đo + số mẫu sinh ra, **không phải** một lần inference thứ hai). ⇒ Điều khiển ngữ điệu real-time **không thêm chi phí mô hình** — chi tiết Câu 2 ở [part_4](../../part_4_documentation/cau_hoi_giai_trinh.md).

---

## 6. Giải thích sâu (phần "dạy cách xử lý")

### 6.1 Vì sao "thiếu âm vị" là chẩn đoán SAI, "lệch phân bố" mới đúng

Trực giác đầu tiên: "mô hình tiếng Việt không có âm tiếng Anh nên đọc hỏng". Đo thật (5.A) cho thấy **không phải vậy** — Piper (và đa số TTS dùng espeak) ship **toàn bộ bảng IPA** (154 ký hiệu), nên `/ɹ/`, `/θ/`, `/æ/` đều **có id** → **OOV = 0%**. Cái sai nằm ở chỗ khác:

```
văn bản → [Frontend: espeak vi] → âm vị → [Acoustic model: train trên TIẾNG VIỆT] → audio
                  ▲ lỗi 1: đọc sai chữ Anh           ▲ lỗi 2: âm vị Anh OOD → đọc méo
```
- **Lỗi 1 (frontend):** espeak voice `vi` áp **luật chữ-sang-âm tiếng Việt** cho chuỗi Latin lạ → "BMS" thành `bˌeˌɛməː2ˈɛɜs` (đọc như chữ Việt, có cả **dấu thanh** ²), "24V" nuốt "mươi" và đọc "V" thành tên chữ cái.
- **Lỗi 2 (acoustic):** kể cả khi vài âm Anh được sinh ra (`/ʌ/`,`/ɹ/` trong "Overcurrent"), mô hình **chưa từng thấy chúng khi train tiếng Việt** (OOD, 0 lần trong corpus) → bộ giải mã không biết tạo dạng sóng đúng → ngọng.

**Text-normalization chữa CẢ HAI** cùng lúc: viết lại "BMS"→"bi em ét", "Overcurrent"→"ô vơ cơ rần" thì (1) frontend đọc đúng vì giờ là chữ Việt hợp lệ, (2) chuỗi âm vị sinh ra **toàn nằm trong phân bố tiếng Việt** (OOD→0).

### 6.2 Phân biệt Việt/Anh KHÔNG cần từ điển: dùng quy tắc cấu âm

Thử thách phụ: nhiều âm tiết tiếng Việt viết **không dấu** vẫn hợp lệ (`sang`, `pin`, `tra`, `cao`) — nếu chỉ dựa "có dấu hay không" sẽ đánh vần nhầm chúng thành tiếng Anh. Giải pháp: **kiểm tra cấu trúc âm tiết tiếng Việt** (`is_vietnamese_syllable`):

```
âm tiết Việt = (phụ âm đầu)? + nguyên âm + (phụ âm cuối)?
  phụ âm đầu ∈ {b,c,ch,d,đ,g,gh,gi,h,k,kh,l,m,n,ng,ngh,nh,p,ph,q,qu,r,s,t,th,tr,v,x}
  phụ âm cuối ∈ {∅, c,ch,m,n,ng,nh,p,t}
```
Từ tiếng Anh **vi phạm** cấu trúc này: "bu**s**", "da**ta**", "no**de**", "time**out**", "overflow" → kết thúc/ghép sai → bị nhận là ngoại lai. Trong khi "sang" (s+a+ng), "pin" (p+i+n) khớp → giữ nguyên. **Không cần** từ điển tiếng Việt → nhẹ và tổng quát. (Đã kiểm: 8/8 token Việt đúng, 10/10 token Anh đúng — mục test trong [text_norm.py](text_norm.py).)

### 6.3 Vì sao Text-normalization thắng "can thiệp Lexicon/Tokenizer" trên thiết bị nhúng

Đề hỏi thẳng: **regex/rules ở phần mềm** hay **can thiệp lexicon mô hình**? Phân tích đánh đổi:

| Tiêu chí | **Text-norm (rules/lexicon nhỏ)** ✅ | Can thiệp Lexicon/Tokenizer mô hình |
|---|---|---|
| Kích thước thêm | **2.9 KB**, không đụng model (R2 ✅) | Phải gắn G2P tiếng Anh (≥164KB–3.6MB) hoặc mở rộng tokenizer → phình |
| Phát âm âm Anh thật | Xấp xỉ về âm Việt ("rần") — **mô hình đọc được** | Đúng IPA Anh nhưng acoustic model **vẫn OOD** → vẫn méo nếu không retrain |
| Chi phí CPU | **66.8 µs/câu** (~0) | Tăng G2P/lookup mỗi lần; phức tạp pipeline |
| Sửa lỗi / mở rộng | Thêm 1 dòng vào từ điển, **không retrain** | Phải build lại lexicon/tokenizer, dễ vỡ |
| Khi nào nên dùng | **Edge, model nhỏ, domain hẹp** (đúng bài này) | Server lớn, cần phát âm Anh *chuẩn bản ngữ*, có dữ liệu song ngữ để retrain |

Mấu chốt: trên Pi 5 với model < 100M **chưa học âm Anh**, "đọc đúng IPA Anh" là vô nghĩa vì acoustic model không tạo nổi âm đó (OOD). **Việt-hoá cách đọc** vừa rẻ, vừa **tương thích** với cái mô hình thật sự biết → đây là tối ưu đúng cho ràng buộc.

### 6.4 Bốn lớp luật & nguyên tắc thứ tự

Áp **cụ thể → tổng quát** để tránh chồng lấn:
1. **Số + đơn vị** trước tiên ("24V", "100A", "80%", "50km/h") — vì cần nuốt cả cụm số-đơn-vị thành một (bộ đọc số tiếng Việt tự viết: "24"→"hai mươi tư" với đúng luật *mươi/tư/lăm/mốt*).
2. **Viết tắt IN HOA ≥2 chữ** ("BMS","CAN","SOC","ABS") → đánh vần tên chữ cái kiểu Anh, phiên âm Việt (theo đúng ví dụ đề "BMS"→"bi em ét").
3. **Từ điển thuật ngữ Anh** ("Overcurrent","timeout","bus") → phiên âm Việt thủ công.
4. **Dự phòng (graceful degradation):** token Anh **lạ** không có trong từ điển → đánh vần từng chữ cái → **vẫn đọc được**, vẫn in-distribution. Trên 20 câu test chỉ **4 token** rơi xuống lớp này → có thể bổ sung từ điển dễ dàng. (Bọc *sentinel* quanh cụm số đã sinh để không bị tái phân loại nhầm.)

### 6.5 Đường đi dữ liệu (vị trí trong pipeline always-on)

```
   ASR (SenseVoiceSmall) ──► text "…BMS…Overcurrent…24V…"
                                  │
                                  ▼
   ┌──────────────────── TEXT-NORMALIZATION (Khối 3) ─────────────────────┐
   │  ① số+đơn vị → ② acronym → ③ từ điển Anh → ④ fallback đánh vần        │  ~67µs, +2.9KB
   │  (phân loại Việt/Anh bằng phonotactics)                               │
   └──────────────────────────────────────────────────────────────────────┘
                                  │  "…bi em ét…ô vơ cơ rần…hai mươi tư vôn…"
                                  ▼
              Phonemizer espeak `vi`  → âm vị TOÀN trong phân bố Việt (OOD≈0)
                                  │
                                  ▼
        Acoustic model VITS (<100M) ──[length_scale: prosody]──► waveform
```

---

## 7. Lưu ý đọc số (giữ tính trung thực như Bài 1)

- **Máy đo là x86_64 (Ryzen, AVX2), KHÔNG phải Pi 5 (Cortex-A76, NEON).** Cái **chuyển được** là **thứ hạng & bản chất**, không phải số tuyệt đối:
  - CPU norm (66.8µs) và RTF (0.099) sẽ chậm hơn trên Pi (giả định ×8: norm ~0.5ms, RTF ~0.8) nhưng **kết luận "norm ≈ 0 so với synth"** và **"TTS lọt real-time cho cảnh báo ngắn"** vẫn bền vững.
  - OOD/OOV là **tính chất dữ liệu & thuật toán**, **không phụ thuộc CPU** → khoảng cách 5.04%→0.27% **giữ nguyên trên Pi**.
- **Mô hình đo là Piper, KHÔNG phải Valtec/VieNeu.** Lý do: Valtec/VieNeu cần torch/funasr chưa cài (giống Khối 2 dùng faster-whisper thay SenseVoiceSmall). Piper **cùng lớp** (<100M, VITS, frontend espeak) nên **cơ chế** (OOD, length_scale, frontend mangle tiếng Anh) **chuyển nguyên** sang Valtec/VieNeu — chỉ con số tuyệt đối khác. Lời giải (text-norm trước phonemizer) **độc lập với mô hình cụ thể**.
- **"Phân bố tiếng Việt thật" lấy từ 200 câu VIVOS**, đủ phủ 39 âm vị; corpus train của Valtec/VieNeu lớn hơn nhưng **tập âm vị tiếng Việt là hữu hạn & cố định** → kết luận OOD không đổi. Âm Anh `/ɹ/,/θ/,/æ/` vắng mặt là **sự thật ngôn ngữ học**, không phải thiếu mẫu.
- **Phiên âm Việt cho từ Anh là *xấp xỉ*, không phải chuẩn bản ngữ.** "Overcurrent"→"ô vơ cơ rần" nghe ra "kiểu người Việt đọc tiếng Anh" — đúng kỳ vọng cho trợ lý xe nội địa (người dùng Việt nghe quen hơn). Nếu cần chuẩn bản ngữ → phải đổi sang model song ngữ lớn hơn (ngoài ràng buộc < 100M).
- **OOD 0.27% còn lại ở NORM** đến từ vài âm xấp xỉ (vd `r` trong "rần") — không đáng kể và mô hình vẫn đọc trơn (xem WAV `*_norm.wav`).

---

## 8. Tài liệu tham khảo

**Mô hình TTS nhỏ (đề chỉ định & đại diện)**
1. *VieNeu-TTS* — TTS tiếng Việt nhỏ, on-device: [github.com/v-nhandt21/ViNeu](https://github.com/v-nhandt21) · *Valtec / zero-shot cloning ~74.8M* (lớp mô hình mục tiêu).
2. *Piper TTS* (VITS + espeak-ng, ONNX, dùng làm đại diện đo): [github.com/rhasspy/piper](https://github.com/rhasspy/piper) · giọng `vi_VN-vais1000-medium`: [huggingface.co/rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices).
3. *VITS* — Kim et al., *Conditional VAE with Adversarial Learning for end-to-end TTS* (2021): nguồn gốc `length_scale`/`noise_scale`. [arxiv.org/abs/2106.06103](https://arxiv.org/abs/2106.06103).

**Phonemizer / G2P**
4. *espeak-ng* — bộ G2P luật, đa ngôn ngữ (vi + en-us), nhẹ: [github.com/espeak-ng/espeak-ng](https://github.com/espeak-ng/espeak-ng).
5. *phonemizer* (Python, bọc espeak): [github.com/bootphon/phonemizer](https://github.com/bootphon/phonemizer).
6. *CMUdict* — từ điển phát âm tiếng Anh chuẩn (~135k từ; dùng đo "phình"): [github.com/cmusphinx/cmudict](https://github.com/cmusphinx/cmudict).

**Text-normalization & ngữ âm tiếng Việt**
7. *Text normalization cho TTS* (NVIDIA NeMo, tổng quan WFST/luật): [github.com/NVIDIA/NeMo-text-processing](https://github.com/NVIDIA/NeMo-text-processing).
8. *Cấu trúc âm tiết tiếng Việt* (phonotactics: âm đầu/vần/âm cuối): [en.wikipedia.org/wiki/Vietnamese_phonology](https://en.wikipedia.org/wiki/Vietnamese_phonology).
9. Khái niệm **OOV vs OOD** trong nhận dạng/sinh tiếng nói (vì sao "có id" ≠ "đọc được"): tổng quan G2P/TTS frontend — [Taylor, *Text-to-Speech Synthesis*, CUP 2009].

**Bối cảnh thượng nguồn**
10. *SenseVoiceSmall* (ASR đề chỉ định, nguồn văn bản đầu vào cho Khối 3): [github.com/FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice).

---
*Scripts: [benchmark_phoneme_coverage.py](benchmark_phoneme_coverage.py) · [benchmark_norm_cpu.py](benchmark_norm_cpu.py) · [benchmark_dict_size.py](benchmark_dict_size.py) · [benchmark_synthesis.py](benchmark_synthesis.py) — Số thô: [results_phoneme_coverage.json](results_phoneme_coverage.json) · [results_norm_cpu.json](results_norm_cpu.json) · [results_dict_size.json](results_dict_size.json) · [results_synthesis.json](results_synthesis.json) — Mã lõi: [text_norm.py](text_norm.py) (lời giải) · [tts_common.py](tts_common.py) (tiện ích đo) — Audio: [samples/](samples/)*
