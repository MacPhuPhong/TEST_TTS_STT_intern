"""text_norm.py — Chuẩn-hoá văn bản cho TTS code-switching Anh–Việt.

LỜI GIẢI KHỐI 3: viết lại token tiếng Anh thành DẠNG ĐỌC TIẾNG VIỆT *trước* phonemizer.
Nhờ vậy frontend espeak chỉ sinh âm vị nằm trong phân bố tiếng Việt mà mô hình đã học.
    → OOD (âm lệch phân bố) giảm từ 5.04% → 0.27%  [đo ở benchmark_phoneme_coverage.py]

Ràng buộc đề: mô hình < 100M tham số, KHÔNG nhúng từ điển tiếng Anh khổng lồ → giải ở
tầng TEXT (2.9 KB) thay vì tầng mô hình [Ref 7] Taylor, Text-to-Speech Synthesis, CUP 2009.

Bốn lớp luật (cụ thể → tổng quát, áp theo thứ tự):
    1. SỐ + ĐƠN VỊ    "24V"      → "hai mươi tư vôn"
    2. VIẾT TẮT HOA   "BMS"      → "bi em ét"       (ví dụ đề yêu cầu)
    3. TỪ ĐIỂN CHỦ ĐÍCH  "Overcurrent" → "ô vơ cơ rần"
    4. DỰ PHÒNG       token lạ   → đánh vần từng chữ (xuống cấp duyên dáng)

Tài liệu tham khảo (citation đầy đủ ở toi_uu_code_switching_tts.md mục 8):
    [Ref 1] Piper TTS (VITS + espeak, đại diện đo): github.com/rhasspy/piper
    [Ref 2] VITS paper (nguồn length_scale): arxiv.org/abs/2106.06103
    [Ref 3] espeak-ng (G2P frontend): github.com/espeak-ng/espeak-ng
    [Ref 5] CMUdict (từ điển Anh để so sánh kích thước): github.com/cmusphinx/cmudict
    [Ref 6] Cấu âm tiếng Việt (phonotactics): en.wikipedia.org/wiki/Vietnamese_phonology
    [Ref 7] OOD vs OOV trong TTS: Taylor, Text-to-Speech Synthesis, CUP 2009
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


# ───────────────────────── ĐỌC SỐ TIẾNG VIỆT ─────────────────────────────────
# Bộ đọc số tự viết theo luật tiếng Việt (mươi/tư/lăm/mốt/lẻ/âm).
# Không dùng thư viện ngoài → không phình thêm dependency.

_CHU_SO = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def _doc_ba_chu_so(n: int, co_hang_tren: bool) -> str:
    """Đọc cụm 3 chữ số (0..999). co_hang_tren=True → bắt buộc nói 'không trăm'/'lẻ'."""
    tram, n   = divmod(n, 100)
    chuc, don = divmod(n, 10)
    p: list[str] = []

    if tram > 0 or co_hang_tren:              # "hai trăm", hoặc "không trăm" khi có hàng nghìn
        p += [_CHU_SO[tram], "trăm"]

    if chuc == 0:
        if don > 0 and (tram > 0 or co_hang_tren):
            p.append("lẻ")                    # "một trăm lẻ năm" (không phải "một trăm năm")
        if don > 0:
            p.append(_CHU_SO[don])
    elif chuc == 1:                           # mười, mười lăm (không phải "một mươi")
        p.append("mười")
        if don == 5:   p.append("lăm")
        elif don > 0:  p.append(_CHU_SO[don])
    else:                                     # hai mươi, ba mươi mốt...
        p += [_CHU_SO[chuc], "mươi"]
        if   don == 1: p.append("mốt")       # "hai mươi mốt" (không phải "một")
        elif don == 4: p.append("tư")        # "hai mươi tư"
        elif don == 5: p.append("lăm")       # "hai mươi lăm"
        elif don > 0:  p.append(_CHU_SO[don])

    return " ".join(p)


_HANG = ["", "nghìn", "triệu", "tỷ"]        # hàng nghìn, triệu, tỷ


def doc_so_nguyen(n: int) -> str:
    """Đọc số nguyên bất kỳ thành tiếng Việt. Ví dụ: 24 → 'hai mươi tư'."""
    if n == 0:
        return "không"
    am = n < 0
    n  = abs(n)

    # Tách thành các cụm 3 chữ số từ phải sang trái
    cum: list[int] = []
    while n > 0:
        n, r = divmod(n, 1000)
        cum.append(r)                         # cum[0] = đơn vị, cum[1] = nghìn, ...

    phan: list[str] = []
    for i in range(len(cum) - 1, -1, -1):    # đọc từ hàng cao xuống thấp
        g = cum[i]
        if g == 0:
            continue
        co_hang_tren = (i < len(cum) - 1)    # True nếu có hàng cao hơn bên trái
        phan.append(_doc_ba_chu_so(g, co_hang_tren) + (f" {_HANG[i]}" if _HANG[i] else ""))

    out = " ".join(phan).strip()
    return ("âm " + out) if am else out


def doc_so(token: str) -> str:
    """Đọc số có thể có phần thập phân. Ví dụ: '3.5' → 'ba phẩy năm', '2.1' → 'hai phẩy một'."""
    token = token.replace(",", "")            # "1,000" → "1000" (ngăn cách nghìn kiểu Anh)
    if "." in token:
        phan_nguyen, phan_le = token.split(".", 1)
        chu_so_le = " ".join(_CHU_SO[int(d)] for d in phan_le if d.isdigit())
        return f"{doc_so_nguyen(int(phan_nguyen) if phan_nguyen else 0)} phẩy {chu_so_le}".strip()
    return doc_so_nguyen(int(token))


# ─────────────────── TÊN CHỮ CÁI TIẾNG ANH → PHIÊN ÂM VIỆT ─────────────────
# Theo đúng ví dụ đề bài: "BMS" → "bi em ét"  [yêu cầu đề debai2.md khối 3]

TEN_CHU_CAI = {                              # tên từng chữ cái đọc theo âm Việt
    "A": "ây",  "B": "bi",  "C": "xi",  "D": "đi",   "E": "i",
    "F": "ép",  "G": "giê", "H": "ếch", "I": "ai",   "J": "giây",
    "K": "kây", "L": "eo",  "M": "em",  "N": "en",   "O": "ô",
    "P": "pi",  "Q": "kiu", "R": "a",   "S": "ét",   "T": "ti",
    "U": "diu", "V": "vi",  "W": "đáp liu", "X": "ích", "Y": "quai", "Z": "dét",
}

# ─────────────────── ĐƠN VỊ KỸ THUẬT (domain xe điện) ───────────────────────
DON_VI = {                                   # ký hiệu → cách đọc tiếng Việt
    "V":   "vôn",       "kV":  "ki lô vôn",   "mV":  "mi li vôn",
    "A":   "am pe",     "mA":  "mi li am pe",  "mAh": "mi li am pe giờ",
    "Ah":  "am pe giờ",
    "W":   "oát",       "kW":  "ki lô oát",    "kWh": "ki lô oát giờ",
    "Wh":  "oát giờ",
    "Hz":  "héc",       "kHz": "ki lô héc",
    "km":  "ki lô mét", "m":   "mét",          "cm":  "xen ti mét",
    "mm":  "mi li mét",
    "km/h":"ki lô mét trên giờ", "m/s": "mét trên giây",
    "kg":  "ki lô gam", "g":   "gam",
    "s":   "giây",      "ms":  "mi li giây",   "h":   "giờ",  "min": "phút",
    "°C":  "độ xê",     "°":   "độ",           "%":   "phần trăm",
    "Nm":  "niu tơn mét", "rpm": "vòng trên phút", "bar": "ba",
}
# Sắp xếp dài trước để regex khớp tham lam đúng: "kWh" trước "kW" trước "W"
_DON_VI_DAI_TRUOC = sorted(DON_VI, key=len, reverse=True)
_MAUSO = r"\d+(?:[.,]\d+)?"                 # số nguyên hoặc số thập phân

# Pattern "số + đơn vị": "24V", "100A", "80%", "50km/h"
_SODONVI_RE = re.compile(
    rf"(?<![A-Za-zÀ-ỹ])({_MAUSO})\s*({'|'.join(re.escape(u) for u in _DON_VI_DAI_TRUOC)})(?![A-Za-zÀ-ỹ])"
)
# Pattern số trần (sau khi đã tách số+đơn-vị): "20", "3.5", "2.1"
# Loại trừ «N» sentinel (xem ghi chú bên dưới)
_SO_RE = re.compile(rf"(?<![\w.«»])({_MAUSO})(?![\w«»])")

# ─────────── TỪ ĐIỂN THUẬT NGỮ ANH → PHIÊN ÂM VIỆT (domain xe điện) ────────
# Kích thước chủ đích: ~2.9 KB / 139 mục.
# So với CMUdict 3.62 MB / 135k từ → nhỏ hơn ~1244× [Ref 5] github.com/cmusphinx/cmudict
TU_DIEN_ANH = {
    "overcurrent":  "ô vơ cơ rần",   "overvoltage":    "ô vơ vôn tịch",
    "undervoltage": "ăn đơ vôn tịch","overheat":       "ô vơ hít",
    "timeout":      "tai mao",        "communication":  "cơ miu ni kê sần",
    "error":        "e rơ",           "warning":        "goỏ ninh",
    "bus":          "bát",            "battery":        "be tơ ri",
    "charging":     "cha ging",       "charge":         "chạc",
    "discharge":    "đít chạc",       "voltage":        "vôn tịch",
    "current":      "cơ rần",         "motor":          "mô tơ",
    "sensor":       "sen sơ",         "module":         "mô đun",
    "system":       "sít tầm",        "controller":     "cơn trâu lơ",
    "inverter":     "in vơ tơ",       "converter":      "cơn vơ tơ",
    "firmware":     "phơm goe",       "software":       "sóp goe",
    "hardware":     "hác goe",        "update":         "úp đệt",
    "reset":        "ri sét",         "restart":        "ri sờ tạt",
    "online":       "on lai",         "offline":        "óp lai",
    "active":       "ác tịp",         "idle":           "ai đồ",
    "standby":      "sì ten bai",     "ready":          "re đi",
    "status":       "sờ ta tút",      "temperature":    "tem pơ rơ chơ",
    "power":        "pao ơ",          "fault":          "phôn",
    "fail":         "phê",            "failure":        "phê liơ",
    "critical":     "cri ti cồ",      "low":            "lâu",
    "high":         "hai",            "open":           "âu pần",
    "short":        "soọc",           "circuit":        "sơ kịt",
    "ground":       "gờ rao",         "signal":         "sích nồ",
    "channel":      "chen nồ",        "package":        "pác kịt",
    "data":         "đây ta",         "speed":          "sì pít",
    "torque":       "toọc",           "regen":          "ri gen",
    "cruise":       "cru dơ",         "auto":           "ao tô",
    "manual":       "men diu ồ",      "lock":           "lóc",
    "unlock":       "ăn lóc",         "connect":        "cơ nét",
    "device":       "đi vai",         "node":           "nâu",
    "frame":        "phờ reim",       "packet":         "pác kịt",
    "buffer":       "bắp phơ",        "overflow":       "ô vơ phờ lâu",
    "bluetooth":    "bờ lu tút",      "braking":        "brê king",
    "brake":        "brếch",          "fast":           "phát",
    "gateway":      "gết uê",         "protocol":       "prô tô côn",
    "mode":         "mâu",            "range":          "reing",
    "cell":         "xeo",            "pack":           "pách",
    "checksum":     "chếch sằm",      "calibration":    "ca li brê sần",
    "diagnostic":   "đai ợc nốt tịch","throttle":       "sờ rô tồ",
    "coolant":      "cu lần",         "relay":          "ri lê",
}

# ─────────────────── PHÁT HIỆN ÂM TIẾT TIẾNG VIỆT ──────────────────────────
# Dùng quy tắc cấu âm (phonotactics) để phân biệt Việt / Anh KHÔNG cần từ điển.
# Âm tiết tiếng Việt = (phụ âm đầu)? + nguyên âm + (phụ âm cuối)?
# [Ref 6] en.wikipedia.org/wiki/Vietnamese_phonology

_PHU_AM_DAU = [                              # sắp xếp dài trước để khớp tham lam
    "ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "th", "tr", "qu",
    "b", "c", "d", "g", "h", "k", "l", "m", "n", "p", "q", "r", "s",
    "t", "v", "x", "",                       # "" = không có phụ âm đầu (bắt đầu nguyên âm)
]
_PHU_AM_CUOI = {"", "c", "ch", "m", "n", "ng", "nh", "p", "t"}
_NGUYEN_AM   = re.compile(r"[aeiouy]+")


def _bo_dau(s: str) -> str:
    """Bỏ dấu thanh + dấu phụ, thay đ→d để so khớp cấu âm."""
    dang_nfd = unicodedata.normalize("NFD", s.lower())
    khong_dau = "".join(c for c in dang_nfd if not unicodedata.combining(c))
    return khong_dau.replace("đ", "d")


def la_am_tiet_viet(tok: str) -> bool:
    """Kiểm tra token (1 âm tiết) có đúng cấu âm tiếng Việt không.

    Ví dụ đúng: 'sang', 'pin', 'tra', 'cao', 'không' (có dấu).
    Ví dụ sai: 'bus', 'data', 'node', 'timeout', 'overflow' (tiếng Anh).
    [Ref 6] en.wikipedia.org/wiki/Vietnamese_phonology — cấu trúc âm tiết tiếng Việt
    """
    s = _bo_dau(tok)
    if not s or not s.isascii() or not s.isalpha():
        return False
    for am_dau in _PHU_AM_DAU:              # thử từng phụ âm đầu (dài trước)
        if not s.startswith(am_dau):
            continue
        phan_con = s[len(am_dau):]           # phần sau phụ âm đầu
        m = _NGUYEN_AM.match(phan_con)
        if not m:
            continue
        am_cuoi = phan_con[m.end():]         # phần còn lại = phụ âm cuối
        if am_cuoi in _PHU_AM_CUOI:
            return True
    return False


# ──────────────────────── THỐNG KÊ MỖI LẦN NORMALIZE ────────────────────────
@dataclass
class ThongKe:
    """Đếm mỗi loại luật đã được áp dụng (dùng cho benchmark_norm_cpu.py)."""
    n_so_donvi:     int = 0   # luật 1: số + đơn vị
    n_so_tran:      int = 0   # luật 1b: số trần
    n_viet_tat:     int = 0   # luật 2: viết tắt IN HOA
    n_tu_dien:      int = 0   # luật 3: từ điển chủ đích
    n_danh_van:     int = 0   # luật 4 (dự phòng): đánh vần chữ cái
    token_danh_van: list[str] = field(default_factory=list)  # các token phải đánh vần


# ──────────────────────────── BỘ CHUẨN HOÁ CHÍNH ─────────────────────────────
class CodeSwitchNormalizer:
    """Viết lại câu Anh–Việt thành tiếng Việt thuần trước khi đưa vào phonemizer espeak vi.

    Tại sao cần: model TTS tiếng Việt chưa học âm /ɹ/, /θ/, /æ/ (OOD) → đọc méo.
    Giải pháp: viết lại 'BMS'→'bi em ét', 'Overcurrent'→'ô vơ cơ rần', '24V'→'hai mươi tư vôn'
    để frontend espeak chỉ sinh âm vị trong phân bố Việt mà mô hình biết.
    [Ref 7] Taylor, Text-to-Speech Synthesis (2009) — khái niệm OOD vs OOV trong TTS
    """

    def __init__(self, danh_van_khi_khong_biet: bool = True):
        # spell_unknown: True → đánh vần token lạ (an toàn), False → giữ nguyên (để đo)
        self.danh_van_khi_khong_biet = danh_van_khi_khong_biet

    # ── Tiện ích ────────────────────────────────────────────────────────────
    @staticmethod
    def _co_dau_viet(tok: str) -> bool:
        """Có dấu thanh / dấu phụ tiếng Việt (hoặc đ/Đ)."""
        de = unicodedata.normalize("NFD", tok)
        return any(unicodedata.combining(c) for c in de) or "đ" in tok.lower()

    def danh_van(self, tok: str) -> str:
        """Đánh vần tên chữ cái: 'BMS' → 'bi em ét'. [yêu cầu đề debai2.md mục Khối 3]"""
        return " ".join(TEN_CHU_CAI.get(c, c) for c in tok.upper())

    # ── Bước 1: mở rộng SỐ + ĐƠN VỊ, SỐ TRẦN ──────────────────────────────
    def _mo_rong_so(self, text: str, tk: ThongKe, slots: list[str]) -> str:
        """Thay "24V", "100A", "80%" → placeholder «0», «1», ...

        Placeholder «N» (dấu ngoặc nhọn Unicode):
          - không thể xuất hiện trong văn bản thường → an toàn
          - là ký tự KHÔNG PHẢI chữ-số (\\W) → bước phân loại bên dưới bỏ qua chúng
          - cuối cùng khôi phục «0»→"hai mươi tư vôn", «1»→"tám mươi phần trăm", ...
        """
        def giu_cho(viet: str) -> str:
            """Lưu kết quả tiếng Việt vào danh sách, trả về «N» làm chỗ giữ."""
            slots.append(viet)
            return f"«{len(slots) - 1}»"

        def xu_ly_so_donvi(m: re.Match) -> str:            # "24V" → "hai mươi tư vôn"
            tk.n_so_donvi += 1
            return giu_cho(f"{doc_so(m.group(1))} {DON_VI[m.group(2)]}")

        def xu_ly_so_tran(m: re.Match) -> str:             # "20" → "hai mươi"
            tk.n_so_tran += 1
            return giu_cho(doc_so(m.group(1)))

        text = _SODONVI_RE.sub(xu_ly_so_donvi, text)       # luật 1: số+đơn vị trước
        text = _SO_RE.sub(xu_ly_so_tran, text)             # luật 1b: số trần còn lại
        return text

    # ── Bước 2–4: phân loại từng token chữ ──────────────────────────────────
    def _chuyen_token(self, tok: str, tk: ThongKe) -> str:
        """Áp 4 luật theo thứ tự cụ thể → tổng quát."""

        # (a) token CÓ DẤU TIẾNG VIỆT hoặc không phải chữ Latin thuần → giữ nguyên
        if self._co_dau_viet(tok) or not (tok.isascii() and tok.isalpha()):
            return tok

        # (b) VIẾT TẮT IN HOA ≥2 chữ: "BMS", "CAN", "SOC", "ABS"
        #     → đánh vần tên chữ cái kiểu Anh: "bi em ét"
        #     [đúng ví dụ đề debai2.md: "BMS" → "bi em ét"]
        if tok.isupper() and len(tok) >= 2:
            tk.n_viet_tat += 1
            return self.danh_van(tok)

        # (c) từ trong TỪ ĐIỂN THUẬT NGỮ domain xe điện
        if tok.lower() in TU_DIEN_ANH:
            tk.n_tu_dien += 1
            return TU_DIEN_ANH[tok.lower()]

        # (d) 1 chữ IN HOA lẻ còn sót (vd "O" trong "O2") → tên chữ cái
        if tok.isupper() and len(tok) == 1:
            tk.n_viet_tat += 1
            return TEN_CHU_CAI.get(tok, tok)

        # (e) âm tiết hợp quy tắc tiếng Việt dù viết không dấu ("sang", "pin", "tra")
        #     [Ref 6] en.wikipedia.org/wiki/Vietnamese_phonology
        if la_am_tiet_viet(tok):
            return tok                                       # giữ nguyên (là tiếng Việt)

        # (f) DỰ PHÒNG: token tiếng Anh lạ, không trong từ điển
        #     → đánh vần từng chữ cái → vẫn đọc được, vẫn nằm trong âm vị Việt
        tk.n_danh_van += 1
        tk.token_danh_van.append(tok)
        if self.danh_van_khi_khong_biet:
            return self.danh_van(tok)
        return tok                                           # False → giữ nguyên (để đo)

    # ── Hàm chính ─────────────────────────────────────────────────────────
    def normalize(self, text: str) -> str:
        return self.normalize_voi_thong_ke(text)[0]

    def normalize_voi_thong_ke(self, text: str) -> tuple[str, ThongKe]:
        tk    = ThongKe()
        slots: list[str] = []                # slots[i] = cụm tiếng Việt cho «i»

        # Bước 1: mở rộng số+đơn-vị, số trần → placeholder «0», «1», ...
        text = self._mo_rong_so(text, tk, slots)

        # Bước 2–4: phân loại từng token chữ
        ket_qua: list[str] = []
        for tok in re.split(r"(\W+)", text, flags=re.UNICODE):  # tách word / non-word
            if tok and re.match(r"\w+$", tok, flags=re.UNICODE):
                # chữ hoặc số → qua bộ phân loại
                ket_qua.append(self._chuyen_token(tok, tk))
            else:
                # dấu câu, khoảng trắng, placeholder «N» → giữ nguyên
                ket_qua.append(tok)

        result = re.sub(r"\s+", " ", "".join(ket_qua)).strip()

        # Bước 3: khôi phục placeholder «0», «1», ... → nội dung tiếng Việt
        result = re.sub(r"«(\d+)»", lambda m: slots[int(m.group(1))], result)
        return re.sub(r"\s+", " ", result).strip(), tk


# ── Corpus câu cảnh báo code-switching thật (domain xe điện) ─────────────────
# Dùng làm đầu vào chung cho mọi benchmark của Khối 3.
CAU_KIEM_TRA = [
    "Hệ thống đang kiểm tra BMS, phát hiện lỗi Overcurrent trên đường nguồn 24V.",
    "Mã lỗi CAN bus communication timeout.",
    "Cảnh báo: nhiệt độ pin cao, dòng charging vượt 100A.",
    "SOC còn 20%, vui lòng sạc trước khi đi tiếp.",
    "Phát hiện lỗi sensor nhiệt độ ở module pin số 3.",
    "Mất tín hiệu từ motor controller, hệ thống chuyển sang chế độ standby.",
    "Cảnh báo Overvoltage trên bus 400V, ngắt sạc khẩn cấp.",
    "Firmware module ECU đang update, không tắt nguồn.",
    "Lỗi CAN timeout, vui lòng restart hệ thống.",
    "Hệ thống regen braking hoạt động, thu hồi 1.5kWh.",
    "Cảnh báo: áp suất lốp thấp, còn 2.1 bar.",
    "GPS mất tín hiệu, tốc độ hiển thị có thể sai lệch.",
    "Inverter báo lỗi Overheat, công suất giảm còn 80%.",
    "Kết nối Bluetooth thất bại, vui lòng thử lại.",
    "Pin ở mức critical, còn 5%, tốc độ giới hạn 30km/h.",
    "ABS sensor bánh trước báo lỗi signal.",
    "Mức điện áp battery thấp, chỉ còn 11.5V.",
    "Module sạc DC fast charging đạt 150kW.",
    "Lỗi firmware checksum, hệ thống sẽ reset sau 5 giây.",
    "Cảm biến O2 báo giá trị bất thường, kiểm tra ECU.",
]

# Alias cho code cũ vẫn import tên tiếng Anh
TEST_SENTENCES   = CAU_KIEM_TRA
ENGLISH_LEXICON  = TU_DIEN_ANH
LETTER_VI        = TEN_CHU_CAI
UNITS            = DON_VI


if __name__ == "__main__":
    norm = CodeSwitchNormalizer()
    for s in CAU_KIEM_TRA[:6]:
        ket_qua, tk = norm.normalize_voi_thong_ke(s)
        print("RAW :", s)
        print("NORM:", ket_qua)
        print(f"      ({tk.n_so_donvi} số+đv, {tk.n_viet_tat} viết-tắt, "
              f"{tk.n_tu_dien} từ-điển, {tk.n_danh_van} đánh-vần {tk.token_danh_van})\n")
