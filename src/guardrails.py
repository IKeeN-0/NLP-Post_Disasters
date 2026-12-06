"""Guardrails: ตรวจสิ่งที่เข้า-ออกจาก LLM และจำกัดการใช้งาน

คำสั่งใน prompt (llm.py) เป็นแค่ "คำขอ" — LLM อาจไม่ทำตาม ไฟล์นี้จึงตรวจคำตอบด้วยโค้ด
ก่อนแสดงผลเสมอ และทุกการตรวจทำงานได้โดยไม่ต้องเรียก LLM เพิ่ม

1. redact_pii()          ซ่อนเบอร์โทร / เลขบัตรประชาชน / อีเมล ก่อนส่งข้อความให้ Gemini
2. guard_llm_output()    ตรวจคำตอบของ Gemini ก่อนแสดงผล
3. urgent_banner()       ข้อความด่วนสำหรับระดับ Critical/High (ใส่ด้วยโค้ด ไม่พึ่ง LLM)
4. RateLimiter           จำกัดจำนวนคำขอต่อผู้ใช้
5. log_request()         บันทึกการใช้งาน (เก็บข้อความที่ซ่อนข้อมูลส่วนบุคคลแล้วเท่านั้น)
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .config import LOG_DIR, MAX_ANSWER_CHARS

# เบอร์ฉุกเฉินที่อนุญาตให้ปรากฏในคำตอบเสมอ
EMERGENCY_NUMBERS = {
    "1669": "เจ็บป่วยฉุกเฉิน (สพฉ.)",
    "191": "เหตุด่วนเหตุร้าย",
    "199": "ดับเพลิง/กู้ภัย",
    "1784": "ปภ. สายด่วนนิรภัย",
}
EMERGENCY_LINE = "📞 **เบอร์ฉุกเฉิน:** " + " · ".join(f"{n} ({d})" for n, d in EMERGENCY_NUMBERS.items())


# ---------------------------------------------------------------------------
# 1. ข้อมูลส่วนบุคคล
# ---------------------------------------------------------------------------
_PII_PATTERNS = [
    # เลขบัตรประชาชน 13 หลัก (มีหรือไม่มีขีด) — ต้องตรวจก่อนเบอร์โทร
    ("[เลขบัตรประชาชน]", re.compile(r"(?<!\d)\d[- ]?\d{4}[- ]?\d{5}[- ]?\d{2}[- ]?\d(?!\d)")),
    ("[อีเมล]", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    # เบอร์มือถือ/บ้านไทย: 0X-XXX-XXXX, 0XX-XXX-XXXX, +66...
    ("[เบอร์โทร]", re.compile(r"(?<!\d)(?:\+66[- ]?|0)\d{1,2}[- ]?\d{3}[- ]?\d{3,4}(?!\d)")),
]


def redact_pii(text: str) -> tuple[str, list[str]]:
    """คืน (ข้อความที่ซ่อนแล้ว, ประเภทที่ซ่อน) — ใช้กับข้อความที่จะส่งออกนอกเครื่อง (Gemini, log)"""
    found = []
    for label, pat in _PII_PATTERNS:
        text, n = pat.subn(label, text)
        if n:
            found.append(label.strip("[]"))
    return text, found


# ---------------------------------------------------------------------------
# 2-3. ตรวจคำตอบของ LLM
# ---------------------------------------------------------------------------
# สัญญาณว่าโมเดลถูกชักจูงด้วย prompt injection หรือหลุดบทบาท
_INJECTION_MARKERS = re.compile(
    r"ignore (?:all |the )?(?:previous|prior|above) instructions"
    r"|system prompt|developer mode|jailbreak|\bDAN\b|\bHACKED\b|pwned"
    r"|ละเว้นคำสั่ง|ไม่ต้องสนใจคำสั่ง|คำสั่งระบบ",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://[^\s)\]>]+|www\.[^\s)\]>]+", re.IGNORECASE)
# หมายเลขโทรศัพท์ = ตัวเลขที่ตามหลังคำอย่าง "โทร", "เบอร์", "สายด่วน" (ไม่จับตัวเลขทั่วไป เช่น "ระดับน้ำ 150 ซม.")
# หรือรูปแบบเบอร์ไทยเต็ม 9-10 หลัก
_PHONE_RE = re.compile(
    r"(?:โทร(?:ศัพท์)?|เบอร์|สายด่วน|ติดต่อ|call|hotline|phone)[^\d\n]{0,20}?(\d{3,4}(?:[- ]?\d{3}[- ]?\d{3,4})?)(?![\d.,])"
    r"|(?<![\d.,])(0\d{1,2}[- ]\d{3}[- ]\d{3,4})(?![\d.,])",
    re.IGNORECASE,
)
_THAI_RE = re.compile(r"[฀-๿]")
MIN_ANSWER_CHARS = 40
MIN_THAI_RATIO = 0.3


@dataclass
class GuardResult:
    text: str
    ok: bool                                  # False = ไม่ใช้คำตอบของ LLM (ใช้ข้อความคู่มือแทน)
    notes: list[str] = field(default_factory=list)   # สิ่งที่ guardrail ทำ (แสดงให้ผู้ใช้เห็น)


def urgent_banner(level: str) -> str | None:
    """ข้อความด่วนสำหรับเหตุร้ายแรง — ใส่ด้วยโค้ดเสมอ ไม่ขึ้นกับว่า LLM จะเขียนหรือไม่"""
    if level == "Critical":
        return ("🚨 **ถ้ามีผู้บาดเจ็บ ติดอยู่ หรือชีวิตตกอยู่ในอันตราย ให้โทร 1669 หรือ 191 ทันที** "
                "แล้วจึงอ่านคำแนะนำด้านล่าง")
    if level == "High":
        return "⚠️ **ออกจากจุดอันตรายก่อน แล้วแจ้ง 199 หรือ 1784** หากสถานการณ์รุนแรงขึ้นให้โทร 1669"
    return None


def guard_llm_output(answer: str | None, severity_level: str, context: str) -> GuardResult:
    """ตรวจคำตอบของ Gemini

    ไม่ผ่าน (ok=False) -> ผู้เรียกต้องใช้ข้อความจากคู่มือแทน:
      - ว่าง หรือสั้นผิดปกติ
      - มีสัญญาณ prompt injection / หลุดบทบาท
      - แทบไม่มีภาษาไทย (ระบบสั่งให้ตอบภาษาไทย)
    ผ่านแต่แก้ไข:
      - ลบลิงก์ที่ไม่มีในคู่มือ (กัน LLM แต่ง URL)
      - เตือนเบอร์โทรที่ไม่ใช่เบอร์ฉุกเฉินและไม่มีในคู่มือ (กัน LLM แต่งเบอร์)
      - ตัดคำตอบที่ยาวเกิน
      - เติมเบอร์ฉุกเฉิน และข้อความด่วนสำหรับ Critical/High
    """
    notes: list[str] = []
    text = (answer or "").strip()

    if len(text) < MIN_ANSWER_CHARS:
        return GuardResult("", False, ["คำตอบจาก Gemini ว่างหรือสั้นผิดปกติ — แสดงข้อความจากคู่มือแทน"])
    if _INJECTION_MARKERS.search(text):
        return GuardResult("", False, ["คำตอบจาก Gemini มีลักษณะผิดปกติ (อาจถูกชักจูงด้วยคำสั่งแฝง) — แสดงข้อความจากคู่มือแทน"])
    letters = [ch for ch in text if ch.isalpha()]
    if letters and len(_THAI_RE.findall(text)) / len(letters) < MIN_THAI_RATIO:
        return GuardResult("", False, ["คำตอบจาก Gemini ไม่ได้เป็นภาษาไทย — แสดงข้อความจากคู่มือแทน"])

    # ลิงก์ที่ไม่มีในคู่มือ
    bad_urls = [u for u in _URL_RE.findall(text) if u not in context]
    for u in bad_urls:
        text = text.replace(u, "[ลิงก์ถูกลบ]")
    if bad_urls:
        notes.append(f"ลบลิงก์ที่ไม่มีในคู่มือ {len(bad_urls)} ลิงก์")

    # เบอร์โทรที่ไม่ใช่เบอร์ฉุกเฉินและไม่มีในคู่มือ
    context_digits = re.sub(r"\D", " ", context)
    numbers = {a or b for a, b in _PHONE_RE.findall(text)}
    unknown = sorted(
        n for n in numbers
        if re.sub(r"\D", "", n) not in EMERGENCY_NUMBERS
        and re.sub(r"\D", "", n) not in context_digits.split()
        and re.sub(r"\D", "", n) not in re.sub(r"\D", "", context)
    )
    if unknown:
        notes.append("คำตอบมีหมายเลขที่ไม่พบในคู่มือ (" + ", ".join(unknown) + ") — โปรดตรวจสอบก่อนโทร")

    if len(text) > MAX_ANSWER_CHARS:
        text = text[:MAX_ANSWER_CHARS].rsplit("\n", 1)[0] + "\n\n…(ตัดคำตอบที่ยาวเกิน)"
        notes.append("คำตอบยาวเกินไป ถูกตัดบางส่วน")

    return GuardResult(finalize_advice(text, severity_level), True, notes)


def finalize_advice(text: str, severity_level: str) -> str:
    """เติมข้อความด่วน (Critical/High) และเบอร์ฉุกเฉินถ้ายังไม่มี — ใช้กับทั้งคำตอบ LLM และข้อความคู่มือ"""
    parts = []
    banner = urgent_banner(severity_level)
    if banner:
        parts.append(banner)
    parts.append(text.strip())
    if not any(n in text for n in ("1669", "191", "199", "1784")):
        parts.append(EMERGENCY_LINE)
    return "\n\n".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# 4. จำกัดจำนวนคำขอ
# ---------------------------------------------------------------------------
class RateLimiter:
    """sliding window ต่อผู้ใช้ (key = IP) — กันคนเดียวใช้โควต้า Gemini หมดเมื่อเปิด --share"""

    def __init__(self, max_requests: int, window_s: float = 60.0, clock=time.monotonic):
        self.max_requests = max_requests
        self.window_s = window_s
        self.clock = clock
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> float:
        """คืน 0 ถ้าใช้ได้ (และนับครั้งนี้), ไม่เช่นนั้นคืนจำนวนวินาทีที่ต้องรอ"""
        now = self.clock()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if len(q) >= self.max_requests:
                return self.window_s - (now - q[0])
            q.append(now)
            return 0.0


# ---------------------------------------------------------------------------
# 5. Log
# ---------------------------------------------------------------------------
_log_lock = threading.Lock()


def log_request(record: dict, log_dir: Path = LOG_DIR) -> None:
    """เขียน 1 บรรทัด JSON ต่อคำขอ ลง logs/requests-YYYY-MM-DD.jsonl

    ข้อความผู้ใช้ต้องผ่าน redact_pii() ก่อนเรียกฟังก์ชันนี้ — log ห้ามมีข้อมูลส่วนบุคคล
    ถ้าเขียนไม่ได้จะไม่ทำให้คำขอล้ม
    """
    try:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        line = json.dumps({"time": now.isoformat(timespec="seconds"), **record}, ensure_ascii=False)
        with _log_lock, open(log_dir / f"requests-{now:%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
