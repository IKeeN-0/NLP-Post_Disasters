"""การทำความสะอาดข้อความ + ตัดคำ (ใช้ร่วมกันทั้งตอนเทรนและตอนใช้งานจริง)

ทุกที่ต้อง import จากไฟล์นี้เท่านั้น เพื่อไม่ให้ preprocessing ตอนเทรนกับตอนใช้งานต่างกัน
"""
from __future__ import annotations

import re

import pandas as pd

from .config import SEVERITY_MAP

_THAI = "฀-๿"
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(rf"@[\w{_THAI}]+")
_RT_RE = re.compile(r"\brt\b")
_NON_WORD_RE = re.compile(rf"[^\w\s{_THAI}]")
_SPACE_RE = re.compile(r"\s+")
_HAS_THAI_RE = re.compile(f"[{_THAI}]")
_LATIN_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
# พิมพ์สระอำก่อนวรรณยุกต์ (นำ้ -> น้ำ) — พบบ่อยมากในข้อความที่คนพิมพ์เอง
_SARA_AM_TONE_RE = re.compile("(ำ)([่-๋])")
# ตัวอักษรเดียวกันซ้ำตั้งแต่ 3 ตัว (ช่วยด้วยยยยย, helppppp) -> เหลือตัวเดียว
# ใช้เฉพาะตัวอักษร ไม่รวมตัวเลข (กันไม่ให้ 2000 กลายเป็น 20)
_REPEAT_RE = re.compile(r"([a-zA-Zก-๎])\1{2,}")


def normalize_text(text) -> str:
    """แก้รูปแบบการพิมพ์ที่พบบ่อย — ใช้ทั้งใน clean_text และการตรวจคำบ่งชี้ (กฎ/ประเภทภัย)"""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = _SARA_AM_TONE_RE.sub(r"\2\1", str(text))
    return _REPEAT_RE.sub(r"\1", text)


def clean_text(text) -> str:
    """ลบ URL, @mention, RT และเครื่องหมายวรรคตอน

    - เก็บ "คำ" ในแฮชแท็กไว้ (#ช่วยด้วย -> ช่วยด้วย) เพราะมักบอกเรื่องได้ชัดที่สุด
    - คงสระ/วรรณยุกต์ภาษาไทยไว้ครบ
    - แก้การพิมพ์ที่พบบ่อย (normalize_text)
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = normalize_text(text).lower()
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = text.replace("#", " ")
    text = _RT_RE.sub(" ", text)
    text = _NON_WORD_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def strip_event_prefix(text) -> str:
    """ไฟล์ event_aware_* เติมชื่อเหตุการณ์ไว้หน้าทุกข้อความ (เช่น "earthquake ...", "ไม่มี ...")

    ผู้ใช้จริงไม่ได้พิมพ์คำนี้มา จึงต้องตัดออกก่อนเทรน ไม่เช่นนั้นโมเดลจะพึ่งคำนี้
    และคะแนนบน test จะสูงเกินจริง
    """
    parts = str(text).split(maxsplit=1)
    return parts[1] if len(parts) == 2 else ""


def map_severity(label: str) -> str:
    return SEVERITY_MAP.get(label, "Low")


def thai_english_tokenizer(text: str) -> list[str]:
    """ตัดคำ 2 ภาษา: ภาษาไทยใช้ PyThaiNLP (newmm), ภาษาอังกฤษใช้ regex

    TfidfVectorizer ค่าเริ่มต้นใช้ \\w ซึ่งไม่นับสระบน/ล่างและวรรณยุกต์ไทย
    ทำให้ "ช่วยด้วย" ถูกหั่นเป็น ['วยด', 'วย'] — ฟังก์ชันนี้แก้ปัญหานั้น
    (ต้องเป็นฟังก์ชันระดับ module เพื่อให้ joblib pickle ได้)
    """
    if not _HAS_THAI_RE.search(text):
        return _LATIN_TOKEN_RE.findall(text)
    from pythainlp.tokenize import word_tokenize

    tokens = []
    for tok in word_tokenize(text, engine="newmm", keep_whitespace=False):
        tok = tok.strip()
        if not tok:
            continue
        if _HAS_THAI_RE.search(tok):
            tokens.append(tok)
        else:
            tokens.extend(_LATIN_TOKEN_RE.findall(tok))
    return tokens
