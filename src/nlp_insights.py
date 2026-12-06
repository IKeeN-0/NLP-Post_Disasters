"""Bilingual (TH/EN) local NLP insights: Sentiment, Emotion/Panic, Intent, Disaster Type, and Entities.

Runs locally in milliseconds with zero external API calls so both /api/classify and
Stage 1 of /api/analyze/stream provide rich NLP context even offline. Stage 3 (Gemini)
can optionally refine these fields via merge_gemini_insights().
"""

from __future__ import annotations

import re
from typing import Any

from src.features import METAPHOR_LEXICON, NEGATION_LEXICON, _count_lexicon_hits
from src.guardrails import normalize_text, urgency_keywords

# ---------------------------------------------------------------------------
# Label catalogs (used for both local rules and Gemini whitelist validation)
# ---------------------------------------------------------------------------
SENTIMENT_LABELS: dict[str, str] = {
    "Negative": "เชิงลบ",
    "Neutral": "เป็นกลาง",
    "Positive": "เชิงบวก",
}

EMOTION_LABELS: dict[str, str] = {
    "Panic / Distress": "ตื่นตระหนก / ขอความช่วยเหลือด่วน",
    "Fear / Anxiety": "วิตกกังวล / หวาดกลัว",
    "Sadness / Sympathy": "เศร้าสลด / แสดงความเสียใจ",
    "Informative / Neutral": "รายงานข้อเท็จจริง / เป็นกลาง",
    "Relief / Gratitude": "โล่งใจ / ปลอดภัย / ขอบคุณ",
    "Frustration / Sarcasm": "บ่น / ประชด / เปรียบเปรย",
}

INTENT_LABELS: dict[str, str] = {
    "first_person_sos": "ผู้ประสบภัยร้องขอความช่วยเหลือ",
    "eyewitness_report": "รายงานเหตุการณ์จากพื้นที่",
    "official_warning": "แจ้งเตือน / คำแนะนำความปลอดภัย",
    "relief_coordination": "ประสานงานบริจาค / อาสาสมัคร",
    "sympathy_update": "ให้กำลังใจ / แจ้งความปลอดภัย",
    "metaphor_or_non_disaster": "คำเปรียบเปรย / ไม่ใช่เหตุภัยพิบัติ",
}

DISASTER_TYPE_LABELS: dict[str, str] = {
    "flood": "น้ำท่วม / อุทกภัย",
    "earthquake": "แผ่นดินไหว",
    "fire": "อัคคีภัย / ไฟไหม้",
    "storm": "พายุ / วาตภัย",
    "landslide": "ดินถล่ม / แผ่นดินยุบ",
    "chemical_hazard": "สารเคมี / ก๊าซรั่วไหล",
    "structural_collapse": "อาคาร / โครงสร้างพังถล่ม",
    "other": "ภัยพิบัติอื่น ๆ",
    "none": "ไม่พบเหตุภัยพิบัติ",
}

# ---------------------------------------------------------------------------
# Bilingual lexicons & regex patterns
# ---------------------------------------------------------------------------
_DISASTER_PATTERNS: dict[str, tuple[str, ...]] = {
    "flood": (
        "น้ำท่วม", "อุทกภัย", "น้ำป่า", "น้ำหลาก", "น้ำทะลัก", "เขื่อนแตก", "มิดหลังคา",
        "น้ำเข้ามาในบ้าน", "น้ำท่วมขัง", "ระดับน้ำ", "จมน้ำ",
        "flood", "flooding", "flooded", "flash flood", "dam breach", "tsunami", "สึนามิ",
    ),
    "earthquake": (
        "แผ่นดินไหว", "อาฟเตอร์ช็อก", "ตึกสั่น", "สั่นสะเทือน", "โคมไฟแกว่ง",
        "earthquake", "aftershock", "seismic", "tremor", "magnitude",
    ),
    "fire": (
        "ไฟไหม้", "ไฟใหม้", "เพลิงไหม้", "ไฟป่า", "ควันดำ", "ควันเต็ม", "สำลักควัน", "ไฟลุกลาม",
        "wildfire", "blaze", "smoke", "on fire", "burning building", "fire broke out", "fire",
    ),
    "chemical_hazard": (
        "สารเคมีรั่ว", "ก๊าซพิษ", "แก๊สรั่ว", "ก๊าซรั่ว", "ท่อแก๊สรั่ว", "กลิ่นฉุน", "แสบตา",
        "chemical leak", "toxic gas", "gas leak", "gas lines", "hazardous material", "hazmat",
    ),
    "landslide": (
        "ดินถล่ม", "ดินสไลด์", "โคลนถล่ม", "แผ่นดินยุบ", "หลุมยักษ์",
        "landslide", "mudslide", "sinkhole",
    ),
    "storm": (
        "พายุ", "ไต้ฝุ่น", "เฮอริเคน", "ไซโคลน", "ทอร์นาโด", "ลมกระโชกแรง", "ลูกเห็บ",
        "storm", "typhoon", "hurricane", "cyclone", "tornado",
    ),
    "structural_collapse": (
        "ตึกถล่ม", "อาคารถล่ม", "พังถล่ม", "สะพานขาด", "สะพานถล่ม", "ติดใต้ซาก",
        "collapsed", "collapse", "building collapse", "bridge collapsed", "rubble",
    ),
    "other": (
        "อุกกาบาต", "ภูเขาไฟระเบิด", "ระเบิด",
        "meteor", "volcano", "eruption", "explosion",
    ),
}

_PANIC_TERMS: tuple[str, ...] = (
    "ช่วยด้วย", "ช้วยด้วย", "ช่วยที", "ด่วน", "ฉุกเฉิน", "ติดอยู่", "ติดค้าง", "ติดใต้ซาก",
    "หายใจไม่ออก", "อากาศเริ่มไม่พอ", "หมดสติ", "ออกประตูไม่ได้", "มิดหลังคา", "หนีขึ้นดอยด่วน",
    "โทรหาใครไม่ติด", "ถึงเอวแล้ว", "จมน้ำ", "เสียชีวิต", "บาดเจ็บสาหัส",
    "help me", "help us", "sos", "trapped", "stuck inside", "can't breathe", "cant breathe",
    "drowning", "urgent", "emergency", "unconscious", "need rescue", "buried",
)

_FEAR_ANXIETY_TERMS: tuple[str, ...] = (
    "กลัว", "น่ากลัว", "ตกใจ", "ห่วง", "กังวล", "อันตราย", "แรงมาก", "แกว่ง", "สั่น",
    "ไฟดับ", "ระวัง", "ไหวไหม", "ไหวมั้ย", "เฝ้าระวัง",
    "scared", "afraid", "terrifying", "worried", "anxious", "shaking", "dangerous",
    "blackout", "power out", "rising rapidly", "warning",
)

_SADNESS_SYMPATHY_TERMS: tuple[str, ...] = (
    "เสียใจ", "ขอแสดงความเสียใจ", "ขอให้ปลอดภัย", "ส่งกำลังใจ", "เป็นกำลังใจ", "น่าสงสาร",
    "ไว้อาลัย", "สลด", "เศร้า",
    "condolences", "prayers", "praying for", "thoughts and prayers", "stay safe",
    "heartbreaking", "tragic", "rip", "sorry for your loss",
)

_RELIEF_POSITIVE_TERMS: tuple[str, ...] = (
    "ปลอดภัยดี", "ทุกคนปลอดภัย", "ปลอดภัยแล้ว", "ขอบคุณ", "แจ่มใส", "เปิดให้บริการตามปกติ",
    "ควบคุมเพลิงได้แล้ว", "คลี่คลาย", "น้ำลดแล้ว", "ไม่มีผู้บาดเจ็บ", "ไม่มีผู้เสียชีวิต",
    "everyone is safe", "all safe", "clearing up", "reopen", "thank you", "grateful",
    "under control", "rescued safely", "no injuries", "no casualties", "no deaths",
)

_RELIEF_COORD_TERMS: tuple[str, ...] = (
    "บริจาค", "รับบริจาค", "อาสาสมัคร", "อาสา", "ถุงยังชีพ", "ศูนย์พักพิง", "ศูนย์อพยพ",
    "สภากาชาด", "แพ็คของ", "ส่งไปช่วย",
    "donate", "donation", "donations", "volunteer", "volunteers", "red cross",
    "relief supplies", "community center", "shelter", "aid kits",
)

_WARNING_TERMS: tuple[str, ...] = (
    "แจ้งเตือน", "ประกาศเตือน", "คำเตือน", "เฝ้าระวัง", "คำแนะนำ", "ขอให้ประชาชน",
    "เจ้าหน้าที่กำลังเร่ง", "อพยพประชาชน", "หนีขึ้นที่สูง", "หนีขึ้นดอย",
    "warning", "advisory", "alert", "evacuation order", "being evacuated", "preparedness",
)

_FIRST_PERSON_SOS_TERMS: tuple[str, ...] = (
    "ช่วยด้วย", "ช้วยด้วย", "ช่วยที", "ติดอยู่", "ติดค้าง", "ออกไม่ได้", "ออกประตูไม่ได้",
    "หายใจไม่ออก", "อากาศเริ่มไม่พอ", "โทรหาใครไม่ติด", "อยู่บนหลังคา", "น้ำเข้ามาในบ้าน",
    "help me", "help us", "sos", "we are trapped", "i am trapped", "trapped inside",
    "can't breathe", "cant breathe", "stuck in", "please rescue",
)

_METAPHOR_CONTEXT_TERMS: tuple[str, ...] = (
    "งานท่วมหัว", "เอาตัวไม่รอด", "สอบไฟนอล", "ในใจเธอ", "ไฟไหม้ในใจ", "รถติดเหมือน",
    "โลกจะแตก", "หัวร้อน", "ใจสลาย", "พังพินาศ", "เหมือนโดนระเบิด", "เดดไลน์",
    "drowning in work", "bombed the exam", "heart on fire", "traffic apocalypse",
    "end of the world", "dying of laughter",
)

_POSITIVE_SENTIMENT_TERMS: tuple[str, ...] = (
    *_RELIEF_POSITIVE_TERMS,
    "ช่วยเหลือ", "น้ำใจ", "บริจาค", "อาสาสมัคร", "เปิดรับบริจาค",
    "donate", "donations", "volunteers", "helping", "support",
)

_NEGATIVE_SENTIMENT_TERMS: tuple[str, ...] = (
    *_PANIC_TERMS,
    "ถล่ม", "พังถล่ม", "เสียหาย", "พังเสียหาย", "ไฟไหม้", "ไฟใหม้", "น้ำท่วม", "เขื่อนแตก",
    "สารเคมีรั่ว", "แก๊สรั่ว", "ดินถล่ม", "แผ่นดินยุบ", "ไฟดับ", "ควันดำ", "ควันเต็ม",
    "collapsed", "destroyed", "damage", "damaged", "severe", "ruptured", "killed",
    "dead", "injured", "missing", "fatal", "blaze", "flooded",
)

# Entity extraction patterns
_THAI_PROVINCE_OR_PLACE_RE = re.compile(
    r"(?:จ\.|จังหวัด|อ\.|อำเภอ|เขต|แขวง|ต\.|ตำบล|ถนน|ซอย|แยก|สะพาน|หมู่บ้าน|นิคมอุตสาหกรรม|ศาลาประชาคม|ตึก|อาคาร|โรงพยาบาล|โรงเรียน|หอ)"
    r"[\u0E00-\u0E7F0-9a-zA-Z-]{1,24}"
)
_FLOOR_RE = re.compile(r"(?:ชั้น\s*\d+|floor\s*\d+|\d+(?:st|nd|rd|th)\s+floor)", re.IGNORECASE)
_THAI_KNOWN_PLACES: tuple[str, ...] = (
    "กรุงเทพ", "เชียงใหม่", "เชียงราย", "ภูเก็ต", "ขอนแก่น", "หาดใหญ่", "สงขลา",
    "โคราช", "นครราชสีมา", "อุบลราชธานี", "สุโขทัย", "อยุธยา", "ปทุมธานี", "นนทบุรี",
    "สมุทรปราการ", "ระยอง", "ชลบุรี", "แม่สาย", "น่าน", "แพร่", "ลำปาง", "ตาก",
    "นิคมอุตสาหกรรม", "ศาลาประชาคม", "ศูนย์ชุมชน", "ทางหลวง", "ตัวเมือง",
)
_EN_PLACE_RE = re.compile(
    r"\b(?:near|at|in)\s+(?:the\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?|highway|community center|downtown|city|low-lying areas)\b"
)

_VULNERABLE_GROUPS: dict[str, tuple[str, ...]] = {
    "เด็กเล็ก": ("เด็กเล็ก", "เด็ก", "ทารก", "baby", "infant", "child", "children", "kids"),
    "ผู้สูงอายุ": ("ผู้สูงอายุ", "คนแก่", "คุณยาย", "คุณตา", "แม่", "พ่อ", "elderly", "senior"),
    "ผู้ป่วย / ผู้พิการ": ("ผู้ป่วย", "ติดเตียง", "ผู้พิการ", "คนท้อง", "pregnant", "patient", "disabled"),
}

_NEEDS_CATALOG: dict[str, tuple[str, ...]] = {
    "กู้ภัย / อพยพด่วน": (
        "ช่วยด้วย", "ช้วยด้วย", "ช่วยที", "กู้ภัย", "ติดอยู่", "ติดค้าง", "อพยพ", "เรือ",
        "rescue", "trapped", "evacuate", "evacuation", "sos", "help me", "help us",
    ),
    "น้ำดื่ม": ("น้ำดื่ม", "bottled water", "drinking water", "water"),
    "อาหาร": ("ข้าวกล่อง", "อาหาร", "food", "meals"),
    "เวชภัณฑ์ / การแพทย์": ("เวชภัณฑ์", "ยา", "ปฐมพยาบาล", "หายใจไม่ออก", "หมดสติ", "บาดเจ็บ", "medical", "medicine", "injured"),
    "เสื้อชูชีพ / ผ้าห่ม": ("เสื้อชูชีพ", "ผ้าห่ม", "ถุงยังชีพ", "blankets", "life jacket", "supplies"),
    "อาสาสมัคร": ("อาสาสมัคร", "อาสา", "volunteer", "volunteers"),
}


def _match_terms(text_lower: str, terms: tuple[str, ...]) -> list[str]:
    hits: list[str] = []
    for term in terms:
        if term.isascii():
            if re.search(rf"\b{re.escape(term)}\b", text_lower):
                hits.append(term)
        elif term in text_lower:
            hits.append(term)
    return hits


def detect_disaster_type_extended(text: str) -> str:
    """Detect primary disaster type across 8 categories (or 'none')."""
    if not text:
        return "none"
    t_norm = normalize_text(text).lower()
    scores: dict[str, int] = {}
    for dtype, terms in _DISASTER_PATTERNS.items():
        hits = len(_match_terms(t_norm, terms))
        if hits > 0:
            scores[dtype] = hits
    if not scores:
        return "none"
    # Prefer specific disaster categories over generic "other" if tied
    return max(scores.items(), key=lambda item: (item[1], item[0] != "other"))[0]


def _extract_entities(text: str) -> dict[str, list[str]]:
    t_norm = normalize_text(text)
    t_lower = t_norm.lower()

    locations: list[str] = []
    seen_loc: set[str] = set()

    def _add_loc(val: str) -> None:
        v = val.strip(" ,.!?:;()[]")
        if len(v) >= 2 and v.lower() not in seen_loc:
            seen_loc.add(v.lower())
            locations.append(v)

    for place in _THAI_KNOWN_PLACES:
        if place in t_norm:
            _add_loc(place)
    for m in _THAI_PROVINCE_OR_PLACE_RE.finditer(t_norm):
        _add_loc(m.group(0))
    for m in _FLOOR_RE.finditer(t_norm):
        _add_loc(m.group(0))
    for m in _EN_PLACE_RE.finditer(t_norm):
        _add_loc(m.group(1))

    vulnerable = [
        label
        for label, terms in _VULNERABLE_GROUPS.items()
        if _match_terms(t_lower, terms)
    ]
    needs = [
        label
        for label, terms in _NEEDS_CATALOG.items()
        if _match_terms(t_lower, terms)
    ]

    return {
        "locations": locations[:5],
        "vulnerable_groups": vulnerable,
        "needs": needs[:5],
    }


def is_likely_metaphor(text: str) -> bool:
    """Return True when text contains strong figurative/metaphor cues and no physical disaster cues."""
    t_lower = normalize_text(text).lower()
    meta_hits = _count_lexicon_hits(t_lower, METAPHOR_LEXICON) + len(_match_terms(t_lower, _METAPHOR_CONTEXT_TERMS))
    if meta_hits == 0:
        return False
    # Concrete physical disaster indicators override metaphor suspicion
    physical_cues = (
        "บาดเจ็บ", "เสียชีวิต", "ผู้ประสบภัย", "กู้ภัย", "โรงพยาบาล", "ตึกถล่ม", "อาคารถล่ม",
        "ควันดำ", "ควันเต็ม", "แก๊สรั่ว", "สารเคมีรั่ว", "เขื่อนแตก", "น้ำท่วมบ้าน", "มิดหลังคา",
        "ติดอยู่ในลิฟต์", "แผ่นดินไหว", "อพยพ",
        "injured", "dead", "killed", "earthquake", "wildfire", "gas leak", "evacuate", "collapsed",
    )
    return not _match_terms(t_lower, physical_cues)


def analyze_nlp_insights(text: str, severity: str | None = None) -> dict[str, Any]:
    """Compute local Sentiment, Emotion/Panic, Intent, Disaster Type, and Entities."""
    t_norm = normalize_text(text or "")
    t_lower = t_norm.lower()

    negation_hits = _count_lexicon_hits(t_lower, NEGATION_LEXICON)
    metaphor = is_likely_metaphor(t_norm)
    disaster_code = "none" if metaphor else detect_disaster_type_extended(t_norm)

    panic_hits = len(_match_terms(t_lower, _PANIC_TERMS))
    fear_hits = len(_match_terms(t_lower, _FEAR_ANXIETY_TERMS))
    sympathy_hits = len(_match_terms(t_lower, _SADNESS_SYMPATHY_TERMS))
    relief_pos_hits = len(_match_terms(t_lower, _RELIEF_POSITIVE_TERMS))
    relief_coord_hits = len(_match_terms(t_lower, _RELIEF_COORD_TERMS))
    warning_hits = len(_match_terms(t_lower, _WARNING_TERMS))
    sos_hits = len(_match_terms(t_lower, _FIRST_PERSON_SOS_TERMS))
    urgency_level, _ = urgency_keywords(t_norm)

    excl_count = t_norm.count("!")
    quest_count = t_norm.count("?")

    # 1. Intent classification
    if metaphor:
        intent_code = "metaphor_or_non_disaster"
    elif negation_hits > 0 and relief_pos_hits > 0:
        intent_code = "sympathy_update"
    elif negation_hits > 0 and panic_hits == 0:
        intent_code = "official_warning"
    elif relief_coord_hits >= 1 and sos_hits == 0 and urgency_level != "Critical":
        intent_code = "relief_coordination"
    elif (sos_hits > 0 or urgency_level == "Critical") and negation_hits == 0:
        intent_code = "first_person_sos"
    elif warning_hits > 0 and sos_hits == 0:
        intent_code = "official_warning"
    elif sympathy_hits > 0 and disaster_code == "none":
        intent_code = "sympathy_update"
    elif disaster_code != "none":
        intent_code = "eyewitness_report"
    elif relief_pos_hits > 0 or sympathy_hits > 0:
        intent_code = "sympathy_update"
    else:
        intent_code = "metaphor_or_non_disaster"

    # 2. Emotion & Panic score (0-100)
    if metaphor:
        emotion_label = "Frustration / Sarcasm"
        panic_score = 12
    elif negation_hits > 0 and (relief_pos_hits > 0 or panic_hits == 0):
        emotion_label = "Relief / Gratitude" if relief_pos_hits > 0 else "Informative / Neutral"
        panic_score = 8
    elif relief_coord_hits > 0 and sos_hits == 0 and urgency_level != "Critical":
        emotion_label = "Informative / Neutral"
        panic_score = 18
    elif (sos_hits > 0 or urgency_level == "Critical" or panic_hits >= 2) and negation_hits == 0:
        emotion_label = "Panic / Distress"
        panic_score = min(98, 72 + panic_hits * 7 + min(excl_count, 3) * 4)
    elif panic_hits >= 1 and negation_hits == 0:
        emotion_label = "Panic / Distress" if severity == "Critical" else "Fear / Anxiety"
        panic_score = min(88, 58 + panic_hits * 8 + fear_hits * 5 + min(excl_count, 2) * 4)
    elif fear_hits > 0 or (disaster_code != "none" and quest_count > 0):
        emotion_label = "Fear / Anxiety"
        panic_score = min(75, 38 + fear_hits * 9 + min(excl_count + quest_count, 3) * 4)
    elif sympathy_hits > 0:
        emotion_label = "Sadness / Sympathy"
        panic_score = 22
    elif relief_pos_hits > 0:
        emotion_label = "Relief / Gratitude"
        panic_score = 5
    elif disaster_code != "none":
        emotion_label = "Informative / Neutral"
        panic_score = 35 if severity in ("Critical", "High") else 20
    else:
        emotion_label = "Informative / Neutral"
        panic_score = 5

    # 3. Sentiment polarity (-1.0 to +1.0)
    pos_hits = len(_match_terms(t_lower, _POSITIVE_SENTIMENT_TERMS))
    neg_hits = len(_match_terms(t_lower, _NEGATIVE_SENTIMENT_TERMS))

    if metaphor:
        sent_score = -0.35
        sent_label = "Negative"
    elif negation_hits > 0 and relief_pos_hits > 0:
        sent_score = round(min(0.85, 0.45 + 0.15 * relief_pos_hits), 2)
        sent_label = "Positive"
    elif negation_hits > 0:
        sent_score = 0.05
        sent_label = "Neutral"
    elif intent_code == "relief_coordination":
        sent_score = round(min(0.75, 0.35 + 0.1 * pos_hits), 2)
        sent_label = "Positive"
    else:
        raw_balance = (pos_hits * 1.1) - (neg_hits * 1.0 + panic_hits * 0.6 + fear_hits * 0.4)
        if raw_balance <= -0.5:
            sent_score = round(max(-0.98, -0.35 + raw_balance * 0.12), 2)
            sent_label = "Negative"
        elif raw_balance >= 0.5:
            sent_score = round(min(0.95, 0.25 + raw_balance * 0.15), 2)
            sent_label = "Positive"
        else:
            sent_score = round(max(-0.2, min(0.2, raw_balance * 0.15)), 2)
            sent_label = "Neutral"

    entities = {"locations": [], "vulnerable_groups": [], "needs": []} if metaphor else _extract_entities(t_norm)

    return {
        "source": "local",
        "sentiment": {
            "label": sent_label,
            "th_label": SENTIMENT_LABELS[sent_label],
            "score": sent_score,
        },
        "emotion": {
            "label": emotion_label,
            "th_label": EMOTION_LABELS[emotion_label],
            "panic_score": int(panic_score),
        },
        "intent": {
            "code": intent_code,
            "th_label": INTENT_LABELS[intent_code],
        },
        "disaster_type": {
            "code": disaster_code,
            "th_label": DISASTER_TYPE_LABELS[disaster_code],
        },
        "entities": entities,
    }


def merge_gemini_insights(local_insights: dict[str, Any], gemini_json: dict[str, Any] | None) -> dict[str, Any]:
    """Refine local NLP insights with validated fields from Gemini's JSON response."""
    if not isinstance(gemini_json, dict):
        return local_insights

    merged = {
        "source": local_insights.get("source", "local"),
        "sentiment": dict(local_insights.get("sentiment", {})),
        "emotion": dict(local_insights.get("emotion", {})),
        "intent": dict(local_insights.get("intent", {})),
        "disaster_type": dict(local_insights.get("disaster_type", {})),
        "entities": {
            "locations": list(local_insights.get("entities", {}).get("locations", [])),
            "vulnerable_groups": list(local_insights.get("entities", {}).get("vulnerable_groups", [])),
            "needs": list(local_insights.get("entities", {}).get("needs", [])),
        },
    }

    updated = False

    # Sentiment
    raw_sent = str(gemini_json.get("sentiment") or "").strip()
    sent_lookup = {k.lower(): k for k in SENTIMENT_LABELS}
    if raw_sent.lower() in sent_lookup:
        canon = sent_lookup[raw_sent.lower()]
        merged["sentiment"]["label"] = canon
        merged["sentiment"]["th_label"] = SENTIMENT_LABELS[canon]
        if canon == "Positive" and merged["sentiment"].get("score", 0.0) <= 0:
            merged["sentiment"]["score"] = 0.55
        elif canon == "Negative" and merged["sentiment"].get("score", 0.0) >= 0:
            merged["sentiment"]["score"] = -0.65
        elif canon == "Neutral":
            merged["sentiment"]["score"] = 0.0
        updated = True

    # Emotion
    raw_emo = str(gemini_json.get("emotion") or "").strip()
    emo_lookup = {k.lower(): k for k in EMOTION_LABELS}
    if raw_emo.lower() in emo_lookup:
        canon = emo_lookup[raw_emo.lower()]
        merged["emotion"]["label"] = canon
        merged["emotion"]["th_label"] = EMOTION_LABELS[canon]
        updated = True

    raw_panic = gemini_json.get("panic_score")
    if isinstance(raw_panic, (int, float)) and not isinstance(raw_panic, bool):
        merged["emotion"]["panic_score"] = max(0, min(100, int(round(raw_panic))))
        updated = True

    # Intent
    raw_intent = str(gemini_json.get("intent") or "").strip().lower()
    if raw_intent in INTENT_LABELS:
        merged["intent"]["code"] = raw_intent
        merged["intent"]["th_label"] = INTENT_LABELS[raw_intent]
        updated = True

    # Disaster type
    raw_dtype = str(gemini_json.get("disaster_type") or "").strip().lower()
    if raw_dtype in DISASTER_TYPE_LABELS:
        merged["disaster_type"]["code"] = raw_dtype
        merged["disaster_type"]["th_label"] = DISASTER_TYPE_LABELS[raw_dtype]
        updated = True

    # Entities (merge unique clean strings)
    for key in ("locations", "vulnerable_groups", "needs"):
        raw_vals = gemini_json.get(key)
        if isinstance(raw_vals, list):
            existing = list(merged["entities"][key])
            seen = {item.lower() for item in existing}
            for item in raw_vals:
                val = str(item or "").strip()
                if 1 <= len(val) <= 60 and val.lower() not in seen:
                    seen.add(val.lower())
                    existing.append(val)
            merged["entities"][key] = existing[:6]
            if raw_vals:
                updated = True

    if updated:
        merged["source"] = "hybrid"
    return merged
