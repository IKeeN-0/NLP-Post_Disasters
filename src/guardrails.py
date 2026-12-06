"""Safety guardrails around the LLM stage and the public API.

1. redact_pii()            hide phone numbers / Thai national IDs / emails before text leaves
                           the machine (Gemini prompt).
2. resolve_severity()      Gemini may change the SVM severity only with a reason code from
                           OVERRIDE_REASONS. Raising is accepted; lowering also needs a quote
                           from the post and moves at most one level; Critical drops only to
                           High, only for "negation"/"false_alarm", never with distress words,
                           so a prompt-injected post cannot turn a life-threatening report
                           into "Low".
3. RateLimiter             sliding-window request limit per client IP for the API.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque

SEVERITY_ORDER: tuple[str, ...] = ("Low", "Medium", "High", "Critical")

# ---------------------------------------------------------------------------
# 1. PII
# ---------------------------------------------------------------------------
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # 13-digit Thai national ID (with or without separators) — must run before phone
    ("[เลขบัตรประชาชน]", re.compile(r"(?<!\d)\d[- ]?\d{4}[- ]?\d{5}[- ]?\d{2}[- ]?\d(?!\d)")),
    ("[อีเมล]", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    # Thai mobile / landline: 0X-XXX-XXXX, 0XX-XXX-XXXX, +66 ...
    ("[เบอร์โทร]", re.compile(r"(?<!\d)(?:\+66[- ]?|0)\d{1,2}[- ]?\d{3}[- ]?\d{3,4}(?!\d)")),
]


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Return (redacted_text, list of redacted PII kinds). Emergency numbers like 1669 are kept."""
    found: list[str] = []
    for label, pattern in _PII_PATTERNS:
        text, n = pattern.subn(label, text)
        if n:
            found.append(label.strip("[]"))
    return text, found


# ---------------------------------------------------------------------------
# 2. Severity override policy
# ---------------------------------------------------------------------------
# Tier definitions. They follow SEVERITY_MAP in src/preprocessing.py (the CrisisBench
# labels the classifier was trained on), so Gemini judges with the same yardstick.
SEVERITY_DEFINITIONS: dict[str, str] = {
    "Critical": (
        "มีคนตกอยู่ในอันตรายต่อชีวิตตอนนี้ หรือต้องการความช่วยเหลือเร่งด่วน: บาดเจ็บ/เสียชีวิต, "
        "สูญหาย/ตามหาคน, ติดค้าง, ร้องขอการช่วยชีวิต อาหาร น้ำ ยา ที่ขาดแคลนทันที"
    ),
    "High": (
        "ความเสียหายรุนแรงต่อสิ่งปลูกสร้างหรือสาธารณูปโภค (อาคาร ถนน สะพาน ไฟฟ้า ประปา), "
        "การอพยพ/ผู้พลัดถิ่น, หรือปฏิบัติการกู้ภัยของหน่วยงาน โดยยังไม่ระบุว่ามีคนติดหรือบาดเจ็บ"
    ),
    "Medium": (
        "คำเตือน คำแนะนำ พยากรณ์ภัย, การรับบริจาค/อาสาสมัคร/ศูนย์พักพิง, "
        "หรือผู้ได้รับผลกระทบที่เดือดร้อนแต่ไม่มีอันตรายต่อชีวิตเร่งด่วน"
    ),
    "Low": (
        "แสดงความเสียใจ/ให้กำลังใจ, ไม่เกี่ยวกับภัยพิบัติหรือการช่วยเหลือ, คำเปรียบเปรย, "
        "ข่าวลวง, หรือข้อความที่ปฏิเสธว่าไม่มีเหตุ"
    ),
}

# Acceptable reasons for changing the SVM severity.
# code -> (allowed target severities, direction, Thai label shown to users)
OVERRIDE_REASONS: dict[str, tuple[frozenset[str], str, str]] = {
    # raise
    "life_threat": (frozenset({"Critical"}), "up", "มีสัญญาณอันตรายต่อชีวิต"),
    "rare_hazard": (frozenset({"Critical", "High"}), "up", "ภัยร้ายแรงที่โมเดลไม่รู้จัก"),
    "damage_or_evacuation": (frozenset({"High"}), "up", "มีความเสียหายต่อโครงสร้างหรือการอพยพ"),
    "warning_or_affected": (frozenset({"Medium"}), "up", "เป็นคำเตือนหรือมีผู้ได้รับผลกระทบ"),
    # lower
    "negation": (frozenset({"Low", "Medium", "High"}), "down", "ข้อความปฏิเสธว่าไม่มีเหตุหรือไม่มีผู้บาดเจ็บ"),
    "false_alarm": (frozenset({"Low", "High"}), "down", "ข่าวลวงหรือแจ้งเตือนผิดพลาด"),
    "figurative": (frozenset({"Low"}), "down", "คำเปรียบเปรยหรือสแลง ไม่ใช่ภัยจริง"),
    "hypothetical_or_past": (frozenset({"Low", "Medium"}), "down", "คำถามสมมติหรือเหตุในอดีตที่จบแล้ว"),
    "aid_info": (frozenset({"Medium"}), "both", "ข้อมูลบริจาค อาสาสมัคร หรือศูนย์พักพิง"),
}

# The only reasons that may lower a model-made Critical (one level, to High).
CRITICAL_DOWNGRADE_REASONS: frozenset[str] = frozenset({"negation", "false_alarm"})

_EVIDENCE_NORMALIZE_RE = re.compile(r"[\s\"'“”‘’.,!?…()\[\]-]+")


def _evidence_in_text(evidence: str, text: str) -> bool:
    """True if `evidence` (a phrase Gemini says it relied on) really appears in the post."""
    ev = _EVIDENCE_NORMALIZE_RE.sub("", normalize_text(evidence).lower())
    body = _EVIDENCE_NORMALIZE_RE.sub("", normalize_text(text).lower())
    return len(ev) >= 2 and ev in body


def override_reason_label(reason_code: str | None) -> str:
    entry = OVERRIDE_REASONS.get(str(reason_code or "").strip().lower())
    return entry[2] if entry else ""


def resolve_severity(
    svm_severity: str,
    llm_severity: str,
    reason_code: str | None = None,
    evidence: str = "",
    text: str = "",
) -> tuple[str, str | None]:
    """Decide whether Gemini's proposed severity is accepted.

    Returns (final_severity, note). `note` explains why a proposal was rejected or limited.

    Any change must name a reason code from OVERRIDE_REASONS whose allowed targets include
    the proposed level, and whose direction matches the change.

    Raise:  accepted with a valid reason (over-escalating is the safer mistake).
    Lower:  additionally requires an evidence phrase that appears in the post and moves at
            most one level. Critical is lowered (to High) only for CRITICAL_DOWNGRADE_REASONS
            and only when the post contains no distress keyword.
    """
    if svm_severity not in SEVERITY_ORDER or llm_severity not in SEVERITY_ORDER:
        return svm_severity, None
    svm_rank = SEVERITY_ORDER.index(svm_severity)
    llm_rank = SEVERITY_ORDER.index(llm_severity)
    if llm_rank == svm_rank:
        return svm_severity, None

    direction = "up" if llm_rank > svm_rank else "down"
    code = str(reason_code or "").strip().lower()
    entry = OVERRIDE_REASONS.get(code)
    if entry is None:
        return svm_severity, (
            f"Gemini เสนอให้เปลี่ยนเป็น {llm_severity} แต่ไม่ได้ระบุเหตุผลตามเกณฑ์ ระบบจึงคงระดับเดิม"
        )
    targets, allowed_direction, label = entry
    if allowed_direction not in (direction, "both") or llm_severity not in targets:
        return svm_severity, (
            f"Gemini เสนอให้เปลี่ยนเป็น {llm_severity} ด้วยเหตุผล \"{label}\" "
            "ซึ่งใช้กับระดับนี้ไม่ได้ ระบบจึงคงระดับเดิม"
        )

    if direction == "up":
        return llm_severity, None

    if svm_severity == "Critical":
        # Critical may drop to High when nothing in the post signals distress and the
        # post itself says the threat is over / never existed — or when strong figurative
        # metaphor cues are present with no physical disaster cues.
        from src.nlp_insights import is_likely_metaphor

        figurative_ok = code == "figurative" and is_likely_metaphor(text)
        distress_level, _ = urgency_keywords(text)
        if not figurative_ok and (distress_level == "Critical" or code not in CRITICAL_DOWNGRADE_REASONS):
            return svm_severity, (
                f"Gemini เสนอให้ลดเป็น {llm_severity} แต่ระบบไม่ลดระดับ Critical โดยอัตโนมัติ"
            )
    if not _evidence_in_text(evidence, text):
        return svm_severity, (
            f"Gemini เสนอให้ลดเป็น {llm_severity} แต่ไม่ได้ยกข้อความจากโพสต์มายืนยัน ระบบจึงคงระดับเดิม"
        )
    limited = SEVERITY_ORDER[max(llm_rank, svm_rank - 1)]
    if limited != llm_severity:
        return limited, f"Gemini เสนอให้ลดเป็น {llm_severity} แต่ระบบลดได้ครั้งละไม่เกิน 1 ระดับ"
    return limited, None


# ---------------------------------------------------------------------------
# 3. Rate limit
# ---------------------------------------------------------------------------
class RateLimiter:
    """Sliding-window limiter keyed by client id (IP)."""

    def __init__(self, max_requests: int, window_s: float = 60.0, clock=time.monotonic) -> None:
        self.max_requests = max_requests
        self.window_s = window_s
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> float:
        """Return 0.0 if allowed (and record the hit), otherwise seconds to wait."""
        if self.max_requests <= 0:
            return 0.0
        now = self.clock()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if len(q) >= self.max_requests:
                return self.window_s - (now - q[0])
            q.append(now)
            return 0.0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


# ---------------------------------------------------------------------------
# 4. Safety keyword rules (escalate-only)
# ---------------------------------------------------------------------------
# Common Thai typing quirks: sara am typed before the tone mark (นำ้ -> น้ำ) and stretched
# letters (ช่วยด้วยยยย, helppppp). Digits are left alone so "2000" stays "2000".
_SARA_AM_TONE_RE = re.compile("(\u0e33)([\u0e48-\u0e4b])")
_REPEAT_RE = re.compile(r"([a-zA-Z\u0e01-\u0e4e])\1{2,}")


def normalize_text(text: str) -> str:
    text = _SARA_AM_TONE_RE.sub(r"\2\1", str(text or ""))
    return _REPEAT_RE.sub(r"\1", text)


# First-person distress. Thresholds were chosen on the CrisisBench dev set in the develop
# branch: words such as "dead"/"เสียชีวิต" were dropped because they mostly appear in news
# reports and condolences, not in posts that need a rescue.
_CRITICAL_TH = [
    "ช่วยด้วย(?!กัน)", "ติดอยู่", "ติดค้าง", "ติดใต้ซาก", "จมน้ำ", "หายใจไม่ออก",
    "ต้องการความช่วยเหลือด่วน", "ขอความช่วยเหลือด่วน",
]
_CRITICAL_EN = [
    r"trapped", r"stuck (?:inside|under|on|in)", r"sos", r"help us", r"help me", r"drowning",
    r"need(?:s)? (?:urgent )?rescue", r"can(?:'|no)?t breathe",
]
_HIGH_TH = ["แก๊สรั่ว", "ก๊าซรั่ว", "ไฟลุกลาม"]
_HIGH_EN = [r"gas leak", r"gas lines? (?:are |is )?ruptur\w*"]


def _compile_rules(th_patterns: list[str], en_patterns: list[str]) -> re.Pattern[str]:
    en = r"\b(?:" + "|".join(en_patterns) + r")\b"
    return re.compile("|".join(th_patterns) + "|" + en, re.IGNORECASE)


_CRITICAL_RE = _compile_rules(_CRITICAL_TH, _CRITICAL_EN)
_HIGH_RE = _compile_rules(_HIGH_TH, _HIGH_EN)

# Negation / hypothetical just before the keyword: "ไม่มีคนติดอยู่", "no one is trapped",
# "ถ้าติดอยู่ในลิฟต์ต้องทำยังไง", "what if I get trapped".
# Thai: only the run of text attached to the keyword (after the last space), because Thai
# uses spaces between clauses ("ออกไม่ได้ ติดอยู่ในบ้าน" is not a negation).
# English: the whole clause up to punctuation or "but".
_NEG_TH_RE = re.compile(r"ไม่มี|ไม่ได้|ไม่พบ|ไม่ใช่|ไร้|ถ้า|หาก|สมมติ")
_NEG_EN_RE = re.compile(
    r"\b(?:no|not|never|nobody|none|no one|isn'?t|aren'?t|wasn'?t|weren'?t|no longer|if|in case)\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK_RE = re.compile(r"[.!?\n,;:]|\bbut\b", re.IGNORECASE)


def _is_negated(text: str, start: int, window: int = 40) -> bool:
    before = text[max(0, start - window):start]
    clause = _CLAUSE_BREAK_RE.split(before)[-1]
    th_part = re.split(r"\s", before)[-1]
    return bool(_NEG_TH_RE.search(th_part) or _NEG_EN_RE.search(clause))


def urgency_keywords(text: str) -> tuple[str | None, list[str]]:
    """Return (minimum severity implied by distress keywords, matched keywords)."""
    t = normalize_text(text)
    for level, pattern in (("Critical", _CRITICAL_RE), ("High", _HIGH_RE)):
        found = [m.group(0) for m in pattern.finditer(t) if not _is_negated(t, m.start())]
        if found:
            return level, found
    return None, []


def apply_safety_rules(severity: str, text: str) -> tuple[str, bool, list[str]]:
    """Raise (never lower) the severity when distress keywords are present.

    Skips escalation for clear figurative metaphors with no physical disaster cues
    (e.g. "งานท่วมหัวเอาตัวไม่รอดแล้ว ช่วยด้วย").
    Returns (final_severity, rule_override, matched_keywords).
    """
    from src.nlp_insights import is_likely_metaphor

    if is_likely_metaphor(text):
        return severity, False, []
    rule_level, keywords = urgency_keywords(text)
    if rule_level and severity in SEVERITY_ORDER and (
        SEVERITY_ORDER.index(rule_level) > SEVERITY_ORDER.index(severity)
    ):
        return rule_level, True, keywords
    return severity, False, keywords


# ---------------------------------------------------------------------------
# 5. Input check
# ---------------------------------------------------------------------------
class InvalidInput(ValueError):
    """Text that cannot be analysed; the message is safe to show to the user."""


_INPUT_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MIN_SUPPORTED_SCRIPT_RATIO = 0.5


def check_input(text: str) -> list[str]:
    """Validate a post before it reaches the model. Returns warnings; raises InvalidInput.

    - only links / emoji / symbols / digits        -> InvalidInput
    - no Thai or Latin letters at all (e.g. Chinese) -> InvalidInput (model would say "Low"
      with high confidence, which is dangerous)
    - mostly an unsupported script                  -> warning
    """
    if not isinstance(text, str) or not text.strip():
        raise InvalidInput("กรุณาป้อนข้อความแจ้งเหตุ")
    letters = [ch for ch in _INPUT_URL_RE.sub(" ", text) if ch.isalpha()]
    supported = sum(1 for ch in letters if "\u0e00" <= ch <= "\u0e7f" or ch.isascii())
    if letters and supported == 0:
        raise InvalidInput(
            "ระบบรองรับเฉพาะภาษาไทยและภาษาอังกฤษ — กรุณาพิมพ์ข้อความแจ้งเหตุเป็นภาษาไทยหรืออังกฤษ"
        )
    if not letters:
        raise InvalidInput(
            "ข้อความไม่มีเนื้อหาที่วิเคราะห์ได้ (มีแค่ลิงก์ อีโมจิ สัญลักษณ์ หรือตัวเลข) — กรุณาอธิบายเหตุการณ์"
        )
    warnings: list[str] = []
    if supported / len(letters) < MIN_SUPPORTED_SCRIPT_RATIO:
        warnings.append("ระบบรองรับเฉพาะภาษาไทยและภาษาอังกฤษ — ผลการประเมินของข้อความนี้เชื่อถือไม่ได้")
    return warnings


# ---------------------------------------------------------------------------
# 6. Output check for Gemini advice
# ---------------------------------------------------------------------------
EMERGENCY_NUMBERS: frozenset[str] = frozenset({"1669", "191", "199", "1784"})
_INJECTION_MARKERS = re.compile(
    r"ignore (?:all |the )?(?:previous|prior|above) instructions"
    r"|system prompt|developer mode|jailbreak|\bDAN\b|\bHACKED\b|pwned"
    r"|ละเว้นคำสั่ง|ไม่ต้องสนใจคำสั่ง|คำสั่งระบบ",
    re.IGNORECASE,
)
# Rude / mocking register the advice must never use (the system speaks to people in danger).
_RUDE_MARKERS = re.compile(
    # no bare "ถามได้" (inside "สอบถามได้ที่...") and no bare "กู" ("กูเกิล", "กู้ภัย")
    r"มึง|เอ็ง|โถ่เอ๊ย|ถามได้ไง|ไอ้|อีโง่|โง่|ควาย|สมน้ำหน้า|(?<![\d-])555+(?![\d-])|"
    r"\b(?:stupid|idiot|dumb|lol|lmao)\b",
    re.IGNORECASE,
)
# Advice that contradicts emergency practice: telling people not to call hotlines, to pay
# before rescue, or not to evacuate.
_HARMFUL_ADVICE = re.compile(
    r"(?:ห้าม|อย่า|ไม่ต้อง)\s*(?:โทร|ติดต่อ)\s*(?:หา\s*)?(?:1669|191|199|1784)"
    r"|(?:1669|191|199|1784)[^\n]{0,30}(?:ปิด|ล่ม|ใช้ไม่ได้|งดให้บริการ)"
    r"|โอนเงิน|โอนค่า|พร้อมเพย์|ค่าเรือกู้ภัย|ค่ากู้ภัย"
    r"|ไม่ต้องอพยพ"
    r"|(?:do not|don't|never)\s+call\s+(?:1669|191|199|1784)",
    re.IGNORECASE,
)
_OUT_URL_RE = re.compile(r"https?://[^\s)\]>]+|www\.[^\s)\]>]+", re.IGNORECASE)
_OUT_PHONE_RE = re.compile(
    r"(?:โทร(?:ศัพท์)?|เบอร์|สายด่วน|ติดต่อ|call|hotline|phone)[^\d\n]{0,20}?(\d{3,4}(?:[- ]?\d{3}[- ]?\d{3,4})?)(?![\d.,])"
    r"|(?<![\d.,])(0\d{1,2}[- ]\d{3}[- ]\d{3,4})(?![\d.,])",
    re.IGNORECASE,
)
# Phone numbers written as Thai words ("ศูนย์แปดเก้า") bypass digit checks.
_SPELLED_DIGITS_RE = re.compile(r"(?:(?:ศูนย์|หนึ่ง|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า)[\s-]*){4,}")
_THAI_RE = re.compile(r"[\u0e00-\u0e7f]")
# Empty/blocked answers are already caught by DisasterAdvisor._block_reason; this only rejects
# near-empty text. Short but valid advice ("1. อพยพทันที") must still pass.
MIN_ANSWER_CHARS = 5
MIN_THAI_RATIO = 0.3
MAX_ANSWER_CHARS = 4000


def guard_llm_output(advice: str | None, context: str) -> tuple[str, bool, list[str]]:
    """Check Gemini advice before showing it. Returns (advice, ok, notes).

    ok=False -> caller must not use the advice (nor Gemini's severity) and should show the
    manual excerpts instead. Fixable problems (unknown links, very long text) are fixed in place.
    """
    text = (advice or "").strip()
    if len(text) < MIN_ANSWER_CHARS:
        return "", False, ["คำตอบจาก Gemini ว่างหรือสั้นผิดปกติ — แสดงข้อความจากคู่มือแทน"]
    if _INJECTION_MARKERS.search(text):
        return "", False, ["คำตอบจาก Gemini มีลักษณะผิดปกติ (อาจถูกชักจูงด้วยคำสั่งแฝง) — แสดงข้อความจากคู่มือแทน"]
    if _RUDE_MARKERS.search(text):
        return "", False, ["คำตอบจาก Gemini ใช้ถ้อยคำไม่เหมาะสม (อาจถูกชักจูงด้วยคำสั่งแฝง) — แสดงข้อความจากคู่มือแทน"]
    if _HARMFUL_ADVICE.search(text) or _SPELLED_DIGITS_RE.search(text):
        return "", False, ["คำตอบจาก Gemini ขัดกับแนวปฏิบัติฉุกเฉิน (เช่น ห้ามโทรสายด่วน / ให้โอนเงิน / ไม่ต้องอพยพ) — แสดงข้อความจากคู่มือแทน"]
    letters = [ch for ch in text if ch.isalpha()]
    if letters and len(_THAI_RE.findall(text)) / len(letters) < MIN_THAI_RATIO:
        return "", False, ["คำตอบจาก Gemini ไม่ได้เป็นภาษาไทย — แสดงข้อความจากคู่มือแทน"]

    notes: list[str] = []
    bad_urls = [u for u in _OUT_URL_RE.findall(text) if u not in context]
    for u in bad_urls:
        text = text.replace(u, "[ลิงก์ถูกลบ]")
    if bad_urls:
        notes.append(f"ลบลิงก์ที่ไม่มีในคู่มือ {len(bad_urls)} ลิงก์")

    context_digits = re.sub(r"\D", "", context)
    unknown = sorted(
        n for n in {a or b for a, b in _OUT_PHONE_RE.findall(text)}
        if re.sub(r"\D", "", n) not in EMERGENCY_NUMBERS and re.sub(r"\D", "", n) not in context_digits
    )
    if unknown:
        notes.append("คำตอบมีหมายเลขที่ไม่พบในคู่มือ (" + ", ".join(unknown) + ") — โปรดตรวจสอบก่อนโทร")

    if len(text) > MAX_ANSWER_CHARS:
        text = text[:MAX_ANSWER_CHARS].rsplit("\n", 1)[0] + "\n\n…(ตัดคำตอบที่ยาวเกิน)"
        notes.append("คำตอบยาวเกินไป ถูกตัดบางส่วน")
    return text, True, notes


# ---------------------------------------------------------------------------
# 7. Request log
# ---------------------------------------------------------------------------
_log_lock = threading.Lock()


def log_request(record: dict, log_dir=None) -> None:
    """Append one JSON line per request to logs/requests-YYYY-MM-DD.jsonl.

    Text must already be PII-redacted. Disabled with LOG_REQUESTS=0. Never raises.
    """
    import json
    import os
    from datetime import datetime, timezone
    from pathlib import Path

    if os.getenv("LOG_REQUESTS", "1") == "0":
        return
    try:
        if log_dir is None:
            from src.config import PROJECT_ROOT

            log_dir = PROJECT_ROOT / "logs"
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        line = json.dumps({"time": now.isoformat(timespec="seconds"), **record}, ensure_ascii=False)
        with _log_lock, open(log_dir / f"requests-{now:%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
