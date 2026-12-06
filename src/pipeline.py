"""Pipeline หลัก: SVM (ระดับความรุนแรง) -> FAISS (ค้นคู่มือ) -> Gemini (สรุปคำแนะนำ)

ไม่มี fallback ที่ทำงานแบบเงียบๆ: ถ้าส่วนไหนใช้ไม่ได้ จะแจ้งใน `warnings` ให้ผู้ใช้เห็นเสมอ
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .classifier import SeverityClassifier, SeverityResult
from .config import LOG_REQUESTS, MAX_INPUT_CHARS, MIN_SUPPORTED_SCRIPT_RATIO, MIN_TOKENS
from .guardrails import finalize_advice, guard_llm_output, log_request, redact_pii
from .llm import GeminiAdvisor, build_prompt
from .preprocess import clean_text
from .rag import ManualRetriever, Retrieved, detect_disaster_types


class InvalidInput(ValueError):
    """ข้อความที่วิเคราะห์ไม่ได้ (ว่าง / ไม่มีเนื้อหา) — ข้อความ error แสดงให้ผู้ใช้ได้โดยตรง"""


@dataclass
class InputCheck:
    text: str                     # ข้อความที่จะใช้ต่อ (ตัดความยาวแล้ว)
    warnings: list[str]
    force_uncertain: bool         # บังคับให้ถือว่า "ไม่แน่ใจ" แม้โมเดลจะมั่นใจ


_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def check_input(text) -> InputCheck:
    """ตรวจข้อความก่อนเข้าระบบ

    - ว่าง / มีแค่ลิงก์ อีโมจิ สัญลักษณ์ หรือตัวเลข  -> InvalidInput
    - ไม่มีอักษรไทยหรือละตินเลย (จีนล้วน ฯลฯ)       -> InvalidInput
    - ยาวเกิน MAX_INPUT_CHARS                     -> ตัด + เตือน
    - ภาษาที่ไม่รองรับปนอยู่เกินครึ่ง                 -> เตือน + ไม่แน่ใจ
      (โมเดลเรียนจากภาษาไทย/อังกฤษเท่านั้น ข้อความภาษาอื่นจะได้ Low แบบมั่นใจสูงซึ่งอันตราย)
    - สั้นเกินไป                                  -> เตือน + ไม่แน่ใจ
    """
    if text is None or not str(text).strip():
        raise InvalidInput("กรุณาป้อนข้อความแจ้งเหตุ")
    text = str(text).strip()
    warnings: list[str] = []
    force_uncertain = False

    if len(text) > MAX_INPUT_CHARS:
        text = text[:MAX_INPUT_CHARS]
        warnings.append(f"ข้อความยาวเกิน {MAX_INPUT_CHARS:,} ตัวอักษร — ใช้เฉพาะส่วนต้น")

    letters = [ch for ch in _URL_RE.sub(" ", text) if ch.isalpha()]
    supported = sum(1 for ch in letters if "฀" <= ch <= "๿" or ch.isascii())
    if letters and supported == 0:
        raise InvalidInput("ระบบรองรับเฉพาะภาษาไทยและภาษาอังกฤษ — กรุณาพิมพ์ข้อความแจ้งเหตุเป็นภาษาไทยหรืออังกฤษ")

    cleaned = clean_text(text)
    if not re.search(r"[a-zก-ฮ]", cleaned):
        raise InvalidInput("ข้อความไม่มีเนื้อหาที่วิเคราะห์ได้ (มีแค่ลิงก์ อีโมจิ สัญลักษณ์ หรือตัวเลข) — กรุณาอธิบายเหตุการณ์")

    if supported / len(letters) < MIN_SUPPORTED_SCRIPT_RATIO:
        warnings.append("ระบบรองรับเฉพาะภาษาไทยและภาษาอังกฤษ — ผลการประเมินของข้อความนี้เชื่อถือไม่ได้")
        force_uncertain = True
    elif len(cleaned.split()) < MIN_TOKENS and len(cleaned) < 15:
        warnings.append("ข้อความสั้นมาก — ผลการประเมินอาจไม่แม่นยำ กรุณาอธิบายเหตุการณ์เพิ่มเติม")
        force_uncertain = True
    return InputCheck(text, warnings, force_uncertain)


@dataclass
class Recommendation:
    severity: SeverityResult
    disaster_types: list[str]
    sources: list[Retrieved]
    advice: str
    warnings: list[str] = field(default_factory=list)
    guard_notes: list[str] = field(default_factory=list)   # สิ่งที่ guardrail ทำกับคำตอบ
    llm_used: bool = False                                 # คำตอบมาจาก Gemini (ผ่าน guardrail) หรือไม่


class DisasterAdvisor:
    def __init__(self, classifier=None, retriever=None, llm=None, load_llm: bool = True,
                 log: bool = LOG_REQUESTS):
        self.log = log
        self.warnings_on_load: list[str] = []
        self.classifier = classifier or SeverityClassifier.load()
        self.retriever = retriever or ManualRetriever()
        self.llm = llm
        if self.llm is None and load_llm:
            try:
                self.llm = GeminiAdvisor()
            except Exception as e:
                self.warnings_on_load.append(f"ใช้ Gemini ไม่ได้ ({e}) — จะแสดงเฉพาะข้อความจากคู่มือ")

    def run(self, news_text: str) -> Recommendation:
        """ประมวลผลข้อความ 1 ข้อความ — raise InvalidInput ถ้าข้อความวิเคราะห์ไม่ได้"""
        t0 = time.time()
        checked = check_input(news_text)
        news_text = checked.text
        warnings = list(self.warnings_on_load) + checked.warnings
        severity = self.classifier.predict(news_text)
        severity.uncertain = severity.uncertain or checked.force_uncertain
        if severity.uncertain and not checked.force_uncertain:
            warnings.append(
                f"โมเดลไม่มั่นใจ (ความมั่นใจ {severity.confidence:.0%}) — โปรดใช้วิจารณญาณ"
            )
        dtypes = detect_disaster_types(news_text)
        hits = self.retriever.search(news_text, disaster_types=dtypes)
        if not hits:
            warnings.append("ไม่พบเนื้อหาที่เกี่ยวข้องในคู่มือ")
        context = "\n\n".join(
            f"[คู่มือ: {h.chunk.source}{f' หน้า {h.chunk.page}' if h.chunk.page else ''}]\n{h.chunk.text}"
            for h in hits
        )

        # ข้อความที่ออกนอกเครื่อง (Gemini, log) ต้องซ่อนข้อมูลส่วนบุคคลก่อน
        safe_text, pii = redact_pii(news_text)
        guard_notes: list[str] = []
        if pii and self.llm is not None:
            guard_notes.append("ซ่อน" + "/".join(pii) + "ก่อนส่งให้ Gemini")

        llm_used = False
        advice = None
        if self.llm is not None:
            try:
                raw = self.llm.generate(build_prompt(severity.level, safe_text, context, severity.uncertain))
                guarded = guard_llm_output(raw, severity.level, context)
                guard_notes.extend(guarded.notes)
                if guarded.ok:
                    advice, llm_used = guarded.text, True
            except Exception as e:
                warnings.append(str(e))
        if advice is None:
            advice = self._fallback_advice(hits, severity.level, llm_available=self.llm is not None)

        rec = Recommendation(severity, dtypes, hits, advice, warnings, guard_notes, llm_used)
        if self.log:
            log_request({
                "text": safe_text,
                "severity": severity.level,
                "model_severity": severity.model_level,
                "confidence": round(severity.confidence, 3),
                "uncertain": severity.uncertain,
                "rule_keywords": severity.matched_keywords if severity.rule_override else [],
                "disaster_types": dtypes,
                "sources": [{"source": h.chunk.source, "page": h.chunk.page, "score": round(h.score, 3)} for h in hits],
                "llm_used": llm_used,
                "guard_notes": guard_notes,
                "warnings": warnings,
                "latency_s": round(time.time() - t0, 2),
            })
        return rec

    @staticmethod
    def _fallback_advice(hits: list[Retrieved], severity_level: str, llm_available: bool) -> str:
        """เมื่อไม่ใช้คำตอบ LLM: แสดงข้อความจากคู่มือตรงๆ (ระบุชัดว่าไม่ใช่คำตอบจาก AI)"""
        why = "ไม่ได้ใช้คำตอบจาก Gemini" if llm_available else "เรียก Gemini ไม่ได้"
        parts = [f"**(แสดงข้อความจากคู่มือโดยตรง เนื่องจาก{why})**"]
        for h in hits:
            page = f" หน้า {h.chunk.page}" if h.chunk.page else ""
            parts.append(f"**{h.chunk.source}{page}**\n\n{h.chunk.text}")
        if not hits:
            parts.append("ไม่พบคำแนะนำที่เกี่ยวข้องในคู่มือ — โปรดติดต่อหน่วยงานตามเบอร์ด้านล่าง")
        return finalize_advice("\n\n---\n\n".join(parts), severity_level)
