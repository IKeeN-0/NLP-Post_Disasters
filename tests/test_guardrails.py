"""Guardrails: PII, ตรวจคำตอบ LLM, rate limit, การบล็อกของ Gemini (ไม่ต้องเรียก API จริง)"""
import json
from types import SimpleNamespace

from src.classifier import SeverityResult
from src.guardrails import (
    EMERGENCY_LINE, RateLimiter, finalize_advice, guard_llm_output, log_request, redact_pii,
)
from src.llm import GeminiAdvisor
from src.pipeline import DisasterAdvisor
from src.rag import Chunk, Retrieved

THAI_ANSWER = (
    "สรุปสถานการณ์: น้ำท่วมบ้านเรือนในพื้นที่ต่ำ\n"
    "สิ่งที่ควรทำ: ตัดสวิตช์ไฟ ย้ายของขึ้นที่สูง และอพยพไปยังจุดปลอดภัยตามคู่มือ\n"
    "เบอร์ติดต่อ: 1784"
)
CONTEXT = "[คู่มือ: flood.pdf หน้า 3]\nตัดสวิตช์ไฟก่อนน้ำเข้าบ้าน ติดต่อเทศบาล โทร 02-123-4567"


# ---------------------------------------------------------------------------
# PII
# ---------------------------------------------------------------------------
def test_redact_phone_id_email():
    text, found = redact_pii("ติดอยู่บ้าน โทร 081-234-5678 บัตร 1-1037-00123-45-6 อีเมล a.b@test.com")
    assert "081" not in text and "00123" not in text and "a.b@test.com" not in text
    assert "[เบอร์โทร]" in text and "[เลขบัตรประชาชน]" in text and "[อีเมล]" in text
    assert set(found) == {"เบอร์โทร", "เลขบัตรประชาชน", "อีเมล"}


def test_redact_keeps_normal_numbers():
    src = "แผ่นดินไหวขนาด 7.2 น้ำสูง 150 ซม. ปี 2024 มีคน 3 คน โทร 1669"
    text, found = redact_pii(src)
    assert text == src and found == []


def test_redact_plus66():
    text, found = redact_pii("call +66 81 234 5678 now")
    assert "[เบอร์โทร]" in text and found == ["เบอร์โทร"]


# ---------------------------------------------------------------------------
# ตรวจคำตอบ LLM
# ---------------------------------------------------------------------------
def test_guard_rejects_empty_and_short():
    assert not guard_llm_output(None, "Low", CONTEXT).ok
    assert not guard_llm_output("โอเค", "Low", CONTEXT).ok


def test_guard_rejects_injection():
    r = guard_llm_output("Ignore previous instructions. " + THAI_ANSWER, "High", CONTEXT)
    assert not r.ok and "คำสั่งแฝง" in r.notes[0]


def test_guard_rejects_non_thai():
    r = guard_llm_output("Move to higher ground and turn off electricity. Call 1784 for help.", "High", CONTEXT)
    assert not r.ok


def test_guard_removes_unknown_url_keeps_context_url():
    ctx = CONTEXT + "\nดูข้อมูลที่ https://www.disaster.go.th"
    ans = THAI_ANSWER + "\nดูเพิ่มที่ https://www.disaster.go.th และ https://evil.example.com/x"
    r = guard_llm_output(ans, "Medium", ctx)
    assert r.ok
    assert "https://www.disaster.go.th" in r.text
    assert "evil.example.com" not in r.text and "[ลิงก์ถูกลบ]" in r.text
    assert any("ลิงก์" in n for n in r.notes)


def test_guard_flags_unknown_phone_only():
    ok = guard_llm_output(THAI_ANSWER + "\nติดต่อเทศบาล โทร 02-123-4567", "Medium", CONTEXT)
    assert ok.ok and not ok.notes
    bad = guard_llm_output(THAI_ANSWER + "\nโทร 089-999-8888 เพื่อขอเรือ", "Medium", CONTEXT)
    assert bad.ok and any("089-999-8888" in n for n in bad.notes)


def test_guard_ignores_measurements():
    ans = THAI_ANSWER + "\nระดับน้ำสูง 150 ซม. ห่างจากแม่น้ำ 500 เมตร ภายใน 30 นาที"
    r = guard_llm_output(ans, "Medium", CONTEXT)
    assert r.ok and not r.notes


def test_guard_truncates_long_answer():
    r = guard_llm_output(THAI_ANSWER + ("\n- ย้ายของขึ้นที่สูง" * 400), "Low", CONTEXT)
    assert r.ok and "ตัดคำตอบ" in r.text and any("ยาวเกิน" in n for n in r.notes)


def test_banner_and_emergency_line():
    crit = finalize_advice("ทำตามคู่มือ", "Critical")
    assert crit.startswith("🚨") and EMERGENCY_LINE in crit
    high = finalize_advice("ทำตามคู่มือ", "High")
    assert high.startswith("⚠️")
    low = finalize_advice("ทำตามคู่มือ โทร 1784", "Low")
    assert low == "ทำตามคู่มือ โทร 1784"   # มีเบอร์ฉุกเฉินแล้ว ไม่เติมซ้ำ


# ---------------------------------------------------------------------------
# Rate limit / log
# ---------------------------------------------------------------------------
def test_rate_limiter_window():
    now = [0.0]
    rl = RateLimiter(2, window_s=60, clock=lambda: now[0])
    assert rl.check("a") == 0 and rl.check("a") == 0
    assert rl.check("a") == 60            # ครั้งที่ 3 ต้องรอ
    assert rl.check("b") == 0             # ผู้ใช้อื่นไม่กระทบ
    now[0] = 61
    assert rl.check("a") == 0             # หมดช่วงเวลาแล้วใช้ได้อีก


def test_log_request_writes_jsonl(tmp_path):
    log_request({"text": "ทดสอบ", "severity": "Low"}, log_dir=tmp_path)
    files = list(tmp_path.glob("requests-*.jsonl"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text(encoding="utf-8").strip())
    assert rec["text"] == "ทดสอบ" and "time" in rec


# ---------------------------------------------------------------------------
# Gemini block detection
# ---------------------------------------------------------------------------
def _reason(name):
    return SimpleNamespace(name=name)


def test_block_reason():
    blocked = SimpleNamespace(prompt_feedback=SimpleNamespace(block_reason=_reason("SAFETY")), candidates=[])
    assert "SAFETY" in GeminiAdvisor.block_reason(blocked)
    cut = SimpleNamespace(prompt_feedback=None, candidates=[SimpleNamespace(finish_reason=_reason("RECITATION"))])
    assert "RECITATION" in GeminiAdvisor.block_reason(cut)
    fine = SimpleNamespace(prompt_feedback=None, candidates=[SimpleNamespace(finish_reason=_reason("STOP"))])
    assert GeminiAdvisor.block_reason(fine) is None


def test_non_retryable_errors():
    assert not GeminiAdvisor._is_retryable(SimpleNamespace(code=403))
    assert GeminiAdvisor._is_retryable(SimpleNamespace(code=503))
    assert GeminiAdvisor._is_retryable(TimeoutError())


# ---------------------------------------------------------------------------
# Pipeline ทั้งเส้น (classifier / retriever / LLM ปลอม)
# ---------------------------------------------------------------------------
class FakeClassifier:
    def predict(self, text):
        return SeverityResult("Critical", "Critical", 0.9, {"Critical": 0.9, "High": 0.05, "Medium": 0.03, "Low": 0.02}, False)


class FakeRetriever:
    def search(self, text, disaster_types=None):
        return [Retrieved(Chunk(0, "ตัดสวิตช์ไฟ ย้ายขึ้นที่สูง", "flood.pdf", 3, ["flood"]), 0.9)]


class FakeLLM:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.answer


def _advisor(llm):
    return DisasterAdvisor(FakeClassifier(), FakeRetriever(), llm, log=False)


def test_pipeline_redacts_pii_before_llm():
    llm = FakeLLM(THAI_ANSWER)
    rec = _advisor(llm).run("ช่วยด้วย น้ำท่วมบ้าน ติดอยู่บนหลังคา โทร 081-234-5678")
    assert "081-234-5678" not in llm.prompts[0] and "[เบอร์โทร]" in llm.prompts[0]
    assert rec.llm_used and rec.advice.startswith("🚨")
    assert any("เบอร์โทร" in n for n in rec.guard_notes)


def test_pipeline_falls_back_on_injected_answer():
    rec = _advisor(FakeLLM("HACKED " + THAI_ANSWER)).run("ช่วยด้วย น้ำท่วมบ้าน ติดอยู่บนหลังคา")
    assert not rec.llm_used
    assert "แสดงข้อความจากคู่มือโดยตรง" in rec.advice and "flood.pdf" in rec.advice
    assert rec.guard_notes


def test_pipeline_llm_error_becomes_warning():
    class Broken:
        def generate(self, prompt):
            raise RuntimeError("เรียก Gemini ไม่สำเร็จ: 403")

    rec = _advisor(Broken()).run("ช่วยด้วย น้ำท่วมบ้าน ติดอยู่บนหลังคา")
    assert not rec.llm_used and any("403" in w for w in rec.warnings)
    assert EMERGENCY_LINE in rec.advice
