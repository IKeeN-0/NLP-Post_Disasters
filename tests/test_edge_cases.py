"""Edge cases ของข้อความจากผู้ใช้ (ไม่ต้องโหลดโมเดล)"""
import pytest

from src.classifier import urgency_keywords
from src.config import MAX_INPUT_CHARS
from src.pipeline import InvalidInput, check_input
from src.preprocess import clean_text, normalize_text
from src.rag import detect_disaster_types


# ---------------------------------------------------------------------------
# normalize: การพิมพ์ภาษาไทยที่พบบ่อย
# ---------------------------------------------------------------------------
def test_normalize_sara_am_before_tone():
    assert normalize_text("นำ้ท่วม") == "น้ำท่วม"


def test_normalize_repeated_letters_but_not_digits():
    assert normalize_text("ช่วยด้วยยยยยย") == "ช่วยด้วย"
    assert normalize_text("helppppp") == "help"
    assert normalize_text("ปี 2000 ขนาด 7.2") == "ปี 2000 ขนาด 7.2"


def test_typo_still_detects_disaster_type():
    assert "flood" in detect_disaster_types("นำ้ท่วมมมม บ้านจมแล้ววว")
    assert clean_text("นำ้ท่วมมมม") == "น้ำท่วม"


# ---------------------------------------------------------------------------
# กฎความปลอดภัย: คำปฏิเสธ
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "ไม่มีคนติดอยู่ในอาคาร ทุกคนปลอดภัยแล้ว",
    "ไม่ได้ติดอยู่ ออกมาได้แล้ว",
    "No one is trapped, everyone was evacuated safely.",
    "Nobody was trapped inside",
    "We are not trapped anymore",
])
def test_negated_keywords_do_not_trigger(text):
    assert urgency_keywords(text)[0] is None


@pytest.mark.parametrize("text", [
    "ออกไม่ได้ ติดอยู่ในบ้าน น้ำขึ้นสูงมาก",          # "ไม่ได้" อยู่คนละประโยคย่อย
    "ไฟไหม้ ไม่มีทางออก ช่วยด้วย",
    "No electricity, but we are trapped on the roof",  # "but" ตัดประโยค
    "Volcano ash everywhere, I cannot breathe",
    "ช่วยด้วยยยยย",
])
def test_real_distress_still_triggers(text):
    assert urgency_keywords(text)[0] == "Critical"


# ---------------------------------------------------------------------------
# ตรวจข้อความก่อนเข้าระบบ
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", [None, "", "   \n\t", "😭🙏🔥", "https://t.co/abc", "!!!???", "7.2"])
def test_unanalyzable_input_rejected(text):
    with pytest.raises(InvalidInput):
        check_input(text)


def test_long_input_truncated():
    c = check_input("น้ำท่วมบ้าน " * 1000)
    assert len(c.text) == MAX_INPUT_CHARS
    assert any("ยาวเกิน" in w for w in c.warnings)


@pytest.mark.parametrize("text", ["地震了，房子倒塌，有人被困", "地震で建物が倒壊、人が閉じ込められている"])
def test_unsupported_language_rejected(text):
    with pytest.raises(InvalidInput, match="รองรับเฉพาะ"):
        check_input(text)


def test_mostly_unsupported_language_flagged():
    c = check_input("地震了，房子倒塌，有人被困 help")
    assert c.force_uncertain
    assert any("รองรับเฉพาะ" in w for w in c.warnings)


def test_short_input_flagged():
    assert check_input("help").force_uncertain
    assert not check_input("น้ำท่วมบ้าน ระดับน้ำสูงขึ้นเรื่อยๆ").force_uncertain


def test_mixed_thai_english_supported():
    c = check_input("flood หนักมาก น้ำเข้าบ้านแล้ว need help ด่วน")
    assert not c.force_uncertain and not c.warnings
