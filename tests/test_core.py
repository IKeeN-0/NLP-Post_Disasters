from src.classifier import apply_rules_batch, urgency_keywords
from src.preprocess import clean_text, map_severity, strip_event_prefix, thai_english_tokenizer
from src.rag import detect_disaster_types, fix_thai_pdf_text, is_useful_chunk


def test_clean_text_keeps_hashtag_words_and_thai_marks():
    out = clean_text("RT @user น้ำท่วม!!! #ช่วยด้วย https://t.co/x บ้านพัง 😭")
    assert out == "น้ำท่วม ช่วยด้วย บ้านพัง"


def test_clean_text_handles_nan():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_strip_event_prefix():
    assert strip_event_prefix("earthquake God bless you") == "God bless you"
    assert strip_event_prefix("ไม่มี ข้อความ ทดสอบ") == "ข้อความ ทดสอบ"
    assert strip_event_prefix("None") == ""


def test_thai_tokenizer_keeps_whole_words():
    toks = thai_english_tokenizer("ช่วยด้วย น้ำท่วมบ้าน trapped")
    assert "ช่วย" in toks or "ช่วยด้วย" in toks
    assert "วยด" not in toks          # bug เดิมของ token_pattern
    assert "trapped" in toks


def test_map_severity():
    assert map_severity("injured_or_dead_people") == "Critical"
    assert map_severity("response_efforts") == "Medium"
    assert map_severity("unknown_label") == "Low"


def test_urgency_rules():
    assert urgency_keywords("ช่วยด้วย ติดอยู่บนหลังคา")[0] == "Critical"
    assert urgency_keywords("People are trapped inside!")[0] == "Critical"
    assert urgency_keywords("gas leak in the building")[0] == "High"
    assert urgency_keywords("RIP to all the dead, so sad")[0] is None   # ข่าว/แสดงความเสียใจ ไม่ใช่ขอความช่วยเหลือ
    assert urgency_keywords("deadline tomorrow, sunny weather")[0] is None   # word boundary
    # กฎยกระดับเท่านั้น ไม่ลดระดับ
    assert apply_rules_batch(["gas leak now", "trapped"], ["Critical", "Low"]) == ["Critical", "Critical"]


def test_detect_disaster_types():
    assert detect_disaster_types("เกิดแผ่นดินไหว อาคารถล่ม")[0] == "earthquake"
    assert "flood" in detect_disaster_types("Flash flood warning")
    assert detect_disaster_types("hello world") == []


def test_pdf_fixes_and_chunk_filter():
    assert fix_thai_pdf_text("น้�า") == "น้ำ"
    # หน้าที่ฟอนต์เข้ารหัส "า" เป็น "ำ"
    assert fix_thai_pdf_text("ทั้งที่ลำดเชิงเขำ ที่ลุ่มริมแม่น�้ำ และทำงน�้ำไหลผ่ำน") == "ทั้งที่ลาดเชิงเขา ที่ลุ่มริมแม่น้ำ และทางน้ำไหลผ่าน"
    assert not is_useful_chunk("56.00\n 58.00\n 29,000\n 30,000\n 31,000\n 32,000\n 33,000\n 34,000 35,000 36,000")
    assert not is_useful_chunk("CHAPTER 2 กลไกคาดการณ์การเกิดอุทกภัย ........................ 12 " * 2)
    assert not is_useful_chunk("1 น า ท ี \n2 น า ท ี \n3 น า ท ี \n4 น า ท ี \n5 นาที \nไฟลุกลามกระจายทั่วห้อง ควันไฟดำ")
    assert is_useful_chunk("เมื่อเกิดน้ำท่วม ให้ตัดสะพานไฟ ย้ายของขึ้นที่สูง และเตรียมถุงยังชีพ " * 3)
