"""ค่าตั้งต้นทั้งหมดของโปรเจค (path, label mapping, ชื่อโมเดล)

แก้ค่าที่นี่ที่เดียว แล้วทุกส่วน (เทรน / สร้าง index / แอป / notebook) จะใช้ค่าเดียวกัน
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# โหลดค่าจาก .env (ถ้ามี) — ห้ามเขียน API key ลงในโค้ด
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # python-dotenv ไม่ได้ติดตั้งก็ไม่เป็นไร
    pass

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = ROOT / "Dataset" / "crisis_datasets_benchmarks_v1.0" / "data"
MANUALS_DIR = ROOT / "manuals"
OCR_CACHE_DIR = MANUALS_DIR / "ocr_cache"
MODELS_DIR = ROOT / "models"
CLASSIFIER_PATH = MODELS_DIR / "severity_classifier.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
INDEX_DIR = ROOT / "faiss_disaster_index"

# ---------------------------------------------------------------------------
# Severity mapping (humanitarian label -> ระดับความรุนแรง)
# ---------------------------------------------------------------------------
SEVERITY_LEVELS = ["Critical", "High", "Medium", "Low"]

SEVERITY_MAP = {
    # ชีวิตตกอยู่ในอันตราย / ต้องการความช่วยเหลือทันที
    "injured_or_dead_people": "Critical",
    "missing_and_found_people": "Critical",
    "requests_or_needs": "Critical",
    # ความเสียหายทางกายภาพ / ต้องอพยพ
    "infrastructure_and_utilities_damage": "High",
    "displaced_and_evacuations": "High",
    # ข้อมูลที่เป็นประโยชน์แต่ไม่ใช่เหตุฉุกเฉินโดยตรง
    # (response_efforts ย้ายจาก High -> Medium: เป็นข่าวว่าหน่วยงานกำลังช่วยเหลือ
    #  ไม่ใช่รายงานความเสียหาย และเดิมโมเดลทายถูกเพียง 26%)
    "response_efforts": "Medium",
    "caution_and_advice": "Medium",
    "donation_and_volunteering": "Medium",
    "affected_individual": "Medium",
    # ไม่เกี่ยวกับการช่วยเหลือ
    "sympathy_and_support": "Low",
    "not_humanitarian": "Low",
}

SEVERITY_TH = {
    "Critical": "วิกฤต",
    "High": "สูง",
    "Medium": "ปานกลาง",
    "Low": "ต่ำ",
}

# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
# ถ้าความน่าจะเป็นของคลาสที่ทายได้ต่ำกว่านี้ ให้แสดงว่า "ไม่แน่ใจ"
LOW_CONFIDENCE_THRESHOLD = 0.45

# ---------------------------------------------------------------------------
# การตรวจข้อความก่อนเข้าระบบ
# ---------------------------------------------------------------------------
# ข้อความยาวกว่านี้จะถูกตัด (กันไม่ให้ส่งข้อความยาวมากเข้า Gemini — เปลืองโควต้าและช้า)
MAX_INPUT_CHARS = 2000
# หลังทำความสะอาดแล้วมีคำน้อยกว่านี้ ถือว่าสั้นเกินไป (ผลไม่น่าเชื่อถือ)
MIN_TOKENS = 3
# สัดส่วนตัวอักษรไทย+ละตินขั้นต่ำ ต่ำกว่านี้ถือว่าเป็นภาษาที่โมเดลไม่รองรับ (จีน ญี่ปุ่น ฯลฯ)
MIN_SUPPORTED_SCRIPT_RATIO = 0.5

# ---------------------------------------------------------------------------
# Guardrails (src/guardrails.py)
# ---------------------------------------------------------------------------
# คำตอบจาก LLM ยาวกว่านี้จะถูกตัด
MAX_ANSWER_CHARS = 4000
# จำนวนคำขอสูงสุดต่อผู้ใช้ (IP) ต่อนาที
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "10"))
# บันทึก log การใช้งาน (ข้อความถูกซ่อนข้อมูลส่วนบุคคลก่อนบันทึก) — ตั้ง LOG_REQUESTS=0 เพื่อปิด
LOG_REQUESTS = os.getenv("LOG_REQUESTS", "1") != "0"
LOG_DIR = ROOT / "logs"

# ---------------------------------------------------------------------------
# RAG
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
CHUNK_SIZE = 600
CHUNK_OVERLAP = 80
RETRIEVE_K = 4
# cosine similarity ต่ำกว่านี้ถือว่าไม่เกี่ยวข้อง (ไม่ส่งให้ LLM)
# ค่าเหล่านี้ปรับจากการทดสอบกับ multilingual-e5-small — ถ้าเปลี่ยน embedding model ต้องปรับใหม่
MIN_RETRIEVAL_SCORE = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.75"))
# เมื่อไม่พบประเภทภัยในข้อความแจ้งเหตุ ใช้เกณฑ์ที่เข้มขึ้น
MIN_SCORE_NO_TYPE = float(os.getenv("MIN_SCORE_NO_TYPE", "0.86"))

# ---------------------------------------------------------------------------
# LLM (Gemini)
# ---------------------------------------------------------------------------
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
GEMINI_TIMEOUT_S = 30
GEMINI_MAX_ATTEMPTS = 2


def get_api_key() -> str | None:
    """อ่าน key จาก env (.env) หรือ Colab Secrets เท่านั้น"""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key:
        return key
    try:  # Google Colab
        from google.colab import userdata  # type: ignore

        return userdata.get("GEMINI_API_KEY") or userdata.get("GOOGLE_API_KEY")
    except Exception:
        return None
