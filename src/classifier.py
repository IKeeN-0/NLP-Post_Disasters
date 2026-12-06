"""โมเดลประเมินระดับความรุนแรง: TF-IDF (word + subword) -> LinearSVC (calibrated)

ทั้ง preprocessing, vectorizer และ classifier อยู่ใน sklearn Pipeline เดียว
บันทึกเป็นไฟล์ .joblib ไฟล์เดียว จึงไม่มีทางที่ตอนใช้งานจะทำความสะอาดข้อความต่างจากตอนเทรน
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from .config import CLASSIFIER_PATH, LOW_CONFIDENCE_THRESHOLD, RANDOM_STATE, SEVERITY_LEVELS
from .preprocess import clean_text, normalize_text, thai_english_tokenizer


def _clean_many(texts):
    return [clean_text(t) for t in texts]


def build_features(word_max_features: int = 20000, char_max_features: int = 40000) -> Pipeline:
    return Pipeline(
        [
            ("clean", FunctionTransformer(_clean_many)),
            (
                "union",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                tokenizer=thai_english_tokenizer,
                                token_pattern=None,
                                lowercase=False,
                                ngram_range=(1, 2),
                                min_df=2,
                                max_features=word_max_features,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "subword",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=2,
                                max_features=char_max_features,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
        ]
    )


def build_classifier(C: float = 0.1, calibrate: bool = True):
    svm = LinearSVC(C=C, class_weight="balanced", random_state=RANDOM_STATE)
    if not calibrate:
        return svm
    # LinearSVC ไม่มี predict_proba -> ใช้ sigmoid calibration เพื่อให้ได้ "ความมั่นใจ" ที่แปลความได้
    return CalibratedClassifierCV(svm, method="sigmoid", cv=3)


# ---------------------------------------------------------------------------
# กฎความปลอดภัย: ถ้าข้อความมีสัญญาณว่า "ชีวิตตกอยู่ในอันตราย" ให้ยกระดับขึ้นเสมอ
# (ระบบนี้เกี่ยวกับความปลอดภัย การประเมินต่ำเกินไปอันตรายกว่าการประเมินสูงเกินไป)
# ---------------------------------------------------------------------------
# หมายเหตุ: ใช้เฉพาะ "คำขอความช่วยเหลือ/สถานการณ์ติดอยู่" แบบบุคคลที่หนึ่ง
# คำอย่าง "dead", "เสียชีวิต", "อพยพ" ถูกตัดออก เพราะจากการวัดบน dev set
# คำเหล่านี้ส่วนใหญ่อยู่ในทวีตแสดงความเสียใจ/รายงานข่าว (precision < 15%) — ให้โมเดลตัดสินเอง
_CRITICAL_TH = [
    "ช่วยด้วย", "ติดอยู่", "ติดค้าง", "ติดใต้ซาก", "จมน้ำ", "หายใจไม่ออก",
    "ต้องการความช่วยเหลือด่วน", "ขอความช่วยเหลือด่วน",
]
_CRITICAL_EN = [
    r"trapped", r"stuck (?:inside|under|on)", r"sos", r"help us", r"help me", r"drowning",
    r"need(?:s)? (?:urgent )?rescue", r"can(?:'|no)?t breathe",
]
_HIGH_TH = ["แก๊สรั่ว", "ก๊าซรั่ว", "ไฟลุกลาม"]
_HIGH_EN = [r"gas leak", r"gas lines? (?:are |is )?ruptur\w*"]


def _compile(th_words: list[str], en_patterns: list[str]) -> re.Pattern:
    th = "|".join(re.escape(w) for w in th_words)
    en = r"\b(?:" + "|".join(en_patterns) + r")\b"
    return re.compile(f"{th}|{en}", re.IGNORECASE)


_CRITICAL_RE = _compile(_CRITICAL_TH, _CRITICAL_EN)
_HIGH_RE = _compile(_HIGH_TH, _HIGH_EN)

# คำปฏิเสธที่อยู่ก่อนคำบ่งชี้ เช่น "ไม่มีคนติดอยู่", "no one is trapped"
# - ภาษาไทย: นับเฉพาะส่วนที่ติดกับคำบ่งชี้ (หลังช่องว่างสุดท้าย) เพราะภาษาไทยใช้ช่องว่างแบ่งประโยคย่อย
#   "ออกไม่ได้ ติดอยู่ในบ้าน" -> ไม่ใช่การปฏิเสธ, "ไม่มีคนติดอยู่" -> ปฏิเสธ
# - ภาษาอังกฤษ: นับทั้งประโยคย่อย (ถึงเครื่องหมายวรรคตอนหรือ but)
_NEG_TH_RE = re.compile(r"ไม่มี|ไม่ได้|ไม่พบ|ไม่ใช่|ไร้")
_NEG_EN_RE = re.compile(
    r"\b(?:no|not|never|nobody|none|no one|isn'?t|aren'?t|wasn'?t|weren'?t|no longer)\b", re.IGNORECASE
)
_CLAUSE_BREAK_RE = re.compile(r"[.!?\n,;:]|\bbut\b", re.IGNORECASE)


def _is_negated(text: str, start: int, window: int = 40) -> bool:
    before = text[max(0, start - window):start]
    clause = _CLAUSE_BREAK_RE.split(before)[-1]
    th_part = re.split(r"\s", before)[-1]
    return bool(_NEG_TH_RE.search(th_part) or _NEG_EN_RE.search(clause))


def _find(pattern: re.Pattern, text: str) -> list[str]:
    return [m.group(0) for m in pattern.finditer(text) if not _is_negated(text, m.start())]


def urgency_keywords(text: str) -> tuple[str | None, list[str]]:
    """คืน (ระดับขั้นต่ำที่ควรเป็น, คำที่พบ) — ข้ามคำที่ถูกปฏิเสธ เช่น "ไม่มีคนติดอยู่" """
    t = normalize_text(text)
    crit = _find(_CRITICAL_RE, t)
    if crit:
        return "Critical", crit
    high = _find(_HIGH_RE, t)
    if high:
        return "High", high
    return None, []


def _rank(level: str) -> int:
    return SEVERITY_LEVELS.index(level)  # 0 = Critical (รุนแรงสุด)


@dataclass
class SeverityResult:
    level: str                    # ระดับสุดท้ายที่แสดงผล
    model_level: str              # ระดับที่โมเดลทาย
    confidence: float             # ความน่าจะเป็นของ model_level
    probabilities: dict[str, float]
    uncertain: bool               # โมเดลไม่มั่นใจ
    rule_override: bool = False   # ถูกยกระดับด้วยกฎความปลอดภัย
    matched_keywords: list[str] = field(default_factory=list)


def prior_weights(classes, y_train, alpha: float) -> np.ndarray:
    """น้ำหนักชดเชยคลาสส่วนใหญ่: w_c = prior_c ** -alpha

    calibration ทำให้ความน่าจะเป็นสะท้อนสัดส่วนข้อมูลจริง (Low 65%) โมเดลจึงเอียงไปทาง Low
    การหารด้วย prior**alpha ดึงกลับมา (alpha=0 = ไม่ชดเชย, alpha=1 = ชดเชยเต็มที่)
    """
    y = np.asarray(y_train)
    prior = np.array([(y == c).mean() for c in classes])
    return prior ** -alpha


class SeverityClassifier:
    def __init__(self, pipeline: Pipeline, class_weights: np.ndarray | None = None, alpha: float = 0.0):
        self.pipeline = pipeline
        self.class_weights = (
            np.ones(len(pipeline.classes_)) if class_weights is None else np.asarray(class_weights)
        )
        self.alpha = alpha

    @classmethod
    def load(cls, path: Path = CLASSIFIER_PATH) -> "SeverityClassifier":
        if not Path(path).exists():
            raise FileNotFoundError(
                f"ไม่พบโมเดล {path} — รัน `python -m scripts.train_classifier` ก่อน"
            )
        obj = joblib.load(path)
        if isinstance(obj, dict):
            return cls(obj["pipeline"], obj.get("class_weights"), obj.get("alpha", 0.0))
        return cls(obj)

    def save(self, path: Path = CLASSIFIER_PATH) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"pipeline": self.pipeline, "class_weights": self.class_weights, "alpha": self.alpha}, path
        )

    @property
    def classes(self) -> list[str]:
        return list(self.pipeline.classes_)

    def predict_proba(self, texts) -> np.ndarray:
        """ความน่าจะเป็นหลังชดเชย prior (แต่ละแถวรวมกันได้ 1)"""
        p = self.pipeline.predict_proba(list(texts)) * self.class_weights
        return p / p.sum(axis=1, keepdims=True)

    def predict_labels(self, texts) -> list[str]:
        return list(np.array(self.classes)[self.predict_proba(texts).argmax(axis=1)])

    def predict(self, text: str, apply_rules: bool = True) -> SeverityResult:
        proba = self.predict_proba([text])[0]
        classes = self.classes
        best = int(np.argmax(proba))
        model_level = classes[best]
        conf = float(proba[best])
        result = SeverityResult(
            level=model_level,
            model_level=model_level,
            confidence=conf,
            probabilities={c: float(p) for c, p in zip(classes, proba)},
            uncertain=conf < LOW_CONFIDENCE_THRESHOLD,
        )
        if apply_rules:
            floor, kws = urgency_keywords(text)
            result.matched_keywords = kws
            if floor and _rank(floor) < _rank(model_level):
                result.level = floor
                result.rule_override = True
        return result


def apply_rules_batch(texts, predictions) -> list[str]:
    """ใช้ตอนประเมินผล: ยกระดับตามกฎแบบเดียวกับ predict()"""
    out = []
    for t, p in zip(texts, predictions):
        floor, _ = urgency_keywords(t)
        out.append(floor if floor and _rank(floor) < _rank(p) else p)
    return out
