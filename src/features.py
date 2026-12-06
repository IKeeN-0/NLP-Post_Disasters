"""Bilingual (EN+TH) NLP feature engineering for disaster post severity classification."""

import math
import re
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

from src.preprocessing import clean_text, thai_english_tokenizer

CRITICAL_LEXICON: tuple[str, ...] = (
    # English
    "killed", "dead", "death", "deaths", "fatal", "fatality", "fatalities",
    "injured", "injuries", "wounded", "trapped", "missing", "buried", "collapsed",
    "collapse", "unconscious", "suffocating", "can't breathe", "cant breathe",
    "help me", "sos", "urgent", "emergency", "rescue", "meteor", "tsunami",
    "dam breach", "chemical leak", "toxic gas", "sinkhole", "volcano", "erupt",
    # Thai
    "เสียชีวิต", "ตาย", "ศพ", "บาดเจ็บ", "สาหัส", "ติดอยู่", "ติดข้างใน", "ติดใน",
    "สูญหาย", "ถล่ม", "พังถล่ม", "หมดสติ", "หายใจไม่ออก", "ขาดอากาศ",
    "ช่วยด้วย", "ช้วยด้วย", "ช่วยที", "ด่วน", "ฉุกเฉิน", "กู้ภัย", "มิดหลังคา",
    "อุกกาบาต", "เขื่อนแตก", "สารเคมีรั่ว", "ก๊าซพิษ", "แผ่นดินยุบ", "หลุมยักษ์",
    "สึนามิ", "ภูเขาไฟระเบิด",
)

HIGH_LEXICON: tuple[str, ...] = (
    # English
    "flood", "flooding", "flooded", "flash flood", "fire", "wildfire", "blaze",
    "earthquake", "aftershock", "evacuate", "evacuation", "evacuating", "damage",
    "damaged", "destroyed", "destruction", "power out", "blackout", "ruptured",
    "gas leak", "landslide", "highway closed", "bridge collapsed", "smoke",
    # Thai
    "น้ำท่วม", "น้ำป่า", "ไฟไหม้", "ไฟใหม้", "เพลิงไหม้", "แผ่นดินไหว", "สั่นสะเทือน",
    "อพยพ", "หนีขึ้นที่สูง", "หนีขึ้นดอย", "เสียหาย", "พังเสียหาย", "ไฟดับ", "ท่อแก๊สรั่ว",
    "ควันดำ", "ควันเต็ม", "ดินถล่ม", "ทางหลวง", "ระดับน้ำ", "ทะลัก",
)

MEDIUM_LEXICON: tuple[str, ...] = (
    # English
    "donate", "donation", "donations", "volunteer", "volunteers", "volunteering",
    "relief", "supplies", "shelter", "community center", "red cross", "caution",
    "advisory", "warning", "preparedness", "aid", "packing", "kits",
    # Thai
    "บริจาค", "รับบริจาค", "อาสาสมัคร", "อาสา", "ถุงยังชีพ", "ศูนย์พักพิง", "ศูนย์อพยพ",
    "สภากาชาด", "ช่วยเหลือ", "แพ็คของ", "ข้าวกล่อง", "น้ำดื่ม", "เสื้อชูชีพ", "ผ้าห่ม",
    "เวชภัณฑ์", "เฝ้าระวัง", "แจ้งเตือน", "คำแนะนำ",
)

NEGATION_LEXICON: tuple[str, ...] = (
    # English
    "no injury", "no injuries", "no deaths", "no casualties", "nobody hurt",
    "everyone is safe", "all safe", "false alarm", "hoax", "fake news",
    "fire drill", "drill only", "not a real", "no fire", "no flood",
    # Thai
    "ไม่มีผู้บาดเจ็บ", "ไม่มีผู้เสียชีวิต", "ไม่พบผู้บาดเจ็บ", "ไม่พบผู้เสียชีวิต",
    "ปลอดภัยดี", "ทุกคนปลอดภัย", "ข่าวปลอม", "ข่าวลือ", "ไม่ใช่เรื่องจริง",
    "ไม่ได้มี", "ไม่ได้เกิด", "ซ้อมหนีไฟ", "ซ้อมอพยพ", "ไม่ใช่ไฟไหม้จริง", "แจ้งผิด",
)

METAPHOR_LEXICON: tuple[str, ...] = (
    # English
    "heart on fire", "bombed the exam", "drowning in work", "traffic apocalypse",
    "end of the world", "dying of laughter",
    # Thai
    "ในใจ", "ไฟไหม้ในใจ", "สอบไฟนอล", "พังพินาศ", "เหมือนโดนระเบิด",
    "งานท่วมหัว", "เอาตัวไม่รอด", "รถติดเหมือน", "โลกจะแตก", "หัวร้อน", "ใจสลาย",
)

_THAI_CHAR_RE = re.compile(r"[\u0E00-\u0E7F]")
_DIGIT_RE = re.compile(r"\d")
_HASHTAG_RE = re.compile(r"#[\w\u0E00-\u0E7F]+")


def _compile_lexicon_matchers(
    lexicon: tuple[str, ...],
) -> tuple[tuple[re.Pattern[str], ...], tuple[str, ...]]:
    ascii_patterns = tuple(
        re.compile(rf"\b{re.escape(term)}\b")
        for term in lexicon
        if term.isascii()
    )
    non_ascii_terms = tuple(term for term in lexicon if not term.isascii())
    return ascii_patterns, non_ascii_terms


_LEXICON_MATCHERS: dict[tuple[str, ...], tuple[tuple[re.Pattern[str], ...], tuple[str, ...]]] = {
    lex: _compile_lexicon_matchers(lex)
    for lex in (
        CRITICAL_LEXICON,
        HIGH_LEXICON,
        MEDIUM_LEXICON,
        NEGATION_LEXICON,
        METAPHOR_LEXICON,
    )
}


def _count_lexicon_hits(text_lower: str, lexicon: tuple[str, ...]) -> int:
    ascii_patterns, non_ascii_terms = _LEXICON_MATCHERS.get(lexicon) or _compile_lexicon_matchers(lexicon)
    ascii_hits = sum(1 for pat in ascii_patterns if pat.search(text_lower))
    thai_hits = sum(1 for term in non_ascii_terms if term in text_lower)
    return ascii_hits + thai_hits


class DisasterFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract 18 bilingual structural, lexicon, and negation-interaction features."""

    FEATURE_NAMES: tuple[str, ...] = (
        "log_char_len",
        "log_word_count",
        "thai_ratio",
        "digit_count",
        "excl_count",
        "quest_count",
        "upper_ratio",
        "hashtag_count",
        "critical_cues",
        "high_cues",
        "medium_cues",
        "negation_cues",
        "metaphor_cues",
        "critical_x_negation",
        "high_x_negation",
        "net_critical",
        "net_high",
        "net_medium",
    )

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> csr_matrix:
        rows = np.zeros((len(X), len(self.FEATURE_NAMES)), dtype=np.float64)
        for i, raw in enumerate(X):
            text = "" if raw is None else str(raw)
            char_len = len(text)
            text_lower = text.lower()
            words = text_lower.split()

            thai_chars = len(_THAI_CHAR_RE.findall(text))
            alpha_chars = sum(1 for c in text if c.isalpha())
            upper_chars = sum(1 for c in text if c.isupper())

            crit = _count_lexicon_hits(text_lower, CRITICAL_LEXICON)
            high = _count_lexicon_hits(text_lower, HIGH_LEXICON)
            med = _count_lexicon_hits(text_lower, MEDIUM_LEXICON)
            neg = _count_lexicon_hits(text_lower, NEGATION_LEXICON)
            meta = _count_lexicon_hits(text_lower, METAPHOR_LEXICON)

            rows[i, 0] = math.log1p(char_len)
            rows[i, 1] = math.log1p(len(words))
            rows[i, 2] = thai_chars / max(char_len, 1)
            rows[i, 3] = float(len(_DIGIT_RE.findall(text)))
            rows[i, 4] = float(text.count("!"))
            rows[i, 5] = float(text.count("?"))
            rows[i, 6] = upper_chars / max(alpha_chars, 1)
            rows[i, 7] = float(len(_HASHTAG_RE.findall(text)))
            rows[i, 8] = float(crit)
            rows[i, 9] = float(high)
            rows[i, 10] = float(med)
            rows[i, 11] = float(neg)
            rows[i, 12] = float(meta)
            rows[i, 13] = float(crit * neg)
            rows[i, 14] = float(high * neg)
            rows[i, 15] = float(max(0, crit - 2 * neg - 2 * meta))
            rows[i, 16] = float(max(0, high - 2 * neg - 2 * meta))
            rows[i, 17] = float(max(0, med - neg - meta))

        return csr_matrix(rows)


def build_feature_union() -> FeatureUnion:
    """Create bilingual Word + Subword TF-IDF (with clean_text) + Raw Engineered FeatureUnion."""
    return FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 3),
                max_features=20000,
                sublinear_tf=True,
                preprocessor=clean_text,
                tokenizer=thai_english_tokenizer,
                token_pattern=None,
            ),
        ),
        (
            "subword",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=35000,
                sublinear_tf=True,
                preprocessor=clean_text,
            ),
        ),
        (
            "engineered",
            Pipeline([
                ("extract", DisasterFeatureExtractor()),
                ("scale", MaxAbsScaler()),
            ]),
        ),
    ])
