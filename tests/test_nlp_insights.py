"""Unit tests for local bilingual NLP insights (sentiment, emotion, intent, disaster type, entities)."""

import unittest

from src.nlp_insights import (
    analyze_nlp_insights,
    detect_disaster_type_extended,
    is_likely_metaphor,
    merge_gemini_insights,
)


class TestNLPInsights(unittest.TestCase):
    def test_first_person_sos_thai(self) -> None:
        text = "น้ำท่วมมิดหลังคาแล้ว ช่วยที อยู่บนหลังคา 4 คน มีเด็กเล็ก"
        res = analyze_nlp_insights(text, severity="Critical")
        self.assertEqual(res["source"], "local")
        self.assertEqual(res["sentiment"]["label"], "Negative")
        self.assertLess(res["sentiment"]["score"], 0.0)
        self.assertEqual(res["emotion"]["label"], "Panic / Distress")
        self.assertGreaterEqual(res["emotion"]["panic_score"], 70)
        self.assertEqual(res["intent"]["code"], "first_person_sos")
        self.assertEqual(res["disaster_type"]["code"], "flood")
        self.assertIn("เด็กเล็ก", res["entities"]["vulnerable_groups"])
        self.assertIn("กู้ภัย / อพยพด่วน", res["entities"]["needs"])

    def test_first_person_sos_english_and_floor_entity(self) -> None:
        text = "Trapped on floor 12 after a massive earthquake! People can't breathe, help us!"
        res = analyze_nlp_insights(text, severity="Critical")
        self.assertEqual(res["sentiment"]["label"], "Negative")
        self.assertEqual(res["emotion"]["label"], "Panic / Distress")
        self.assertEqual(res["intent"]["code"], "first_person_sos")
        self.assertEqual(res["disaster_type"]["code"], "earthquake")
        self.assertTrue(any("12" in loc for loc in res["entities"]["locations"]))

    def test_fear_anxiety_uncertain_earthquake(self) -> None:
        text = "แผ่นดินไหวมั้ยเมื่อกี้ โคมไฟแกว่งแรงมาก"
        res = analyze_nlp_insights(text, severity="Medium")
        self.assertEqual(res["emotion"]["label"], "Fear / Anxiety")
        self.assertGreaterEqual(res["emotion"]["panic_score"], 35)
        self.assertEqual(res["disaster_type"]["code"], "earthquake")
        self.assertEqual(res["intent"]["code"], "eyewitness_report")

    def test_relief_coordination_and_entities(self) -> None:
        text = "เปิดรับบริจาคข้าวกล่อง น้ำดื่ม และเสื้อชูชีพ ส่งไปช่วยผู้ประสบภัยน้ำท่วมเชียงรายครับ"
        res = analyze_nlp_insights(text, severity="Medium")
        self.assertEqual(res["sentiment"]["label"], "Positive")
        self.assertEqual(res["intent"]["code"], "relief_coordination")
        self.assertEqual(res["disaster_type"]["code"], "flood")
        self.assertIn("เชียงราย", res["entities"]["locations"])
        self.assertIn("อาหาร", res["entities"]["needs"])
        self.assertIn("น้ำดื่ม", res["entities"]["needs"])
        self.assertIn("เสื้อชูชีพ / ผ้าห่ม", res["entities"]["needs"])

    def test_negation_all_safe(self) -> None:
        text = "ไม่มีผู้บาดเจ็บหรือเสียชีวิตจากเหตุแผ่นดินไหวครั้งนี้ ทุกคนปลอดภัยดี"
        res = analyze_nlp_insights(text, severity="Low")
        self.assertEqual(res["sentiment"]["label"], "Positive")
        self.assertEqual(res["emotion"]["label"], "Relief / Gratitude")
        self.assertLessEqual(res["emotion"]["panic_score"], 15)
        self.assertEqual(res["intent"]["code"], "sympathy_update")

    def test_metaphor_with_help_word(self) -> None:
        text = "งานท่วมหัวเอาตัวไม่รอดแล้ว ช่วยด้วย"
        self.assertTrue(is_likely_metaphor(text))
        res = analyze_nlp_insights(text, severity="Low")
        self.assertEqual(res["intent"]["code"], "metaphor_or_non_disaster")
        self.assertEqual(res["emotion"]["label"], "Frustration / Sarcasm")
        self.assertLessEqual(res["emotion"]["panic_score"], 20)
        self.assertEqual(res["disaster_type"]["code"], "none")
        self.assertEqual(res["entities"]["needs"], [])

    def test_chemical_and_landslide_disaster_types(self) -> None:
        self.assertEqual(
            detect_disaster_type_extended("สารเคมีรั่วไหลในนิคมอุตสาหกรรม มีกลิ่นฉุนแสบตา"),
            "chemical_hazard",
        )
        self.assertEqual(
            detect_disaster_type_extended("แผ่นดินยุบเป็นหลุมยักษ์กลางถนน รถตกลงไป 2 คัน"),
            "landslide",
        )

    def test_merge_gemini_insights_validates_and_merges(self) -> None:
        local = analyze_nlp_insights("แผ่นดินไหวมั้ยเมื่อกี้ โคมไฟแกว่งแรงมาก")
        merged = merge_gemini_insights(
            local,
            {
                "sentiment": "Negative",
                "emotion": "Fear / Anxiety",
                "panic_score": 65,
                "intent": "eyewitness_report",
                "disaster_type": "earthquake",
                "locations": ["กรุงเทพฯ"],
                "needs": [],
            },
        )
        self.assertEqual(merged["source"], "hybrid")
        self.assertEqual(merged["emotion"]["panic_score"], 65)
        self.assertIn("กรุงเทพฯ", merged["entities"]["locations"])

        # Invalid enum values are ignored safely
        unchanged = merge_gemini_insights(
            local,
            {"sentiment": "BOGUS", "emotion": "UNKNOWN", "intent": "hack", "disaster_type": "ufo"},
        )
        self.assertEqual(unchanged["source"], "local")
        self.assertEqual(unchanged["sentiment"]["label"], local["sentiment"]["label"])


if __name__ == "__main__":
    unittest.main()
