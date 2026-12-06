import unittest

from src.preprocessing import SEVERITY_MAP, clean_text, map_severity


class TestPreprocessing(unittest.TestCase):
    def test_clean_text_removes_urls_and_mentions(self):
        raw = "Check https://example.com/alert www.disaster.org @reporter_1 Urgent help!"
        self.assertEqual(clean_text(raw), "check urgent help")

    def test_clean_text_preserves_hashtags_en_and_th(self):
        raw = "Severe flooding in Bangkok #FloodRelief #น้ำท่วม ต้องการความช่วยเหลือ!!!"
        self.assertEqual(
            clean_text(raw),
            "severe flooding in bangkok floodrelief น้ำท่วม ต้องการความช่วยเหลือ",
        )

    def test_clean_text_normalizes_whitespace_and_handles_null(self):
        self.assertEqual(clean_text("  Help\n\tneeded   now  "), "help needed now")
        self.assertEqual(clean_text(None), "")
        self.assertEqual(clean_text(float("nan")), "")

    def test_map_severity_all_11_classes(self):
        expected = {
            "injured_or_dead_people": "Critical",
            "missing_and_found_people": "Critical",
            "requests_or_needs": "Critical",
            "infrastructure_and_utilities_damage": "High",
            "displaced_and_evacuations": "High",
            "response_efforts": "High",
            "caution_and_advice": "Medium",
            "donation_and_volunteering": "Medium",
            "affected_individual": "Medium",
            "not_humanitarian": "Low",
            "sympathy_and_support": "Low",
        }
        self.assertEqual(set(SEVERITY_MAP.keys()), set(expected.keys()))
        for label, tier in expected.items():
            self.assertEqual(map_severity(label), tier)

    def test_map_severity_raises_on_unknown_or_null(self):
        for bad in [None, float("nan"), "", "unknown_label"]:
            with self.assertRaises(ValueError):
                map_severity(bad)


if __name__ == "__main__":
    unittest.main()
