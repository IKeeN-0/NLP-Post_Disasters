import unittest
from unittest.mock import MagicMock, patch

from src.rag import DisasterAdvisor


class TestDisasterAdvisorResilience(unittest.TestCase):
    def _make_advisor(self, model_name: str = "gemini-3.5-flash-lite") -> DisasterAdvisor:
        dummy_clf = MagicMock()
        return DisasterAdvisor(
            classifier=dummy_clf,
            index_dir="nonexistent_index_for_test",
            model_name=model_name,
            api_key="test-dummy-key",
        )

    def test_prompt_template_has_isolation_and_medium_rubric(self):
        self.assertIn("<user_post>\n{news_text}\n</user_post>", DisasterAdvisor.PROMPT_TEMPLATE)
        self.assertIn('"Medium"', DisasterAdvisor.PROMPT_TEMPLATE)

    def test_parse_gemini_json_variants(self):
        advisor = self._make_advisor()

        # Valid JSON
        sev, reason, advice = advisor._parse_gemini_json(
            '{"verified_severity": "Critical", "override_reason": "OOD", "advice": "อพยพ"}',
            "Low",
        )
        self.assertEqual((sev, reason, advice), ("Critical", "OOD", "อพยพ"))

        # Fenced JSON
        sev, reason, advice = advisor._parse_gemini_json(
            '```json\n{"verified_severity": "High", "override_reason": "Flood", "advice": "หนีขึ้นที่สูง"}\n```',
            "Medium",
        )
        self.assertEqual((sev, reason, advice), ("High", "Flood", "หนีขึ้นที่สูง"))

        # Invalid severity tier falls back to SVM severity
        sev, reason, advice = advisor._parse_gemini_json(
            '{"verified_severity": "UnknownTier", "override_reason": "x", "advice": "ทดสอบ"}',
            "Medium",
        )
        self.assertEqual((sev, reason, advice), ("Medium", "x", "ทดสอบ"))

        # Malformed JSON / plain text fallback
        sev, reason, advice = advisor._parse_gemini_json("คำแนะนำแบบข้อความธรรมดา", "High")
        self.assertEqual((sev, reason, advice), ("High", "", "คำแนะนำแบบข้อความธรรมดา"))

        # Empty string
        self.assertEqual(advisor._parse_gemini_json("   ", "Low"), ("Low", "", ""))

    def test_ask_gemini_404_fallback_preserves_model_name(self):
        advisor = self._make_advisor(model_name="gemini-3.5-flash-lite")
        llm_404 = MagicMock()
        llm_404.invoke.side_effect = RuntimeError("404 NOT_FOUND: model unavailable")
        llm_ok = MagicMock()
        llm_ok.invoke.return_value = MagicMock(content='{"verified_severity":"Low","override_reason":"","advice":"ok"}')

        def fake_ensure_llm(model_name=None):
            if model_name == "gemini-3.5-flash-lite":
                return llm_404, None
            return llm_ok, None

        with patch.object(advisor, "_ensure_llm", side_effect=fake_ensure_llm):
            text, ok, err = advisor._ask_gemini("test prompt")

        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertIn("ok", text)
        self.assertEqual(advisor.model_name, "gemini-3.5-flash-lite")
        llm_404.invoke.assert_called_once()
        llm_ok.invoke.assert_called_once()

    def test_ask_gemini_429_fast_fail_without_sleep(self):
        advisor = self._make_advisor()
        llm_429 = MagicMock()
        llm_429.invoke.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

        with (
            patch.object(advisor, "_ensure_llm", return_value=(llm_429, None)),
            patch("src.rag.time.sleep") as mock_sleep,
        ):
            text, ok, err = advisor._ask_gemini("test prompt")

        self.assertFalse(ok)
        self.assertEqual(text, "")
        self.assertIn("429 RESOURCE_EXHAUSTED", err)
        llm_429.invoke.assert_called_once()
        mock_sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
