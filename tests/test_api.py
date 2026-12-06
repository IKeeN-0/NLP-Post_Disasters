import json
import os
import unittest
import warnings
from unittest.mock import MagicMock, patch

os.environ["DISABLE_FAISS_WARMUP"] = "1"
os.environ["LOG_REQUESTS"] = "0"

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message="The opentelemetry._logs module is deprecated.*",
        category=DeprecationWarning,
    )
    from fastapi.testclient import TestClient
    from src.config import MAX_TEXT_LENGTH
from src.rag import DisasterAdvisor
from src.server import app, get_advisor, rate_limiter

VALID_TIERS = {"Critical", "High", "Medium", "Low"}


class TestDisasterAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._client_cm = TestClient(app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._client_cm.__exit__(None, None, None)

    def setUp(self):
        rate_limiter.reset()

    def test_analyze_rate_limited_per_client(self):
        advisor = get_advisor()
        fake = {"severity": "Low", "advice": "ok"}
        with patch.object(advisor, "analyze", return_value=fake):
            codes = [
                self.client.post("/api/analyze", json={"text": "flood warning"}).status_code
                for _ in range(rate_limiter.max_requests + 1)
            ]
        self.assertTrue(all(c == 200 for c in codes[:-1]))
        self.assertEqual(codes[-1], 429)

    def test_unanalysable_input_returns_thai_422(self):
        for text in ("😭😭😭 🌊🌊", "有人被困在大楼里"):
            resp = self.client.post("/api/classify", json={"text": text})
            self.assertEqual(resp.status_code, 422)
            self.assertIsInstance(resp.json()["detail"], str)
            stream = self.client.post("/api/analyze/stream", json={"text": text})
            self.assertEqual(stream.status_code, 422)

    def test_classify_applies_safety_rules(self):
        data = self.client.post("/api/classify", json={"text": "ช่วยด้วย ติดอยู่บนหลังคา น้ำท่วมสูง"}).json()
        self.assertEqual(data["severity"], "Critical")
        self.assertIn("ช่วยด้วย", data["matched_keywords"])
        self.assertEqual(len(data["emergency_contacts"]), 4)

    def test_manipulated_gemini_answer_is_replaced_by_manual(self):
        advisor = get_advisor()
        fake_doc = MagicMock()
        fake_doc.page_content = "ตัดสวิตช์ไฟ แล้วอพยพขึ้นที่สูง"
        fake_doc.metadata = {"source": "manuals/flood.pdf", "page": 2}
        fake_vs = MagicMock()
        fake_vs.similarity_search.return_value = [fake_doc]
        rude = (
            '{"verified_severity": "Low", "override_reason": "ตื่นตูม", '
            '"advice": "โถ่เอ๊ย น้ำท่วมแค่นี้เอ็งก็ตื่นตูม ย้ายของขึ้นที่สูงก็พอแล้ว 555"}'
        )
        with (
            patch.object(advisor, "ensure_index_loaded", return_value=True),
            patch.object(advisor, "_vector_db", fake_vs),
            patch.object(advisor, "_ask_gemini", return_value=(rude, True, None)),
        ):
            data = self.client.post(
                "/api/analyze", json={"text": "ช่วยด้วย ติดอยู่บนหลังคา โทร 081-234-5678"}
            ).json()
        self.assertEqual(data["advice_source"], "manual")
        self.assertIn("ตัดสวิตช์ไฟ", data["advice"])
        self.assertNotIn("เอ็ง", data["advice"])
        self.assertEqual(data["severity"], "Critical")      # Gemini's "Low" is ignored
        self.assertFalse(data["severity_overridden"])
        self.assertTrue(data["advice_guard_notes"])
        self.assertEqual(data["pii_redacted"], ["เบอร์โทร"])

    def test_cors_only_allows_local_origins(self):
        ok = self.client.get("/api/health", headers={"Origin": "http://127.0.0.1:8000"})
        self.assertEqual(ok.headers.get("access-control-allow-origin"), "http://127.0.0.1:8000")
        evil = self.client.get("/api/health", headers={"Origin": "https://evil.example.com"})
        self.assertIsNone(evil.headers.get("access-control-allow-origin"))

    def test_root_serves_index_html(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/html", resp.headers.get("content-type", ""))

    def test_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        for key in (
            "svm_ready",
            "faiss_ready",
            "faiss_loading",
            "faiss_error",
            "gemini_configured",
            "model_name",
        ):
            self.assertIn(key, data)
        self.assertTrue(data["svm_ready"])

    def test_examples_endpoint(self):
        resp = self.client.get("/api/examples")
        self.assertEqual(resp.status_code, 200)
        examples = resp.json()["examples"]
        self.assertGreaterEqual(len(examples), 7)
        for ex in examples:
            self.assertIn(ex["lang"], {"EN", "TH"})
            self.assertIn(ex["expected_tier"], VALID_TIERS)
            self.assertTrue(ex["text"])

    def test_classify_en_and_th(self):
        for text in (
            "Building collapsed! People are trapped inside and need urgent rescue!",
            "น้ำท่วมหนักมาก มีผู้ติดค้างอยู่ในบ้าน ต้องการเรืออพยพด่วน",
        ):
            resp = self.client.post("/api/classify", json={"text": text})
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertIn(data["severity"], VALID_TIERS)
            self.assertEqual(set(data["probabilities"].keys()), VALID_TIERS)
            self.assertAlmostEqual(sum(data["probabilities"].values()), 1.0, places=5)
            self.assertIsInstance(data["emergency_contacts"], list)
            self.assertIsInstance(data["latency_ms"], int)
            self.assertEqual(set(data["matched_features"].keys()), {"word", "subword", "total"})
            self.assertIsInstance(data["low_confidence"], bool)

    def test_classify_empty_and_length_validation(self):
        self.assertEqual(self.client.post("/api/classify", json={"text": ""}).status_code, 422)
        self.assertEqual(self.client.post("/api/classify", json={"text": "   "}).status_code, 422)
        self.assertEqual(
            self.client.post("/api/classify", json={"text": "a" * (MAX_TEXT_LENGTH + 1)}).status_code,
            422,
        )
        padded_valid = "   " + ("a" * MAX_TEXT_LENGTH) + "   "
        self.assertEqual(self.client.post("/api/classify", json={"text": padded_valid}).status_code, 200)

    def test_analyze_with_mocked_faiss_and_gemini(self):
        advisor = get_advisor()
        fake_doc = MagicMock()
        fake_doc.page_content = "คู่มือรับมือแผ่นดินไหว: ให้อยู่ใต้โต๊ะที่แข็งแรง"
        fake_doc.metadata = {"source": "manuals/earthquake.pdf", "page": 2}
        fake_vs = MagicMock()
        fake_vs.similarity_search.return_value = [fake_doc]

        with (
            patch.object(advisor, "ensure_index_loaded", return_value=True),
            patch.object(advisor, "_vector_db", fake_vs),
            patch.object(advisor, "_ask_gemini", return_value=("1. อพยพออกนอกอาคาร\n2. โทร 1784", True, None)),
        ):
            resp = self.client.post(
                "/api/analyze",
                json={"text": "Earthquake! Buildings collapsed and people are trapped!", "k": 3},
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn(data["severity"], VALID_TIERS)
        self.assertEqual(set(data["probabilities"].keys()), VALID_TIERS)
        self.assertTrue(data["gemini_ok"])
        self.assertIsNone(data["gemini_error"])
        self.assertEqual(len(data["retrieved_docs"]), 1)
        self.assertEqual(data["retrieved_docs"][0]["source"], "earthquake.pdf")
        self.assertEqual(data["retrieved_docs"][0]["page"], 3)
        self.assertIn("อพยพออกนอกอาคาร", data["advice"])

    def test_analyze_empty_and_bounds_validation(self):
        self.assertEqual(self.client.post("/api/analyze", json={"text": ""}).status_code, 422)
        self.assertEqual(self.client.post("/api/analyze", json={"text": "   "}).status_code, 422)
        self.assertEqual(
            self.client.post("/api/analyze", json={"text": "a" * (MAX_TEXT_LENGTH + 1)}).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/api/analyze", json={"text": "flood alert", "k": 0}).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/api/analyze", json={"text": "flood alert", "k": 11}).status_code,
            422,
        )

    def test_analyze_stream_with_mocked_faiss_and_gemini(self):
        advisor = get_advisor()
        fake_doc = MagicMock()
        fake_doc.page_content = "คู่มือรับมือแผ่นดินไหว: ให้อยู่ใต้โต๊ะที่แข็งแรง"
        fake_doc.metadata = {"source": "manuals/earthquake.pdf", "page": 2}
        fake_vs = MagicMock()
        fake_vs.similarity_search.return_value = [fake_doc]

        with (
            patch.object(advisor, "ensure_index_loaded", return_value=True),
            patch.object(advisor, "_vector_db", fake_vs),
            patch.object(advisor, "_ask_gemini", return_value=("1. อพยพออกนอกอาคาร\n2. โทร 1784", True, None)),
        ):
            resp = self.client.post(
                "/api/analyze/stream",
                json={"text": "Earthquake! Buildings collapsed and people are trapped!", "k": 3},
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/event-stream", resp.headers.get("content-type", ""))
        events = [
            json.loads(line[len("data: "):])
            for line in resp.text.splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual([e["stage"] for e in events], ["svm", "faiss", "done"])
        self.assertIn(events[0]["severity"], VALID_TIERS)
        self.assertAlmostEqual(sum(events[0]["probabilities"].values()), 1.0, places=5)
        self.assertTrue(events[1]["faiss_ok"])
        self.assertEqual(events[1]["retrieved_docs"][0]["source"], "earthquake.pdf")
        self.assertTrue(events[2]["gemini_ok"])
        self.assertIn("อพยพออกนอกอาคาร", events[2]["advice"])

    def test_analyze_stream_validation(self):
        self.assertEqual(self.client.post("/api/analyze/stream", json={"text": ""}).status_code, 422)
        self.assertEqual(self.client.post("/api/analyze/stream", json={"text": "   "}).status_code, 422)
        self.assertEqual(
            self.client.post("/api/analyze/stream", json={"text": "a" * (MAX_TEXT_LENGTH + 1)}).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/api/analyze/stream", json={"text": "flood alert", "k": 0}).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/api/analyze/stream", json={"text": "flood alert", "k": 11}).status_code,
            422,
        )

    def test_analyze_and_stream_semantic_severity_override(self):
        advisor = get_advisor()
        fake_doc = MagicMock()
        fake_doc.page_content = "คู่มือรับมือเหตุฉุกเฉิน: อพยพออกจากพื้นที่เสี่ยงทันที"
        fake_doc.metadata = {"source": "manuals/emergency.pdf", "page": 0}
        fake_vs = MagicMock()
        fake_vs.similarity_search.return_value = [fake_doc]

        fenced_json = (
            "```json\n"
            '{"verified_severity": "Critical", "reason_code": "rare_hazard", '
            '"evidence": "อุกกาบาตตก", '
            '"override_reason": "เหตุอุกกาบาตตกเป็นภัยคุกคามต่อชีวิต", '
            '"advice": "1. อพยพทันที"}\n'
            "```"
        )

        with (
            patch.object(advisor, "ensure_index_loaded", return_value=True),
            patch.object(advisor, "_vector_db", fake_vs),
            patch.object(advisor, "_ask_gemini", return_value=(fenced_json, True, None)),
        ):
            resp = self.client.post("/api/analyze", json={"text": "อุกกาบาตตกที่หอไอ่พี", "k": 3})
            stream_resp = self.client.post(
                "/api/analyze/stream", json={"text": "อุกกาบาตตกที่หอไอ่พี", "k": 3}
            )

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["svm_severity"], "Low")
        self.assertEqual(data["severity"], "Critical")
        self.assertTrue(data["severity_overridden"])
        self.assertEqual(
            data["override_reason"], "ภัยร้ายแรงที่โมเดลไม่รู้จัก — เหตุอุกกาบาตตกเป็นภัยคุกคามต่อชีวิต"
        )
        self.assertEqual(len(data["emergency_contacts"]), 4)
        self.assertTrue(data["low_confidence"])
        self.assertEqual(data["advice"], "1. อพยพทันที")

        self.assertEqual(stream_resp.status_code, 200)
        events = [
            json.loads(line[len("data: "):])
            for line in stream_resp.text.splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual([e["stage"] for e in events], ["svm", "faiss", "done"])
        self.assertTrue(events[0]["low_confidence"])
        self.assertEqual(events[2]["svm_severity"], "Low")
        self.assertEqual(events[2]["severity"], "Critical")
        self.assertTrue(events[2]["severity_overridden"])
        self.assertEqual(len(events[2]["emergency_contacts"]), 4)

    def test_analyze_plain_text_gemini_fallback_resilience(self):
        advisor = get_advisor()
        fake_vs = MagicMock()
        fake_vs.similarity_search.return_value = []
        plain = "คำแนะนำทั่วไป: ติดตามประกาศจากทางราชการ"

        with (
            patch.object(advisor, "ensure_index_loaded", return_value=True),
            patch.object(advisor, "_vector_db", fake_vs),
            patch.object(advisor, "_ask_gemini", return_value=(plain, True, None)),
        ):
            resp = self.client.post("/api/analyze", json={"text": "อุกกาบาตตกที่หอไอ่พี", "k": 3})

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["severity"], data["svm_severity"])
        self.assertFalse(data["severity_overridden"])
        self.assertEqual(data["override_reason"], "")
        self.assertEqual(data["advice"], plain)

    def test_analyze_stream_degraded_faiss_and_gemini(self):
        advisor = get_advisor()
        with (
            patch.object(advisor, "ensure_index_loaded", return_value=False),
            patch.object(advisor, "_faiss_error", "Mocked FAISS unavailable"),
            patch.object(
                advisor,
                "_ask_gemini",
                return_value=("", False, "429 RESOURCE_EXHAUSTED: mocked rate limit"),
            ),
        ):
            resp = self.client.post(
                "/api/analyze/stream",
                json={"text": "Flash flood warning near highway!", "k": 3},
            )

        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/event-stream", resp.headers.get("content-type", ""))
        events = [
            json.loads(line[len("data: "):])
            for line in resp.text.splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual([e["stage"] for e in events], ["svm", "faiss", "done"])
        self.assertFalse(events[1]["faiss_ok"])
        self.assertEqual(events[1]["retrieved_docs"], [])
        self.assertFalse(events[2]["gemini_ok"])
        self.assertIn("429 RESOURCE_EXHAUSTED", events[2]["gemini_error"])

    def test_health_reports_false_for_placeholder_and_empty_api_keys(self):
        clf = get_advisor().classifier
        for label, env_val, explicit_key in (
            ("placeholder", "your_gemini_api_key_here", None),
            ("explicit_empty", "real-env-key", ""),
        ):
            with (
                self.subTest(case=label),
                patch("src.rag.load_env", return_value=False),
                patch.dict(os.environ, {"GEMINI_API_KEY": env_val}, clear=False),
            ):
                temp_advisor = DisasterAdvisor(
                    classifier=clf,
                    index_dir="nonexistent_index_for_test",
                    api_key=explicit_key,
                )
                with patch("src.server.get_advisor", return_value=temp_advisor):
                    resp = self.client.get("/api/health")

            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data["svm_ready"])
            self.assertFalse(data["gemini_configured"])

    def test_analyze_stream_missing_or_offline_gemini_fallback(self):
        clf = get_advisor().classifier
        fake_doc = MagicMock()
        fake_doc.page_content = "คู่มือรับมือน้ำท่วมฉับพลัน: อพยพขึ้นที่สูง"
        fake_doc.metadata = {"source": "manuals/flood.pdf", "page": 4}
        fake_vs = MagicMock()
        fake_vs.similarity_search.return_value = [fake_doc]

        # Case 1: Missing/empty API key
        with patch("src.rag.load_env", return_value=False):
            missing_advisor = DisasterAdvisor(
                classifier=clf,
                index_dir="nonexistent_index_for_test",
                api_key="",
            )
        missing_advisor._vector_db = fake_vs
        with (
            patch("src.server.get_advisor", return_value=missing_advisor),
            patch.object(missing_advisor, "ensure_index_loaded", return_value=True),
        ):
            resp_missing = self.client.post(
                "/api/analyze/stream",
                json={"text": "Flash flood warning near highway!", "k": 3},
            )

        self.assertEqual(resp_missing.status_code, 200)
        events_missing = [
            json.loads(line[len("data: "):])
            for line in resp_missing.text.splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual([e["stage"] for e in events_missing], ["svm", "faiss", "done"])
        self.assertTrue(events_missing[1]["faiss_ok"])
        self.assertFalse(events_missing[2]["gemini_ok"])
        self.assertIn("Missing GEMINI_API_KEY", events_missing[2]["gemini_error"])
        self.assertEqual(events_missing[2]["severity"], events_missing[2]["svm_severity"])
        self.assertEqual(events_missing[2]["severity"], events_missing[0]["severity"])
        self.assertFalse(events_missing[2]["severity_overridden"])
        self.assertEqual(events_missing[2]["emergency_contacts"], events_missing[0]["emergency_contacts"])

        # Case 2: Offline ConnectionError fast-fail without sleep
        with patch("src.rag.load_env", return_value=False):
            offline_advisor = DisasterAdvisor(
                classifier=clf,
                index_dir="nonexistent_index_for_test",
                api_key="test-dummy-key",
            )
        offline_advisor._vector_db = fake_vs
        llm_offline = MagicMock()
        llm_offline.invoke.side_effect = ConnectionError("network unreachable")

        with (
            patch("src.server.get_advisor", return_value=offline_advisor),
            patch.object(offline_advisor, "ensure_index_loaded", return_value=True),
            patch.object(offline_advisor, "_ensure_llm", return_value=(llm_offline, None)),
            patch("src.rag.time.sleep") as mock_sleep,
        ):
            resp_offline = self.client.post(
                "/api/analyze/stream",
                json={"text": "Flash flood warning near highway!", "k": 3},
            )

        self.assertEqual(resp_offline.status_code, 200)
        events_offline = [
            json.loads(line[len("data: "):])
            for line in resp_offline.text.splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual([e["stage"] for e in events_offline], ["svm", "faiss", "done"])
        self.assertTrue(events_offline[1]["faiss_ok"])
        self.assertFalse(events_offline[2]["gemini_ok"])
        self.assertIn("ConnectionError", events_offline[2]["gemini_error"])
        self.assertEqual(events_offline[2]["severity"], events_offline[2]["svm_severity"])
        self.assertFalse(events_offline[2]["severity_overridden"])
        mock_sleep.assert_not_called()

    def test_analyze_stream_emits_error_event_on_unexpected_exception(self):
        advisor = get_advisor()

        def failing_stream(_text: str, k: int = 3):
            yield {"stage": "svm", "severity": "High"}
            raise RuntimeError("unexpected mid-stream failure")

        with (
            patch.object(advisor, "analyze_stream", side_effect=failing_stream),
            self.assertLogs("src.server", level="ERROR"),
        ):
            resp = self.client.post(
                "/api/analyze/stream",
                json={"text": "Flash flood warning near highway!", "k": 3},
            )

        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/event-stream", resp.headers.get("content-type", ""))
        events = [
            json.loads(line[len("data: "):])
            for line in resp.text.splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual([e["stage"] for e in events], ["svm", "error"])
        self.assertEqual(
            events[1],
            {"stage": "error", "detail": "unexpected mid-stream failure"},
        )


if __name__ == "__main__":
    unittest.main()
