import os
from pathlib import Path
import tempfile
import unittest

from src.config import (
    DATASET_DIR,
    DEFAULT_GEMINI_MODEL,
    FAISS_INDEX_DIR,
    FALLBACK_GEMINI_MODELS,
    MANUALS_DIR,
    MAX_TEXT_LENGTH,
    MODEL_PATH,
    PROJECT_ROOT,
    VECTORIZER_PATH,
    WEB_DIR,
    load_env,
)
from src.index_builder import is_readable_text, repair_thai_pdf_text


class TestConfig(unittest.TestCase):
    def test_paths_and_constants(self):
        self.assertTrue(PROJECT_ROOT.is_dir())
        self.assertEqual(MODEL_PATH.parent, PROJECT_ROOT)
        self.assertEqual(VECTORIZER_PATH.parent, PROJECT_ROOT)
        self.assertEqual(FAISS_INDEX_DIR.parent, PROJECT_ROOT)
        self.assertEqual(MANUALS_DIR.parent, PROJECT_ROOT)
        self.assertEqual(WEB_DIR.parent, PROJECT_ROOT)
        self.assertTrue(DATASET_DIR.is_dir())
        self.assertEqual(MAX_TEXT_LENGTH, 5000)
        self.assertEqual(DEFAULT_GEMINI_MODEL, "gemini-3.5-flash-lite")
        self.assertEqual(
            FALLBACK_GEMINI_MODELS,
            ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash"),
        )

    def test_load_env_utf8_bom_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_env = Path(tmpdir) / "missing.env"
            self.assertFalse(load_env(missing_env))

            env_file = Path(tmpdir) / ".env"
            env_file.write_text(
                "\ufeff# comment\nTEST_NLP_DISASTER_NEW=hello_world\nTEST_NLP_DISASTER_EXISTING=from_file\n",
                encoding="utf-8",
            )
            old_new = os.environ.pop("TEST_NLP_DISASTER_NEW", None)
            old_existing = os.environ.get("TEST_NLP_DISASTER_EXISTING")
            os.environ["TEST_NLP_DISASTER_EXISTING"] = "keep_me"
            try:
                load_env(env_file)
                self.assertEqual(os.environ.get("TEST_NLP_DISASTER_NEW"), "hello_world")
                self.assertEqual(os.environ.get("TEST_NLP_DISASTER_EXISTING"), "keep_me")
            finally:
                os.environ.pop("TEST_NLP_DISASTER_NEW", None)
                if old_new is not None:
                    os.environ["TEST_NLP_DISASTER_NEW"] = old_new
                if old_existing is None:
                    os.environ.pop("TEST_NLP_DISASTER_EXISTING", None)
                else:
                    os.environ["TEST_NLP_DISASTER_EXISTING"] = old_existing


class TestIndexBuilder(unittest.TestCase):
    def test_repair_thai_pdf_text_pua_and_sara_am(self):
        self.assertEqual(repair_thai_pdf_text(""), "")
        # PUA tone marks: \uf70b -> \u0e49 (mai tho), \uf70a -> \u0e48 (mai ek), \u0e4d\u0e32 -> \u0e33 (sara am)
        corrupted = "น\uf70b\ufffd\u0e32ท\uf70aวม ค\u0e4d\u0e32แนะนำ อันตร\ufffdาย"
        repaired = repair_thai_pdf_text(corrupted)
        self.assertNotIn("\ufffd", repaired)
        self.assertNotIn("\uf70a", repaired)
        self.assertNotIn("\uf70b", repaired)
        self.assertIn("คำแนะนำ", repaired)
        self.assertIn("น้ำท่วม", repaired)

    def test_repair_thai_pdf_text_tone_with_sara_am(self):
        self.assertEqual(repair_thai_pdf_text("น\ufffd\u0e49\u0e32"), "น้ำ")
        self.assertEqual(repair_thai_pdf_text("น\u0e49\u0e4d\u0e32"), "น้ำ")

    def test_is_readable_text(self):
        self.assertFalse(is_readable_text("short"))
        self.assertTrue(
            is_readable_text("คู่มือการรับมือภัยพิบัติแผ่นดินไหวและน้ำท่วมฉับพลันสำหรับประชาชนทั่วไป")
        )
        self.assertTrue(
            is_readable_text(
                "Emergency preparedness guidelines for earthquakes, flash floods, "
                "wildfires, landslides, evacuation routes, emergency shelters, and immediate medical response procedures."
            )
        )


if __name__ == "__main__":
    unittest.main()
