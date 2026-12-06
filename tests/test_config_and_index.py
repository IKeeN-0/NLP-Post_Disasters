import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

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
    get_default_gemini_model,
    load_env,
    load_huggingface_embeddings,
    resolve_embedding_model_path,
)
from src.index_builder import (
    build_faiss_index,
    extract_pdf_with_gemini_ocr,
    is_readable_text,
    repair_thai_pdf_text,
)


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

    def test_resolve_embedding_model_path_and_loader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual(resolve_embedding_model_path(tmpdir), tmpdir)

        fake_hf = ModuleType("huggingface_hub")
        fake_hf.snapshot_download = MagicMock(return_value="/cached/snapshot/minilm")
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            self.assertEqual(
                resolve_embedding_model_path("org/test-model"),
                "/cached/snapshot/minilm",
            )
            fake_hf.snapshot_download.assert_called_once_with(
                "org/test-model",
                local_files_only=True,
            )

        fake_hf_err = ModuleType("huggingface_hub")
        fake_hf_err.snapshot_download = MagicMock(side_effect=RuntimeError("offline miss"))
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf_err}):
            self.assertEqual(
                resolve_embedding_model_path("org/missing-model"),
                "org/missing-model",
            )

        fake_lc_comm = ModuleType("langchain_community")
        fake_lc_emb = ModuleType("langchain_community.embeddings")
        fake_emb_cls = MagicMock(return_value="FAKE_EMBEDDINGS")
        fake_lc_emb.HuggingFaceEmbeddings = fake_emb_cls
        with patch.dict(
            sys.modules,
            {
                "huggingface_hub": fake_hf,
                "langchain_community": fake_lc_comm,
                "langchain_community.embeddings": fake_lc_emb,
            },
        ):
            emb = load_huggingface_embeddings("org/test-model")
        self.assertEqual(emb, "FAKE_EMBEDDINGS")
        fake_emb_cls.assert_called_once_with(model_name="/cached/snapshot/minilm")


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

    def test_build_faiss_index_refuses_partial_overwrite_on_ocr_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manuals_dir = root / "manuals"
            output_dir = root / "faiss_out"
            manuals_dir.mkdir()
            output_dir.mkdir()

            good_pdf = manuals_dir / "good.pdf"
            bad_pdf = manuals_dir / "scanned_empty.pdf"
            good_pdf.write_bytes(b"%PDF-1.4 good")
            bad_pdf.write_bytes(b"%PDF-1.4 scanned")

            existing_pkl = output_dir / "index.pkl"
            existing_faiss = output_dir / "index.faiss"
            existing_pkl.write_bytes(b"ORIGINAL_INDEX_PKL")
            existing_faiss.write_bytes(b"ORIGINAL_INDEX_FAISS")

            class FakePyPDFLoader:
                def __init__(self, path: str):
                    self.path = Path(path)

                def load(self):
                    if self.path.name == "good.pdf":
                        return [
                            Document(
                                page_content="คู่มือการรับมือภัยพิบัติแผ่นดินไหวและน้ำท่วมฉับพลันสำหรับประชาชนทั่วไป",
                                metadata={"source": str(self.path)},
                            )
                        ]
                    return [Document(page_content="", metadata={"source": str(self.path)})]

            fake_lc_comm = ModuleType("langchain_community")
            fake_lc_loaders = ModuleType("langchain_community.document_loaders")
            fake_lc_loaders.PyPDFLoader = FakePyPDFLoader
            fake_lc_emb = ModuleType("langchain_community.embeddings")
            fake_lc_emb.HuggingFaceEmbeddings = MagicMock()
            fake_lc_vs = ModuleType("langchain_community.vectorstores")
            fake_faiss_cls = MagicMock()
            fake_lc_vs.FAISS = fake_faiss_cls
            fake_splitters = ModuleType("langchain_text_splitters")
            fake_splitters.RecursiveCharacterTextSplitter = MagicMock()

            with (
                patch.dict(
                    sys.modules,
                    {
                        "langchain_community": fake_lc_comm,
                        "langchain_community.document_loaders": fake_lc_loaders,
                        "langchain_community.embeddings": fake_lc_emb,
                        "langchain_community.vectorstores": fake_lc_vs,
                        "langchain_text_splitters": fake_splitters,
                    },
                ),
                patch("src.index_builder.extract_pdf_with_gemini_ocr", return_value=[]) as mock_ocr,
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    build_faiss_index(
                        manuals_dir=manuals_dir,
                        output_dir=output_dir,
                        allow_partial=False,
                    )

            self.assertIn("scanned_empty.pdf", str(ctx.exception))
            mock_ocr.assert_called_once_with(bad_pdf)
            fake_faiss_cls.from_documents.assert_not_called()
            self.assertEqual(existing_pkl.read_bytes(), b"ORIGINAL_INDEX_PKL")
            self.assertEqual(existing_faiss.read_bytes(), b"ORIGINAL_INDEX_FAISS")

    def test_extract_pdf_with_gemini_ocr_uses_default_and_fallback_models(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "scanned.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 scanned")

            attempted_models: list[str] = []

            def fake_generate_content(model: str, contents: list):
                attempted_models.append(model)
                if model == "gemini-custom-override":
                    raise RuntimeError("404 NOT_FOUND")
                if model == FALLBACK_GEMINI_MODELS[0]:
                    return SimpleNamespace(
                        text="คู่มือเอาตัวรอดแผ่นดินไหว ให้อยู่ใต้โต๊ะที่แข็งแรงและออกห่างจากหน้าต่าง"
                    )
                raise AssertionError(f"Unexpected fallback beyond first working model: {model}")

            fake_client = SimpleNamespace(
                models=SimpleNamespace(generate_content=fake_generate_content)
            )
            fake_google = ModuleType("google")
            fake_genai = ModuleType("google.genai")
            fake_genai.Client = MagicMock(return_value=fake_client)
            fake_types = ModuleType("google.genai.types")
            fake_types.Part = SimpleNamespace(
                from_bytes=MagicMock(return_value="FAKE_PDF_PART")
            )
            fake_google.genai = fake_genai
            fake_genai.types = fake_types

            with (
                patch.dict(
                    os.environ,
                    {
                        "GEMINI_API_KEY": "dummy-ocr-key",
                        "GEMINI_MODEL": "gemini-custom-override",
                    },
                    clear=False,
                ),
                patch.dict(
                    sys.modules,
                    {
                        "google": fake_google,
                        "google.genai": fake_genai,
                        "google.genai.types": fake_types,
                    },
                ),
            ):
                self.assertEqual(get_default_gemini_model(), "gemini-custom-override")
                docs = extract_pdf_with_gemini_ocr(pdf_path)

            self.assertEqual(
                attempted_models,
                ["gemini-custom-override", FALLBACK_GEMINI_MODELS[0]],
            )
            self.assertEqual(len(docs), 1)
            self.assertEqual(
                docs[0].metadata["extraction"],
                f"gemini_ocr:{FALLBACK_GEMINI_MODELS[0]}",
            )
            self.assertIn("แผ่นดินไหว", docs[0].page_content)

            # Verify default model + fallback deduplication when GEMINI_MODEL is unset
            attempted_models.clear()

            def fail_all_models(model: str, contents: list):
                attempted_models.append(model)
                raise RuntimeError("429 RESOURCE_EXHAUSTED")

            fake_client_all_fail = SimpleNamespace(
                models=SimpleNamespace(generate_content=fail_all_models)
            )
            fake_genai.Client = MagicMock(return_value=fake_client_all_fail)

            env_without_model = os.environ.copy()
            env_without_model.pop("GEMINI_MODEL", None)
            env_without_model["GEMINI_API_KEY"] = "dummy-ocr-key"
            with (
                patch.dict(os.environ, env_without_model, clear=True),
                patch.dict(
                    sys.modules,
                    {
                        "google": fake_google,
                        "google.genai": fake_genai,
                        "google.genai.types": fake_types,
                    },
                ),
            ):
                self.assertEqual(get_default_gemini_model(), DEFAULT_GEMINI_MODEL)
                empty_docs = extract_pdf_with_gemini_ocr(pdf_path)

            self.assertEqual(empty_docs, [])
            self.assertEqual(
                attempted_models,
                list(dict.fromkeys([DEFAULT_GEMINI_MODEL, *FALLBACK_GEMINI_MODELS])),
            )


if __name__ == "__main__":
    unittest.main()
