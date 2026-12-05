"""CLI FAISS index builder with Thai PUA/Sara Am PDF text repair."""

import argparse
import logging
import os
from pathlib import Path
import re
import unicodedata

from src.config import (
    DEFAULT_EMBEDDING_MODEL,
    FAISS_INDEX_DIR,
    MANUALS_DIR,
    configure_logging,
    load_env,
)

logger = logging.getLogger(__name__)

THAI_PUA_MAP: dict[str, str] = {
    "\uf700": "\u0e10", "\uf701": "\u0e34", "\uf702": "\u0e35", "\uf703": "\u0e36", "\uf704": "\u0e37",
    "\uf705": "\u0e48", "\uf706": "\u0e49", "\uf707": "\u0e4a", "\uf708": "\u0e4b", "\uf709": "\u0e4c",
    "\uf70a": "\u0e48", "\uf70b": "\u0e49", "\uf70c": "\u0e4a", "\uf70d": "\u0e4b", "\uf70e": "\u0e4c",
    "\uf70f": "\u0e0d", "\uf710": "\u0e31", "\uf711": "\u0e4d", "\uf712": "\u0e47", "\uf713": "\u0e48",
    "\uf714": "\u0e49", "\uf715": "\u0e4a", "\uf716": "\u0e4b", "\uf717": "\u0e4c", "\uf718": "\u0e38",
    "\uf719": "\u0e39", "\uf71a": "\u0e3a",
}


def repair_thai_pdf_text(text: str) -> str:
    """Repair Thai Private Use Area glyphs, broken Sara Am, and replacement characters from PDFs."""
    if not text:
        return ""
    repaired = text
    for pua_char, std_char in THAI_PUA_MAP.items():
        repaired = repaired.replace(pua_char, std_char)
    repaired = unicodedata.normalize("NFKC", repaired)

    repaired = re.sub("\ufffd([\u0e48-\u0e4b])\u0e32", "\\1\u0e33", repaired)
    repaired = re.sub("([\u0e48-\u0e4b])\ufffd\u0e32", "\\1\u0e33", repaired)
    repaired = repaired.replace("\ufffd\u0e32", "\u0e33")
    repaired = re.sub("\u0e4d([\u0e48-\u0e4b])\u0e32", "\\1\u0e33", repaired)
    repaired = re.sub("([\u0e48-\u0e4b])\u0e4d\u0e32", "\\1\u0e33", repaired)
    repaired = repaired.replace("\u0e4d\u0e32", "\u0e33")
    repaired = repaired.replace("\u0e33\u0e32", "\u0e33")
    repaired = repaired.replace("\ufffd", "")
    return repaired.strip()


def is_readable_text(text: str, min_chars: int = 40) -> bool:
    """Return True if extracted PDF text contains readable Thai or English content."""
    if not text or len(text.strip()) < min_chars:
        return False
    thai_chars = len(re.findall(r"[\u0e00-\u0e7f]", text))
    en_words = len(re.findall(r"\b[a-zA-Z]{4,}\b", text))
    return (thai_chars >= 25) or (en_words >= 15)


def extract_pdf_with_gemini_ocr(pdf_path: Path) -> list:
    """Fallback OCR for scanned PDFs using Gemini multimodal API."""
    from langchain_core.documents import Document

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.warning("GEMINI_API_KEY not set; skipping OCR for %s", pdf_path.name)
        return []

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        pdf_bytes = pdf_path.read_bytes()
        prompt = (
            "คุณคือระบบ OCR อัจฉริยะ กรุณาถอดข้อความภาษาไทยและเนื้อหาความรู้เรื่องการเตรียมตัว/การเอาตัวรอดจากภัยพิบัติทั้งหมด "
            "ที่ปรากฏในเอกสาร PDF นี้ ออกมาให้ครบถ้วน ชัดเจน และเรียงตามหัวข้อ"
        )
        for model_name in ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash"]:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                        prompt,
                    ],
                )
                extracted = (response.text or "").strip()
                if extracted:
                    return [
                        Document(
                            page_content=repair_thai_pdf_text(extracted),
                            metadata={"source": str(pdf_path), "extraction": f"gemini_ocr:{model_name}"},
                        )
                    ]
            except Exception as exc:
                logger.warning("Gemini OCR (%s) failed for %s: %s", model_name, pdf_path.name, exc)
    except Exception as exc:
        logger.error("Gemini OCR error for %s: %s", pdf_path.name, exc)
    return []


def build_faiss_index(
    manuals_dir: Path = MANUALS_DIR,
    output_dir: Path = FAISS_INDEX_DIR,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> int:
    """Load PDFs from manuals_dir, repair Thai text, split into chunks, and save FAISS index."""
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if not manuals_dir.is_dir():
        raise FileNotFoundError(f"Manuals directory not found: {manuals_dir}")

    pdf_files = sorted(manuals_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {manuals_dir}")

    documents = []
    for pdf_file in pdf_files:
        try:
            raw_docs = PyPDFLoader(str(pdf_file)).load()
            valid_docs = []
            for doc in raw_docs:
                fixed = repair_thai_pdf_text(doc.page_content)
                if is_readable_text(fixed):
                    doc.page_content = fixed
                    valid_docs.append(doc)

            if valid_docs and len(valid_docs) >= len(raw_docs) * 0.3:
                documents.extend(valid_docs)
                logger.info("Loaded %s (%d/%d pages)", pdf_file.name, len(valid_docs), len(raw_docs))
            else:
                logger.info("Running Gemini OCR fallback for scanned PDF: %s", pdf_file.name)
                documents.extend(extract_pdf_with_gemini_ocr(pdf_file))
        except Exception as exc:
            logger.error("Failed processing %s: %s", pdf_file.name, exc)

    if not documents:
        raise RuntimeError("No readable manual documents extracted; FAISS index was not built.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info("Split %d documents into %d chunks.", len(documents), len(chunks))

    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local(str(output_dir))
    logger.info("Saved FAISS index (%d chunks) to %s", len(chunks), output_dir)
    return len(chunks)


def main() -> None:
    configure_logging()
    load_env()
    parser = argparse.ArgumentParser(description="Rebuild FAISS index from disaster manuals.")
    parser.add_argument("--manuals-dir", type=Path, default=MANUALS_DIR)
    parser.add_argument("--output-dir", type=Path, default=FAISS_INDEX_DIR)
    args = parser.parse_args()
    build_faiss_index(manuals_dir=args.manuals_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
