"""CLI FAISS index builder with Thai PUA/Sara Am PDF text repair."""

import argparse
import logging
import os
from pathlib import Path
import re
import unicodedata

try:
    from src.config import (
        DEFAULT_EMBEDDING_MODEL,
        FAISS_INDEX_DIR,
        FALLBACK_GEMINI_MODELS,
        MANUALS_DIR,
        configure_logging,
        get_default_gemini_model,
        load_env,
        load_huggingface_embeddings,
    )
    from src.hybrid_retriever import infer_doc_disaster_type
except ImportError:  # pragma: no cover - direct script execution fallback
    from config import (
        DEFAULT_EMBEDDING_MODEL,
        FAISS_INDEX_DIR,
        FALLBACK_GEMINI_MODELS,
        MANUALS_DIR,
        configure_logging,
        get_default_gemini_model,
        load_env,
        load_huggingface_embeddings,
    )
    from hybrid_retriever import infer_doc_disaster_type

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
        candidate_models = list(
            dict.fromkeys([get_default_gemini_model(), *FALLBACK_GEMINI_MODELS])
        )
        for model_name in candidate_models:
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


def _load_existing_docs_by_source(output_dir: Path, embeddings) -> dict[str, list]:
    """Load existing docstore Documents grouped by basename(source) for offline OCR preservation."""
    if not (output_dir / "index.faiss").is_file() or not (output_dir / "index.pkl").is_file():
        return {}
    try:
        from langchain_community.vectorstores import FAISS

        existing_db = FAISS.load_local(
            str(output_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        docstore_dict = getattr(getattr(existing_db, "docstore", None), "_dict", {})
        grouped: dict[str, list] = {}
        for doc in docstore_dict.values():
            src_name = Path(str((doc.metadata or {}).get("source", ""))).name
            if src_name:
                grouped.setdefault(src_name, []).append(doc)
        return grouped
    except Exception as exc:
        logger.warning("Could not load existing FAISS index for OCR preservation: %s", exc)
        return {}


def build_faiss_index(
    manuals_dir: Path = MANUALS_DIR,
    output_dir: Path = FAISS_INDEX_DIR,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    allow_partial: bool = False,
    preserve_existing_ocr: bool = True,
) -> int:
    """Load PDFs from manuals_dir, repair Thai text, split into chunks, and save FAISS index."""
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if not manuals_dir.is_dir():
        raise FileNotFoundError(f"Manuals directory not found: {manuals_dir}")

    pdf_files = sorted(manuals_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {manuals_dir}")

    embeddings = load_huggingface_embeddings(embedding_model)
    existing_by_source = (
        _load_existing_docs_by_source(output_dir, embeddings)
        if preserve_existing_ocr
        else {}
    )

    documents = []
    preserved_chunks = []
    failed_pdfs: list[str] = []
    for pdf_file in pdf_files:
        dtype = infer_doc_disaster_type(pdf_file.name)
        try:
            raw_docs = PyPDFLoader(str(pdf_file)).load()
            valid_docs = []
            for doc in raw_docs:
                fixed = repair_thai_pdf_text(doc.page_content)
                if is_readable_text(fixed):
                    doc.page_content = fixed
                    doc.metadata = {**(doc.metadata or {}), "disaster_type": dtype}
                    valid_docs.append(doc)

            if valid_docs and len(valid_docs) >= len(raw_docs) * 0.3:
                documents.extend(valid_docs)
                logger.info("Loaded %s (%d/%d pages, type=%s)", pdf_file.name, len(valid_docs), len(raw_docs), dtype)
            else:
                logger.info("Running Gemini OCR fallback for scanned PDF: %s", pdf_file.name)
                ocr_docs = extract_pdf_with_gemini_ocr(pdf_file)
                if ocr_docs:
                    for doc in ocr_docs:
                        doc.metadata = {**(doc.metadata or {}), "disaster_type": dtype}
                    documents.extend(ocr_docs)
                    logger.info("Loaded %s via Gemini OCR (%d document(s), type=%s)", pdf_file.name, len(ocr_docs), dtype)
                elif pdf_file.name in existing_by_source:
                    from langchain_core.documents import Document

                    for doc in existing_by_source[pdf_file.name]:
                        preserved_chunks.append(
                            Document(
                                page_content=repair_thai_pdf_text(doc.page_content),
                                metadata={**(doc.metadata or {}), "disaster_type": dtype},
                            )
                        )
                    logger.info(
                        "Preserved %d existing OCR chunk(s) for %s (type=%s)",
                        len(existing_by_source[pdf_file.name]),
                        pdf_file.name,
                        dtype,
                    )
                else:
                    failed_pdfs.append(pdf_file.name)
                    logger.error(
                        "No readable documents extracted from %s (PyPDF and Gemini OCR failed).",
                        pdf_file.name,
                    )
        except Exception as exc:
            failed_pdfs.append(pdf_file.name)
            logger.error("Failed processing %s: %s", pdf_file.name, exc)

    if not documents and not preserved_chunks:
        raise RuntimeError("No readable manual documents extracted; FAISS index was not built.")

    if failed_pdfs and not allow_partial:
        raise RuntimeError(
            "Failed to extract readable content from PDF(s): "
            f"{', '.join(failed_pdfs)}. "
            "Existing FAISS index was not overwritten; pass --allow-partial (allow_partial=True) to build anyway."
        )

    if failed_pdfs:
        logger.warning(
            "Building partial FAISS index (--allow-partial); skipped PDF(s): %s",
            ", ".join(failed_pdfs),
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents) if documents else []
    chunks.extend(preserved_chunks)
    for chunk in chunks:
        chunk.page_content = repair_thai_pdf_text(chunk.page_content)
        src_name = Path(str((chunk.metadata or {}).get("source", ""))).name
        chunk.metadata = {
            **(chunk.metadata or {}),
            "disaster_type": infer_doc_disaster_type(src_name),
        }

    logger.info("Prepared %d total chunks (including %d preserved OCR chunks).", len(chunks), len(preserved_chunks))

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
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow saving a partial FAISS index even if some PDFs fail extraction/OCR.",
    )
    parser.add_argument(
        "--no-preserve-existing-ocr",
        action="store_true",
        help="Do not fall back to existing OCR chunks if Gemini OCR is unavailable.",
    )
    args = parser.parse_args()
    build_faiss_index(
        manuals_dir=args.manuals_dir,
        output_dir=args.output_dir,
        allow_partial=args.allow_partial,
        preserve_existing_ocr=not args.no_preserve_existing_ocr,
    )


if __name__ == "__main__":
    main()
