"""สร้างฐานข้อมูลคู่มือ (FAISS) จาก PDF ในโฟลเดอร์ manuals/

    python -m scripts.build_index            # ใช้ OCR cache ที่มีอยู่
    python -m scripts.build_index --reocr    # OCR PDF ภาพสแกนใหม่ด้วย Gemini (ต้องมี API key)
"""
from __future__ import annotations

import argparse
from collections import Counter

from src.config import EMBEDDING_MODEL, INDEX_DIR
from src.rag import Embedder, build_index, chunk_pages, load_manual_pages


def main(reocr: bool, model: str) -> None:
    print("กำลังโหลดคู่มือ...")
    pages = load_manual_pages(reocr=reocr)
    chunks = chunk_pages(pages)
    print(f"ได้ {len(chunks)} ท่อน (กรองท่อนตัวเลข/ซ้ำออกแล้ว)")
    print("  ต่อไฟล์:", dict(Counter(c.source for c in chunks)))
    print("  ต่อประเภทภัย:", dict(Counter(t for c in chunks for t in c.disaster_types)))
    print(f"กำลังสร้าง embedding ด้วย {model} ...")
    build_index(chunks, Embedder(model))
    print(f"บันทึกที่ {INDEX_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reocr", action="store_true")
    ap.add_argument("--model", default=EMBEDDING_MODEL)
    a = ap.parse_args()
    main(a.reocr, a.model)
