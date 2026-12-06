"""ฐานข้อมูลคู่มือรับมือภัยพิบัติ (FAISS) — สร้าง / โหลด / ค้นหา

ไม่ใช้ LangChain และไม่ใช้ pickle: เก็บ index เป็น index.faiss + chunks.json
จึงไม่ต้องเปิด allow_dangerous_deserialization
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    INDEX_DIR,
    MANUALS_DIR,
    MIN_RETRIEVAL_SCORE,
    MIN_SCORE_NO_TYPE,
    OCR_CACHE_DIR,
    RETRIEVE_K,
    get_api_key,
)

# ---------------------------------------------------------------------------
# ประเภทภัย — ใช้ติด metadata ให้แต่ละท่อน และตรวจจากข้อความแจ้งเหตุ
# ---------------------------------------------------------------------------
DISASTER_KEYWORDS: dict[str, list[str]] = {
    "flood": ["น้ำท่วม", "อุทกภัย", "น้ำป่า", "น้ำหลาก", "ระดับน้ำ", "flood", "flooding", "inundat"],
    "earthquake": ["แผ่นดินไหว", "อาฟเตอร์ช็อก", "earthquake", "quake", "tremor", "aftershock", "magnitude"],
    "fire": ["ไฟไหม้", "อัคคีภัย", "เพลิงไหม้", "ไฟป่า", "ควันไฟ", "fire", "wildfire", "blaze", "smoke"],
    "storm": ["พายุ", "วาตภัย", "ลมแรง", "hurricane", "typhoon", "cyclone", "storm", "tornado"],
    "landslide": ["ดินถล่ม", "ดินโคลนถล่ม", "โคลนถล่ม", "landslide", "mudslide"],
    "tsunami": ["สึนามิ", "คลื่นยักษ์", "tsunami"],
    "explosion": ["ระเบิด", "แก๊สรั่ว", "ก๊าซรั่ว", "สารเคมี", "explosion", "explode", "gas leak", "chemical", "bomb"],
}
# คู่มือที่เฉพาะเจาะจงประเภทภัย (ดูจากชื่อไฟล์)
FILE_DISASTER_TYPE = {
    "อุทกภัย": "flood",
    "แผ่นดินไหว": "earthquake",
    "ไฟไหม้": "fire",
}


def detect_disaster_types(text: str, min_hits: int = 1) -> list[str]:
    from .preprocess import normalize_text

    t = normalize_text(text).lower()
    counts = {k: sum(t.count(w) for w in words) for k, words in DISASTER_KEYWORDS.items()}
    return [k for k, c in sorted(counts.items(), key=lambda x: -x[1]) if c >= min_hits]


# ---------------------------------------------------------------------------
# ซ่อมข้อความภาษาไทยจาก PDF
# ---------------------------------------------------------------------------
THAI_PUA_MAP = {
    "\uf700": "\u0e10", "\uf701": "\u0e34", "\uf702": "\u0e35", "\uf703": "\u0e36", "\uf704": "\u0e37",
    "\uf705": "\u0e48", "\uf706": "\u0e49", "\uf707": "\u0e4a", "\uf708": "\u0e4b", "\uf709": "\u0e4c",
    "\uf70a": "\u0e48", "\uf70b": "\u0e49", "\uf70c": "\u0e4a", "\uf70d": "\u0e4b", "\uf70e": "\u0e4c",
    "\uf70f": "\u0e0d", "\uf710": "\u0e31", "\uf711": "\u0e4d", "\uf712": "\u0e47", "\uf713": "\u0e48",
    "\uf714": "\u0e49", "\uf715": "\u0e4a", "\uf716": "\u0e4b", "\uf717": "\u0e4c", "\uf718": "\u0e38",
    "\uf719": "\u0e39", "\uf71a": "\u0e3a",
}


def _fix_misencoded_sara_aa(text: str) -> str:
    """บางหน้าในคู่มือ ฟอนต์เข้ารหัส "า" เป็น "ำ" (เช่น ลำดเชิงเขำ -> ลาดเชิงเขา)

    สัญญาณที่ใช้ตรวจ (ตรวจกับคู่มือทั้ง 4 เล่มแล้ว มีผลเฉพาะ "คู่มือรับมือทั้งหมด" 8 หน้า):
    - หน้าที่มี "\\ufffd" คือฟอนต์ที่เข้ารหัส "ำ" ที่ถูกต้องเป็น "\\ufffd" + "า"/"ำ"
      ดังนั้น "ำ" ที่ปรากฏเดี่ยวๆ ในหน้านั้นคือ "า" ที่เข้ารหัสผิด
    - หรือ "ำ" มีสัดส่วนเกิน 25% ของ "า"+"ำ" (ภาษาไทยปกติไม่ถึง 15%)
    """
    am, aa = text.count("ำ"), text.count("า")
    if am and ("�" in text or (am > 3 and am / (am + aa) > 0.25)):
        return text.replace("ำ", "า")
    return text


def fix_thai_pdf_text(text: str) -> str:
    if not text:
        return ""
    text = _fix_misencoded_sara_aa(text)
    for pua, std in THAI_PUA_MAP.items():
        text = text.replace(pua, std)
    text = unicodedata.normalize("NFKC", text)
    # สระอำที่ฟอนต์ PDF แตกเป็นอักขระพิเศษ (น้า -> น้ำ, คาแนะนา -> คำแนะนำ)
    text = re.sub("\ufffd([\u0e48-\u0e4b])\u0e32", "\\1\u0e33", text)
    text = re.sub("([\u0e48-\u0e4b])\ufffd\u0e32", "\\1\u0e33", text)
    text = text.replace("\ufffd\u0e32", "\u0e33")
    text = re.sub("\u0e4d([\u0e48-\u0e4b])\u0e32", "\\1\u0e33", text)
    text = re.sub("([\u0e48-\u0e4b])\u0e4d\u0e32", "\\1\u0e33", text)
    text = text.replace("\u0e4d\u0e32", "\u0e33").replace("\u0e33\u0e32", "\u0e33")
    text = text.replace("\ufffd", "")  # อักขระเสียที่ซ่อมไม่ได้
    text = re.sub(r"[\uf700-\uf8ff]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def is_readable_text(text: str, min_chars: int = 40) -> bool:
    if not text or len(text.strip()) < min_chars:
        return False
    thai = len(re.findall(r"[\u0e00-\u0e7f]", text))
    en_words = len(re.findall(r"\b[a-zA-Z]{4,}\b", text))
    return thai >= 25 or en_words >= 15


def is_useful_chunk(text: str) -> bool:
    """ตัดท่อนที่เป็นตัวเลขจากตาราง/กราฟ หรือมีเนื้อหาน้อยเกินไป"""
    stripped = re.sub(r"\s", "", text)
    if len(stripped) < 80:
        return False
    digits = sum(ch.isdigit() for ch in stripped)
    thai = len(re.findall(r"[\u0e00-\u0e7f]", stripped))
    if digits / len(stripped) > 0.25:
        return False
    if re.search(r"\.{8,}", text):  # สารบัญ (จุดนำ "......")
        return False
    if len(re.findall(r"(?:นางสาว|นาง|นาย|ดร\.)\s?[฀-๿]+\s+[฀-๿]+", text)) >= 3:
        return False  # รายชื่อคณะผู้จัดทำ
    if len(re.findall(r"(?:พ\.ศ\.|ปี)?\s?25[4-7]\d\s?[\.)]", text)) >= 2:
        return False  # บรรณานุกรม/เอกสารอ้างอิง
    # ตัวอักษรแยกทีละตัว เช่น "1 น า ท ี 2 น า ท ี" (ข้อความจากกราฟิก) เกิน 20% ของคำทั้งหมด
    words = text.split()
    single = sum(1 for w in words if len(w) == 1 and (w.isalnum() or "฀" <= w <= "๿"))
    if single >= 8 and single > 0.2 * len(words):
        return False
    return thai / len(stripped) > 0.4 or len(re.findall(r"\b[a-zA-Z]{3,}\b", text)) >= 15


def _remove_repeated_lines(pages: list[str]) -> list[str]:
    """ลบหัว/ท้ายกระดาษที่ซ้ำแทบทุกหน้า (เช่น ชื่อคู่มือ, เลขหน้า)"""
    if len(pages) < 5:
        return pages
    line_counts = Counter(
        line.strip() for p in pages for line in set(p.splitlines()) if line.strip()
    )
    repeated = {line for line, c in line_counts.items() if c >= max(3, 0.3 * len(pages))}
    out = []
    for p in pages:
        lines = [
            ln for ln in p.splitlines()
            if ln.strip() not in repeated and not re.fullmatch(r"\s*\d{1,3}\s*", ln)
        ]
        out.append("\n".join(lines))
    return out


# ---------------------------------------------------------------------------
# โหลดคู่มือ
# ---------------------------------------------------------------------------
@dataclass
class Page:
    text: str
    source: str
    page: int | None
    extraction: str


def _ocr_with_gemini(pdf_path: Path) -> str | None:
    """OCR PDF ภาพสแกนด้วย Gemini แบบ "ถอดตามต้นฉบับ" (ไม่สรุป) แล้วเก็บไว้ใน ocr_cache"""
    api_key = get_api_key()
    if not api_key:
        return None
    from google import genai
    from google.genai import types

    from .config import GEMINI_MODEL

    client = genai.Client(api_key=api_key)
    prompt = (
        "ถอดข้อความทั้งหมดในเอกสาร PDF นี้ออกมาตามต้นฉบับทุกตัวอักษร เรียงตามลำดับหน้า "
        "ห้ามสรุป ห้ามเรียบเรียงใหม่ ห้ามเพิ่มคำนำหรือคำอธิบายของคุณเอง "
        "คั่นแต่ละหน้าด้วยบรรทัด '=== หน้า N ===' "
        "ถ้ามีตาราง ให้เขียนเป็นข้อความแบบรายการ"
    )
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[types.Part.from_bytes(data=pdf_path.read_bytes(), mime_type="application/pdf"), prompt],
    )
    return (resp.text or "").strip() or None


def load_manual_pages(manuals_dir: Path = MANUALS_DIR, reocr: bool = False, log=print) -> list[Page]:
    from pypdf import PdfReader

    pages: list[Page] = []
    OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for pdf in sorted(Path(manuals_dir).glob("*.pdf")):
        reader = PdfReader(str(pdf))
        raw = [fix_thai_pdf_text(p.extract_text() or "") for p in reader.pages]
        readable = [(i, t) for i, t in enumerate(raw) if is_readable_text(t)]

        if readable and len(readable) >= 0.3 * len(raw):
            cleaned = _remove_repeated_lines([t for _, t in readable])
            for (i, _), t in zip(readable, cleaned):
                pages.append(Page(t, pdf.name, i + 1, "pdf_text"))
            log(f"  {pdf.name}: อ่านข้อความได้ {len(readable)}/{len(raw)} หน้า")
            continue

        # PDF ภาพสแกน -> ใช้ OCR (cache ก่อน, ไม่มีค่อยเรียก Gemini)
        cache = OCR_CACHE_DIR / f"{pdf.stem}.txt"
        text = None
        if cache.exists() and not reocr:
            text = cache.read_text(encoding="utf-8")
            log(f"  {pdf.name}: เป็นภาพสแกน -> ใช้ข้อความ OCR จาก {cache.relative_to(manuals_dir.parent)}")
        else:
            log(f"  {pdf.name}: เป็นภาพสแกน -> กำลัง OCR ด้วย Gemini...")
            text = _ocr_with_gemini(pdf)
            if text:
                cache.write_text(text + "\n", encoding="utf-8")
        if text:
            pages.append(Page(text, pdf.name, None, "ocr"))
        else:
            log(f"  ⚠️ {pdf.name}: อ่านไม่ได้และไม่มี OCR cache / API key — ข้ามไฟล์นี้")
    return pages


# ---------------------------------------------------------------------------
# Chunk + embed + index
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    id: int
    text: str
    source: str
    page: int | None
    disaster_types: list[str]


def _file_type(source: str) -> str | None:
    for key, dtype in FILE_DISASTER_TYPE.items():
        if key in source:
            return dtype
    return None


def _page_types(pages: list[Page], inherit_pages: int = 2) -> list[list[str]]:
    """ประเภทภัยระดับหน้า — หัวข้อในคู่มือรวมมักยาวหลายหน้า หน้าที่ไม่พบคำบ่งชี้
    จึงรับประเภทจากหน้าก่อนหน้า (ไม่เกิน `inherit_pages` หน้า)"""
    out, section, prev_src, age = [], [], None, 0
    for p in pages:
        if p.source != prev_src:
            section, prev_src, age = [], p.source, 0
        found = detect_disaster_types(p.text, min_hits=2)
        # รวมประเภทของหัวข้อก่อนหน้าไว้ด้วย (เช่น หน้าแผ่นดินไหวที่พูดถึงแก๊สรั่ว ยังเป็นหัวข้อแผ่นดินไหว)
        types = found + [t for t in section if t not in found and age < inherit_pages]
        out.append(types)
        if found and found[0] not in section:
            section, age = found[:1], 0
        else:
            age += 1
    return out


def _types_for(source: str, text: str, page_types: list[str]) -> list[str]:
    ftype = _file_type(source)
    if ftype:
        return [ftype]
    types = list(page_types)
    for t in detect_disaster_types(text, min_hits=1):
        if t not in types:
            types.append(t)
    return types or ["general"]


def chunk_pages(pages: list[Page]) -> list[Chunk]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", " ", ""]
    )
    chunks, seen = [], set()
    for p, ptypes in zip(pages, _page_types(pages)):
        for piece in splitter.split_text(p.text):
            piece = piece.strip()
            key = re.sub(r"\s", "", piece)
            if key in seen or not is_useful_chunk(piece):
                continue
            seen.add(key)
            chunks.append(Chunk(len(chunks), piece, p.source, p.page, _types_for(p.source, piece, ptypes)))
    return chunks


class Embedder:
    """sentence-transformers + จัดการ prefix ของโมเดลตระกูล E5 ("query: " / "passage: ")"""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.is_e5 = "e5" in model_name.lower()

    def _encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
            dtype="float32",
        )

    def passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" if self.is_e5 else t for t in texts])

    def query(self, text: str) -> np.ndarray:
        return self._encode([f"query: {text}" if self.is_e5 else text])


def build_index(chunks: list[Chunk], embedder: Embedder, index_dir: Path = INDEX_DIR) -> None:
    import faiss

    vecs = embedder.passages([c.text for c in chunks])
    index = faiss.IndexFlatIP(vecs.shape[1])  # เวกเตอร์ normalize แล้ว -> inner product = cosine
    index.add(vecs)
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    for old in ("index.pkl",):  # ไฟล์รูปแบบ LangChain เดิม
        (index_dir / old).unlink(missing_ok=True)
    faiss.write_index(index, str(index_dir / "index.faiss"))
    (index_dir / "chunks.json").write_text(
        json.dumps(
            {"embedding_model": embedder.model_name, "chunks": [c.__dict__ for c in chunks]},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )


@dataclass
class Retrieved:
    chunk: Chunk
    score: float


class ManualRetriever:
    def __init__(self, index_dir: Path = INDEX_DIR, embedder: Embedder | None = None):
        import faiss

        index_dir = Path(index_dir)
        meta_path = index_dir / "chunks.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"ไม่พบฐานข้อมูลคู่มือ {meta_path} — รัน `python -m scripts.build_index` ก่อน"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.chunks = [Chunk(**c) for c in meta["chunks"]]
        self.index = faiss.read_index(str(index_dir / "index.faiss"))
        self.embedder = embedder or Embedder(meta["embedding_model"])
        if self.embedder.model_name != meta["embedding_model"]:
            raise ValueError("embedding model ไม่ตรงกับที่ใช้สร้าง index")

    def search(
        self,
        query: str,
        k: int = RETRIEVE_K,
        min_score: float = MIN_RETRIEVAL_SCORE,
        disaster_types: list[str] | None = None,
    ) -> list[Retrieved]:
        """ค้นหาท่อนคู่มือ — ถ้ารู้ประเภทภัย จะเลือกเฉพาะท่อนของภัยนั้น (หรือท่อนทั่วไป) ก่อน"""
        if disaster_types is None:
            disaster_types = detect_disaster_types(query)
        # ถ้าไม่พบประเภทภัยในข้อความ (เช่น โพสต์ทั่วไป/บริจาค) ใช้เกณฑ์คะแนนที่เข้มขึ้น
        # เพราะคะแนน cosine ของ E5 กระจุกตัว (0.75-0.88) ข้อความไม่เกี่ยวข้องก็ได้คะแนนสูงพอสมควร
        if not disaster_types:
            min_score = max(min_score, MIN_SCORE_NO_TYPE)
        q = self.embedder.query(query)
        scores, ids = self.index.search(q, min(len(self.chunks), 50))
        hits = [Retrieved(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0 and s >= min_score]
        if disaster_types:
            wanted = set(disaster_types)
            matched = [h for h in hits if wanted & set(h.chunk.disaster_types)]
            general = [h for h in hits if "general" in h.chunk.disaster_types]
            hits = matched + general if matched else hits
        return hits[:k]
