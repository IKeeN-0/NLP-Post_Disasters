"""Hybrid bilingual manual retriever: Dense FAISS + Pure-Python BM25 + RRF + Metadata Boost."""

from collections import Counter
import logging
import math
import os
from pathlib import Path
import re
from typing import Any

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+|[\u0E00-\u0E7F]+", re.IGNORECASE)

_QUERY_DISASTER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "flood": (
        "น้ำท่วม", "อุทกภัย", "น้ำป่า", "น้ำท่วมขัง", "ไฟดูด", "น้ำหลาก",
        "flood", "flooding", "floods", "flash flood", "electrocution",
    ),
    "earthquake": (
        "แผ่นดินไหว", "อาฟเตอร์ช็อก", "สั่นไหว", "หมอบ ป้อง เกาะ", "ตึกถล่ม",
        "earthquake", "earthquakes", "aftershock", "drop cover", "drop, cover",
        "seismic", "tremor",
    ),
    "fire": (
        "ไฟไหม้", "ไฟใหม้", "เพลิงไหม้", "ควัน", "ถังดับเพลิง", "หนีไฟ", "สำลักควัน",
        "fire", "wildfire", "smoke", "extinguisher", "blaze", "burn",
    ),
}


def infer_doc_disaster_type(source: str) -> str:
    """Infer specialized disaster_type ('flood', 'earthquake', 'fire', or 'general') from filename."""
    name = Path(str(source or "")).name.lower()
    if "อุทกภัย" in name or "flood" in name:
        return "flood"
    if "แผ่นดินไหว" in name or "earthquake" in name:
        return "earthquake"
    if "ไฟไหม้" in name or "fire" in name:
        return "fire"
    return "general"


def detect_disaster_type(query: str) -> str | None:
    """Detect primary disaster type from bilingual EN/TH query keywords."""
    if not query:
        return None
    q_lower = query.lower()
    scores: dict[str, int] = {}
    for dtype, keywords in _QUERY_DISASTER_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in q_lower)
        if hits > 0:
            scores[dtype] = hits
    if not scores:
        return None
    return max(scores.items(), key=lambda item: item[1])[0]


def _tokenize_bilingual(text: str) -> list[str]:
    """Tokenize EN words + Thai character 3-5 grams for dependency-free bilingual BM25."""
    lowered = (text or "").lower()
    tokens: list[str] = []
    for seg in _WORD_RE.findall(lowered):
        tokens.append(seg)
        if any("\u0E00" <= ch <= "\u0E7F" for ch in seg) and len(seg) >= 3:
            for n in (3, 4, 5):
                if len(seg) >= n:
                    for i in range(len(seg) - n + 1):
                        tokens.append(seg[i : i + n])
    return tokens


class _BM25Index:
    """Lightweight pure-Python BM25Okapi index over docstore chunks."""

    def __init__(self, docs: list[Any], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for doc in docs:
            toks = _tokenize_bilingual(getattr(doc, "page_content", "") or "")
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf.keys():
                df[term] += 1

        n_docs = len(docs)
        self.avg_len = (sum(self.doc_lens) / n_docs) if n_docs > 0 else 1.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, k: int = 20) -> list[Any]:
        if not self.docs:
            return []
        q_tokens = _tokenize_bilingual(query)
        if not q_tokens:
            return []

        unique_q = set(q_tokens)
        scored: list[tuple[float, int]] = []
        for idx, (tf, dlen) in enumerate(zip(self.doc_tfs, self.doc_lens)):
            score = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (dlen / max(self.avg_len, 1.0)))
            for term in unique_q:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * (freq * (self.k1 + 1.0)) / (freq + norm)
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [self.docs[idx] for _, idx in scored[:k]]


class HybridManualRetriever:
    """Combine Dense FAISS + BM25 via RRF, Disaster-Type Metadata Boost, and optional Cross-Encoder."""

    def __init__(
        self,
        vector_db: Any,
        enable_reranker: bool | None = None,
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
        metadata_boost: float = 1.6,
        rrf_k: int = 60,
    ) -> None:
        self.vector_db = vector_db
        if enable_reranker is None:
            enable_reranker = os.getenv("ENABLE_RERANKER", "0") == "1"
        self.enable_reranker = bool(enable_reranker)
        self.reranker_model = reranker_model
        self.metadata_boost = metadata_boost
        self.rrf_k = rrf_k
        self._reranker = None

        docstore_dict = getattr(getattr(vector_db, "docstore", None), "_dict", None)
        self._docs: list[Any] = list(docstore_dict.values()) if isinstance(docstore_dict, dict) else []
        self._bm25 = _BM25Index(self._docs)

    def _get_doc_key(self, doc: Any) -> str:
        meta = getattr(doc, "metadata", {}) or {}
        src = str(meta.get("source", ""))
        page = str(meta.get("page", ""))
        content = getattr(doc, "page_content", "") or ""
        return f"{src}::{page}::{content[:120]}"

    def _get_doc_disaster_type(self, doc: Any) -> str:
        meta = getattr(doc, "metadata", {}) or {}
        dtype = meta.get("disaster_type")
        if isinstance(dtype, str) and dtype:
            return dtype
        return infer_doc_disaster_type(str(meta.get("source", "")))

    def _maybe_rerank(self, query: str, candidates: list[Any], k: int) -> list[Any]:
        if not self.enable_reranker or len(candidates) <= 1:
            return candidates[:k]
        try:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(self.reranker_model)
            pairs = [(query, getattr(doc, "page_content", "") or "") for doc in candidates]
            scores = self._reranker.predict(pairs)
            ranked = sorted(zip(scores, candidates), key=lambda item: float(item[0]), reverse=True)
            return [doc for _, doc in ranked[:k]]
        except Exception as exc:
            logger.warning("Cross-encoder reranker unavailable (%s); using RRF ranking.", exc)
            return candidates[:k]

    def retrieve(self, query: str, k: int = 3) -> list[Any]:
        """Retrieve top-k manual chunks using Dense FAISS + BM25 RRF + Metadata Boost."""
        k_dense = max(20, k * 6)
        k_bm25 = max(20, k * 6)

        dense_docs = self.vector_db.similarity_search(query, k=k_dense)
        if not self._docs:
            return dense_docs[:k]

        bm25_docs = self._bm25.search(query, k=k_bm25)

        rrf_scores: dict[str, float] = {}
        doc_by_key: dict[str, Any] = {}

        for rank, doc in enumerate(dense_docs, start=1):
            key = self._get_doc_key(doc)
            doc_by_key[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, doc in enumerate(bm25_docs, start=1):
            key = self._get_doc_key(doc)
            doc_by_key.setdefault(key, doc)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank)

        target_dtype = detect_disaster_type(query)
        if target_dtype is not None:
            for key, doc in doc_by_key.items():
                if self._get_doc_disaster_type(doc) == target_dtype:
                    rrf_scores[key] *= self.metadata_boost

        sorted_keys = sorted(rrf_scores.keys(), key=lambda key: rrf_scores[key], reverse=True)
        top_candidates = [doc_by_key[key] for key in sorted_keys[: max(k * 3, 10)]]
        return self._maybe_rerank(query, top_candidates, k)
