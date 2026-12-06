"""Quantitative RAG retrieval evaluation (Hit@3 and MRR) against disaster manuals."""

import argparse
import json
import logging
from pathlib import Path

from src.config import (
    DEFAULT_EMBEDDING_MODEL,
    FAISS_INDEX_DIR,
    PROJECT_ROOT,
    configure_logging,
    load_huggingface_embeddings,
)
from src.hybrid_retriever import HybridManualRetriever

logger = logging.getLogger(__name__)

# 12 ground-truth bilingual disaster queries mapped to expected manual PDF filename substrings
RAG_EVAL_QUERIES: list[tuple[str, str, str]] = [
    ("q01", "น้ำท่วมฉับพลันต้องเตรียมตัวและอพยพอย่างไร", "อุทกภัย"),
    ("q02", "How to prepare an emergency kit for severe flooding", "อุทกภัย"),
    ("q03", "เกิดแผ่นดินไหวในอาคารควรทำอย่างไร หมอบ ป้อง เกาะ", "แผ่นดินไหว"),
    ("q04", "Earthquake safety drop cover and hold on inside building", "แผ่นดินไหว"),
    ("q05", "ไฟไหม้ในอาคารมีควันมากต้องหนีไฟอย่างไร", "ไฟไหม้"),
    ("q06", "Fire escape safety when trapped in smoke-filled room", "ไฟไหม้"),
    ("q07", "ไฟฟ้าดับและน้ำท่วมขังควรระวังอันตรายจากไฟดูดอย่างไร", "อุทกภัย"),
    ("q08", "หลังแผ่นดินไหวควรระวังอาฟเตอร์ช็อกและแก๊สรั่วอย่างไร", "แผ่นดินไหว"),
    ("q09", "การใช้ถังดับเพลิงเบื้องต้นเมื่อเกิดเหตุเพลิงไหม้", "ไฟไหม้"),
    ("q10", "การปฐมพยาบาลและการเตรียมรับมือภัยพิบัติทั่วไป", "คู่มือรับมือทั้งหมด"),
    ("q11", "Emergency contact numbers and disaster preparedness checklist", "คู่มือรับมือทั้งหมด"),
    ("q12", "การเอาตัวรอดเมื่อติดอยู่ในลิฟต์หรืออาคารหลังแผ่นดินไหว", "แผ่นดินไหว"),
]


def evaluate_rag_retrieval(
    index_dir: Path = FAISS_INDEX_DIR,
    k: int = 3,
    output_path: Path | None = None,
) -> dict:
    """Compute Hit@k and MRR on RAG_EVAL_QUERIES against the local FAISS index."""
    if not index_dir.is_dir():
        raise FileNotFoundError(f"FAISS index directory not found: {index_dir}")

    from langchain_community.vectorstores import FAISS

    embeddings = load_huggingface_embeddings(DEFAULT_EMBEDDING_MODEL)
    vector_db = FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    retriever = HybridManualRetriever(vector_db)

    hits = 0
    rr_sum = 0.0
    details = []

    for qid, query, expected_sub in RAG_EVAL_QUERIES:
        docs = retriever.retrieve(query, k=k)
        sources = [Path(str((d.metadata or {}).get("source", ""))).name for d in docs]
        rank = next((idx + 1 for idx, src in enumerate(sources) if expected_sub in src), None)
        hit = rank is not None
        rr = (1.0 / rank) if rank is not None else 0.0
        hits += int(hit)
        rr_sum += rr
        details.append({
            "id": qid,
            "query": query,
            "expected_source_contains": expected_sub,
            "retrieved_sources": sources,
            "hit_rank": rank,
            "reciprocal_rank": round(rr, 4),
        })

    n = len(RAG_EVAL_QUERIES)
    summary = {
        "k": k,
        "num_queries": n,
        "hit_at_k": round(hits / n, 4),
        "mrr": round(rr_sum / n, 4),
        "details": details,
    }

    target = output_path or (PROJECT_ROOT / "experiments" / "rag_eval_results.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("RAG Eval (k=%d): Hit@%d=%.4f, MRR=%.4f -> %s", k, k, summary["hit_at_k"], summary["mrr"], target)
    return summary


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Evaluate FAISS RAG retrieval (Hit@k and MRR).")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--index-dir", type=Path, default=FAISS_INDEX_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "rag_eval_results.json",
    )
    args = parser.parse_args()
    evaluate_rag_retrieval(index_dir=args.index_dir, k=args.k, output_path=args.output)


if __name__ == "__main__":
    main()
