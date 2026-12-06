import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.hybrid_retriever import (
    HybridManualRetriever,
    detect_disaster_type,
    infer_doc_disaster_type,
)


def _doc(content: str, source: str, page: int = 1, disaster_type: str | None = None):
    meta = {"source": source, "page": page}
    if disaster_type is not None:
        meta["disaster_type"] = disaster_type
    return SimpleNamespace(page_content=content, metadata=meta)


class TestHybridRetriever(unittest.TestCase):
    def test_infer_doc_disaster_type(self):
        self.assertEqual(infer_doc_disaster_type("manuals/คู่มือเตรียมพร้อมรองรับสถานการณ์อุทกภัย.pdf"), "flood")
        self.assertEqual(infer_doc_disaster_type("manuals/คู่มือเอาตัวรอดแผ่นดินไหว.pdf"), "earthquake")
        self.assertEqual(infer_doc_disaster_type("manuals/คู่มือเอาตัวรอดไฟไหม้.pdf"), "fire")
        self.assertEqual(infer_doc_disaster_type("manuals/คู่มือรับมือทั้งหมด.pdf"), "general")

    def test_detect_disaster_type_bilingual(self):
        self.assertEqual(detect_disaster_type("น้ำท่วมสูงและระวังไฟดูด"), "flood")
        self.assertEqual(detect_disaster_type("Flash flood evacuation route"), "flood")
        self.assertEqual(detect_disaster_type("แผ่นดินไหว อาฟเตอร์ช็อก หมอบ ป้อง เกาะ"), "earthquake")
        self.assertEqual(detect_disaster_type("How to use fire extinguisher for smoke"), "fire")
        self.assertIsNone(detect_disaster_type("สภาพอากาศแจ่มใส"))

    def test_bm25_dense_rrf_and_metadata_boost(self):
        general_doc = _doc(
            "คำแนะนำทั่วไปเมื่อเกิดเหตุฉุกเฉินและน้ำท่วม",
            "manuals/คู่มือรับมือทั้งหมด.pdf",
            page=10,
            disaster_type="general",
        )
        flood_doc = _doc(
            "แนวทางรับมือน้ำท่วมและป้องกันไฟดูดในบ้านเรือน",
            "manuals/คู่มือเตรียมพร้อมรองรับสถานการณ์อุทกภัย.pdf",
            page=5,
            disaster_type="flood",
        )
        fire_doc = _doc(
            "วิธีใช้ถังดับเพลิงและหนีควันไฟไหม้",
            "manuals/คู่มือเอาตัวรอดไฟไหม้.pdf",
            page=2,
            disaster_type="fire",
        )

        # Dense FAISS puts general_doc at rank 1 and flood_doc at rank 2
        mock_vs = MagicMock()
        mock_vs.docstore = SimpleNamespace(_dict={"0": general_doc, "1": flood_doc, "2": fire_doc})
        mock_vs.similarity_search.return_value = [general_doc, flood_doc, fire_doc]

        retriever = HybridManualRetriever(mock_vs, enable_reranker=False, metadata_boost=1.6)
        results = retriever.retrieve("น้ำท่วม ไฟดูด ควรทำอย่างไร", k=2)

        self.assertEqual(len(results), 2)
        # Specialized flood manual must outrank general manual due to BM25 + 1.6x metadata boost
        self.assertEqual(results[0].metadata["disaster_type"], "flood")


if __name__ == "__main__":
    unittest.main()
