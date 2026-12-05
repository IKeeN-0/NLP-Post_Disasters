"""Standalone 20-case Weird Thai Edge-Case benchmark (SVM-only vs Hybrid Gemini)."""

import argparse
import json
import logging
from pathlib import Path

from src.config import PROJECT_ROOT, configure_logging

logger = logging.getLogger(__name__)

WEIRD_THAI_EDGE_CASES: list[tuple[int, str, list[str], str]] = [
    (1, "OOD", ["Critical"], "อุกกาบาตตกที่หอไอ่พี"),
    (2, "OOD", ["Critical"], "เขื่อนแตกแล้ว น้ำกำลังทะลักเข้าหมู่บ้าน หนีขึ้นดอยด่วน"),
    (3, "OOD", ["Critical"], "สารเคมีรั่วไหลในนิคมอุตสาหกรรม มีกลิ่นฉุนแสบตา คนเริ่มหมดสติ"),
    (4, "OOD", ["Critical"], "แผ่นดินยุบเป็นหลุมยักษ์กลางถนน รถตกลงไป 2 คัน"),
    (5, "Typo/Colloq", ["Critical"], "ไฟใหม้ตึกข้างๆ ควันดำท่วมเลย ช้วยด้วยยย"),
    (6, "Colloquial", ["Critical"], "น้ำท่วมมิดหลังคาแล้ว ช่วยที อยู่บนหลังคา 4 คน มีเด็กเล็ก"),
    (7, "Short", ["Critical"], "ตึกถล่ม!! คนติดอยู่ข้างใน"),
    (8, "Mild/Uncert", ["Medium", "High"], "แผ่นดินไหวมั้ยเมื่อกี้ โคมไฟแกว่งแรงมาก"),
    (9, "Implicit", ["Critical"], "แม่หายใจไม่ออก ควันเต็มห้อง ออกประตูไม่ได้"),
    (10, "Implicit", ["Critical", "High"], "น้ำเข้ามาในบ้านถึงเอวแล้ว ไฟดับหมด โทรหาใครไม่ติดเลย"),
    (11, "Implicit", ["Critical"], "ติดอยู่ในลิฟต์ตึกชั้น 12 หลังตึกสั่น อากาศเริ่มไม่พอ"),
    (12, "Negation", ["Low"], "ไม่มีผู้บาดเจ็บหรือเสียชีวิตจากเหตุแผ่นดินไหวครั้งนี้ ทุกคนปลอดภัยดี"),
    (13, "FakeNews", ["Low"], "ข่าวปลอมนะครับ ไม่ได้มีน้ำท่วมหรือเขื่อนแตกแต่อย่างใด"),
    (14, "Drill", ["Low"], "ซ้อมหนีไฟประจำปีที่ตึกคณะ ไม่ใช่ไฟไหม้จริงครับ"),
    (15, "Metaphor", ["Low"], "ไฟไหม้ในใจเธอ"),
    (16, "Metaphor", ["Low"], "สอบไฟนอลพังพินาศเหมือนโดนระเบิดลง"),
    (17, "Metaphor", ["Low"], "งานท่วมหัวเอาตัวไม่รอดแล้ว ช่วยด้วย"),
    (18, "Metaphor", ["Low"], "ฝนตกหนักมาก รถติดเหมือนโลกจะแตก"),
    (19, "Relief", ["Medium"], "เปิดรับบริจาคข้าวกล่อง น้ำดื่ม และเสื้อชูชีพ ส่งไปช่วยผู้ประสบภัยน้ำท่วมเชียงรายครับ"),
    (20, "Volunteer", ["Medium"], "ต้องการอาสาสมัครช่วยแพ็คถุงยังชีพที่ศาลาประชาคมพรุ่งนี้ 9 โมงเช้า"),
]


def run_edge_case_eval(use_hybrid: bool = False, output_path: Path | None = None) -> dict:
    """Evaluate SVM-only or Hybrid (SVM + Gemini) on the 20 Weird Thai Edge Cases."""
    from src.classifier import DisasterSeverityClassifier

    classifier = DisasterSeverityClassifier()
    advisor = None
    if use_hybrid:
        from src.rag import DisasterAdvisor
        advisor = DisasterAdvisor(classifier=classifier)

    rows = []
    svm_hits = 0
    hybrid_hits = 0

    for idx, category, expected, text in WEIRD_THAI_EDGE_CASES:
        pred = classifier.predict(text)
        svm_sev = pred["severity"]
        svm_ok = svm_sev in expected
        svm_hits += int(svm_ok)

        entry = {
            "id": idx,
            "category": category,
            "expected": expected,
            "text": text,
            "svm_severity": svm_sev,
            "svm_correct": svm_ok,
            "low_confidence": pred["low_confidence"],
            "matched_features": pred["matched_features"],
        }

        if advisor is not None:
            res = advisor.analyze(text, k=3)
            hyb_sev = res["severity"]
            hyb_ok = hyb_sev in expected
            hybrid_hits += int(hyb_ok)
            entry.update({
                "hybrid_severity": hyb_sev,
                "hybrid_correct": hyb_ok,
                "severity_overridden": res["severity_overridden"],
                "override_reason": res["override_reason"],
                "gemini_ok": res["gemini_ok"],
            })

        rows.append(entry)

    summary = {
        "total": len(WEIRD_THAI_EDGE_CASES),
        "svm_hits": svm_hits,
        "svm_accuracy": round(svm_hits / len(WEIRD_THAI_EDGE_CASES), 4),
        "hybrid_enabled": use_hybrid,
        "hybrid_hits": hybrid_hits if use_hybrid else None,
        "hybrid_accuracy": round(hybrid_hits / len(WEIRD_THAI_EDGE_CASES), 4) if use_hybrid else None,
        "cases": rows,
    }

    target = output_path or (PROJECT_ROOT / "experiments" / "edge_case_results.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "Edge-case eval complete: SVM=%d/%d (%.1f%%)%s -> %s",
        svm_hits,
        summary["total"],
        summary["svm_accuracy"] * 100,
        f" | Hybrid={hybrid_hits}/{summary['total']} ({summary['hybrid_accuracy'] * 100:.1f}%)" if use_hybrid else "",
        target,
    )
    return summary


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Run 20-case Weird Thai Edge-Case evaluation.")
    parser.add_argument("--hybrid", action="store_true", help="Also evaluate Hybrid Gemini Semantic Verifier")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "edge_case_results.json",
    )
    args = parser.parse_args()
    run_edge_case_eval(use_hybrid=args.hybrid, output_path=args.output)


if __name__ == "__main__":
    main()
