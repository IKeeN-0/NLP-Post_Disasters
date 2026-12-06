"""FastAPI server for Disaster Triage & Advisory Command Center."""

from contextlib import asynccontextmanager
import json
import logging
import os
import time
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.config import DEFAULT_TOP_K, MAX_TEXT_LENGTH, PROJECT_ROOT, WEB_DIR
from src.emergency_contacts import get_emergency_contacts_list
from src.rag import DisasterAdvisor

logger = logging.getLogger(__name__)

EXAMPLES: list[dict[str, str]] = [
    {
        "id": "ex-en-critical-eq",
        "title": "Earthquake Collapse & Trapped Victims",
        "lang": "EN",
        "expected_tier": "Critical",
        "text": (
            "A massive 7.2 magnitude earthquake just struck the city. Many buildings have "
            "collapsed and gas lines are ruptured. People are trapped inside!"
        ),
    },
    {
        "id": "ex-th-critical-eq",
        "title": "แผ่นดินไหวรุนแรง อาคารถล่ม",
        "lang": "TH",
        "expected_tier": "Critical",
        "text": (
            "เกิดเหตุแผ่นดินไหวรุนแรงขนาด 7.2 ในตัวเมือง อาคารหลายแห่งพังถล่มและท่อแก๊สรั่วไหล "
            "มีผู้คนติดอยู่ภายในอาคารจำนวนมาก ต้องการความช่วยเหลือด่วน!"
        ),
    },
    {
        "id": "ex-en-high-flood",
        "title": "Flash Flood Evacuation & Road Damage",
        "lang": "EN",
        "expected_tier": "High",
        "text": (
            "Flash flood warning in effect! Water levels are rising rapidly near the highway "
            "and residents in low-lying areas are being evacuated due to severe flood damage."
        ),
    },
    {
        "id": "ex-th-high-flood",
        "title": "น้ำท่วมฉับพลัน เร่งอพยพพื้นที่ลุ่มต่ำ",
        "lang": "TH",
        "expected_tier": "High",
        "text": (
            "แจ้งเตือนน้ำท่วมฉับพลัน! ระดับน้ำใกล้ทางหลวงเพิ่มสูงขึ้นอย่างรวดเร็ว "
            "เจ้าหน้าที่กำลังเร่งอพยพประชาชนในพื้นที่ลุ่มต่ำเนื่องจากความเสียหายรุนแรง"
        ),
    },
    {
        "id": "ex-en-medium-relief",
        "title": "Red Cross Relief Donations & Volunteers",
        "lang": "EN",
        "expected_tier": "Medium",
        "text": (
            "Red Cross is accepting donations of bottled water, blankets, and medical supplies "
            "at the community center. Volunteers are needed this weekend."
        ),
    },
    {
        "id": "ex-th-medium-relief",
        "title": "สภากาชาดเปิดรับบริจาคและอาสาสมัคร",
        "lang": "TH",
        "expected_tier": "Medium",
        "text": (
            "สภากาชาดเปิดรับบริจาคน้ำดื่ม ผ้าห่ม และเวชภัณฑ์ที่ศูนย์ชุมชน "
            "และต้องการอาสาสมัครช่วยแพ็คของในช่วงสุดสัปดาห์นี้"
        ),
    },
    {
        "id": "ex-en-low-clear",
        "title": "Weather Clearing & Parks Reopening",
        "lang": "EN",
        "expected_tier": "Low",
        "text": "The weather is clearing up after yesterday's rain. Local parks will reopen tomorrow morning.",
    },
    {
        "id": "ex-th-low-clear",
        "title": "สภาพอากาศแจ่มใส สวนสาธารณะเปิดปกติ",
        "lang": "TH",
        "expected_tier": "Low",
        "text": "วันนี้สภาพอากาศแจ่มใสขึ้นหลังฝนตกเมื่อวาน สวนสาธารณะในเขตเมืองจะกลับมาเปิดให้บริการตามปกติพรุ่งนี้เช้า",
    },
]

_advisor: DisasterAdvisor | None = None


def get_advisor() -> DisasterAdvisor:
    """Return the active DisasterAdvisor singleton, initializing lazily if needed."""
    global _advisor
    if _advisor is None:
        _advisor = DisasterAdvisor()
    return _advisor


@asynccontextmanager
async def lifespan(app: FastAPI):
    advisor = get_advisor()
    if os.getenv("DISABLE_FAISS_WARMUP", "0") != "1":
        advisor.warmup_async()
    yield


app = FastAPI(
    title="Disaster Triage & Advisory Command Center",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _strip_post_text(value):
    if isinstance(value, str):
        return value.strip()
    return value


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH, description="Disaster post text (TH or EN)")

    @field_validator("text", mode="before")
    @classmethod
    def strip_text(cls, value):
        return _strip_post_text(value)


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH, description="Disaster post text (TH or EN)")
    k: int = Field(DEFAULT_TOP_K, ge=1, le=10, description="Number of manual chunks to retrieve")

    @field_validator("text", mode="before")
    @classmethod
    def strip_text(cls, value):
        return _strip_post_text(value)


@app.get("/")
def serve_index():
    """Serve the single-page web UI."""
    index_path = WEB_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(str(index_path))


@app.get("/presentation")
def serve_presentation():
    """Serve the standalone presentation showcase page."""
    pres_path = PROJECT_ROOT / "PRESENTATION.html"
    if not pres_path.is_file():
        raise HTTPException(status_code=404, detail="PRESENTATION.html not found")
    return FileResponse(str(pres_path))


@app.get("/report")
def serve_report():
    """Serve the standalone evaluation report page."""
    report_path = PROJECT_ROOT / "EVALUATION_REPORT.html"
    if not report_path.is_file():
        raise HTTPException(status_code=404, detail="EVALUATION_REPORT.html not found")
    return FileResponse(str(report_path))


@app.get("/api/health")
def health():
    """Return live readiness of SVM, FAISS, and Gemini."""
    advisor = get_advisor()
    return {"status": "ok", **advisor.get_status()}


@app.get("/api/examples")
def examples():
    """Return curated bilingual example disaster posts across all 4 severity tiers."""
    return {"examples": EXAMPLES}


@app.post("/api/classify")
def classify(req: ClassifyRequest):
    """Run fast SVM severity classification without waiting for RAG/LLM."""
    t0 = time.perf_counter()
    advisor = get_advisor()
    pred = advisor.classifier.predict(req.text)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "severity": pred["severity"],
        "cleaned_text": pred["cleaned_text"],
        "decision_scores": pred["decision_scores"],
        "probabilities": pred["probabilities"],
        "matched_features": pred["matched_features"],
        "low_confidence": pred["low_confidence"],
        "emergency_contacts": get_emergency_contacts_list(pred["severity"]),
        "latency_ms": latency_ms,
    }


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    """Run full SVM + FAISS RAG + Gemini analysis."""
    advisor = get_advisor()
    return advisor.analyze(req.text, k=req.k)


@app.post("/api/analyze/stream")
def analyze_stream(req: AnalyzeRequest):
    """Stream SVM -> FAISS -> Gemini stage events as Server-Sent Events (SSE)."""
    advisor = get_advisor()

    def event_generator():
        try:
            for event in advisor.analyze_stream(req.text, k=req.k):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:
            logger.exception("Unhandled error during analyze_stream")
            yield f"data: {json.dumps({'stage': 'error', 'detail': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
