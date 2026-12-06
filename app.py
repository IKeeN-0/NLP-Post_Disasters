"""หน้าเว็บ Gradio: ประเมินความรุนแรงโพสต์ภัยพิบัติ + แนะนำแนวทางรับมือ

    python app.py            # เปิดที่ http://127.0.0.1:7860
    python app.py --share    # สร้างลิงก์สาธารณะชั่วคราว (ใช้โควต้า Gemini ของคุณ — เปิดเฉพาะตอน demo)
"""
from __future__ import annotations

import argparse
import html

import gradio as gr

from src.config import MAX_INPUT_CHARS, RATE_LIMIT_PER_MIN, SEVERITY_TH
from src.guardrails import RateLimiter
from src.pipeline import DisasterAdvisor, InvalidInput

SEVERITY_COLORS = {
    "Critical": "#b91c1c",
    "High": "#c2410c",
    "Medium": "#a16207",
    "Low": "#15803d",
}
DISASTER_TH = {
    "flood": "น้ำท่วม", "earthquake": "แผ่นดินไหว", "fire": "ไฟไหม้", "storm": "พายุ",
    "landslide": "ดินถล่ม", "tsunami": "สึนามิ", "explosion": "ระเบิด/สารเคมี", "general": "ทั่วไป",
}

EXAMPLES = [
    ["A massive 7.2 magnitude earthquake just struck the city. Many buildings have collapsed and gas lines are ruptured. People are trapped inside!"],
    ["เกิดเหตุแผ่นดินไหวรุนแรงขนาด 7.2 ในตัวเมือง อาคารหลายแห่งพังถล่มและท่อแก๊สรั่วไหล มีผู้คนติดอยู่ภายในอาคารจำนวนมาก ต้องการความช่วยเหลือด่วน!"],
    ["ช่วยด้วย น้ำท่วมบ้านสูงถึงหลังคาแล้ว ติดอยู่บนหลังคา มีเด็กกับคนแก่ 3 คน"],
    ["Flash flood warning in effect! Water levels are rising rapidly near the highway and residents in low-lying areas are being evacuated."],
    ["ไฟไหม้ตึกแถวย่านตลาด ควันเยอะมาก ชาวบ้านกำลังอพยพออกจากพื้นที่"],
    ["สภากาชาดเปิดรับบริจาคน้ำดื่ม ผ้าห่ม และเวชภัณฑ์ที่ศูนย์ชุมชน และต้องการอาสาสมัครช่วยแพ็คของในช่วงสุดสัปดาห์นี้"],
    ["The weather is clearing up after yesterday's rain. Local parks will reopen tomorrow morning."],
]

advisor: DisasterAdvisor | None = None
limiter = RateLimiter(RATE_LIMIT_PER_MIN)


def client_key(request: gr.Request | None) -> str:
    """ระบุผู้ใช้ด้วย IP — ผ่าน --share ทุกคำขอมาจาก proxy จึงใช้ X-Forwarded-For ก่อน"""
    if request is None:
        return "local"
    fwd = request.headers.get("x-forwarded-for", "") if request.headers else ""
    if fwd:
        return fwd.split(",")[0].strip()
    return getattr(request.client, "host", None) or "unknown"


def severity_card(rec) -> str:
    s = rec.severity
    color = SEVERITY_COLORS[s.level]
    probs = "".join(
        f"<div style='display:flex;gap:8px;align-items:center;font-size:13px'>"
        f"<span style='width:64px'>{lvl}</span>"
        f"<div style='flex:1;background:#e5e7eb;border-radius:4px;height:8px'>"
        f"<div style='width:{p * 100:.0f}%;background:{SEVERITY_COLORS[lvl]};height:8px;border-radius:4px'></div></div>"
        f"<span style='width:40px;text-align:right'>{p:.0%}</span></div>"
        for lvl, p in sorted(s.probabilities.items(), key=lambda x: ["Critical", "High", "Medium", "Low"].index(x[0]))
    )
    notes = []
    if s.rule_override:
        notes.append(
            f"⬆️ ยกระดับจาก <b>{s.model_level}</b> เป็น <b>{s.level}</b> เพราะพบคำบ่งชี้อันตราย: "
            + ", ".join(html.escape(k) for k in s.matched_keywords[:5])
        )
    if s.uncertain:
        notes.append(f"⚠️ ผลการประเมินไม่แน่นอน (ความมั่นใจของโมเดล {s.confidence:.0%}) — ดูคำเตือนด้านล่าง")
    types = ", ".join(DISASTER_TH.get(t, t) for t in rec.disaster_types) or "ไม่ระบุ"
    return f"""
<div style='border:2px solid {color};border-radius:12px;padding:14px'>
  <div style='display:flex;align-items:center;gap:12px'>
    <span style='background:{color};color:white;padding:6px 14px;border-radius:999px;font-weight:700;font-size:18px'>
      {s.level} · {SEVERITY_TH[s.level]}</span>
    <span style='font-size:13px;opacity:.8'>ประเภทภัยที่ตรวจพบ: {types}</span>
  </div>
  <div style='margin-top:12px;display:grid;gap:4px'>{probs}</div>
  {''.join(f"<div style='margin-top:8px;font-size:13px'>{n}</div>" for n in notes)}
</div>"""


def sources_md(rec) -> str:
    if not rec.sources:
        return "_ไม่พบเนื้อหาที่เกี่ยวข้องในคู่มือ_"
    rows = [
        f"- **{h.chunk.source}**{f' หน้า {h.chunk.page}' if h.chunk.page else ''} "
        f"(ความใกล้เคียง {h.score:.2f})"
        for h in rec.sources
    ]
    return "\n".join(rows)


def analyze(text: str, request: gr.Request = None):
    wait = limiter.check(client_key(request))
    if wait:
        return "", (f"⏳ ส่งคำขอถี่เกินไป (จำกัด {RATE_LIMIT_PER_MIN} ครั้ง/นาที) — กรุณารอ {wait:.0f} วินาที "
                    "หากเป็นเหตุฉุกเฉินให้โทร 1669 / 191 / 199 ทันที"), "", ""
    try:
        rec = advisor.run(text)
    except InvalidInput as e:
        return "", f"⚠️ {e}", "", ""
    lines = [f"⚠️ {w}" for w in rec.warnings] + [f"🛡️ {n}" for n in rec.guard_notes]
    origin = ("_✨ คำแนะนำสรุปโดย Gemini จากคู่มือ (ผ่านการตรวจโดย guardrail แล้ว)_" if rec.llm_used
              else "_📖 ข้อความจากคู่มือโดยตรง_")
    return severity_card(rec), f"{origin}\n\n{rec.advice}", sources_md(rec), "\n\n".join(lines)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Disaster Post Severity") as demo:
        gr.Markdown(
            "# 🚨 ระบบประเมินความรุนแรงโพสต์ภัยพิบัติและแนะนำแนวทางรับมือ\n"
            "ป้อนข้อความแจ้งเหตุ (ภาษาไทยหรืออังกฤษ) → **SVM** ประเมินระดับความรุนแรง → "
            "**FAISS** ค้นคู่มือที่เกี่ยวข้อง → **Gemini** สรุปขั้นตอนปฏิบัติ\n\n"
            "> ระบบนี้เป็นเครื่องมือช่วยตัดสินใจ หากมีผู้ได้รับบาดเจ็บหรืออยู่ในอันตราย **โทร 1669 / 191 / 199 ทันที**"
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Textbox(
                    lines=5,
                    label="📝 ข้อความแจ้งเหตุ",
                    placeholder="พิมพ์ข้อความแจ้งเหตุ (ภาษาไทยหรืออังกฤษ)...",
                    max_length=MAX_INPUT_CHARS,
                )
                with gr.Row():
                    btn = gr.Button("🔍 วิเคราะห์", variant="primary")
                    gr.ClearButton([inp], value="ล้าง")
                gr.Examples(EXAMPLES, inputs=inp, label="📌 ตัวอย่าง")
            with gr.Column(scale=1):
                sev = gr.HTML(label="ผลการประเมิน")
                warn = gr.Markdown()
                advice = gr.Markdown(label="💡 คำแนะนำ")
                with gr.Accordion("📚 แหล่งอ้างอิงจากคู่มือ", open=False):
                    src = gr.Markdown()
        btn.click(analyze, inputs=inp, outputs=[sev, advice, src, warn], show_progress="full")
        inp.submit(analyze, inputs=inp, outputs=[sev, advice, src, warn], show_progress="full")
    return demo


def main() -> None:
    global advisor
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="สร้างลิงก์สาธารณะชั่วคราว")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    advisor = DisasterAdvisor()
    for w in advisor.warnings_on_load:
        print("⚠️", w)
    demo = build_ui()
    demo.queue(default_concurrency_limit=2, max_size=20)
    demo.launch(share=args.share, server_port=args.port, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
