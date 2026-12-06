# ระบบประเมินความรุนแรงโพสต์ภัยพิบัติและแนะนำแนวทางรับมือ

ป้อนข้อความแจ้งเหตุภัยพิบัติ (ภาษาไทยหรืออังกฤษ) แล้วระบบจะ

1. **ประเมินระดับความรุนแรง** (Critical / High / Medium / Low) ด้วย TF-IDF + LinearSVC
2. **ค้นคู่มือรับมือภัยพิบัติ** ที่เกี่ยวข้องจากฐานข้อมูล FAISS (RAG)
3. **สรุปขั้นตอนปฏิบัติเป็นภาษาไทย** ด้วย Google Gemini พร้อมระบุแหล่งอ้างอิงและเบอร์ฉุกเฉิน

คำอธิบายการทำงานแบบละเอียดของทุกขั้นตอนอยู่ใน **[HOW_IT_WORKS.md](HOW_IT_WORKS.md)**

> ⚠️ ระบบนี้เป็นเครื่องมือช่วยตัดสินใจเพื่อการศึกษา ไม่ใช่ระบบแจ้งเหตุจริง — หากมีผู้อยู่ในอันตรายให้โทร 1669 / 191 / 199 ทันที

## เริ่มต้นใช้งาน

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # (ไม่บังคับ) PyTorch แบบ CPU ขนาดเล็ก
pip install -r requirements.txt

copy .env.example .env            # แล้วใส่ GEMINI_API_KEY ในไฟล์ .env
python app.py                     # เปิด http://127.0.0.1:7860
```

ไม่มี API key ก็ใช้งานได้ ระบบจะแสดงระดับความรุนแรงและข้อความจากคู่มือโดยตรง (มีคำเตือนบอกชัดเจน)

`python app.py --share` สร้างลิงก์สาธารณะชั่วคราว ทุกคนที่มีลิงก์จะใช้โควต้า Gemini ของคุณ จึงควรเปิดเฉพาะตอน demo

## โครงสร้างโปรเจค

```
src/
  config.py        ค่าตั้งต้นทั้งหมด (path, label mapping, ชื่อโมเดล, เกณฑ์คะแนน)
  preprocess.py    ทำความสะอาดข้อความ, ตัดชื่อเหตุการณ์นำหน้า, ตัดคำไทย (PyThaiNLP)
  data.py          โหลด CrisisBench EN + TH
  classifier.py    โมเดลประเมินความรุนแรง + กฎความปลอดภัย
  rag.py           โหลด/ซ่อม PDF -> ท่อนข้อความ -> FAISS, ค้นหาตามประเภทภัย
  llm.py           prompt + เรียก Gemini
  guardrails.py    ซ่อนข้อมูลส่วนบุคคล, ตรวจคำตอบ LLM, rate limit, log
  pipeline.py      รวมทุกขั้นตอน
scripts/
  train_classifier.py   เทรนโมเดล -> models/severity_classifier.joblib, models/metrics.json
  build_index.py        สร้างฐานข้อมูลคู่มือ -> faiss_disaster_index/
app.py                  หน้าเว็บ Gradio
tests/                  unit tests (pytest)
Severity_of_Posts_Concerning_Disasters.ipynb   อธิบายและรันทุกขั้นตอน (เรียกใช้ src/)
explore_dataset.ipynb   สำรวจชุดข้อมูลเบื้องต้น
manuals/                คู่มือ PDF + ocr_cache/ (ข้อความ OCR ของ PDF ภาพสแกน)
Dataset/                CrisisBench (ต้นฉบับ + ฉบับแปลไทย)
```

## เทรนใหม่ / สร้าง index ใหม่

```bash
python -m scripts.train_classifier      # ~3-4 นาที (CPU)
python -m scripts.build_index           # ~1 นาที
python -m scripts.build_index --reocr   # OCR PDF ภาพสแกนใหม่ด้วย Gemini (ต้องมี API key)
pytest -q
```

## ผลของโมเดล (test set, ข้อความไม่มีชื่อเหตุการณ์นำหน้า)

| ชุดทดสอบ | Accuracy | F1-macro | Recall Critical | Recall Critical (+กฎ) |
|---|---|---|---|---|
| English (17,365) | 0.852 | 0.768 | 0.817 | 0.821 |
| ไทย (17,365) | 0.834 | 0.742 | 0.757 | 0.764 |

ค่า `C` และ `alpha` เลือกด้วย dev set ส่วน test set ใช้วัดผลครั้งเดียว รายละเอียดอยู่ใน `models/metrics.json`

## การออกแบบที่สำคัญ

- **ตัดชื่อเหตุการณ์ที่เติมไว้หน้าข้อความ** ไฟล์ `event_aware_*` เติมคำอย่าง `earthquake` หรือ `None` ไว้หน้าทุกทวีต ถ้าไม่ตัดออก โมเดลจะพึ่งคำนี้ และคะแนนจะสูงกว่าตอนใช้งานจริง
- **ตัดคำไทยด้วย PyThaiNLP** `TfidfVectorizer` ค่าเริ่มต้นหั่นคำไทยผิด (`ช่วยด้วย` กลายเป็น `วยด`, `วย`)
- **Calibration + prior correction** ทำให้ได้ค่าความมั่นใจที่แปลความได้ ถ้าความมั่นใจต่ำ UI จะเตือนว่า "ไม่แน่ใจ"
- **กฎความปลอดภัย** ถ้าพบคำขอความช่วยเหลือแบบบุคคลที่หนึ่ง ("ช่วยด้วย", "ติดอยู่", "trapped" ฯลฯ) จะยกระดับเป็น Critical เสมอ กฎนี้ยกระดับได้อย่างเดียว ไม่ลดระดับ
- **RAG**
  - ติดป้ายประเภทภัยให้ทุกท่อน แล้วค้นเฉพาะภัยที่ตรงกับข้อความ
  - กรองท่อนที่เป็นตารางตัวเลข สารบัญ หรือรายชื่อออก
  - ซ่อมสระไทยที่ฟอนต์ PDF เข้ารหัสผิด
  - ใช้ embedding `multilingual-e5-small` และตั้งเกณฑ์คะแนนขั้นต่ำ
  - เก็บ index เป็น JSON ไม่ใช้ pickle
- **Guardrails** ซ่อนเบอร์โทร/เลขบัตร/อีเมลก่อนส่งให้ Gemini, ตรวจคำตอบด้วยโค้ด (injection, ไม่ใช่ภาษาไทย, ลิงก์/เบอร์ที่ไม่มีในคู่มือ) ถ้าไม่ผ่านแสดงข้อความคู่มือแทน, ใส่ข้อความด่วนและเบอร์ฉุกเฉินเสมอ, จำกัด 10 คำขอ/นาที ต่อ IP และบันทึก log ที่ `logs/` (รายละเอียดใน [HOW_IT_WORKS.md](HOW_IT_WORKS.md) หัวข้อ 7.4)
- **ไม่มี fallback ที่ทำงานเงียบๆ** ถ้าส่วนไหนใช้ไม่ได้ จะแจ้งเตือนผู้ใช้เสมอ

## ข้อจำกัด

- ข้อมูลภาษาไทยแปลด้วยเครื่องจากชุดภาษาอังกฤษ ผลกับโพสต์ภาษาไทยจริง (ภาษาพูด, สแลง) อาจต่ำกว่านี้ ควรเก็บโพสต์ไทยจริงมาทดสอบเพิ่ม
- ระดับความรุนแรง map มาจากหมวดหมู่ของ CrisisBench เช่น `requests_or_needs` เป็น Critical ทำให้โพสต์ขอรับบริจาคมักถูกประเมินเป็น Critical
- คู่มือแผ่นดินไหวเป็น PDF ภาพสแกน ข้อความใน `manuals/ocr_cache/` เป็นฉบับที่ Gemini สรุปไว้ ไม่ใช่การถอดตามต้นฉบับ ถ้าต้องการฉบับตามต้นฉบับให้รัน `--reocr`
- เกณฑ์คะแนนการค้นหา (`MIN_RETRIEVAL_SCORE`) ปรับไว้สำหรับ `multilingual-e5-small` ถ้าเปลี่ยน embedding model ต้องปรับค่านี้ใหม่

## ข้อมูลอ้างอิง

Firoj Alam, Hassan Sajjad, Muhammad Imran, Ferda Ofli. *CrisisBench: Benchmarking Crisis-related Social Media Datasets for Humanitarian Information Processing.* ICWSM 2021.
