# 🚨 NLP-Post_Disasters: ระบบประเมินความรุนแรงโพสต์ภัยพิบัติและแนะนำแนวทางรับมืออัจฉริยะ

โปรเจกต์ด้านการประมวลผลภาษาธรรมชาติ (Natural Language Processing: NLP) สำหรับวิเคราะห์ข้อความหรือโพสต์รายงานสถานการณ์ภัยพิบัติ (**รองรับทั้งภาษาไทยและภาษาอังกฤษ**) เพื่อประเมินระดับความรุนแรงของเหตุการณ์โดยอัตโนมัติ พร้อมค้นหาข้อมูลจากคู่มือรับมือภัยพิบัติด้วยเทคนิค **RAG (Retrieval-Augmented Generation)** และสรุปแนวทางปฏิบัติที่เข้าใจง่ายเป็นภาษาไทยผ่าน **Google Gemini** โดยมีหน้าเว็บ **Disaster Triage & Advisory Command Center** ที่ให้บริการผ่าน **FastAPI** (และรองรับ **Gradio** ใน Notebook)

---

## 🎯 ความสามารถหลักของระบบ

1. **ประเมินระดับความรุนแรงของข้อความ (Disaster Severity Classification)**
   - จำแนกข้อความแจ้งเหตุภัยพิบัติออกเป็น **4 ระดับ**:
     - `Critical` — เหตุการณ์วิกฤตที่เกี่ยวข้องกับผู้บาดเจ็บ/เสียชีวิต ผู้สูญหาย หรือการร้องขอความช่วยเหลือเร่งด่วน
     - `High` — ความเสียหายต่อโครงสร้างพื้นฐาน/สาธารณูปโภค การอพยพ หรือปฏิบัติการรับมือภัยพิบัติ
     - `Medium` — คำเตือน/ข้อควรระวัง การรับบริจาค อาสาสมัคร หรือผู้ได้รับผลกระทบทั่วไป
     - `Low` — ข้อความทั่วไปหรือเหตุการณ์ที่ไม่มีความเร่งด่วนสูง
   - ใช้โมเดล **SVM (`LinearSVC`)** ร่วมกับ **TF-IDF แบบผสมผสาน (`FeatureUnion` ระหว่าง Word-level และ Subword-level `char_wb`)** เพื่อรองรับคำศัพท์เฉพาะทางและข้อความทั้งภาษาไทยและภาษาอังกฤษ

2. **ค้นหาข้อมูลจากคู่มือรับมือภัยพิบัติ (FAISS Vector Database + Multilingual Embeddings)**
   - โหลดเอกสารคู่มือรับมือภัยพิบัติจากไฟล์ PDF ในโฟลเดอร์ `manuals/`
   - มีระบบซ่อมแซมรหัสฟอนต์ภาษาไทย (Thai PUA & สระอำ) สำหรับไฟล์ PDF ที่มีปัญหาการเข้ารหัส
   - รองรับ **Gemini Multimodal OCR** อัตโนมัติสำหรับไฟล์ PDF ที่เป็นภาพสแกน (เช่น `คู่มือเอาตัวรอดแผ่นดินไหว.pdf`)
   - แปลงข้อความเป็นเวกเตอร์ด้วยโมเดล `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` และจัดเก็บใน **FAISS**

3. **สรุปสถานการณ์และแนะนำแนวทางปฏิบัติ (RAG + Google Gemini)**
   - ดึงเนื้อหาที่เกี่ยวข้องจากฐานข้อมูล FAISS (`k=3`) มาประกอบกับระดับความรุนแรงที่ SVM ทำนายได้
   - ส่งต่อให้ **Google Gemini** (`gemini-3.5-flash-lite` โดยค่าเริ่มต้น ปรับเปลี่ยนได้ผ่าน `GEMINI_MODEL` ใน `.env`) สรุปสถานการณ์และแนะนำขั้นตอนการเอาตัวรอดเป็นภาษาไทย โดยอ้างอิงจากคู่มือจริงและเน้นความปลอดภัยต่อชีวิตเป็นสำคัญในระดับ `Critical` และ `High` พร้อมแนบเบอร์โทรฉุกเฉินอัตโนมัติ

4. **ส่วนติดต่อผู้ใช้งาน (FastAPI + Custom Web UI)**
   - หน้าเว็บ **Disaster Triage & Advisory Command Center** (`web/`) รองรับทั้งโหมดสว่าง/มืด, ตัวอย่างข้อความทดสอบภาษาไทยและอังกฤษ, การประเมินความรุนแรงทันทีด้วย SVM (`/api/classify`), การวิเคราะห์เต็มรูปแบบพร้อมคู่มือและเบอร์ฉุกเฉิน (`/api/analyze`), และประวัติการวิเคราะห์ในเบราว์เซอร์

---

## 🔄 สถาปัตยกรรมและขั้นตอนการทำงาน (Pipeline)

```text
ข้อความแจ้งเหตุภัยพิบัติ (ไทย / อังกฤษ)
        │
        ├──▶ [1] FeatureUnion (Raw 18 Engineered + Word/Subword TF-IDF w/ clean_text) ──▶ [2] SVM (LinearSVC) ──▶ ระดับความรุนแรง (Critical / High / Medium / Low)
        │
        └──▶ [3] Multilingual Embeddings ──▶ [4] FAISS Vector Search (Top-3 จากคู่มือ PDF)
                                                        │
                                                        ▼
                                            [5] Google Gemini (LLM)
                                                        │
                                                        ▼
                                    สรุปสถานการณ์ + แนวทางปฏิบัติเป็นภาษาไทย (แสดงผลผ่าน Web UI)
```

---

## 🛡️ Guardrails (ความปลอดภัยของระบบ)

ทุกการตรวจอยู่ใน [`src/guardrails.py`](src/guardrails.py) ทำงานด้วยโค้ด ไม่ต้องเรียก LLM เพิ่ม

| ขั้น | Guardrail | ผลเมื่อเจอ |
|---|---|---|
| ขาเข้า | `check_input` ข้อความที่มีแต่อีโมจิ/ลิงก์/ตัวเลข หรือไม่มีอักษรไทย/อังกฤษเลย | HTTP 422 พร้อมข้อความภาษาไทย |
| ขาเข้า | ภาษาที่ไม่รองรับปนเกินครึ่ง | วิเคราะห์ต่อ แต่ `low_confidence=true` + `input_warnings` |
| ขาเข้า | Rate limit `RATE_LIMIT_PER_MIN` (ค่าเริ่มต้น 10 ครั้ง/นาที/IP) บน `/api/analyze*` | HTTP 429 |
| ขาเข้า | CORS อนุญาตเฉพาะ `localhost` / `127.0.0.1` (เพิ่มด้วย `ALLOWED_ORIGINS`) | เบราว์เซอร์จากโดเมนอื่นเรียก API ไม่ได้ |
| ขั้น ① | **กฎความปลอดภัย (ยกระดับอย่างเดียว)** คำขอความช่วยเหลือบุคคลที่หนึ่ง เช่น "ช่วยด้วย", "ติดอยู่", "trapped", "can't breathe" → Critical; "แก๊สรั่ว", "gas leak" → High ข้ามคำที่อยู่หลังคำปฏิเสธหรือคำสมมติ ("ไม่มีคนติดอยู่", "ถ้าติดอยู่ในลิฟต์", "what if") | `rule_override`, `matched_keywords` |
| ขั้น ① | คำอันตรายในรายการ แต่โมเดลตอบ Low | `low_confidence=true` |
| ก่อนส่ง Gemini | `redact_pii` ซ่อนเบอร์โทร / เลขบัตรประชาชน / อีเมล | `pii_redacted` |
| Gemini | `safety_settings` = `BLOCK_ONLY_HIGH`, temperature 0.2; คำตอบที่ถูกบล็อกหรือว่างไม่ลองซ้ำ | `gemini_ok=false` + `gemini_error` |
| หลัง Gemini | `guard_llm_output` ไม่ใช้คำตอบที่มีร่องรอย prompt injection, ถ้อยคำหยาบ/ประชด, คำแนะนำที่ขัดแนวปฏิบัติฉุกเฉิน (ห้ามโทรสายด่วน, ให้โอนเงิน, ไม่ต้องอพยพ, เบอร์ที่เขียนเป็นตัวหนังสือ) หรือไม่ใช่ภาษาไทย | แสดงข้อความคู่มือแทน (`advice_source="manual"`) และ**ไม่ใช้ระดับที่ Gemini เสนอ** |
| หลัง Gemini | ลบลิงก์ที่ไม่มีในคู่มือ, เตือนเบอร์ที่ไม่ใช่สายด่วนและไม่มีในคู่มือ, ตัดคำตอบยาวเกิน 4,000 ตัวอักษร | `advice_guard_notes` |
| หลัง Gemini | `resolve_severity` Gemini ปรับระดับขึ้นได้อิสระ ลดได้ครั้งละไม่เกิน 1 ระดับ และ**ไม่ลด Critical** | `severity_guard_note` |
| ขาออก | สายด่วน: Critical/High ได้ครบ 4 เบอร์, Medium/Low ได้ 1784 และ 1669 เสมอ | `emergency_contacts` |
| Log | `logs/requests-YYYY-MM-DD.jsonl` เก็บข้อความที่ซ่อน PII แล้ว + ผลแต่ละขั้น ปิดด้วย `LOG_REQUESTS=0` | |

**ข้อแลกเปลี่ยนที่ตั้งใจเลือก:** กฎความปลอดภัยและการห้ามลด Critical ทำให้ข้อความเปรียบเปรยที่มีคำขอความช่วยเหลือ เช่น "งานท่วมหัวเอาตัวไม่รอดแล้ว ช่วยด้วย" ได้ Critical ระบบยอมประเมินเกินจริงดีกว่าพลาดเหตุวิกฤตจริง

**ยังไม่ครอบคลุม:** ไม่ได้ตรวจว่าทุกขั้นตอนในคำตอบมาจากคู่มือจริง, การตรวจ injection/ถ้อยคำใช้รายการคำ (คำตอบที่ถูกชักจูงแบบแนบเนียนอาจผ่าน), ไม่ซ่อนชื่อคนและที่อยู่

---

## 📁 โครงสร้างโปรเจกต์ (Project Structure)

```text
NLP-Post_Disasters/
├── src/                                        # โมดูลหลักของระบบ (Production Python Package)
│   ├── __init__.py
│   ├── config.py                               # ศูนย์กลางการตั้งค่า Path, Logging และโหลดไฟล์ .env
│   ├── preprocessing.py                        # การทำความสะอาดข้อความ, map_severity และโหลดชุดข้อมูล
│   ├── features.py                             # 18 Bilingual Engineered Features + FeatureUnion (55,018 มิติ)
│   ├── classifier.py                           # DisasterSeverityClassifier (SVM + OOV/Low-Confidence Detection)
│   ├── emergency_contacts.py                   # เบอร์โทรฉุกเฉินสำหรับระดับ Critical / High
│   ├── rag.py                                  # DisasterAdvisor (Hybrid FAISS+BM25 + Gemini Semantic Verifier)
│   ├── hybrid_retriever.py                     # HybridManualRetriever (BM25 + Dense FAISS RRF + Metadata Boost + Optional Reranker)
│   ├── train.py                                # CLI สำหรับฝึกสอน CalibratedClassifierCV(LinearSVC) + Natural Thai Augmentation
│   ├── index_builder.py                        # CLI สำหรับซ่อมข้อความไทย (0 \ufffd) และสร้างฐานข้อมูล FAISS พร้อม disaster_type metadata
│   ├── benchmark_gpu.py                        # CLI สำหรับรัน GPU Benchmark (MiniLM+XGBoost & XLM-RoBERTa)
│   ├── eval_edge_cases.py                      # CLI ประเมิน 20 Weird Thai Edge Cases (SVM-only vs Hybrid)
│   ├── eval_rag.py                             # CLI ประเมินคุณภาพการค้นคืน Hybrid RAG (Hit@3 / MRR)
│   └── server.py                               # FastAPI server และ REST / SSE API endpoints
├── web/                                        # Custom Web UI (Disaster Triage & Advisory Command Center)
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── tests/                                      # ชุดทดสอบ Unit & System Integration Tests (62 tests จาก 9 ไฟล์)
│   ├── test_preprocessing.py                   # 5 tests
│   ├── test_features.py                        # 3 tests
│   ├── test_classifier.py                      # 7 tests (รวม CalibratedClassifierCV check)
│   ├── test_config_and_index.py                # 8 tests
│   ├── test_emergency_contacts.py              # 3 tests
│   ├── test_hybrid_retriever.py                # 3 tests (BM25+Dense RRF & Metadata Boost)
│   ├── test_rag.py                             # 10 tests
│   ├── test_api.py                             # 15 tests
│   └── test_sit.py                             # 8 tests (End-to-End SIT-01..SIT-08 บน Live Server)
├── experiments/                                # ผลลัพธ์การประเมินผลเชิงปริมาณ (Reproducible JSON Artifacts)
│   ├── svm_evaluation.json                     # Dev/Test Accuracy, Macro-F1 และ Confusion Matrices ของ SVM
│   ├── edge_case_results.json                  # ผลประเมิน 20 Weird Thai Edge Cases
│   ├── rag_eval_results.json                   # ผลประเมิน RAG Retrieval (Hit@3 และ MRR บน 12 คำถาม)
│   └── gpu_benchmark_results.json              # ผลรัน GPU Benchmark บน Colab (Tesla T4: MiniLM+XGBoost & XLM-RoBERTa)
├── Dataset/
│   ├── thai_natural_augmentation.tsv           # ข้อความภาษาไทยธรรมชาติ 190 ตัวอย่าง (0 leakage สำหรับเสริม Train Set)
│   └── crisis_datasets_benchmarks_v1.0/        # ชุดข้อมูล CrisisBench (.tsv)
│       └── data/
│           ├── all_data_en/                    # ข้อมูลรวมภาษาอังกฤษ (ใช้สำรวจใน explore_dataset.ipynb)
│           ├── event_aware_en/                 # ข้อมูลภาษาอังกฤษ (Train/Dev/Test) สำหรับฝึกสอนและปรับจูนโมเดล
│           ├── event_aware_th/                 # ข้อมูลภาษาไทย (Train/Dev/Test + translation_cache_en_th.json)
│           └── ...
├── manuals/                                    # เอกสารคู่มือรับมือภัยพิบัติ (PDF) สำหรับสร้างฐานข้อมูล RAG
│   ├── คู่มือรับมือทั้งหมด.pdf
│   ├── คู่มือเตรียมพร้อมรองรับสถานการณ์อุทกภัย.pdf
│   ├── คู่มือเอาตัวรอดแผ่นดินไหว.pdf
│   └── คู่มือเอาตัวรอดไฟไหม้.pdf
├── faiss_disaster_index/                       # ฐานข้อมูลเวกเตอร์ FAISS ที่สร้างจากคู่มือ PDF
│   ├── index.faiss
│   └── index.pkl
├── app.py                                      # CLI entrypoint สำหรับเปิดใช้งาน FastAPI + Web UI (รองรับ auto-venv delegation)
├── run.bat                                     # สคริปต์เปิดใช้งาน 1-Click สำหรับ Windows CMD
├── run.ps1                                     # สคริปต์เปิดใช้งาน 1-Click สำหรับ PowerShell
├── explore_dataset.ipynb                       # Notebook สำหรับสำรวจชุดข้อมูล CrisisBench เบื้องต้น
├── Severity_of_Posts_Concerning_Disasters.ipynb # Notebook หลักสำหรับทดลอง ฝึกสอน และสร้างดัชนี RAG
├── GPU_Model_Benchmark_Colab.ipynb             # Notebook สำหรับรัน GPU Benchmark บน Google Colab (T4/L4/A100)
├── best_svm_model.joblib                       # โมเดล LinearSVC ที่ผ่านการฝึกสอนแล้ว
├── best_vectorizer.joblib                      # ตัวแปลงข้อความ TF-IDF ที่บันทึกไว้
├── .env.example                                # ตัวอย่างไฟล์ตั้งค่าตัวแปรสภาพแวดล้อม
├── .env                                        # ไฟล์เก็บตัวแปรสภาพแวดล้อม (GEMINI_API_KEY) *ไม่ถูกส่งขึ้น Git*
├── .gitattributes
├── .gitignore
├── requirements.txt                            # รายการไลบรารีและแพ็กเกจที่จำเป็น (pinned & version-bounded dependencies)
├── requirements-gpu.txt                        # แพ็กเกจเสริมสำหรับรัน GPU Benchmark (torch, transformers, xgboost, lightgbm)
├── dvc.yaml                                    # DVC 4-stage reproducible pipeline (train, build_faiss, eval_rag, eval_edge_cases)
├── .dvc/config                                 # DVC remote storage configuration template (S3 / GCS / GDrive)
├── scripts/migrate_to_dvc.ps1                  # สคริปต์ย้ายไฟล์ขนาดใหญ่ (~502 MB) จาก Git ไปยัง DVC
├── DATA_GOVERNANCE.md                          # คู่มือ DVC Data Governance และการตรวจสอบ SHA-256
├── ARCHITECTURE.md                             # เอกสารเจาะลึกสถาปัตยกรรมและโมเดล (Markdown)
├── ARCHITECTURE.html                           # เอกสารเจาะลึกสถาปัตยกรรมสำหรับนำเสนอ (Standalone HTML + SVG)
├── PRESENTATION.html                           # หน้า Showcase / Interactive Demo สำหรับนำเสนอโปรเจกต์ (/presentation)
├── EVALUATION_REPORT.html                      # รายงานการฝึกสอน วิศวกรรมฟีเจอร์ และการประเมินผลฉบับสมบูรณ์ (/report)
└── README.md                                   # เอกสารอธิบายโปรเจกต์
```

---

## 📊 ชุดข้อมูลและการจัดกลุ่มความรุนแรง

โปรเจกต์ใช้ชุดข้อมูลจาก **CrisisBench (`crisis_datasets_benchmarks_v1.0`)** ทั้งภาษาอังกฤษและภาษาไทย โดยจับกลุ่ม `class_label` เดิมออกเป็น 4 ระดับความรุนแรง:

| ระดับความรุนแรง (Severity) | `class_label` ในชุดข้อมูล |
| :--- | :--- |
| **Critical** | `injured_or_dead_people`, `missing_and_found_people`, `requests_or_needs` |
| **High** | `infrastructure_and_utilities_damage`, `displaced_and_evacuations`, `response_efforts` |
| **Medium** | `caution_and_advice`, `donation_and_volunteering`, `affected_individual` |
| **Low** | คลาสอื่นๆ ที่เหลือ |

### การเปรียบเทียบโมเดลและเหตุผลในการเลือกใช้ SVM + TF-IDF (Word + Subword)

การตัดสินใจเลือกโมเดลและวิธีการแปลงข้อความในโปรเจกต์นี้ **อิงจากผลการทดลองเปรียบเทียบ 36 รูปแบบ** ใน `Severity_of_Posts_Concerning_Disasters.ipynb` (ส่วนที่ 2.2) บนชุดข้อมูล CrisisBench โดยทดสอบ 3 ตัวแปรหลัก ได้แก่:
- **โมเดล 3 ชนิด:** Logistic Regression, SVM (`LinearSVC`), Random Forest
- **ขนาดพจนานุกรม (`max_features`):** 5,000 / 10,000 / 15,000 / 20,000
- **รูปแบบการตัดคำ (TF-IDF Analyzer):** Word-level, Subword-level (`char_wb`), และ Word + Subword

#### ตัวอย่างผลลัพธ์จากการทดลองเปรียบเทียบบน Dev Set (17,912 ข้อความ, `max_features = 15,000` และ `20,000`)

| Model | Max Features | Acc (Word) | F1-Macro (Word) | Acc (Subword) | F1-Macro (Subword) | Acc (Word+Subword) | F1-Macro (Word+Subword) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 15,000 | 0.8163 | 0.7215 | 0.8211 | 0.7300 | 0.8389 | 0.7507 |
| **SVM (`LinearSVC`)** | **15,000** | **0.8310** | **0.7294** | **0.8436** | **0.7510** | **0.8444** | **0.7478** |
| Random Forest | 15,000 | 0.7138 | 0.5964 | 0.7709 | 0.6635 | 0.7583 | 0.6558 |
| **SVM (`LinearSVC`)** | **20,000** | **0.8311** | **0.7291** | **0.8447** | **0.7522** | **0.8457** | **0.7504** |

#### 1. เกณฑ์ที่ใช้อ้างอิงในการตัดสินใจ (Why F1-Macro?)
- ชุดข้อมูลภัยพิบัติมีปัญหา **Class Imbalance** อย่างชัดเจน (คลาส `Low` มีจำนวนมากที่สุด ขณะที่ `High` และ `Critical` มีจำนวนน้อยกว่ามาก)
- หากวัดผลด้วย **Accuracy** เพียงอย่างเดียว โมเดลที่เอนเอียงไปทายคลาส `Low` ก็อาจได้คะแนนรวมสูงแต่พลาดเหตุการณ์วิกฤต
- โปรเจกต์นี้จึงยึดค่า **F1-Macro** เป็นเกณฑ์หลักควบคู่กับ Accuracy เพราะให้ความสำคัญกับทุกคลาสเท่าเทียมกัน

#### 2. ทำไมถึงเลือกโมเดล SVM (`LinearSVC`)?
- **ทำคะแนน Accuracy สูงสุดทุกรอบการทดลอง และทำ F1-Macro สูงสุดที่ `0.7522`:** `LinearSVC` ทำ Accuracy ชนะทั้ง Logistic Regression และ Random Forest ในทุกช่วง `max_features` และทุกรูปแบบการตัดคำ (สูงสุด `0.8457` บน `Word+Subword 20,000` และ `F1-Macro 0.7522` บน `Subword 20,000`)
- **เหมาะกับข้อมูลข้อความมิติสูง (High-Dimensional Sparse Data):** เวกเตอร์จาก TF-IDF มีจำนวนมิติหลักหมื่นและมีค่าศูนย์จำนวนมาก ซึ่ง SVM มีจุดแข็งในการสร้างเส้นแบ่ง (Hyperplane) ในพื้นที่มิติสูง ทำให้แยกคลาสที่มีข้อมูลน้อย (`Critical`, `High`, `Medium`) ออกจากคลาส `Low` ได้ดีกว่าโมเดลกลุ่ม Tree-based อย่าง Random Forest
- **รองรับการถ่วงน้ำหนักคลาสและทำงานเร็ว:** การตั้งค่า `class_weight='balanced'` ช่วยเพิ่มน้ำหนักให้กับคลาสที่มีข้อมูลน้อย ลดโอกาสพลาดโพสต์วิกฤต และ `LinearSVC` ประมวลผลรวดเร็ว เหมาะกับการใช้งานแบบเรียลไทม์ร่วมกับ RAG

#### 3. TF-IDF คืออะไร และทำไมถึงใช้แบบผสมผสาน Word-level + Subword-level (`FeatureUnion`)?
- **TF-IDF (Term Frequency – Inverse Document Frequency) คืออะไร?**
  - คือเทคนิคทาง NLP สำหรับ **แปลงข้อความให้เป็นเวกเตอร์ตัวเลข** โดยคำนวณค่าน้ำหนักความสำคัญของแต่ละคำจาก 2 ส่วนคูณกัน (`TF × IDF`):
    - **TF (Term Frequency):** ความถี่ที่คำนั้นปรากฏในโพสต์ — ยิ่งปรากฏบ่อยในโพสต์ ยิ่งสื่อถึงเนื้อหาของโพสต์นั้น
    - **IDF (Inverse Document Frequency):** ความหายากของคำในชุดข้อมูลทั้งหมด — คำทั่วไปที่พบแทบทุกโพสต์ (เช่น `the`, `is`, `ที่`, `และ`) จะได้ค่าน้ำหนักต่ำ ส่วนคำเฉพาะทางภัยพิบัติ (เช่น `trapped`, `collapsed`, `แผ่นดินไหว`, `พังถล่ม`) จะได้ค่าน้ำหนักสูง ช่วยให้โมเดล SVM แยกแยะระดับความรุนแรงได้แม่นยำ
- **อิงจากผลเทียบ Word-level vs. Subword-level (`char_wb`):** จากตารางทดลองบน Dev Set จะเห็นว่า **Subword-level (`char_wb`, n-gram 3–5)** ทำคะแนนได้สูงกว่า **Word-level** อย่างชัดเจนในทุกโมเดล (เช่น SVM ที่ `15,000` ฟีเจอร์: F1-Macro เพิ่มจาก `0.7294` เป็น `0.7510`)
- **ข้อจำกัดของ Word-level กับข้อความ 2 ภาษา:** ข้อความบนโซเชียลมีเดียมีคำสะกดผิด คำย่อ แฮชแท็ก และที่สำคัญคือ **ภาษาไทยไม่มีการเว้นวรรคระหว่างคำ** ทำให้ Word-level ที่แบ่งคำด้วยช่องว่างจับคำภาษาไทยได้ไม่ดีนัก ขณะที่ Subword (`char_wb`) หั่นข้อความเป็นชุดอักขระย่อย จึงจับรากศัพท์ คำภาษาไทยที่ติดกัน และคำสะกดผิดได้แม่นยำกว่า
- **เหตุผลที่ผสานทั้งคู่ด้วย `FeatureUnion` + 18 Engineered Features (`src/features.py`) ในโมเดล Production:**
  - **Word-level (`ngram=(1, 3)`, `max_features=20,000`, `sublinear_tf=True`):** เก็บบริบทระดับคำและวลีภาษาอังกฤษ (เช่น `flash flood`, `gas leak`, `trapped inside`) ได้ชัดเจน
  - **Subword-level (`char_wb`, `ngram=(3, 5)`, `max_features=35,000`, `sublinear_tf=True`):** เก็บโครงสร้างคำภาษาไทยที่ไม่เว้นวรรค รวมถึงคำสะกดผิดและคำศัพท์เฉพาะทางของทั้ง 2 ภาษา
  - **18 Bilingual Engineered Features + `CalibratedClassifierCV` + Natural Thai Augmentation:** Stage 1 ส่ง **raw post text** เข้าสู่ `best_vectorizer.joblib` (`FeatureUnion`: Word 20k + Subword 35k + 18 Engineered = **`55,018` มิติ**) แล้วทำนายด้วย `CalibratedClassifierCV(LinearSVC, method="sigmoid", cv=3)` ที่ฝึกเสริมด้วย `Dataset/thai_natural_augmentation.tsv` (`190` โพสต์ภาษาไทยธรรมชาติ, 0 leakage) ทำผลลัพธ์บน Dev Set (`17,912` ข้อความ) ได้ **Accuracy `84.89%` (`0.8489`) / Macro-F1 `0.7381` / High F1 `0.5330` / ECE `0.0371` / Brier `0.2252`** และ Test Set (`34,730` ข้อความ) ได้ **Accuracy `84.49%` (`0.8449`) / Macro-F1 `0.7334` / High F1 `0.5252` / ECE `0.0343` / Brier `0.2285`** (`experiments/svm_evaluation.json`, เทียบกับ Baseline SVM `0.8440` / `0.7479`)
    - ตัวเลขชุดนี้วัด**หลังตัดชื่อเหตุการณ์ที่ไฟล์ `event_aware_*` เติมไว้หน้าข้อความ** (เช่น `None`, `earthquake`) และตัดข้อความซ้ำระหว่าง train กับ dev/test ซึ่งตรงกับข้อความที่ผู้ใช้พิมพ์จริง ตัวเลขเดิม (Test Macro-F1 `0.7561`) วัดแบบมีชื่อเหตุการณ์นำหน้าจึงสูงเกินจริง ถ้าวัดโมเดลเดิมด้วยข้อความจริง Critical recall เหลือ EN `0.635` / TH `0.673`; โมเดลปัจจุบัน (ตัดคำไทยด้วย PyThaiNLP) ได้ EN `0.764` / TH `0.713` — Baseline SVM, GPU benchmark และ Hybrid Verifier `18/20` ยังเป็นตัวเลขที่วัดด้วยวิธีเดิม เทียบตรงกับชุดนี้ไม่ได้
  - **OOV / Low-Confidence + Hybrid Gemini Verifier + Hybrid RAG (`BM25 + Dense RRF`):** `DisasterSeverityClassifier` ตรวจจับคำศัพท์นอกชุดข้อมูลฝึก (`matched_features`, `low_confidence`) และส่งต่อให้ **Gemini 3.5 Flash Lite Semantic Verifier** (ป้องกัน Prompt Injection ด้วย `<user_post>` delimiters) — บนชุดทดสอบ **20 Weird Thai Edge Cases** (`src/eval_edge_cases.py`), โมเดล **Calibrated FE+SVM** ทำได้ **`14/20 (70.0%)` (รวมกฎความปลอดภัย)** (`experiments/edge_case_results.json`) และ **Hybrid Verifier** ทำได้ **`18/20 (90%)`**; ด้าน **Hybrid RAG (`src/hybrid_retriever.py`)** ที่ผสาน BM25 + Dense FAISS (`716` chunks, **`0` `\ufffd` chars**) ด้วย RRF (`k_rrf=60`) + Disaster-Type Metadata Boost (`1.6x`) + Optional `BAAI/bge-reranker-v2-m3` ทำ **`Hit@3 = 91.67%` (`0.9167`)** และ **`MRR = 0.9167`** (`experiments/rag_eval_results.json`, เพิ่มจาก Dense-only `0.6667` / `0.5000`)

---

## 🚀 วิธีการติดตั้งและใช้งาน

### 1. สร้าง Virtual Environment และติดตั้งแพ็กเกจ
*(หมายเหตุ: `run.bat`, `run.ps1` และ `app.py` รองรับการตรวจหา `.venv\` หรือ `venv\` ให้อัตโนมัติ โดยโปรเจกต์นี้ใช้ `venv\` ในเครื่องพัฒนา)*
```bash
python -m venv venv
# หรือ python -m venv .venv
```

เปิดใช้งาน Virtual Environment:
- **Windows (PowerShell):**
  ```powershell
  venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

ติดตั้งไลบรารีทั้งหมดจาก `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 2. ตั้งค่า API Key (`.env`)
คัดลอกไฟล์ตัวอย่าง `.env.example` เป็น `.env` แล้วใส่ Google Gemini API Key ของคุณ:
- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **macOS / Linux:**
  ```bash
  cp .env.example .env
  ```
จากนั้นแก้ไขค่าใน `.env` *(สามารถกำหนดชื่อโมเดลเพิ่มเติมได้ผ่าน `GEMINI_MODEL`)*:
```env
GEMINI_API_KEY=your_gemini_api_key_here
# GEMINI_MODEL=gemini-3.5-flash-lite
```
*(หากรันบน Google Colab สามารถตั้งค่าผ่าน **Colab Secrets** โดยใช้ชื่อ `GEMINI_API_KEY`)*

### 3. เปิดใช้งานเว็บแอป (FastAPI + Custom Web UI)
สามารถเปิดใช้งานแบบ 1-Click หรือผ่าน CLI (ทั้ง `run.bat`, `run.ps1` และ `app.py` จะตรวจหา `.venv` แล้ว Fallback ไปยัง `venv` หรือ system `python` ให้อัตโนมัติ — แม้เรียก `python app.py` จาก Global Python ก็จะส่งต่อให้ `.venv\`/`venv\` อัตโนมัติ พร้อมตรวจสอบ `/api/health` แบบไม่ผ่าน Proxy ก่อนเปิดเบราว์เซอร์):
- **Windows (Command Prompt / Double-click):**
  ```bat
  run.bat
  ```
- **Windows (PowerShell):**
  ```powershell
  .\run.ps1
  ```
- **รันผ่าน Python CLI โดยตรง (กำหนดพอร์ตหรือปิดการเปิดเบราว์เซอร์อัตโนมัติได้):**
  ```bash
  python app.py --port 8000
  ```
  *(ตัวเลือกเพิ่มเติม: `--host 127.0.0.1`, `--no-browser`, `--reload`)*

**API Endpoints & หน้าเว็บหลัก:**
- `GET /` — หน้าเว็บ Custom Web UI (`web/index.html`)
- `GET /presentation` — หน้า Showcase สำหรับนำเสนอโปรเจกต์ (`PRESENTATION.html`, รองรับทั้ง Live Mode และ Offline Showcase)
- `GET /report` — รายงานการฝึกสอน วิศวกรรมฟีเจอร์ และการประเมินผลโมเดล (`EVALUATION_REPORT.html`)
- `GET /api/health` — ตรวจสอบสถานะความพร้อมของ `SVM`, `FAISS`, และ `Gemini` (ถือว่า `gemini_configured: false` หากไม่ได้ตั้งค่าหรือใช้ค่า placeholder)
- `GET /api/examples` — ดึงตัวอย่างข้อความทดสอบภาษาไทยและอังกฤษ
- `POST /api/classify` — ประเมินระดับความรุนแรงทันทีด้วย SVM + คืนค่าความน่าจะเป็น, `matched_features`, `low_confidence` และเบอร์โทรฉุกเฉิน
- `POST /api/analyze` — วิเคราะห์เต็มรูปแบบ (SVM + FAISS RAG + Gemini Semantic Verifier + เบอร์โทรฉุกเฉิน)
- `POST /api/analyze/stream` — สตรีมผลลัพธ์แบบ Real-time 3 ขั้นตอน (`svm` → `faiss` → `done`, และส่ง `error` event หากเกิดข้อผิดพลาดกลางสตรีม) ผ่าน Server-Sent Events (SSE) โดยจะ Fast-fail ทันทีหากออฟไลน์/ไม่มีคีย์/ถูกจำกัดสิทธิ์ และกางเอกสารคู่มืออ้างอิง (`#docs-details`) ให้อัตโนมัติเมื่อ Gemini ไม่พร้อมใช้งาน

### 4. รัน Unit Tests และ System Integration Tests (SIT)
ตรวจสอบความถูกต้องของโมดูลทั้งหมด **62 tests จาก 9 ไฟล์ทดสอบ** (ครอบคลุม `test_preprocessing.py`: 5, `test_features.py`: 3, `test_classifier.py`: 7, `test_config_and_index.py`: 8, `test_emergency_contacts.py`: 3, `test_hybrid_retriever.py`: 3, `test_rag.py`: 10, `test_api.py`: 15 และ `test_sit.py`: 8 สำหรับ `SIT-01`–`SIT-08`):
```bash
# รันชุดทดสอบทั้งหมดด้วย unittest (strict warning mode — ตัวรันหลักใน venv\)
python -W error -m unittest discover -s tests -v

# หรือรันด้วย pytest (ทางเลือก — หากติดตั้ง pytest; ไม่ได้ติดตั้งใน venv\ โดยค่าเริ่มต้น)
python -m pytest -v tests

# หรือรันเฉพาะ System Integration Tests (SIT)
python -m unittest tests/test_sit.py -v

# หรือรันผ่านสคริปต์ 1-Click (ตรวจหา .venv -> venv -> python แล้วรัน unittest -W error)
.\run.ps1 -Test
run.bat --test
```

### 5. คำสั่ง CLI สำหรับฝึกสอนโมเดลและสร้างฐานข้อมูล FAISS ใหม่
- **ฝึกสอนโมเดล SVM + TF-IDF ใหม่** (ต้องระบุ `--train` เพื่อบันทึกไปยัง `best_svm_model.joblib` และ `best_vectorizer.joblib`; หากไม่ระบุ `--train` จะทำงานแบบ dry-run ประเมินผลลง `experiments/svm_evaluation.json` โดยไม่เขียนทับไฟล์ `.joblib`):
  ```bash
  python -m src.train --train
  ```
- **สร้างฐานข้อมูล FAISS ใหม่จากคู่มือ PDF** (ซ่อมรหัสฟอนต์ภาษาไทย PUA / สระอำ, ใช้ `get_default_gemini_model()` + `FALLBACK_GEMINI_MODELS` สำหรับ Gemini Multimodal OCR และมีระบบป้องกันไม่ให้เขียนทับดัชนีเดิมเมื่อมี PDF ที่อ่าน/OCR ไม่สำเร็จ — ยกเว้นเมื่อระบุ `--allow-partial`):
  ```bash
  python -m src.index_builder
  # หรืออนุญาตให้บันทึกดัชนีบางส่วนหากบางไฟล์ OCR ไม่สำเร็จ:
  python -m src.index_builder --allow-partial
  ```
- **ประเมินผลเชิงวิชาการ (20 Weird Thai Edge Cases และ RAG Retrieval `Hit@3` / `MRR`):**
  ```bash
  # ประเมิน SVM-only บน 20 Weird Thai Edge Cases -> experiments/edge_case_results.json
  python -m src.eval_edge_cases
  # ประเมินแบบ Hybrid (SVM + Gemini, ต้องมี GEMINI_API_KEY ที่ใช้งานได้)
  python -m src.eval_edge_cases --hybrid
  # ประเมิน FAISS RAG Retrieval (12 คำถาม, k=3) -> experiments/rag_eval_results.json
  python -m src.eval_rag
  ```

### 6. รัน Notebook (สำหรับทดลองและสำรวจข้อมูล)
เปิดไฟล์ `Severity_of_Posts_Concerning_Disasters.ipynb` ด้วย Jupyter / VS Code หรือ Google Colab แล้วรันตามลำดับ *(หมายเหตุ: หากต้องการรันเซลล์ Gradio UI ใน Notebook ให้ติดตั้ง `gradio` เพิ่มเติมเป็นทางเลือก)*:
- **Step 1:** โหลดไลบรารีและตรวจสอบ Gemini API Key
- **Step 2:** โหลดชุดข้อมูล เปรียบเทียบโมเดลบน Dev set และเทรนโมเดล SVM *(สามารถข้ามได้หากมีไฟล์ `best_svm_model.joblib` และ `best_vectorizer.joblib` อยู่แล้ว)*
- **Step 3:** อ่านไฟล์ PDF จาก `manuals/` และสร้างฐานข้อมูล FAISS *(สามารถข้ามได้หากมีโฟลเดอร์ `faiss_disaster_index/` อยู่แล้ว)*
- **Step 4:** โหลดโมเดล SVM, FAISS และเชื่อมต่อกับ Gemini API
- **Step 5:** เปิดใช้งานหน้าเว็บ **Gradio UI** เพื่อทดลองวิเคราะห์ข้อความภัยพิบัติ

- **รัน GPU Benchmark บน Google Colab (Optional สำหรับเปรียบเทียบโมเดล Deep Learning):**
  ติดตั้งแพ็กเกจเสริมจาก `requirements-gpu.txt` แล้วเปิดไฟล์ `GPU_Model_Benchmark_Colab.ipynb` บน Colab GPU (T4 / L4 / A100) หรือรัน `python -m src.benchmark_gpu` เพื่อเปรียบเทียบ `MiniLM-L12-v2 + 18 FE + XGBoost (GPU)` และ `Fine-tuned xlm-roberta-base (GPU BF16)` กับโมเดล Hybrid Production (บันทึกผลที่ `experiments/gpu_benchmark_results.json`; ผลรันล่าสุดบน **Tesla T4**: `MiniLM + 18 FE + XGBoost` ได้ Dev `0.8654` / Macro-F1 `0.7844`, Test `0.8627` / Macro-F1 `0.7801`, Edge `7/20`; `xlm-roberta-base` ได้ Dev `0.8456` / Macro-F1 `0.7866`, Test `0.8447` / Macro-F1 `0.7865`, Edge `7/20`)
