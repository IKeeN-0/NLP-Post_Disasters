# 🚨 สถาปัตยกรรมระบบและเจาะลึกโมเดล: NLP-Post_Disasters

เอกสารฉบับนี้สรุปภาพรวมสถาปัตยกรรม การทำงานแบบ End-to-End (ทั้ง Offline และ Online) การทำงานของแต่ละโมเดล การปรับจูนค่าพารามิเตอร์ (Hyperparameter Tuning) และระบบประกันคุณภาพของโปรเจกต์ **Disaster Triage & Advisory Command Center (`NLP-Post_Disasters`)** โดยอ้างอิงค่าพารามิเตอร์และโค้ดจริงใน `src/` และ `web/`

---

## 1. ภาพรวมโปรเจกต์ (Project Overview & Problem Statement)

### ปัญหาและเป้าหมาย (Problem Statement)
ในช่วงเกิดภัยพิบัติ (เช่น แผ่นดินไหว น้ำท่วมฉับพลัน เพลิงไหม้) ข้อความแจ้งเหตุบนโซเชียลมีเดียหลั่งไหลเข้ามาจำนวนมากทั้งภาษาไทยและภาษาอังกฤษ การคัดกรองด้วยคนล้วนทำได้ช้าและอาจพลาดเหตุการณ์วิกฤตที่เกี่ยวข้องกับชีวิต ระบบจึงถูกออกแบบมาเพื่อ:
1. **จัดลำดับความเร่งด่วนอัตโนมัติ (Automated Triage):** จำแนกข้อความออกเป็น **4 ระดับความรุนแรง (`Critical`, `High`, `Medium`, `Low`)** ในระดับมิลลิวินาที
2. **ให้คำแนะนำรับมือที่อ้างอิงจากคู่มือจริง (Grounded RAG Advisory):** ค้นหาเนื้อหาจากคู่มือภัยพิบัติภาษาไทยใน `manuals/` แล้วสรุปเป็นแนวทางปฏิบัติที่เข้าใจง่ายด้วย LLM โดยลดโอกาสการแต่งคำตอบเอง (Hallucination)
3. **แนบเบอร์โทรฉุกเฉินอย่างแม่นยำ (Deterministic Safety):** แสดงเบอร์สายด่วนฉุกเฉินของไทย (`1784`, `1669`, `191`, `199`) แบบตายตัวเมื่อความรุนแรงเป็น `Critical` หรือ `High`

### การจัดกลุ่มชุดข้อมูล (CrisisBench -> 4 Severity Tiers)
ระบบใช้ชุดข้อมูล **CrisisBench (`crisis_datasets_benchmarks_v1.0`)** ทั้งชุดภาษาอังกฤษ (`event_aware_en`) และภาษาไทย (`event_aware_th`) โดยจัดกลุ่ม `class_label` เดิมทั้ง **11 คลาส** ออกเป็น **4 ระดับความรุนแรง** ใน [`src/preprocessing.py`](src/preprocessing.py):

| ระดับความรุนแรง (Severity) | `class_label` ใน CrisisBench | ความหมายเชิงปฏิบัติการ |
| :--- | :--- | :--- |
| **Critical** | `injured_or_dead_people`, `missing_and_found_people`, `requests_or_needs` | ผู้บาดเจ็บ/เสียชีวิต ผู้สูญหาย หรือคำร้องขอความช่วยเหลือเร่งด่วน |
| **High** | `infrastructure_and_utilities_damage`, `displaced_and_evacuations`, `response_efforts` | ความเสียหายต่อโครงสร้างพื้นฐาน การอพยพ หรือปฏิบัติการกู้ภัย |
| **Medium** | `caution_and_advice`, `donation_and_volunteering`, `affected_individual` | คำเตือน/ข้อควรระวัง การรับบริจาค อาสาสมัคร หรือผลกระทบทั่วไป |
| **Low** | `not_humanitarian`, `sympathy_and_support` | ข้อความทั่วไป หรือการแสดงความเห็นใจที่ไม่มีความเร่งด่วน |

**ขนาดชุดข้อมูลรวม 2 ภาษา (EN + TH หลังหัก ID ที่ซ้ำระหว่าง `train` และ `dev`):**
- **Train Set:** `122,470` ข้อความ (EN + TH)
- **Dev / Validation Set:** `17,912` ข้อความ (ใช้ปรับจูนโมเดลทั้งหมด 36 รูปแบบ)
- **Test Set:** `34,730` ข้อความ (`17,365` EN + `17,365` TH ใช้ประเมินผลสุดท้ายเท่านั้น)

### เหตุผลที่ออกแบบเป็น Hybrid Architecture (Classical ML + RAG + LLM)
- **ความเร็วและความเสถียรในการคัดกรอง:** ใช้ `TF-IDF (Word + Subword)` + `LinearSVC` ในการจำแนกระดับความรุนแรง ทำให้ได้ผลลัพธ์ภายในไม่กี่มิลลิวินาที และยังทำงานได้ 100% แม้ไม่มีอินเทอร์เน็ตหรือ Gemini API ล่ม
- **ความแม่นยำของข้อมูลอ้างอิง:** ใช้ `FAISS` + Multilingual Embeddings ค้นหาเฉพาะส่วนที่เกี่ยวข้องจากคู่มือ PDF จริง แล้วส่งให้ `Google Gemini` สรุปเป็นภาษาไทยที่อ่านง่าย

---

## 2. สถาปัตยกรรมระบบทั้งหมด (System Architecture)

ระบบแบ่งออกเป็น **2 Pipeline หลัก** ได้แก่ **Offline Pipeline** (เตรียมโมเดลและฐานข้อมูลเวกเตอร์) และ **Online Serving Pipeline** (ให้บริการผ่าน FastAPI + SSE Streaming UI):

```mermaid
flowchart TB
    subgraph OFF_ML["Offline ML Training Pipeline (src/train.py & src/features.py)"]
        D1["CrisisBench TSV (EN + TH)"] --> P1["Raw Text + map_severity()"]
        P1 --> V1["FeatureUnion (Word/Subword preprocessor=clean_text + Raw 18 Engineered = 55,018 dims)"]
        V1 --> M1["LinearSVC (class_weight='balanced')"]
        M1 --> J1["Saved Artifacts (best_svm_model.joblib, best_vectorizer.joblib)"]
    end

    subgraph OFF_RAG["Offline RAG Indexing Pipeline (src/index_builder.py)"]
        D2["PDF Manuals (manuals/*.pdf)"] --> E1["PyPDFLoader + Gemini OCR Fallback"]
        E1 --> R1["Thai Text Repair (repair_thai_pdf_text: PUA & Sara Am)"]
        R1 --> C1["RecursiveCharacterTextSplitter (chunk_size=600, overlap=80)"]
        C1 --> E2["Multilingual Embeddings (paraphrase-multilingual-MiniLM-L12-v2)"]
        E2 --> F1["FAISS Index (faiss_disaster_index/index.faiss, index.pkl)"]
    end

    subgraph ON_SERVE["Online Serving Pipeline (app.py + src/server.py + web/)"]
        U["Browser UI (web/index.html, app.js)"] -->|"POST /api/analyze/stream (SSE)"| API["FastAPI Server (src/server.py)"]
        API -->|"Stage 1"| SVM["DisasterSeverityClassifier + OOV Check (src/classifier.py)"]
        SVM -->|"Critical / High"| EC["Deterministic Hotlines (src/emergency_contacts.py)"]
        API -->|"Stage 2"| RET["FAISS Similarity Search (k=3, src/rag.py)"]
        RET -->|"Stage 3"| LLM["Gemini 3.5 Flash Lite Semantic Verifier + Advice"]
        SVM -->|"SSE stage: svm"| U
        RET -->|"SSE stage: faiss"| U
        LLM -->|"SSE stage: done"| U
        EC --> U
    end

    J1 -.->|"Loaded at startup"| SVM
    F1 -.->|"Lazy background warmup"| RET
```

### สรุปโครงสร้างโมดูลทั้งหมดในโปรเจกต์

| ไฟล์ / โฟลเดอร์ | บทบาทและหน้าที่หลัก |
| :--- | :--- |
| `src/config.py` | ศูนย์กลางค่าคงที่ Path (`MODEL_PATH`, `FAISS_INDEX_DIR`, `WEB_DIR`, ฯลฯ), `DEFAULT_GEMINI_MODEL`, `FALLBACK_GEMINI_MODELS`, `MAX_TEXT_LENGTH=5000`, `load_env()`, `configure_logging()` |
| `src/preprocessing.py` | `clean_text()`, `SEVERITY_MAP`, `map_severity()`, `resolve_dataset_dir()`, `load_dataset_splits()` (ตัด `train`/`dev` ID ที่ซ้ำออก) |
| `src/features.py` | `DisasterFeatureExtractor` (18 bilingual engineered features + `MaxAbsScaler`) และ `build_feature_union()` (`55,018` มิติ) |
| `src/train.py` | CLI สำหรับฝึกสอน `FeatureUnion` + `CalibratedClassifierCV(LinearSVC)` พร้อม Natural Thai Augmentation (`--augment-thai`) และบันทึก ECE/Brier/Confusion Matrix |
| `src/classifier.py` | `DisasterSeverityClassifier` โหลด `.joblib`, รองรับ `CalibratedClassifierCV` (`predict_proba`), และตรวจจับ OOV (`matched_features`, `low_confidence`) |
| `src/index_builder.py` | CLI สร้างฐานข้อมูล FAISS (`716` chunks, **`0` `\ufffd`**) พร้อม `disaster_type` metadata และ `--preserve-existing-ocr` |
| `src/hybrid_retriever.py` | `HybridManualRetriever` ผสาน BM25 2 ภาษา + Dense FAISS ด้วย RRF (`k_rrf=60`) + Disaster-Type Metadata Boost (`1.6x`) + Optional `BAAI/bge-reranker-v2-m3` |
| `src/rag.py` | `DisasterAdvisor` รวม Calibrated SVM + Lazy Background FAISS Warmup + `HybridManualRetriever` + Hybrid Gemini Semantic Verifier + `analyze_stream()` (SSE) |
| `src/benchmark_gpu.py` | CLI สำหรับรัน Colab/GPU Benchmark (`MiniLM + 18 FE + XGBoost GPU` และ `Fine-tuned xlm-roberta-base GPU BF16`) |
| `src/eval_edge_cases.py` | CLI ประเมินชุดทดสอบ 20 Weird Thai Edge Cases (`python -m src.eval_edge_cases [--hybrid]`) -> `experiments/edge_case_results.json` |
| `src/eval_rag.py` | CLI ประเมินคุณภาพการค้นคืน FAISS RAG (`Hit@3` และ `MRR` บน 12 คำถามมาตรฐาน) -> `experiments/rag_eval_results.json` |
| `GPU_Model_Benchmark_Colab.ipynb` | Notebook พร้อมรันบน Google Colab (T4/L4/A100) เพื่อสร้างผลเปรียบเทียบ `experiments/gpu_benchmark_results.json` |
| `requirements-gpu.txt` | รายการแพ็กเกจเสริมสำหรับ GPU Benchmark และ LightGBM (`torch`, `transformers`, `xgboost`, `lightgbm`, `accelerate`, `matplotlib`) |
| `src/emergency_contacts.py` | `THAI_EMERGENCY_CONTACTS`, `get_emergency_contacts_list()`, `get_emergency_contacts()` (`1784`, `1669`, `191`, `199`) |
| `src/server.py` | FastAPI app ให้บริการ `web/`, `PRESENTATION.html` (`/presentation`), CORSMiddleware และ Endpoints (`/api/health`, `/api/examples`, `/api/classify`, `/api/analyze`, `/api/analyze/stream` พร้อม SSE `error` guard) และ Pydantic Validation |
| `app.py` | CLI Launcher (`uvicorn`) รองรับ Auto-venv Delegation (`.venv`/`venv` ผ่าน `find_spec`), Proxy-bypassed Localhost Health Probe, `--host`, `--port`, `--no-browser`, `--reload` และเปิดเบราว์เซอร์อัตโนมัติ |
| `web/index.html`, `styles.css`, `app.js` | Custom Web UI (Light/Dark mode, 3-stage SSE Stepper, `AbortController`, SSE `error` handling, auto-expand `#docs-details` เมื่อ Gemini ล้มเหลว, XSS-escaped Markdown, LocalStorage History) |
| `PRESENTATION.html` | หน้า Interactive Showcase & Benchmark Presentation สำหรับนำเสนอโปรเจกต์ (เปิดได้ทั้งผ่าน `/presentation` และ `file://`) |
| `dvc.yaml`, `.dvc/config`, `DATA_GOVERNANCE.md` | DVC 4-stage reproducible pipeline (`train_classifier`, `build_faiss_index`, `eval_rag`, `eval_edge_cases`) และสคริปต์ย้ายไฟล์ขนาดใหญ่ `scripts/migrate_to_dvc.ps1` |
| `tests/*.py` | ชุดทดสอบ Unit Tests (`test_preprocessing`: 5, `test_features`: 3, `test_classifier`: 7, `test_config_and_index`: 8, `test_emergency_contacts`: 3, `test_hybrid_retriever`: 3, `test_rag`: 10), API Tests (`test_api`: 15) และ Live Server SIT (`test_sit`: 8) — **รวม 62 tests จาก 9 ไฟล์** |

---

## 3. Flow การทำงานแบบเจาะลึก (End-to-End Runtime Flow)

เมื่อผู้ใช้พิมพ์ข้อความและกด **"วิเคราะห์"** บนหน้าเว็บ ระบบทำงานแบบ **Real-Time 3-Stage SSE Streaming (`POST /api/analyze/stream`)** เพื่อให้ผู้ใช้เห็นระดับความรุนแรงและเบอร์ฉุกเฉินทันทีภายในไม่กี่มิลลิวินาที โดยไม่ต้องรอขั้นตอนค้นหาคู่มือและสรุปด้วย Gemini:

```mermaid
sequenceDiagram
    autonumber
    participant B as "Browser UI (web/app.js)"
    participant F as "FastAPI (src/server.py)"
    participant S as "SVM Classifier (src/classifier.py)"
    participant V as "FAISS Store (src/rag.py)"
    participant G as "Google Gemini API"

    B->>F: "POST /api/analyze/stream {text, k=3}"
    F->>S: "classifier.predict(text)"
    S-->>F: "severity, probabilities, matched_features, low_confidence, emergency_contacts"
    F-->>B: "SSE Event -> stage: 'svm' (แสดง Badge + Score Bars + OOV/Low-Confidence + เบอร์ฉุกเฉินทันที)"

    F->>V: "ensure_index_loaded() & similarity_search(text, k)"
    alt "FAISS index พร้อมใช้งาน"
        V-->>F: "retrieved_docs (Top-k manual chunks)"
    else "FAISS index โหลดไม่สำเร็จ / ไม่มีแคช"
        V-->>F: "retrieved_docs = [], faiss_error (Graceful Degradation)"
    end
    F-->>B: "SSE Event -> stage: 'faiss' (แสดงรายการเอกสารอ้างอิงจากคู่มือ)"

    F->>G: "_ask_gemini(PROMPT_TEMPLATE JSON Semantic Verifier)"
    alt "Gemini สำเร็จ"
        G-->>F: "verified_severity, override_reason, advice (อัปเดตเบอร์ฉุกเฉินตาม verified_severity)"
    else "404 NOT_FOUND"
        F->>G: "Auto-fallback -> gemini-3.5-flash / gemini-2.5-flash"
    else "Missing/Placeholder Key / Auth / Network / Timeout / Exhausted 404"
        F-->>F: "Fast-fail ทันที (ไม่ sleep): gemini_ok=False, gemini_error (คงผล SVM & เบอร์ฉุกเฉินเดิม)"
    end
    F-->>B: "SSE Event -> stage: 'done' (แสดงผลสุดท้าย + override banner + กาง #docs-details อัตโนมัติหาก gemini_ok=False)"
```

### อธิบายการทำงานทีละขั้น ("ระบบคิดยังไง")
1. **ตรวจสอบความถูกต้องของ Input:** `AnalyzeRequest` ใน `src/server.py` ตรวจว่า `text` ต้องไม่ว่างเปล่าและยาวไม่เกิน `MAX_TEXT_LENGTH = 5000` ตัวอักษร และ `k` ต้องอยู่ระหว่าง `1` ถึง `10`
2. **Stage 1 — ประเมินความรุนแรงทันที + ตรวจจับ OOV (SVM):** ส่ง **raw post text** เข้าสู่ `best_vectorizer.joblib` (`FeatureUnion` `55,018` มิติ) โดยตรง — สาขา `word` (`20,000` มิติ) และ `subword` (`35,000` มิติ) จะเรียก `preprocessor=clean_text` ภายในโดยอัตโนมัติ ขณะที่สาขา `engineered` (`DisasterFeatureExtractor` + `MaxAbsScaler`, `18` ฟีเจอร์) ประมวลผลบนข้อความดิบ (raw text) เพื่อรักษาเครื่องหมาย `!`, `?`, ตัวพิมพ์ใหญ่ และ `#hashtag` -> ทำนายด้วย `best_svm_model.joblib` -> คำนวณ `probabilities` ด้วย Softmax พร้อมนับ `matched_features` (`word` + `subword`) และประเมิน `low_confidence` (`matched_total < 15` หรือ `matched_word == 0` หรือ `top_prob < 0.55`) -> หากผลเป็น `Critical` หรือ `High` จะดึงเบอร์ฉุกเฉินส่งกลับให้ UI ทันทีผ่าน SSE `stage: "svm"`
3. **Stage 2 — ค้นหาคู่มือที่เกี่ยวข้อง (FAISS):** เรียก `ensure_index_loaded()` (รอหาก Background Warmup กำลังทำงานอยู่ และใช้ `_index_load_lock` ป้องกันการโหลดซ้อนกันเมื่อเรียกพร้อมกันหลาย Request) แล้วทำ Similarity Search หา `k` ย่อหน้าที่ใกล้เคียงที่สุดจาก `faiss_disaster_index/` ส่งกลับผ่าน SSE `stage: "faiss"` (หากโหลดไม่สำเร็จ ระบบจะไม่ล่ม แต่จะแนบ `faiss_error` และดำเนินการต่อ)
4. **Stage 3 — ตรวจสอบความหมายเชิงลึกและสรุปคำแนะนำภาษาไทย (Hybrid Gemini Semantic Verifier):** นำ `severity` เบื้องต้น, `news_text` (คัดกรอง `</?user_post>` แบบ case-insensitive เพื่อกัน tag breakout) และ `manual_context` ใส่ลงใน `PROMPT_TEMPLATE` เพื่อสั่งให้ Gemini คืนค่า JSON (`verified_severity`, `override_reason`, `advice`) ช่วยจับประโยคปฏิเสธ คำเปรียบเปรย ภัยพิบัติหายาก (OOV) และเกณฑ์ `Medium` พร้อมอัปเดต `emergency_contacts` ตาม `verified_severity` (หาก JSON parse ไม่ผ่านจะ Fallback เป็น Plain-text โดยไม่ Error; หากออฟไลน์/ไม่มีคีย์/ใช้ placeholder key/ถูกจำกัดสิทธิ์ 400/401/403/429 หรือ 404 ครบทุกโมเดลสำรอง จะ Fast-fail ทันทีโดยไม่ sleep) แล้วส่งผลลัพธ์สุดท้ายผ่าน SSE `stage: "done"` (และฝั่ง `web/app.js` จะเปิดกาง `#docs-details` ให้อัตโนมัติเมื่อ `gemini_ok === false` และมีเอกสารคู่มือที่ค้นคืนได้ ส่วนกรณีเกิด Exception ไม่คาดคิดกลางสตรีม `src/server.py` จะส่ง `stage: "error"` เพื่อแสดงปุ่มลองใหม่บน UI อย่างชัดเจน)

---

## 4. เจาะลึกโมเดล วิธีการทำงาน และการปรับค่าพารามิเตอร์ (Models, Mechanics & Tuning)

### Stage 0: การเตรียมข้อความและการจัดการป้ายกำกับ (`src/preprocessing.py`)
ฟังก์ชัน `clean_text(text)` ถูกออกแบบให้รองรับข้อความโซเชียลมีเดีย **2 ภาษา (EN + TH)** โดย:
1. แปลงเป็นตัวพิมพ์เล็ก (`str(text).lower()`)
2. ลบ URL (`http\S+|www\S+|https\S+`)
3. ลบ `@mentions` ทั้งชื่อภาษาอังกฤษและภาษาไทย (`\@[\w\u0E00-\u0E7F]+`)
4. **คงคำในแฮชแท็กไว้** โดยลบเฉพาะเครื่องหมาย `#` (`cleaned.replace("#", "")`) เพื่อให้คำสำคัญอย่าง `#น้ำท่วม` หรือ `#earthquake` ยังคงอยู่ในข้อความ
5. ลบเครื่องหมายวรรคตอนแต่ **คงตัวอักษร สระ และวรรณยุกต์ภาษาไทย (`\u0E00-\u0E7F`)** ไว้ (`[^\w\s\u0E00-\u0E7F]`) และยุบช่องว่างซ้ำ (`\s+`)

ด้านป้ายกำกับ `map_severity(label)` ใช้ `SEVERITY_MAP` แบบ Strict — หากพบค่า `None`, `NaN` หรือคลาสที่ไม่รู้จัก จะยก `ValueError` ทันที (ไม่ปัดเป็น `Low` โดยเงียบ) และใน `load_dataset_splits()` จะกรอง `id` ใน `dev_en` / `dev_th` ที่ซ้ำกับ `train_en` / `train_th` ออกเพื่อป้องกัน Data Leakage

---

### Stage 1: การสกัดฟีเจอร์ (`FeatureUnion` TF-IDF + 18 Engineered Features) และการจำแนกความรุนแรง (`LinearSVC`)

#### 1.1 สถาปัตยกรรม Feature Extraction (`src/features.py` & `src/train.py`)
ใช้ `build_feature_union()` ผสานเวกเตอร์ TF-IDF สองระดับเข้ากับ **18 Bilingual Engineered Features** (`DisasterFeatureExtractor` + `MaxAbsScaler`) โดยส่ง **raw text** เข้าสู่ `FeatureUnion` เพื่อให้สาย `word`/`subword` ทำ `preprocessor=clean_text` ส่วนสาย `engineered` ได้เห็นเครื่องหมายและตัวพิมพ์ใหญ่จริงครบทุกฟีเจอร์:
- **Word-level `TfidfVectorizer`:**
  - `analyzer="word"`, `preprocessor=clean_text`, `ngram_range=(1, 3)`, `max_features=20000`, `sublinear_tf=True`
  - **ไม่ใช้ `stop_words='english'`** เพื่อรักษาความสมบูรณ์ของข้อความผสม 2 ภาษา
  - จับบริบทคำและวลีภาษาอังกฤษได้แม่นยำ (เช่น `flash flood`, `trapped inside`, `gas leak`)
- **Subword-level `TfidfVectorizer`:**
  - `analyzer="char_wb"`, `preprocessor=clean_text`, `ngram_range=(3, 5)`, `max_features=35000`, `sublinear_tf=True`
  - หั่นอักขระย่อยขนาด 3–5 ตัวอักษรภายในขอบเขตคำ ช่วยแก้ปัญหา **ภาษาไทยไม่มีการเว้นวรรค** รวมถึงคำสะกดผิดและคำย่อบนโซเชียลมีเดีย
- **18 Bilingual Engineered Features (`DisasterFeatureExtractor` + `MaxAbsScaler` บน Raw Text):**
  - เชิงโครงสร้าง (8 ฟีเจอร์): `log_char_len`, `log_word_count`, `thai_ratio`, `digit_count`, `excl_count`, `quest_count`, `upper_ratio`, `hashtag_count`
  - คลังคำ 2 ภาษา (5 ฟีเจอร์): `critical_cues`, `high_cues`, `medium_cues`, `negation_cues`, `metaphor_cues`
  - ตัวคูณปฏิเสธและสุทธิ (5 ฟีเจอร์): `critical_x_negation`, `high_x_negation`, `net_critical`, `net_high`, `net_medium`
- **ผลรวมฟีเจอร์:** `20,000 + 35,000 + 18 = 55,018` มิติ (Sparse Matrix)

#### 1.2 โมเดล `LinearSVC`, Softmax และการตรวจจับ OOV (`src/train.py` & `src/classifier.py`)
- **Hyperparameters ของ `LinearSVC`:**
  - `dual="auto"`, `max_iter=2000`, `tol=1e-4`, `class_weight="balanced"`, `random_state=42`
- **เหตุผลที่เลือก `LinearSVC`:** ข้อมูล TF-IDF เป็น High-Dimensional Sparse Vector (`55,018` มิติ) ซึ่ง Linear SVM หาเส้นแบ่ง Hyperplane ได้แม่นยำและเร็วกว่าโมเดล Tree-based (เช่น Random Forest) อย่างชัดเจน
- **การคำนวณ `probabilities` และ `low_confidence` (`src/classifier.py`):**
  - แปลง `decision_function(features)[0]` ผ่าน `_softmax()` เพื่อส่งออกเป็นสัดส่วนความมั่นใจ
  - นับ `matched_features` (`word`, `subword`, `total`) และคำนวณธง `low_confidence = (matched_total < 15) or (matched_word == 0) or (top_prob < 0.55)` เพื่อแจ้งเตือนกรณีข้อความอยู่นอกชุดข้อมูลฝึก (OOV)

#### 1.3 การปรับจูนพารามิเตอร์และผลเปรียบเทียบ (Baseline vs. Feature Engineering)
ทีมได้ทดลองเปรียบเทียบ **36 รูปแบบ** บน **Dev Set (`17,912` ข้อความ — ไม่แตะต้อง Test Set เพื่อป้องกัน Leakage)** โดยแปรผัน 3 โมเดล (`Logistic Regression`, `LinearSVC`, `Random Forest`) × 4 ขนาด `max_features` (`5,000`–`20,000`) × 3 รูปแบบตัดคำ (`Word`, `Subword`, `Word+Subword`):

**ผลลัพธ์เปรียบเทียบบน Dev Set (`17,912` ข้อความ, Cell 8):**

| Model | Max Features | Acc (Word) | F1-Macro (Word) | Acc (Subword) | F1-Macro (Subword) | Acc (Word+Subword) | F1-Macro (Word+Subword) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 15,000 | 0.8163 | 0.7215 | 0.8211 | 0.7300 | 0.8389 | 0.7507 |
| **SVM (`LinearSVC`)** | **15,000** | **0.8310** | **0.7294** | **0.8436** | **0.7510** | **0.8444** | **0.7478** |
| Random Forest | 15,000 | 0.7138 | 0.5964 | 0.7709 | 0.6635 | 0.7583 | 0.6558 |
| Logistic Regression | 20,000 | 0.8189 | 0.7251 | 0.8236 | 0.7328 | 0.8407 | 0.7522 |
| **SVM (`LinearSVC`)** | **20,000** | **0.8311** | **0.7291** | **0.8447** | **0.7522** | **0.8457** | **0.7504** |

**เปรียบเทียบ Baseline SVM vs. Calibrated Feature-Engineered `LinearSVC` (`55,018` มิติ + `thai_natural_augmentation.tsv`):**
- **Baseline SVM (TF-IDF Word 15k + Subword 30k):** Test Set Accuracy **`0.8440`**, Macro-F1 **`0.7479`**
- **Calibrated FE + `LinearSVC` (`CalibratedClassifierCV(method="sigmoid", cv=3)` + 190 natural Thai posts, `experiments/svm_evaluation.json`):**
  - **Dev Set (`17,912` ข้อความ):** Accuracy **`84.89%` (`0.8489`)**, Macro-F1 **`0.7381`**, High F1 **`0.5330`**, ECE **`0.0371`**, Brier Score **`0.2252`**
  - **Test Set (`34,730` ข้อความ):** Accuracy **`84.49%` (`0.8449`)**, Macro-F1 **`0.7334`**, High F1 **`0.5252`**, ECE **`0.0343`**, Brier Score **`0.2285`**
  - **หมายเหตุ:** ตัวเลขชุดนี้วัด**หลังตัดชื่อเหตุการณ์ที่ไฟล์ `event_aware_*` เติมไว้หน้าข้อความ** (เช่น `None`, `earthquake`) และตัดข้อความซ้ำระหว่าง train กับ dev/test ซึ่งตรงกับข้อความที่ผู้ใช้พิมพ์จริง ตัวเลขเดิม (Test Macro-F1 `0.7561`) วัดแบบมีชื่อเหตุการณ์นำหน้าจึงสูงเกินจริง ถ้าวัดโมเดลเดิมด้วยข้อความจริง Critical recall เหลือ EN `0.635` / TH `0.673`; โมเดลปัจจุบัน (ตัดคำไทยด้วย PyThaiNLP) ได้ EN `0.764` / TH `0.713` — Baseline SVM, GPU benchmark และ Hybrid Verifier `18/20` ยังเป็นตัวเลขที่วัดด้วยวิธีเดิม เทียบตรงกับชุดนี้ไม่ได้

#### 1.4 เวิร์กโฟลว์การทดสอบบน GPU (`src/benchmark_gpu.py` & `GPU_Model_Benchmark_Colab.ipynb`)
เพื่อเปรียบเทียบโมเดล Classical ML + Feature Engineering กับโมเดล Deep Learning / Gradient Boosting ขนาดใหญ่ ทีมได้สร้างสคริปต์ `src/benchmark_gpu.py` และ Notebook `GPU_Model_Benchmark_Colab.ipynb` สำหรับรันบน **Google Colab GPU (T4 / L4 / A100)** โดยแบ่งเป็น 2 การทดลอง:
- **Experiment A (`MiniLM-L12-v2 + 18 FE + XGBoost GPU`):** ใช้ Dense Embedding 384 มิติจาก `paraphrase-multilingual-MiniLM-L12-v2` รวมกับ 18 Engineered Features (`402` มิติ) แล้วฝึก `XGBClassifier(tree_method="hist", device="cuda", n_estimators=400, max_depth=8, learning_rate=0.08)` — ผลบน **Tesla T4** (`experiments/gpu_benchmark_results.json`): Dev Acc **`0.8654`** / Macro-F1 **`0.7844`**, Test Acc **`0.8627`** / Macro-F1 **`0.7801`**, Edge Cases **`7/20 (35.0%)`** (`129.33s` train, `24.81 ms` latency)
- **Experiment B (`Fine-tuned xlm-roberta-base GPU BF16`):** Fine-tune โมเดล Transformer 2 ภาษาด้วย `torch.amp.autocast("cuda", dtype=torch.bfloat16)` (`batch_size=64`, `max_length=96`, `lr=2e-5`, `epochs=2`, Class-weighted `CrossEntropyLoss`) — ผลบน **Tesla T4** (`experiments/gpu_benchmark_results.json`): Dev Acc **`0.8456`** / Macro-F1 **`0.7866`**, Test Acc **`0.8447`** / Macro-F1 **`0.7865`**, Edge Cases **`7/20 (35.0%)`** (`4,658.7s` train, `17.88 ms` latency; ขณะที่ Production ยังคงใช้โมเดล Hybrid ขนาด ~3 MB เพื่อความเร็ว, Edge Cases สูงกว่า และไม่ต้องพึ่ง GPU)

---

### Stage 2: การสร้างดัชนีและการค้นคืนคู่มือ (`src/index_builder.py` & `src/rag.py`)
1. **การอ่าน PDF และระบบซ่อมภาษาไทย:**
   - อ่านไฟล์ PDF จาก `manuals/` ด้วย `PyPDFLoader` และตรวจสอบความสมบูรณ์ด้วย `is_readable_text()` (ต้องมีอักขระไทย ≥ 25 ตัว หรือคำอังกฤษ ≥ 15 คำ และมีหน้าที่อ่านได้ ≥ 30% ของเอกสาร)
   - หากเป็นไฟล์ภาพสแกน (เช่น `manuals/คู่มือเอาตัวรอดแผ่นดินไหว.pdf`) จะสลับไปใช้ **Gemini Multimodal OCR (`extract_pdf_with_gemini_ocr`)** โดยลอง `get_default_gemini_model()` ตามด้วย `FALLBACK_GEMINI_MODELS` (`("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash")`, แบบไม่ซ้ำ) และมีตัวป้องกันไม่ให้เขียนทับดัชนีเดิม: หากมี PDF ที่อ่าน/OCR ไม่สำเร็จ (`failed_pdfs`), `build_faiss_index()` จะยก `RuntimeError` ก่อน `save_local()` เว้นแต่จะส่ง `--allow-partial` (`allow_partial=True`)
   - ข้อความทั้งหมดผ่าน `repair_thai_pdf_text()` เพื่อแปลงรหัส **Thai PUA (`\uf700`–`\uf71a`)** จากฟอนต์ไทยรุ่นเก่า, ทำ `unicodedata.normalize("NFKC", ...)`, และซ่อมสระอำ (`\ufffdา`, `\u0e4dา`) ให้เป็นข้อความภาษาไทยมาตรฐาน
2. **การตัดแบ่งเนื้อหา (Chunking):**
   - ใช้ `RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80, separators=["\n\n", "\n", " ", ""])`
3. **Embedding & Hybrid Vector Search (`src/hybrid_retriever.py`):**
   - โมเดลแปลงเวกเตอร์: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` จัดเก็บใน `FAISS` (`faiss_disaster_index/`: **`716` chunks, `0` `\ufffd` chars**, ระบุ `disaster_type` metadata ครบทั้ง `earthquake`, `fire`, `flood`, `general`)
   - **Hybrid Retrieval (`HybridManualRetriever`):** ผสาน Dense FAISS (`k_dense = max(20, k*6)`) กับ Pure-Python Bilingual **BM25** (`k_bm25 = max(20, k*6)`) ด้วย **Reciprocal Rank Fusion (RRF, `k_rrf = 60`)** + **Disaster-Type Metadata Boost (`1.6x`)** เมื่อ `detect_disaster_type(query)` ตรงกับประเภทคู่มือ และรองรับ **Optional Cross-Encoder Reranker** (`BAAI/bge-reranker-v2-m3` เมื่อ `ENABLE_RERANKER=1`)
   - ผลการประเมินด้วย `src/eval_rag.py` (12 คำถาม 2 ภาษา, `k=3`, `experiments/rag_eval_results.json`) ได้ **`Hit@3 = 91.67%` (`0.9167`, 11/12)** และ **`MRR = 0.9167`** (เพิ่มขึ้นจาก Dense-only `0.6667` / `0.5000`)
   - **Lazy Background Warmup & Thread-Safe Single Load:** ใน `src/server.py` (lifespan) เรียก `advisor.warmup_async()` เพื่อโหลดโมเดล Embedding และ FAISS ใน Background Thread ทำให้เซิร์ฟเวอร์เปิดพร้อมรับ Request ได้ทันทีภายใน < 1 วินาที (สามารถข้ามได้ด้วย `DISABLE_FAISS_WARMUP=1` สำหรับการทดสอบ) และ `ensure_index_loaded()` ใช้ `self._index_load_lock` แยกต่างหากเพื่อป้องกันการโหลดดัชนีซ้ำซ้อนเมื่อมี Request เข้ามาพร้อมกัน

---

### Stage 3: Hybrid Semantic Severity Verifier, คำแนะนำ และความปลอดภัยเชิงกำหนด (`src/rag.py` & `src/emergency_contacts.py`)
1. **Hybrid Gemini 3.5 Flash Lite Semantic Severity Verifier (`src/rag.py`):**
   - ใช้ `ChatGoogleGenerativeAI` โดยตั้งค่าเริ่มต้น `get_default_gemini_model()` (`"gemini-3.5-flash-lite"`, ปรับเปลี่ยนได้ผ่าน `GEMINI_MODEL` พร้อม strip ช่องว่าง) และ normalize `GEMINI_API_KEY` (ให้ค่าว่างหรือ placeholder เช่น `your_gemini_api_key_here` เป็น `None` เพื่อไม่ให้ `/api/health` รายงานผิดพลาด) พร้อม `timeout=30`, **`max_retries=0`** บน Client (เพื่อให้ `_ask_gemini()` ควบคุม backoff เองไม่ซ้อน retry), **Fast-fail ทันทีโดยไม่ sleep** บน `429`/`RESOURCE_EXHAUSTED`, auth/bad-request (`400`/`401`/`403`/`PERMISSION_DENIED`/`API_KEY_INVALID`), network/DNS/timeout (`ConnectionError`, `TimeoutError`, `socket.gaierror`, `504`, `DEADLINE_EXCEEDED`), และ `404`/`NOT_FOUND` บนโมเดลสำรองตัวสุดท้าย รวมถึง **Thread-safe `self._llms` cache** ภายใต้ `self._lock` สำหรับ Automatic `404`/`NOT_FOUND` Fallback (`FALLBACK_GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash")`)
   - **Prompt-Injection Isolation & Structured JSON (`PROMPT_TEMPLATE` + `_parse_gemini_json`):** ล้อมข้อความผู้ใช้ด้วย `<user_post>\n{news_text}\n</user_post>` (และแทนที่แท็ก `</?user_post>` ในข้อมูลผู้ใช้แบบ case-insensitive ก่อนจัดรูปแบบ prompt) พร้อมคำสั่งห้ามทำตามคำสั่งแฝงที่พยายามเปลี่ยน JSON/ระดับความรุนแรง และคืนค่า `verified_severity`, `override_reason`, `advice` ตามกติกาชัดเจน:
     - ประโยคปฏิเสธ / ข่าวลวง / แจ้งเตือนผิดพลาด → `Low`
     - คำเปรียบเปรย / สแลงที่ไม่ใช่ภัยพิบัติจริง → `Low`
     - ภัยพิบัติหายาก / OOV ที่คุกคามชีวิตโดยนัย → `Critical` หรือ `High`
     - การเปิดรับบริจาค อาสาสมัคร ถุงยังชีพ ศูนย์พักพิง (ไม่มีผู้ติดค้าง) → `Medium` (Explicit `Medium` Rubric)
   - **ผลทดสอบ 20 Weird Thai Edge Cases (`src/eval_edge_cases.py`):** โมเดล Production **FE + SVM (18/18 raw-text features)** ทำความแม่นยำได้ **`14/20 (70.0%)` (รวมกฎความปลอดภัย)** (`experiments/edge_case_results.json`, เพิ่มขึ้นจาก Baseline SVM `8/20 (40%)`) และเมื่อเปิดใช้งาน **Hybrid Semantic Verifier (`--hybrid`)** ร่วมกับ `GEMINI_API_KEY` ที่พร้อมใช้งาน ความแม่นยำใน benchmark เพิ่มขึ้นเป็น **`18/20 (90%)`** (หมายเหตุ: ไฟล์ `experiments/edge_case_results.json` ปัจจุบันบันทึกผล `SVM-only = 10/20 (50.0%)` โดยมี `hybrid_enabled: false`) พร้อม Plain-text Fallback หาก JSON parse ไม่สำเร็จ รวมถึงอัปเดตเบอร์ฉุกเฉินตาม `verified_severity` อัตโนมัติ
2. **Deterministic Emergency Hotlines (`src/emergency_contacts.py`):**
   - แทนที่จะให้ LLM ท่องจำเบอร์โทรฉุกเฉิน (ซึ่งเสี่ยงต่อการ Hallucinate เบอร์ผิด) ระบบใช้วิธี Inject เบอร์โทรฉุกเฉินที่ตรวจสอบแล้วแบบตายตัวเมื่อระดับความรุนแรงเป็น `Critical` หรือ `High` ได้แก่:
     - **`1784`** — ปภ. สายด่วนนิรภัย (กรมป้องกันและบรรเทาสาธารณภัย)
     - **`1669`** — การแพทย์ฉุกเฉิน (สถาบันการแพทย์ฉุกเฉินแห่งชาติ)
     - **`191`** — เหตุด่วนเหตุร้าย (สำนักงานตำรวจแห่งชาติ)
     - **`199`** — ดับเพลิงและกู้ภัย (สำนักป้องกันและบรรเทาสาธารณภัย)

---

## 5. การทดสอบและประกันคุณภาพ (Testing Strategy — Unit, API, SIT & Eval)

ระบบมีชุดทดสอบอัตโนมัติใน `tests/` **รวมทั้งหมด 62 tests จาก 9 ไฟล์ทดสอบ** (ตัวรันหลักคือ `.\run.bat --test`, `.\run.ps1 -Test` หรือ `python -W error -m unittest discover -s tests -v`; และสามารถรันด้วย `python -m pytest -v tests` เป็นทางเลือกหากติดตั้ง `pytest` เพิ่มเติม — ทั้งนี้ไม่ได้ติดตั้ง `pytest` ใน `venv\` โดยค่าเริ่มต้น) รวมถึงสคริปต์ประเมินผลเชิงวิชาการใน `src/` และ DVC pipeline (`dvc.yaml`, `DATA_GOVERNANCE.md`):

| ไฟล์ทดสอบ | จำนวน | ขอบเขตการทดสอบ |
| :--- | :---: | :--- |
| `tests/test_preprocessing.py` | 5 | ทดสอบ `clean_text` (URL, `@mentions`, คงคำ `#hashtag` ทั้ง EN/TH เช่น `#น้ำท่วม`, ช่องว่าง, `None`/`NaN`) และ `map_severity` (11 คลาส -> 4 ระดับ, ยก `ValueError` เมื่อเจอค่าว่าง/ไม่รู้จัก) |
| `tests/test_features.py` | 3 | ทดสอบ `DisasterFeatureExtractor` บน raw text (ยืนยัน `excl_count > 0`, `quest_count > 0`, `upper_ratio > 0`, `hashtag_count > 0`, `net_critical` ลดลงเมื่อเจอ negation/metaphor) และ `build_feature_union()` (`preprocessor=clean_text` ใน TF-IDF) |
| `tests/test_classifier.py` | 7 | ทดสอบการโหลด `.joblib` โดย **ต้องไม่มี Warning** (`scikit-learn==1.7.2`), `CalibratedClassifierCV` (`predict_proba` sum ~1.0), ความถูกต้องของการทำนาย EN/TH, การตรวจจับ OOV (`matched_features`, `low_confidence`), `FileNotFoundError`, `ValueError` และตรวจสอบ regression บน production `.joblib` (`_uses_raw_text_preprocessor() == True`) |
| `tests/test_config_and_index.py` | 8 | ทดสอบค่าคงที่ใน `src/config.py` (`DEFAULT_GEMINI_MODEL`, `get_default_gemini_model`, `FALLBACK_GEMINI_MODELS`, `MAX_TEXT_LENGTH`), `load_env()`, `resolve_embedding_model_path()`, `repair_thai_pdf_text()`, `is_readable_text()`, OCR model fallback และ `allow_partial=False` OCR-failure guard (ไม่เขียนทับ `output_dir`) |
| `tests/test_emergency_contacts.py` | 3 | ทดสอบ `get_emergency_contacts()` และ `get_emergency_contacts_list()` ว่าคืนเบอร์ฉุกเฉิน 4 หมายเลขสำหรับ `Critical`/`High` และคืนค่าว่างสำหรับ `Medium`/`Low` |
| `tests/test_hybrid_retriever.py` | 3 | ทดสอบ `infer_doc_disaster_type()`, `detect_disaster_type()`, การผสาน BM25 + Dense FAISS ด้วย RRF และ Disaster-Type Metadata Boost |
| `tests/test_rag.py` | 10 | ทดสอบ `_parse_gemini_json()`, `<user_post>` prompt isolation & case-insensitive tag neutralization, thread-safe `404` fallback ผ่าน `self._llms`, `429` fast-fail, fast-fail บน auth/bad-request (`400`/`401`/`403`/`API_KEY_INVALID`), final-`404` exhaustion, network/DNS/timeout errors, placeholder/`api_key=""` normalization และ concurrent `ensure_index_loaded()` |
| `tests/test_api.py` | 15 | ทดสอบ FastAPI `TestClient` ทุก Endpoint (`/`, `/api/health`, `/api/examples`, `/api/classify`, `/api/analyze`, `/api/analyze/stream`) รวมถึง SSE degraded stream, Semantic Override, Plain-text Fallback, Validation (`>5000` chars, `k` นอกช่วง `1..10`), placeholder/empty key `/api/health`, offline/missing-key SSE fallback และ SSE `stage: "error"` event |
| `tests/test_sit.py` | 8 | **System Integration Tests (SIT-01 ถึง SIT-08):** เปิด Live Server จริงด้วย `app.py` ผ่าน Subprocess เพื่อทดสอบ Readiness, Static Assets, Bilingual HTTP Classification, Validation, Examples Sweep, Graceful Degradation, SSE Streaming Events (`svm` -> `faiss` -> `done`) และ Concurrent Requests (8 Threads พร้อมกัน) |
