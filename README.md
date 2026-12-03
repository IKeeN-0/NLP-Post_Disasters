# 🚨 NLP-Post_Disasters: ระบบประเมินความรุนแรงโพสต์ภัยพิบัติและแนะนำแนวทางรับมืออัจฉริยะ

โปรเจกต์ด้านการประมวลผลภาษาธรรมชาติ (Natural Language Processing: NLP) สำหรับวิเคราะห์ข้อความหรือโพสต์รายงานสถานการณ์ภัยพิบัติ (**รองรับทั้งภาษาไทยและภาษาอังกฤษ**) เพื่อประเมินระดับความรุนแรงของเหตุการณ์โดยอัตโนมัติ พร้อมค้นหาข้อมูลจากคู่มือรับมือภัยพิบัติด้วยเทคนิค **RAG (Retrieval-Augmented Generation)** และสรุปแนวทางปฏิบัติที่เข้าใจง่ายเป็นภาษาไทยผ่าน **Google Gemini** โดยมีหน้าเว็บสำหรับทดลองใช้งานด้วย **Gradio**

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
   - ส่งต่อให้ **Google Gemini** (`gemini-3.1-flash-lite`) สรุปสถานการณ์และแนะนำขั้นตอนการเอาตัวรอดเป็นภาษาไทย โดยอ้างอิงจากคู่มือจริงและเน้นความปลอดภัยต่อชีวิตเป็นสำคัญในระดับ `Critical` และ `High`

4. **ส่วนติดต่อผู้ใช้งาน (Gradio Web UI)**
   - หน้าเว็บสำหรับพิมพ์ข้อความแจ้งเหตุภัยพิบัติ (พร้อมตัวอย่างข้อความทดสอบทั้งภาษาไทยและภาษาอังกฤษ) เพื่อดูระดับความรุนแรงและคำแนะนำได้ทันที

---

## 🔄 สถาปัตยกรรมและขั้นตอนการทำงาน (Pipeline)

```text
ข้อความแจ้งเหตุภัยพิบัติ (ไทย / อังกฤษ)
        │
        ├──▶ [1] Clean Text & TF-IDF (Word + Subword) ──▶ [2] SVM (LinearSVC) ──▶ ระดับความรุนแรง (Critical / High / Medium / Low)
        │
        └──▶ [3] Multilingual Embeddings ──▶ [4] FAISS Vector Search (Top-3 จากคู่มือ PDF)
                                                        │
                                                        ▼
                                            [5] Google Gemini (LLM)
                                                        │
                                                        ▼
                                     สรุปสถานการณ์ + แนวทางปฏิบัติเป็นภาษาไทย (แสดงผลผ่าน Gradio UI)
```

---

## 📁 โครงสร้างโปรเจกต์ (Project Structure)

```text
NLP-Post_Disasters/
├── Dataset/
│   └── crisis_datasets_benchmarks_v1.0/        # ชุดข้อมูล CrisisBench (.tsv)
│       └── data/
│           ├── all_data_en/                    # ข้อมูลรวมภาษาอังกฤษ (ใช้สำรวจใน explore_dataset.ipynb)
│           ├── event_aware_en/                 # ข้อมูลภาษาอังกฤษ (Train/Test) สำหรับฝึกสอนโมเดล
│           ├── event_aware_th/                 # ข้อมูลภาษาไทย (Train/Test) สำหรับฝึกสอนโมเดล
│           └── ...
├── manuals/                                    # เอกสารคู่มือรับมือภัยพิบัติ (PDF) สำหรับสร้างฐานข้อมูล RAG
│   ├── คู่มือรับมือทั้งหมด.pdf
│   ├── คู่มือเตรียมพร้อมรองรับสถานการณ์อุทกภัย.pdf
│   ├── คู่มือเอาตัวรอดแผ่นดินไหว.pdf
│   └── คู่มือเอาตัวรอดไฟไหม้.pdf
├── faiss_disaster_index/                       # ฐานข้อมูลเวกเตอร์ FAISS ที่สร้างจากคู่มือ PDF
│   ├── index.faiss
│   └── index.pkl
├── explore_dataset.ipynb                       # Notebook สำหรับสำรวจชุดข้อมูล CrisisBench เบื้องต้น
├── Severity_of_Posts_Concerning_Disasters.ipynb # Notebook หลักของระบบ (Preprocessing, Model Training, RAG, Gradio UI)
├── best_svm_model.joblib                       # โมเดล LinearSVC ที่ผ่านการฝึกสอนแล้ว
├── best_vectorizer.joblib                      # ตัวแปลงข้อความ TF-IDF ที่บันทึกไว้
├── .env                                        # ไฟล์เก็บตัวแปรสภาพแวดล้อม (GEMINI_API_KEY) *ไม่ถูกส่งขึ้น Git*
├── .gitignore
├── requirements.txt                            # รายการไลบรารีและแพ็กเกจที่จำเป็น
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

#### ตัวอย่างผลลัพธ์จากการทดลองเปรียบเทียบ (`max_features = 15,000` และ `20,000`)

| Model | Max Features | Acc (Word) | F1-Macro (Word) | Acc (Subword) | F1-Macro (Subword) | Acc (Word+Subword) | F1-Macro (Word+Subword) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 15,000 | 0.7860 | 0.6952 | 0.7983 | 0.7140 | 0.8212 | 0.7233 |
| **SVM (`LinearSVC`)** | **15,000** | **0.8104** | **0.7026** | **0.8306** | **0.7355** | **0.8301** | **0.7308** |
| Random Forest | 15,000 | 0.6560 | 0.5547 | 0.7329 | 0.6435 | 0.7248 | 0.6337 |
| **SVM (`LinearSVC`)** | **20,000** | **0.8124** | **0.7039** | **0.8329** | **0.7381** | **0.8308** | **0.7305** |

#### 1. เกณฑ์ที่ใช้อ้างอิงในการตัดสินใจ (Why F1-Macro?)
- ชุดข้อมูลภัยพิบัติมีปัญหา **Class Imbalance** อย่างชัดเจน (คลาส `Low` มีจำนวนมากที่สุด ขณะที่ `High` และ `Critical` มีจำนวนน้อยกว่ามาก)
- หากวัดผลด้วย **Accuracy** เพียงอย่างเดียว โมเดลที่เอนเอียงไปทายคลาส `Low` ก็อาจได้คะแนนรวมสูงแต่พลาดเหตุการณ์วิกฤต
- โปรเจกต์นี้จึงยึดค่า **F1-Macro** เป็นเกณฑ์หลักควบคู่กับ Accuracy เพราะให้ความสำคัญกับทุกคลาสเท่าเทียมกัน

#### 2. ทำไมถึงเลือกโมเดล SVM (`LinearSVC`)?
- **ทำคะแนน F1-Macro และ Accuracy สูงสุดทุกรอบการทดลอง:** `LinearSVC` ชนะทั้ง Logistic Regression และ Random Forest ในทุกช่วง `max_features` และทุกรูปแบบการตัดคำ
- **เหมาะกับข้อมูลข้อความมิติสูง (High-Dimensional Sparse Data):** เวกเตอร์จาก TF-IDF มีจำนวนมิติหลักหมื่นและมีค่าศูนย์จำนวนมาก ซึ่ง SVM มีจุดแข็งในการสร้างเส้นแบ่ง (Hyperplane) ในพื้นที่มิติสูง ทำให้แยกคลาสที่มีข้อมูลน้อย (`Critical`, `High`, `Medium`) ออกจากคลาส `Low` ได้ดีกว่าโมเดลกลุ่ม Tree-based อย่าง Random Forest
- **รองรับการถ่วงน้ำหนักคลาสและทำงานเร็ว:** การตั้งค่า `class_weight='balanced'` ช่วยเพิ่มน้ำหนักให้กับคลาสที่มีข้อมูลน้อย ลดโอกาสพลาดโพสต์วิกฤต และ `LinearSVC` ประมวลผลรวดเร็ว เหมาะกับการใช้งานแบบเรียลไทม์ร่วมกับ RAG

#### 3. TF-IDF คืออะไร และทำไมถึงใช้แบบผสมผสาน Word-level + Subword-level (`FeatureUnion`)?
- **TF-IDF (Term Frequency – Inverse Document Frequency) คืออะไร?**
  - คือเทคนิคทาง NLP สำหรับ **แปลงข้อความให้เป็นเวกเตอร์ตัวเลข** โดยคำนวณค่าน้ำหนักความสำคัญของแต่ละคำจาก 2 ส่วนคูณกัน (`TF × IDF`):
    - **TF (Term Frequency):** ความถี่ที่คำนั้นปรากฏในโพสต์ — ยิ่งปรากฏบ่อยในโพสต์ ยิ่งสื่อถึงเนื้อหาของโพสต์นั้น
    - **IDF (Inverse Document Frequency):** ความหายากของคำในชุดข้อมูลทั้งหมด — คำทั่วไปที่พบแทบทุกโพสต์ (เช่น `the`, `is`, `ที่`, `และ`) จะได้ค่าน้ำหนักต่ำ ส่วนคำเฉพาะทางภัยพิบัติ (เช่น `trapped`, `collapsed`, `แผ่นดินไหว`, `พังถล่ม`) จะได้ค่าน้ำหนักสูง ช่วยให้โมเดล SVM แยกแยะระดับความรุนแรงได้แม่นยำ
- **อิงจากผลเทียบ Word-level vs. Subword-level (`char_wb`):** จากตารางทดลองจะเห็นว่า **Subword-level (`char_wb`, n-gram 3–5)** ทำคะแนนได้สูงกว่า **Word-level** อย่างชัดเจนในทุกโมเดล (เช่น SVM ที่ `15,000` ฟีเจอร์: F1-Macro เพิ่มจาก `0.7026` เป็น `0.7355`)
- **ข้อจำกัดของ Word-level กับข้อความ 2 ภาษา:** ข้อความบนโซเชียลมีเดียมีคำสะกดผิด คำย่อ แฮชแท็ก และที่สำคัญคือ **ภาษาไทยไม่มีการเว้นวรรคระหว่างคำ** ทำให้ Word-level ที่แบ่งคำด้วยช่องว่างจับคำภาษาไทยได้ไม่ดีนัก ขณะที่ Subword (`char_wb`) หั่นข้อความเป็นชุดอักขระย่อย จึงจับรากศัพท์ คำภาษาไทยที่ติดกัน และคำสะกดผิดได้แม่นยำกว่า
- **เหตุผลที่ผสานทั้งคู่ด้วย `FeatureUnion` ในโมเดลจริง (ส่วนที่ 2.3):**
  - **Word-level (`ngram=(1, 3)`, `max_features=15,000`):** เก็บบริบทระดับคำและวลีภาษาอังกฤษ (เช่น `flash flood`, `gas leak`, `trapped inside`) ได้ชัดเจน
  - **Subword-level (`char_wb`, `ngram=(3, 5)`, `max_features=30,000`):** เก็บโครงสร้างคำภาษาไทยที่ไม่เว้นวรรค รวมถึงคำสะกดผิดและคำศัพท์เฉพาะทางของทั้ง 2 ภาษา
  - เมื่อนำทั้งสองฟีเจอร์มารวมกัน โมเดลจึงสามารถรับมือกับโพสต์ภัยพิบัติ **ทั้งภาษาไทยและภาษาอังกฤษ** ได้ในโมเดลเดียวอย่างสมดุล และถูกบันทึกเป็น `best_svm_model.joblib` กับ `best_vectorizer.joblib` เพื่อนำไปใช้งานจริงในระบบ RAG

---

## 🚀 วิธีการติดตั้งและใช้งาน

### 1. สร้าง Virtual Environment และติดตั้งแพ็กเกจ
```bash
python -m venv .venv
```

เปิดใช้งาน Virtual Environment:
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

ติดตั้งไลบรารีทั้งหมดจาก `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 2. ตั้งค่า API Key
สร้างไฟล์ `.env` ในโฟลเดอร์หลักของโปรเจกต์และใส่ Google Gemini API Key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```
*(หากรันบน Google Colab สามารถตั้งค่าผ่าน **Colab Secrets** โดยใช้ชื่อ `GEMINI_API_KEY` หรือ `GOOGLE_API_KEY`)*

### 3. รัน Notebook
เปิดไฟล์ `Severity_of_Posts_Concerning_Disasters.ipynb` ด้วย Jupyter / VS Code หรือ Google Colab แล้วรันตามลำดับ:
- **Step 1:** โหลดไลบรารีและตรวจสอบ Gemini API Key
- **Step 2:** โหลดชุดข้อมูล เปรียบเทียบโมเดล และเทรนโมเดล SVM *(สามารถข้ามได้หากมีไฟล์ `best_svm_model.joblib` และ `best_vectorizer.joblib` อยู่แล้ว)*
- **Step 3:** อ่านไฟล์ PDF จาก `manuals/` และสร้างฐานข้อมูล FAISS *(สามารถข้ามได้หากมีโฟลเดอร์ `faiss_disaster_index/` อยู่แล้ว)*
- **Step 4:** โหลดโมเดล SVM, FAISS และเชื่อมต่อกับ Gemini API
- **Step 5:** เปิดใช้งานหน้าเว็บ **Gradio UI** เพื่อทดลองวิเคราะห์ข้อความภัยพิบัติ

*(หากต้องการสำรวจโครงสร้างข้อมูลเบื้องต้นก่อน สามารถเปิดดูได้จาก `explore_dataset.ipynb`)*
