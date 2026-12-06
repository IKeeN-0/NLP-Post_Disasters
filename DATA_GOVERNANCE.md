# 📦 Data & Artifact Governance (DVC Migration Guide)

## 1. เหตุผลที่ควรย้ายไฟล์ขนาดใหญ่ออกจาก Git ไปยัง DVC
ปัจจุบันใน Repository มีไฟล์ข้อมูลดิบและโมเดลไบนารีขนาดใหญ่รวมกันกว่า **~502 MB** ถูกเก็บไว้ใน Git โดยตรง:
- **`Dataset/` (~436.5 MB):** ชุดข้อมูล CrisisBench `.tsv` และไฟล์แคชแปลภาษา (`translation_cache_en_th.json` ~30.6 MB)
- **`manuals/` (~65.8 MB):** เอกสารคู่มือ PDF (โดยเฉพาะ `คู่มือรับมือทั้งหมด.pdf` ขนาด **50.18 MB** ซึ่งเกินขีดจำกัดคำเตือน 50 MB ของ GitHub)
- **`best_svm_model.joblib` & `best_vectorizer.joblib` (~3–5 MB):** โมเดลไบนารีที่สร้างจาก `src/train.py`
- **`faiss_disaster_index/` (~2 MB):** ดัชนีเวกเตอร์ FAISS (`index.faiss`, `index.pkl`) ที่สร้างจาก `src/index_builder.py`

การเก็บไฟล์เหล่านี้ใน Git โดยตรงทำให้ `git clone` ช้า ประวัติ `.git/` โตขึ้นทุกครั้งที่เทรนโมเดลใหม่ และเสี่ยงชนขีดจำกัดขนาดไฟล์ของ GitHub การใช้ **DVC (Data Version Control)** จะเก็บเฉพาะไฟล์ Pointer ขนาดเล็ก (`.dvc` และ `dvc.yaml`) ไว้ใน Git ส่วนไฟล์จริงจะถูกเก็บใน Cloud Storage (S3 / GCS / Google Drive)

---

## 2. โครงสร้าง DVC Pipeline (`dvc.yaml`)
โปรเจกต์กำหนด 4 ขั้นตอนที่ทำซ้ำได้ (Reproducible Pipeline) ใน [`dvc.yaml`](dvc.yaml):
1. **`train_classifier`**: รัน `python -m src.train --train` -> สร้าง `best_svm_model.joblib`, `best_vectorizer.joblib` และ `experiments/svm_evaluation.json`
2. **`build_faiss_index`**: รัน `python -m src.index_builder --preserve-existing-ocr` -> สร้าง `faiss_disaster_index/`
3. **`eval_rag`**: รัน `python -m src.eval_rag` -> บันทึกผล `Hit@3` และ `MRR` ที่ `experiments/rag_eval_results.json`
4. **`eval_edge_cases`**: รัน `python -m src.eval_edge_cases` -> บันทึกผล 20 Weird Thai Edge Cases ที่ `experiments/edge_case_results.json`

---

## 3. ขั้นตอนการย้ายไฟล์ขึ้น DVC + Remote Storage
> **หมายเหตุ:** ก่อนย้ายจริง ให้ติดตั้ง DVC ตามชนิด Remote ที่ใช้ (เช่น `pip install dvc dvc-s3` หรือ `dvc-gs` หรือ `dvc-gdrive`)

1. **ทดสอบแบบ Dry-Run ก่อนย้ายจริง:**
   ```powershell
   .\scripts\migrate_to_dvc.ps1 -DryRun
   ```
2. **ตั้งค่า Remote URL, Untrack จาก Git, Track ด้วย DVC และ Push ขึ้น Cloud:**
   ```powershell
   .\scripts\migrate_to_dvc.ps1 -RemoteUrl "s3://your-bucket/nlp-post-disasters" -Push
   ```
   *(หรือใช้ `gs://your-bucket/nlp-post-disasters` สำหรับ Google Cloud Storage หรือ `gdrive://<folder_id>` สำหรับ Google Drive)*
3. **Commit ไฟล์ Metadata (`.dvc`, `.gitignore`) เข้า Git:**
   ```bash
   git add *.dvc .gitignore .dvc/config dvc.yaml
   git commit -m "chore: track datasets, manuals, and model artifacts with DVC"
   ```
4. **สำหรับผู้ร่วมทีมที่ Clone ใหม่:**
   ```bash
   dvc pull          # ดาวน์โหลด Dataset, manuals, .joblib และ FAISS index
   dvc repro         # รัน Pipeline ใหม่ทั้งหมดหากมีการแก้โค้ดหรือข้อมูล
   ```

---

## 4. การตรวจสอบความถูกต้องของไฟล์ (SHA-256 Checksum Verification)
สคริปต์ `migrate_to_dvc.ps1` จะพิมพ์ค่า **SHA-256** ของโมเดลและดัชนี FAISS ให้อัตโนมัติ หรือสามารถตรวจสอบด้วยตนเองได้ดังนี้:
- **Windows (PowerShell):**
  ```powershell
  Get-FileHash best_svm_model.joblib, best_vectorizer.joblib, faiss_disaster_index\index.faiss, faiss_disaster_index\index.pkl -Algorithm SHA256
  ```
- **macOS / Linux:**
  ```bash
  sha256sum best_svm_model.joblib best_vectorizer.joblib faiss_disaster_index/index.faiss faiss_disaster_index/index.pkl
  ```
- **ตรวจสอบผ่าน DVC:**
  ```bash
  dvc status --cloud
  ```
