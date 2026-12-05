"""GPU Benchmark Experiment on NVIDIA RTX 4060 Ti: MiniLM+FE+XGBoost vs Fine-tuned XLM-RoBERTa."""

import argparse
import json
import logging
from pathlib import Path
import time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
import torch

from src.config import DEFAULT_EMBEDDING_MODEL, PROJECT_ROOT, configure_logging
from src.features import DisasterFeatureExtractor
from src.preprocessing import clean_text, load_dataset_splits

logger = logging.getLogger(__name__)

LABELS: tuple[str, ...] = ("Critical", "High", "Medium", "Low")
LABEL_TO_ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(LABELS)}
ID_TO_LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(LABELS)}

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


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
    }


def _eval_edge_cases(preds: list[str]) -> tuple[int, list[dict]]:
    breakdown = []
    hits = 0
    for (idx, cat, expected, text), pred in zip(WEIRD_THAI_EDGE_CASES, preds):
        ok = pred in expected
        hits += int(ok)
        breakdown.append({
            "id": idx,
            "category": cat,
            "expected": expected,
            "predicted": pred,
            "correct": ok,
            "text": text,
        })
    return hits, breakdown


def run_minilm_xgboost_experiment(splits: dict) -> dict:
    """Experiment A: MiniLM-L12-v2 embeddings (384) + 18 engineered features -> XGBoost GPU."""
    from sentence_transformers import SentenceTransformer
    import xgboost as xgb

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for GPU XGBoost benchmark.")

    logger.info("Experiment A: Loading %s on CUDA...", DEFAULT_EMBEDDING_MODEL)
    st_model = SentenceTransformer(DEFAULT_EMBEDDING_MODEL, device="cuda")
    st_model.half()

    extractor = DisasterFeatureExtractor()

    def build_features(texts: list[str]) -> np.ndarray:
        embs = st_model.encode(
            texts,
            batch_size=256,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        eng = extractor.transform(texts).toarray()
        return np.hstack([embs, eng]).astype(np.float32)

    t0 = time.perf_counter()
    x_train = build_features(splits["train"]["cleaned_text"].tolist())
    x_dev = build_features(splits["dev"]["cleaned_text"].tolist())
    x_test = build_features(splits["test"]["cleaned_text"].tolist())
    x_test_en = build_features(splits["test_en"]["cleaned_text"].tolist())
    x_test_th = build_features(splits["test_th"]["cleaned_text"].tolist())
    edge_texts = [clean_text(t) for _, _, _, t in WEIRD_THAI_EDGE_CASES]
    x_edge = build_features(edge_texts)

    y_train = np.array([LABEL_TO_ID[y] for y in splits["train"]["severity"]])
    y_dev = np.array([LABEL_TO_ID[y] for y in splits["dev"]["severity"]])
    y_test = np.array([LABEL_TO_ID[y] for y in splits["test"]["severity"]])
    y_test_en = np.array([LABEL_TO_ID[y] for y in splits["test_en"]["severity"]])
    y_test_th = np.array([LABEL_TO_ID[y] for y in splits["test_th"]["severity"]])

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    clf = xgb.XGBClassifier(
        tree_method="hist",
        device="cuda",
        n_estimators=400,
        max_depth=8,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    clf.fit(x_train, y_train, sample_weight=sample_weights)
    train_s = round(time.perf_counter() - t0, 2)

    dev_pred = clf.predict(x_dev)
    test_pred = clf.predict(x_test)
    en_pred = clf.predict(x_test_en)
    th_pred = clf.predict(x_test_th)
    edge_pred = [ID_TO_LABEL[int(i)] for i in clf.predict(x_edge)]
    edge_hits, edge_breakdown = _eval_edge_cases(edge_pred)

    # Single-post latency benchmark (warmup + 20 runs)
    sample_txt = [edge_texts[0]]
    _ = clf.predict(build_features(sample_txt))
    lat_t0 = time.perf_counter()
    for _ in range(20):
        _ = clf.predict(build_features(sample_txt))
    latency_ms = round(((time.perf_counter() - lat_t0) / 20) * 1000, 2)

    return {
        "name": "MiniLM + 18 FE + XGBoost (GPU)",
        "train_time_s": train_s,
        "inference_latency_ms": latency_ms,
        "dev": _eval_metrics(y_dev, dev_pred),
        "test_combined": _eval_metrics(y_test, test_pred),
        "test_en": _eval_metrics(y_test_en, en_pred),
        "test_th": _eval_metrics(y_test_th, th_pred),
        "edge_20_hits": edge_hits,
        "edge_20_total": len(WEIRD_THAI_EDGE_CASES),
        "edge_breakdown": edge_breakdown,
    }


def run_xlmr_experiment(splits: dict, checkpoint_dir: Path) -> dict:
    """Experiment B: Fine-tuned xlm-roberta-base on RTX 4060 Ti (BF16)."""
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for XLM-RoBERTa fine-tuning.")

    device = torch.device("cuda")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    precision_label = "BF16" if use_bf16 else "FP16"
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
    model_id = "xlm-roberta-base"
    logger.info("Experiment B: Fine-tuning %s on %s (%s)...", model_id, torch.cuda.get_device_name(0), precision_label)

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    class TextDataset(Dataset):
        def __init__(self, texts: list[str], labels: list[int] | None = None):
            self.encodings = tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=128,
                return_tensors="pt",
            )
            self.labels = labels

        def __len__(self):
            return self.encodings["input_ids"].size(0)

        def __getitem__(self, idx):
            item = {k: v[idx] for k, v in self.encodings.items()}
            if self.labels is not None:
                item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    train_texts = splits["train"]["text"].fillna("").astype(str).tolist()
    dev_texts = splits["dev"]["text"].fillna("").astype(str).tolist()
    test_texts = splits["test"]["text"].fillna("").astype(str).tolist()
    en_texts = splits["test_en"]["text"].fillna("").astype(str).tolist()
    th_texts = splits["test_th"]["text"].fillna("").astype(str).tolist()
    edge_texts = [t for _, _, _, t in WEIRD_THAI_EDGE_CASES]

    y_train = [LABEL_TO_ID[y] for y in splits["train"]["severity"]]
    y_dev = [LABEL_TO_ID[y] for y in splits["dev"]["severity"]]
    y_test = [LABEL_TO_ID[y] for y in splits["test"]["severity"]]
    y_test_en = [LABEL_TO_ID[y] for y in splits["test_en"]["severity"]]
    y_test_th = [LABEL_TO_ID[y] for y in splits["test_th"]["severity"]]

    train_loader = DataLoader(TextDataset(train_texts, y_train), batch_size=32, shuffle=True, pin_memory=True)
    dev_loader = DataLoader(TextDataset(dev_texts, y_dev), batch_size=64, shuffle=False, pin_memory=True)

    counts = np.bincount(y_train, minlength=len(LABELS))
    weights = len(y_train) / (len(LABELS) * np.maximum(counts, 1))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=len(LABELS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

    def predict_loader(loader) -> np.ndarray:
        model.eval()
        preds = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                preds.append(logits.argmax(dim=-1).cpu().numpy())
        return np.concatenate(preds)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_dev_f1 = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, 3):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels_t = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels_t)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        dev_pred = predict_loader(dev_loader)
        dev_m = _eval_metrics(np.array(y_dev), dev_pred)
        logger.info("XLM-R Epoch %d | Dev Acc=%.4f, Macro-F1=%.4f", epoch, dev_m["accuracy"], dev_m["macro_f1"])
        if dev_m["macro_f1"] > best_dev_f1:
            best_dev_f1 = dev_m["macro_f1"]
            model.save_pretrained(str(checkpoint_dir))
            tokenizer.save_pretrained(str(checkpoint_dir))

    train_s = round(time.perf_counter() - t0, 2)

    best_model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_dir)).to(device)
    best_model.eval()

    def predict_texts(texts: list[str]) -> np.ndarray:
        loader = DataLoader(TextDataset(texts), batch_size=64, shuffle=False, pin_memory=True)
        preds = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = best_model(input_ids=input_ids, attention_mask=attention_mask).logits
                preds.append(logits.argmax(dim=-1).cpu().numpy())
        return np.concatenate(preds)

    dev_pred = predict_texts(dev_texts)
    test_pred = predict_texts(test_texts)
    en_pred = predict_texts(en_texts)
    th_pred = predict_texts(th_texts)
    edge_pred = [ID_TO_LABEL[int(i)] for i in predict_texts(edge_texts)]
    edge_hits, edge_breakdown = _eval_edge_cases(edge_pred)

    # Single-post GPU latency
    enc_one = tokenizer([edge_texts[0]], truncation=True, padding="max_length", max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            _ = best_model(**enc_one).logits
        torch.cuda.synchronize()
        lat_t0 = time.perf_counter()
        for _ in range(50):
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _ = best_model(**enc_one).logits
        torch.cuda.synchronize()
    latency_ms = round(((time.perf_counter() - lat_t0) / 50) * 1000, 2)

    return {
        "name": f"Fine-tuned xlm-roberta-base (GPU {precision_label})",
        "train_time_s": train_s,
        "inference_latency_ms": latency_ms,
        "dev": _eval_metrics(np.array(y_dev), dev_pred),
        "test_combined": _eval_metrics(np.array(y_test), test_pred),
        "test_en": _eval_metrics(np.array(y_test_en), en_pred),
        "test_th": _eval_metrics(np.array(y_test_th), th_pred),
        "edge_20_hits": edge_hits,
        "edge_20_total": len(WEIRD_THAI_EDGE_CASES),
        "edge_breakdown": edge_breakdown,
    }


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Run RTX 4060 Ti GPU benchmark experiments.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "gpu_benchmark_results.json",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "checkpoints" / "xlmr_best",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in PyTorch. Install CUDA-enabled PyTorch first."
        )

    gpu_name = torch.cuda.get_device_name(0)
    logger.info("Using GPU: %s", gpu_name)
    splits = load_dataset_splits(apply_preprocessing=True)

    exp_a = run_minilm_xgboost_experiment(splits)
    exp_b = run_xlmr_experiment(splits, args.checkpoint_dir)

    results = {
        "gpu": gpu_name,
        "experiments": [exp_a, exp_b],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved GPU benchmark results to %s", args.output)


if __name__ == "__main__":
    main()
