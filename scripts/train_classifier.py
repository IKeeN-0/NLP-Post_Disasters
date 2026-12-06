"""เทรนโมเดลประเมินระดับความรุนแรง

    python -m scripts.train_classifier

ขั้นตอน
1. โหลด train/dev/test (EN+TH) ตัดชื่อเหตุการณ์ที่เติมไว้หน้าข้อความ และตัดข้อความใน train ที่ซ้ำกับ dev/test
2. เลือกค่า C ด้วย dev set (ไม่แตะ test)
3. เทรนโมเดลจริง (calibrated) และเลือกค่าชดเชย prior (alpha) ด้วย dev set
4. วัดผลบน test ครั้งเดียว
5. บันทึก models/severity_classifier.joblib และ models/metrics.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from src.classifier import (
    SeverityClassifier,
    apply_rules_batch,
    build_classifier,
    build_features,
    prior_weights,
)
from src.config import METRICS_PATH, SEVERITY_LEVELS
from src.data import LANGS, combined, drop_overlap, load_all


def scores(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
    }


def main(c_grid: list[float], alpha_grid: list[float] = (0.0, 0.25, 0.5, 0.75)) -> None:
    t0 = time.time()
    data = load_all()
    train = combined(data, "train")
    dev = combined(data, "dev")
    test = combined(data, "test")
    n_before = len(train)
    train = drop_overlap(train, dev, test)
    print(f"train {len(train):,} (ตัดข้อความซ้ำกับ dev/test {n_before - len(train)} แถว) | dev {len(dev):,} | test {len(test):,}")

    print("กำลังสร้าง features (ตัดคำไทยด้วย PyThaiNLP)...", flush=True)
    features = build_features()
    X_train = features.fit_transform(train["text"])
    X_dev = {lang: features.transform(data[(lang, "dev")]["text"]) for lang in LANGS}
    print(f"  features: {X_train.shape[1]:,} มิติ ({time.time() - t0:.0f}s)")

    # ---- เลือก C ด้วย dev set ----
    tuning = []
    for C in c_grid:
        clf = build_classifier(C, calibrate=False).fit(X_train, train["severity"])
        row = {"C": C}
        for lang in LANGS:
            row[f"dev_{lang}_f1_macro"] = scores(data[(lang, "dev")]["severity"], clf.predict(X_dev[lang]))["f1_macro"]
        row["dev_mean_f1_macro"] = round(float(np.mean([row[f"dev_{l}_f1_macro"] for l in LANGS])), 4)
        tuning.append(row)
        print(f"  C={C:<5} dev F1-macro EN={row['dev_en_f1_macro']:.4f} TH={row['dev_th_f1_macro']:.4f}", flush=True)
    best_C = max(tuning, key=lambda r: r["dev_mean_f1_macro"])["C"]
    print(f"เลือก C = {best_C}")

    # ---- เทรนโมเดลจริง (calibrated) ----
    clf = build_classifier(best_C, calibrate=True).fit(X_train, train["severity"])
    pipeline = Pipeline([("features", features), ("clf", clf)])

    # ---- เลือกค่าชดเชย prior (alpha) ด้วย dev set ----
    # เกณฑ์: F1-macro เฉลี่ย EN/TH; ถ้าต่างกันไม่เกิน 0.005 เลือกตัวที่ recall ของ Critical สูงกว่า
    proba_dev = {lang: clf.predict_proba(X_dev[lang]) for lang in LANGS}
    classes = np.array(clf.classes_)
    alpha_rows = []
    for alpha in alpha_grid:
        w = prior_weights(classes, train["severity"], alpha)
        f1s, crit = [], []
        for lang in LANGS:
            y = data[(lang, "dev")]["severity"].values
            p = classes[(proba_dev[lang] * w).argmax(axis=1)]
            f1s.append(f1_score(y, p, average="macro"))
            crit.append(np.mean(p[y == "Critical"] == "Critical"))
        alpha_rows.append({"alpha": alpha, "dev_mean_f1_macro": round(float(np.mean(f1s)), 4),
                           "dev_mean_recall_critical": round(float(np.mean(crit)), 4)})
        print(f"  alpha={alpha:<4} dev F1-macro={np.mean(f1s):.4f} recall Critical={np.mean(crit):.4f}")
    top = max(r["dev_mean_f1_macro"] for r in alpha_rows)
    best_alpha = max(
        (r for r in alpha_rows if r["dev_mean_f1_macro"] >= top - 0.005),
        key=lambda r: r["dev_mean_recall_critical"],
    )["alpha"]
    print(f"เลือก alpha = {best_alpha}")
    model = SeverityClassifier(pipeline, prior_weights(classes, train["severity"], best_alpha), best_alpha)

    # ---- วัดผลบน test ----
    metrics = {"best_C": best_C, "tuning": tuning, "best_alpha": best_alpha, "alpha_tuning": alpha_rows,
               "n_train": len(train), "test": {}}
    for lang in LANGS + ("all",):
        df = test if lang == "all" else data[(lang, "test")]
        pred = model.predict_labels(df["text"])
        pred_rules = apply_rules_batch(df["text"], pred)
        y = df["severity"]
        metrics["test"][lang] = {
            "model": scores(y, pred),
            "model_plus_rules": scores(y, pred_rules),
            "report": classification_report(y, pred, labels=SEVERITY_LEVELS, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y, pred, labels=SEVERITY_LEVELS).tolist(),
            "recall_critical_model": round(float(np.mean(np.array(pred)[y.values == "Critical"] == "Critical")), 4),
            "recall_critical_with_rules": round(float(np.mean(np.array(pred_rules)[y.values == "Critical"] == "Critical")), 4),
        }
        if lang != "all":
            print(f"\n===== Test {lang.upper()} ({len(df):,} ข้อความ) =====")
            print(classification_report(y, pred, labels=SEVERITY_LEVELS, digits=3, zero_division=0))
            m = metrics["test"][lang]
            print(f"  + กฎความปลอดภัย: acc={m['model_plus_rules']['accuracy']} f1={m['model_plus_rules']['f1_macro']} "
                  f"| recall Critical {m['recall_critical_model']} -> {m['recall_critical_with_rules']}")

    model.save()
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nบันทึกโมเดลและ metrics แล้ว ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--c-grid", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.5])
    ap.add_argument("--alpha-grid", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75])
    a = ap.parse_args()
    main(a.c_grid, a.alpha_grid)
