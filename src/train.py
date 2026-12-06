"""CLI training script for bilingual Disaster Severity models (LinearSVC / LightGBM)."""

import argparse
import json
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.svm import LinearSVC

from src.config import MODEL_PATH, PROJECT_ROOT, THRESHOLDS_PATH, VECTORIZER_PATH, configure_logging
from src.features import build_feature_union
from src.preprocessing import load_dataset_splits

logger = logging.getLogger(__name__)


def build_vectorizer():
    """Create the bilingual FeatureUnion (word + char_wb + engineered)."""
    return build_feature_union()


def build_estimator(model_type: str = "svm"):
    """Instantiate the requested classifier ('svm' with Platt calibration or 'lgbm')."""
    if model_type == "svm":
        base_svc = LinearSVC(
            dual="auto",
            max_iter=2000,
            tol=1e-4,
            class_weight="balanced",
            random_state=42,
        )
        return CalibratedClassifierCV(estimator=base_svc, method="sigmoid", cv=3)
    if model_type == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            objective="multiclass",
            num_class=4,
            class_weight="balanced",
            n_estimators=250,
            learning_rate=0.08,
            num_leaves=63,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
    raise ValueError(f"Unsupported model_type: {model_type!r}. Choose 'svm' or 'lgbm'.")


def compute_calibration_metrics(
    y_true: pd.Series,
    probs: np.ndarray,
    classes: list[str],
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute multi-class Brier score and Expected Calibration Error (ECE)."""
    class_to_idx = {cls: i for i, cls in enumerate(classes)}
    y_idx = np.array([class_to_idx[val] for val in y_true], dtype=np.int64)
    y_onehot = np.zeros_like(probs, dtype=np.float64)
    y_onehot[np.arange(len(y_idx)), y_idx] = 1.0

    brier_score = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_idx).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_idx)
    for b_idx in range(n_bins):
        low, high = bin_edges[b_idx], bin_edges[b_idx + 1]
        if b_idx == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)

    return {
        "brier_score": round(brier_score, 4),
        "ece": round(ece, 4),
    }


def apply_class_multipliers(
    probs: np.ndarray,
    classes: list[str],
    multipliers: dict[str, float],
) -> np.ndarray:
    """Predict labels by scaling calibrated class probabilities with tuned multipliers."""
    weights = np.array([float(multipliers.get(cls, 1.0)) for cls in classes], dtype=np.float64)
    scaled = probs * weights[np.newaxis, :]
    idx = np.argmax(scaled, axis=1)
    class_arr = np.array(classes, dtype=object)
    return class_arr[idx]


def tune_class_multipliers(
    y_true: pd.Series,
    probs: np.ndarray,
    classes: list[str],
) -> dict[str, float]:
    """Grid-search probability multipliers on Dev set to boost Macro-F1 and High/Critical recall."""
    y_arr = np.asarray(y_true, dtype=object)
    labels = ["Critical", "High", "Medium", "Low"]
    best_mults = {"Critical": 1.0, "High": 1.0, "Medium": 1.0, "Low": 1.0}
    best_obj = -1.0

    # Coarse-to-fine grid around minority-class boosts (Low fixed at 1.0)
    crit_grid = (1.0, 1.15, 1.3, 1.45, 1.6)
    high_grid = (1.0, 1.3, 1.6, 1.9, 2.2, 2.5)
    med_grid = (0.95, 1.05, 1.15, 1.3)

    for w_c in crit_grid:
        for w_h in high_grid:
            for w_m in med_grid:
                mults = {"Critical": w_c, "High": w_h, "Medium": w_m, "Low": 1.0}
                preds = apply_class_multipliers(probs, classes, mults)
                macro_f1 = float(f1_score(y_arr, preds, labels=labels, average="macro"))
                high_mask = y_arr == "High"
                crit_mask = y_arr == "Critical"
                high_rec = float(np.mean(preds[high_mask] == "High")) if np.any(high_mask) else 0.0
                crit_rec = float(np.mean(preds[crit_mask] == "Critical")) if np.any(crit_mask) else 0.0
                # Optimize Macro-F1 primarily, with safety weight on High/Critical recall
                obj = 0.85 * macro_f1 + 0.15 * min(high_rec, crit_rec)
                if obj > best_obj:
                    best_obj = obj
                    best_mults = mults

    return best_mults


def train_and_evaluate(
    save_artifacts: bool = False,
    model_type: str = "svm",
    augment_thai: bool = True,
    aug_weight: float = 12.0,
):
    """Train the FeatureUnion + estimator, tune dev thresholds, log reports, and optionally save."""
    splits = load_dataset_splits(apply_preprocessing=True)
    x_train = splits["train"]["text"].fillna("").astype(str)
    y_train = splits["train"]["severity"]
    x_dev = splits["dev"]["text"].fillna("").astype(str)
    y_dev = splits["dev"]["severity"]
    x_test = splits["test"]["text"].fillna("").astype(str)
    y_test = splits["test"]["severity"]

    base_train_len = len(x_train)
    augmented_rows = 0
    aug_path = PROJECT_ROOT / "Dataset" / "thai_natural_augmentation.tsv"
    if augment_thai and aug_path.is_file():
        df_aug = pd.read_csv(aug_path, sep="\t")
        x_aug = df_aug["text"].fillna("").astype(str)
        y_aug = df_aug["severity"].astype(str)
        x_train = pd.concat([x_train, x_aug], ignore_index=True)
        y_train = pd.concat([y_train, y_aug], ignore_index=True)
        augmented_rows = len(df_aug)
        logger.info("Blended %d natural Thai augmentation rows into train split (weight=%.1f).", augmented_rows, aug_weight)

    sample_weight = np.ones(len(x_train), dtype=np.float64)
    if augmented_rows > 0 and aug_weight > 1.0:
        sample_weight[base_train_len:] = float(aug_weight)

    logger.info("Fitting FeatureUnion vectorizer on %d training rows...", len(x_train))
    vectorizer = build_vectorizer()
    x_train_vec = vectorizer.fit_transform(x_train)
    x_dev_vec = vectorizer.transform(x_dev)
    x_test_vec = vectorizer.transform(x_test)

    logger.info("Training %s estimator...", model_type)
    model = build_estimator(model_type)
    model.fit(x_train_vec, y_train, sample_weight=sample_weight)

    labels = ["Critical", "High", "Medium", "Low"]
    model_classes = [str(c) for c in getattr(model, "classes_", labels)]

    class_multipliers = {"Critical": 1.0, "High": 1.0, "Medium": 1.0, "Low": 1.0}
    if hasattr(model, "predict_proba"):
        dev_probs = model.predict_proba(x_dev_vec)
        test_probs = model.predict_proba(x_test_vec)
        class_multipliers = tune_class_multipliers(y_dev, dev_probs, model_classes)
        logger.info("Tuned Dev class multipliers: %s", class_multipliers)
        dev_pred = apply_class_multipliers(dev_probs, model_classes, class_multipliers)
        test_pred = apply_class_multipliers(test_probs, model_classes, class_multipliers)
        dev_cal = compute_calibration_metrics(y_dev, dev_probs, model_classes)
        test_cal = compute_calibration_metrics(y_test, test_probs, model_classes)
    else:
        dev_pred = model.predict(x_dev_vec)
        test_pred = model.predict(x_test_vec)
        dev_cal = {}
        test_cal = {}

    dev_cm = confusion_matrix(y_dev, dev_pred, labels=labels).tolist()
    test_cm = confusion_matrix(y_test, test_pred, labels=labels).tolist()
    dev_report_dict = classification_report(y_dev, dev_pred, labels=labels, output_dict=True)
    test_report_dict = classification_report(y_test, test_pred, labels=labels, output_dict=True)

    logger.info(
        "Dev Set (%d rows): Acc=%.4f, Macro-F1=%.4f, Calibration=%s\n%s",
        len(x_dev),
        accuracy_score(y_dev, dev_pred),
        f1_score(y_dev, dev_pred, average="macro"),
        dev_cal,
        classification_report(y_dev, dev_pred, labels=labels),
    )
    logger.info(
        "Test Set (%d rows): Acc=%.4f, Macro-F1=%.4f, Calibration=%s\n%s",
        len(x_test),
        accuracy_score(y_test, test_pred),
        f1_score(y_test, test_pred, average="macro"),
        test_cal,
        classification_report(y_test, test_pred, labels=labels),
    )

    eval_out = PROJECT_ROOT / "experiments" / "svm_evaluation.json"
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_payload = {
        "model_type": model_type,
        "calibrated": isinstance(model, CalibratedClassifierCV),
        "calibration_method": "sigmoid" if isinstance(model, CalibratedClassifierCV) else None,
        "augmented_train_rows": augmented_rows,
        "aug_sample_weight": float(aug_weight),
        "class_multipliers": class_multipliers,
        "labels": labels,
        "dev": {
            "num_rows": len(x_dev),
            "accuracy": round(float(accuracy_score(y_dev, dev_pred)), 4),
            "macro_f1": round(float(f1_score(y_dev, dev_pred, average="macro")), 4),
            **dev_cal,
            "confusion_matrix": dev_cm,
            "classification_report": dev_report_dict,
        },
        "test": {
            "num_rows": len(x_test),
            "accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
            "macro_f1": round(float(f1_score(y_test, test_pred, average="macro")), 4),
            **test_cal,
            "confusion_matrix": test_cm,
            "classification_report": test_report_dict,
        },
    }
    eval_out.write_text(json.dumps(eval_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved evaluation metrics & confusion matrices to %s", eval_out)

    if save_artifacts:
        joblib.dump(model, MODEL_PATH)
        joblib.dump(vectorizer, VECTORIZER_PATH)
        THRESHOLDS_PATH.write_text(
            json.dumps({"class_multipliers": class_multipliers}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Saved model to %s, vectorizer to %s, and thresholds to %s", MODEL_PATH, VECTORIZER_PATH, THRESHOLDS_PATH)
    else:
        logger.info("Dry run complete; pass --train to overwrite saved .joblib artifacts.")

    return model, vectorizer


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Train and evaluate the bilingual Disaster Severity model."
    )
    parser.add_argument(
        "--model",
        choices=["svm", "lgbm"],
        default="svm",
        help="Model architecture to train (default: svm)",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train and overwrite best_svm_model.joblib and best_vectorizer.joblib",
    )
    parser.add_argument(
        "--augment-thai",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Blend Dataset/thai_natural_augmentation.tsv into training split (default: True)",
    )
    args = parser.parse_args()
    train_and_evaluate(
        save_artifacts=args.train,
        model_type=args.model,
        augment_thai=args.augment_thai,
    )


if __name__ == "__main__":
    main()
