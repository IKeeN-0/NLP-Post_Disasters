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

from src.config import MODEL_PATH, PROJECT_ROOT, VECTORIZER_PATH, configure_logging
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


def train_and_evaluate(
    save_artifacts: bool = False,
    model_type: str = "svm",
    augment_thai: bool = True,
):
    """Train the FeatureUnion + estimator, log Dev/Test reports, and optionally save."""
    splits = load_dataset_splits(apply_preprocessing=True)
    x_train = splits["train"]["text"].fillna("").astype(str)
    y_train = splits["train"]["severity"]
    x_dev = splits["dev"]["text"].fillna("").astype(str)
    y_dev = splits["dev"]["severity"]
    x_test = splits["test"]["text"].fillna("").astype(str)
    y_test = splits["test"]["severity"]

    augmented_rows = 0
    aug_path = PROJECT_ROOT / "Dataset" / "thai_natural_augmentation.tsv"
    if augment_thai and aug_path.is_file():
        df_aug = pd.read_csv(aug_path, sep="\t")
        x_aug = df_aug["text"].fillna("").astype(str)
        y_aug = df_aug["severity"].astype(str)
        x_train = pd.concat([x_train, x_aug], ignore_index=True)
        y_train = pd.concat([y_train, y_aug], ignore_index=True)
        augmented_rows = len(df_aug)
        logger.info("Blended %d natural Thai augmentation rows into train split.", augmented_rows)

    logger.info("Fitting FeatureUnion vectorizer on %d training rows...", len(x_train))
    vectorizer = build_vectorizer()
    x_train_vec = vectorizer.fit_transform(x_train)
    x_dev_vec = vectorizer.transform(x_dev)
    x_test_vec = vectorizer.transform(x_test)

    logger.info("Training %s estimator...", model_type)
    model = build_estimator(model_type)
    model.fit(x_train_vec, y_train)

    labels = ["Critical", "High", "Medium", "Low"]
    dev_pred = model.predict(x_dev_vec)
    test_pred = model.predict(x_test_vec)
    dev_cm = confusion_matrix(y_dev, dev_pred, labels=labels).tolist()
    test_cm = confusion_matrix(y_test, test_pred, labels=labels).tolist()
    dev_report_dict = classification_report(y_dev, dev_pred, labels=labels, output_dict=True)
    test_report_dict = classification_report(y_test, test_pred, labels=labels, output_dict=True)

    model_classes = [str(c) for c in getattr(model, "classes_", labels)]
    dev_cal = (
        compute_calibration_metrics(y_dev, model.predict_proba(x_dev_vec), model_classes)
        if hasattr(model, "predict_proba")
        else {}
    )
    test_cal = (
        compute_calibration_metrics(y_test, model.predict_proba(x_test_vec), model_classes)
        if hasattr(model, "predict_proba")
        else {}
    )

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
        logger.info("Saved model to %s and vectorizer to %s", MODEL_PATH, VECTORIZER_PATH)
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
