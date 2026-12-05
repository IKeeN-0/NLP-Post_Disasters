"""CLI training script for bilingual Disaster Severity models (LinearSVC / LightGBM)."""

import argparse
import json
import logging
import joblib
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
    """Instantiate the requested classifier ('svm' or 'lgbm')."""
    if model_type == "svm":
        return LinearSVC(
            dual="auto",
            max_iter=2000,
            tol=1e-4,
            class_weight="balanced",
            random_state=42,
        )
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


def train_and_evaluate(save_artifacts: bool = False, model_type: str = "svm"):
    """Train the FeatureUnion + estimator, log Dev/Test reports, and optionally save."""
    splits = load_dataset_splits(apply_preprocessing=True)
    x_train = splits["train"]["text"].fillna("").astype(str)
    y_train = splits["train"]["severity"]
    x_dev = splits["dev"]["text"].fillna("").astype(str)
    y_dev = splits["dev"]["severity"]
    x_test = splits["test"]["text"].fillna("").astype(str)
    y_test = splits["test"]["severity"]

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

    logger.info(
        "Dev Set (%d rows): Acc=%.4f, Macro-F1=%.4f\n%s",
        len(x_dev),
        accuracy_score(y_dev, dev_pred),
        f1_score(y_dev, dev_pred, average="macro"),
        classification_report(y_dev, dev_pred, labels=labels),
    )
    logger.info(
        "Test Set (%d rows): Acc=%.4f, Macro-F1=%.4f\n%s",
        len(x_test),
        accuracy_score(y_test, test_pred),
        f1_score(y_test, test_pred, average="macro"),
        classification_report(y_test, test_pred, labels=labels),
    )

    eval_out = PROJECT_ROOT / "experiments" / "svm_evaluation.json"
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_payload = {
        "model_type": model_type,
        "labels": labels,
        "dev": {
            "num_rows": len(x_dev),
            "accuracy": round(float(accuracy_score(y_dev, dev_pred)), 4),
            "macro_f1": round(float(f1_score(y_dev, dev_pred, average="macro")), 4),
            "confusion_matrix": dev_cm,
            "classification_report": dev_report_dict,
        },
        "test": {
            "num_rows": len(x_test),
            "accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
            "macro_f1": round(float(f1_score(y_test, test_pred, average="macro")), 4),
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
    args = parser.parse_args()
    train_and_evaluate(save_artifacts=args.train, model_type=args.model)


if __name__ == "__main__":
    main()
