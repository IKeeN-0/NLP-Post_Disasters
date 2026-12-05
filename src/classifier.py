"""SVM + TF-IDF severity classifier wrapper."""

import logging
import math
from pathlib import Path
import joblib

from src.config import MODEL_PATH, PROJECT_ROOT, VECTORIZER_PATH
from src.preprocessing import clean_text

logger = logging.getLogger(__name__)


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    """Compute numerically stable softmax probabilities from decision scores."""
    if not scores:
        return {}
    max_score = max(scores.values())
    exps = {k: math.exp(v - max_score) for k, v in scores.items()}
    total = sum(exps.values())
    if total <= 0:
        return {k: 0.0 for k in scores}
    return {k: v / total for k, v in exps.items()}


class DisasterSeverityClassifier:
    """Load trained TF-IDF FeatureUnion vectorizer and LinearSVC model for severity prediction."""

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        vectorizer_path: str | Path = VECTORIZER_PATH,
    ) -> None:
        self.model_path = self._resolve_artifact(model_path)
        self.vectorizer_path = self._resolve_artifact(vectorizer_path)
        self.model = joblib.load(self.model_path)
        self.vectorizer = joblib.load(self.vectorizer_path)
        logger.info("Loaded SVM model (%s) and vectorizer (%s)", self.model_path.name, self.vectorizer_path.name)

    @staticmethod
    def _resolve_artifact(path: str | Path) -> Path:
        p = Path(path)
        if p.is_file():
            return p
        repo_candidate = PROJECT_ROOT / p
        if repo_candidate.is_file():
            return repo_candidate
        raise FileNotFoundError(
            f"Required model artifact not found: '{path}'. Run 'python -m src.train --train' first."
        )

    def _uses_raw_text_preprocessor(self) -> bool:
        if hasattr(self.vectorizer, "transformer_list"):
            transformers = dict(self.vectorizer.transformer_list)
            word_vec = transformers.get("word")
            if word_vec is not None and getattr(word_vec, "preprocessor", None) is not None:
                return True
        return False

    def predict(self, text: str) -> dict:
        """Predict severity tier, decision scores, and softmax probabilities for a single post."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        cleaned = clean_text(text)
        vec_input = text if self._uses_raw_text_preprocessor() else cleaned
        features = self.vectorizer.transform([vec_input])
        severity = str(self.model.predict(features)[0])

        decision_scores: dict[str, float] = {}
        probabilities: dict[str, float] = {}
        classes = getattr(self.model, "classes_", None)

        if hasattr(self.model, "decision_function") and classes is not None:
            raw_scores = self.model.decision_function(features)[0]
            decision_scores = {
                str(cls): float(score)
                for cls, score in zip(classes, raw_scores)
            }
            probabilities = _softmax(decision_scores)
        elif hasattr(self.model, "predict_proba") and classes is not None:
            raw_probs = self.model.predict_proba(features)[0]
            probabilities = {
                str(cls): float(prob)
                for cls, prob in zip(classes, raw_probs)
            }
            decision_scores = {
                cls: math.log(max(prob, 1e-12))
                for cls, prob in probabilities.items()
            }

        matched_word = 0
        matched_subword = 0
        if hasattr(self.vectorizer, "transformer_list"):
            transformers = dict(self.vectorizer.transformer_list)
            if "word" in transformers:
                matched_word = int(transformers["word"].transform([vec_input]).nnz)
            if "subword" in transformers:
                matched_subword = int(transformers["subword"].transform([vec_input]).nnz)
            matched_total = matched_word + matched_subword
        else:
            matched_total = int(features.nnz)

        top_prob = max(probabilities.values()) if probabilities else 0.0
        low_confidence = (matched_total < 15) or (matched_word == 0) or (top_prob < 0.55)

        return {
            "severity": severity,
            "cleaned_text": cleaned,
            "decision_scores": decision_scores,
            "probabilities": probabilities,
            "matched_features": {
                "word": matched_word,
                "subword": matched_subword,
                "total": matched_total,
            },
            "low_confidence": low_confidence,
        }
