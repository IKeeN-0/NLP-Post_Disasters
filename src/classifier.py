"""SVM + TF-IDF severity classifier wrapper."""

import json
import logging
import math
from pathlib import Path
import joblib

from src.config import MODEL_PATH, PROJECT_ROOT, THRESHOLDS_PATH, VECTORIZER_PATH
from src.features import CRITICAL_LEXICON, _count_lexicon_hits
from src.guardrails import apply_safety_rules
from src.nlp_insights import analyze_nlp_insights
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
        thresholds_path: str | Path | None = THRESHOLDS_PATH,
    ) -> None:
        self.model_path = self._resolve_artifact(model_path)
        self.vectorizer_path = self._resolve_artifact(vectorizer_path)
        self.model = joblib.load(self.model_path)
        self.vectorizer = joblib.load(self.vectorizer_path)
        self.class_multipliers: dict[str, float] = self._load_thresholds(thresholds_path)
        logger.info("Loaded SVM model (%s) and vectorizer (%s)", self.model_path.name, self.vectorizer_path.name)

    @staticmethod
    def _load_thresholds(path: str | Path | None) -> dict[str, float]:
        if path is None:
            return {}
        p = Path(path)
        if not p.is_file():
            p = PROJECT_ROOT / p
        if not p.is_file():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            mults = data.get("class_multipliers") if isinstance(data, dict) else None
            if isinstance(mults, dict):
                return {str(k): float(v) for k, v in mults.items() if isinstance(v, (int, float)) and v > 0}
        except Exception as exc:
            logger.warning("Could not load thresholds from %s: %s", p, exc)
        return {}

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
            if self.class_multipliers:
                severity = max(
                    probabilities.keys(),
                    key=lambda cls: probabilities[cls] * self.class_multipliers.get(cls, 1.0),
                )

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
        # A life-threat term (CRITICAL_LEXICON) that the model still calls "Low" is the most
        # dangerous disagreement (e.g. rare hazards such as meteors / toxic gas that barely
        # appear in CrisisBench). Only the warning flag changes, not the predicted tier.
        # On the realistic test set this flags ~2-3% of posts.
        # Escalate-only safety rules for first-person distress ("ช่วยด้วย", "trapped", ...).
        model_severity = severity
        severity, rule_override, matched_keywords = apply_safety_rules(model_severity, text)

        hazard_vs_low = severity == "Low" and _count_lexicon_hits(text.lower(), CRITICAL_LEXICON) > 0
        low_confidence = (
            (matched_total < 15) or (matched_word == 0) or (top_prob < 0.55) or hazard_vs_low
        )

        nlp_insights = analyze_nlp_insights(text, severity=severity)

        return {
            "severity": severity,
            "model_severity": model_severity,
            "rule_override": rule_override,
            "matched_keywords": matched_keywords,
            "cleaned_text": cleaned,
            "decision_scores": decision_scores,
            "probabilities": probabilities,
            "matched_features": {
                "word": matched_word,
                "subword": matched_subword,
                "total": matched_total,
            },
            "low_confidence": low_confidence,
            "nlp_insights": nlp_insights,
        }
