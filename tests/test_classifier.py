import unittest
import warnings

from sklearn.calibration import CalibratedClassifierCV

from src.classifier import DisasterSeverityClassifier
from src.features import DisasterFeatureExtractor
from src.preprocessing import clean_text

VALID_TIERS = {"Critical", "High", "Medium", "Low"}


class TestDisasterSeverityClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cls.classifier = DisasterSeverityClassifier()
        cls.load_warnings = caught

    def test_loads_with_zero_warnings(self):
        self.assertEqual(
            self.load_warnings,
            [],
            f"Expected zero warnings when loading joblib artifacts, got: {self.load_warnings}",
        )

    def test_model_uses_calibrated_classifier_cv(self):
        self.assertIsInstance(self.classifier.model, CalibratedClassifierCV)
        self.assertTrue(hasattr(self.classifier.model, "predict_proba"))

    def test_predict_english_and_thai_posts(self):
        samples = [
            "Building collapsed in the city, people are trapped inside and need medical rescue!",
            "น้ำท่วมหนักมาก มีผู้ติดค้างอยู่ในบ้าน ต้องการเรืออพยพด่วน",
            "Praying for everyone affected by the storm.",
        ]
        for text in samples:
            res = self.classifier.predict(text)
            self.assertIn(res["severity"], VALID_TIERS)
            self.assertTrue(res["cleaned_text"])
            self.assertEqual(set(res["decision_scores"].keys()), VALID_TIERS)
            self.assertEqual(set(res["probabilities"].keys()), VALID_TIERS)
            self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=5)
            for prob in res["probabilities"].values():
                self.assertGreaterEqual(prob, 0.0)
                self.assertLessEqual(prob, 1.0)
            self.assertEqual(set(res["matched_features"].keys()), {"word", "subword", "total"})
            self.assertEqual(
                res["matched_features"]["total"],
                res["matched_features"]["word"] + res["matched_features"]["subword"],
            )
            self.assertIsInstance(res["low_confidence"], bool)

    def test_oov_thai_post_triggers_low_confidence(self):
        # With real Thai word segmentation, common words ("ตก", "ที่") now match the word
        # vocabulary, so the old "word == 0" signal no longer fires. The post must still be
        # flagged because a life-threat term ("อุกกาบาต") disagrees with a "Low" prediction.
        res = self.classifier.predict("อุกกาบาตตกที่หอไอ่พี")
        self.assertTrue(res["low_confidence"])

    def test_missing_artifact_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            DisasterSeverityClassifier(model_path="nonexistent_model.joblib")

    def test_empty_input_raises_value_error(self):
        for bad in ["", "   "]:
            with self.assertRaises(ValueError):
                self.classifier.predict(bad)

    def test_production_vectorizer_activates_raw_text_features(self):
        self.assertTrue(self.classifier._uses_raw_text_preprocessor())
        transformers = dict(self.classifier.vectorizer.transformer_list)
        self.assertIs(transformers["word"].preprocessor, clean_text)
        self.assertIs(transformers["subword"].preprocessor, clean_text)

        raw = "URGENT!! Building collapsed?! #FloodRelief #น้ำท่วม 123"
        eng_vec = transformers["engineered"].transform([raw]).toarray()[0]
        idx = {name: i for i, name in enumerate(DisasterFeatureExtractor.FEATURE_NAMES)}
        for feat in ("excl_count", "quest_count", "upper_ratio", "hashtag_count"):
            self.assertGreater(
                eng_vec[idx[feat]],
                0.0,
                f"Expected raw-text feature {feat} > 0 in production engineered pipeline",
            )


if __name__ == "__main__":
    unittest.main()
