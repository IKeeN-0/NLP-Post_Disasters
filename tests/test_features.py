import unittest

from src.features import DisasterFeatureExtractor, build_feature_union
from src.preprocessing import clean_text


class TestFeatures(unittest.TestCase):
    def setUp(self):
        self.extractor = DisasterFeatureExtractor()
        self.idx = {name: i for i, name in enumerate(DisasterFeatureExtractor.FEATURE_NAMES)}

    def test_structural_features_active_on_raw_text(self):
        raw = "URGENT!! Building collapsed?! #FloodRelief #น้ำท่วม 123"
        mat = self.extractor.transform([raw]).toarray()[0]
        self.assertEqual(len(mat), 18)
        self.assertEqual(mat[self.idx["excl_count"]], 2.0)
        self.assertEqual(mat[self.idx["quest_count"]], 1.0)
        self.assertGreater(mat[self.idx["upper_ratio"]], 0.0)
        self.assertEqual(mat[self.idx["hashtag_count"]], 2.0)
        self.assertEqual(mat[self.idx["digit_count"]], 3.0)
        self.assertGreater(mat[self.idx["thai_ratio"]], 0.0)

    def test_lexicon_and_negation_metaphor_interactions(self):
        crit_raw = "ตึกถล่ม คนติดข้างใน หมดสติ ช่วยด้วย!"
        neg_raw = "ไม่มีผู้บาดเจ็บ ทุกคนปลอดภัยดี"
        meta_raw = "ไฟไหม้ในใจ สอบไฟนอลพังพินาศ"
        med_raw = "เปิดรับบริจาค ถุงยังชีพ อาสาสมัคร"

        crit_vec = self.extractor.transform([crit_raw]).toarray()[0]
        neg_vec = self.extractor.transform([neg_raw]).toarray()[0]
        meta_vec = self.extractor.transform([meta_raw]).toarray()[0]
        med_vec = self.extractor.transform([med_raw]).toarray()[0]

        self.assertGreater(crit_vec[self.idx["critical_cues"]], 0.0)
        self.assertEqual(crit_vec[self.idx["net_critical"]], crit_vec[self.idx["critical_cues"]])

        self.assertGreater(neg_vec[self.idx["negation_cues"]], 0.0)
        self.assertEqual(neg_vec[self.idx["net_critical"]], 0.0)

        self.assertGreater(meta_vec[self.idx["metaphor_cues"]], 0.0)
        self.assertEqual(meta_vec[self.idx["net_high"]], 0.0)

        self.assertGreater(med_vec[self.idx["medium_cues"]], 0.0)
        self.assertEqual(med_vec[self.idx["net_medium"]], med_vec[self.idx["medium_cues"]])

    def test_build_feature_union_preprocessors(self):
        union = build_feature_union()
        transformers = dict(union.transformer_list)
        self.assertIs(transformers["word"].preprocessor, clean_text)
        self.assertIs(transformers["subword"].preprocessor, clean_text)
        self.assertIsInstance(transformers["engineered"].named_steps["extract"], DisasterFeatureExtractor)


if __name__ == "__main__":
    unittest.main()
