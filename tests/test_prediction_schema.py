import unittest

import numpy as np
import pandas as pd

from model_train.prediction_schema import (
    LABELS, PREDICTION_COLUMNS, attach_predictions, attach_probabilities, predict_dataframe,
)


def prediction(label="happy"):
    return {"label": label, "confidence": 0.9,
            "probabilities": {name: 0.9 if name == label else 0.02 for name in LABELS}}


class StubPredictor:
    def predict(self, texts, batch_size):
        self.call = ("raw", texts, batch_size)
        return [prediction() for _ in texts]

    def predict_tokens(self, tokens, batch_size):
        self.call = ("tokens", tokens, batch_size)
        return [prediction() for _ in tokens]


class PredictionSchemaTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "_id": ["000001", "000002"], "content": ["终于好了", "天气不错"],
            "tokens_textcnn_d": ["终于 好", "天气 不错"], "tokens_filtered": ["旧 词", "旧"],
            "pred_label": ["sad", "fear"], "score": [0.8, 0.7],
            "p_happy": [0.1, 0.1], "confidence": [0.4, 0.3], "prob_happy": [0.4, 0.3],
        }, index=[17, 4])

    def assert_synced(self, df):
        self.assertTrue(set(PREDICTION_COLUMNS).issubset(df.columns))
        self.assertTrue((df.confidence == df.score).all())
        for label in LABELS:
            self.assertTrue((df[f"prob_{label}"] == df[f"p_{label}"]).all())

    def test_reprediction_overwrites_both_schemas_and_preserves_metadata(self):
        before = self.frame.copy(deep=True)
        out = attach_predictions(self.frame, [prediction(), prediction()])
        self.assert_synced(out)
        self.assertEqual(out.pred_label.tolist(), ["happy", "happy"])
        self.assertEqual(out.score.tolist(), [0.9, 0.9])
        for column in ("_id", "content", "tokens_textcnn_d", "tokens_filtered"):
            pd.testing.assert_series_equal(out[column], before[column])
        pd.testing.assert_frame_equal(before, self.frame)

    def test_bert_raw_and_textcnn_d_routing(self):
        predictor = StubPredictor()
        bert = predict_dataframe(self.frame, predictor, "content", 16)
        self.assertEqual(predictor.call, ("raw", self.frame.content.tolist(), 16))
        self.assert_synced(bert)
        textcnn = predict_dataframe(self.frame, predictor, "tokens_textcnn_d", 8, "tokens_textcnn_d")
        self.assertEqual(predictor.call, ("tokens", [["终于", "好"], ["天气", "不错"]], 8))
        self.assert_synced(textcnn)
        with self.assertRaises(ValueError):
            predict_dataframe(self.frame, predictor, "tokens_filtered", 8, "tokens_textcnn_d")
        with self.assertRaises(ValueError):
            predict_dataframe(self.frame, predictor, "tokens_textcnn_d", 8)

    def test_direct_cli_output_retains_sample_ids_and_true_labels(self):
        frame = pd.DataFrame({"id": ["000007"], "domain": ["usual"], "label": ["neutral"], "content": ["原文"]})
        probs = np.array([[.02, .02, .02, .9, .02, .02]])
        result = attach_probabilities(frame, probs)
        self.assert_synced(result)
        self.assertEqual(result.loc[0, "id"], "000007")
        self.assertEqual(result.loc[0, "true_label"], "neutral")
        self.assertEqual(result.loc[0, "pred_label"], "neutral")
        self.assertEqual(result.loc[0, "text"], "原文")

    def test_invalid_or_incomplete_predictions_fail(self):
        with self.assertRaises(ValueError):
            attach_predictions(self.frame, [prediction()])
        with self.assertRaises(ValueError):
            attach_probabilities(self.frame, np.ones((2, 5)))
        bad = prediction()
        bad["confidence"] = 0.2
        with self.assertRaises(ValueError):
            attach_predictions(self.frame, [bad, bad])

    def test_empty_frame_and_invalid_batch(self):
        frame = self.frame.iloc[:0]
        self.assert_synced(attach_probabilities(frame, np.zeros((0, 6))))
        with self.assertRaises(ValueError):
            predict_dataframe(frame, StubPredictor(), "content", 0)


if __name__ == "__main__":
    unittest.main()
