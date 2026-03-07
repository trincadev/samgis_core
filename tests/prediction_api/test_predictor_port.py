import unittest

import numpy as np

from samgis_core.prediction_api.ports import PredictorPort


class TestPredictorPort(unittest.TestCase):
    def test_cannot_instantiate(self):
        with self.assertRaises(TypeError):
            PredictorPort()  # type: ignore[abstract]

    def test_missing_set_image_raises(self):
        class IncompletePredictor(PredictorPort):
            def predict(self, prompt):
                return np.zeros((1, 2, 2), dtype=np.uint8), np.array([0.9])

        with self.assertRaises(TypeError):
            IncompletePredictor()  # type: ignore[abstract]

    def test_missing_predict_raises(self):
        class IncompletePredictor(PredictorPort):
            def set_image(self, image):
                """No-op — only set_image implemented to verify missing predict() raises."""

        with self.assertRaises(TypeError):
            IncompletePredictor()  # type: ignore[abstract]

    def test_concrete_subclass_works(self):
        class DummyPredictor(PredictorPort):
            def set_image(self, image):
                """No-op stub for ABC compliance."""

            def predict(self, prompt):
                masks = np.zeros((3, 4, 4), dtype=np.uint8)
                ious = np.array([0.5, 0.8, 0.3], dtype=np.float32)
                return masks, ious

        predictor = DummyPredictor()
        predictor.set_image(np.zeros((4, 4, 3), dtype=np.uint8))
        masks, ious = predictor.predict([{"type": "point", "data": [1, 1], "label": 1}])
        self.assertEqual(masks.shape, (3, 4, 4))
        self.assertEqual(ious.shape, (3,))


if __name__ == "__main__":
    unittest.main()
