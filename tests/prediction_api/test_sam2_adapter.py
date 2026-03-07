import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from samgis_core.prediction_api.ports import PredictorPort


def _make_predictor(mock_onnx_predictor):
    """Create a Sam2OnnxPredictor with a mocked sam2_onnx module."""
    mock_session_cls = MagicMock()
    mock_predictor_cls = MagicMock(return_value=mock_onnx_predictor)

    mock_module = MagicMock()
    mock_module.Sam2OnnxSession = mock_session_cls
    mock_module.OnnxImagePredictor = mock_predictor_cls

    with patch.dict(sys.modules, {"sam2_onnx": mock_module}):
        # Force re-import so the deferred import picks up the mock
        if "samgis_core.prediction_api.sam2_adapter" in sys.modules:
            del sys.modules["samgis_core.prediction_api.sam2_adapter"]
        from samgis_core.prediction_api.sam2_adapter import Sam2OnnxPredictor

        return Sam2OnnxPredictor(model_dir="/fake/dir")


class TestSam2OnnxPredictor(unittest.TestCase):
    """Tests for Sam2OnnxPredictor with mocked sam2_onnx."""

    def test_is_predictor_port(self):
        predictor = _make_predictor(MagicMock())
        self.assertIsInstance(predictor, PredictorPort)

    def test_set_image_delegates(self):
        mock_pred = MagicMock()
        predictor = _make_predictor(mock_pred)
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        predictor.set_image(image)
        mock_pred.set_image.assert_called_once_with(image)

    def test_predict_returns_masks_and_ious(self):
        mock_pred = MagicMock()
        fake_masks = np.array(
            [
                [[0.0, 1.0], [1.0, 0.0]],
                [[1.0, 1.0], [0.0, 0.0]],
                [[0.0, 0.0], [1.0, 1.0]],
            ],
            dtype=np.float32,
        )
        fake_ious = np.array([0.3, 0.9, 0.5], dtype=np.float32)
        fake_low_res = np.zeros((3, 4, 4), dtype=np.float32)
        mock_pred.predict.return_value = (fake_masks, fake_ious, fake_low_res)

        predictor = _make_predictor(mock_pred)
        prompt = [{"type": "point", "data": [50, 75], "label": 1}]
        masks, ious = predictor.predict(prompt)

        self.assertEqual(masks.shape, (3, 2, 2))
        self.assertEqual(masks.dtype, np.uint8)
        unique_vals = set(np.unique(masks))
        self.assertTrue(unique_vals.issubset({0, 255}))
        np.testing.assert_array_equal(ious, fake_ious)

    def test_predict_mask_thresholding(self):
        mock_pred = MagicMock()
        fake_masks = np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32)
        fake_ious = np.array([0.8], dtype=np.float32)
        mock_pred.predict.return_value = (fake_masks, fake_ious, np.zeros((1, 4, 4)))

        predictor = _make_predictor(mock_pred)
        prompt = [{"type": "point", "data": [1, 1], "label": 1}]
        masks, _ = predictor.predict(prompt)

        np.testing.assert_array_equal(masks[0, 0], [0, 255, 255])

    def test_predict_with_box_prompt(self):
        mock_pred = MagicMock()
        fake_masks = np.zeros((3, 4, 4), dtype=np.float32)
        fake_ious = np.array([0.5, 0.6, 0.7], dtype=np.float32)
        mock_pred.predict.return_value = (fake_masks, fake_ious, np.zeros((3, 4, 4)))

        predictor = _make_predictor(mock_pred)
        prompt = [{"type": "rectangle", "data": [10, 20, 100, 200], "label": 0}]
        predictor.predict(prompt)

        call_kwargs = mock_pred.predict.call_args[1]
        self.assertIsNone(call_kwargs["point_coords"])
        self.assertIsNone(call_kwargs["point_labels"])
        np.testing.assert_array_equal(call_kwargs["box"], [10, 20, 100, 200])
        self.assertTrue(call_kwargs["normalize_coords"])

    def test_predict_with_mixed_prompt(self):
        mock_pred = MagicMock()
        fake_masks = np.zeros((3, 4, 4), dtype=np.float32)
        fake_ious = np.array([0.5, 0.6, 0.7], dtype=np.float32)
        mock_pred.predict.return_value = (fake_masks, fake_ious, np.zeros((3, 4, 4)))

        predictor = _make_predictor(mock_pred)
        prompt = [
            {"type": "point", "data": [50, 75], "label": 1},
            {"type": "rectangle", "data": [10, 20, 100, 200], "label": 0},
        ]
        predictor.predict(prompt)

        call_kwargs = mock_pred.predict.call_args[1]
        np.testing.assert_array_equal(call_kwargs["point_coords"], [[50, 75]])
        np.testing.assert_array_equal(call_kwargs["point_labels"], [1])
        np.testing.assert_array_equal(call_kwargs["box"], [10, 20, 100, 200])

    def test_predict_empty_prompt_raises(self):
        predictor = _make_predictor(MagicMock())
        with self.assertRaises(ValueError):
            predictor.predict([])

    @given(
        raw_masks=arrays(
            np.float32,
            st.tuples(st.just(3), st.integers(1, 16), st.integers(1, 16)),
            elements=st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False),
        ),
        raw_ious=arrays(np.float32, (3,), elements=st.floats(0.0, 1.0)),
    )
    def test_thresholding_always_produces_binary_uint8(self, raw_masks, raw_ious):
        """Any float32 masks → output is always uint8 with values in {0, 255}."""
        mock_pred = MagicMock()
        mock_pred.predict.return_value = (
            raw_masks,
            raw_ious,
            np.zeros((3, 4, 4), dtype=np.float32),
        )
        predictor = _make_predictor(mock_pred)
        prompt = [{"type": "point", "data": [1, 1], "label": 1}]
        masks, ious = predictor.predict(prompt)

        self.assertEqual(masks.dtype, np.uint8)
        self.assertTrue(set(np.unique(masks)).issubset({0, 255}))
        np.testing.assert_array_equal(ious, raw_ious)


if __name__ == "__main__":
    unittest.main()
