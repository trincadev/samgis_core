"""End-to-end integration tests for the SAM2 ONNX prediction pipeline.

Requires real ONNX models (auto-downloaded from HF, or in ~/.samgis/models/).
Skipped automatically when unavailable. Run with: python -m pytest -m integration
"""

import unittest

import numpy as np
import pytest


@pytest.mark.integration
class TestPipelinePointPrompt(unittest.TestCase):
    """Full pipeline: synthetic image + point prompt."""

    @pytest.fixture(autouse=True)
    def _setup(self, predictor, synthetic_image):
        self.predictor = predictor
        self.image = synthetic_image

    def test_mask_shape_and_dtype(self):
        self.predictor.set_image(self.image)
        prompt = [{"type": "point", "data": [128, 128], "label": 1}]
        masks, ious = self.predictor.predict(prompt)

        self.assertEqual(len(masks.shape), 3)
        self.assertEqual(masks.shape[0], 3)
        self.assertEqual(masks.dtype, np.uint8)

    def test_mask_values_binary(self):
        self.predictor.set_image(self.image)
        prompt = [{"type": "point", "data": [128, 128], "label": 1}]
        masks, _ = self.predictor.predict(prompt)

        unique = set(np.unique(masks))
        self.assertTrue(unique.issubset({0, 255}))

    def test_iou_range(self):
        self.predictor.set_image(self.image)
        prompt = [{"type": "point", "data": [128, 128], "label": 1}]
        _, ious = self.predictor.predict(prompt)

        self.assertEqual(ious.dtype, np.float32)
        self.assertTrue(np.all(ious >= 0.0))
        self.assertTrue(np.all(ious <= 1.0))

    def test_mask_has_nonzero_pixels(self):
        self.predictor.set_image(self.image)
        prompt = [{"type": "point", "data": [128, 128], "label": 1}]
        masks, _ = self.predictor.predict(prompt)

        self.assertTrue(np.any(masks > 0), "expected at least some foreground pixels")


@pytest.mark.integration
class TestPipelineBoxPrompt(unittest.TestCase):
    """Full pipeline: synthetic image + box prompt."""

    @pytest.fixture(autouse=True)
    def _setup(self, predictor, synthetic_image):
        self.predictor = predictor
        self.image = synthetic_image

    def test_box_prompt_returns_valid_masks(self):
        self.predictor.set_image(self.image)
        prompt = [{"type": "rectangle", "data": [88, 88, 168, 168], "label": 0}]
        masks, ious = self.predictor.predict(prompt)

        self.assertEqual(len(masks.shape), 3)
        self.assertEqual(masks.dtype, np.uint8)
        self.assertTrue(set(np.unique(masks)).issubset({0, 255}))
        self.assertEqual(ious.shape[0], masks.shape[0])


@pytest.mark.integration
class TestPipelineMixedPrompt(unittest.TestCase):
    """Full pipeline: point + box combined."""

    @pytest.fixture(autouse=True)
    def _setup(self, predictor, synthetic_image):
        self.predictor = predictor
        self.image = synthetic_image

    def test_mixed_prompt_returns_valid_output(self):
        self.predictor.set_image(self.image)
        prompt = [
            {"type": "point", "data": [128, 128], "label": 1},
            {"type": "rectangle", "data": [88, 88, 168, 168], "label": 0},
        ]
        masks, ious = self.predictor.predict(prompt)

        self.assertEqual(len(masks.shape), 3)
        self.assertEqual(masks.dtype, np.uint8)
        self.assertTrue(np.all(ious >= 0.0))
        self.assertTrue(np.all(ious <= 1.0))


@pytest.mark.integration
class TestPipelineNewImage(unittest.TestCase):
    """Verify set_image can be called again with a different image."""

    @pytest.fixture(autouse=True)
    def _setup(self, predictor, synthetic_image):
        self.predictor = predictor
        self.image = synthetic_image

    def test_set_new_image_and_predict(self):
        self.predictor.set_image(self.image)
        prompt = [{"type": "point", "data": [128, 128], "label": 1}]
        masks1, _ = self.predictor.predict(prompt)

        other = np.full((200, 300, 3), 127, dtype=np.uint8)
        self.predictor.set_image(other)
        masks2, ious2 = self.predictor.predict(prompt)

        self.assertEqual(len(masks2.shape), 3)
        self.assertEqual(masks2.dtype, np.uint8)
        self.assertEqual(ious2.dtype, np.float32)
