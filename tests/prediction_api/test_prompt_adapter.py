import unittest

import numpy as np

from samgis_core.prediction_api.prompt_adapter import prompt_to_sam2_inputs


class TestPromptToSam2Inputs(unittest.TestCase):
    def test_single_foreground_point(self):
        prompt = [{"type": "point", "data": [100, 200], "label": 1}]
        coords, labels, box = prompt_to_sam2_inputs(prompt)
        np.testing.assert_array_equal(coords, [[100, 200]])
        np.testing.assert_array_equal(labels, [1])
        self.assertIsNone(box)
        self.assertEqual(coords.dtype, np.float32)
        self.assertEqual(labels.dtype, np.int32)

    def test_single_background_point(self):
        prompt = [{"type": "point", "data": [50, 75], "label": 0}]
        coords, labels, box = prompt_to_sam2_inputs(prompt)
        np.testing.assert_array_equal(coords, [[50, 75]])
        np.testing.assert_array_equal(labels, [0])
        self.assertIsNone(box)

    def test_multiple_points_mixed_labels(self):
        prompt = [
            {"type": "point", "data": [10, 20], "label": 1},
            {"type": "point", "data": [30, 40], "label": 0},
            {"type": "point", "data": [50, 60], "label": 1},
        ]
        coords, labels, box = prompt_to_sam2_inputs(prompt)
        np.testing.assert_array_equal(coords, [[10, 20], [30, 40], [50, 60]])
        np.testing.assert_array_equal(labels, [1, 0, 1])
        self.assertIsNone(box)

    def test_single_rectangle(self):
        prompt = [{"type": "rectangle", "data": [10, 20, 100, 200], "label": 0}]
        coords, labels, box = prompt_to_sam2_inputs(prompt)
        self.assertIsNone(coords)
        self.assertIsNone(labels)
        np.testing.assert_array_equal(box, [10, 20, 100, 200])
        self.assertEqual(box.dtype, np.float32)

    def test_point_and_rectangle(self):
        prompt = [
            {"type": "point", "data": [50, 75], "label": 1},
            {"type": "rectangle", "data": [10, 20, 100, 200], "label": 0},
        ]
        coords, labels, box = prompt_to_sam2_inputs(prompt)
        np.testing.assert_array_equal(coords, [[50, 75]])
        np.testing.assert_array_equal(labels, [1])
        np.testing.assert_array_equal(box, [10, 20, 100, 200])

    def test_empty_prompt_raises(self):
        with self.assertRaises(ValueError) as ctx:
            prompt_to_sam2_inputs([])
        self.assertIn("empty", str(ctx.exception))

    def test_multiple_rectangles_raises(self):
        prompt = [
            {"type": "rectangle", "data": [0, 0, 50, 50], "label": 0},
            {"type": "rectangle", "data": [10, 10, 60, 60], "label": 0},
        ]
        with self.assertRaises(ValueError) as ctx:
            prompt_to_sam2_inputs(prompt)
        self.assertIn("at most 1 box", str(ctx.exception))

    def test_unknown_type_raises(self):
        prompt = [{"type": "polygon", "data": [1, 2, 3], "label": 0}]
        with self.assertRaises(ValueError) as ctx:
            prompt_to_sam2_inputs(prompt)
        self.assertIn("unknown prompt type", str(ctx.exception))

    def test_float_coordinates(self):
        prompt = [{"type": "point", "data": [10.5, 20.7], "label": 1}]
        coords, labels, box = prompt_to_sam2_inputs(prompt)
        np.testing.assert_array_almost_equal(coords, [[10.5, 20.7]])


if __name__ == "__main__":
    unittest.main()
