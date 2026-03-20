import unittest

import numpy as np
from hypothesis import example, given
from hypothesis import strategies as st

from samgis_core.prediction_api.prompt_adapter import prompt_to_sam2_inputs

_finite_float = st.floats(
    min_value=-1e6,
    max_value=1e6,
    allow_nan=False,
    allow_infinity=False,
)
_point_entry = st.fixed_dictionaries(
    {
        "type": st.just("point"),
        "data": st.lists(_finite_float, min_size=2, max_size=2),
        "label": st.sampled_from([0, 1]),
    }
)
_rect_entry = st.fixed_dictionaries(
    {
        "type": st.just("rectangle"),
        "data": st.lists(_finite_float, min_size=4, max_size=4),
        "label": st.just(0),
    }
)


class TestPromptToSam2Inputs(unittest.TestCase):
    def test_single_foreground_point(self):
        prompt = [{"type": "point", "data": [100, 200], "label": 1}]
        coords, labels, box = prompt_to_sam2_inputs(prompt)
        assert coords is not None
        assert labels is not None
        np.testing.assert_array_equal(coords, [[100, 200]])
        np.testing.assert_array_equal(labels, [1])
        self.assertIsNone(box)
        self.assertEqual(coords.dtype, np.float32)
        self.assertEqual(labels.dtype, np.int32)

    def test_single_background_point(self):
        prompt = [{"type": "point", "data": [50, 75], "label": 0}]
        coords, labels, box = prompt_to_sam2_inputs(prompt)
        assert coords is not None
        assert labels is not None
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
        assert box is not None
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
        assert coords is not None
        np.testing.assert_array_almost_equal(coords, [[10.5, 20.7]])

    @example(points=[{"type": "point", "data": [0.0, 0.0], "label": 1}])
    @example(
        points=[
            {"type": "point", "data": [0.0, 0.0], "label": 0},
            {"type": "point", "data": [1.0, 1.0], "label": 1},
        ]
    )
    @given(points=st.lists(_point_entry, min_size=1, max_size=10))
    def test_n_points_shapes_match(self, points):
        coords, labels, box = prompt_to_sam2_inputs(points)
        assert coords is not None
        assert labels is not None
        n = len(points)
        self.assertEqual(coords.shape, (n, 2))
        self.assertEqual(labels.shape, (n,))
        self.assertEqual(coords.dtype, np.float32)
        self.assertEqual(labels.dtype, np.int32)
        self.assertIsNone(box)

    @example(rect={"type": "rectangle", "data": [0.0, 0.0, 1.0, 1.0], "label": 0})
    @given(rect=_rect_entry)
    def test_single_rect_produces_box(self, rect):
        coords, labels, box = prompt_to_sam2_inputs([rect])
        self.assertIsNone(coords)
        self.assertIsNone(labels)
        assert box is not None
        self.assertEqual(box.shape, (4,))
        self.assertEqual(box.dtype, np.float32)

    @example(
        points=[{"type": "point", "data": [0.0, 0.0], "label": 1}],
        rect={"type": "rectangle", "data": [0.0, 0.0, 10.0, 10.0], "label": 0},
    )
    @given(
        points=st.lists(_point_entry, min_size=1, max_size=5),
        rect=_rect_entry,
    )
    def test_points_plus_one_rect_all_present(self, points, rect):
        coords, labels, box = prompt_to_sam2_inputs(points + [rect])
        assert coords is not None
        assert labels is not None
        assert box is not None
        self.assertEqual(coords.shape[0], len(points))
        self.assertEqual(box.shape, (4,))

    def test_missing_data_key_raises_key_error(self):
        """T04: Entry without 'data' key raises KeyError."""
        prompt = [{"type": "point", "label": 1}]
        with self.assertRaises(KeyError):
            prompt_to_sam2_inputs(prompt)

    def test_missing_type_key_raises_value_error(self):
        """T14: Entry without 'type' key → .get() returns None → ValueError."""
        prompt = [{"data": [1, 2], "label": 1}]
        with self.assertRaises(ValueError) as ctx:
            prompt_to_sam2_inputs(prompt)
        self.assertIn("unknown prompt type: None", str(ctx.exception))

    @example(n_points=2, seed=0)
    @example(n_points=10, seed=2**32 - 1)
    @given(
        n_points=st.integers(min_value=2, max_value=10),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
    )
    def test_point_order_shape_invariance(self, n_points, seed):
        """Metamorphic: reordering points doesn't change output shapes."""
        import random as _random

        rng = _random.Random(seed)
        points = [
            {"type": "point", "data": [float(i), float(i + 1)], "label": 1}
            for i in range(n_points)
        ]
        coords1, labels1, box1 = prompt_to_sam2_inputs(points)
        shuffled = list(points)
        rng.shuffle(shuffled)
        coords2, labels2, box2 = prompt_to_sam2_inputs(shuffled)
        assert coords1 is not None and coords2 is not None
        assert labels1 is not None and labels2 is not None
        self.assertEqual(coords1.shape, coords2.shape)
        self.assertEqual(labels1.shape, labels2.shape)
        self.assertEqual(coords1.dtype, coords2.dtype)
        self.assertEqual(labels1.dtype, labels2.dtype)
        self.assertIsNone(box1)
        self.assertIsNone(box2)

    def test_point_wrong_data_length_short(self):
        """Wrong shape: point data has 1 element instead of 2."""
        prompt = [{"type": "point", "data": [1], "label": 1}]
        with self.assertRaises(ValueError):
            prompt_to_sam2_inputs(prompt)

    def test_point_wrong_data_length_long(self):
        """Wrong shape: point data has 3 elements instead of 2."""
        prompt = [{"type": "point", "data": [1, 2, 3], "label": 1}]
        with self.assertRaises(ValueError):
            prompt_to_sam2_inputs(prompt)

    def test_rectangle_wrong_data_length(self):
        """Wrong shape: rectangle data has 3 elements instead of 4."""
        prompt = [{"type": "rectangle", "data": [1, 2, 3], "label": 0}]
        with self.assertRaises(ValueError):
            prompt_to_sam2_inputs(prompt)

    def test_non_numeric_data_raises(self):
        """Non-numeric data values cause numpy conversion error."""
        prompt = [{"type": "point", "data": ["a", "b"], "label": 1}]
        with self.assertRaises((ValueError, TypeError)):
            prompt_to_sam2_inputs(prompt)


if __name__ == "__main__":
    unittest.main()
