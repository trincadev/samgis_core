import logging
import unittest
from collections import OrderedDict

import numpy as np
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import array_shapes, arrays, floating_dtypes

from samgis_core.utilities.serialize import serialize

test_dict_list_dict = {
    "type": "FeatureCollection",
    "name": "volcanoes",
    "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
    "features": [
        {
            "type": "Feature",
            "properties": {
                "Volcano_Number": 283010,
                "Volcano_Name": "Izu-Tobu",
                "prop_none": None,
            },
            "geometry": {"type": "Point", "coordinates": [139.098, 34.9]},
        },
        {
            "type": "Feature",
            "properties": {
                "Volcano_Number": 283020,
                "Volcano_Name": "Hakoneyama",
                "ndarray": np.array([1]),
            },
            "geometry": {"type": "Point", "coordinates": [139.021, 35.233]},
        },
    ],
}


class TestSerialize(unittest.TestCase):
    def test_serialize(self):
        from bson import ObjectId

        # remove keys with values as bson.ObjectId
        d1 = {"_id": ObjectId()}
        self.assertDictEqual(serialize(d1), dict())

        # test: serialize nd.float*, number as key => str
        np_int_4 = np.asarray([87], dtype=np.int64)[0]
        d2 = {
            "b": np.float32(45.0),
            3: 33,
            1.56: np_int_4,
            3.5: 44.0,
            "d": "b",
            "tuple": (1, 2),
        }
        expected_d2 = {"b": 45.0, 3: 33, 1.56: 87, 3.5: 44.0, "d": "b", "tuple": [1, 2]}
        serialized_d2 = serialize(d2)
        self.assertDictEqual(serialized_d2, expected_d2)

        # # nested dict of list of dict, serialize nd.array
        d3 = {"e": [{"q": 123}, {"q": 456}], "a": np.arange(1.1, 16.88).reshape(4, 4)}
        expected_d3 = {
            "e": [{"q": 123}, {"q": 456}],
            "a": [
                [1.1, 2.1, 3.1, 4.1],
                [5.1, 6.1, 7.1, 8.1],
                [9.1, 10.1, 11.1, 12.1],
                [13.1, 14.1, 15.1, 16.1],
            ],
        }
        self.assertDictEqual(serialize(d3), expected_d3)

    def test_serialize_dict_exception(self):
        from json import JSONDecodeError

        e = JSONDecodeError(msg="x", doc="what we are?", pos=111)
        exception = serialize({"k": e})
        self.assertDictEqual(
            exception,
            {
                "k": {
                    "msg": "x",
                    "type": "<class 'json.decoder.JSONDecodeError'>",
                    "doc": "what we are?",
                    "pos": 111,
                    "lineno": 1,
                    "colno": 112,
                }
            },
        )

    def test_serialize_bytes(self):
        self.assertDictEqual(
            serialize({"k": b"x"}), {"k": {"value": "eA==", "type": "bytes"}}
        )

    def test_serialize_dict_list_dict(self):
        serialized_dict_no_none = serialize(test_dict_list_dict, include_none=False)
        self.assertDictEqual(
            serialized_dict_no_none,
            {
                "type": "FeatureCollection",
                "name": "volcanoes",
                "crs": {
                    "type": "name",
                    "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"},
                },
                "features": [
                    {
                        "type": "Feature",
                        "properties": {
                            "Volcano_Number": 283010,
                            "Volcano_Name": "Izu-Tobu",
                        },
                        "geometry": {"type": "Point", "coordinates": [139.098, 34.9]},
                    },
                    {
                        "type": "Feature",
                        "properties": {
                            "Volcano_Number": 283020,
                            "Volcano_Name": "Hakoneyama",
                            "ndarray": [1],
                        },
                        "geometry": {"type": "Point", "coordinates": [139.021, 35.233]},
                    },
                ],
            },
        )

        serialized_dict_with_none = serialize(test_dict_list_dict, include_none=True)
        self.assertDictEqual(
            serialized_dict_with_none,
            {
                "type": "FeatureCollection",
                "name": "volcanoes",
                "crs": {
                    "type": "name",
                    "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"},
                },
                "features": [
                    {
                        "type": "Feature",
                        "properties": {
                            "Volcano_Number": 283010,
                            "Volcano_Name": "Izu-Tobu",
                            "prop_none": None,
                        },
                        "geometry": {"type": "Point", "coordinates": [139.098, 34.9]},
                    },
                    {
                        "type": "Feature",
                        "properties": {
                            "Volcano_Number": 283020,
                            "Volcano_Name": "Hakoneyama",
                            "ndarray": [1],
                        },
                        "geometry": {"type": "Point", "coordinates": [139.021, 35.233]},
                    },
                ],
            },
        )

    def test_serialize_list_subclass(self):
        class ListStr(list):
            pass

        ls = ListStr([1, "two", 3.0])
        result = serialize({"data": ls})
        self.assertDictEqual(result, {"data": [1, "two", 3.0]})

    def test_serialize_ordered_dict(self):
        od = OrderedDict([("b", 2), ("a", 1)])
        result = serialize(od)
        self.assertDictEqual(result, {"b": 2, "a": 1})

    def test_serialize_dict_subclass_with_custom_attrs_warns(self):
        class CustomDict(dict):
            pass

        cd = CustomDict(a=1, b=2)
        cd.extra = "hidden"  # type: ignore[attr-defined]
        with self.assertLogs("samgis_core", level=logging.WARNING) as cm:
            result = serialize(cd)
        self.assertDictEqual(result, {"a": 1, "b": 2})
        self.assertTrue(any("will not be serialized" in msg for msg in cm.output))

    def test_serialize_default_excludes_none(self):
        """Default include_none=False should exclude None-valued keys."""
        d = {"present": 42, "absent": None}
        result = serialize(d)
        self.assertIn("present", result)
        self.assertNotIn("absent", result)

    def test_serialize_object_with_none_attr_excluded(self):
        """Non-dict object: attrs with None excluded when include_none=False."""

        class Obj:
            def __init__(self):
                self.visible = "yes"
                self.hidden = None

        result = serialize(Obj())
        self.assertIn("visible", result)
        self.assertNotIn("hidden", result)

    def test_serialize_object_with_none_attr_included(self):
        """Non-dict object: attrs with None included when include_none=True."""

        class Obj:
            def __init__(self):
                self.visible = "yes"
                self.hidden = None

        result = serialize(Obj(), include_none=True)
        self.assertIn("visible", result)
        self.assertIn("hidden", result)
        self.assertIsNone(result["hidden"])

    def test_serialize_objectid_continue_not_break(self):
        """ObjectId keys are skipped, but subsequent keys are still serialized."""
        from bson import ObjectId

        d = {"_id": ObjectId(), "after_id": "kept", "also": 123}
        result = serialize(d)
        self.assertIn("after_id", result)
        self.assertIn("also", result)
        self.assertEqual(result["after_id"], "kept")
        self.assertEqual(result["also"], 123)

    @example(value=0)
    @example(value="")
    @given(
        value=st.one_of(
            st.integers(min_value=-(10**9), max_value=10**9),
            st.floats(allow_nan=False, allow_infinity=False),
            st.text(max_size=50),
            st.booleans(),
        )
    )
    def test_serialize_primitives_idempotent(self, value):
        self.assertEqual(serialize(value), value)

    @example(arr=np.array([0.0], dtype=np.float32))
    @example(arr=np.array([[1.0, -1.0]], dtype=np.float64))
    @given(
        arr=arrays(
            dtype=floating_dtypes(sizes=(32, 64)),
            shape=array_shapes(min_dims=1, max_dims=3, min_side=1, max_side=5),
            elements=st.floats(
                min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False
            ),
        )
    )
    def test_serialize_ndarray_produces_list(self, arr):
        result = serialize(arr)
        self.assertIsInstance(result, list)
        np.testing.assert_allclose(np.array(result), arr, rtol=1e-5)

    def test_serialize_none_returns_none(self):
        """T12: Top-level None input returns None."""
        self.assertIsNone(serialize(None))

    def test_serialize_error_fallback(self):
        """T13: Object whose serialization fails returns string representation."""

        class Broken:
            @property
            def __dict__(self):  # type: ignore[override]  # intentional: testing error fallback
                raise RuntimeError("broken __dict__")

            def __str__(self):
                return "BrokenObj"

        result = serialize(Broken())
        self.assertIsInstance(result, str)
        self.assertIn("object_name:", result)
        self.assertIn("object_type_str:", result)
