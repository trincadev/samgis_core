import base64
import hashlib
import unittest
from pathlib import Path

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import array_shapes, arrays

from tests.prediction_api import helper_assertions

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class TestUtilities(unittest.TestCase):
    def test_hash_calculate(self):
        from samgis_core.utilities.utilities import hash_calculate

        size = 5
        input_arr = np.arange(size**2).reshape((size, size))
        hash_output = hash_calculate(input_arr, is_file=False)
        self.assertEqual(hash_output, b"KgoWp86FwhH2tuinWOfsCfn9d+Iw6B10wwqFfdUeLeY=")

        hash_output = hash_calculate({"arr": input_arr}, is_file=False)
        self.assertEqual(hash_output, b"M/EYsBPRQLVP9T299xHyOrtT7bdCkIDaMmW2hslMays=")

        hash_output = hash_calculate("a test string...", is_file=False)
        self.assertEqual(hash_output, b"29a8JwujQklQ6MKQhPyix6G1i/7Pp0uUg5wFybKuCC0=")

        hash_output = hash_calculate("123123123", is_file=False)
        self.assertEqual(hash_output, b"ky88G1YlfOhTmsJp16q0JVDaz4gY0HXwvfGZBWKq4+8=")

        hash_output = hash_calculate(b"a byte test string...", is_file=False)
        self.assertEqual(hash_output, b"dgSt/jiqLk0HJ09Xqe/BWzMvnYiOqzWlcSCCfN767zA=")

        with self.assertRaises(ValueError):
            try:
                hash_calculate(1, is_file=False)  # type: ignore[arg-type]
            except ValueError as ve:
                self.assertEqual(
                    str(ve), "variable 'arr':1 of type '<class 'int'>' not yet handled."
                )
                raise ve

    def test_base64_encode_decode(self):
        from samgis_core.utilities.utilities import base64_decode, base64_encode

        dict_decode_encode = {
            "": [b"", ""],
            "hello": [b"aGVsbG8=", "hello"],
            "aGVsbG8=": [b"YUdWc2JHOD0=", "hello"],
        }
        for input_string, expected_output_list in dict_decode_encode.items():
            encoded_output = base64_encode(input_string)
            self.assertEqual(encoded_output, expected_output_list[0])

            input_bytes1 = bytes(input_string.encode("utf-8"))
            encoded_output = base64_encode(input_bytes1)
            self.assertEqual(encoded_output, expected_output_list[0])

            decoded_output = base64_decode(encoded_output)
            self.assertEqual(decoded_output, expected_output_list[0])

            decoded_output = base64_decode(input_string)
            self.assertEqual(decoded_output, expected_output_list[1])

        with self.assertRaises(ValueError):
            try:
                base64_encode(1)  # type: ignore[arg-type]
            except ValueError as ve:
                self.assertEqual(str(ve), "Argument must be string or bytes")
                raise ve

    def test_normalize_array(self):
        from samgis_core.utilities.utilities import normalize_array, hash_calculate

        arr = np.arange(-50, 50).reshape(10, 10)
        arr[4:7, 2:8] = 89
        normalized = normalize_array(arr)
        hash_img = hash_calculate(normalized, is_file=False)
        helper_assertions.check_hash(
            hash_img, b"UdCAAQI/QcfLG8Hzgivf7FPSegNwQSXEaXX5d0Lg1Z0="
        )
        normalized = normalize_array(arr, new_h=1)
        hash_normalized = hash_calculate(normalized, is_file=False)
        helper_assertions.check_hash(
            hash_normalized, b"CZsH43+hgXZjXTqhzW7Rv4Qd93eHfd7QU7BnObmZUsc="
        )
        normalized = normalize_array(arr, new_h=128.0, type_normalization="float")
        hash_normalized = hash_calculate(normalized, is_file=False)
        helper_assertions.check_hash(
            hash_normalized, b"+HYPe8utlYKRqrizYPdZUINuIPqv0cIWI1zKa4tscno="
        )

    def test_is_base64_rejects_invalid_padding(self):
        """validate=True rejects non-base64 bytes; validate=False would not."""
        from samgis_core.utilities.utilities import _is_base64

        # "!!!" is NOT valid base64 — validate=True should reject it
        self.assertFalse(_is_base64("!!!"))
        # Properly padded but contains invalid chars
        self.assertFalse(_is_base64("ab!d"))

    def test_is_base64_rejects_non_alphabet_in_valid_base64(self):
        """Non-alphabet chars embedded in otherwise valid base64 are rejected.

        validate=True catches these; the re-encode check (L24) is a redundant
        guard that also rejects them (stripped chars → re-encode mismatch),
        making the validate=True mutation semantically equivalent.
        """
        from samgis_core.utilities.utilities import _is_base64

        # "aGVsbG8=" encodes "hello" — valid base64
        self.assertTrue(_is_base64("aGVsbG8="))
        # Same content with whitespace / control chars mixed in
        self.assertFalse(_is_base64("aGVs bG8="))  # space
        self.assertFalse(_is_base64("aGVs\nbG8="))  # newline
        self.assertFalse(_is_base64("aGVs\x00bG8="))  # null byte
        self.assertFalse(_is_base64("aGVsbG8=\r\n"))  # trailing CRLF
        # Bytes input with non-alphabet char
        self.assertFalse(_is_base64(b"aGVs\tbG8="))  # tab

    def test_base64_decode_passthrough_non_base64(self):
        """base64_decode returns non-base64 strings unchanged."""
        from samgis_core.utilities.utilities import base64_decode

        # Strings with non-alphabet chars pass through unmodified
        self.assertEqual(base64_decode("hello world"), "hello world")
        self.assertEqual(base64_decode("not!base64"), "not!base64")
        self.assertEqual(base64_decode("aGVs bG8="), "aGVs bG8=")  # space
        # Non-string input passes through
        self.assertEqual(base64_decode(42), 42)  # type: ignore[arg-type]  # intentional: testing passthrough for wrong type
        self.assertEqual(base64_decode(b"raw bytes"), b"raw bytes")

    def test_hash_calculate_dict_key_order_matters(self):
        """sort_keys=True ensures stable hashing regardless of insertion order."""
        from samgis_core.utilities.utilities import hash_calculate

        d1 = {"z": 1, "a": 2}
        d2 = {"a": 2, "z": 1}
        h1 = hash_calculate(d1, is_file=False)
        h2 = hash_calculate(d2, is_file=False)
        self.assertEqual(h1, h2)

    def test_hash_calculate_path_traversal_blocked(self):
        """Security: paths outside allowed_root are rejected."""
        from samgis_core.utilities.utilities import hash_calculate

        with self.assertRaises(ValueError, msg="outside the allowed root"):
            hash_calculate("/etc/passwd", is_file=True)

    @given(s=st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126)))
    def test_base64_roundtrip(self, s):
        from samgis_core.utilities.utilities import base64_decode, base64_encode

        encoded = base64_encode(s).decode("utf-8")
        self.assertEqual(base64_decode(encoded), s)

    def test_normalize_array_constant_int(self):
        """Constant array (all same value) → all-zeros output with int dtype."""
        from samgis_core.utilities.utilities import normalize_array

        arr = np.full((3, 4), 7.0)
        result = normalize_array(arr, type_normalization="int")
        self.assertEqual(result.shape, arr.shape)
        self.assertTrue(np.issubdtype(result.dtype, np.integer))
        np.testing.assert_array_equal(result, np.zeros((3, 4), dtype=int))

    def test_normalize_array_constant_float(self):
        """Constant array (all same value) → all-zeros output with float dtype."""
        from samgis_core.utilities.utilities import normalize_array

        arr = np.full((2, 5), -3.14)
        result = normalize_array(arr, type_normalization="float")
        self.assertEqual(result.shape, arr.shape)
        self.assertTrue(np.issubdtype(result.dtype, np.floating))
        np.testing.assert_array_equal(result, np.zeros((2, 5), dtype=float))

    def test_normalize_array_all_nan_returns_nan(self):
        """All-NaN array → NaN-filled float output with a RuntimeWarning.

        np.nanmax/nanmin return nan (not ValueError) for all-NaN input.
        nan == nan is False, so the constant-array guard does not trigger,
        and the division nan/nan propagates NaN through the whole array.
        """
        import warnings
        from samgis_core.utilities.utilities import normalize_array

        arr = np.full((3, 3), np.nan)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = normalize_array(arr, type_normalization="float")
        self.assertEqual(result.shape, arr.shape)
        self.assertTrue(np.all(np.isnan(result)))
        self.assertTrue(
            any(issubclass(warning.category, RuntimeWarning) for warning in w)
        )

    def test_hash_calculate_real_file(self):
        from samgis_core.utilities.utilities import hash_calculate

        path = _REPO_ROOT / "samgis_core" / "__init__.py"
        result = hash_calculate(str(path), is_file=True)
        with open(path, "rb") as f:
            expected = base64.b64encode(hashlib.sha256(f.read()).digest())
        self.assertEqual(result, expected)

    def test_hash_calculate_file_not_found(self):
        from samgis_core.utilities.utilities import hash_calculate

        path = _REPO_ROOT / "samgis_core" / "nonexistent.py"
        with self.assertRaises(FileNotFoundError):
            hash_calculate(str(path), is_file=True)

    def test_hash_calculate_unsupported_type(self):
        from samgis_core.utilities.utilities import hash_calculate

        with self.assertRaises(ValueError) as ctx:
            hash_calculate(42, is_file=False)  # type: ignore[arg-type]
        self.assertIn("not yet handled", str(ctx.exception))

    def test_hash_calculate_file_text_mode(self):
        from samgis_core.utilities.utilities import hash_calculate

        path = _REPO_ROOT / "samgis_core" / "__init__.py"
        result = hash_calculate(str(path), is_file=True, read_mode="r")
        with open(path, "r") as f:
            expected = base64.b64encode(
                hashlib.sha256(f.read().encode("utf-8")).digest()
            )
        self.assertEqual(result, expected)

    def test_hash_calculate_is_file_non_path_raises_type_error(self):
        """T03: is_file=True with non-str/Path arg raises TypeError."""
        from samgis_core.utilities.utilities import hash_calculate

        with self.assertRaises(TypeError) as ctx:
            hash_calculate(42, is_file=True)  # type: ignore[arg-type]
        self.assertIn("must be str or Path", str(ctx.exception))

    @given(
        arr=arrays(
            dtype=np.float64,
            shape=array_shapes(min_dims=1, max_dims=3, min_side=2, max_side=5),
            elements=st.floats(
                min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False
            ),
        ),
    )
    def test_normalize_array_range(self, arr):
        from samgis_core.utilities.utilities import normalize_array

        result = normalize_array(arr, new_h=255.0, type_normalization="float")
        if arr.max() == arr.min():
            # Constant array → all zeros
            np.testing.assert_array_equal(result, np.zeros_like(arr, dtype=float))
        else:
            np.testing.assert_allclose(result.min(), 0.0, atol=1e-6)
            np.testing.assert_allclose(result.max(), 255.0, atol=1e-6)

    def test_normalize_array_single_element(self):
        """T11: Single-element array → all-zeros (min==max)."""
        from samgis_core.utilities.utilities import normalize_array

        arr = np.array([5.0])
        result = normalize_array(arr, type_normalization="float")
        np.testing.assert_array_equal(result, np.zeros(1, dtype=float))

    def test_normalize_array_negative_new_h(self):
        """SIGN: new_h=-1 produces negative normalized range."""
        from samgis_core.utilities.utilities import normalize_array

        arr = np.array([0.0, 5.0, 10.0])
        result = normalize_array(arr, new_h=-1, type_normalization="float")
        np.testing.assert_allclose(result.min(), -1.0, atol=1e-6)
        np.testing.assert_allclose(result.max(), 0.0, atol=1e-6)

    def test_normalize_array_zero_new_h(self):
        """BOUNDARY: new_h=0 produces all-zeros output."""
        from samgis_core.utilities.utilities import normalize_array

        arr = np.array([1.0, 2.0, 3.0])
        result = normalize_array(arr, new_h=0, type_normalization="float")
        np.testing.assert_array_equal(result, np.zeros(3, dtype=float))

    def test_normalize_array_inf_new_h(self):
        """OVERFLOW: new_h=inf produces inf values."""
        from samgis_core.utilities.utilities import normalize_array

        arr = np.array([0.0, 1.0])
        result = normalize_array(arr, new_h=float("inf"), type_normalization="float")
        self.assertTrue(np.isinf(result).any())

    @given(
        arr=arrays(
            dtype=np.float64,
            shape=array_shapes(min_dims=1, max_dims=3, min_side=2, max_side=5),
            elements=st.floats(
                min_value=1e-6, max_value=1e3, allow_nan=False, allow_infinity=False
            ),
        ),
        scale=st.floats(
            min_value=0.1, max_value=100, allow_nan=False, allow_infinity=False
        ),
    )
    def test_normalize_array_scale_invariance(self, arr, scale):
        """Metamorphic: scaling input by positive constant doesn't change normalized output."""
        from samgis_core.utilities.utilities import normalize_array

        result_original = normalize_array(arr, new_h=255.0, type_normalization="float")
        result_scaled = normalize_array(
            arr * scale, new_h=255.0, type_normalization="float"
        )
        self.assertEqual(result_original.shape, result_scaled.shape)
        self.assertEqual(result_original.dtype, result_scaled.dtype)
        if arr.max() != arr.min():
            np.testing.assert_allclose(result_original, result_scaled, atol=1e-4)
