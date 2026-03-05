import tempfile
import unittest
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from samgis_core.prediction_api.model_registry import (
    MODELS,
    DEFAULT_MODEL,
    DEFAULT_MODELS_DIR,
    _VARIANTS,
    get_model_dir,
    is_model_downloaded,
)


class TestModelsDict(unittest.TestCase):
    def test_has_8_variants(self):
        self.assertEqual(len(MODELS), 8)

    def test_keys_follow_naming(self):
        for key in MODELS:
            self.assertTrue(key.startswith("sam2.1_hiera_"))
            self.assertTrue(key.endswith("_uint8") or key.endswith("_fp32"))

    def test_each_model_has_required_keys(self):
        for key, info in MODELS.items():
            for field in ("label", "size_mb", "files", "urls"):
                self.assertIn(field, info, f"{key} missing '{field}'")

    def test_uint8_files_rename(self):
        for key, info in MODELS.items():
            if key.endswith("_uint8"):
                self.assertIn("encoder_uint8.onnx", info["files"])
                self.assertEqual(info["files"]["encoder_uint8.onnx"], "encoder.onnx")

    def test_fp32_files_keep_names(self):
        for key, info in MODELS.items():
            if key.endswith("_fp32"):
                self.assertIn("encoder.onnx", info["files"])
                self.assertEqual(info["files"]["encoder.onnx"], "encoder.onnx")

    def test_urls_point_to_hf(self):
        for info in MODELS.values():
            for url in info["urls"].values():
                self.assertTrue(
                    url.startswith("https://huggingface.co/aletrn/sam2-onnx-weights/"),
                )

    def test_default_model_in_models(self):
        self.assertIn(DEFAULT_MODEL, MODELS)

    def test_size_mb_values(self):
        expected = {
            "sam2.1_hiera_tiny_uint8": 32,
            "sam2.1_hiera_small_uint8": 39,
            "sam2.1_hiera_base_plus_uint8": 73,
            "sam2.1_hiera_large_uint8": 211,
            "sam2.1_hiera_tiny_fp32": 120,
            "sam2.1_hiera_small_fp32": 148,
            "sam2.1_hiera_base_plus_fp32": 281,
            "sam2.1_hiera_large_fp32": 829,
        }
        for key, size in expected.items():
            self.assertEqual(MODELS[key]["size_mb"], size, f"{key} size mismatch")

    def test_all_variants_have_both_precisions(self):
        for v in _VARIANTS:
            self.assertIn(f"sam2.1_hiera_{v}_uint8", MODELS)
            self.assertIn(f"sam2.1_hiera_{v}_fp32", MODELS)


class TestGetModelDir(unittest.TestCase):
    def test_default_variant(self):
        d = get_model_dir()
        self.assertEqual(d, DEFAULT_MODELS_DIR / DEFAULT_MODEL)

    def test_custom_variant(self):
        d = get_model_dir("sam2.1_hiera_large_fp32")
        self.assertEqual(d, DEFAULT_MODELS_DIR / "sam2.1_hiera_large_fp32")

    @given(variant=st.sampled_from(list(MODELS.keys())))
    def test_dir_is_under_default_base(self, variant):
        d = get_model_dir(variant)
        self.assertEqual(d.parent, DEFAULT_MODELS_DIR)


class TestIsModelDownloaded(unittest.TestCase):
    @staticmethod
    def _patch_models_dir(tmp):
        import samgis_core.prediction_api.model_registry as mr
        original = mr.DEFAULT_MODELS_DIR
        mr.DEFAULT_MODELS_DIR = tmp
        return mr, original

    def test_true_when_all_files_present(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            variant = DEFAULT_MODEL
            model_dir = tmp / variant
            model_dir.mkdir()
            for local_name in MODELS[variant]["files"].values():
                (model_dir / local_name).write_text("fake")
            mr, original = self._patch_models_dir(tmp)
            try:
                self.assertTrue(is_model_downloaded(variant))
            finally:
                mr.DEFAULT_MODELS_DIR = original

    def test_false_when_missing_file(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            variant = DEFAULT_MODEL
            model_dir = tmp / variant
            model_dir.mkdir()
            files = list(MODELS[variant]["files"].values())
            for f in files[:-1]:
                (model_dir / f).write_text("fake")
            mr, original = self._patch_models_dir(tmp)
            try:
                self.assertFalse(is_model_downloaded(variant))
            finally:
                mr.DEFAULT_MODELS_DIR = original

    def test_false_when_dir_missing(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "nonexistent"
            mr, original = self._patch_models_dir(tmp)
            try:
                self.assertFalse(is_model_downloaded(DEFAULT_MODEL))
            finally:
                mr.DEFAULT_MODELS_DIR = original

    @given(variant=st.sampled_from(list(MODELS.keys())))
    def test_roundtrip_all_files_then_remove_one(self, variant):
        """Create all files → True; remove any one → False."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model_dir = tmp / variant
            model_dir.mkdir()
            local_names = list(MODELS[variant]["files"].values())
            for local_name in local_names:
                (model_dir / local_name).write_text("fake")
            mr, original = self._patch_models_dir(tmp)
            try:
                self.assertTrue(is_model_downloaded(variant))
                # Remove first file
                (model_dir / local_names[0]).unlink()
                self.assertFalse(is_model_downloaded(variant))
            finally:
                mr.DEFAULT_MODELS_DIR = original
