import unittest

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
    def test_true_when_all_files_present(self, tmp_path=None):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            from pathlib import Path
            tmp = Path(td)
            variant = DEFAULT_MODEL
            model_dir = tmp / variant
            model_dir.mkdir()
            for local_name in MODELS[variant]["files"].values():
                (model_dir / local_name).write_text("fake")
            import samgis_core.prediction_api.model_registry as mr
            original = mr.DEFAULT_MODELS_DIR
            try:
                mr.DEFAULT_MODELS_DIR = tmp
                self.assertTrue(is_model_downloaded(variant))
            finally:
                mr.DEFAULT_MODELS_DIR = original

    def test_false_when_missing_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            from pathlib import Path
            tmp = Path(td)
            variant = DEFAULT_MODEL
            model_dir = tmp / variant
            model_dir.mkdir()
            files = list(MODELS[variant]["files"].values())
            for f in files[:-1]:
                (model_dir / f).write_text("fake")
            import samgis_core.prediction_api.model_registry as mr
            original = mr.DEFAULT_MODELS_DIR
            try:
                mr.DEFAULT_MODELS_DIR = tmp
                self.assertFalse(is_model_downloaded(variant))
            finally:
                mr.DEFAULT_MODELS_DIR = original

    def test_false_when_dir_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            from pathlib import Path
            tmp = Path(td) / "nonexistent"
            import samgis_core.prediction_api.model_registry as mr
            original = mr.DEFAULT_MODELS_DIR
            try:
                mr.DEFAULT_MODELS_DIR = tmp
                self.assertFalse(is_model_downloaded(DEFAULT_MODEL))
            finally:
                mr.DEFAULT_MODELS_DIR = original
