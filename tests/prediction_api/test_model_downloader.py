import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, call


from samgis_core.prediction_api.model_registry import MODELS, DEFAULT_MODEL


class TestDownloadModel(unittest.TestCase):
    def _call(self, variant=DEFAULT_MODEL, **kwargs):
        from samgis_core.prediction_api.model_downloader import download_model
        return download_model(variant, **kwargs)

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_downloads_all_files(self, mock_retrieve):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            self._call(target_dir=target)
            expected_count = len(MODELS[DEFAULT_MODEL]["files"])
            self.assertEqual(mock_retrieve.call_count, expected_count)

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_returns_model_dir(self, mock_retrieve):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            result = self._call(target_dir=target)
            self.assertEqual(result, target)

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_skips_existing_files(self, mock_retrieve):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            target.mkdir()
            for local_name in MODELS[DEFAULT_MODEL]["files"].values():
                (target / local_name).write_text("fake")
            self._call(target_dir=target)
            mock_retrieve.assert_not_called()

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_skips_only_existing_downloads_rest(self, mock_retrieve):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            target.mkdir()
            files = list(MODELS[DEFAULT_MODEL]["files"].values())
            # Create only the first file
            (target / files[0]).write_text("fake")
            self._call(target_dir=target)
            self.assertEqual(mock_retrieve.call_count, len(files) - 1)

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_calls_correct_urls(self, mock_retrieve):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            self._call(target_dir=target)
            model_info = MODELS[DEFAULT_MODEL]
            for remote, local in model_info["files"].items():
                expected_url = model_info["urls"][remote]
                expected_path = str(target / local)
                # Find the call with this URL
                matching = [c for c in mock_retrieve.call_args_list if c[0][0] == expected_url]
                self.assertEqual(len(matching), 1, f"Expected one call for {expected_url}")
                self.assertEqual(matching[0][0][1], expected_path)

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_on_progress_called(self, mock_retrieve):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            progress = []
            self._call(target_dir=target, on_progress=lambda pct, msg: progress.append((pct, msg)))
            self.assertTrue(progress)
            self.assertEqual(progress[-1][0], 100)

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_on_progress_skip_existing(self, mock_retrieve):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            target.mkdir()
            for local_name in MODELS[DEFAULT_MODEL]["files"].values():
                (target / local_name).write_text("fake")
            progress = []
            self._call(target_dir=target, on_progress=lambda pct, msg: progress.append((pct, msg)))
            # All files skipped, final message is "Done"
            non_final = [(pct, msg) for pct, msg in progress if msg and pct < 100]
            self.assertTrue(all("Skipped" in msg for _, msg in non_final))
            self.assertEqual(progress[-1][0], 100)

    def test_unknown_variant_raises_key_error(self):
        with self.assertRaises(KeyError):
            self._call(variant="nonexistent_model")

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_download_error_propagates(self, mock_retrieve):
        mock_retrieve.side_effect = OSError("network error")
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            with self.assertRaises(OSError) as ctx:
                self._call(target_dir=target)
            self.assertIn("network error", str(ctx.exception))

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_creates_target_dir(self, mock_retrieve):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "deep" / "nested" / "model"
            self._call(target_dir=target)
            self.assertTrue(target.is_dir())
