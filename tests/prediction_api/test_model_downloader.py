import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import example, given
from hypothesis import strategies as st

from samgis_core.prediction_api.model_registry import MODELS, DEFAULT_MODEL


class TestDownloadModel(unittest.TestCase):
    def setUp(self):
        patcher = patch(
            "samgis_core.prediction_api.model_downloader.verify_download",
            return_value=[],
        )
        self._mock_verify = patcher.start()
        self.addCleanup(patcher.stop)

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
                matching = [
                    c for c in mock_retrieve.call_args_list if c[0][0] == expected_url
                ]
                self.assertEqual(
                    len(matching), 1, f"Expected one call for {expected_url}"
                )
                self.assertEqual(matching[0][0][1], expected_path)

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_on_progress_called(self, mock_retrieve):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            progress = []
            self._call(
                target_dir=target,
                on_progress=lambda pct, msg: progress.append((pct, msg)),
            )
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
            self._call(
                target_dir=target,
                on_progress=lambda pct, msg: progress.append((pct, msg)),
            )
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

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_reporthook_invokes_on_progress(self, mock_retrieve):
        """Verify _reporthook wires through to on_progress callback."""
        progress = []

        def fake_retrieve(url, path, reporthook):
            # Simulate 3 blocks of a 3072-byte file
            reporthook(0, 1024, 3072)
            reporthook(1, 1024, 3072)
            reporthook(2, 1024, 3072)
            reporthook(3, 1024, 3072)

        mock_retrieve.side_effect = fake_retrieve
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            self._call(
                target_dir=target,
                on_progress=lambda pct, msg: progress.append(pct),
            )
            # All progress values must be in [0, 100] and non-decreasing
            pcts = [p for p in progress if isinstance(p, int)]
            for pct in pcts:
                self.assertGreaterEqual(pct, 0)
                self.assertLessEqual(pct, 100)
            for i in range(1, len(pcts)):
                self.assertGreaterEqual(pcts[i], pcts[i - 1])

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_reporthook_unknown_total_size(self, mock_retrieve):
        """When total_size <= 0, reporthook reports 0% file progress."""
        progress = []

        def fake_retrieve(url, path, reporthook):
            reporthook(0, 1024, -1)  # unknown total
            reporthook(1, 1024, 0)  # zero total

        mock_retrieve.side_effect = fake_retrieve
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            self._call(
                target_dir=target,
                on_progress=lambda pct, msg: progress.append(pct),
            )
            # Should not crash, all pcts valid
            self.assertTrue(all(0 <= p <= 100 for p in progress))

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_no_progress_callback_does_not_crash(self, mock_retrieve):
        """download_model works without on_progress."""
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            result = self._call(target_dir=target, on_progress=None)
            self.assertEqual(result, target)

    @example(variant="sam2.1_hiera_tiny_uint8")
    @given(variant=st.sampled_from(list(MODELS.keys())))
    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_progress_monotonic_all_variants(self, mock_retrieve, variant):
        """Progress percentages are monotonically non-decreasing and in [0, 100]."""
        progress = []
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            self._call(
                variant=variant,
                target_dir=target,
                on_progress=lambda pct, msg: progress.append(pct),
            )
            for pct in progress:
                self.assertGreaterEqual(pct, 0)
                self.assertLessEqual(pct, 100)
            for i in range(1, len(progress)):
                self.assertGreaterEqual(progress[i], progress[i - 1])
            self.assertEqual(progress[-1], 100)

    @example(variant="sam2.1_hiera_large_uint8")
    @given(variant=st.sampled_from(list(MODELS.keys())))
    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_skip_existing_all_variants(self, mock_retrieve, variant):
        """All files present → no downloads for any variant."""
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            target.mkdir()
            for local_name in MODELS[variant]["files"].values():
                (target / local_name).write_text("fake")
            self._call(variant=variant, target_dir=target)
            mock_retrieve.assert_not_called()

    @patch("samgis_core.prediction_api.model_downloader.urllib.request.urlretrieve")
    def test_checksum_failure_raises_os_error(self, mock_retrieve):
        """OSError raised when verify_download reports failures."""
        self._mock_verify.return_value = ["encoder.onnx"]
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model"
            with self.assertRaises(OSError) as ctx:
                self._call(target_dir=target)
            self.assertIn("encoder.onnx", str(ctx.exception))
