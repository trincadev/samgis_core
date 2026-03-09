"""Fixtures for prediction_api integration tests."""

from pathlib import Path

import numpy as np
import pytest

from samgis_core.prediction_api.model_registry import (
    DEFAULT_MODEL,
    get_model_dir,
    is_model_downloaded,
)

# Legacy fallback: local symlink used before model_downloader existed.
_SAM2_MODELS_LEGACY = Path(__file__).resolve().parents[2] / "sam2_models"


def _ensure_model() -> Path:
    """Return model directory, downloading if needed. Raises Skip if unavailable."""
    # 1. Check default location (~/.samgis/models/<variant>)
    if is_model_downloaded():
        return get_model_dir()

    # 2. Attempt download
    download_err: Exception | None = None
    try:
        from samgis_core.prediction_api.model_downloader import download_model

        return download_model()
    except Exception as exc:  # noqa: BLE001
        download_err = exc

    # 3. Legacy symlink fallback
    if _SAM2_MODELS_LEGACY.exists():
        return _SAM2_MODELS_LEGACY

    pytest.skip(
        f"Model {DEFAULT_MODEL} not available and download failed: '{download_err}'"
    )


@pytest.fixture(scope="module")
def model_dir():
    """Resolve model directory: default location → download → legacy symlink."""
    return str(_ensure_model())


@pytest.fixture(scope="module")
def predictor(model_dir):
    """Construct a real Sam2OnnxPredictor once per module."""
    from samgis_core.prediction_api.sam2_adapter import Sam2OnnxPredictor

    return Sam2OnnxPredictor(model_dir=model_dir)


@pytest.fixture()
def synthetic_image():
    """256x256 RGB image: white 80x80 square on black background."""
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[88:168, 88:168] = 255
    return img
