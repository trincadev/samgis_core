"""Fixtures for prediction_api integration tests."""

from pathlib import Path

import numpy as np
import pytest

_SAM2_MODELS = Path(__file__).resolve().parents[2] / "sam2_models"


@pytest.fixture(scope="module")
def model_dir():
    """Resolve sam2_models/ symlink; skip if missing."""
    if not _SAM2_MODELS.exists():
        pytest.skip("sam2_models/ not found — skipping integration tests")
    return str(_SAM2_MODELS)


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
