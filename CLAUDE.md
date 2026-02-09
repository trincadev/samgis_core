# CLAUDE.md

This file provides guidance to Claude Code when working with this repository.

## Project Overview

`samgis_core` is the core library for the [samgis-be](https://gitlab.com/aletrn/samgis) backend. It provides ML inference (Segment Anything Model via ONNX Runtime), serialization, utilities, and structured logging. Installed as a dependency by `samgis-be` and `samgis-web`.

**Python:** >=3.12, <3.14
**Build system:** Poetry (poetry-core >=2.0)

## Project Structure

```
samgis_core/
├── __init__.py                             # Logging setup, PROJECT_ROOT_FOLDER, MODEL_FOLDER
├── __version__.py                          # Dynamic version from package metadata
├── prediction_api/
│   ├── sam_onnx2.py                        # SegmentAnythingONNX2 wrapper (encode/predict)
│   └── sam_onnx_inference.py               # Inference helpers (get_raster_inference)
└── utilities/
    ├── constants.py                        # DEFAULT_INPUT_SHAPE, model filenames
    ├── type_hints.py                       # Custom types, StrEnum, TypedDicts
    ├── serialize.py                        # Recursive object/ndarray/bytes serialization
    ├── utilities.py                        # Base64, hashing, array operations
    ├── create_folders_if_not_exists.py     # Safe folder creation
    ├── frontend_builder.py                 # Node.js/pnpm build automation
    ├── session_logger.py                   # Structlog JSON/console configuration
    └── plot_images.py                      # Matplotlib visualization helpers

tests/
├── events/                                 # Test fixtures (.npy, .npz, images)
├── prediction_api/                         # Tests for ML inference
└── utilities/                              # Tests for all utility modules
```

## Development Setup

```bash
# For normal development, install all dependencies including test and onnxruntime
poetry install --with test --with onnxruntime

# ML models must be available at machine_learning_models/ (symlink to sam-quantized/)
```

## Testing

```bash
# Run all tests
python -m pytest

# Run with coverage
python -m pytest --cov=samgis_core --cov-report=term-missing

# Run specific test module
python -m pytest tests/utilities/test_serialize.py -v
```

Test fixtures (`.npy`, `.npz`, images) are committed in `tests/events/`. They are NOT gitignored.

## Key Configuration

- `MODEL_FOLDER` env var: path to ONNX model files (default: `./machine_learning_models/`)
- `LOG_LEVEL` env var: logging level (default: `INFO`)
- `LOG_JSON_FORMAT` env var: set `true` for JSON structured logs

## Conventions

- Logging: use `app_logger` from `samgis_core` (structlog), not `print()` or bare `logging`
- Type checks: use `isinstance(obj, X)`, never `type(obj) is X`
- Exceptions: use bare `raise` in except blocks, not `raise ex`
- NumPy fixtures: use `np.load()` without `allow_pickle=True`; prefer `assert_allclose` over hash comparison for float arrays (hashes are brittle across numpy/OS versions)
- Tests: unittest.TestCase style; fixtures in `tests/events/`
