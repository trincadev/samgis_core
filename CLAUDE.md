# CLAUDE.md

See [AGENTS.md](./AGENTS.md) for agent-specific instructions.

This file provides guidance to Claude Code when working with this repository.

## Project Overview

`samgis_core` is the core library for the [samgis-be](https://gitlab.com/aletrn/samgis) backend. It provides ML inference (Segment Anything Model via ONNX Runtime), serialization, utilities, and structured logging. Installed as a dependency by `samgis-be` and `samgis-web`.

**Python:** >=3.12, <3.15
**Build system:** Poetry (poetry-core >=2.0)

## Project Structure

```
samgis_core/
├── __init__.py                             # Logging setup (structlog + dotenv)
├── __version__.py                          # Dynamic version from package metadata
├── prediction_api/
│   ├── ports.py                            # PredictorPort ABC (set_image/predict)
│   ├── sam2_adapter.py                     # Sam2OnnxPredictor (implements PredictorPort)
│   ├── prompt_adapter.py                   # prompt_to_sam2_inputs (ListDict → arrays)
│   ├── model_registry.py                   # MODELS dict (8 variants), get_model_dir, is_model_downloaded
│   └── model_downloader.py                 # download_model() with optional progress callback
├── geo/
│   ├── ports.py                            # VectorizerPort ABC (mask → GeoJSON)
│   ├── types.py                            # LatLng, ImagePixelCoordinates, AffineTransform
│   └── coordinates.py                      # latlng↔pixel conversion, CRS helpers
└── utilities/
    ├── type_hints.py                       # Custom types (ListStr, ListDict), MatplotlibBackend StrEnum
    ├── serialize.py                        # Recursive object/ndarray/bytes serialization
    ├── utilities.py                        # Base64, hashing, array operations
    ├── create_folders_if_not_exists.py     # Safe folder creation
    ├── frontend_builder.py                 # Node.js/pnpm build automation
    ├── session_logger.py                   # Structlog JSON/console configuration
    ├── request_context.py                  # Request-scoped context (bind_request_id/clear)
    └── plot_images.py                      # Matplotlib visualization helpers

scripts/
└── cosmic_ray/
    ├── run_cosmic_ray.sh                   # Per-module mutation testing runner
    ├── cr_filter_skip_lines.py             # Skip print/logging line mutations
    └── cr_dump.py                          # JSON dump (handles SKIPPED items)

tests/
├── events/                                 # Test fixtures (.npy, .npz, images)
├── prediction_api/                         # Tests for ML inference
├── geo/                                    # Tests for geo modules
└── utilities/                              # Tests for all utility modules
```

## Development Setup

```bash
# For normal development, install all dependencies including test and onnxruntime
poetry install --with test --with onnxruntime

# ML models are resolved via model_registry (default: ~/.samgis/models/)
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

## Mutation Testing

```bash
# Run cosmic-ray on a single module
./scripts/cosmic_ray/run_cosmic_ray.sh samgis_core/utilities/serialize.py

# Run all testable modules
./scripts/cosmic_ray/run_cosmic_ray.sh --all

# Regenerate reports from existing session
./scripts/cosmic_ray/run_cosmic_ray.sh --report-only samgis_core/utilities/serialize.py
```

Output goes to `cosmic_ray_output/<module_slug>/`. Config: `cosmic-ray.toml` (whole-package).

## Key Configuration

- Model paths resolved via `model_registry.get_model_dir()` (default: `~/.samgis/models/<variant>/`)
- `LOG_LEVEL` env var: logging level (default: `INFO`)
- `LOG_JSON_FORMAT` env var: set `true` for JSON structured logs

## CI/CD

GitLab CI pipeline (`.gitlab-ci.yml`) with 3 stages:
- **build**: `python3 -m build` — auto on tags, manual on branches
- **test**: `pytest --cov` — auto on tags, manual on branches. Installs Node.js (needed by `frontend_builder` tests), poetry deps. Integration tests auto-download models from HF.
- **publish**: OIDC Trusted Publishing to PyPI (auto on tags) and TestPyPI (manual on default branch)

CI env vars: `NODE_DIR=/usr` (set in test job), `NODE_MAJOR=24`.

## Conventions

- Logging: use `app_logger` from `samgis_core` (structlog), not `print()` or bare `logging`
- Type checks: use `isinstance(obj, X)`, never `type(obj) is X`
- Exceptions: use bare `raise` in except blocks, not `raise ex`
- NumPy fixtures: use `np.load()` without `allow_pickle=True`; prefer `assert_allclose` over hash comparison for float arrays (hashes are brittle across numpy/OS versions). Use relaxed tolerances (`rtol=1e-2, atol=1e-2`) for ONNX inference outputs — results vary across CPUs/onnxruntime versions
- CI-aware tests: when mocking env vars (e.g. `NODE_DIR`, `NODE_DIR_PARENT`), always clear conflicting vars too — CI may set env vars that override mock expectations
- Tests: unittest.TestCase style; fixtures in `tests/events/`
- Git tags: bare version number (`4.1.7`), no `v` prefix
