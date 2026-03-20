# Architecture — samgis_core

## Hexagonal overview

Domain logic lives in ports (ABCs). Adapters implement the ports and own all
external dependencies (ONNX runtime, sam2_onnx, rasterio, etc.). Source code
never imports from adapters; adapters import from ports.

```
┌──────────────────────────────────────────────────────┐
│  domain                                              │
│  ├── prediction_api/ports.py  PredictorPort          │
│  ├── geo/ports.py             VectorizerPort         │
│  └── geo/types.py             value objects          │
│                                                      │
│  adapters (depend on domain, not vice-versa)         │
│  ├── prediction_api/sam2_adapter.py                  │
│  └── prediction_api/prompt_adapter.py                │
│                                                      │
│  infrastructure                                      │
│  ├── prediction_api/model_registry.py  8 variants    │
│  └── prediction_api/model_downloader.py  HF download │
└──────────────────────────────────────────────────────┘
```

## Package layout

### samgis_core/ (root)
| Module | Purpose |
|--------|---------|
| `__init__.py` | Logging setup, `MODEL_FOLDER`, `app_logger` |
| `__version__.py` | Dynamic version from package metadata |

### samgis_core/prediction_api/
| Module | Purpose |
|--------|---------|
| `ports.py` | `PredictorPort` ABC — `set_image()` / `predict()` |
| `sam2_adapter.py` | `Sam2OnnxPredictor` — implements port via `sam2_onnx` |
| `prompt_adapter.py` | `prompt_to_sam2_inputs()` — ListDict → sam2_onnx arrays |
| `model_registry.py` | `MODELS` dict (8 variants), `get_model_dir`, `is_model_downloaded`, `verify_download` |
| `model_downloader.py` | `download_model()` with progress callback + SHA-256 verification |

### samgis_core/geo/
| Module | Purpose |
|--------|---------|
| `ports.py` | `VectorizerPort` ABC — mask + affine → GeoJSON |
| `types.py` | `LatLng`, `ImagePixelCoordinates`, `AffineTransform` |
| `coordinates.py` | LatLng ↔ pixel conversions, EPSG:4326 → EPSG:3857 |

### samgis_core/utilities/
| Module | Purpose |
|--------|---------|
| `type_hints.py` | Custom types: `ListDict`, `EmbeddingImage`, `StrEnum`, etc. |
| `serialize.py` | Recursive ndarray / bytes serialization |
| `utilities.py` | Base64, hashing, array ops |
| `session_logger.py` | Structlog JSON/console configuration |
| `request_context.py` | Request-scoped context: `bind_request_id()` / `clear_request_context()` |
| `create_folders_if_not_exists.py` | Safe folder creation |
| `frontend_builder.py` | Node.js/pnpm build automation |
| `plot_images.py` | Matplotlib visualization helpers |

## Prompt format

`PredictorPort.predict()` accepts `ListDict` — a list of prompt dicts:

```python
# Foreground point (label=1) / background point (label=0)
{"type": "point", "data": [x, y], "label": 1}

# Bounding box — XYXY pixel coordinates; at most 1 per call
{"type": "rectangle", "data": [x1, y1, x2, y2], "label": 0}
```

Returns:
- `masks`: `(N, H, W)` uint8 ndarray, values `{0, 255}`
- `ious`: `(N,)` float32 ndarray of IoU confidence scores

## Dependency graph

```
sam2_onnx (external)
    └── Sam2OnnxPredictor (sam2_adapter.py)
            └── PredictorPort (ports.py)
                    └── samgis_core consumers (samgis-be, samgis-web, QGIS plugin)

prompt_to_sam2_inputs (prompt_adapter.py)
    └── used by Sam2OnnxPredictor

model_registry.py (MODELS, get_model_dir, verify_download)
    └── used by model_downloader.py
    └── checksums.json (SHA-256 hashes from HF)

model_downloader.py (download_model)
    └── urllib.request.urlretrieve from HuggingFace
    └── verify_download() post-download SHA-256 check

request_context.py (bind_request_id / clear_request_context)
    └── binds request_id to structlog contextvars
    └── sam2_onnx stdlib loggers inherit it via foreign_pre_chain

geo/coordinates.py
    └── imports app_logger from samgis_core.__init__
    └── uses geo/types.py value objects
    └── fail-secure: _validate_latlng_bounds [-90,90] / _validate_mercator_bounds (-85.06, 85.06)
```

## Architectural enforcement

`import-linter` forbids domain packages (`prediction_api`, `geo`) from importing utility adapters
(`frontend_builder`, `plot_images`, `create_folders_if_not_exists`, `session_logger`).
Run: `poetry run lint-imports`.

## Testing strategy

Example-based tests (unittest.TestCase style) cover specific inputs and edge cases.
Hypothesis property-based tests verify structural invariants over randomized inputs:

| Module | Properties tested |
|--------|-------------------|
| `prompt_adapter` | N-point shape/dtype match, single rect → box, mixed prompt completeness, **point-order shape invariance (metamorphic)** |
| `coordinates` | Mercator x monotonic in longitude, pixel coords non-negative, EPSG:3857 anti-symmetry |
| `utilities` | Base64 encode/decode roundtrip, normalize\_array output range [0, new\_h], **scale invariance (metamorphic)** |
| `serialize` | Primitive idempotence, ndarray → list with values preserved |
| `model_registry` | All variants downloadable, get\_model\_dir roundtrip, size\_mb bounds |
| `model_downloader` | All variant keys accepted |

Counter-input tests cover fault types: SIGN, BOUNDARY, OVERFLOW (normalize\_array), TYPE/MISSING (prompt\_adapter), out-of-bounds lat/lng (coordinates).

Hypothesis profiles: 50 examples (default), 200 (CI via `HYPOTHESIS_PROFILE=ci`).
Configuration in `tests/conftest.py`.
