# TODO — samgis_core v4

## Status

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | PredictorPort abstraction + Sam2OnnxPredictor adapter | Done |
| 2 | SonarQube hardening (S1186, weak-crypto) | Done |
| 3 | Aikido SAST LFI mitigation (hash_calculate) | Done |
| 4 | Hypothesis property-based tests (10 tests, 4 modules) | Done |
| 5 | Request-scoped logging (request_context.py + sam2_onnx stdlib loggers) | Done |

## Open

- [ ] Integration: update samgis-be to use PredictorPort
- [ ] Integration: update samgis-web to use PredictorPort
- [ ] QGIS plugin: vendor samgis_core for plugin distribution
- [x] Cleanup: removed legacy sam_onnx2.py / sam_onnx_inference.py and their tests
- [ ] CI: verify OIDC Trusted Publishing works from v4 branch tags
- [ ] geo: implement VectorizerPort adapter (geo/ports.py has the ABC, no adapter yet)

## Docs

- [Architecture](docs/architecture.md) — hex layout, packages, prompt format
- [SonarQube hardening](docs/sonarqube_hardening.md) — findings resolved
