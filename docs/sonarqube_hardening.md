# SonarQube Hardening — v4

Findings from SonarQube scan (2026-03-02) on branch `v4`.

## Resolved

| # | Rule | Severity | File | Line | Fix |
|---|------|----------|------|------|-----|
| 1 | python:S1186 | CRITICAL | tests/prediction_api/test_predictor_port.py | 23 | Docstring in intentional no-op stub |
| 2 | python:S1186 | CRITICAL | tests/prediction_api/test_predictor_port.py | 31 | Docstring in intentional no-op stub |
| 3 | python:S1186 | CRITICAL | tests/utilities/test_session_logger.py | 10 | Removed dead `test_client_factory` fixture |
| 4 | weak-crypto | MEDIUM | tests/utilities/test_create_folders_if_not_exists.py | 15 | `random.random()` → `uuid.uuid4().hex` |
| 5 | weak-crypto | MEDIUM | tests/utilities/test_create_folders_if_not_exists.py | 30 | `random.random()` → `uuid.uuid4().hex` |

## Additional

| # | Type | File | Line | Fix |
|---|------|------|------|-----|
| 6 | Convention | tests/utilities/test_session_logger.py | 52 | `raise ve` → bare `raise` |

## Aikido SAST

One LFI finding in `samgis_core/utilities/utilities.py:hash_calculate()` — mitigated with
`Path.resolve()` + `is_relative_to()` prefix check. Aikido re-scan still flags it (SAST
doesn't track data flow through guards) — confirmed false positive.
