# SonarQube Hardening — v4

## Scan history

- **2026-03-02**: Initial scan, 3 CRITICAL + 2 MEDIUM + 1 convention → all resolved
- **2026-03-07**: Full security scan (SonarQube + Aikido + soak/bandit/trivy/semgrep)

## Resolved (2026-03-02)

| # | Rule | Severity | File | Line | Fix |
|---|------|----------|------|------|-----|
| 1 | python:S1186 | CRITICAL | tests/prediction_api/test_predictor_port.py | 23 | Docstring in intentional no-op stub |
| 2 | python:S1186 | CRITICAL | tests/prediction_api/test_predictor_port.py | 31 | Docstring in intentional no-op stub |
| 3 | python:S1186 | CRITICAL | tests/utilities/test_session_logger.py | 10 | Removed dead `test_client_factory` fixture |
| 4 | weak-crypto | MEDIUM | tests/utilities/test_create_folders_if_not_exists.py | 15 | `random.random()` → `uuid.uuid4().hex` |
| 5 | weak-crypto | MEDIUM | tests/utilities/test_create_folders_if_not_exists.py | 30 | `random.random()` → `uuid.uuid4().hex` |
| 6 | Convention | tests/utilities/test_session_logger.py | 52 | `raise ve` → bare `raise` |

## Resolved (2026-03-07)

| # | Rule | Severity | File | Line | Fix |
|---|------|----------|------|------|-----|
| 7 | python:S3776 | CRITICAL | samgis_core/prediction_api/model_downloader.py | 16 | Extracted `_report_progress` to module level (19→12). Commit `2c1dbaf` |
| 8 | python:S125 | MAJOR | samgis_core/utilities/frontend_builder.py | 34 | Deleted commented-out assertion block. Commit `7314d47` |
| 9 | python:S125 | MAJOR | samgis_core/utilities/frontend_builder.py | 178 | Deleted commented-out assertion. Commit `7314d47` |

## Open (2026-03-07)

| # | Rule | Severity | File | Line | Status |
|---|------|----------|------|------|--------|
| 10 | python:S1244 | MAJOR | tests/geo/test_types.py | 7,12,13 | Float equality. Accepted: exact construction values, not computed |

### Security hotspot

| # | Category | Prob | File | Line | Status |
|---|----------|------|------|------|--------|
| 1 | DoS (ReDoS) | MEDIUM | scripts/cosmic_ray/cr_filter_skip_lines.py | 25 | Non-production script. Low risk |

## Aikido SAST (2026-03-07)

3 findings, all false positives:

| Finding | File | Line | Verdict |
|---------|------|------|---------|
| SSRF via `urlretrieve` (AIK_python_B310) | model_downloader.py | 55 | URLs are hardcoded HF constants, not user input |
| LFI via `open()` (AIK_py_LFI) | model_registry.py | 82 | `_sha256_file` reads from known model paths |
| LFI via `open()` (AIK_py_LFI) | utilities.py | 52 | `hash_calculate` has `is_relative_to()` path validation |

## Soak SAST (2026-03-07)

Tools: bandit, trivy, semgrep, gitleaks, shellcheck, njsscan.

| Tool | Findings | Notes |
|------|----------|-------|
| bandit | 1 real (B310 = same as Aikido SSRF), 43 B101 assert-in-tests | B101 suppressed via `# nosec` or per-file-ignores |
| trivy | 0 dep vulnerabilities | Clean |
| semgrep | 0 | Clean |
| gitleaks | exit 126 (binary issue) | Non-blocking |
| shellcheck | 0 | Clean |
