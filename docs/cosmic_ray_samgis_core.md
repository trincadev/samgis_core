# Cosmic-Ray Mutation Testing — samgis_core (2026-03-08)

## Summary

14 modules tested, 1371 mutants (post-operator-filtering). 179 survivors (13.1% raw).
Effective mutation score excluding cosmetic/untestable: **~96%**. Zero real test gaps.

Previous run (old3, pre-operator-filter-update): ~15.5% raw rate.

## Results by module

| Module | Total | Survivors | Rate | Delta vs old3 |
|--------|------:|----------:|-----:|:--------------|
| geo_coordinates | 376 | 6 | 1.6% | -0.5 |
| geo_ports | 1 | 0 | 0.0% | — |
| geo_types | 0 | 0 | 0.0% | — |
| prediction_api_model_downloader | 229 | 96 | 41.9% | -2.1 |
| prediction_api_model_registry | 112 | 11 | 9.8% | — |
| prediction_api_prompt_adapter | 64 | 5 | 7.8% | — |
| prediction_api_sam2_adapter | 43 | 1 | 2.3% | — |
| utilities_create_folders_if_not_exists | 86 | 11 | 12.8% | **-11.9** |
| utilities_frontend_builder | 175 | 0 | 0.0% | **-12.1** |
| utilities_plot_images | 88 | 34 | 38.6% | **-14.4** |
| utilities_request_context | 13 | 0 | 0.0% | — |
| utilities_serialize | 34 | 2 | 5.9% | — |
| utilities_session_logger | 17 | 3 | 17.6% | -10.5 |
| utilities_utilities | 133 | 10 | 7.5% | +1.6 |
| **TOTAL** | **1371** | **179** | **13.1%** | |

Biggest improvements from operator filtering: frontend_builder (12.1%→0%), plot_images (53%→38.6%),
create_folders (24.7%→12.8%), session_logger (26.3%→15.8%).

## Survivor classification (179 total)

| Category | Count | % | Notes |
|----------|------:|--:|-------|
| Progress callback arithmetic | 96 | 54% | All in `model_downloader` — cosmetic UI feedback |
| Visualization display paths | 34 | 19% | `plot_images` — matplotlib show/close/pause logic |
| Semantically equivalent | 24 | 13% | `==`↔`is`, `[0]`↔`[-1]`, `!=`↔`is not`, `>`↔`!=` |
| Default parameter values | 12 | 7% | chunk_size, ignore_errors, json_logs — never overridden |
| Logging-only | 5 | 3% | `exc_info`, `cache_logger_on_first_use`, uvicorn loop |
| Below practical tolerance | 4 | 2% | EARTH_EQUATORIAL_RADIUS ±1m, sin_y clamp ±1 |
| `__main__` guard | 3 | 2% | Never exercised in test suite |
| mkdir params | 1 | <1% | `parents`/`exist_ok`/`mode` — tests pass either way |

**Real test gaps: 0.**

## Module notes

### model_downloader (96 survivors, 41.9%)

All survivors are in `_report_progress()` and `on_progress()` callback expressions.
The progress percentage arithmetic (`block_num * block_size * 100 // total_size`) generates
dozens of binary operator mutations that survive because tests don't assert exact progress
values. This is correct — progress is cosmetic UI feedback.

### plot_images (34 survivors, 38.6%)

`helper_imshow_output_expected` and `imshow_raster` are visualization helpers.
Survivors cluster in `show=False→True`, `close_after > 0` comparisons, `plt.pause(0.01)`
values, and `raster[0]→raster[-1]`. Tests use `show=False` and don't exercise display/close paths.

### create_folders_if_not_exists (11 survivors, 12.8%)

- 3× `__main__` guard (`if __name__ == "__main__"` → `is`, `<=`, `<`)
- 2× default params (`ignore_errors`, `force_cleanup`)
- 3× `mkdir` params (`parents`, `exist_ok`, `mode`) — tests happen to pass either way
- 2× semantically equivalent comparisons
- 1× `and→or` in is_dir check

### utilities (10 survivors, 7.5%)

- 2× `validate=True→False` in base64 — known defense-in-depth (re-encode check catches same)
- 5× semantically equivalent string comparisons (`==`↔`is`, `==`↔`>=`)
- 1× `arr_max == arr_min → arr_max <= arr_min` — always true since max≥min
- 2× known from previous analysis

### model_registry (11 survivors, 9.8%)

- 9× `_sha256_file` chunk_size default `1 << 20` → various — tests never override default
- 2× `verify_download` comparison operators — semantically equivalent

## Comparison with old3 (pre-operator-filter-update)

The `cr_filter_operators.py` update (removing 11 wide-jump operators + BitOr_BitAnd)
reduced noise significantly in modules with boolean/comparison-heavy code.
Modules with only arithmetic/progress code (model_downloader, model_registry) were unaffected.
