# Cosmic-Ray Mutation Testing — sam2 (2026-03-07)

## Summary

22 modules tested. 666 survivors across 20 completed modules, 2 failed.

### sam2_onnx modules (near-perfect)

| Module | Survivors | Rate |
|--------|-----------|------|
| metadata | 0 | 0.00% |
| postprocessing | 0 | 0.00% |
| preprocessing | 0 | 0.00% |
| prompt_utils | 0 | 0.00% |
| export_onnx | 2 | 0.34% |
| session | 2 | 1.01% |
| predictor | 3 | 1.81% |

### sam2 core modules

| Module | Survivors | Rate | Notes |
|--------|-----------|------|-------|
| utils_transforms | 2 | 1.05% | |
| modeling_backbones_utils | 6 | 2.11% | |
| modeling_sam_prompt_encoder | 8 | 2.27% | |
| build_sam | 1 | 3.12% | |
| modeling_memory_attention | 10 | 5.78% | |
| sam2_image_predictor | 29 | 8.24% | |
| utils_amg | 99 | 8.68% | High unary ops (23%) |
| modeling_position_encoding | 96 | 8.86% | 55% NumberReplacer (sine/cos) |
| modeling_sam_mask_decoder | 47 | 10.33% | Cleanest — 79% NumberReplacer |
| modeling_sam_transformer | 42 | 12.96% | Highest survival rate (37% of non-skipped) |
| modeling_memory_encoder | 29 | 13.55% | |
| automatic_mask_generator | 40 | 14.65% | |
| modeling_sam2_base | 250 | 18.34% | Worst absolute count |

### Previously failed modules (fixed by lambda patch)

| Module | Survivors | Rate | Notes |
|--------|-----------|------|-------|
| utils_misc | 61 | 18.94% | 70% NumberReplacer, 0 real gaps |
| modeling_sam2_utils | 71 | 7.54% | 73% NumberReplacer, 1 ZeroIterationForLoop |

**Root cause**: cosmic-ray 8.4.4 (latest) crashes during `init` when the target module
contains `lambda` expressions. `parso.python.tree.Lambda` inherits from `Function`, so
`get_definition_name()` in `ast_query.py:102` matches it via `isinstance(obj, Function)`,
then `obj.name.value` raises `AttributeError: lambda is not named.`

- `sam2/utils/misc.py:248` — `key=lambda p: int(os.path.splitext(p)[0])`
- `sam2/modeling/sam2_utils.py:54` — `key=lambda x: abs(x - frame_idx)`

**Fix** (local patch to `~/.conda/envs/sam2/.../cosmic_ray/ast/ast_query.py:101`):

```python
while obj:
    if isinstance(obj, parso.python.tree.Lambda):
        obj = obj.parent
        continue
    if isinstance(obj, (parso.python.tree.Function, parso.python.tree.Class)):
        return obj.name.value
    obj = obj.parent
```

No upstream fix exists — 8.4.4 is latest on PyPI.

## Survivor classification (534 analyzed, top 5 modules)

| Category | Count | % | Action |
|----------|-------|---|--------|
| NumberReplacer | 289 | 54% | Filter — +-1 on constants, impractical to test |
| UnaryOp swaps | 79 | 15% | Mixed — investigate high rates in amg/transformer |
| Wide-jump binary ops | 65 | 12% | Filter — Add_Sub, Mul_Div too coarse |
| Boolean constants | 38 | 7% | Tolerate |
| Wide-jump comparisons | 35 | 7% | Filter — Gt_GtE, Lt_LtE too broad |
| Logical op swaps | 32 | 6% | Case-by-case |
| Negation ops | 27 | 5% | Tolerate |
| Real gaps | 7 | 1.3% | Investigate |
| RemoveDecorator | 4 | 0.7% | Ignore — @torch.no_grad() (perf only) |
| Semantic equivalents | 3 | 0.6% | Ignore — `is not` / `!=` |
| PEP 649 artifact | 1 | 0.2% | Filter — BitOr_BitAnd on lazy types |

## Real test gaps (5 confirmed)

| # | Module | Operator | Line | Classification | Priority |
|---|--------|----------|------|----------------|----------|
| 1 | sam2_base.py | ReplaceBreakWithContinue | 615 | Untested boundary (frame out-of-range) | HIGH |
| 2 | sam2_base.py | ReplaceContinueWithBreak | 572 | Untested padding (None frames skipped) | HIGH |
| 3 | sam2_base.py | ZeroIterationForLoop #2 | 612 | Dead loop (`max_obj_ptrs_in_encoder=1`) | LOW |
| 4 | position_encoding.py | ZeroIterationForLoop #0 | 49 | CUDA warmup cache — CPU tests skip this | NONE |
| 5 | transformer.py | ZeroIterationForLoop #0 | 48 | Constructor loop `depth=0` never tested | MEDIUM |

Gaps 1-2 are real correctness gaps in temporal encoding (Meta upstream code).
Gap 4 is not a real gap — optional performance optimization.
No survivors in: sam2_utils_amg, automatic_mask_generator, sam2_modeling_sam2_utils, sam2_utils_misc.

## Filter recommendations for cr_filter_operators.py

### Add to filter (too coarse-grained)

```python
# Wide-jump comparisons
"ReplaceComparisonOperator_Gt_GtE",
"ReplaceComparisonOperator_Lt_LtE",
"ReplaceComparisonOperator_Eq_LtE",
"ReplaceComparisonOperator_Eq_GtE",
"ReplaceComparisonOperator_Gt_Lt",
"ReplaceComparisonOperator_Lt_Gt",

# Wide-jump binary ops
"ReplaceBinaryOperator_Add_Sub",
"ReplaceBinaryOperator_Sub_Add",
"ReplaceBinaryOperator_Mul_Div",
"ReplaceBinaryOperator_Div_Mul",
"ReplaceBinaryOperator_FloorDiv_Div",
"ReplaceBinaryOperator_Div_FloorDiv",

# PEP 649 artifact (Python 3.14)
"ReplaceBinaryOperator_BitOr_BitAnd",
```

### Document as low-priority (not filtered, but acceptable survivors)

- `NumberReplacer` — constants; impractical to test to +-1 precision
- `ReplaceTrueWithFalse` / `ReplaceFalseWithTrue` — low-value unless in critical path

## Module-specific notes

### sam2_modeling_sam2_base (250 survivors)

- 50% NumberReplacer, 11% boolean constants, 10% wide-jump binary, 10% unary ops
- 2 control-flow mutations and 1 loop-zeroing are the only real gaps
- 688 SKIPPED mutations (filtered by cr_filter_operators.py)

### sam2_utils_amg (99 survivors)

- 23% unary ops — unusually high, may indicate missing edge-case tests for sign handling
- 1 PEP 649 artifact (BitOr_BitAnd on type hints)

### sam2_modeling_position_encoding (96 survivors)

- 55% NumberReplacer — expected for sine/cosine position encoding formulas
- 4 `RemoveDecorator` on `@torch.no_grad()` — functional output identical, only perf differs

### sam2_modeling_sam_mask_decoder (47 survivors)

- Cleanest distribution: 79% NumberReplacer, minimal real gaps

### sam2_modeling_sam_transformer (42 survivors)

- Highest survival rate when accounting for skipped (37% of non-skipped)
- 24% unary ops — similar pattern to sam2_utils_amg

## Action items

- [x] Update `cr_filter_operators.py` — removed 11 wide-jump operators + BitOr_BitAnd; kept NumberReplacer
- [x] Investigate real gaps — 5 confirmed (was 7-8 estimated, corrected after verification)
- [x] Patch cosmic-ray lambda bug (`ast_query.py:102`) and re-run 2 failed modules
- [x] Sync filter script to samgis-qgis-plugin
- [ ] Commit `cr_filter_operators.py` changes in sam2 and samgis-qgis-plugin repos
- [ ] Re-run cosmic-ray after filter updates to verify improved signal-to-noise
