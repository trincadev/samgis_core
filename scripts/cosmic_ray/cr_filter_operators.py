#!/usr/bin/env python
"""Post-init filter for cosmic-ray: keep only high-value mutation operators.

Marks mutations from low-value operators as SKIPPED. This reduces runtime
significantly on large modules by dropping exotic swaps (Add→BitXor, Eq→Is, etc.),
VariableReplacer/Inserter, and ExceptionReplacer.

Operator selection based on Offutt 1996 (5 sufficient operators: ABS, AOR, ROR,
LCR, UOI → 99.5% mutation score) and Namin/Andrews/Murdoch ICSE 2008.

Wide-jump operators (Add_Sub, Lt_Gt, Gt_GtE, etc.) removed after sam2 cosmic-ray
analysis (2026-03-07): they produced 19% of all survivors with zero diagnostic
value. BitOr_BitAnd removed due to PEP 649 false positives on Python 3.14+.
NumberReplacer kept despite 54% noise — it catches real bugs (e.g. div-by-zero
guards, off-by-one in ranges).

Usage:
    python cr_filter_operators.py <session_db_path>
"""

import sys

from cosmic_ray.work_db import WorkDB, WorkResult, WorkerOutcome, use_db

# High-value operators to KEEP. Everything else gets skipped.
# Based on Offutt 1996 / Namin 2008: AOR, ROR, LCR, UOI + practical extras.
KEEP_OPERATORS = frozenset(
    {
        # Boolean / LCR
        "core/AddNot",
        "core/ReplaceTrueWithFalse",
        "core/ReplaceFalseWithTrue",
        "core/ReplaceAndWithOr",
        "core/ReplaceOrWithAnd",
        # Numbers
        "core/NumberReplacer",
        # Loop/control flow
        "core/ZeroIterationForLoop",
        "core/ReplaceBreakWithContinue",
        "core/ReplaceContinueWithBreak",
        # Comparison: tight swaps only (ROR)
        # Wide-jump removed (Lt_LtE, Gt_GtE, Lt_Gt, Gt_Lt): too coarse, 7% of survivors
        "core/ReplaceComparisonOperator_Eq_NotEq",
        "core/ReplaceComparisonOperator_NotEq_Eq",
        "core/ReplaceComparisonOperator_LtE_Lt",
        "core/ReplaceComparisonOperator_GtE_Gt",
        "core/ReplaceComparisonOperator_Is_IsNot",
        "core/ReplaceComparisonOperator_IsNot_Is",
        # Binary: tight swaps only (AOR)
        # Wide-jump removed (Add_Sub, Mul_Div, FloorDiv_Div, etc.): too coarse, 12% of survivors
        # BitOr_BitAnd removed: PEP 649 false positives on Python 3.14+ lazy type annotations
        "core/ReplaceBinaryOperator_BitAnd_BitOr",
        # Unary (UOI) — one of the key 5 sufficient operators
        "core/ReplaceUnaryOperator_USub_UAdd",  # sign flip: -x → +x
        "core/ReplaceUnaryOperator_UAdd_USub",  # sign flip: +x → -x
        "core/ReplaceUnaryOperator_Delete_USub",  # drop negation: -x → x
        "core/ReplaceUnaryOperator_Delete_Not",  # drop logical not: not x → x
        # Decorators — low count, catches @property/@dataclass/@staticmethod bugs
        "core/RemoveDecorator",
    }
)


def filter_operators(db_path: str) -> None:
    skipped_result = WorkResult(worker_outcome=WorkerOutcome.SKIPPED)
    skip_count = 0

    with use_db(db_path, WorkDB.Mode.open) as db:
        for work_item in list(db.pending_work_items):
            for mutation in work_item.mutations:
                if mutation.operator_name not in KEEP_OPERATORS:
                    db.set_result(work_item.job_id, skipped_result)
                    skip_count += 1
                    break

    print(f"Skipped {skip_count} mutation(s) from low-value operators.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <session.sqlite>", file=sys.stderr)
        sys.exit(1)
    filter_operators(sys.argv[1])
