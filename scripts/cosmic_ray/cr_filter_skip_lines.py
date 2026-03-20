#!/usr/bin/env python
"""
Post-init filter for cosmic-ray: skip mutations on lines with ``# pragma: no mutate``,
print(), logging.* and logger.* lines, and on guard conditions whose only purpose
is to gate a print/logging call.

Usage:
    python cr_filter_skip_lines.py <session_db_path>

Reads the cosmic-ray session DB after `cosmic-ray init`, checks each pending
work item's source line, and marks it as SKIPPED if it matches any skip pattern.
"""

import re
import sys
from functools import lru_cache
from pathlib import Path

from cosmic_ray.work_db import WorkDB, WorkResult, WorkerOutcome, use_db

PRAGMA_NO_MUTATE = re.compile(r"#\s*pragma:\s*no\s+mutate")

SKIP_LINE_PATTERNS = [
    re.compile(r"\blogging\.\w+\s*\("),
    re.compile(r"\blogger\.\w+\s*\("),
    re.compile(r"\bprint\s*\("),
]

GUARD_PATTERN = re.compile(r"^\s*if\s+.+:\s*$")


@lru_cache(maxsize=64)
def _read_file_lines(filepath: str) -> list[str]:
    try:
        return Path(filepath).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []


def _get_line(filepath: str, lineno: int) -> str:
    lines = _read_file_lines(filepath)
    if 0 < lineno <= len(lines):
        return lines[lineno - 1]
    return ""


def _line_is_log_or_print(line: str) -> bool:
    return any(p.search(line) for p in SKIP_LINE_PATTERNS)


def _is_log_guard(filepath: str, lineno: int) -> bool:
    """Check if the line is an `if ...:` whose body is only logging/print calls."""
    line = _get_line(filepath, lineno)
    if not GUARD_PATTERN.match(line):
        return False
    indent = len(line) - len(line.lstrip())
    lines = _read_file_lines(filepath)
    for subsequent in lines[lineno:]:
        stripped = subsequent.strip()
        if not stripped:
            continue
        sub_indent = len(subsequent) - len(subsequent.lstrip())
        if sub_indent <= indent:
            break
        if not _line_is_log_or_print(subsequent):
            return False
    return True


def should_skip(filepath: str, lineno: int) -> bool:
    line = _get_line(filepath, lineno)
    if PRAGMA_NO_MUTATE.search(line):
        return True
    if _line_is_log_or_print(line):
        return True
    if _is_log_guard(filepath, lineno):
        return True
    return False


def filter_session(db_path: str) -> None:
    skipped_result = WorkResult(worker_outcome=WorkerOutcome.SKIPPED)
    skip_count = 0

    with use_db(db_path, WorkDB.Mode.open) as db:
        for work_item in list(db.pending_work_items):
            for mutation in work_item.mutations:
                if should_skip(str(mutation.module_path), mutation.start_pos[0]):
                    db.set_result(work_item.job_id, skipped_result)
                    skip_count += 1
                    break

    print(f"Skipped {skip_count} mutation(s) on print/logging lines and their guards.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <session.sqlite>", file=sys.stderr)
        sys.exit(1)
    filter_session(sys.argv[1])
