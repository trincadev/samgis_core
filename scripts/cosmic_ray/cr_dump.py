#!/usr/bin/env python
"""Replacement for `cosmic-ray dump` that handles skipped items (test_outcome=None).

Usage:
    python cr_dump.py <session.sqlite>
"""

import json
import sys

import attrs  # type: ignore[import-untyped]

from cosmic_ray.work_db import WorkDB, use_db  # type: ignore[import-untyped]


def _item_to_dict(work_item):
    d = attrs.asdict(work_item)
    for m in d["mutations"]:
        m["module_path"] = str(m["module_path"])
    return d


def _result_to_dict(result):
    d = attrs.asdict(result)
    d["worker_outcome"] = d["worker_outcome"].value
    d["test_outcome"] = (
        d["test_outcome"].value if d["test_outcome"] is not None else None
    )
    return d


def dump(db_path: str) -> None:
    with use_db(db_path, WorkDB.Mode.open) as db:
        for work_item, result in db.completed_work_items:
            print(json.dumps((_item_to_dict(work_item), _result_to_dict(result))))
        for work_item in db.pending_work_items:
            print(json.dumps((_item_to_dict(work_item), None)))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <session.sqlite>", file=sys.stderr)
        sys.exit(1)
    dump(sys.argv[1])
