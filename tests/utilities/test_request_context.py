import unittest

import structlog

from samgis_core.utilities.request_context import (
    bind_request_id,
    clear_request_context,
)


class TestBindRequestId(unittest.TestCase):
    def tearDown(self):
        clear_request_context()

    def test_generates_uuid4_when_no_argument(self):
        rid = bind_request_id()
        self.assertRegex(rid, r"^[0-9a-f]{32}$")

    def test_uses_provided_id(self):
        rid = bind_request_id("custom-42")
        self.assertEqual(rid, "custom-42")

    def test_successive_calls_overwrite(self):
        bind_request_id("first")
        bind_request_id("second")
        ctx = structlog.contextvars.get_contextvars()
        self.assertEqual(ctx["request_id"], "second")

    def test_id_appears_in_contextvars(self):
        rid = bind_request_id()
        ctx = structlog.contextvars.get_contextvars()
        self.assertEqual(ctx["request_id"], rid)


class TestClearRequestContext(unittest.TestCase):
    def test_clears_bound_request_id(self):
        bind_request_id("to-be-cleared")
        clear_request_context()
        ctx = structlog.contextvars.get_contextvars()
        self.assertNotIn("request_id", ctx)

    def test_clear_is_idempotent(self):
        clear_request_context()
        clear_request_context()
        ctx = structlog.contextvars.get_contextvars()
        self.assertNotIn("request_id", ctx)
