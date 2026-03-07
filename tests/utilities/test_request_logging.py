"""Verify request-scoped logging flows through sam2_onnx stdlib loggers."""

import io
import json
import logging
import unittest

import structlog

from samgis_core.utilities.request_context import (
    bind_request_id,
    clear_request_context,
)
from samgis_core.utilities.session_logger import drop_color_message_key


def _make_json_handler(stream: io.StringIO) -> logging.StreamHandler:
    """Build a handler with a JSON ProcessorFormatter matching setup_logging."""
    timestamper = structlog.processors.TimeStamper(fmt="iso")
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.stdlib.ExtraAdder(),
        drop_color_message_key,
        timestamper,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
    )
    handler = logging.StreamHandler(stream)
    handler.setFormatter(formatter)
    return handler


class TestRequestLoggingIntegration(unittest.TestCase):
    """Request ID propagates from structlog contextvars to stdlib loggers."""

    def setUp(self):
        self._buf = io.StringIO()
        self._handler = _make_json_handler(self._buf)
        logging.getLogger().addHandler(self._handler)
        logging.getLogger().setLevel(logging.DEBUG)

    def tearDown(self):
        clear_request_context()
        logging.getLogger().removeHandler(self._handler)

    def _last_json_line(self) -> dict:
        self._handler.flush()
        lines = [
            line for line in self._buf.getvalue().strip().split("\n") if line.strip()
        ]
        return json.loads(lines[-1])

    def test_stdlib_logger_carries_request_id(self):
        bind_request_id("req-abc-123")

        foreign_logger = logging.getLogger("sam2_onnx.test_fake")
        foreign_logger.info("test message")

        entry = self._last_json_line()
        self.assertEqual(entry["request_id"], "req-abc-123")
        self.assertEqual(entry["logger"], "sam2_onnx.test_fake")
        self.assertEqual(entry["message"], "test message")

    def test_request_id_absent_after_clear(self):
        bind_request_id("req-will-clear")
        clear_request_context()

        foreign_logger = logging.getLogger("sam2_onnx.test_fake")
        foreign_logger.info("after clear")

        entry = self._last_json_line()
        self.assertNotIn("request_id", entry)

    def test_structlog_logger_carries_same_id(self):
        bind_request_id("req-struct-456")

        app_logger = structlog.stdlib.get_logger("samgis_core.test_fake")
        app_logger.info("structlog message")

        entry = self._last_json_line()
        self.assertEqual(entry["request_id"], "req-struct-456")
