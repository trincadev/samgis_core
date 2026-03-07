import ast
import datetime
import io
import json
import logging
import sys
from unittest import mock

import pytest
import structlog


def run_logs_msg(msg, logger, caplog):
    logger.debug(f"{msg}, debug.")
    logger.info(f"{msg}, info.")
    logger.warning(f"{msg}, warning.")
    return [ast.literal_eval(message)["event"] for message in caplog.messages]


def test_setup_logger(caplog):
    from samgis_core.utilities import session_logger

    try:
        session_logger.setup_logging(json_logs=False, log_level="INFO")
        test_logger = structlog.stdlib.get_logger(__name__)
        events_info = run_logs_msg("msg_info", test_logger, caplog)
        if events_info != ["msg_info, info.", "msg_info, warning."]:
            raise ValueError(
                f"wrong log events (INFO): {type(events_info)} => {events_info} #"
            )
        message = ast.literal_eval(caplog.messages[0])
        utcnow = datetime.datetime.now(datetime.timezone.utc)
        timestamp_fake = f"{utcnow.isoformat()}Z"
        message["timestamp"] = timestamp_fake
        logging.warning("test_setup_logger message:")
        logging.warning(msg=message)
        if message != {
            "event": "msg_info, info.",
            "func_name": "run_logs_msg",
            "level": "info",
            "lineno": 15,
            "logger": "tests.utilities.test_session_logger",
            "timestamp": timestamp_fake,
        }:
            raise ValueError(f"wrong log message: {type(message)} => {message} #")

        caplog.clear()

        session_logger.setup_logging(json_logs=False, log_level="DEBUG")
        events_debug = run_logs_msg("msg_debug", test_logger, caplog)
        logging.warning("events_debug:")
        logging.warning(events_debug)
        if events_debug != [
            "msg_debug, debug.",
            "msg_debug, info.",
            "msg_debug, warning.",
        ]:
            raise ValueError(
                f"wrong log events (DEBUG): {type(events_debug)} => {events_debug} #"
            )
    except ValueError:
        logging.error("This test will fail if executed with a custom logging level!")
        raise


def test_setup_logging_json():
    from samgis_core.utilities import session_logger

    root_logger = logging.getLogger()
    initial_handlers = root_logger.handlers[:]
    buf = io.StringIO()
    try:
        session_logger.setup_logging(json_logs=True, log_level="DEBUG")
        # Replace all handlers with a single StringIO handler so we can capture output
        for h in root_logger.handlers[:]:
            root_logger.removeHandler(h)
        stream_handler = logging.StreamHandler(buf)
        # Reuse the formatter from setup_logging by calling it again on a fresh handler
        session_logger.setup_logging(json_logs=True, log_level="DEBUG")
        for h in root_logger.handlers[:]:
            root_logger.removeHandler(h)
        # Attach the formatter from the last setup_logging call
        session_logger.setup_logging(json_logs=True, log_level="DEBUG")
        captured_handlers = root_logger.handlers[:]
        formatter = captured_handlers[0].formatter if captured_handlers else None
        for h in root_logger.handlers[:]:
            root_logger.removeHandler(h)
        if formatter:
            stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)

        test_logger = structlog.stdlib.get_logger(__name__)
        test_logger.info("json_test_message")

        output = buf.getvalue().strip()
        assert output, "Expected log output but got none"
        parsed = json.loads(output)
        assert "message" in parsed, f"Expected 'message' key in JSON log, got: {parsed}"
    finally:
        for h in root_logger.handlers[:]:
            root_logger.removeHandler(h)
        for h in initial_handlers:
            root_logger.addHandler(h)


def test_handle_exception_logs_uncaught():
    from samgis_core.utilities import session_logger

    root_logger = logging.getLogger()
    initial_handlers = root_logger.handlers[:]
    buf = io.StringIO()
    try:
        session_logger.setup_logging(json_logs=False, log_level="DEBUG")
        for h in root_logger.handlers[:]:
            root_logger.removeHandler(h)
        plain_handler = logging.StreamHandler(buf)
        plain_handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        root_logger.addHandler(plain_handler)

        try:
            raise RuntimeError("boom")
        except RuntimeError:
            exc_type, exc_value, exc_tb = sys.exc_info()

        assert exc_type is not None and exc_value is not None
        sys.excepthook(exc_type, exc_value, exc_tb)

        output = buf.getvalue()
        assert "Uncaught exception" in output, (
            f"Expected 'Uncaught exception' in output, got: {output!r}"
        )
    finally:
        for h in root_logger.handlers[:]:
            root_logger.removeHandler(h)
        for h in initial_handlers:
            root_logger.addHandler(h)


def test_handle_exception_keyboard_interrupt_passthrough():
    from samgis_core.utilities import session_logger

    root_logger = logging.getLogger()
    initial_handlers = root_logger.handlers[:]
    buf = io.StringIO()
    try:
        session_logger.setup_logging(json_logs=False, log_level="DEBUG")
        for h in root_logger.handlers[:]:
            root_logger.removeHandler(h)
        plain_handler = logging.StreamHandler(buf)
        plain_handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        root_logger.addHandler(plain_handler)

        with mock.patch("sys.__excepthook__") as mock_default_hook:
            sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
            mock_default_hook.assert_called_once()

        output = buf.getvalue()
        assert "Uncaught exception" not in output, (
            f"Unexpected 'Uncaught exception' in output for KeyboardInterrupt: {output!r}"
        )
    finally:
        for h in root_logger.handlers[:]:
            root_logger.removeHandler(h)
        for h in initial_handlers:
            root_logger.addHandler(h)


if __name__ == "__main__":
    pytest.main()
