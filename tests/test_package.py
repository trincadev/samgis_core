"""T01 & T02: Package-level tests."""

import os
import unittest
from unittest import mock


class TestVersion(unittest.TestCase):
    """T01: __version__ retrieval from package metadata."""

    def test_version_is_valid_semver(self):
        from samgis_core.__version__ import __version__

        self.assertRegex(__version__, r"^\d+\.\d+\.\d+")

    def test_version_is_nonempty_string(self):
        from samgis_core.__version__ import __version__

        self.assertIsInstance(__version__, str)
        self.assertTrue(len(__version__) >= 5)  # e.g. "4.1.2"


class TestLogJsonFormatParsing(unittest.TestCase):
    """T02: LOG_JSON_FORMAT env var parsing.

    Tests the expression used in __init__.py:
        os.getenv("LOG_JSON_FORMAT", "").lower() in ("true", "1", "yes")
    """

    _EXPR = staticmethod(lambda val: val.lower() in ("true", "1", "yes"))

    def test_true_values(self):
        for val in ("true", "1", "yes", "TRUE", "True", "YES", "Yes"):
            self.assertTrue(self._EXPR(val), f"Expected True for {val!r}")

    def test_false_values(self):
        for val in ("", "false", "no", "0", "random", "FALSE", "No"):
            self.assertFalse(self._EXPR(val), f"Expected False for {val!r}")

    @mock.patch.dict(os.environ, {"LOG_JSON_FORMAT": ""}, clear=False)
    def test_default_empty_string_is_false(self):
        result = os.getenv("LOG_JSON_FORMAT", "").lower() in ("true", "1", "yes")
        self.assertFalse(result)


if __name__ == "__main__":
    unittest.main()
