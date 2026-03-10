from pathlib import Path

from samgis_core import app_logger

TEST_ROOT_FOLDER = Path(__file__).resolve().parent
TEST_EVENTS_FOLDER = TEST_ROOT_FOLDER / "events"
LOCAL_URL_TILE = "http://localhost:8000/lambda_handler/{z}/{x}/{y}.png"

test_logger = app_logger
