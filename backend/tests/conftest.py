import pytest

from backend.main import app, get_log
from backend.quality.log import MetricsLog


@pytest.fixture(autouse=True)
def log(tmp_path):
    """Tests write their metrics to a folder of their own, never to the project's."""
    kept = MetricsLog(tmp_path / "metrics")
    app.dependency_overrides[get_log] = lambda: kept
    yield kept
    app.dependency_overrides.pop(get_log, None)
