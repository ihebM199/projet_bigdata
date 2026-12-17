import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def spark():
    """Une seule session Spark (1 cœur) partagée par tous les tests."""
    from traffic.spark import get_spark
    session = get_spark("TrafficTests", "local[1]")
    yield session
    session.stop()
