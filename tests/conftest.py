import pytest


@pytest.fixture(autouse=True)
def no_request_throttle(monkeypatch):
    """Fake Gemini needs no requests-per-minute pause (it made the suite take over a minute)."""
    monkeypatch.setenv("GEMINI_RPM", "600000")
