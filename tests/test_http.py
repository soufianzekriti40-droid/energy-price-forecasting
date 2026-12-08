import pytest
import requests

from energy_forecast.utils import http
from energy_forecast.utils.http import get_json


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def test_get_json_retries_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def fake_get(url, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise requests.ConnectionError("boom")
        return FakeResponse({"ok": True})

    monkeypatch.setattr(http.requests, "get", fake_get)
    monkeypatch.setattr(http.time, "sleep", lambda seconds: None)

    assert get_json("http://example.test", timeout=1, max_retries=3) == {"ok": True}
    assert calls["n"] == 3


def test_get_json_gives_up_after_max_retries(monkeypatch):
    def fake_get(url, timeout):
        raise requests.ConnectionError("boom")

    monkeypatch.setattr(http.requests, "get", fake_get)
    monkeypatch.setattr(http.time, "sleep", lambda seconds: None)

    with pytest.raises(requests.ConnectionError):
        get_json("http://example.test", timeout=1, max_retries=2)


def test_get_json_rejects_zero_retries():
    with pytest.raises(ValueError):
        get_json("http://example.test", timeout=1, max_retries=0)
