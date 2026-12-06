import pytest
import requests

from energy_forecast.ingestion import smard
from energy_forecast.ingestion.smard import chunk_path, get_json, needs_download


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def test_chunk_path_is_one_file_per_chunk(tmp_path):
    path = chunk_path(tmp_path, "price_day_ahead", "quarterhour", 1759269600000)
    assert path == tmp_path / "smard" / "price_day_ahead" / "quarterhour" / "1759269600000.json"


def test_missing_file_is_downloaded(tmp_path):
    assert needs_download(tmp_path / "1.json", 1, refresh=set())


def test_existing_old_file_is_kept(tmp_path):
    file = tmp_path / "1.json"
    file.write_text("{}")
    assert not needs_download(file, 1, refresh=set())


def test_existing_file_in_refresh_set_is_downloaded_again(tmp_path):
    file = tmp_path / "1.json"
    file.write_text("{}")
    assert needs_download(file, 1, refresh={1})


def test_get_json_retries_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def fake_get(url, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise requests.ConnectionError("boom")
        return FakeResponse({"ok": True})

    monkeypatch.setattr(smard.requests, "get", fake_get)
    monkeypatch.setattr(smard.time, "sleep", lambda seconds: None)

    assert get_json("http://example.test", timeout=1, max_retries=3) == {"ok": True}
    assert calls["n"] == 3


def test_get_json_gives_up_after_max_retries(monkeypatch):
    def fake_get(url, timeout):
        raise requests.ConnectionError("boom")

    monkeypatch.setattr(smard.requests, "get", fake_get)
    monkeypatch.setattr(smard.time, "sleep", lambda seconds: None)

    with pytest.raises(requests.ConnectionError):
        get_json("http://example.test", timeout=1, max_retries=2)
