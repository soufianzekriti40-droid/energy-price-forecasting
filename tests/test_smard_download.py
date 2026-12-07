import os

import pytest
import requests

from energy_forecast.ingestion import smard
from energy_forecast.ingestion.smard import chunk_path, get_json, needs_download

HOUR = 3600
PERIOD_END_MS = 1_000_000_000_000  # an arbitrary period end
END_S = PERIOD_END_MS / 1000


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def write_file(path, written_at_s):
    path.write_text("{}")
    os.utime(path, (written_at_s, written_at_s))


def test_chunk_path_is_one_file_per_chunk(tmp_path):
    path = chunk_path(tmp_path, "price_day_ahead", "quarterhour", 1759269600000)
    assert path == tmp_path / "smard" / "price_day_ahead" / "quarterhour" / "1759269600000.json"


def test_missing_file_is_downloaded(tmp_path):
    assert needs_download(tmp_path / "1.json", PERIOD_END_MS, settle_hours=48)


def test_file_written_before_its_period_ended_is_downloaded_again(tmp_path):
    # Written mid-week: possibly partial, however long ago that was.
    file = tmp_path / "1.json"
    write_file(file, END_S - 3 * 24 * HOUR)
    assert needs_download(file, PERIOD_END_MS, settle_hours=48)


def test_file_written_inside_the_settle_margin_is_downloaded_again(tmp_path):
    file = tmp_path / "1.json"
    write_file(file, END_S + 1 * HOUR)
    assert needs_download(file, PERIOD_END_MS, settle_hours=48)


def test_file_written_after_the_settle_margin_is_kept(tmp_path):
    file = tmp_path / "1.json"
    write_file(file, END_S + 49 * HOUR)
    assert not needs_download(file, PERIOD_END_MS, settle_hours=48)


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
