import json
import os

import pytest

from energy_forecast.utils.files import needs_download, save_json_atomic

HOUR = 3600
PERIOD_END_MS = 1_000_000_000_000  # an arbitrary period end
END_S = PERIOD_END_MS / 1000


def write_file(path, written_at_s):
    path.write_text("{}")
    os.utime(path, (written_at_s, written_at_s))


def test_saves_json_and_creates_folders(tmp_path):
    path = tmp_path / "a" / "b" / "chunk.json"
    save_json_atomic(path, {"series": [[1, 2.5]]})
    assert json.loads(path.read_text()) == {"series": [[1, 2.5]]}


def test_no_temporary_file_is_left_behind(tmp_path):
    path = tmp_path / "chunk.json"
    save_json_atomic(path, {"ok": True})
    assert [p.name for p in tmp_path.iterdir()] == ["chunk.json"]


def test_failed_write_does_not_create_the_target(tmp_path):
    path = tmp_path / "chunk.json"
    with pytest.raises(TypeError):
        save_json_atomic(path, {"bad": {1, 2}})  # a set cannot be written as JSON
    assert list(tmp_path.iterdir()) == []


def test_failed_write_keeps_the_existing_good_file(tmp_path):
    path = tmp_path / "chunk.json"
    save_json_atomic(path, {"version": 1})
    with pytest.raises(TypeError):
        save_json_atomic(path, {"bad": {1, 2}})
    assert json.loads(path.read_text()) == {"version": 1}


def test_missing_file_is_downloaded(tmp_path):
    assert needs_download(tmp_path / "1.json", PERIOD_END_MS, settle_hours=48)


def test_file_written_before_its_period_ended_is_downloaded_again(tmp_path):
    # Written mid-period: possibly partial, however long ago that was.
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
