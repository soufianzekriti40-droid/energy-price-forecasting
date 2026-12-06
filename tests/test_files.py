import json

import pytest

from energy_forecast.utils.files import save_json_atomic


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
