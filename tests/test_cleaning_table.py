import json

import pandas as pd
import pytest

from energy_forecast.cleaning.table import build_table, load_smard_hourly
from energy_forecast.ingestion.smard import chunk_dir
from energy_forecast.utils.files import save_parquet_atomic

QUARTER = 15 * 60 * 1000
HOUR = 4 * QUARTER
T0 = 1_699_999_200_000  # 2023-11-14 22:00 UTC, a full hour


def utc(text):
    return pd.Timestamp(text, tz="UTC")


def series(name, start, values):
    index = pd.date_range(utc(start), periods=len(values), freq="1h")
    return pd.Series(values, index=index, name=name, dtype="float64")


def test_columns_are_side_by_side_on_one_timeline():
    a = series("a", "2024-01-01 00:00", [1, 2, 3])
    b = series("b", "2024-01-01 00:00", [4, 5, 6])
    table = build_table([a, b], utc("2024-01-01 00:00"))
    assert list(table.columns) == ["a", "b"]
    assert len(table) == 3
    assert table.index.name == "hour_utc"


def test_a_gap_becomes_an_empty_row():
    a = pd.concat([series("a", "2024-01-01 00:00", [1, 2]), series("a", "2024-01-01 04:00", [5])])
    table = build_table([a], utc("2024-01-01 00:00"))
    assert len(table) == 5
    assert table["a"].isna().tolist() == [False, False, True, True, False]


def test_table_starts_at_the_start_date_and_trims_earlier_data():
    a = series("a", "2023-12-31 22:00", [1, 2, 3, 4, 5])
    table = build_table([a], utc("2024-01-01 00:00"))
    assert table.index[0] == utc("2024-01-01 00:00")
    assert table["a"].tolist() == [3, 4, 5]


def test_table_ends_at_the_latest_timestamp_of_any_input():
    a = series("a", "2024-01-01 00:00", [1, 2])
    b = series("b", "2024-01-01 00:00", [1, 2, 3, 4])
    table = build_table([a, b], utc("2024-01-01 00:00"))
    assert len(table) == 4
    assert table["a"].isna().tolist() == [False, False, True, True]


def test_duplicate_column_names_are_rejected():
    a = series("a", "2024-01-01 00:00", [1])
    with pytest.raises(ValueError):
        build_table([a, a], utc("2024-01-01 00:00"))


def test_non_utc_index_is_rejected():
    naive = pd.Series([1.0], index=pd.date_range("2024-01-01", periods=1, freq="1h"), name="a")
    with pytest.raises(ValueError):
        build_table([naive], utc("2024-01-01 00:00"))


def test_off_the_hour_timestamps_are_rejected():
    index = pd.DatetimeIndex([utc("2024-01-01 00:15")])
    quarter = pd.Series([1.0], index=index, name="a")
    with pytest.raises(ValueError):
        build_table([quarter], utc("2024-01-01 00:00"))


def test_start_after_the_data_is_rejected():
    a = series("a", "2024-01-01 00:00", [1, 2])
    with pytest.raises(ValueError):
        build_table([a], utc("2025-01-01 00:00"))


def test_no_inputs_are_rejected():
    with pytest.raises(ValueError):
        build_table([], utc("2024-01-01 00:00"))


def test_only_empty_inputs_are_rejected():
    empty = pd.Series([], index=pd.DatetimeIndex([], tz="UTC"), name="a", dtype="float64")
    with pytest.raises(ValueError):
        build_table([empty], utc("2024-01-01 00:00"))


def write_chunk(raw_dir, name, resolution, values, step_ms):
    folder = chunk_dir(raw_dir, name, resolution)
    folder.mkdir(parents=True, exist_ok=True)
    points = [[T0 + i * step_ms, value] for i, value in enumerate(values)]
    (folder / f"{T0}.json").write_text(json.dumps({"series": points}))


def test_hourly_series_is_read_as_it_is(tmp_path):
    write_chunk(tmp_path, "load", "hour", [1.0, 2.0], HOUR)
    result = load_smard_hourly(tmp_path, "load", {"resolution": "hour"}, "quarterhour")
    assert result.tolist() == [1.0, 2.0]


def test_quarter_hourly_price_is_averaged_when_the_config_says_so(tmp_path):
    write_chunk(tmp_path, "price", "quarterhour", [10.0, 20.0, 30.0, 40.0], QUARTER)
    result = load_smard_hourly(tmp_path, "price", {"to_hourly": "mean"}, "quarterhour")
    assert result.tolist() == [25.0]


def test_quarter_hourly_series_without_to_hourly_is_rejected(tmp_path):
    write_chunk(tmp_path, "load", "quarterhour", [1.0, 2.0, 3.0, 4.0], QUARTER)
    with pytest.raises(ValueError):
        load_smard_hourly(tmp_path, "load", {}, "quarterhour")


def test_parquet_roundtrip_keeps_values_index_and_timezone(tmp_path):
    table = build_table([series("a", "2024-01-01 00:00", [1, 2, 3])], utc("2024-01-01 00:00"))
    path = tmp_path / "interim" / "hourly.parquet"
    save_parquet_atomic(path, table)

    loaded = pd.read_parquet(path)
    pd.testing.assert_frame_equal(loaded, table, check_freq=False)
    assert str(loaded.index.tz) == "UTC"
    assert [p.name for p in path.parent.iterdir()] == ["hourly.parquet"]
