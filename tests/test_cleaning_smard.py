import json

import pandas as pd
import pytest

from energy_forecast.cleaning.smard import (
    chunks_to_series,
    quarter_hours_to_hourly_mean,
    read_series,
)
from energy_forecast.ingestion.smard import chunk_dir

QUARTER = 15 * 60 * 1000
HOUR = 4 * QUARTER
T0 = 1_699_999_200_000  # 2023-11-14 22:00 UTC, a full hour


def block(start, values):
    """Four quarter-hour points beginning at `start`."""
    return [[start + i * QUARTER, value] for i, value in enumerate(values)]


def test_chunks_are_combined_into_one_sorted_series():
    chunks = [
        {"series": [[T0, 1.0], [T0 + QUARTER, 2.0]]},
        {"series": [[T0 + 2 * QUARTER, 3.0]]},
    ]
    series = chunks_to_series(chunks, "price")
    assert series.name == "price"
    assert list(series.values) == [1.0, 2.0, 3.0]
    assert str(series.index.tz) == "UTC"
    assert series.index[0] == pd.Timestamp("2023-11-14 22:00", tz="UTC")


def test_null_values_become_nan():
    series = chunks_to_series([{"series": [[T0, None], [T0 + QUARTER, 5.0]]}], "x")
    assert pd.isna(series.iloc[0])
    assert series.iloc[1] == 5.0


def test_duplicate_timestamp_keeps_the_later_chunk():
    chunks = [{"series": [[T0, 1.0]]}, {"series": [[T0, 9.0]]}]
    series = chunks_to_series(chunks, "x")
    assert len(series) == 1
    assert series.iloc[0] == 9.0


def test_no_chunks_give_an_empty_series():
    assert chunks_to_series([], "x").empty


def test_four_quarter_hours_average_to_one_hour():
    series = chunks_to_series([{"series": block(T0, [10.0, 20.0, 30.0, 40.0])}], "price")
    hourly = quarter_hours_to_hourly_mean(series)
    assert len(hourly) == 1
    assert hourly.iloc[0] == 25.0
    assert hourly.index[0] == pd.Timestamp("2023-11-14 22:00", tz="UTC")


def test_four_identical_values_give_the_original_hourly_price():
    # Before October 2025 SMARD repeats each hourly price four times.
    series = chunks_to_series([{"series": block(T0, [59.53] * 4)}], "price")
    assert quarter_hours_to_hourly_mean(series).iloc[0] == pytest.approx(59.53)


def test_hour_with_a_missing_quarter_becomes_nan():
    series = chunks_to_series([{"series": block(T0, [10.0, None, 30.0, 40.0])}], "price")
    assert pd.isna(quarter_hours_to_hourly_mean(series).iloc[0])


def test_gap_of_a_whole_hour_appears_as_a_nan_row():
    points = block(T0, [1.0] * 4) + block(T0 + 2 * HOUR, [1.0] * 4)
    hourly = quarter_hours_to_hourly_mean(chunks_to_series([{"series": points}], "price"))
    assert len(hourly) == 3
    assert pd.isna(hourly.iloc[1])


def test_read_series_reads_all_files_in_time_order(tmp_path):
    folder = chunk_dir(tmp_path, "price", "quarterhour")
    folder.mkdir(parents=True)
    (folder / f"{T0 + HOUR}.json").write_text(json.dumps({"series": [[T0 + HOUR, 2.0]]}))
    (folder / f"{T0}.json").write_text(json.dumps({"series": [[T0, 1.0]]}))

    series = read_series(tmp_path, "price", "quarterhour")
    assert list(series.values) == [1.0, 2.0]
    assert series.name == "price"


def test_read_series_without_files_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_series(tmp_path, "price", "quarterhour")
