import json

import pandas as pd
import pytest

from energy_forecast.cleaning.weather import read_location, read_weather, responses_to_frame
from energy_forecast.ingestion.open_meteo import weather_dir


def response(times, **variables):
    return {"timezone": "GMT", "hourly": {"time": times, **variables}}


def write_year(raw_dir, location, year, data):
    folder = weather_dir(raw_dir, location)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{year}.json").write_text(json.dumps(data))


def test_response_becomes_prefixed_columns_on_a_utc_index():
    data = response(
        ["2024-01-01T00:00", "2024-01-01T01:00"],
        temperature_2m=[1.5, 2.5],
        wind_speed_10m=[3.0, 4.0],
    )
    frame = responses_to_frame([data], "hamburg")
    assert list(frame.columns) == ["temperature_2m_hamburg", "wind_speed_10m_hamburg"]
    assert str(frame.index.tz) == "UTC"
    assert frame.index[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
    assert list(frame["temperature_2m_hamburg"]) == [1.5, 2.5]


def test_null_becomes_nan():
    frame = responses_to_frame([response(["2024-01-01T00:00"], temperature_2m=[None])], "x")
    assert pd.isna(frame.iloc[0, 0])


def test_years_are_joined_in_time_order():
    first = response(["2023-12-31T23:00"], temperature_2m=[1.0])
    second = response(["2024-01-01T00:00"], temperature_2m=[2.0])
    frame = responses_to_frame([second, first], "x")
    assert list(frame["temperature_2m_x"]) == [1.0, 2.0]


def test_overlapping_hour_keeps_the_later_response():
    first = response(["2024-01-01T00:00"], temperature_2m=[1.0])
    second = response(["2024-01-01T00:00"], temperature_2m=[9.0])
    frame = responses_to_frame([first, second], "x")
    assert len(frame) == 1
    assert frame.iloc[0, 0] == 9.0


def test_non_utc_timezone_is_rejected():
    data = response(["2024-01-01T00:00"], temperature_2m=[1.0])
    data["timezone"] = "Europe/Berlin"
    with pytest.raises(ValueError):
        responses_to_frame([data], "x")


def test_no_responses_give_an_empty_table():
    assert responses_to_frame([], "x").empty


def test_read_location_reads_all_years(tmp_path):
    write_year(tmp_path, "berlin", 2024, response(["2024-01-01T00:00"], temperature_2m=[2.0]))
    write_year(tmp_path, "berlin", 2023, response(["2023-12-31T23:00"], temperature_2m=[1.0]))
    frame = read_location(tmp_path, "berlin")
    assert list(frame["temperature_2m_berlin"]) == [1.0, 2.0]


def test_read_location_without_files_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_location(tmp_path, "berlin")


def test_read_weather_puts_locations_side_by_side(tmp_path):
    for name, value in [("berlin", 1.0), ("munich", 2.0)]:
        write_year(tmp_path, name, 2024, response(["2024-01-01T00:00"], temperature_2m=[value]))
    frame = read_weather(tmp_path, ["berlin", "munich"])
    assert list(frame.columns) == ["temperature_2m_berlin", "temperature_2m_munich"]
    assert frame.iloc[0].tolist() == [1.0, 2.0]
