import json

import pandas as pd
import pytest

from energy_forecast.cleaning.weather import read_weather, responses_to_frame
from energy_forecast.ingestion.open_meteo import weather_dir

SHIFT = {"shortwave_radiation": -1}


def response(times, **variables):
    return {"timezone": "GMT", "hourly": {"time": times, **variables}}


def test_shifted_variable_moves_to_the_earlier_hour_and_others_stay():
    data = response(
        ["2024-06-01T00:00", "2024-06-01T01:00", "2024-06-01T02:00"],
        shortwave_radiation=[0.0, 10.0, 20.0],
        temperature_2m=[1.0, 2.0, 3.0],
    )
    frame = responses_to_frame([data], "x", SHIFT)
    radiation = frame["shortwave_radiation_x"].tolist()
    assert radiation[:2] == [10.0, 20.0]
    assert pd.isna(radiation[2])
    assert frame["temperature_2m_x"].tolist() == [1.0, 2.0, 3.0]


def test_without_shifts_nothing_changes():
    data = response(["2024-06-01T00:00", "2024-06-01T01:00"], shortwave_radiation=[0.0, 10.0])
    frame = responses_to_frame([data], "x")
    assert frame["shortwave_radiation_x"].tolist() == [0.0, 10.0]


def test_shift_works_by_time_not_by_row_position():
    # The hour 02:00 is missing; the shift must not pull 03:00 into the gap.
    data = response(
        ["2024-06-01T00:00", "2024-06-01T01:00", "2024-06-01T03:00"],
        shortwave_radiation=[1.0, 2.0, 4.0],
    )
    values = responses_to_frame([data], "x", SHIFT)["shortwave_radiation_x"].tolist()
    assert values[0] == 2.0
    assert pd.isna(values[1])
    assert pd.isna(values[2])


def test_shifting_a_variable_that_is_not_in_the_data_is_rejected():
    data = response(["2024-06-01T00:00"], temperature_2m=[1.0])
    with pytest.raises(ValueError):
        responses_to_frame([data], "x", SHIFT)


def test_read_weather_applies_the_shifts(tmp_path):
    folder = weather_dir(tmp_path, "berlin")
    folder.mkdir(parents=True)
    data = response(["2024-06-01T00:00", "2024-06-01T01:00"], shortwave_radiation=[5.0, 7.0])
    (folder / "2024.json").write_text(json.dumps(data))
    frame = read_weather(tmp_path, ["berlin"], SHIFT)
    assert frame["shortwave_radiation_berlin"].iloc[0] == 7.0
