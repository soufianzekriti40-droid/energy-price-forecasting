import numpy as np
import pandas as pd
import pytest

from energy_forecast.features.build import build_features, calendar_features, lag_by_days

TZ = "Europe/Berlin"


def make_table(hours=200, start="2024-01-01 00:00"):
    index = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=hours, freq="1h")
    return pd.DataFrame(
        {
            "price_day_ahead": np.arange(len(index), dtype="float64"),
            "load_forecast": 100.0,
            "solar_forecast": 10.0,
            "wind_onshore_forecast": 20.0,
            "wind_offshore_forecast": 5.0,
            "load_realized": 99.0,
            "temperature_2m_berlin": 1.0,
            "wind_speed_10m_berlin": 2.0,
            "shortwave_radiation_berlin": 3.0,
        },
        index=index,
    )


def test_calendar_features_use_berlin_time():
    index = pd.DatetimeIndex([pd.Timestamp("2024-01-01 23:00", tz="UTC")])
    result = calendar_features(index, TZ)
    assert result["hour"].iloc[0] == 0  # midnight in Berlin
    assert result["weekday"].iloc[0] == 1  # Tuesday 2 January
    assert result["is_holiday"].iloc[0] == 0


def test_holidays_are_found():
    index = pd.DatetimeIndex(
        [pd.Timestamp("2024-05-01 12:00", tz="UTC"), pd.Timestamp("2024-05-02 12:00", tz="UTC")]
    )
    assert calendar_features(index, TZ)["is_holiday"].tolist() == [1, 0]


def test_new_years_day_starts_at_berlin_midnight():
    index = pd.DatetimeIndex([pd.Timestamp("2023-12-31 23:00", tz="UTC")])
    result = calendar_features(index, TZ)
    assert result["is_holiday"].iloc[0] == 1
    assert result["hour"].iloc[0] == 0


def test_hour_skips_two_o_clock_on_the_spring_dst_day():
    index = pd.date_range("2024-03-31 00:00", periods=3, freq="1h", tz="UTC")
    assert calendar_features(index, TZ)["hour"].tolist() == [1, 3, 4]


def test_lags_look_back_by_days():
    table = make_table()
    features = build_features(table, [1, 7], TZ, with_weather=False)
    t = table.index[190]
    price = table["price_day_ahead"]
    assert features.loc[t, "price_lag_1d"] == price[t - pd.Timedelta(hours=24)]
    assert features.loc[t, "price_lag_7d"] == price[t - pd.Timedelta(hours=168)]
    assert features["price_lag_1d"].iloc[:24].isna().all()


def test_lag_does_not_pull_a_wrong_value_over_a_missing_hour():
    table = make_table()
    table = table.drop(table.index[50])  # the hour 50 is missing
    features = build_features(table, [1], TZ, with_weather=False)
    t = table.index[0] + pd.Timedelta(hours=74)  # its lag points at the missing hour
    assert pd.isna(features.loc[t, "price_lag_1d"])


@pytest.mark.parametrize("days", [1, 7])
def test_lags_never_reach_into_the_target_day(days):
    # A whole year, so both clock changes are included.
    index = pd.date_range("2024-01-01", "2024-12-31", freq="1h", tz="UTC")
    day_number = pd.Series(index.tz_convert(TZ).tz_localize(None).normalize(), index=index)
    lagged = lag_by_days(day_number, days, TZ).dropna()
    assert (day_number[lagged.index] - lagged == pd.Timedelta(days=days)).all()
    assert len(lagged) > 8000


def test_lags_keep_the_local_hour_after_the_clock_change():
    index = pd.date_range("2024-03-28", "2024-04-02", freq="1h", tz="UTC")
    hour = pd.Series(index.tz_convert(TZ).hour, index=index)
    t = pd.Timestamp("2024-03-31 12:00", tz=TZ)  # the clocks changed that night
    assert lag_by_days(hour, 1, TZ)[t] == 12


def test_lags_below_one_day_are_rejected():
    with pytest.raises(ValueError):
        build_features(make_table(), [0], TZ, with_weather=False)


def test_residual_load_change_compares_with_the_day_before():
    table = make_table()
    table.iloc[100:, table.columns.get_loc("wind_onshore_forecast")] = 0.0  # the wind stops
    features = build_features(table, [1], TZ, with_weather=False)
    assert features["residual_load_change"].iloc[99] == 0.0
    assert features["residual_load_change"].iloc[100] == 20.0


def test_residual_load_is_load_minus_wind_and_solar():
    features = build_features(make_table(), [1], TZ, with_weather=False)
    assert (features["residual_load"] == 100.0 - 20.0 - 5.0 - 10.0).all()


def test_features_contain_no_target_and_no_realized_values():
    for with_weather in (False, True):
        features = build_features(make_table(), [1], TZ, with_weather=with_weather)
        assert "price_day_ahead" not in features.columns
        assert not any(name.endswith("_realized") for name in features.columns)


def test_weather_columns_only_when_requested():
    without = build_features(make_table(), [1], TZ, with_weather=False)
    with_weather = build_features(make_table(), [1], TZ, with_weather=True)
    assert "temperature_2m_berlin" not in without.columns
    expected = {"temperature_2m_berlin", "wind_speed_10m_berlin", "shortwave_radiation_berlin"}
    assert expected <= set(with_weather.columns)
