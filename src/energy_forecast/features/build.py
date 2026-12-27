"""Build model features from the hourly table.

Only information that is known at midday on the day before the target day may be
used (decision 007): calendar, forecasts for the target hour, and earlier prices.
"""

import holidays
import numpy as np
import pandas as pd

FORECAST_COLUMNS = [
    "load_forecast",
    "solar_forecast",
    "wind_onshore_forecast",
    "wind_offshore_forecast",
]
WEATHER_PREFIXES = ("temperature_2m_", "wind_speed_", "shortwave_radiation_")


def calendar_features(index: pd.DatetimeIndex, tz: str) -> pd.DataFrame:
    """Hour, weekday, month and holiday flags in local time (not UTC)."""
    local = index.tz_convert(tz)
    years = [int(year) for year in sorted(set(local.year))]
    german_holidays = holidays.Germany(years=years)
    return pd.DataFrame(
        {
            "hour": local.hour,
            "weekday": local.day_of_week,
            "month": local.month,
            "day_of_year": local.day_of_year,
            "is_weekend": (local.day_of_week >= 5).astype(int),
            "is_holiday": [int(day in german_holidays) for day in local.date],
        },
        index=index,
    )


def lag_by_days(values: pd.Series, days: int, tz: str) -> pd.Series:
    """The value at the same local hour a number of days earlier.

    Counting 24 hours back is wrong around the clock changes: on the 25-hour day in
    October it reaches into the target day itself, whose price is not known yet.
    Lags work by time, so a missing hour gives an empty value, never a wrong one.
    """
    if days < 1:
        raise ValueError(
            f"A lag of {days} days is not allowed: "
            "the price of the target day is not known when the forecast is made"
        )
    local = values.index.tz_convert(tz).tz_localize(None) - pd.Timedelta(days=days)
    # An hour that exists twice: take the first. An hour that was skipped: take the next.
    source = local.tz_localize(
        tz, ambiguous=np.ones(len(local), dtype=bool), nonexistent="shift_forward"
    )
    return pd.Series(values.reindex(source.tz_convert("UTC")).to_numpy(), index=values.index)


def build_features(
    table: pd.DataFrame,
    lags_days: list[int],
    tz: str,
    with_weather: bool,
    target: str = "price_day_ahead",
) -> pd.DataFrame:
    """Return one row of features per hour of the table. The target is not included."""
    features = calendar_features(table.index, tz)
    for column in FORECAST_COLUMNS:
        features[column] = table[column]
    features["residual_load"] = (
        table["load_forecast"]
        - table["wind_onshore_forecast"]
        - table["wind_offshore_forecast"]
        - table["solar_forecast"]
    )
    # How much tighter or looser the target day is than the day whose price we know.
    features["residual_load_change"] = features["residual_load"] - lag_by_days(
        features["residual_load"], 1, tz
    )
    for days in lags_days:
        features[f"price_lag_{days}d"] = lag_by_days(table[target], days, tz)

    if with_weather:
        weather = [name for name in table.columns if name.startswith(WEATHER_PREFIXES)]
        features[weather] = table[weather]
    return features
