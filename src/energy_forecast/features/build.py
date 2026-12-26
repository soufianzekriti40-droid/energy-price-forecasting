"""Build model features from the hourly table.

Only information that is known at midday on the day before the target day may be
used (decision 007): calendar, forecasts for the target hour, and earlier prices.
"""

import holidays
import pandas as pd

FORECAST_COLUMNS = [
    "load_forecast",
    "solar_forecast",
    "wind_onshore_forecast",
    "wind_offshore_forecast",
]
WEATHER_PREFIXES = ("temperature_2m_", "wind_speed_", "shortwave_radiation_")
MIN_LAG_HOURS = 24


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


def build_features(
    table: pd.DataFrame,
    lags_hours: list[int],
    tz: str,
    with_weather: bool,
    target: str = "price_day_ahead",
) -> pd.DataFrame:
    """Return one row of features per hour of the table. The target is not included."""
    too_short = [lag for lag in lags_hours if lag < MIN_LAG_HOURS]
    if too_short:
        raise ValueError(
            f"Price lags {too_short} are shorter than {MIN_LAG_HOURS} hours: "
            "the price of the target day is not known when the forecast is made"
        )

    features = calendar_features(table.index, tz)
    for column in FORECAST_COLUMNS:
        features[column] = table[column]
    features["residual_load"] = (
        table["load_forecast"]
        - table["wind_onshore_forecast"]
        - table["wind_offshore_forecast"]
        - table["solar_forecast"]
    )

    # Lags work by time, not by row position, so a missing hour cannot pull in a wrong value.
    price = table[target]
    for lag in lags_hours:
        shifted = price.shift(periods=lag, freq="1h")
        features[f"price_lag_{lag}h"] = shifted.reindex(table.index)

    if with_weather:
        weather = [name for name in table.columns if name.startswith(WEATHER_PREFIXES)]
        features[weather] = table[weather]
    return features
