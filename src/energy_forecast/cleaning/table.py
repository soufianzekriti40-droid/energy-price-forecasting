"""Join all cleaned inputs into one hourly table on a complete UTC timeline."""

from pathlib import Path
from typing import Any

import pandas as pd

from energy_forecast.cleaning.smard import quarter_hours_to_hourly_mean, read_series


def load_smard_hourly(
    raw_dir: Path, name: str, spec: dict[str, Any], default_resolution: str
) -> pd.Series:
    """Read one SMARD series and return it with one value per hour.

    Quarter-hourly series must say `to_hourly: mean` in the config, which only
    makes sense for prices. Energy series are downloaded hourly (decision 008).
    """
    resolution = spec.get("resolution", default_resolution)
    series = read_series(raw_dir, name, resolution)
    if resolution == "quarterhour":
        if spec.get("to_hourly") != "mean":
            raise ValueError(
                f"{name} is quarter-hourly: set 'to_hourly: mean' for a price, "
                "or download energy series in hourly resolution (decision 008)"
            )
        series = quarter_hours_to_hourly_mean(series)
    return series


def build_table(parts: list[pd.Series | pd.DataFrame], start: pd.Timestamp) -> pd.DataFrame:
    """Put all inputs side by side on one complete hourly UTC timeline.

    The timeline runs from `start` to the last hour that any input has. Hours
    without data stay empty (NaN); nothing is filled in here.
    """
    if str(start.tz) != "UTC":
        raise ValueError("start must be a UTC timestamp")
    if start != start.floor("1h"):
        raise ValueError("start must be on the hour")

    nonempty = [part for part in parts if len(part)]
    if not nonempty:
        raise ValueError("No data to join")

    names: list = []
    for part in nonempty:
        if str(part.index.tz) != "UTC":
            raise ValueError("All inputs must have a UTC index")
        if (part.index != part.index.floor("1h")).any():
            raise ValueError("All inputs must be on whole hours")
        names.extend([part.name] if isinstance(part, pd.Series) else list(part.columns))
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate column names: {duplicates}")

    end = max(part.index.max() for part in nonempty)
    if start > end:
        raise ValueError("start is after the last available hour")

    index = pd.date_range(start, end, freq="1h")
    table = pd.concat(nonempty, axis=1).reindex(index)
    table.index.name = "hour_utc"
    return table
