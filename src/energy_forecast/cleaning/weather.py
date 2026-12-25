"""Turn raw Open-Meteo yearly files into one table of weather columns."""

import json
from pathlib import Path

import pandas as pd

from energy_forecast.ingestion.open_meteo import weather_dir

UTC_NAMES = {"GMT", "UTC"}


def responses_to_frame(
    responses: list[dict], location: str, label_shifts: dict[str, int] | None = None
) -> pd.DataFrame:
    """Combine the yearly responses of one location into a table.

    The index is the UTC hour. Columns are named `<variable>_<location>`, for
    example `temperature_2m_hamburg`. Missing values become NaN. If an hour
    appears twice, the later response wins.

    `label_shifts` maps a variable to a number of hours: a value stamped T is
    relabelled T + shift. This works by time, not by row position, so a missing
    hour cannot pull a wrong value into place. Hours that end up without a
    value stay empty.
    """
    frames = []
    for response in responses:
        if response["timezone"] not in UTC_NAMES:
            raise ValueError(f"Expected UTC timestamps, got time zone {response['timezone']!r}")
        hourly = response["hourly"]
        index = pd.to_datetime(hourly["time"], utc=True)
        columns = {
            f"{variable}_{location}": values
            for variable, values in hourly.items()
            if variable != "time"
        }
        frames.append(pd.DataFrame(columns, index=index, dtype="float64"))

    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames)
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()

    for variable, hours in (label_shifts or {}).items():
        column = f"{variable}_{location}"
        if column not in frame.columns:
            raise ValueError(f"Cannot shift {column}: it is not in the weather data")
        shifted = frame[column].shift(periods=hours, freq="1h")
        frame[column] = shifted.reindex(frame.index)
    return frame


def read_location(
    raw_dir: Path, location: str, label_shifts: dict[str, int] | None = None
) -> pd.DataFrame:
    """Read all downloaded yearly files of one location, oldest first."""
    folder = weather_dir(raw_dir, location)
    files = sorted(folder.glob("*.json"), key=lambda path: int(path.stem))
    if not files:
        raise FileNotFoundError(f"No weather files in {folder}")

    responses = []
    for file in files:
        with file.open(encoding="utf-8") as handle:
            responses.append(json.load(handle))
    return responses_to_frame(responses, location, label_shifts)


def read_weather(
    raw_dir: Path, locations: list[str], label_shifts: dict[str, int] | None = None
) -> pd.DataFrame:
    """One table with the columns of all locations side by side."""
    return pd.concat([read_location(raw_dir, name, label_shifts) for name in locations], axis=1)
