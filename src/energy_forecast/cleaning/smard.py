"""Turn raw SMARD chunk files into clean pandas series."""

import json
from pathlib import Path

import pandas as pd

from energy_forecast.ingestion.smard import chunk_dir


def chunks_to_series(chunks: list[dict], name: str) -> pd.Series:
    """Combine weekly chunks into one series indexed by UTC timestamps.

    The chunks should be in the order of their start time. Missing values (null
    in the files) become NaN. If a timestamp appears twice, the later one wins.
    """
    timestamps: list[int] = []
    values: list[float | None] = []
    for chunk in chunks:
        for timestamp, value in chunk["series"]:
            timestamps.append(timestamp)
            values.append(value)

    index = pd.to_datetime(timestamps, unit="ms", utc=True)
    series = pd.Series(values, index=index, name=name, dtype="float64")
    series = series[~series.index.duplicated(keep="last")]
    return series.sort_index()


def read_series(raw_dir: Path, series_name: str, resolution: str) -> pd.Series:
    """Read all downloaded chunk files of one series, oldest first."""
    folder = chunk_dir(raw_dir, series_name, resolution)
    files = sorted(folder.glob("*.json"), key=lambda path: int(path.stem))
    if not files:
        raise FileNotFoundError(f"No chunk files in {folder}")

    chunks = []
    for file in files:
        with file.open(encoding="utf-8") as handle:
            chunks.append(json.load(handle))
    return chunks_to_series(chunks, series_name)


def quarter_hours_to_hourly_mean(series: pd.Series) -> pd.Series:
    """Average each block of four quarter-hour values into one hourly value.

    An hour that does not have all four values becomes NaN, so a gap cannot hide
    behind an average of fewer values.
    """
    grouped = series.resample("1h")
    return grouped.mean().where(grouped.count() == 4)
