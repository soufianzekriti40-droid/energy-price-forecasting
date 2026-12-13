"""Download raw historical weather from the Open-Meteo archive API."""

import logging
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from energy_forecast.utils.files import needs_download, save_json_atomic
from energy_forecast.utils.http import get_json

logger = logging.getLogger(__name__)


def year_ranges(start: date, end: date) -> list[tuple[int, date, date]]:
    """Split a period into calendar years: (year, first day, last day to request).

    Each year is requested from 1 January, whatever the start date, so a cached
    year file always covers the same range. The last year stops at `end`.
    """
    return [
        (year, date(year, 1, 1), min(date(year, 12, 31), end))
        for year in range(start.year, end.year + 1)
    ]


def year_end_ms(year: int) -> int:
    """End of a calendar year (start of the next one), in ms since 1970, UTC."""
    return int(datetime(year + 1, 1, 1, tzinfo=UTC).timestamp() * 1000)


def weather_dir(raw_dir: Path, location: str) -> Path:
    """Folder holding all yearly files of one location (also read by the cleaning stage)."""
    return raw_dir / "open_meteo" / location


def weather_path(raw_dir: Path, location: str, year: int) -> Path:
    """Where a year of weather for one location is stored."""
    return weather_dir(raw_dir, location) / f"{year}.json"


def build_url(
    *,
    base_url: str,
    latitude: float,
    longitude: float,
    start: date,
    end: date,
    variables: list[str],
    wind_speed_unit: str,
    timezone: str,
) -> str:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(variables),
        "wind_speed_unit": wind_speed_unit,
        "timezone": timezone,
    }
    return f"{base_url}?{urlencode(params, safe=',')}"


def ingest_location(
    *,
    base_url: str,
    location: str,
    latitude: float,
    longitude: float,
    variables: list[str],
    wind_speed_unit: str,
    timezone: str,
    raw_dir: Path,
    start: date,
    end: date,
    settle_hours: int,
    timeout: int,
    max_retries: int,
    fetch: Callable[[str, int, int], Any] = get_json,
) -> dict[str, int]:
    """Download the raw weather of one location, one file per calendar year.

    A year's file is final once it was written `settle_hours` after the year
    ended. The running year is therefore downloaded again on every run.
    """
    downloaded = 0
    skipped = 0
    years = year_ranges(start, end)
    for year, first_day, last_day in years:
        path = weather_path(raw_dir, location, year)
        if not needs_download(path, year_end_ms(year), settle_hours):
            skipped += 1
            continue
        url = build_url(
            base_url=base_url,
            latitude=latitude,
            longitude=longitude,
            start=first_day,
            end=last_day,
            variables=variables,
            wind_speed_unit=wind_speed_unit,
            timezone=timezone,
        )
        save_json_atomic(path, fetch(url, timeout, max_retries))
        downloaded += 1

    logger.info(
        "%s: %d years, %d downloaded, %d skipped", location, len(years), downloaded, skipped
    )
    return {"years": len(years), "downloaded": downloaded, "skipped": skipped}
