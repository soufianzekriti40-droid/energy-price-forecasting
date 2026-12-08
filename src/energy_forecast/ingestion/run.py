"""Command line entry point: download all configured raw data."""

import logging
from datetime import date, datetime, timedelta
from datetime import time as dtime
from typing import Any
from zoneinfo import ZoneInfo

from energy_forecast.ingestion.open_meteo import ingest_location
from energy_forecast.ingestion.smard import ingest_series
from energy_forecast.utils.config import PROJECT_ROOT, load_config


def to_ms(day: str | date, tz: ZoneInfo, end_of_day: bool = False) -> int:
    """Convert a calendar date to milliseconds since 1970 (UTC), using local midnight."""
    moment = dtime.max if end_of_day else dtime.min
    local = datetime.combine(date.fromisoformat(str(day)), moment, tzinfo=tz)
    return int(local.timestamp() * 1000)


def run_smard(config: dict[str, Any], tz: ZoneInfo) -> None:
    start_ms = to_ms(config["data"]["start_date"], tz)
    end_date = config["data"]["end_date"]
    if end_date:
        end_ms = to_ms(end_date, tz, end_of_day=True)
    else:
        end_ms = int(datetime.now(tz).timestamp() * 1000)

    smard = config["sources"]["smard"]
    raw_dir = PROJECT_ROOT / config["paths"]["raw"]

    for name, series in smard["series"].items():
        ingest_series(
            base_url=smard["base_url"],
            series_name=name,
            filter_id=series["filter"],
            region=series["region"],
            resolution=series.get("resolution", smard["resolution"]),
            raw_dir=raw_dir,
            start_ms=start_ms,
            end_ms=end_ms,
            settle_hours=smard["settle_hours"],
            timeout=smard["request"]["timeout_seconds"],
            max_retries=smard["request"]["max_retries"],
        )


def run_weather(config: dict[str, Any], tz: ZoneInfo) -> None:
    start = date.fromisoformat(str(config["data"]["start_date"]))
    end_date = config["data"]["end_date"]
    if end_date:
        end = date.fromisoformat(str(end_date))
    else:
        # The archive had complete data up to the previous day (docs/decisions.md, 010).
        end = datetime.now(tz).date() - timedelta(days=1)

    weather = config["sources"]["open_meteo"]
    raw_dir = PROJECT_ROOT / config["paths"]["raw"]

    for name, location in weather["locations"].items():
        ingest_location(
            base_url=weather["base_url"],
            location=name,
            latitude=location["latitude"],
            longitude=location["longitude"],
            variables=weather["variables"],
            wind_speed_unit=weather["wind_speed_unit"],
            timezone=weather["timezone"],
            raw_dir=raw_dir,
            start=start,
            end=end,
            settle_hours=weather["settle_hours"],
            timeout=weather["request"]["timeout_seconds"],
            max_retries=weather["request"]["max_retries"],
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    tz = ZoneInfo(config["data"]["timezone"])
    run_smard(config, tz)
    run_weather(config, tz)


if __name__ == "__main__":
    main()
