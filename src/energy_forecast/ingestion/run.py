"""Command line entry point: download all configured SMARD series."""

import logging
from datetime import date, datetime
from datetime import time as dtime
from zoneinfo import ZoneInfo

from energy_forecast.ingestion.smard import ingest_series
from energy_forecast.utils.config import PROJECT_ROOT, load_config


def to_ms(day: str | date, tz: ZoneInfo, end_of_day: bool = False) -> int:
    """Convert a calendar date to milliseconds since 1970 (UTC), using local midnight."""
    moment = dtime.max if end_of_day else dtime.min
    local = datetime.combine(date.fromisoformat(str(day)), moment, tzinfo=tz)
    return int(local.timestamp() * 1000)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    tz = ZoneInfo(config["data"]["timezone"])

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
            refresh_last=smard["refresh_last_chunks"],
            timeout=smard["request"]["timeout_seconds"],
            max_retries=smard["request"]["max_retries"],
        )


if __name__ == "__main__":
    main()
