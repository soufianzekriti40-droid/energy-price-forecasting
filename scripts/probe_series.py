"""Throwaway probe: which SMARD series exist, in which resolution, with how much data."""

from datetime import datetime
from zoneinfo import ZoneInfo

import requests

BASE = "https://www.smard.de/app/chart_data"
TZ = ZoneInfo("Europe/Berlin")
RESOLUTIONS = ("quarterhour", "hour")

# name: (filter id, region)
CANDIDATES = {
    "load_realized": (410, "DE"),
    "solar_realized": (4068, "DE"),
    "wind_onshore_real": (4067, "DE"),
    "wind_offshore_real": (1225, "DE"),
    "solar_forecast": (125, "DE"),
    "wind_onshore_fc": (123, "DE"),
    "wind_offshore_fc": (3791, "DE"),
    "load_forecast_guess": (411, "DE"),  # unverified ID, judge by the values
}


def day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=TZ).date().isoformat()


def probe(name: str, filter_id: int, region: str, resolution: str) -> None:
    prefix = f"{name:<20} {region:<4} {resolution:<12}"
    try:
        index_url = f"{BASE}/{filter_id}/{region}/index_{resolution}.json"
        index = requests.get(index_url, timeout=30)
        index.raise_for_status()
        timestamps = index.json()["timestamps"]
        # Second-to-last chunk: a full, finished week.
        ts = timestamps[-2]
        chunk_url = f"{BASE}/{filter_id}/{region}/{filter_id}_{region}_{resolution}_{ts}.json"
        chunk = requests.get(chunk_url, timeout=30)
        chunk.raise_for_status()
        values = [value for _, value in chunk.json()["series"]]
    except (requests.RequestException, KeyError, IndexError, ValueError) as error:
        print(prefix, "FAILED:", error)
        return

    present = [value for value in values if value is not None]
    nulls = len(values) - len(present)
    span = f"{day(timestamps[0])} .. {day(timestamps[-1])}"
    value_range = f"{min(present):.0f}..{max(present):.0f}" if present else "no values"
    print(
        prefix,
        f"{len(timestamps)} chunks, {span} | week {day(ts)}: "
        f"{len(values)} points, {nulls} null, values {value_range}",
    )


def main() -> None:
    for name, (filter_id, region) in CANDIDATES.items():
        for resolution in RESOLUTIONS:
            probe(name, filter_id, region, resolution)


if __name__ == "__main__":
    main()
