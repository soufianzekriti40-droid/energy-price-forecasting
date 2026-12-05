"""Throwaway exploration of the SMARD chart_data endpoints."""

from datetime import datetime
from zoneinfo import ZoneInfo

import requests

BASE = "https://www.smard.de/app/chart_data"
FILTER = 4169  # day-ahead price
REGION = "DE-LU"
RESOLUTION = "quarterhour"
TZ = ZoneInfo("Europe/Berlin")


def to_berlin(ms: int) -> datetime:
    """SMARD timestamps are milliseconds since 1970 (UTC)."""
    return datetime.fromtimestamp(ms / 1000, tz=TZ)


def find_switch(ts: int) -> bool:
    """Find the first hour in a chunk whose four quarter-hour prices differ."""
    url = f"{BASE}/{FILTER}/{REGION}/{FILTER}_{REGION}_{RESOLUTION}_{ts}.json"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    series = resp.json()["series"]
    for start in range(0, len(series) - 3, 4):
        group = [v for _, v in series[start : start + 4]]
        if len(set(group)) > 1:
            print("First hour with differing values:", to_berlin(series[start][0]), group)
            return True
    print("No hour with differing values in chunk", to_berlin(ts).date())
    return False


def main() -> None:
    index_url = f"{BASE}/{FILTER}/{REGION}/index_{RESOLUTION}.json"
    index = requests.get(index_url, timeout=30)
    index.raise_for_status()
    timestamps = index.json()["timestamps"]
    print(f"Index: {len(timestamps)} chunks")

    print("--- locating the switch ---")
    # Chunk 365 starts 2025-09-29, chunk 366 starts 2025-10-06.
    for i in (365, 366):
        if find_switch(timestamps[i]):
            break


if __name__ == "__main__":
    main()
