"""Download raw data from SMARD."""

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from energy_forecast.utils.files import save_json_atomic

logger = logging.getLogger(__name__)

# A SMARD chunk holds one week. Weeks around a DST change differ by an hour in UTC,
# which the settle margin absorbs.
WEEK_MS = 7 * 24 * 3600 * 1000


def select_chunks(timestamps: list[int], start_ms: int, end_ms: int) -> list[int]:
    """Pick the chunks that cover the period from start_ms to end_ms.

    A chunk holds the week that begins at its timestamp. The chunk containing
    start_ms usually begins *before* start_ms, so it must be included.
    All values are milliseconds since 1970 (UTC), as in the SMARD index.
    """
    ordered = sorted(timestamps)
    if not ordered:
        return []

    starts_before = [ts for ts in ordered if ts <= start_ms]
    first = starts_before[-1] if starts_before else ordered[0]

    return [ts for ts in ordered if first <= ts <= end_ms]


def chunk_path(raw_dir: Path, series_name: str, resolution: str, timestamp: int) -> Path:
    """Where a chunk is stored: one file per chunk, named by its start timestamp."""
    return raw_dir / "smard" / series_name / resolution / f"{timestamp}.json"


def needs_download(path: Path, period_end_ms: int, settle_hours: int) -> bool:
    """Decide whether a chunk must be downloaded.

    A file is final only if it was written at least `settle_hours` after the end
    of its period. A file written earlier may be partial, so it is downloaded
    again, however long ago that was.
    """
    if not path.exists():
        return True
    final_after = period_end_ms / 1000 + settle_hours * 3600
    return path.stat().st_mtime < final_after


def get_json(url: str, timeout: int, max_retries: int) -> dict:
    """GET a URL and return its JSON, retrying with growing waits on failure."""
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            if attempt == max_retries:
                raise
            wait = 2**attempt
            logger.warning("Request failed (%s), retry %d in %ds", error, attempt, wait)
            time.sleep(wait)


def index_url(base_url: str, filter_id: int, region: str, resolution: str) -> str:
    return f"{base_url}/{filter_id}/{region}/index_{resolution}.json"


def chunk_url(base_url: str, filter_id: int, region: str, resolution: str, timestamp: int) -> str:
    return f"{base_url}/{filter_id}/{region}/{filter_id}_{region}_{resolution}_{timestamp}.json"


def ingest_series(
    *,
    base_url: str,
    series_name: str,
    filter_id: int,
    region: str,
    resolution: str,
    raw_dir: Path,
    start_ms: int,
    end_ms: int,
    settle_hours: int,
    timeout: int,
    max_retries: int,
    fetch: Callable[[str, int, int], Any] = get_json,
) -> dict[str, int]:
    """Download the raw weekly chunks of one SMARD series into raw_dir.

    Files that were written after their week had settled are kept. Everything
    else (missing, or written while the week was still running) is downloaded.
    """
    index = fetch(index_url(base_url, filter_id, region, resolution), timeout, max_retries)
    selected = select_chunks(index["timestamps"], start_ms, end_ms)

    downloaded = 0
    skipped = 0
    for timestamp in selected:
        path = chunk_path(raw_dir, series_name, resolution, timestamp)
        if not needs_download(path, timestamp + WEEK_MS, settle_hours):
            skipped += 1
            continue
        url = chunk_url(base_url, filter_id, region, resolution, timestamp)
        save_json_atomic(path, fetch(url, timeout, max_retries))
        downloaded += 1

    logger.info(
        "%s: %d chunks selected, %d downloaded, %d skipped",
        series_name,
        len(selected),
        downloaded,
        skipped,
    )
    return {"selected": len(selected), "downloaded": downloaded, "skipped": skipped}
