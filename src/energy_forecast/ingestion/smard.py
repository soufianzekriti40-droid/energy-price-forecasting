"""Download raw data from SMARD."""

import logging
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)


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


def needs_download(path: Path, timestamp: int, refresh: set[int]) -> bool:
    """Decide whether a chunk must be downloaded.

    Past weeks never change, so an existing file is kept. Chunks in `refresh`
    (the newest weeks) are still being filled and are always downloaded again.
    """
    return timestamp in refresh or not path.exists()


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
