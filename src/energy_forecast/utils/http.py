"""HTTP helpers shared by all data sources."""

import logging
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)


def get_json(url: str, timeout: int, max_retries: int) -> Any:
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
