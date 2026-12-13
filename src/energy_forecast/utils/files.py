"""Helpers for reading and writing files safely."""

import json
from pathlib import Path
from typing import Any

import pandas as pd


def save_json_atomic(path: Path, data: Any) -> None:
    """Write JSON so that `path` is either complete or absent, never half-written.

    The data goes to a temporary file first. Renaming it to the final name is
    a single step, so a crash during writing cannot leave a broken file behind.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as file:
            json.dump(data, file)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_parquet_atomic(path: Path, frame: pd.DataFrame) -> None:
    """Write a table as Parquet with the same temporary-file-then-rename safety."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        frame.to_parquet(tmp)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def needs_download(path: Path, period_end_ms: int, settle_hours: int) -> bool:
    """Decide whether a cached file must be downloaded again.

    A file is final only if it was written at least `settle_hours` after the end
    of the period it covers. A file written earlier may be partial, so it is
    downloaded again, however long ago that was.
    """
    if not path.exists():
        return True
    final_after = period_end_ms / 1000 + settle_hours * 3600
    return path.stat().st_mtime < final_after
