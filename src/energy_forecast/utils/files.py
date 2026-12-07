"""Helpers for writing files safely."""

import json
from pathlib import Path
from typing import Any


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
