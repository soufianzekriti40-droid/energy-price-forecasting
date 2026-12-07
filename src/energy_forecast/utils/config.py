"""Load the project configuration from YAML."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Read the YAML config file and return it as a dictionary."""
    config_path = path or DEFAULT_CONFIG_PATH
    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)
