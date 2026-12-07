from pathlib import Path

import pytest

from energy_forecast.utils.config import load_config


def test_config_defines_price_series():
    config = load_config()
    price = config["sources"]["smard"]["series"]["price_day_ahead"]
    assert price["filter"] == 4169
    assert price["region"] == "DE-LU"


def test_missing_config_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config(Path("does_not_exist.yaml"))
