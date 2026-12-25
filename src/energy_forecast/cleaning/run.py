"""Command line entry point: build the hourly table from the raw files."""

import logging

import pandas as pd

from energy_forecast.cleaning.table import build_table, load_smard_hourly
from energy_forecast.cleaning.weather import read_weather
from energy_forecast.utils.config import PROJECT_ROOT, load_config
from energy_forecast.utils.files import save_parquet_atomic

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    raw_dir = PROJECT_ROOT / config["paths"]["raw"]
    smard = config["sources"]["smard"]
    weather = config["sources"]["open_meteo"]

    parts = [
        load_smard_hourly(raw_dir, name, spec, smard["resolution"])
        for name, spec in smard["series"].items()
    ]
    parts.append(
        read_weather(raw_dir, list(weather["locations"]), weather.get("label_shift_hours"))
    )

    start = pd.Timestamp(str(config["data"]["start_date"]), tz=config["data"]["timezone"])
    table = build_table(parts, start.tz_convert("UTC"))

    path = PROJECT_ROOT / config["paths"]["interim"] / "hourly.parquet"
    save_parquet_atomic(path, table)
    logger.info(
        "Saved %s: %d rows, %d columns, %s to %s",
        path.name,
        len(table),
        table.shape[1],
        table.index[0],
        table.index[-1],
    )


if __name__ == "__main__":
    main()
