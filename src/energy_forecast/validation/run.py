"""Command line entry point: validate the hourly table and write a report."""

import logging
import sys

import pandas as pd

from energy_forecast.utils.config import PROJECT_ROOT, load_config
from energy_forecast.utils.files import save_json_atomic
from energy_forecast.validation.checks import validate

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    table = pd.read_parquet(PROJECT_ROOT / config["paths"]["interim"] / "hourly.parquet")
    report = validate(table, config["validation"])

    path = PROJECT_ROOT / config["paths"]["reports"] / "validation.json"
    save_json_atomic(path, report)

    for item in report["findings"]:
        if item["level"] != "info":
            logger.warning(
                "%s | %s | %s | %s", item["level"], item["rule"], item["column"], item["detail"]
            )
    logger.info(
        "Validation %s: %d rows, %d errors, report in %s",
        "PASSED" if report["passed"] else "FAILED",
        report["rows"],
        report["errors"],
        path.name,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
