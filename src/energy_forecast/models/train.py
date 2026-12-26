"""Evaluate forecasting methods on the validation period (baselines first)."""

import logging

import pandas as pd

from energy_forecast.features.build import build_features
from energy_forecast.models.metrics import score
from energy_forecast.models.split import split_masks
from energy_forecast.utils.config import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    modeling = load_config(PROJECT_ROOT / "configs" / "modeling.yaml")
    tz = config["data"]["timezone"]

    table = pd.read_parquet(PROJECT_ROOT / config["paths"]["interim"] / "hourly.parquet")
    target = table[modeling["target"]]
    lags = modeling["lags_hours"]
    features = build_features(table, lags, tz, with_weather=False, target=modeling["target"])

    lag_columns = [f"price_lag_{lag}h" for lag in lags]
    # Every method is judged on the same hours: those with a price and all lags.
    rows = target.notna() & features[lag_columns].notna().all(axis=1)
    split = modeling["split"]
    masks = split_masks(table.index, split["train_end"], split["valid_end"], tz)
    periods = ["valid"] + (["test"] if modeling["report_test"] else [])

    results = []
    for lag in lags:
        prediction = features[f"price_lag_{lag}h"]
        for period in periods:
            result = score(target, prediction, rows & masks[period])
            results.append({"method": f"price {lag} hours earlier", "period": period, **result})

    print(pd.DataFrame(results).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
