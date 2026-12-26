"""Compare the baselines and the gradient boosting model on the validation period."""

import logging

import pandas as pd

from energy_forecast.features.build import build_features
from energy_forecast.models.boosting import fit_predict
from energy_forecast.models.metrics import score
from energy_forecast.models.split import split_masks
from energy_forecast.utils.config import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)


def compare_methods(table: pd.DataFrame, modeling: dict, tz: str) -> pd.DataFrame:
    """Return one row of error measures per method and period."""
    target = table[modeling["target"]]
    lags = modeling["lags_hours"]
    split = modeling["split"]

    basic = build_features(table, lags, tz, with_weather=False, target=modeling["target"])
    weather = build_features(table, lags, tz, with_weather=True, target=modeling["target"])

    # Every method is judged on the same hours: those with a price and all lags.
    lag_columns = [f"price_lag_{lag}h" for lag in lags]
    rows = target.notna() & basic[lag_columns].notna().all(axis=1)
    masks = split_masks(table.index, split["train_end"], split["valid_end"], tz)
    recent = table.index >= pd.Timestamp(split["train_start"], tz=tz)
    train_rows = rows & masks["train"] & recent
    logger.info("Training on %d hours", train_rows.sum())

    predictions = {f"price {lag} hours earlier": basic[f"price_lag_{lag}h"] for lag in lags}
    params = modeling["gradient_boosting"]
    predictions["gradient boosting"] = fit_predict(basic, target, train_rows, params)
    predictions["gradient boosting + weather"] = fit_predict(weather, target, train_rows, params)

    periods = ["valid"] + (["test"] if modeling["report_test"] else [])
    return pd.DataFrame(
        [
            {"method": name, "period": period, **score(target, prediction, rows & masks[period])}
            for period in periods
            for name, prediction in predictions.items()
        ]
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    modeling = load_config(PROJECT_ROOT / "configs" / "modeling.yaml")

    table = pd.read_parquet(PROJECT_ROOT / config["paths"]["interim"] / "hourly.parquet")
    results = compare_methods(table, modeling, config["data"]["timezone"]).round(2)

    report = PROJECT_ROOT / config["paths"]["reports"] / "model_comparison.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(report, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
