"""Train the models and compare them with the baselines on the validation period."""

import logging

import joblib
import pandas as pd

from energy_forecast.features.build import build_features
from energy_forecast.models.boosting import fit_model, predict
from energy_forecast.models.metrics import score
from energy_forecast.models.split import split_masks
from energy_forecast.models.walk_forward import predict_monthly
from energy_forecast.utils.config import PROJECT_ROOT, load_config
from energy_forecast.utils.files import save_parquet_atomic

logger = logging.getLogger(__name__)

BASELINE_NAMES = {1: "same hour yesterday", 7: "same hour last week"}


def make_predictions(table: pd.DataFrame, modeling: dict, tz: str):
    """Return the predictions of all methods, the main models and their features.

    The predictions have one row per judged hour: period, actual price and one
    column per method. The main method is retrained every month and does not use
    weather; its models come as a dictionary with one model per month.

    Training hours are left out, and test hours too unless report_test is true.
    """
    target = table[modeling["target"]]
    lags = modeling["lags_days"]
    split = modeling["split"]
    params = modeling["gradient_boosting"]

    basic = build_features(table, lags, tz, with_weather=False, target=modeling["target"])
    weather = build_features(table, lags, tz, with_weather=True, target=modeling["target"])

    # Every method is judged on the same hours: those with a price and all lags.
    lag_columns = [f"price_lag_{days}d" for days in lags]
    rows = target.notna() & basic[lag_columns].notna().all(axis=1)
    masks = split_masks(table.index, split["train_end"], split["valid_end"], tz)
    periods = ["valid"] + (["test"] if modeling["report_test"] else [])
    judged = rows & pd.concat([masks[period] for period in periods], axis=1).any(axis=1)
    usable = rows & (table.index >= pd.Timestamp(split["train_start"], tz=tz))

    methods = {
        BASELINE_NAMES.get(days, f"same hour {days} days earlier"): basic[f"price_lag_{days}d"]
        for days in lags
    }
    once = fit_model(basic, target, usable & masks["train"], params)
    methods["gradient boosting, trained once"] = predict(once, basic)
    methods["gradient boosting"], models = predict_monthly(
        basic, target, usable, judged, params, tz
    )
    logger.info("Repeating the monthly training with weather features")
    methods["gradient boosting + weather"], _ = predict_monthly(
        weather, target, usable, judged, params, tz
    )

    parts = []
    for period in periods:
        part = pd.DataFrame({"actual": target, **methods})[rows & masks[period]]
        part.insert(0, "period", period)
        parts.append(part)
    predictions = pd.concat(parts)
    return predictions, models, basic.loc[predictions.index]


def compare_methods(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return one row of error measures per method and period."""
    methods = [name for name in predictions.columns if name not in ("period", "actual")]
    return pd.DataFrame(
        [
            {
                "method": name,
                "period": period,
                **score(predictions["actual"], predictions[name], predictions["period"] == period),
            }
            for period in predictions["period"].unique()
            for name in methods
        ]
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    modeling = load_config(PROJECT_ROOT / "configs" / "modeling.yaml")
    paths = config["paths"]

    table = pd.read_parquet(PROJECT_ROOT / paths["interim"] / "hourly.parquet")
    predictions, models, features = make_predictions(table, modeling, config["data"]["timezone"])
    processed = PROJECT_ROOT / paths["processed"]
    save_parquet_atomic(processed / "predictions.parquet", predictions)
    save_parquet_atomic(processed / "features.parquet", features)
    model_file = PROJECT_ROOT / paths["models"] / "gradient_boosting.joblib"
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, model_file)

    results = compare_methods(predictions).round(2)
    report = PROJECT_ROOT / paths["reports"] / "model_comparison.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(report, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
