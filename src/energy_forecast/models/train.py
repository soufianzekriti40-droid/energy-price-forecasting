"""Train the model and compare it with the baselines on the validation period."""

import logging

import joblib
import pandas as pd

from energy_forecast.features.build import build_features
from energy_forecast.models.boosting import fit_model, predict
from energy_forecast.models.metrics import score
from energy_forecast.models.split import split_masks
from energy_forecast.utils.config import PROJECT_ROOT, load_config
from energy_forecast.utils.files import save_parquet_atomic

logger = logging.getLogger(__name__)


def make_predictions(table: pd.DataFrame, modeling: dict, tz: str):
    """Train the models and return predictions, main model and its features.

    The predictions have one row per judged hour: period, actual price and one
    column per method. The features (same rows) are those of the main model, the
    one without weather.

    Training hours are left out, and test hours too unless report_test is true.
    """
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

    methods = {f"price {lag} hours earlier": basic[f"price_lag_{lag}h"] for lag in lags}
    params = modeling["gradient_boosting"]
    model = fit_model(basic, target, train_rows, params)
    weather_model = fit_model(weather, target, train_rows, params)
    methods["gradient boosting"] = predict(model, basic)
    methods["gradient boosting + weather"] = predict(weather_model, weather)

    periods = ["valid"] + (["test"] if modeling["report_test"] else [])
    parts = []
    for period in periods:
        selected = rows & masks[period]
        part = pd.DataFrame({"actual": target, **methods})[selected]
        part.insert(0, "period", period)
        parts.append(part)
    predictions = pd.concat(parts)
    return predictions, model, basic.loc[predictions.index]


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
    predictions, model, features = make_predictions(table, modeling, config["data"]["timezone"])
    processed = PROJECT_ROOT / paths["processed"]
    save_parquet_atomic(processed / "predictions.parquet", predictions)
    save_parquet_atomic(processed / "features.parquet", features)
    model_file = PROJECT_ROOT / paths["models"] / "gradient_boosting.joblib"
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_file)

    results = compare_methods(predictions).round(2)
    report = PROJECT_ROOT / paths["reports"] / "model_comparison.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(report, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
