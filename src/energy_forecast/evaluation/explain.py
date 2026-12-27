"""Explain the saved models with SHAP: feature importance and the worst days."""

import logging
from pathlib import Path

import joblib
import matplotlib
import pandas as pd

from energy_forecast.evaluation.errors import add_context, worst_days
from energy_forecast.evaluation.shap_values import explain_day, explain_monthly, importance
from energy_forecast.evaluation.tables import to_markdown
from energy_forecast.utils.config import PROJECT_ROOT, load_config
from energy_forecast.utils.files import save_parquet_atomic

matplotlib.use("Agg")  # write image files, never open a window
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)


def plot_importance(values: pd.Series, path: Path) -> None:
    """Horizontal bars, most important feature on top."""
    values = values[::-1]
    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    bars = axis.barh(values.index, values, color="#257de0", height=0.65)
    axis.bar_label(bars, fmt="%.1f", padding=4)
    axis.set_xlabel("Mean size of the contribution to the prediction (EUR/MWh)")
    axis.spines[["top", "right", "bottom"]].set_visible(False)
    axis.tick_params(length=0)
    axis.set_xticks([])
    figure.savefig(path, dpi=150)
    plt.close(figure)


def build_report(
    base: pd.Series,
    contributions: pd.DataFrame,
    features: pd.DataFrame,
    context: pd.DataFrame,
    days: int,
    tz: str,
) -> str:
    """Readable explanation report; later also a source for the RAG explainer."""
    parts = [
        "# What drives the predictions (SHAP)",
        "Every prediction is a base value (the model's average prediction on its training data) "
        "plus one contribution per feature. The model is retrained every month, so the base value "
        f"changes too: here between {base.min():.1f} and {base.max():.1f} EUR/MWh.",
        "The contributions describe the model, not the causes of the market price. Related "
        "features share their credit: residual load is computed from the load, wind and solar "
        "forecasts, so a small contribution of wind alone does not mean that wind is unimportant.",
        "## Feature importance (mean size of the contribution, EUR/MWh)",
        to_markdown(importance(contributions).rename_axis("feature").to_frame("mean_size")),
    ]
    for day, row in worst_days(context, days).iterrows():
        predicted = row["mean_price"] + row["bias"]
        parts += [
            f"## {day}: predicted {predicted:.0f}, actual {row['mean_price']:.0f} (daily means)",
            to_markdown(
                explain_day(contributions, features, day, tz).head(6).rename_axis("feature")
            ),
        ]
    return "\n\n".join(parts) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    modeling = load_config(PROJECT_ROOT / "configs" / "modeling.yaml")
    settings, errors = modeling["explanation"], modeling["error_analysis"]
    paths, tz = config["paths"], config["data"]["timezone"]
    processed, reports = PROJECT_ROOT / paths["processed"], PROJECT_ROOT / paths["reports"]

    model_file = PROJECT_ROOT / paths["models"] / "gradient_boosting.joblib"
    if not model_file.exists():
        raise SystemExit("No saved model found. Run energy_forecast.models.train first.")
    models = joblib.load(model_file)
    predictions = pd.read_parquet(processed / "predictions.parquet")
    predictions = predictions[predictions["period"] == errors["period"]]
    features = pd.read_parquet(processed / "features.parquet").loc[predictions.index]

    logger.info("Explaining %d predictions, this can take a minute", len(features))
    base, contributions = explain_monthly(models, features, tz)
    save_parquet_atomic(processed / "shap_values.parquet", contributions.assign(base_value=base))

    context = add_context(predictions, "gradient boosting", tz, errors["price_bands"])
    report = build_report(base, contributions, features, context, settings["days"], tz)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "explanations.md").write_text(report, encoding="utf-8")
    plot_importance(importance(contributions), reports / "shap_importance.png")
    print(report)
    logger.info("Wrote explanations.md and shap_importance.png to %s", reports)


if __name__ == "__main__":
    main()
