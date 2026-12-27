"""Error analysis of one method: tables, a figure and a readable report."""

import logging
from pathlib import Path

import matplotlib
import pandas as pd

from energy_forecast.evaluation.errors import add_context, errors_by, worst_days
from energy_forecast.evaluation.tables import to_markdown
from energy_forecast.models.metrics import mae
from energy_forecast.utils.config import PROJECT_ROOT, load_config

matplotlib.use("Agg")  # write image files, never open a window
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

MODEL_COLOR, BASELINE_COLOR = "#257de0", "#f47230"
GROUPS = {
    "price_band": "By actual price (EUR/MWh)",
    "hour": "By hour of the day (Berlin time)",
    "month": "By month",
    "day_type": "By day type",
}


def plot_errors(model: pd.DataFrame, baseline: pd.DataFrame, path: Path) -> None:
    """MAE of the model and the baseline by hour and by month."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, layout="constrained")
    for axis, column, title in zip(
        axes, ["hour", "month"], ["Hour of the day (Berlin)", "Month"], strict=True
    ):
        for context, name, color in [
            (baseline, "Same hour yesterday", BASELINE_COLOR),
            (model, "Gradient boosting", MODEL_COLOR),
        ]:
            values = errors_by(context, column)["mae"]
            axis.plot(values.index, values, color=color, linewidth=2, label=name)
        axis.set_xlabel(title)
        axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(length=0)
    axes[0].set_xticks(range(0, 24, 3))
    axes[1].set_xticks(range(1, 13))
    axes[0].set_ylabel("Mean absolute error (EUR/MWh)")
    axes[0].set_ylim(bottom=0)  # shared axis: set once, after all lines are drawn
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, loc="outside upper left", ncols=2)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def build_report(
    model: pd.DataFrame, baseline: pd.DataFrame, method: str, period: str, days: int
) -> str:
    """Readable summary of all tables; later also a source for the RAG explainer."""
    parts = [
        f"# Error analysis: {method} ({period} period)",
        f"Judged on {len(model):,} hours from {model['day'].min()} to {model['day'].max()}. "
        f"MAE {mae(model['actual'], model['predicted']):.2f} EUR/MWh, "
        f"baseline (same hour yesterday) {mae(baseline['actual'], baseline['predicted']):.2f}.",
        "Bias is the mean of prediction minus actual price: positive means predicted too high.",
        "Price bands are formed by the actual price. Any imperfect forecast is too high in the "
        "lowest bands and too low in the highest ones, so read their bias with care.",
    ]
    for column, title in GROUPS.items():
        table = errors_by(model, column)
        table.insert(3, "baseline_mae", errors_by(baseline, column)["mae"])
        parts += [f"## {title}", to_markdown(table)]
    parts += [f"## The {days} worst days", to_markdown(worst_days(model, days))]
    return "\n\n".join(parts) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    settings = load_config(PROJECT_ROOT / "configs" / "modeling.yaml")["error_analysis"]
    paths, tz = config["paths"], config["data"]["timezone"]

    source = PROJECT_ROOT / paths["processed"] / "predictions.parquet"
    if not source.exists():
        raise SystemExit("No predictions found. Run energy_forecast.models.train first.")
    predictions = pd.read_parquet(source)
    reports = PROJECT_ROOT / paths["reports"]
    reports.mkdir(parents=True, exist_ok=True)

    # One report per period: the validation year, and the test year once it is unlocked.
    for period, rows in predictions.groupby("period", sort=False):
        bands = settings["price_bands"]
        model = add_context(rows, settings["method"], tz, bands)
        baseline = add_context(rows, settings["baseline"], tz, bands)
        report = build_report(model, baseline, settings["method"], period, settings["worst_days"])
        (reports / f"error_analysis_{period}.md").write_text(report, encoding="utf-8")
        plot_errors(model, baseline, reports / f"error_analysis_{period}.png")
        print(report)
        logger.info("Wrote error_analysis_%s.md and .png to %s", period, reports)


if __name__ == "__main__":
    main()
