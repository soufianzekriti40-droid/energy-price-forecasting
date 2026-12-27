"""Write every training run into an MLflow logbook: settings, data, code version, errors."""

import hashlib
import os
import subprocess
from pathlib import Path

import pandas as pd

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # send no usage statistics
import mlflow  # noqa: E402  (the setting above must come first)

EXPERIMENT = "day-ahead price"
MAIN_METHOD = "gradient boosting"


def flatten(settings: dict, prefix: str = "") -> dict:
    """Turn nested settings into one level: {'split': {'a': 1}} becomes {'split.a': 1}."""
    flat = {}
    for key, value in settings.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def code_version(root: Path) -> str:
    """The current Git commit, marked if there are changes that are not committed."""

    def git(*arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments], cwd=root, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    try:
        commit = git("rev-parse", "--short", "HEAD")
        return f"{commit} + uncommitted changes" if git("status", "--porcelain") else commit
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def data_version(table: pd.DataFrame) -> str:
    """Short fingerprint of the table: it changes as soon as any value changes."""
    hashes = pd.util.hash_pandas_object(table, index=True).to_numpy()
    return hashlib.sha256(hashes.tobytes()).hexdigest()[:12]


def metrics_from(results: pd.DataFrame) -> dict[str, float]:
    """Errors of all methods; the main method gets the short names, such as valid_mae."""
    metrics = {}
    for row in results.to_dict("records"):
        name = "" if row["method"] == MAIN_METHOD else " " + row["method"].replace(",", "")
        name = name.replace("+", "with")
        for measure in ("mae", "rmse"):
            metrics[f"{row['period']}_{measure}{name}"] = row[measure]
    return metrics


def log_run(
    folder: Path,
    results: pd.DataFrame,
    modeling: dict,
    table: pd.DataFrame,
    code: str,
    note: str | None = None,
    files: tuple[Path, ...] = (),
) -> str:
    """Add one entry to the logbook in the given folder and return its id."""
    folder.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(folder / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(folder / "files").as_uri())
    mlflow.set_experiment(EXPERIMENT)

    # Settings of the reports do not influence the model, so they are left out.
    relevant = {k: v for k, v in modeling.items() if k not in ("error_analysis", "explanation")}
    with mlflow.start_run(run_name=note) as run:
        mlflow.log_params(flatten(relevant))
        mlflow.log_params({"data.rows": len(table), "data.last_hour": str(table.index.max())})
        mlflow.set_tags({"code": code, "data": data_version(table)})
        mlflow.log_metrics(metrics_from(results))
        for file in files:
            mlflow.log_artifact(str(file))
    return run.info.run_id
