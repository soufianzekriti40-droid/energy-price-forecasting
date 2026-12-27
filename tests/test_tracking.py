import mlflow
import pandas as pd

from energy_forecast.models.tracking import (
    EXPERIMENT,
    code_version,
    data_version,
    flatten,
    log_run,
    metrics_from,
)

RESULTS = pd.DataFrame(
    {
        "method": ["same hour yesterday", "gradient boosting", "gradient boosting + weather"],
        "period": ["valid"] * 3,
        "mae": [3.0, 1.0, 0.9],
        "rmse": [4.0, 2.0, 1.9],
        "hours": [10] * 3,
    }
)


def make_table():
    index = pd.date_range("2025-01-01", periods=3, freq="1h", tz="UTC")
    return pd.DataFrame({"price": [1.0, 2.0, 3.0]}, index=index)


def test_nested_settings_become_flat():
    assert flatten({"a": 1, "b": {"c": 2, "d": {"e": 3}}}) == {"a": 1, "b.c": 2, "b.d.e": 3}


def test_data_version_changes_with_a_single_value():
    table = make_table()
    changed = table.copy()
    changed.iloc[1, 0] = 2.1
    assert data_version(table) == data_version(make_table())
    assert data_version(table) != data_version(changed)


def test_the_main_method_gets_the_short_metric_names():
    metrics = metrics_from(RESULTS)
    assert metrics["valid_mae"] == 1.0
    assert metrics["valid_mae same hour yesterday"] == 3.0
    assert metrics["valid_rmse gradient boosting with weather"] == 1.9


def test_code_version_outside_git_is_unknown(tmp_path):
    assert code_version(tmp_path / "does-not-exist") == "unknown"


def test_a_run_is_written_with_settings_errors_and_files(tmp_path):
    file = tmp_path / "result.csv"
    file.write_text("x")
    folder = tmp_path / "logbook"
    modeling = {"lags_days": [1, 7], "split": {"train_end": "2025"}, "explanation": {"days": 3}}
    for note in ("first", "second"):  # the second run uses the existing logbook
        log_run(folder, RESULTS, modeling, make_table(), "abc123", note, files=(file,))

    runs = mlflow.search_runs(experiment_names=[EXPERIMENT])
    assert set(runs["tags.mlflow.runName"]) == {"first", "second"}
    assert (runs["params.split.train_end"] == "2025").all()
    assert "params.explanation.days" not in runs.columns
    assert (runs["metrics.valid_mae"] == 1.0).all()
    assert (runs["tags.code"] == "abc123").all()
    assert len(list((folder / "files").rglob("result.csv"))) == 2
