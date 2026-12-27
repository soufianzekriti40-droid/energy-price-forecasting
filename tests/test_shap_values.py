import numpy as np
import pandas as pd
import pytest

from energy_forecast.evaluation.shap_values import (
    explain,
    explain_day,
    explain_monthly,
    explain_price_model,
    importance,
)
from energy_forecast.models.boosting import fit_model, fit_price_model, predict

TZ = "Europe/Berlin"


@pytest.fixture(scope="module")
def example():
    index = pd.date_range("2025-01-01", periods=300, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    features = pd.DataFrame(
        {"useful": rng.uniform(0, 100, 300), "noise": rng.uniform(0, 100, 300)}, index=index
    )
    everything = pd.Series(True, index=index)
    model = fit_model(features, features["useful"] * 2, everything, {"max_iter": 30})
    base, contributions = explain(model, features)
    return model, features, base, contributions


def test_base_plus_contributions_equals_the_prediction(example):
    model, features, base, contributions = example
    np.testing.assert_allclose(base + contributions.sum(axis=1), predict(model, features))


def test_the_useful_feature_is_ranked_first(example):
    assert importance(example[3]).index[0] == "useful"


def test_explain_day_uses_the_berlin_day():
    index = pd.DatetimeIndex(["2025-01-01 22:00", "2025-01-01 23:00"], tz="UTC")
    contributions = pd.DataFrame({"a": [1.0, 5.0], "b": [0.0, -9.0]}, index=index)
    result = explain_day(contributions, contributions, "2025-01-02", TZ)
    assert result["contribution"].to_dict() == {"b": -9.0, "a": 5.0}
    assert result.index[0] == "b"  # strongest first, sign ignored


def test_unknown_day_is_rejected(example):
    with pytest.raises(ValueError):
        explain_day(example[3], example[1], "2030-01-01", TZ)


def test_every_hour_is_explained_by_the_model_of_its_month():
    index = pd.date_range("2025-01-01", "2025-02-28", freq="1h", tz="UTC")
    numbers = np.arange(len(index), dtype="float64")
    features = pd.DataFrame({"a": numbers, "price_lag_1d": numbers[::-1]}, index=index)
    rows = pd.Series(True, index=index)
    models = {
        "2025-01": fit_price_model(features, features["a"], rows, {"max_iter": 5}),
        "2025-02": fit_price_model(features, features["a"] + 1000, rows, {"max_iter": 5}),
    }
    base, contributions = explain_monthly(models, features, TZ)
    total = base + contributions.sum(axis=1)
    january = index.tz_convert(TZ).month == 1
    np.testing.assert_allclose(total[january], models["2025-01"].predict(features[january]))
    np.testing.assert_allclose(total[~january], models["2025-02"].predict(features[~january]))


def test_the_explanation_of_the_averaged_model_adds_up():
    index = pd.date_range("2025-01-01", periods=300, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    features = pd.DataFrame(
        {"a": rng.uniform(0, 50, 300), "price_lag_1d": rng.uniform(0, 100, 300)}, index=index
    )
    target = features["price_lag_1d"] + features["a"]
    model = fit_price_model(features, target, pd.Series(True, index=index), {"max_iter": 20})
    base, contributions = explain_price_model(model, features)
    np.testing.assert_allclose(base + contributions.sum(axis=1), model.predict(features))
    assert importance(contributions).index[0] == "price_lag_1d"
