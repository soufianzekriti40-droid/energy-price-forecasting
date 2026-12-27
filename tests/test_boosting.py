import numpy as np
import pandas as pd
import pytest

from energy_forecast.models.boosting import fit_model, fit_price_model, predict
from energy_forecast.models.train import compare_methods, make_predictions

TZ = "Europe/Berlin"
PARAMS = {"max_iter": 20, "early_stopping": False, "random_state": 0}
MODELING = {
    "target": "price_day_ahead",
    "lags_days": [1, 7],
    "split": {"train_start": "2024-01-15", "train_end": "2024-03-01", "valid_end": "2024-04-01"},
    "report_test": False,
    "gradient_boosting": PARAMS,
}


def make_table():
    index = pd.date_range("2023-12-31 23:00", "2024-04-30", freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    load = rng.uniform(40_000, 70_000, len(index))
    return pd.DataFrame(
        {
            "price_day_ahead": load / 1000,
            "load_forecast": load,
            "solar_forecast": 10.0,
            "wind_onshore_forecast": 20.0,
            "wind_offshore_forecast": 5.0,
            "temperature_2m_berlin": 1.0,
        },
        index=index,
    )


def test_target_outside_the_training_rows_does_not_influence_the_model():
    table = make_table()
    features = table[["load_forecast"]]
    target = table["price_day_ahead"]
    train_rows = pd.Series(table.index < pd.Timestamp("2024-03-01", tz=TZ), index=table.index)
    changed = target.where(train_rows, 9999.0)
    first = predict(fit_model(features, target, train_rows, PARAMS), features)
    second = predict(fit_model(features, changed, train_rows, PARAMS), features)
    pd.testing.assert_series_equal(first, second)


def test_price_model_is_the_average_of_its_two_parts():
    table = make_table()
    features = table[["load_forecast"]].assign(price_lag_1d=50.0)
    everything = pd.Series(True, index=table.index)
    model = fit_price_model(features, table["price_day_ahead"], everything, PARAMS)
    parts = model.predict_parts(features)
    expected = (parts["level"] + parts["change"]) / 2
    pd.testing.assert_series_equal(model.predict(features), expected, check_names=False)


def test_the_change_model_follows_a_new_price_level():
    index = pd.date_range("2024-01-01", periods=500, freq="1h", tz="UTC")
    yesterday = pd.Series(np.random.default_rng(0).uniform(50, 100, 500), index=index)
    features = pd.DataFrame({"price_lag_1d": yesterday})
    everything = pd.Series(True, index=index)
    model = fit_price_model(features, yesterday + 5, everything, PARAMS)
    parts = model.predict_parts(features + 1000)  # far above everything seen in training
    assert parts["change"].min() > 1000
    assert parts["level"].max() < 200


def test_empty_training_period_is_rejected():
    table = make_table()
    nothing = pd.Series(False, index=table.index)
    with pytest.raises(ValueError):
        fit_model(table[["load_forecast"]], table["price_day_ahead"], nothing, PARAMS)


def test_model_beats_the_baselines_when_the_price_follows_the_load():
    results = compare_methods(make_predictions(make_table(), MODELING, TZ)[0]).set_index("method")
    assert results.loc["gradient boosting", "mae"] < results.loc["same hour yesterday", "mae"]


def test_all_methods_are_judged_on_the_same_hours_and_the_test_period_stays_hidden():
    results = compare_methods(make_predictions(make_table(), MODELING, TZ)[0])
    assert len(results) == 6
    assert results["hours"].nunique() == 1
    assert set(results["period"]) == {"valid"}
