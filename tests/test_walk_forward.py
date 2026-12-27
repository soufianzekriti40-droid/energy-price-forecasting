import numpy as np
import pandas as pd

from energy_forecast.models.walk_forward import predict_monthly

TZ = "Europe/Berlin"
PARAMS = {"max_iter": 10, "early_stopping": False, "random_state": 0}


def make_data():
    index = pd.date_range("2024-01-01", "2024-04-30 21:00", freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    features = pd.DataFrame(
        {"x": rng.uniform(0, 100, len(index)), "price_lag_1d": rng.uniform(0, 100, len(index))},
        index=index,
    )
    rows = pd.Series(True, index=index)
    wanted = pd.Series(index >= pd.Timestamp("2024-03-01", tz=TZ), index=index)
    return features, features["x"] * 2, rows, wanted


def test_one_model_per_month_and_only_the_wanted_hours_are_predicted():
    features, target, rows, wanted = make_data()
    prediction, models = predict_monthly(features, target, rows, wanted, PARAMS, TZ)
    assert list(models) == ["2024-03", "2024-04"]
    assert prediction[wanted].notna().all(axis=None)
    assert prediction[~wanted].isna().all(axis=None)


def test_a_month_is_never_predicted_with_its_own_prices_or_later_ones():
    features, target, rows, wanted = make_data()
    april = features.index >= pd.Timestamp("2024-04-01", tz=TZ)
    changed = target.where(~april, 9999.0)
    first, _ = predict_monthly(features, target, rows, wanted, PARAMS, TZ)
    second, _ = predict_monthly(features, changed, rows, wanted, PARAMS, TZ)
    pd.testing.assert_frame_equal(first, second)


def test_later_months_learn_from_the_months_before():
    features, target, rows, wanted = make_data()
    march = features.index.tz_convert(TZ).month == 3
    changed = target.where(~march, 9999.0)
    first, _ = predict_monthly(features, target, rows, wanted, PARAMS, TZ)
    second, _ = predict_monthly(features, changed, rows, wanted, PARAMS, TZ)
    april = features.index >= pd.Timestamp("2024-04-01", tz=TZ)
    assert not np.allclose(first[april], second[april])
