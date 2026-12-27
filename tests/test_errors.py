import pandas as pd
import pytest

from energy_forecast.evaluation.errors import add_context, errors_by, worst_days

TZ = "Europe/Berlin"
BANDS = [0, 100]


def make_context(actual, predicted, start="2025-01-03 22:00"):
    index = pd.date_range(start, periods=len(actual), freq="1h", tz="UTC")
    predictions = pd.DataFrame({"actual": actual, "model": predicted}, index=index)
    return add_context(predictions, "model", TZ, BANDS)


def test_positive_error_means_predicted_too_high():
    context = make_context([10.0, 10.0], [15.0, 7.0])
    assert context["error"].tolist() == [5.0, -3.0]
    assert context["abs_error"].tolist() == [5.0, 3.0]


def test_groups_use_berlin_time():
    context = make_context([10.0, 10.0], [10.0, 10.0])  # Friday 23:00 and Saturday 00:00
    assert context["hour"].tolist() == [23, 0]
    assert context["day_type"].tolist() == ["weekday", "weekend"]
    assert context["day"].tolist() == ["2025-01-03", "2025-01-04"]


def test_price_bands_include_their_lower_edge():
    context = make_context([-0.1, 0.0, 99.9, 100.0], [0.0] * 4)
    assert context["price_band"].tolist() == ["below 0", "0 to 100", "0 to 100", "100 and more"]


def test_errors_by_group():
    context = make_context([-10.0, 50.0, 50.0], [0.0, 60.0, 30.0])
    result = errors_by(context, "price_band")
    assert result.loc["0 to 100", "hours"] == 2
    assert result.loc["0 to 100", "mae"] == 15.0
    assert result.loc["0 to 100", "bias"] == -5.0
    assert result["share_of_error"].sum() == pytest.approx(1.0)


def test_worst_days_come_first():
    context = make_context([0.0, 0.0], [1.0, 9.0])
    assert worst_days(context, 1).index.tolist() == ["2025-01-04"]
