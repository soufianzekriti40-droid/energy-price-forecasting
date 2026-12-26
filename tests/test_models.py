import numpy as np
import pandas as pd
import pytest

from energy_forecast.models.metrics import mae, rmse, score
from energy_forecast.models.split import split_masks

TZ = "Europe/Berlin"


def test_split_periods_do_not_overlap_and_cover_everything():
    index = pd.date_range("2024-12-30", "2026-01-03", freq="1h", tz="UTC")
    masks = split_masks(index, "2025-01-01", "2026-01-01", TZ)
    total = masks["train"].astype(int) + masks["valid"].astype(int) + masks["test"].astype(int)
    assert (total == 1).all()


def test_split_boundary_is_berlin_midnight():
    index = pd.DatetimeIndex(
        [pd.Timestamp("2024-12-31 22:00", tz="UTC"), pd.Timestamp("2024-12-31 23:00", tz="UTC")]
    )
    masks = split_masks(index, "2025-01-01", "2026-01-01", TZ)
    assert masks["train"].tolist() == [True, False]
    assert masks["valid"].tolist() == [False, True]


def test_mae_and_rmse():
    y = np.array([0.0, 0.0])
    prediction = np.array([3.0, 4.0])
    assert mae(y, prediction) == 3.5
    assert rmse(y, prediction) == pytest.approx(np.sqrt(12.5))


def test_score_uses_only_the_selected_rows():
    index = pd.date_range("2024-01-01", periods=3, freq="1h", tz="UTC")
    y = pd.Series([1.0, 2.0, 100.0], index=index)
    prediction = pd.Series([2.0, 4.0, 0.0], index=index)
    selected = pd.Series([True, True, False], index=index)
    result = score(y, prediction, selected)
    assert result["mae"] == 1.5
    assert result["rmse"] == pytest.approx(np.sqrt(2.5))
    assert result["hours"] == 2
