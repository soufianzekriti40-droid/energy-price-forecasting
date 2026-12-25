import pandas as pd

from energy_forecast.validation.checks import (
    check_gaps,
    check_ranges,
    check_timeline,
    nan_blocks,
    validate,
)

NAN = float("nan")
LIMITS = {"middle": 2, "start": 1, "end": 3}
RULES = {"max_gap_hours": LIMITS, "ranges": {"price": [-500, 4000]}}


def table(**columns):
    length = len(next(iter(columns.values())))
    index = pd.date_range("2024-01-01", periods=length, freq="1h", tz="UTC")
    return pd.DataFrame(columns, index=index)


def levels(findings):
    return [item["level"] for item in findings]


def test_nan_blocks_finds_each_run():
    assert nan_blocks(pd.Series([1, NAN, NAN, 3, NAN])) == [(1, 2), (4, 1)]


def test_clean_timeline_has_no_findings():
    assert check_timeline(table(a=[1, 2, 3])) == []


def test_missing_hour_is_an_error():
    t = table(a=[1, 2, 3, 4])
    assert levels(check_timeline(t.drop(t.index[2]))) == ["error"]


def test_duplicate_timestamp_is_an_error():
    t = table(a=[1, 2, 3])
    assert "error" in levels(check_timeline(pd.concat([t, t.iloc[[0]]])))


def test_index_without_utc_is_an_error():
    assert levels(check_timeline(table(a=[1, 2]).tz_localize(None))) == ["error"]


def test_empty_table_is_an_error():
    assert levels(check_timeline(table(a=[1]).iloc[0:0])) == ["error"]


def test_short_gap_in_the_middle_is_only_reported():
    assert levels(check_gaps(table(a=[1, NAN, NAN, 4, 5, 6]), LIMITS)) == ["info"]


def test_long_gap_in_the_middle_is_an_error():
    assert levels(check_gaps(table(a=[1, NAN, NAN, NAN, 5, 6]), LIMITS)) == ["error"]


def test_gap_at_the_end_is_tolerated_up_to_its_limit():
    assert levels(check_gaps(table(a=[1, 2, 3, 4, 5, NAN, NAN, NAN]), LIMITS)) == ["info"]
    assert levels(check_gaps(table(a=[1, 2, 3, 4, NAN, NAN, NAN, NAN]), LIMITS)) == ["error"]


def test_gap_at_the_start_is_judged_by_the_start_limit():
    assert levels(check_gaps(table(a=[NAN, 2, 3, 4]), LIMITS)) == ["info"]
    assert levels(check_gaps(table(a=[NAN, NAN, 3, 4]), LIMITS)) == ["error"]


def test_completely_empty_column_is_an_error():
    assert levels(check_gaps(table(a=[NAN, NAN, NAN]), LIMITS)) == ["error"]


def test_value_outside_the_range_is_an_error_and_nan_is_not():
    findings = check_ranges(table(price=[10, 5000, NAN]), {"price": [-500, 4000]})
    assert levels(findings) == ["error"]
    assert "1 values outside" in findings[0]["detail"]


def test_ranges_match_by_prefix_and_unknown_columns_warn():
    t = table(temp_berlin=[1, 2], other=[1, 2])
    findings = check_ranges(t, {"temp_": [-40, 50]})
    assert levels(findings) == ["warning"]
    assert findings[0]["column"] == "other"


def test_validate_passes_on_a_clean_table():
    report = validate(table(price=[1.0, 2.0, 3.0]), RULES)
    assert report["passed"] and report["errors"] == 0


def test_validate_fails_when_a_rule_is_broken():
    report = validate(table(price=[1.0, 9999.0, 3.0]), RULES)
    assert not report["passed"] and report["errors"] == 1
