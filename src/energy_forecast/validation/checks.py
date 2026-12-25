"""Rule-based checks of the hourly table. Each check returns a list of findings."""

import pandas as pd

ERROR, WARNING, INFO = "error", "warning", "info"


def finding(level: str, rule: str, detail: str, column: str | None = None) -> dict:
    return {"level": level, "rule": rule, "column": column, "detail": detail}


def check_timeline(table: pd.DataFrame) -> list[dict]:
    """The index must be UTC and hold every hour between first and last exactly once."""
    if table.empty:
        return [finding(ERROR, "timeline", "the table is empty")]
    index = table.index
    if str(getattr(index, "tz", None)) != "UTC":
        return [finding(ERROR, "timeline", "the index is not in UTC")]

    findings = []
    if not index.is_unique:
        findings.append(finding(ERROR, "timeline", "duplicate timestamps"))
    if not index.is_monotonic_increasing:
        findings.append(finding(ERROR, "timeline", "timestamps are not in order"))
    missing = pd.date_range(index.min(), index.max(), freq="1h").difference(index)
    if len(missing):
        detail = f"{len(missing)} hours missing, first {missing[0]}"
        findings.append(finding(ERROR, "timeline", detail))
    return findings


def nan_blocks(series: pd.Series) -> list[tuple[int, int]]:
    """Return (first position, length) for every run of empty values."""
    blocks = []
    start = None
    for position, empty in enumerate(series.isna().to_numpy()):
        if empty and start is None:
            start = position
        elif not empty and start is not None:
            blocks.append((start, position - start))
            start = None
    if start is not None:
        blocks.append((start, len(series) - start))
    return blocks


def check_gaps(table: pd.DataFrame, limits: dict[str, int]) -> list[dict]:
    """Report every run of empty values, judged by where it sits in the table."""
    findings = []
    size = len(table)
    for column in table.columns:
        for start, length in nan_blocks(table[column]):
            if length == size:
                findings.append(finding(ERROR, "gaps", "the column is empty", column))
                continue
            if start == 0:
                place = "start"
            elif start + length == size:
                place = "end"
            else:
                place = "middle"
            level = ERROR if length > limits[place] else INFO
            detail = f"{length} empty hours from {table.index[start]} ({place} of the table)"
            findings.append(finding(level, "gaps", detail, column))
    return findings


def check_ranges(table: pd.DataFrame, ranges: dict[str, list[float]]) -> list[dict]:
    """Values must lie inside the bounds of the first prefix that matches the column."""
    findings = []
    for column in table.columns:
        bounds = next((b for prefix, b in ranges.items() if column.startswith(prefix)), None)
        if bounds is None:
            findings.append(finding(WARNING, "ranges", "no range rule for this column", column))
            continue
        low, high = bounds
        values = table[column]
        outside = values[(values < low) | (values > high)]
        if len(outside):
            detail = (
                f"{len(outside)} values outside [{low}, {high}], first at {outside.index[0]}, "
                f"min {values.min()}, max {values.max()}"
            )
            findings.append(finding(ERROR, "ranges", detail, column))
    return findings


def validate(table: pd.DataFrame, rules: dict) -> dict:
    """Run all checks and return a report that is easy to save and to read."""
    findings = check_timeline(table)
    findings += check_gaps(table, rules["max_gap_hours"])
    findings += check_ranges(table, rules["ranges"])
    errors = sum(item["level"] == ERROR for item in findings)
    return {
        "passed": errors == 0,
        "rows": len(table),
        "columns": len(table.columns),
        "errors": errors,
        "findings": findings,
    }
