"""Formatting shared by the reports."""

import pandas as pd


def to_markdown(table: pd.DataFrame) -> str:
    """Format a table for a report, without needing an extra library."""
    table = table.reset_index()
    if "share_of_error" in table:
        table["share_of_error"] = (table["share_of_error"] * 100).round(1).astype(str) + " %"
    table = table.round(1)
    lines = [list(table.columns), ["---"] * len(table.columns)]
    lines += table.astype(str).to_numpy().tolist()
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines)
