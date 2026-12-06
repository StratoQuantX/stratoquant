"""Shared formatting for test reports (internal)."""

import pandas as pd


def result_table(rows: dict) -> pd.DataFrame:
    """Two-column summary table (index = label, column 'value')."""
    return pd.DataFrame({"value": list(rows.values())}, index=list(rows.keys()))


def print_table(title: str, table: pd.DataFrame) -> None:
    print(title)
    print(table.to_string(header=False))
