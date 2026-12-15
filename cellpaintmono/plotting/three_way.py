"""Series order, colours and labels for the three-way figures."""

from __future__ import annotations

import pandas as pd

from .figure_style import FULL, PREDICTED, SERIES_LABELS, SERIES_RGB, SUBSET, rgba

SERIES_ORDER = [FULL, SUBSET, PREDICTED]


def color(series: str, alpha: float = 1.0) -> str:
    """Plotly colour string of a series."""
    return rgba(SERIES_RGB[series], alpha)


def label(series: str) -> str:
    """Display name of a series, e.g. 'MicroSplit (subset)'."""
    return SERIES_LABELS[series]


def long_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack one table per series into one long table with a categorical `series` column.

    Parameters
    ----------
    frames : dict
        Series key (one of SERIES_ORDER) -> table with the same columns.

    Returns
    -------
    pandas.DataFrame
        The rows of all series, `series` ordered as SERIES_ORDER.
    """
    unknown = set(frames) - set(SERIES_ORDER)
    if unknown:
        raise ValueError(f"Unknown series {sorted(unknown)}; use {SERIES_ORDER}")
    table = pd.concat([df.assign(series=key) for key, df in frames.items()], ignore_index=True)
    table["series"] = pd.Categorical(table["series"], categories=SERIES_ORDER, ordered=True)
    return table
