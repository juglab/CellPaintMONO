"""Cell-to-cell spread and intensity shifts of matched objects."""

from __future__ import annotations

import numpy as np
import pandas as pd


def spread_ratios(
    reference: pd.DataFrame,
    test: pd.DataFrame,
    channels: list[str],
    statistics: tuple[str, ...] = ("MeanIntensity", "StdIntensity"),
) -> pd.DataFrame:
    """Per channel: SD across matched objects, test / reference, for each intensity statistic.

    Also `median_shift` = median test / median reference - 1 of the mean intensity.
    """
    rows = []
    for ch in channels:
        row: dict[str, float | str] = {"channel": ch}
        for stat in statistics:
            col = f"Intensity_{stat}_{ch}"
            row[f"sd_ratio_{stat}"] = float(np.nanstd(test[col], ddof=1)) / float(
                np.nanstd(reference[col], ddof=1)
            )
        mean_col = f"Intensity_MeanIntensity_{ch}"
        row["median_shift"] = (
            float(np.nanmedian(test[mean_col]))
            / float(np.nanmedian(reference[mean_col]))
            - 1
        )
        rows.append(row)
    return pd.DataFrame(rows)
