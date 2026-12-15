"""Well-level profiles: identity retrieval and distance geometry."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import spearmanr


def well_profiles(
    z: npt.NDArray, wells: npt.NDArray, features: list[str], prefix: str
) -> pd.DataFrame:
    """Median of each feature over the cells of a well; columns `<prefix>_<feature>`."""
    df = pd.DataFrame(z, columns=[f"{prefix}_{f}" for f in features])
    df["well_id"] = wells
    return df.groupby("well_id").median()


def standardise(
    reference: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardise both profile sets with the reference across-well mean and SD.

    Features constant across reference wells are dropped; test rows follow reference order.
    """
    test = test.loc[reference.index, reference.columns]
    mean, sd = reference.mean(), reference.std()
    keep = sd > 0
    # Missing values become the across-well mean (0); one NaN would make every correlation NaN.
    return (
        ((reference - mean) / sd).loc[:, keep].fillna(0),
        ((test - mean) / sd).loc[:, keep].fillna(0),
    )


def remove_global_offset(reference: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Test profiles minus the mean test-minus-reference difference shared by all wells."""
    return test - (test - reference).mean()


def retrieval(reference: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of every test profile (rows) with every reference profile (columns)."""
    n = len(test)
    corr = np.corrcoef(test.to_numpy(), reference.to_numpy())[:n, n:]
    return pd.DataFrame(corr, index=test.index, columns=reference.index)


def hit_rate(corr: pd.DataFrame) -> float:
    """Fraction of test wells whose best-correlated reference well is their own."""
    best = corr.columns[corr.to_numpy().argmax(axis=1)]
    return float(np.mean(best == corr.index))


def distance_geometry(
    reference: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, float]:
    """Euclidean distances of every well pair in both series, and their Spearman correlation."""
    rows = [
        {
            "well_a": a,
            "well_b": b,
            "ref_distance": float(np.linalg.norm(reference.loc[a] - reference.loc[b])),
            "test_distance": float(np.linalg.norm(test.loc[a] - test.loc[b])),
        }
        for a, b in combinations(reference.index, 2)
    ]
    out = pd.DataFrame(rows)
    return out, float(spearmanr(out["ref_distance"], out["test_distance"])[0])
