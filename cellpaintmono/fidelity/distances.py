"""Distribution distances on robust z, calibrated by a noise floor and a well-to-well yardstick.

Noise floor: distance after shuffling reference/test labels within an image.
Yardstick: distance between reference cells of two wells minus their own shuffle null.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import numpy.typing as npt
import ot
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA


def w1(a: npt.NDArray, b: npt.NDArray) -> float:
    """One-dimensional Wasserstein-1 distance ignoring NaN; NaN if either sample is empty."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(wasserstein_distance(a, b))


def w1_shuffle_null(
    a: npt.NDArray, b: npt.NDArray, rng: np.random.Generator, n_shuffles: int
) -> npt.NDArray:
    """W1 distances after `n_shuffles` label shuffles of two samples, group sizes kept."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    pool = np.concatenate([a, b])
    out = np.empty(n_shuffles)
    for k in range(n_shuffles):
        perm = rng.permutation(pool)
        out[k] = w1(perm[: len(a)], perm[len(a) :])
    return out


def per_image_distances(
    z_ref: npt.NDArray,
    z_test: npt.NDArray,
    ref_images: npt.NDArray,
    test_images: npt.NDArray,
    image_ids: list[str],
    rng: np.random.Generator,
    n_shuffles: int,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Reference vs test W1, mean and SD of its shuffle null, each shape (images, features)."""
    n_features = z_ref.shape[1]
    distance = np.full((len(image_ids), n_features), np.nan)
    noise = np.full((len(image_ids), n_features), np.nan)
    noise_sd = np.full((len(image_ids), n_features), np.nan)
    for i, image_id in enumerate(image_ids):
        a, b = z_ref[ref_images == image_id], z_test[test_images == image_id]
        for j in range(n_features):
            distance[i, j] = w1(a[:, j], b[:, j])
            null = w1_shuffle_null(a[:, j], b[:, j], rng, n_shuffles)
            noise[i, j], noise_sd[i, j] = _mean_sd(null)
    return distance, noise, noise_sd


def _mean_sd(null: npt.NDArray) -> tuple[float, float]:
    """Mean and standard deviation of shuffle distances (NaN if all are NaN)."""
    if np.isnan(null).all():
        return np.nan, np.nan
    return float(np.nanmean(null)), float(np.nanstd(null))


def well_pairs(
    wells: pd.DataFrame,
    mode: str,
    max_pairs: int | None,
    rng: np.random.Generator,
) -> list[tuple[str, str]]:
    """Pairs of different wells (`mode` "all" or "same_plate"), a random subset of `max_pairs` if given."""
    plate = dict(zip(wells["well_id"], wells["plate"], strict=True))
    pairs = list(combinations(wells["well_id"], 2))
    if mode == "same_plate":
        pairs = [p for p in pairs if plate[p[0]] == plate[p[1]]]
    if not pairs:
        raise ValueError(f"No well pairs for mode {mode!r}")
    if max_pairs is not None and len(pairs) > max_pairs:
        idx = rng.choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[i] for i in sorted(idx)]
    return pairs


def well_yardstick(
    z_ref: npt.NDArray,
    ref_wells: npt.NDArray,
    pairs: list[tuple[str, str]],
    rng: np.random.Generator,
    n_shuffles: int,
) -> tuple[npt.NDArray, npt.NDArray]:
    """W1 between reference cells of each well pair, mean and SD of its shuffle null, each shape (pairs, features)."""
    n_features = z_ref.shape[1]
    distance = np.full((len(pairs), n_features), np.nan)
    noise = np.full((len(pairs), n_features), np.nan)
    noise_sd = np.full((len(pairs), n_features), np.nan)
    for k, (well_a, well_b) in enumerate(pairs):
        a, b = z_ref[ref_wells == well_a], z_ref[ref_wells == well_b]
        for j in range(n_features):
            distance[k, j] = w1(a[:, j], b[:, j])
            null = w1_shuffle_null(a[:, j], b[:, j], rng, n_shuffles)
            noise[k, j], noise_sd[k, j] = _mean_sd(null)
    return distance, noise, noise_sd


def distortion_table(
    distance: npt.NDArray,
    noise: npt.NDArray,
    well_distance: npt.NDArray,
    well_noise: npt.NDArray,
    features: list[str],
) -> pd.DataFrame:
    """Per feature: mean distance and noise over images, mean well distance and noise over pairs,
    `ratio_to_noise` and `fraction_of_well` = (distance - noise) / (well_distance - well_noise).
    """
    out = pd.DataFrame(
        {
            "feature": features,
            "distance": np.nanmean(distance, axis=0),
            "noise": np.nanmean(noise, axis=0),
            "well_distance": np.nanmean(well_distance, axis=0),
            "well_noise": np.nanmean(well_noise, axis=0),
        }
    )
    out["ratio_to_noise"] = out["distance"] / out["noise"]
    out["fraction_of_well"] = (out["distance"] - out["noise"]) / (
        out["well_distance"] - out["well_noise"]
    )
    return out


def fit_pca(z_ref: npt.NDArray, n_components: int, seed: int) -> PCA:
    """PCA fitted on reference robust z-scores, NaN treated as the median (0)."""
    return PCA(n_components, random_state=seed).fit(np.nan_to_num(z_ref))


def ot_distance(a: npt.NDArray, b: npt.NDArray) -> float:
    """Exact Wasserstein-1 distance between two point clouds (Euclidean cost, uniform weights)."""
    cost = ot.dist(a, b, metric="euclidean")
    return float(
        ot.emd2(np.full(len(a), 1 / len(a)), np.full(len(b), 1 / len(b)), cost)
    )


def ot_shuffle_null(
    a: npt.NDArray, b: npt.NDArray, rng: np.random.Generator, n_shuffles: int
) -> npt.NDArray:
    """Optimal transport distances after `n_shuffles` label shuffles of two clouds."""
    pool = np.vstack([a, b])
    cost = ot.dist(pool, pool, metric="euclidean")
    n = len(a)
    wa, wb = np.full(n, 1 / n), np.full(len(b), 1 / len(b))
    out = np.empty(n_shuffles)
    for k in range(n_shuffles):
        perm = rng.permutation(len(pool))
        out[k] = ot.emd2(wa, wb, cost[np.ix_(perm[:n], perm[n:])])
    return out


def _subsample(
    x: npt.NDArray, max_cells: int | None, rng: np.random.Generator
) -> npt.NDArray:
    if max_cells is None or len(x) <= max_cells:
        return x
    return x[rng.choice(len(x), max_cells, replace=False)]


def multivariate_per_image(
    e_ref: npt.NDArray,
    e_test: npt.NDArray,
    ref_images: npt.NDArray,
    test_images: npt.NDArray,
    image_ids: list[str],
    rng: np.random.Generator,
    n_shuffles: int,
    max_cells: int | None,
    return_null: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, npt.NDArray]:
    """Per image: OT distance in PCA space, mean shuffle distance and permutation p-value.

    Images without cells in either series are left out; `return_null` also returns every shuffle distance.
    """
    rows, nulls = [], []
    for image_id in image_ids:
        a = _subsample(e_ref[ref_images == image_id], max_cells, rng)
        b = _subsample(e_test[test_images == image_id], max_cells, rng)
        if len(a) == 0 or len(b) == 0:
            continue  # no cells in one series (e.g. image skipped by FlagImage)
        observed = ot_distance(a, b)
        null = ot_shuffle_null(a, b, rng, n_shuffles)
        nulls.append(null)
        rows.append(
            {
                "image_id": image_id,
                "distance": observed,
                "noise": null.mean(),
                "p_value": (1 + (null >= observed).sum()) / (1 + n_shuffles),
            }
        )
    table = pd.DataFrame(rows, columns=["image_id", "distance", "noise", "p_value"])
    if return_null:
        return table, np.array(nulls).reshape(len(nulls), n_shuffles)
    return table


def multivariate_yardstick(
    e_ref: npt.NDArray,
    ref_wells: npt.NDArray,
    pairs: list[tuple[str, str]],
    rng: np.random.Generator,
    n_shuffles: int,
    max_cells: int | None,
    return_null: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, npt.NDArray]:
    """Per well pair: OT distance between reference cells and mean shuffle distance.

    Pairs with an empty well are left out; `return_null` also returns every shuffle distance.
    """
    rows, nulls = [], []
    for well_a, well_b in pairs:
        a = _subsample(e_ref[ref_wells == well_a], max_cells, rng)
        b = _subsample(e_ref[ref_wells == well_b], max_cells, rng)
        if len(a) == 0 or len(b) == 0:
            continue
        null = ot_shuffle_null(a, b, rng, n_shuffles)
        nulls.append(null)
        rows.append(
            {
                "well_a": well_a,
                "well_b": well_b,
                "distance": ot_distance(a, b),
                "noise": null.mean(),
            }
        )
    table = pd.DataFrame(rows, columns=["well_a", "well_b", "distance", "noise"])
    if return_null:
        return table, np.array(nulls).reshape(len(nulls), n_shuffles)
    return table
