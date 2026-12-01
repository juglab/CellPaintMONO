"""Well-to-well yardstick, computed once from the reference run and saved.

The yardstick is the distance between the reference cells of two different
wells (minus its own shuffle null): the size of a typical well difference. It
uses only the reference run, so every test run compared with the same reference
shares it. It is computed once, in parts that can run in parallel, and saved to
`yardstick_dir`:

- `part_<k>.npz`: the yardstick of every `n_parts`-th well pair, starting at
  pair k (k = 1 ... n_parts), for every compartment.
- `pairs.tsv`: all well pairs, in order.
- `DONE`: written once every part is there.

Each part records the settings and data it was computed from; loading checks
that they match the run that uses it and refuses a stale yardstick.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.decomposition import PCA

from . import distances as dist
from .config import FidelityConfig
from .features import RobustScaler, filter_for_distances, select_features
from .io import IMAGE_ID, WELL_ID, CellProfilerRun, load_run

logger = logging.getLogger(__name__)

# Seeds of the random streams: each random step has its own, so one step's draws
# never depend on how many random numbers another step used.
STREAM_PAIRS = 1
STREAM_SHUFFLES = 2
STREAM_MULTIVARIATE = 3
SETTINGS = (
    "compartments",
    "image_keys",
    "well_keys",
    "exclude_images",
    "clip",
    "max_missing",
    "n_shuffles",
    "n_shuffles_multivariate",
    "n_components",
    "max_cells_multivariate",
    "well_pairs",
    "max_well_pairs",
    "seed",
    "yardstick_parts",
)


@dataclass
class ReferenceData:
    """The reference run with the features and scaling of the distance analyses.

    Attributes
    ----------
    run : CellProfilerRun
        Reference run (all its images).
    image_ids : list of str
        Its images, in order.
    distance_features : dict of str to list of str
        Per compartment: features with non-zero reference MAD and few missing
        values.
    scalers : dict of str to RobustScaler
        Per compartment: robust scaling fitted on the reference.
    """

    run: CellProfilerRun
    image_ids: list[str]
    distance_features: dict[str, list[str]]
    scalers: dict[str, RobustScaler]


def reference_features(
    reference: CellProfilerRun, config: FidelityConfig
) -> tuple[dict[str, list[str]], dict[str, RobustScaler]]:
    """Distance features and robust scalers, from the reference run alone.

    Parameters
    ----------
    reference : CellProfilerRun
        Reference run.
    config : FidelityConfig
        The configuration.

    Returns
    -------
    tuple of dict
        Per compartment: distance features and fitted scaler.
    """
    features, scalers = {}, {}
    for comp in config.compartments:
        ref = reference.objects[comp]
        candidates = select_features(ref, ref, config.exclude_images)
        features[comp] = filter_for_distances(ref, candidates, config.max_missing)
        scalers[comp] = RobustScaler.fit(ref, features[comp], config.clip)
    return features, scalers


def load_reference(config: FidelityConfig) -> ReferenceData:
    """Load the reference run and prepare it for the yardstick.

    Parameters
    ----------
    config : FidelityConfig
        The configuration.

    Returns
    -------
    ReferenceData
        The prepared reference.
    """
    run = load_run(
        config.reference_dir,
        compartments=config.compartments,
        image_keys=config.image_keys,
        well_keys=config.well_keys,
    )
    features, scalers = reference_features(run, config)
    return ReferenceData(run, list(run.image[IMAGE_ID]), features, scalers)


def yardstick_dir(config: FidelityConfig) -> Path:
    """Folder of the yardstick: `yardstick_dir`, or `<output_dir>/yardstick`."""
    if config.yardstick_dir is not None:
        return Path(config.yardstick_dir)
    return config.output_dir / "yardstick"


def all_pairs(run: CellProfilerRun, config: FidelityConfig) -> list[tuple[str, str]]:
    """The well pairs of the yardstick (the same list for every part).

    Parameters
    ----------
    run : CellProfilerRun
        Reference run.
    config : FidelityConfig
        The configuration.

    Returns
    -------
    list of tuple of str
        Well id pairs.
    """
    wells = run.image.drop_duplicates(WELL_ID)
    table = pd.DataFrame(
        {"well_id": wells[WELL_ID], "plate": wells[config.well_keys[0]]}
    )
    rng = np.random.default_rng([config.seed, STREAM_PAIRS])
    return dist.well_pairs(table, config.well_pairs, config.max_well_pairs, rng)


def _digest(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def provenance(
    config: FidelityConfig, ref: ReferenceData, pairs: list[tuple[str, str]]
) -> dict:
    """What a yardstick was computed from: settings, images, features, pairs.

    Parameters
    ----------
    config : FidelityConfig
        The configuration.
    ref : ReferenceData
        The prepared reference.
    pairs : list of tuple of str
        All well pairs.

    Returns
    -------
    dict
        JSON-serialisable description; two yardsticks are interchangeable if
        their descriptions are equal.
    """
    return {
        "reference_dir": str(Path(config.reference_dir).resolve()),
        "settings": {k: getattr(config, k) for k in SETTINGS},
        "images": _digest(ref.image_ids),
        "n_images": len(ref.image_ids),
        "features": {c: _digest(f) for c, f in ref.distance_features.items()},
        "pairs": _digest([f"{a}\t{b}" for a, b in pairs]),
        "n_pairs": len(pairs),
    }


@dataclass
class Projection:
    """A fitted PCA, as saved with the yardstick (no whitening).

    Attributes
    ----------
    mean_ : numpy.ndarray
        Mean of the reference z-scores.
    components_ : numpy.ndarray
        Principal axes, shape (components, features).
    explained_variance_ratio_ : numpy.ndarray
        Variance fraction of each component.
    """

    mean_: npt.NDArray
    components_: npt.NDArray
    explained_variance_ratio_: npt.NDArray

    def transform(self, z: npt.NDArray) -> npt.NDArray:
        """Project z-scores (NaN already replaced) onto the components."""
        return (z - self.mean_) @ self.components_.T


def fit_pca(z_ref: npt.NDArray, config: FidelityConfig) -> Projection:
    """PCA of the multivariate distances, fitted on all reference cells."""
    pca: PCA = dist.fit_pca(z_ref, config.n_components, config.seed)
    return Projection(pca.mean_, pca.components_, pca.explained_variance_ratio_)


def _part_path(folder: Path, part: int) -> Path:
    return folder / f"part_{part:03d}.npz"


def _write_atomic(path: Path, write) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    write(tmp)
    os.replace(tmp, path)


def _savez(path: Path, arrays: dict[str, npt.NDArray]) -> None:
    # A file handle, so numpy does not append ".npz" to the temporary name.
    with open(path, "wb") as handle:
        np.savez_compressed(handle, **arrays)


def compute_part(config: FidelityConfig, ref: ReferenceData, part: int) -> Path:
    """Compute and save one part of the yardstick (skipped if already saved).

    Part k holds every `yardstick_parts`-th well pair starting at pair k. A
    file lock keeps two jobs from computing the same part at once.

    Parameters
    ----------
    config : FidelityConfig
        The configuration.
    ref : ReferenceData
        The prepared reference.
    part : int
        Part number, 1 ... `yardstick_parts`.

    Returns
    -------
    pathlib.Path
        The saved part.
    """
    n_parts = config.yardstick_parts
    if not 1 <= part <= n_parts:
        raise ValueError(f"part {part} is not in 1 ... {n_parts}")
    folder = yardstick_dir(config)
    folder.mkdir(parents=True, exist_ok=True)
    path = _part_path(folder, part)
    pairs = all_pairs(ref.run, config)
    meta = provenance(config, ref, pairs)
    with open(folder / f".part_{part:03d}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            check_meta(_read_meta(path), meta, path)
            logger.info("Yardstick part %d already done: %s", part, path)
            return path
        _write_atomic(
            folder / "pairs.tsv",
            lambda p: pd.DataFrame(pairs, columns=["well_a", "well_b"]).to_csv(
                p, sep="\t", index=False
            ),
        )
        index = np.arange(part - 1, len(pairs), n_parts)
        mine = [pairs[i] for i in index]
        logger.info(
            "Yardstick part %d of %d: %d of %d well pairs",
            part,
            n_parts,
            len(mine),
            len(pairs),
        )
        arrays: dict[str, npt.NDArray] = {"pair_index": index}
        rng = np.random.default_rng([config.seed, STREAM_SHUFFLES, part])
        rng_mv = np.random.default_rng([config.seed, STREAM_MULTIVARIATE, part])
        for comp in config.compartments:
            z_ref = ref.scalers[comp].transform(ref.run.objects[comp])
            wells = ref.run.objects[comp][WELL_ID].to_numpy()
            d, noise, noise_sd = dist.well_yardstick(
                z_ref, wells, mine, rng, config.n_shuffles
            )
            pca = fit_pca(z_ref, config)
            e_ref = pca.transform(np.nan_to_num(z_ref))
            mv, mv_null = dist.multivariate_yardstick(
                e_ref,
                wells,
                mine,
                rng_mv,
                config.n_shuffles_multivariate,
                config.max_cells_multivariate,
                return_null=True,
            )
            row = {p: i for i, p in zip(index, mine, strict=True)}
            arrays |= {
                f"{comp}/distance": d,
                f"{comp}/noise": noise,
                f"{comp}/noise_sd": noise_sd,
                f"{comp}/pca_mean": pca.mean_,
                f"{comp}/pca_components": pca.components_,
                f"{comp}/pca_explained_variance_ratio": pca.explained_variance_ratio_,
                f"{comp}/mv_pair_index": np.array(
                    [
                        row[(a, b)]
                        for a, b in zip(mv["well_a"], mv["well_b"], strict=True)
                    ],
                    dtype=int,
                ),
                f"{comp}/mv_distance": mv["distance"].to_numpy(dtype=float),
                f"{comp}/mv_noise": mv["noise"].to_numpy(dtype=float),
                f"{comp}/mv_null": mv_null,
            }
        arrays["meta"] = np.array(json.dumps(meta))
        _write_atomic(path, lambda p: _savez(p, arrays))
        if all(_part_path(folder, k).exists() for k in range(1, n_parts + 1)):
            (folder / "DONE").write_text(json.dumps(meta, indent=1) + "\n")
    return path


def _read_meta(path: Path) -> dict:
    with np.load(path) as f:
        return json.loads(str(f["meta"]))


def check_meta(found: dict, expected: dict, path: Path) -> None:
    """Refuse a yardstick computed from other settings or data.

    Raises
    ------
    ValueError
        If the two descriptions differ.
    """
    if found != expected:
        keys = sorted(
            k for k in set(found) | set(expected) if found.get(k) != expected.get(k)
        )
        raise ValueError(
            f"Yardstick {path} was computed from other settings or data "
            f"(differs in {keys}); delete {path.parent} to compute it again"
        )


@dataclass
class Yardstick:
    """A complete yardstick for every compartment.

    Attributes
    ----------
    pairs : list of tuple of str
        All well pairs, in order.
    distance, noise, noise_sd : dict of str to numpy.ndarray
        Per compartment, shape (pairs, features): W1 between the two wells,
        mean and standard deviation of its shuffle null.
    pca : dict of str to Projection
        Per compartment: the PCA of the multivariate distances.
    multivariate : dict of str to pandas.DataFrame
        Per compartment: `well_a`, `well_b`, `distance`, `noise` per pair.
    multivariate_null : dict of str to numpy.ndarray
        Per compartment: every shuffle distance, one row per multivariate pair.
    folder : pathlib.Path
        Where it is saved.
    """

    pairs: list[tuple[str, str]]
    distance: dict[str, npt.NDArray]
    noise: dict[str, npt.NDArray]
    noise_sd: dict[str, npt.NDArray]
    pca: dict[str, Projection]
    multivariate: dict[str, pd.DataFrame]
    multivariate_null: dict[str, npt.NDArray]
    folder: Path


def load(config: FidelityConfig, ref: ReferenceData) -> Yardstick:
    """Load a yardstick, computing the parts that are missing.

    Parts normally come from their own jobs (`scripts/fidelity/yardstick.py`);
    missing ones are computed here, one after the other.

    Parameters
    ----------
    config : FidelityConfig
        The configuration.
    ref : ReferenceData
        The prepared reference.

    Returns
    -------
    Yardstick
        The yardstick.

    Raises
    ------
    ValueError
        If a part was computed from other settings or data.
    """
    folder = yardstick_dir(config)
    pairs = all_pairs(ref.run, config)
    meta = provenance(config, ref, pairs)
    n_parts = config.yardstick_parts
    for part in range(1, n_parts + 1):
        if not _part_path(folder, part).exists():
            compute_part(config, ref, part)
    n = len(pairs)
    out: dict[str, dict] = {
        k: {} for k in ("distance", "noise", "noise_sd", "pca", "multivariate", "null")
    }
    mv_parts: dict[str, list] = {c: [] for c in config.compartments}
    for part in range(1, n_parts + 1):
        path = _part_path(folder, part)
        with np.load(path) as f:
            check_meta(json.loads(str(f["meta"])), meta, path)
            index = f["pair_index"]
            for comp in config.compartments:
                for key in ("distance", "noise", "noise_sd"):
                    values = f[f"{comp}/{key}"]
                    if comp not in out[key]:
                        out[key][comp] = np.full((n, values.shape[1]), np.nan)
                    out[key][comp][index] = values
                if comp not in out["pca"]:
                    out["pca"][comp] = Projection(
                        f[f"{comp}/pca_mean"],
                        f[f"{comp}/pca_components"],
                        f[f"{comp}/pca_explained_variance_ratio"],
                    )
                mv_parts[comp].append(
                    (
                        f[f"{comp}/mv_pair_index"],
                        f[f"{comp}/mv_distance"],
                        f[f"{comp}/mv_noise"],
                        f[f"{comp}/mv_null"],
                    )
                )
    for comp, parts in mv_parts.items():
        index = np.concatenate([p[0] for p in parts]).astype(int)
        order = np.argsort(index)
        index = index[order]
        out["multivariate"][comp] = pd.DataFrame(
            {
                "well_a": [pairs[i][0] for i in index],
                "well_b": [pairs[i][1] for i in index],
                "distance": np.concatenate([p[1] for p in parts])[order],
                "noise": np.concatenate([p[2] for p in parts])[order],
            }
        )
        width = config.n_shuffles_multivariate
        null = np.concatenate([p[3].reshape(len(p[0]), width) for p in parts])
        out["null"][comp] = null[order]
    if not (folder / "DONE").exists():
        (folder / "DONE").write_text(json.dumps(meta, indent=1) + "\n")
    return Yardstick(
        pairs=pairs,
        distance=out["distance"],
        noise=out["noise"],
        noise_sd=out["noise_sd"],
        pca=out["pca"],
        multivariate=out["multivariate"],
        multivariate_null=out["null"],
        folder=folder,
    )
