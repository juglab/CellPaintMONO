"""Analysis steps of a feature fidelity comparison.

`prepare` loads both runs once; each `run_*` function returns the tables of one analysis by name.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from . import distances as dist
from . import yardstick as ystick
from .agreement import family_table, spearman_per_feature
from .config import FidelityConfig
from .features import (
    RobustScaler,
    annotate_features,
    detect_channels,
    is_feature,
    select_features,
)
from .io import (
    IMAGE_ID,
    WELL_ID,
    CellProfilerRun,
    common_images,
    load_run,
    restrict_to_images,
)
from .matching import (
    LOCATION,
    match_objects,
    matched_mask,
    pair_through_parent,
    paired_values,
    segmentation_summary,
)
from .profiles import (
    distance_geometry,
    hit_rate,
    remove_global_offset,
    retrieval,
    standardise,
    well_profiles,
)
from .replicates import (
    GROUP,
    IMAGE_COMPARTMENT,
    REPLICATE_SET,
    choose_sets,
    group_scale,
    is_image_feature,
    set_distances,
    summarise,
    well_table,
)
from .spread import spread_ratios

logger = logging.getLogger(__name__)
UNIVARIATE_DISTORTION_FAMILIES = ("Intensity", "Granularity", "Radial distrib.")
TABLE_INDEX = "_tables.json"  # which tables were written with their index
# Random stream ids of the per-image steps (the yardstick has its own).
STREAM_IMAGES = 10
STREAM_MULTIVARIATE_IMAGES = 11
STREAM_WORKED_EXAMPLE = 12


@dataclass
class FidelityData:
    """Both runs, aligned to their shared images and prepared for every analysis.

    `reference_images` lists every reference image (the yardstick uses all of them);
    `distance_features` and `scalers` are chosen and fitted on the reference alone;
    `object_pairs` come from independent centroid matching and `paired_objects` from
    the matched primary objects.
    """

    config: FidelityConfig
    reference: CellProfilerRun
    test: CellProfilerRun
    image_ids: list[str]
    reference_images: list[str]
    channels: list[str]
    features: dict[str, list[str]]
    distance_features: dict[str, list[str]]
    scalers: dict[str, RobustScaler]
    object_pairs: dict[str, pd.DataFrame]
    paired_objects: dict[str, pd.DataFrame]

    def z(self, compartment: str, series: str) -> npt.NDArray:
        """Robust z-scores of the distance features of one compartment; `series` is "ref" or "test"."""
        run = self.reference if series == "ref" else self.test
        return self.scalers[compartment].transform(run.objects[compartment])

    def annotations(self, compartment: str, distance: bool = False) -> pd.DataFrame:
        """Family and channel of each feature (distance features if `distance`), with a `compartment` column."""
        feats = (self.distance_features if distance else self.features)[compartment]
        out = annotate_features(feats, self.channels)
        out.insert(0, "compartment", compartment)
        return out


def prepare(config: FidelityConfig) -> FidelityData:
    """Load both runs, select features and match objects."""
    load = {
        "compartments": config.compartments,
        "image_keys": config.image_keys,
        "well_keys": config.well_keys,
    }
    reference = load_run(config.reference_dir, **load)
    test = load_run(config.test_dir, **load)
    reference_images = list(reference.image[IMAGE_ID])
    image_ids = common_images(reference, test)
    reference = restrict_to_images(reference, image_ids)
    test = restrict_to_images(test, image_ids)

    primary = config.primary_compartment
    channels = config.channels or detect_channels(
        reference.objects[primary], config.exclude_images
    )
    features = {
        comp: select_features(
            reference.objects[comp], test.objects[comp], config.exclude_images
        )
        for comp in config.compartments
    }
    # From the reference alone, so the shared yardstick is the same for every test run.
    distance_features, scalers = ystick.reference_features(reference, config)
    for comp, feats in distance_features.items():
        tst = test.objects[comp]
        missing = [f for f in feats if f not in tst or tst[f].dtype.kind not in "fi"]
        if missing:
            raise ValueError(
                f"{comp}: {len(missing)} reference features missing from the test "
                f"run, e.g. {missing[:5]}"
            )

    object_pairs = {
        comp: match_objects(
            reference.objects[comp],
            test.objects[comp],
            config.max_match_distance[comp],
            image_ids,
        )
        for comp in config.compartments
        # Non-primary compartments are matched independently only if they have centroids.
        if comp == primary
        or all(
            c in t
            for t in (reference.objects[comp], test.objects[comp])
            for c in LOCATION
        )
    }
    paired_objects = {}
    for comp in config.compartments:
        if comp == primary:
            paired_objects[comp] = object_pairs[primary]
        else:
            paired_objects[comp] = pair_through_parent(
                object_pairs[primary],
                reference.objects[comp],
                test.objects[comp],
                f"Parent_{primary}",
            )
    return FidelityData(
        config=config,
        reference=reference,
        test=test,
        image_ids=image_ids,
        reference_images=reference_images,
        channels=channels,
        features=features,
        distance_features=distance_features,
        scalers=scalers,
        object_pairs=object_pairs,
        paired_objects=paired_objects,
    )


def run_segmentation(data: FidelityData) -> dict[str, pd.DataFrame]:
    """Tables `segmentation_per_image`, `object_pairs` and `primary_object_sizes`."""
    primary = data.config.primary_compartment
    pairs = data.object_pairs[primary]
    per_image = segmentation_summary(data.reference, data.test, pairs, primary)
    object_pairs = pd.concat(
        [p.assign(compartment=c) for c, p in data.object_pairs.items()],
        ignore_index=True,
    )
    sizes = []
    for side, run in (("ref", data.reference), ("test", data.test)):
        table = run.objects[primary]
        matched = matched_mask(table, pairs, side)
        sizes.append(
            pd.DataFrame(
                {
                    "series": side,
                    IMAGE_ID: table[IMAGE_ID],
                    "area": table["AreaShape_Area"],
                    "matched": matched,
                }
            )
        )
    return {
        "segmentation_per_image": per_image,
        "object_pairs": object_pairs,
        "primary_object_sizes": pd.concat(sizes, ignore_index=True),
    }


def _paired(data: FidelityData, comp: str, features: list[str]):
    return paired_values(
        data.reference.objects[comp],
        data.test.objects[comp],
        data.paired_objects[comp],
        features,
    )


def _split_feature(entry: str) -> tuple[str, str]:
    comp, feature = entry.split(":", 1)
    return comp, feature


def run_agreement(data: FidelityData) -> dict[str, pd.DataFrame]:
    """Tables `agreement_per_feature`, `agreement_family` and `agreement_examples` (Spearman rho over matched objects)."""
    tables = []
    for comp in data.config.compartments:
        ref, tst = _paired(data, comp, data.features[comp])
        ann = data.annotations(comp)
        ann["rho"] = spearman_per_feature(ref, tst)
        ann["n_pairs"] = len(ref)
        tables.append(ann)
    per_feature = pd.concat(tables, ignore_index=True)

    examples = []
    for entry in data.config.example_features:
        comp, feature = _split_feature(entry)
        if comp not in data.features or feature not in data.features[comp]:
            continue
        ref, tst = _paired(data, comp, [feature])
        examples.append(
            pd.DataFrame(
                {
                    "compartment": comp,
                    "feature": feature,
                    "ref": ref[:, 0],
                    "test": tst[:, 0],
                }
            )
        )
    return {
        "agreement_per_feature": per_feature,
        "agreement_family": family_table(per_feature, "rho", data.config.compartments),
        "agreement_examples": pd.concat(examples, ignore_index=True)
        if examples
        else pd.DataFrame(columns=["compartment", "feature", "ref", "test"]),
    }


def yardstick_for(data: FidelityData) -> ystick.Yardstick:
    """The saved yardstick of the reference run, computing missing parts; raises if the test run lacks reference images."""
    if data.image_ids != data.reference_images:
        missing = sorted(set(data.reference_images) - set(data.image_ids))
        raise ValueError(
            f"{len(missing)} reference images are missing from the test run "
            f"(e.g. {missing[:3]}); the shared yardstick needs every one"
        )
    ref = ystick.ReferenceData(
        run=data.reference,
        image_ids=data.reference_images,
        distance_features=data.distance_features,
        scalers=data.scalers,
    )
    return ystick.load(data.config, ref)


def run_distances(data: FidelityData) -> dict[str, pd.DataFrame]:
    """Calibrated per-feature and multivariate distance tables; detailed numbers go to `raw/distances.npz`."""
    cfg = data.config
    yard = yardstick_for(data)
    pairs = yard.pairs
    rng = np.random.default_rng([cfg.seed, STREAM_IMAGES])
    rng_mv = np.random.default_rng([cfg.seed, STREAM_MULTIVARIATE_IMAGES])
    rng_example = np.random.default_rng([cfg.seed, STREAM_WORKED_EXAMPLE])

    per_feature, mv_images, mv_pairs, examples, example_null = [], [], [], [], []
    raw: dict[str, npt.NDArray] = {}
    for comp in cfg.compartments:
        z_ref, z_test = data.z(comp, "ref"), data.z(comp, "test")
        ref_obj, test_obj = data.reference.objects[comp], data.test.objects[comp]
        ref_images = ref_obj[IMAGE_ID].to_numpy()
        test_images = test_obj[IMAGE_ID].to_numpy()

        distance, noise, noise_sd = dist.per_image_distances(
            z_ref, z_test, ref_images, test_images, data.image_ids, rng, cfg.n_shuffles
        )
        table = dist.distortion_table(
            distance,
            noise,
            yard.distance[comp],
            yard.noise[comp],
            data.distance_features[comp],
        )
        per_feature.append(data.annotations(comp, distance=True).merge(table))

        for entry in cfg.worked_example_features:
            ex_comp, feature = _split_feature(entry)
            if ex_comp != comp or feature not in data.distance_features[comp]:
                continue
            ex, null = _worked_example(
                data, comp, feature, z_ref, z_test, table, pairs, rng_example
            )
            examples.append(ex)
            example_null.append(null)

        pca = yard.pca[comp]
        e_ref = pca.transform(np.nan_to_num(z_ref))
        e_test = pca.transform(np.nan_to_num(z_test))
        images, images_null = dist.multivariate_per_image(
            e_ref,
            e_test,
            ref_images,
            test_images,
            data.image_ids,
            rng_mv,
            cfg.n_shuffles_multivariate,
            cfg.max_cells_multivariate,
            return_null=True,
        )
        images.insert(0, "compartment", comp)
        images["explained_variance"] = pca.explained_variance_ratio_.sum()
        mv_images.append(images)
        mv_pairs.append(yard.multivariate[comp].assign(compartment=comp))
        raw |= {
            f"{comp}/features": np.array(data.distance_features[comp]),
            f"{comp}/distance": distance,
            f"{comp}/noise": noise,
            f"{comp}/noise_sd": noise_sd,
            f"{comp}/mv_image_ids": images["image_id"].to_numpy().astype(str),
            f"{comp}/mv_null": images_null,
        }

    raw["image_ids"] = np.array(data.image_ids)
    raw["yardstick_dir"] = np.array(str(yard.folder.resolve()))
    save_raw(raw, cfg.raw_dir / "distances.npz")

    per_feature_df = pd.concat(per_feature, ignore_index=True)
    mv_images_df = pd.concat(mv_images, ignore_index=True)
    mv_pairs_df = pd.concat(mv_pairs, ignore_index=True)
    mv_pairs_df = mv_pairs_df[
        ["compartment", *[c for c in mv_pairs_df if c != "compartment"]]
    ]
    return {
        "distortion_per_feature": per_feature_df,
        "distortion_noise_family": family_table(
            per_feature_df, "ratio_to_noise", cfg.compartments
        ),
        "distortion_well_channel": distortion_by_channel(
            per_feature_df, cfg.compartments, data.channels
        ),
        "multivariate_per_image": mv_images_df,
        "multivariate_well_pairs": mv_pairs_df,
        "multivariate_summary": multivariate_summary(
            mv_images_df, mv_pairs_df, cfg.compartments
        ),
        "worked_example": pd.DataFrame(examples),
        "worked_example_null": pd.concat(example_null, ignore_index=True)
        if example_null
        else pd.DataFrame(columns=["compartment", "feature", "kind", "value"]),
    }


def save_raw(arrays: dict[str, npt.NDArray], path: Path) -> None:
    """Write arrays to a compressed `.npz` atomically (keys `<compartment>/<name>`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def _worked_example(
    data: FidelityData,
    comp: str,
    feature: str,
    z_ref: npt.NDArray,
    z_test: npt.NDArray,
    table: pd.DataFrame,
    pairs: list[tuple[str, str]],
    rng: np.random.Generator,
    n_null: int = 200,
) -> tuple[dict, pd.DataFrame]:
    cfg = data.config
    image_id = cfg.worked_example_image or data.image_ids[0]
    j = data.distance_features[comp].index(feature)
    ref_obj, test_obj = data.reference.objects[comp], data.test.objects[comp]
    a = z_ref[ref_obj[IMAGE_ID].to_numpy() == image_id, j]
    b = z_test[test_obj[IMAGE_ID].to_numpy() == image_id, j]
    observed = dist.w1(a, b)
    null = dist.w1_shuffle_null(a, b, rng, n_null)
    well = ref_obj.loc[ref_obj[IMAGE_ID] == image_id, WELL_ID].iloc[0]
    ref_wells = ref_obj[WELL_ID].to_numpy()
    others = sorted({w for p in pairs if well in p for w in p} - {well})
    other = [
        dist.w1(z_ref[ref_wells == well, j], z_ref[ref_wells == w, j]) for w in others
    ]
    row = table.set_index("feature").loc[feature]
    summary = {
        "compartment": comp,
        "feature": feature,
        IMAGE_ID: image_id,
        "distance": observed,
        "noise": null.mean(),
        "ratio_to_noise": observed / null.mean(),
        "fraction_of_well": (observed - null.mean())
        / (row["well_distance"] - row["well_noise"]),
    }
    long = pd.concat(
        [
            pd.DataFrame({"kind": "null", "value": null}),
            pd.DataFrame({"kind": "other_well", "value": other}),
        ],
        ignore_index=True,
    ).assign(compartment=comp, feature=feature)
    return summary, long


def distortion_by_channel(
    per_feature: pd.DataFrame, compartments: list[str], channels: list[str]
) -> pd.DataFrame:
    """Median fraction of a well difference per channel (rows) and compartment, univariate families only."""
    sub = per_feature[per_feature["family"].isin(UNIVARIATE_DISTORTION_FAMILIES)]
    return family_table(
        sub.dropna(subset=["channel"]),
        "fraction_of_well",
        compartments,
        column="channel",
        order=channels,
    )


def multivariate_summary(
    per_image: pd.DataFrame, well_pairs: pd.DataFrame, compartments: list[str]
) -> pd.DataFrame:
    """Per compartment: mean multivariate distance, noise, excess over noise, well excess and significant images."""
    img = per_image.assign(excess=per_image["distance"] - per_image["noise"])
    wp = well_pairs.assign(excess=well_pairs["distance"] - well_pairs["noise"])
    out = pd.DataFrame(
        {
            "distance": img.groupby("compartment")["distance"].mean(),
            "noise": img.groupby("compartment")["noise"].mean(),
            "excess": img.groupby("compartment")["excess"].mean(),
            "well_excess": wp.groupby("compartment")["excess"].mean(),
            "n_significant": img.assign(sig=img["p_value"] < 0.05)
            .groupby("compartment")["sig"]
            .sum(),
            "n_images": img.groupby("compartment").size(),
            "explained_variance": img.groupby("compartment")[
                "explained_variance"
            ].first(),
        }
    ).reindex(compartments)
    out["ratio_to_noise"] = out["distance"] / out["noise"]
    out["fraction_of_well"] = out["excess"] / out["well_excess"]
    return out


def run_profiles(data: FidelityData) -> dict[str, pd.DataFrame]:
    """Tables of well-profile retrieval before and after offset removal.

    Profiles are per-well medians of robust z, standardised with the reference mean and SD.
    """
    ref_parts, test_parts = [], []
    for comp in data.config.compartments:
        feats = data.distance_features[comp]
        ref_wells = data.reference.objects[comp][WELL_ID].to_numpy()
        test_wells = data.test.objects[comp][WELL_ID].to_numpy()
        ref_parts.append(well_profiles(data.z(comp, "ref"), ref_wells, feats, comp))
        test_parts.append(well_profiles(data.z(comp, "test"), test_wells, feats, comp))
    ref = pd.concat(ref_parts, axis=1)
    test = pd.concat(test_parts, axis=1)
    # Wells without cells in either series (e.g. all cells killed) have no profile.
    order = [
        w
        for w in dict.fromkeys(data.reference.image[WELL_ID])
        if w in ref.index and w in test.index
    ]
    ref = ref.loc[order]
    ref, test = standardise(ref, test)
    corr = retrieval(ref, test)
    corr_offset = retrieval(ref, remove_global_offset(ref, test))
    distances, rho = distance_geometry(ref, test)
    summary = pd.DataFrame(
        {
            "n_wells": [len(ref)],
            "n_features": [ref.shape[1]],
            "hit_rate": [hit_rate(corr)],
            "hit_rate_offset_removed": [hit_rate(corr_offset)],
            "distance_spearman": [rho],
        }
    )
    return {
        "profile_correlation": corr,
        "profile_correlation_offset_removed": corr_offset,
        "profile_distances": distances,
        "profile_summary": summary,
    }


def run_spread(data: FidelityData) -> dict[str, pd.DataFrame]:
    """Tables `spread_ratios` (per compartment and channel) and `spread_values` (mean intensities, long format)."""
    ratios, values = [], []
    for comp in data.config.compartments:
        feats = [
            f
            for ch in data.channels
            for f in (f"Intensity_MeanIntensity_{ch}", f"Intensity_StdIntensity_{ch}")
            if f in data.features[comp]
        ]
        ref, tst = _paired(data, comp, feats)
        ref_df, test_df = (
            pd.DataFrame(ref, columns=feats),
            pd.DataFrame(tst, columns=feats),
        )
        chans = [ch for ch in data.channels if f"Intensity_StdIntensity_{ch}" in feats]
        ratios.append(spread_ratios(ref_df, test_df, chans).assign(compartment=comp))
        if comp == data.config.spread_compartment:
            for ch in chans:
                col = f"Intensity_MeanIntensity_{ch}"
                for series, df in (("ref", ref_df), ("test", test_df)):
                    values.append(
                        pd.DataFrame(
                            {"channel": ch, "series": series, "value": df[col]}
                        )
                    )
    return {
        "spread_ratios": pd.concat(ratios, ignore_index=True),
        "spread_values": pd.concat(values, ignore_index=True),
    }


def replicate_wells(data: FidelityData) -> pd.DataFrame | None:
    """Group, replicate set and control flag of each well; None without replicate metadata."""
    cfg = data.config
    image = data.reference.image
    if cfg.replicate_metadata is None and cfg.replicate_column not in image:
        return None
    group = cfg.replicate_group_column
    if cfg.replicate_metadata is None and group is not None:
        group = [
            c for c in ([group] if isinstance(group, str) else group) if c in image
        ]
        group = group or None
    return well_table(
        image,
        cfg.well_keys,
        cfg.replicate_column,
        group,
        cfg.replicate_control_column,
        cfg.replicate_metadata,
        cfg.replicate_metadata_keys,
    )


def replicate_values(data: FidelityData, entry: str) -> dict[str, pd.DataFrame] | None:
    """Per-well values of `Compartment:Feature` (or `Image:Feature`) in both runs; None if not a numeric measurement."""
    comp, feature = _split_feature(entry)
    tables = {}
    for series, run in (("ref", data.reference), ("test", data.test)):
        table = run.image if comp == IMAGE_COMPARTMENT else run.objects.get(comp)
        if (
            table is None
            or feature not in table
            or table[feature].dtype.kind not in "fi"
        ):
            return None
        tables[series] = pd.DataFrame(
            {
                WELL_ID: table[WELL_ID].to_numpy(),
                "value": table[feature].to_numpy(float),
            }
        )
    if not is_feature(feature, data.config.exclude_images):
        return None
    if comp == IMAGE_COMPARTMENT and not is_image_feature(feature):
        return None
    return tables


def run_replicates(data: FidelityData) -> dict[str, pd.DataFrame]:
    """Tables `replicate_sets`, `replicate_distances` and `replicate_summary`; empty without replicate metadata."""
    cfg = data.config
    wells = replicate_wells(data)
    if wells is None:
        logger.warning(
            "No replicate metadata (%r not in Image.csv, no replicate_metadata);"
            " skipping the replicate step",
            cfg.replicate_column,
        )
        return {}
    rng = np.random.default_rng(cfg.seed)
    sets = choose_sets(
        wells, cfg.replicate_sets, cfg.max_replicate_sets, cfg.min_replicates, rng
    )
    if sets.empty:
        logger.warning("No replicate set with %d or more wells", cfg.min_replicates)
        return {}
    group_of = dict(zip(wells[WELL_ID], wells[GROUP], strict=True))
    rows = []
    for entry in cfg.replicate_features:
        values = replicate_values(data, entry)
        if values is None:
            logger.warning(
                "Replicate feature %s is not a numeric measurement in both runs; skipped",
                entry,
            )
            continue
        comp, feature = _split_feature(entry)
        for (group, set_name), set_rows in sets.groupby([GROUP, REPLICATE_SET]):
            reps = set_rows["wells"].iloc[0].split(";")
            rest = [w for w, g in group_of.items() if g == group and w not in reps]
            in_group = values["ref"][WELL_ID].map(group_of).eq(group).to_numpy()
            scale = group_scale(values["ref"]["value"].to_numpy()[in_group])
            for series, table in values.items():
                d = set_distances(
                    table["value"].to_numpy(),
                    table[WELL_ID].to_numpy(),
                    reps,
                    rest,
                    scale,
                )
                rows.append(
                    d.assign(
                        **{
                            GROUP: group,
                            REPLICATE_SET: set_name,
                            "compartment": comp,
                            "feature": feature,
                            "series": series,
                        }
                    )
                )
    if not rows:
        return {"replicate_sets": sets}
    distances = pd.concat(rows, ignore_index=True)
    front = [GROUP, REPLICATE_SET, "compartment", "feature", "series"]
    distances = distances[front + [c for c in distances if c not in front]]
    return {
        "replicate_sets": sets,
        "replicate_distances": distances,
        "replicate_summary": summarise(distances),
    }


def write_tables(tables: dict[str, pd.DataFrame], folder: str | Path) -> None:
    """Write tables as `<name>.csv` and record in the index whether each kept its index."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / TABLE_INDEX
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name, table in tables.items():
        keep_index = not isinstance(table.index, pd.RangeIndex)
        table.to_csv(folder / f"{name}.csv", index=keep_index)
        manifest[name] = keep_index
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def read_tables(folder: str | Path) -> dict[str, pd.DataFrame]:
    """Read the tables written by `write_tables`, with their index restored."""
    folder = Path(folder)
    manifest_path = folder / TABLE_INDEX
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No {TABLE_INDEX} in {folder}: tables from an older version; run the "
            "analysis steps again"
        )
    manifest = json.loads(manifest_path.read_text())
    # worked_example_null holds the text "null", which pandas would read as missing.
    return {
        name: pd.read_csv(
            folder / f"{name}.csv",
            index_col=0 if indexed else None,
            keep_default_na=False,
            na_values=[""],
            float_precision="round_trip",
        )
        for name, indexed in manifest.items()
        if (folder / f"{name}.csv").exists()
    }


def worked_example_values(
    data: FidelityData, worked: pd.DataFrame
) -> dict[str, tuple[npt.NDArray, npt.NDArray]]:
    """Feature name to (reference, test) robust z of the worked example image."""
    out = {}
    for row in worked.itertuples():
        j = data.distance_features[row.compartment].index(row.feature)
        z = {}
        for series, run in (("ref", data.reference), ("test", data.test)):
            mask = run.objects[row.compartment][IMAGE_ID].to_numpy() == row.image_id
            z[series] = data.z(row.compartment, series)[mask, j]
        out[row.feature] = (z["ref"], z["test"])
    return out
