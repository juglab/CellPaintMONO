import numpy as np
import pandas as pd
import pytest

from cellpaintmono.fidelity import distances as dist
from cellpaintmono.fidelity.features import (
    RobustScaler,
    annotate_features,
    detect_channels,
    feature_family,
    filter_for_distances,
    is_feature,
)
from cellpaintmono.fidelity.matching import match_objects, pair_through_parent
from cellpaintmono.fidelity.profiles import (
    distance_geometry,
    hit_rate,
    remove_global_offset,
    retrieval,
    standardise,
)

CHANNELS = ["DNA", "ER", "RNA", "AGP", "Mito"]


def objects(image_id, xy):
    xy = np.asarray(xy, dtype=float)
    return pd.DataFrame(
        {
            "image_id": image_id,
            "ObjectNumber": np.arange(1, len(xy) + 1),
            "Location_Center_X": xy[:, 0],
            "Location_Center_Y": xy[:, 1],
        }
    )


def test_is_feature_drops_bookkeeping():
    assert is_feature("Intensity_MeanIntensity_DNA", ["RescaleIntensity"])
    for name in [
        "Location_Center_X",
        "AreaShape_BoundingBoxArea",
        "AreaShape_Center_X",
        "AreaShape_Orientation",
        "Neighbors_FirstClosestObjectNumber_Adjacent",
        "Parent_Nuclei",
        "Intensity_MeanIntensity_RescaleIntensity",
    ]:
        assert not is_feature(name, ["RescaleIntensity"])


def test_family_and_channels():
    ann = annotate_features(
        [
            "AreaShape_Zernike_2_0",
            "AreaShape_Area",
            "Granularity_3_Mito",
            "Correlation_K_AGP_RNA",
            "RadialDistribution_FracAtD_ER_2of4",
        ],
        CHANNELS,
    ).set_index("feature")
    assert ann.loc["AreaShape_Zernike_2_0", "family"] == "Zernike shape"
    assert ann.loc["AreaShape_Area", "channel"] is None
    assert ann.loc["Granularity_3_Mito", "channel"] == "Mito"
    assert ann.loc["Granularity_3_Mito", "scale"] == 3
    assert ann.loc["Correlation_K_AGP_RNA", "channels"] == "AGP-RNA"
    assert ann.loc["Correlation_K_AGP_RNA", "channel"] is None
    assert ann.loc["RadialDistribution_FracAtD_ER_2of4", "channel"] == "ER"
    assert feature_family("Neighbors_NumberOfNeighbors_5") == "Neighbours"


def test_detect_channels_excludes_helpers():
    df = pd.DataFrame(
        columns=[
            "Intensity_MeanIntensity_DNA",
            "Intensity_MeanIntensity_RescaleIntensity",
            "Intensity_MeanIntensity_AO_green",
        ]
    )
    assert detect_channels(df, ["RescaleIntensity"]) == ["DNA", "AO_green"]


def test_filter_and_robust_scaler():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame(
        {
            "a": rng.normal(10, 2, 500),
            "constant": np.r_[np.ones(499), 5.0],
            "missing": np.r_[np.full(100, np.nan), rng.normal(size=400)],
        }
    )
    keep = filter_for_distances(ref, list(ref), max_missing=0.05)
    assert keep == ["a"]
    scaler = RobustScaler.fit(ref, keep, clip=3)
    z = scaler.transform(ref)
    assert abs(np.median(z)) < 1e-9
    assert np.median(np.abs(z)) * 1.4826 == pytest.approx(1, rel=1e-6)
    assert np.abs(z).max() <= 3


def test_match_objects_drops_far_pairs():
    ref = objects("img", [[0, 0], [100, 100], [200, 200]])
    test = objects("img", [[1, 0], [100, 103], [260, 200], [400, 400]])
    pairs = match_objects(ref, test, max_distance=8, image_ids=["img"])
    assert list(zip(pairs["ref_object"], pairs["test_object"], strict=True)) == [
        (1, 1),
        (2, 2),
    ]
    assert pairs["distance"].tolist() == pytest.approx([1, 3])


def test_pair_through_parent():
    primary = pd.DataFrame(
        {
            "image_id": "img",
            "ref_object": [1, 2],
            "test_object": [2, 3],
            "distance": 0.5,
        }
    )
    ref = pd.DataFrame(
        {"image_id": "img", "ObjectNumber": [10, 11], "Parent_Nuclei": [1, 2]}
    )
    test = pd.DataFrame(
        {"image_id": "img", "ObjectNumber": [20, 21], "Parent_Nuclei": [2, 9]}
    )
    pairs = pair_through_parent(primary, ref, test, "Parent_Nuclei")
    assert pairs[["ref_object", "test_object"]].values.tolist() == [[10, 20]]


def test_noise_floor_matches_same_population():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=300), rng.normal(size=300)
    noise = dist.w1_shuffle_null(a, b, rng, 50).mean()
    assert dist.w1(a, b) / noise < 2
    assert dist.w1(a, b + 1) == pytest.approx(1, abs=0.15)


def test_distortion_table_formula():
    out = dist.distortion_table(
        distance=np.array([[0.5], [0.7]]),
        noise=np.array([[0.1], [0.1]]),
        well_distance=np.array([[1.2], [0.8]]),
        well_noise=np.array([[0.2], [0.2]]),
        features=["f"],
    ).iloc[0]
    assert out["ratio_to_noise"] == pytest.approx(6)
    assert out["fraction_of_well"] == pytest.approx(0.5 / 0.8)


def test_well_pairs_same_plate():
    wells = pd.DataFrame({"well_id": ["a", "b", "c"], "plate": ["p1", "p1", "p2"]})
    rng = np.random.default_rng(0)
    assert dist.well_pairs(wells, "all", None, rng) == [
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
    ]
    assert dist.well_pairs(wells, "same_plate", None, rng) == [("a", "b")]
    assert len(dist.well_pairs(wells, "all", 2, rng)) == 2


def test_ot_distance_shift():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(100, 3))
    assert dist.ot_distance(a, a) == pytest.approx(0, abs=1e-9)
    assert dist.ot_distance(a, a + np.array([3, 0, 0])) == pytest.approx(3)


def test_profiles_offset_and_geometry():
    rng = np.random.default_rng(3)
    ref = pd.DataFrame(rng.normal(size=(6, 50)), index=list("abcdef"))
    test = ref + rng.normal(0, 0.1, ref.shape) + rng.normal(0, 3, 50)
    assert hit_rate(retrieval(ref, remove_global_offset(ref, test))) == 1
    _, rho = distance_geometry(ref, test)
    assert rho > 0.8


def test_replicate_well_table_and_sets(tmp_path):
    from cellpaintmono.fidelity.replicates import choose_sets, well_table

    image = pd.DataFrame(
        {"Metadata_Plate": ["P1"] * 6, "Metadata_Well": list("ABCDEF")}
    ).assign(well_id=lambda d: d["Metadata_Plate"] + "_" + d["Metadata_Well"])
    meta = pd.DataFrame(
        {
            "plate": ["P1"] * 7,
            "well": list("ABCDEFZ"),
            "group": "g",
            "perturbation": ["x", "x", "y", "y", "dmso", "dmso", "x"],
            "control": [False, False, False, False, True, True, False],
        }
    )
    meta.to_csv(tmp_path / "wells.csv", index=False)
    wells = well_table(
        image,
        ["Metadata_Plate", "Metadata_Well"],
        "perturbation",
        "group",
        "control",
        tmp_path / "wells.csv",
        {"Metadata_Plate": "plate", "Metadata_Well": "well"},
    )
    assert len(wells) == 6  # well Z is not in the run
    rng = np.random.default_rng(0)
    sets = choose_sets(wells, None, None, 2, rng)
    assert list(sets["replicate_set"]) == ["x", "y"]  # controls left out
    assert sets.loc[0, "wells"] == "P1_A;P1_B"
    assert list(choose_sets(wells, ["dmso"], None, 2, rng)["replicate_set"]) == ["dmso"]
    assert choose_sets(wells, None, None, 3, rng).empty


def test_replicate_distances_separation():
    from cellpaintmono.fidelity.replicates import set_distances, summarise

    rng = np.random.default_rng(0)
    wells = np.repeat(["a", "b", "r1", "r2"], 500)
    values = rng.normal(size=2000) + np.where(np.isin(wells, ["a", "b"]), 3.0, 0.0)
    d = set_distances(values, wells, ["a", "b"], ["r1", "r2"], scale=1.0)
    assert set(d["kind"]) == {"to_rest", "between_replicates"}
    assert d.loc[d["kind"] == "to_rest", "w1"].between(2.7, 3.3).all()
    assert d.loc[d["kind"] == "between_replicates", "w1"].iloc[0] < 0.3
    s = summarise(
        d.assign(
            group="g", replicate_set="x", compartment="Cells", feature="f", series="ref"
        )
    )
    assert s["separation"].iloc[0] > 10


def test_replicate_groups_from_several_columns(tmp_path):
    from cellpaintmono.fidelity.replicates import choose_sets, well_table

    image = pd.DataFrame({"Metadata_Plate": list("ABCD"), "Metadata_Well": "A01"})
    image["well_id"] = image["Metadata_Plate"] + "_A01"
    pd.DataFrame(
        {
            "plate": list("ABCD"),
            "well": "A01",
            "group": "A549",
            "time_h": [24, 24, 48, 48],
            "perturbation": "x",
        }
    ).to_csv(tmp_path / "wells.csv", index=False)
    wells = well_table(
        image,
        ["Metadata_Plate", "Metadata_Well"],
        "perturbation",
        ["group", "time_h"],
        metadata=tmp_path / "wells.csv",
        metadata_keys={"Metadata_Plate": "plate", "Metadata_Well": "well"},
    )
    sets = choose_sets(wells, None, None, 2, np.random.default_rng(0))
    assert list(sets["group"]) == ["A549 24", "A549 48"]
    assert list(sets["n_wells"]) == [2, 2]


def test_multivariate_per_image_skips_images_without_cells():
    rng = np.random.default_rng(0)
    e_ref = rng.normal(size=(6, 2))
    e_test = rng.normal(size=(3, 2))
    ref_images = np.array(["a"] * 3 + ["b"] * 3)
    test_images = np.array(["a"] * 3)
    table = dist.multivariate_per_image(
        e_ref, e_test, ref_images, test_images, ["a", "b"], rng, 5, None
    )
    assert table["image_id"].tolist() == ["a"]


def test_match_objects_ignores_objects_without_centroid():
    ref = objects("img", [[0, 0], [np.nan, np.nan], [100, 100]])
    test = objects("img", [[1, 0], [100, 102]])
    pairs = match_objects(ref, test, max_distance=8, image_ids=["img"])
    assert pairs["ref_object"].tolist() == [1, 3]


def test_standardise_fills_missing_values():
    ref = pd.DataFrame({"f": [1.0, 2.0, 3.0], "g": [1.0, np.nan, 2.0]}, index=list("abc"))
    z_ref, z_test = standardise(ref, ref.copy())
    assert not z_ref.isna().any().any() and not z_test.isna().any().any()
