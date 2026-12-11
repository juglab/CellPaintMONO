"""Tests of the posterior comparison metrics on simulated cells."""

import numpy as np
import pandas as pd
import pytest

from cellpaintmono.fidelity import posterior as post
from cellpaintmono.fidelity.features import annotate_features


def simulate(sigma_true, sigma_model, n=20000, k=5, seed=0):
    """Cells whose original is one more draw from the posterior (if calibrated).

    Each cell has a posterior centre c; the original is c + noise of SD
    `sigma_true`, the K samples c + noise of SD `sigma_model`, mmse = c.
    """
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(n, 2))
    o = c + rng.normal(scale=sigma_true, size=(n, 2))
    s = c[None] + rng.normal(scale=sigma_model, size=(k, n, 2))
    features = annotate_features(["Intensity_MeanIntensity_DNA", "AreaShape_Area"], ["DNA"])
    return post.LinkedCells(
        compartment="Cells",
        features=features,
        cells=pd.DataFrame({"image_id": ["a"] * n, "ref_object": np.arange(n)}),
        original=o.astype(np.float32),
        mmse=c.astype(np.float32),
        samples=s.astype(np.float32),
    )


def test_calibrated_posterior():
    m = post.feature_metrics(simulate(0.5, 0.5))
    assert m["coverage"].to_numpy() == pytest.approx(4 / 6, abs=0.02)
    assert m["spread_skill"].to_numpy() == pytest.approx(1, abs=0.05)
    ranks = m[[f"rank_{r}" for r in range(6)]].to_numpy()
    assert ranks == pytest.approx(np.full_like(ranks, 1 / 6), abs=0.02)
    # a calibrated sample agrees with the original as well as with another sample
    assert (m["rho_between_samples"] - m["rho_sample"]).abs().max() < 0.02
    # averaging samples (or mmse) beats one sample
    assert (m["rmse_sample_mean"] < m["rmse_sample"]).all()
    assert (m["rmse_mmse"] < m["rmse_sample"]).all()


def test_overconfident_posterior():
    m = post.feature_metrics(simulate(0.5, 0.1))
    assert (m["coverage"] < 0.3).all()
    assert (m["spread_skill"] < 0.4).all()
    assert (m["rank_0"] + m["rank_5"] > 0.6).all()
    assert (m["rho_between_samples"] > m["rho_sample"] + 0.05).all()


def test_spread_tracks_error_when_uncertainty_varies():
    lc = simulate(0.5, 0.5)
    rng = np.random.default_rng(1)
    scale = rng.uniform(0.1, 2, size=(lc.original.shape[0], 1))
    c = lc.mmse
    lc.original = (c + (lc.original - c) * scale).astype(np.float32)
    lc.samples = (c[None] + (lc.samples - c[None]) * scale[None]).astype(np.float32)
    m = post.feature_metrics(lc)
    assert (m["spread_error_rho"] > 0.3).all()
    rel = post.reliability(lc)
    rising = rel.groupby("feature")[["spread", "error"]].apply(
        lambda g: np.corrcoef(g["spread"], g["error"])[0, 1]
    )
    assert (rising > 0.9).all()


def test_missing_values_are_ignored():
    lc = simulate(0.5, 0.5, n=2000)
    lc.samples[2, :100, 0] = np.nan
    m = post.feature_metrics(lc)
    assert m.loc[0, "n_cells"] == 1900
    assert m.loc[1, "n_cells"] == 2000
    assert np.isfinite(m[["rho_mmse", "spread", "coverage"]].to_numpy()).all()


def test_linked_nuclei_and_children(tmp_path):
    for run, numbers in {"mmse": [11, 12, 13], "sample_0": [21, 22, 23]}.items():
        pd.DataFrame(
            {
                "image_id": ["P_A01_1"] * 3,
                "ref_object": [1, 2, 3],
                "test_object": numbers,
                "distance": 0.5,
                "compartment": "Nuclei",
            }
        ).to_csv(tmp_path / f"{run}.csv", index=False)
    # nucleus 3 is not matched in sample_0
    p = pd.read_csv(tmp_path / "sample_0.csv")
    p.iloc[:2].to_csv(tmp_path / "sample_0.csv", index=False)
    linked = post.linked_nuclei({r: tmp_path / f"{r}.csv" for r in ["mmse", "sample_0"]})
    assert linked["ref_object"].tolist() == [1, 2]
    assert linked["sample_0"].tolist() == [21, 22]

    images = pd.DataFrame({"ImageNumber": [1], "image_id": ["P_A01_1"]})
    cells = pd.DataFrame({"ImageNumber": [1, 1], "ObjectNumber": [1, 2], "Parent_Nuclei": [22, 21]})
    rows = post.child_numbers(cells, images, "Cells")
    assert rows.loc[("P_A01_1", 21)] == 1
    assert rows.loc[("P_A01_1", 22)] == 0


def test_read_objects_filters_images(tmp_path):
    path = tmp_path / "Cells.csv"
    pd.DataFrame(
        {
            "ImageNumber": [1, 1, 2, 3],
            "ObjectNumber": [1, 2, 1, 1],
            "Metadata_Plate": ["P"] * 4,
            "AreaShape_Area": [10, 20.5, 30, 40],
        }
    ).to_csv(path, index=False)
    df = post.read_objects(path, {1, 3}, block_mb=1)
    assert df["ImageNumber"].tolist() == [1, 1, 3]
    assert df["AreaShape_Area"].tolist() == [10, 20.5, 40]
    assert "Metadata_Plate" not in df


def test_shared_offset_is_separated():
    lc = simulate(0.5, 0.5)
    n = lc.original.shape[0]
    lc.cells["image_id"] = np.repeat([f"im{i}" for i in range(n // 100)], 100)
    shift = np.repeat(np.random.default_rng(2).normal(scale=2, size=n // 100), 100)
    lc.original = (lc.original + shift[:, None]).astype(np.float32)
    m = post.feature_metrics(lc)
    assert (m["coverage"] < 0.4).all()
    assert m["coverage_offset_removed"].to_numpy() == pytest.approx(4 / 6, abs=0.04)
    assert (m["offset_share"] > 0.8).all()


def test_measurement_name():
    assert post.measurement_name("Intensity_MeanIntensity_DNA", "DNA") == "Intensity_MeanIntensity_{ch}"
    assert post.measurement_name("Correlation_K_DNA_ER", "DNA-ER") == "Correlation_K_{ch1}_{ch2}"
    assert post.measurement_name("AreaShape_Area", None) == "AreaShape_Area"
    assert post.measurement_name("Granularity_3_CorrPI", "CorrPI") == "Granularity_3_{ch}"


def test_feature_ranking_counts_each_experiment_once():
    rows = []
    for exp, groups, err in [("A", 3, 0.1), ("B", 1, 0.5)]:
        for g in range(groups):
            for feat, ch, scale in [("Intensity_MeanIntensity_DNA", "DNA", 1), ("AreaShape_Area", None, 3)]:
                r = {v: 0.5 for v in post.RANK_VALUES.values()}
                r.update(experiment=exp, group=f"g{g}", compartment="Cells", feature=feat, channels=ch,
                         family="Intensity" if ch else "Shape", rmse_mmse=err * scale,
                         rmse_sample=err * scale, rho_mmse=1 - err * scale, rho_sample=1 - err * scale,
                         spread=scale)
                rows.append(r)
    rank = post.feature_ranking(pd.DataFrame(rows))
    assert rank["measurement"].tolist() == ["Intensity_MeanIntensity_{ch}", "AreaShape_Area"]
    # median over experiments of (0.1, 0.5), not over the four groups
    assert rank.loc[0, "error_mmse"] == pytest.approx(0.3)
    assert rank.loc[0, "n_experiments"] == 2
    assert rank["uncertainty_index"].tolist() == [50, 100]


def test_feature_ranking_min_experiments():
    rows = []
    for exp, feats in [("A", ["AreaShape_Area", "AreaShape_Perimeter"]), ("B", ["AreaShape_Area"])]:
        for feat in feats:
            r = {v: 0.5 for v in post.RANK_VALUES.values()}
            r.update(experiment=exp, group="g", compartment="Cells", feature=feat, channels=None,
                     family="Shape")
            rows.append(r)
    rank = post.feature_ranking(pd.DataFrame(rows), min_experiments=2)
    assert rank["measurement"].tolist() == ["AreaShape_Area"]
