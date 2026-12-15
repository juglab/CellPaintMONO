"""Tests of the profiling step: SQLite ingest, the pycytominer step script and the feature-selection comparison."""

import importlib.util
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cellpaintmono.plotting import SERIES_ORDER, color, long_table
from cellpaintmono.profiling.compare_selection import compare, describe_feature

REPO = Path(__file__).resolve().parents[1]


def run(script, *args, cwd):
    subprocess.run([sys.executable, str(REPO / "bin" / script), *map(str, args)], check=True, cwd=cwd)


def load_step():
    spec = importlib.util.spec_from_file_location("pycytominer_step", REPO / "bin" / "pycytominer_step.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def merged(tmp_path):
    """Two wells x two sites, three cells per image, three compartments."""
    rng = np.random.default_rng(0)
    folder = tmp_path / "merged"
    folder.mkdir()
    images = []
    n = 0
    for well in ["A01", "A02"]:
        for site in [1, 2]:
            n += 1
            images.append({"ImageNumber": n, "Metadata_Plate": "P1", "Metadata_Well": well,
                           "Metadata_Site": site, "Count_Cells": 3, "Count_Cytoplasm": 3, "Count_Nuclei": 3})
    pd.DataFrame(images).to_csv(folder / "Image.csv", index=False)
    for compartment in ["Cells", "Cytoplasm", "Nuclei"]:
        rows = []
        for image in images:
            for obj in [1, 2, 3]:
                row = {"ImageNumber": image["ImageNumber"], "ObjectNumber": obj,
                       "AreaShape_Area": rng.normal(100, 10), "Intensity_MeanIntensity_DNA": rng.normal(1, 0.1)}
                if compartment == "Cytoplasm":
                    row.update(Parent_Cells=obj, Parent_Nuclei=obj)
                rows.append(row)
        pd.DataFrame(rows).to_csv(folder / f"{compartment}.csv", index=False)
    return folder


def test_ingest_layout_and_exclusion(merged, tmp_path):
    exclude = tmp_path / "excluded.csv"
    pd.DataFrame({"Metadata_Well": ["A02"], "Metadata_Site": [2]}).to_csv(exclude, index=False)
    out = tmp_path / "P1.sqlite"
    run("cytominer_ingest.py", "--merged", merged, "--compartments", "Cells,Cytoplasm,Nuclei",
        "--exclude", exclude, "--output", out, cwd=tmp_path)
    conn = sqlite3.connect(out)
    image_cols = [r[1] for r in conn.execute("pragma table_info(Image)")]
    cyto_cols = [r[1] for r in conn.execute("pragma table_info(Cytoplasm)")]
    assert image_cols[:2] == ["TableNumber", "ImageNumber"]
    assert cyto_cols[:3] == ["TableNumber", "ImageNumber", "ObjectNumber"]
    assert "Cytoplasm_Parent_Cells" in cyto_cols and "Cytoplasm_AreaShape_Area" in cyto_cols
    assert conn.execute("select count(*) from Image").fetchone()[0] == 3
    assert conn.execute("select count(*) from Cells").fetchone()[0] == 9


def test_config_based_on_overrides_sections(tmp_path):
    step = load_step()
    (tmp_path / "authors.yml").write_text(yaml.safe_dump_all([
        {"pipeline": "x", "aggregate": {"perform": False, "method": "median"}, "options": {"compression": "gzip"}},
        {"batch": "B", "plates": [{"name": "P1", "process": True}]},
    ]))
    (tmp_path / "ours.yml").write_text(yaml.safe_dump({"based_on": "authors.yml", "aggregate": {"perform": True}}))
    config = step.load_config(str(tmp_path / "ours.yml"))
    assert config["aggregate"] == {"perform": True, "method": "median"}
    assert config["options"] == {"compression": "gzip"}


def test_dropped_by_rule_is_exact_union(tmp_path):
    step = load_step()
    rng = np.random.default_rng(1)
    base = rng.normal(size=50)
    profiles = pd.DataFrame({
        "Metadata_Well": [f"W{i}" for i in range(50)],
        "Cells_A": base,
        "Cells_B": base * 2 + 1e-6 * rng.normal(size=50),  # correlated with A
        "Cells_C": np.r_[np.ones(49), 2.0],                  # near-constant
        "Cells_D": rng.normal(size=50),
    })
    ops = ["variance_threshold", "correlation_threshold"]
    table = step.dropped_by_rule(profiles, "infer", ops, {})
    selected = step.feature_select(profiles=profiles, features="infer", operation=ops)
    removed = set(profiles.columns) - set(selected.columns)
    assert set(table["feature"]) == removed
    assert set(table.loc[table.feature == "Cells_C", "rule"]) == {"variance_threshold"}


def test_compare_selection_counts_and_rules():
    kept = {
        "original_full": ["Cells_A", "Cells_B", "Cells_BF"],
        "original_subset": ["Cells_A", "Cells_B"],
        "microsplit_predicted_subset": ["Cells_A", "Cells_C"],
    }
    dropped = {"microsplit_predicted_subset": pd.DataFrame({"feature": ["Cells_B"], "rule": ["correlation_threshold"]}),
               "original_subset": pd.DataFrame({"feature": ["Cells_C"], "rule": ["variance_threshold"]})}
    result = compare(kept, dropped=dropped)
    counts = dict(zip(result.counts.comparison, result.counts.n_features))
    assert counts["kept by both original_subset and microsplit_predicted_subset"] == 1
    assert counts["kept only by original_subset"] == 1
    assert list(result.outside_measurable.feature) == ["Cells_BF"]
    row = result.features.set_index("feature").loc["Cells_B"]
    assert row["removed_by_microsplit_predicted_subset"] == "correlation_threshold"


def test_describe_feature():
    d = describe_feature("Cytoplasm_Intensity_MeanIntensity_Mito", channels=["DNA", "Mito"])
    assert d == {"compartment": "Cytoplasm", "category": "Intensity", "channel": "Mito"}


def test_long_table_and_colours():
    t = long_table({"original_full": pd.DataFrame({"x": [1]}), "microsplit_predicted_subset": pd.DataFrame({"x": [2]})})
    assert list(t.series.cat.categories) == SERIES_ORDER
    assert color("original_full") == "rgba(0,158,115,1.0)"
    with pytest.raises(ValueError):
        long_table({"predicted": pd.DataFrame({"x": [1]})})
