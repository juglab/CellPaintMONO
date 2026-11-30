import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cellpaintmono.workflow.compare_exports import (
    compare_arrays,
    compare_exports,
    column_differences,
    compare_table_dirs,
    is_compared,
)
from cellpaintmono.workflow.exports import (
    Export,
    merge_exports,
    read_export,
    validate_joins,
    write_export,
)
from cellpaintmono.workflow.merge_exports import drop_experiment_wide_values

REPO = Path(__file__).resolve().parents[1]


def load_make_load_data():
    spec = importlib.util.spec_from_file_location(
        "make_load_data", REPO / "bin" / "make_load_data.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fov_export(plate, well, site, n_nuclei, pipeline="p1", value=1.0):
    image = pd.DataFrame(
        {
            "ImageNumber": [1],
            "Metadata_Plate": [plate],
            "Metadata_Well": [well],
            "Metadata_Site": [site],
            "Count_Nuclei": [n_nuclei],
            "Count_Cells": [n_nuclei],
            "ExecutionTime_01LoadData": [np.random.rand()],
        }
    )
    numbers = np.arange(1, n_nuclei + 1)
    nuclei = pd.DataFrame(
        {
            "ImageNumber": 1,
            "ObjectNumber": numbers,
            "Location_Center_X": numbers * 10.0,
            "Location_Center_Y": numbers * 10.0,
            "AreaShape_Area": value * numbers,
        }
    )
    cells = nuclei.assign(Parent_Nuclei=numbers)
    experiment = pd.DataFrame(
        {
            "Key": ["CellProfiler_Version", "Pipeline_Pipeline", "ImageQuality_X"],
            "Value": ["4.2.8", pipeline, "1.0"],
        }
    )
    return Export(image, {"Nuclei": nuclei, "Cells": cells}, experiment)


def test_merge_renumbers_images_in_key_order():
    merged = merge_exports(
        [fov_export("P2", "A01", 1, 2), fov_export("P1", "B02", 3, 1)]
    )
    assert merged.image["Metadata_Plate"].tolist() == ["P1", "P2"]
    assert merged.image["ImageNumber"].tolist() == [1, 2]
    assert merged.objects["Nuclei"]["ImageNumber"].tolist() == [1, 2, 2]
    assert validate_joins(merged).errors == []


def test_merge_rejects_duplicate_fovs():
    with pytest.raises(ValueError, match="Duplicate image keys"):
        merge_exports([fov_export("P1", "A01", 1, 2), fov_export("P1", "A01", 1, 2)])


def test_merge_rejects_different_pipelines():
    with pytest.raises(ValueError, match="different pipelines"):
        merge_exports(
            [fov_export("P1", "A01", 1, 1), fov_export("P1", "A01", 2, 1, "p2")]
        )


def test_validate_joins_reports_broken_links():
    export = fov_export("P1", "A01", 1, 2)
    export.objects["Cells"].loc[0, "Parent_Nuclei"] = 9
    export.image.loc[0, "Count_Nuclei"] = 5
    errors = validate_joins(export).errors
    assert any("missing Nuclei object" in e for e in errors)
    assert any("Count_Nuclei" in e for e in errors)


def test_validate_joins_accepts_skipped_image_sets():
    export = merge_exports([fov_export("P1", "A01", 1, 2), fov_export("P1", "A01", 2, 0)])
    export.image.loc[export.image["Metadata_Site"] == 2, ["Count_Nuclei", "Count_Cells"]] = np.nan
    assert validate_joins(export).errors == []
    export.image.loc[export.image["Metadata_Site"] == 1, "Count_Nuclei"] = np.nan
    assert any("Count_Nuclei" in e for e in validate_joins(export).errors)


def test_drop_experiment_wide_values():
    experiment, removed = drop_experiment_wide_values(
        fov_export("P1", "A01", 1, 1).experiment
    )
    assert removed == ["ImageQuality_X"]
    assert "ImageQuality_X" not in experiment["Key"].tolist()


def test_write_and_read_export_round_trip(tmp_path):
    export = fov_export("P1", "A01", 1, 2)
    write_export(export, tmp_path)
    pd.DataFrame({"Metadata_Plate": ["P1"]}).to_csv(tmp_path / "load_data.csv")
    loaded = read_export(tmp_path)
    assert set(loaded.objects) == {"Nuclei", "Cells"}
    pd.testing.assert_frame_equal(loaded.objects["Cells"], export.objects["Cells"])


def test_is_compared_skips_bookkeeping():
    assert is_compared("AreaShape_Area")
    assert not is_compared("ExecutionTime_01LoadData")
    assert not is_compared("ImageNumber")
    assert not is_compared("PathName_OrigDNA")


def test_compare_exports_passes_within_tolerance():
    reference = merge_exports([fov_export("P1", "A01", 1, 3)])
    test = merge_exports([fov_export("P1", "A01", 1, 3, value=1.0 + 1e-9)])
    summary, differences = compare_exports(test, reference, rtol=1e-6, atol=0)
    assert summary["passed"]
    assert summary["max_centroid_offset"]["Nuclei"] == 0


def test_compare_exports_flags_values_counts_and_coverage():
    reference = merge_exports(
        [fov_export("P1", "A01", 1, 3), fov_export("P1", "A02", 1, 2)]
    )
    test = merge_exports(
        [fov_export("P1", "A01", 1, 3, value=1.1), fov_export("P1", "A03", 1, 2)]
    )
    summary, differences = compare_exports(test, reference)
    assert not summary["passed"]
    assert summary["images"]["only_reference"] == ["P1_A02_1"]
    assert summary["images"]["only_test"] == ["P1_A03_1"]
    failing = differences.loc[~differences["within_tolerance"], "column"]
    assert "AreaShape_Area" in failing.tolist()


def test_compare_exports_flags_object_count_mismatch():
    reference = merge_exports([fov_export("P1", "A01", 1, 3)])
    test = merge_exports([fov_export("P1", "A01", 1, 2)])
    summary, _ = compare_exports(test, reference)
    assert summary["object_counts"]["Nuclei"]["mismatched_images"]
    assert not summary["passed"]


def test_compare_arrays(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    np.save(tmp_path / "a" / "P1_IllumDNA.npy", np.ones((4, 4)))
    np.save(tmp_path / "b" / "P1_IllumDNA.npy", np.ones((4, 4)))
    np.save(tmp_path / "b" / "P1_IllumER.npy", np.ones((4, 4)))
    table = compare_arrays(
        list((tmp_path / "a").glob("*.npy")),
        list((tmp_path / "b").glob("*.npy")),
        1e-6,
        1e-9,
    )
    by_file = table.set_index("file")
    assert bool(by_file.loc["P1_IllumDNA.npy", "identical"])
    assert not bool(by_file.loc["P1_IllumER.npy", "present_in_both"])


def test_compare_table_dirs(tmp_path):
    for name, value in [("a", 1.0), ("b", 1.0 + 1e-3)]:
        (tmp_path / name).mkdir()
        pd.DataFrame({"feature": ["x"], "score": [value]}).to_csv(
            tmp_path / name / "t.csv", index=False
        )
    summary, _ = compare_table_dirs(tmp_path / "a", tmp_path / "b", 1e-6, 1e-9)
    assert summary["tables"]["t.csv"]["columns_outside_tolerance"] == ["score"]
    assert not summary["passed"]
    json.dumps(summary)


def test_make_load_data_rows(tmp_path):
    module = load_make_load_data()
    images, illum = tmp_path / "images", tmp_path / "illum"
    images.mkdir()
    illum.mkdir()
    fov = {"batch": "B1", "plate": "P1", "well": "A01", "site": "1"}
    for channel in ["DNA", "ER"]:
        (images / f"f_{channel}.tif").touch()
        (illum / f"P1_Illum{channel}.npy").touch()
        fov[channel] = f"f_{channel}.tif"
    rows = module.build_rows([fov], ["DNA", "ER"], images, illum)
    assert rows[0]["FileName_OrigER"] == "f_ER.tif"
    assert rows[0]["PathName_IllumDNA"] == str(illum)
    assert rows[0]["FileName_IllumDNA"] == "P1_IllumDNA.npy"


def test_make_load_data_requires_staged_files(tmp_path):
    module = load_make_load_data()
    fov = {"batch": "B1", "plate": "P1", "well": "A01", "site": "1", "DNA": "x.tif"}
    with pytest.raises(FileNotFoundError):
        module.build_rows([fov], ["DNA"], tmp_path)


def test_read_export_keeps_checksums_as_text(tmp_path):
    export = fov_export("P1", "A01", 1, 1)
    export.image["MD5Digest_OrigDNA"] = "5343e63562953678d5eeacc7c0df58b0"
    write_export(export, tmp_path)
    loaded = read_export(tmp_path)
    assert (
        loaded.image["MD5Digest_OrigDNA"].iloc[0] == "5343e63562953678d5eeacc7c0df58b0"
    )


def test_orientation_compared_modulo_180():
    reference = pd.DataFrame({"AreaShape_Orientation": [90.0, 10.0]})
    test = pd.DataFrame({"AreaShape_Orientation": [-90.0, 10.0]})
    table = column_differences(test, reference, "Nuclei", 1e-6, 1e-9)
    assert bool(table["within_tolerance"].iloc[0])
    assert table["max_abs_diff"].iloc[0] == 0


def test_compare_flags_nan_mismatch():
    reference = pd.DataFrame({"x": [1.0, np.nan]})
    test = pd.DataFrame({"x": [1.0, 2.0]})
    table = column_differences(test, reference, "t", 1e-6, 1e-9)
    assert not bool(table["within_tolerance"].iloc[0])
