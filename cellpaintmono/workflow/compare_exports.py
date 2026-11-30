"""Compare a CellProfiler export, or a folder of result tables, with a reference.

Usage:
    python -m cellpaintmono.workflow.compare_exports exports \\
        --test merged --reference gui_export --output comparison \\
        [--test_illum a.npy b.npy --reference_illum c.npy d.npy]
    python -m cellpaintmono.workflow.compare_exports tables \\
        --test fidelity/tables --reference gui_fidelity/tables --output comparison

Values agree when `|test - reference| <= atol + rtol * |reference|`, with NaN
equal to NaN. Orientation columns are axis angles in degrees, so their difference is
taken modulo 180 (an axis at -90 degrees equals one at 90 degrees).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .exports import IMAGE_KEYS, Export, read_export

DEFAULT_RTOL = 1e-6
DEFAULT_ATOL = 1e-9
IGNORED_PREFIXES = ("ExecutionTime_", "PathName_", "URL_", "Group_")
IGNORED_COLUMNS = {"ImageNumber", "ProcessingStatus"}
AXIS_PERIOD_DEGREES = 180.0
CENTROID = ["Location_Center_X", "Location_Center_Y"]


def is_compared(column: str) -> bool:
    """Whether a column is a measurement to compare.

    Run bookkeeping (timings, file locations, grouping, image numbers) differs
    between runs of the same pipeline and is skipped.

    Parameters
    ----------
    column : str
        Column name.

    Returns
    -------
    bool
        True for columns compared between runs.
    """
    return column not in IGNORED_COLUMNS and not column.startswith(IGNORED_PREFIXES)


def column_differences(
    test: pd.DataFrame,
    reference: pd.DataFrame,
    table: str,
    rtol: float,
    atol: float,
) -> pd.DataFrame:
    """Compare row-aligned tables column by column.

    Parameters
    ----------
    test, reference : pandas.DataFrame
        Tables with the same row order.
    table : str
        Table name written to the output.
    rtol, atol : float
        Relative and absolute tolerance.

    Returns
    -------
    pandas.DataFrame
        One row per shared column: `max_abs_diff`, `max_rel_diff`,
        `n_outside_tolerance` and `within_tolerance`.
    """
    rows = []
    for column in [c for c in reference.columns if c in test.columns]:
        if not is_compared(column):
            continue
        a, b = test[column], reference[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            x, y = a.to_numpy(float), b.to_numpy(float)
            diff = np.abs(x - y)
            if column.endswith("_Orientation"):
                wrapped = diff % AXIS_PERIOD_DEGREES
                diff = np.minimum(wrapped, AXIS_PERIOD_DEGREES - wrapped)
            both_nan = np.isnan(x) & np.isnan(y)
            close = both_nan | (diff <= atol + rtol * np.abs(y))
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.where(diff == 0, 0.0, diff / np.abs(y))
            max_abs = float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0
            max_rel = float(np.nanmax(rel)) if np.isfinite(rel).any() else 0.0
        else:
            close = (a.astype(str) == b.astype(str)).to_numpy()
            max_abs = max_rel = np.nan
        rows.append(
            {
                "table": table,
                "column": column,
                "n_values": len(a),
                "max_abs_diff": max_abs,
                "max_rel_diff": max_rel,
                "n_outside_tolerance": int((~close).sum()),
                "within_tolerance": bool(close.all()),
            }
        )
    return pd.DataFrame(rows)


def compare_exports(
    test: Export,
    reference: Export,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    image_keys: list[str] = IMAGE_KEYS,
) -> tuple[dict, pd.DataFrame]:
    """Compare two exports of the same pipeline on the same fields of view.

    Images are matched on `image_keys`. Objects are matched on `ObjectNumber`
    within images whose object counts agree; the largest centroid offset of the
    matched objects is reported to confirm the pairing.

    Parameters
    ----------
    test, reference : Export
        Exports to compare.
    rtol, atol : float
        Relative and absolute tolerance for numeric values.
    image_keys : list of str
        Image table columns that identify a field of view.

    Returns
    -------
    tuple of (dict, pandas.DataFrame)
        Summary (coverage, counts, columns, result) and per-column differences.
    """
    test_ids = _image_ids(test.image, image_keys)
    reference_ids = _image_ids(reference.image, image_keys)
    shared = [i for i in reference_ids.index if i in test_ids.index]
    summary: dict = {
        "rtol": rtol,
        "atol": atol,
        "images": {
            "test": len(test_ids),
            "reference": len(reference_ids),
            "shared": len(shared),
            "only_test": sorted(set(test_ids.index) - set(shared)),
            "only_reference": sorted(set(reference_ids.index) - set(shared)),
        },
        "object_counts": {},
        "columns_only_in_test": {},
        "columns_only_in_reference": {},
        "max_centroid_offset": {},
    }

    test_image = _by_id(test.image, test_ids, shared)
    reference_image = _by_id(reference.image, reference_ids, shared)
    tables = [column_differences(test_image, reference_image, "Image", rtol, atol)]
    _record_columns(summary, "Image", test.image, reference.image)

    for name, reference_objects in reference.objects.items():
        if name not in test.objects:
            summary["columns_only_in_reference"][name] = ["<table missing>"]
            continue
        test_objects = test.objects[name]
        _record_columns(summary, name, test_objects, reference_objects)
        a_parts, b_parts, mismatched = [], [], []
        for image_id in shared:
            a = test_objects[test_objects["ImageNumber"] == test_ids[image_id]]
            b = reference_objects[
                reference_objects["ImageNumber"] == reference_ids[image_id]
            ]
            if len(a) != len(b):
                mismatched.append({"image": image_id, "test": len(a), "ref": len(b)})
                continue
            a_parts.append(a.sort_values("ObjectNumber"))
            b_parts.append(b.sort_values("ObjectNumber"))
        summary["object_counts"][name] = {
            "test_total": int(sum(len(p) for p in a_parts)),
            "images_with_equal_counts": len(a_parts),
            "mismatched_images": mismatched,
        }
        if not a_parts:
            continue
        a_all = pd.concat(a_parts, ignore_index=True)
        b_all = pd.concat(b_parts, ignore_index=True)
        if all(c in a_all and c in b_all for c in CENTROID):
            offset = np.hypot(*(a_all[c] - b_all[c] for c in CENTROID))
            summary["max_centroid_offset"][name] = float(offset.max())
        tables.append(column_differences(a_all, b_all, name, rtol, atol))

    differences = pd.concat(tables, ignore_index=True)
    failing = differences[~differences["within_tolerance"]]
    summary["n_columns_compared"] = len(differences)
    summary["n_columns_outside_tolerance"] = len(failing)
    summary["passed"] = bool(
        not summary["images"]["only_test"]
        and not summary["images"]["only_reference"]
        and all(not c["mismatched_images"] for c in summary["object_counts"].values())
        and not any(summary["columns_only_in_test"].values())
        and not any(summary["columns_only_in_reference"].values())
        and failing.empty
    )
    return summary, differences


def compare_arrays(
    test_files: list[Path], reference_files: list[Path], rtol: float, atol: float
) -> pd.DataFrame:
    """Compare `.npy` files that share a file name, such as illumination functions.

    Parameters
    ----------
    test_files, reference_files : list of pathlib.Path
        Files to pair by name.
    rtol, atol : float
        Relative and absolute tolerance.

    Returns
    -------
    pandas.DataFrame
        One row per file name present in either list.
    """
    test_by_name = {p.name: p for p in test_files}
    reference_by_name = {p.name: p for p in reference_files}
    rows = []
    for name in sorted(set(test_by_name) | set(reference_by_name)):
        if name not in test_by_name or name not in reference_by_name:
            rows.append({"file": name, "present_in_both": False})
            continue
        a, b = np.load(test_by_name[name]), np.load(reference_by_name[name])
        same_shape = a.shape == b.shape
        rows.append(
            {
                "file": name,
                "present_in_both": True,
                "same_shape": same_shape,
                "identical": bool(same_shape and np.array_equal(a, b)),
                "max_abs_diff": float(np.abs(a - b).max()) if same_shape else np.nan,
                "within_tolerance": bool(
                    same_shape and np.allclose(a, b, rtol=rtol, atol=atol)
                ),
            }
        )
    return pd.DataFrame(rows)


def compare_table_dirs(
    test_dir: Path, reference_dir: Path, rtol: float, atol: float
) -> tuple[dict, pd.DataFrame]:
    """Compare CSV tables with the same names in two folders, row by row.

    Parameters
    ----------
    test_dir, reference_dir : pathlib.Path
        Folders of CSV tables.
    rtol, atol : float
        Relative and absolute tolerance.

    Returns
    -------
    tuple of (dict, pandas.DataFrame)
        Summary per table and per-column differences.
    """
    names = sorted(
        {p.name for p in test_dir.glob("*.csv")}
        | {p.name for p in reference_dir.glob("*.csv")}
    )
    summary: dict = {"rtol": rtol, "atol": atol, "tables": {}}
    parts = []
    for name in names:
        a_path, b_path = test_dir / name, reference_dir / name
        if not (a_path.exists() and b_path.exists()):
            summary["tables"][name] = {"present_in_both": False}
            continue
        a, b = pd.read_csv(a_path), pd.read_csv(b_path)
        entry = {
            "present_in_both": True,
            "test_shape": list(a.shape),
            "reference_shape": list(b.shape),
            "same_columns": list(a.columns) == list(b.columns),
        }
        if a.shape[0] == b.shape[0]:
            diff = column_differences(a, b, name, rtol, atol)
            entry["columns_outside_tolerance"] = diff.loc[
                ~diff["within_tolerance"], "column"
            ].tolist()
            parts.append(diff)
        summary["tables"][name] = entry
    summary["passed"] = all(
        t.get("present_in_both")
        and t["test_shape"] == t["reference_shape"]
        and t["same_columns"]
        and not t.get("columns_outside_tolerance")
        for t in summary["tables"].values()
    )
    differences = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return summary, differences


def _image_ids(image: pd.DataFrame, image_keys: list[str]) -> pd.Series:
    ids = image[image_keys].astype(str).agg("_".join, axis=1)
    return pd.Series(image["ImageNumber"].to_numpy(), index=ids.to_numpy())


def _by_id(image: pd.DataFrame, ids: pd.Series, order: list[str]) -> pd.DataFrame:
    by_number = image.set_index("ImageNumber")
    return by_number.loc[ids[order].to_numpy()].reset_index()


def _record_columns(
    summary: dict, name: str, test: pd.DataFrame, reference: pd.DataFrame
) -> None:
    test_columns = {c for c in test.columns if is_compared(c)}
    reference_columns = {c for c in reference.columns if is_compared(c)}
    summary["columns_only_in_test"][name] = sorted(test_columns - reference_columns)
    summary["columns_only_in_reference"][name] = sorted(
        reference_columns - test_columns
    )


def main() -> None:
    """Parse arguments, run the comparison and write its outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("exports", "tables"):
        p = sub.add_parser(mode)
        p.add_argument("--test", required=True, type=Path)
        p.add_argument("--reference", required=True, type=Path)
        p.add_argument("--output", required=True, type=Path)
        p.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
        p.add_argument("--atol", type=float, default=DEFAULT_ATOL)
        if mode == "exports":
            p.add_argument("--test_illum", nargs="*", type=Path, default=[])
            p.add_argument("--reference_illum", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.mode == "exports":
        summary, differences = compare_exports(
            read_export(args.test), read_export(args.reference), args.rtol, args.atol
        )
        if args.test_illum or args.reference_illum:
            illum = compare_arrays(
                args.test_illum, args.reference_illum, args.rtol, args.atol
            )
            illum.to_csv(args.output / "illumination_differences.csv", index=False)
            within = illum.reindex(columns=["within_tolerance"]).fillna(False)
            identical = illum.reindex(columns=["identical"]).fillna(False)
            summary["illumination"] = {
                "files": len(illum),
                "identical": int(identical["identical"].sum()),
                "all_within_tolerance": bool(within["within_tolerance"].all()),
            }
            summary["passed"] = (
                summary["passed"] and summary["illumination"]["all_within_tolerance"]
            )
    else:
        summary, differences = compare_table_dirs(
            args.test, args.reference, args.rtol, args.atol
        )
    differences.to_csv(args.output / "column_differences.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"passed": summary["passed"]}))


if __name__ == "__main__":
    main()
