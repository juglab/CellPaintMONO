"""Read, merge and validate CellProfiler ExportToSpreadsheet folders."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from cellpaintmono.fidelity.io import read_cellprofiler_csv

IMAGE_KEYS = ["Metadata_Plate", "Metadata_Well", "Metadata_Site"]
NON_OBJECT_TABLES = {"Image", "Experiment"}


@dataclass
class Export:
    """One ExportToSpreadsheet folder.

    Attributes
    ----------
    image : pandas.DataFrame
        `Image.csv`.
    objects : dict of str to pandas.DataFrame
        One table per object type, keyed by object name.
    experiment : pandas.DataFrame or None
        `Experiment.csv` (`Key`, `Value`), if present.
    """

    image: pd.DataFrame
    objects: dict[str, pd.DataFrame]
    experiment: pd.DataFrame | None = None


@dataclass
class JoinReport:
    """Result of validating the joins of an export.

    Attributes
    ----------
    n_images : int
        Rows of the image table.
    n_objects : dict of str to int
        Rows per object table.
    errors : list of str
        Problems found; empty when every join is valid.
    """

    n_images: int
    n_objects: dict[str, int]
    errors: list[str] = field(default_factory=list)


def read_export(folder: str | Path) -> Export:
    """Read an ExportToSpreadsheet folder.

    Parameters
    ----------
    folder : str or pathlib.Path
        Folder with `Image.csv`, optional `Experiment.csv` and one CSV per object.
        Other CSV files (without `ImageNumber` and `ObjectNumber`) are ignored.

    Returns
    -------
    Export
        The tables of the folder.

    Raises
    ------
    FileNotFoundError
        If `Image.csv` is missing.
    """
    folder = Path(folder)
    if not (folder / "Image.csv").exists():
        raise FileNotFoundError(f"No Image.csv in {folder}")
    objects = {
        path.stem: read_cellprofiler_csv(path)
        for path in sorted(folder.glob("*.csv"))
        if path.stem not in NON_OBJECT_TABLES and _is_object_table(path)
    }
    experiment_path = folder / "Experiment.csv"
    experiment = (
        pd.read_csv(experiment_path, dtype=str) if experiment_path.exists() else None
    )
    return Export(read_cellprofiler_csv(folder / "Image.csv"), objects, experiment)


def _is_object_table(path: Path) -> bool:
    header = pd.read_csv(path, nrows=0).columns
    return {"ImageNumber", "ObjectNumber"} <= set(header)


def write_export(export: Export, folder: str | Path) -> None:
    """Write an export with the same file layout CellProfiler uses.

    Parameters
    ----------
    export : Export
        Tables to write.
    folder : str or pathlib.Path
        Output folder, created if needed.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    export.image.to_csv(folder / "Image.csv", index=False)
    for name, table in export.objects.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    if export.experiment is not None:
        export.experiment.to_csv(folder / "Experiment.csv", index=False)


def merge_exports(exports: list[Export], image_keys: list[str] = IMAGE_KEYS) -> Export:
    """Merge exports of disjoint image sets and renumber `ImageNumber`.

    Images are sorted by `image_keys` and numbered from 1. Object tables keep
    their `ObjectNumber` and parent columns, which are scoped to one image.

    Parameters
    ----------
    exports : list of Export
        Exports to merge, for example one per field of view.
    image_keys : list of str
        Image table columns that identify a field of view.

    Returns
    -------
    Export
        The merged export. `Experiment.csv` is taken from the first export.

    Raises
    ------
    ValueError
        If no exports are given, the object tables differ between exports, an
        image key is duplicated, or the exports ran different pipelines.
    """
    if not exports:
        raise ValueError("No exports to merge")
    names = set(exports[0].objects)
    for export in exports[1:]:
        if set(export.objects) != names:
            raise ValueError(
                f"Object tables differ: {sorted(names)} vs {sorted(export.objects)}"
            )
    _check_same_pipeline(exports)

    images = pd.concat(
        [e.image.assign(_source=i) for i, e in enumerate(exports)], ignore_index=True
    )
    duplicated = images.duplicated(image_keys, keep=False)
    if duplicated.any():
        keys = images.loc[duplicated, image_keys].drop_duplicates()
        raise ValueError(f"Duplicate image keys:\n{keys.to_string(index=False)}")
    images = images.sort_values(image_keys, kind="stable").reset_index(drop=True)
    images["_new"] = range(1, len(images) + 1)
    number_map = images.set_index(["_source", "ImageNumber"])["_new"]

    objects = {}
    for name in exports[0].objects:
        table = pd.concat(
            [e.objects[name].assign(_source=i) for i, e in enumerate(exports)],
            ignore_index=True,
        )
        index = pd.MultiIndex.from_arrays([table["_source"], table["ImageNumber"]])
        table["ImageNumber"] = number_map.reindex(index).to_numpy()
        if table["ImageNumber"].isna().any():
            raise ValueError(f"{name} rows reference images missing from Image.csv")
        table["ImageNumber"] = table["ImageNumber"].astype(int)
        table = table.drop(columns="_source")
        objects[name] = table.sort_values(
            ["ImageNumber", "ObjectNumber"], kind="stable"
        ).reset_index(drop=True)

    image = images.assign(ImageNumber=images["_new"]).drop(columns=["_source", "_new"])
    return Export(image, objects, exports[0].experiment)


def _check_same_pipeline(exports: list[Export]) -> None:
    pipelines = {_pipeline_text(e) for e in exports if _pipeline_text(e) is not None}
    if len(pipelines) > 1:
        raise ValueError("Exports were produced by different pipelines")


def _pipeline_text(export: Export) -> str | None:
    if export.experiment is None:
        return None
    rows = export.experiment.loc[export.experiment["Key"] == "Pipeline_Pipeline"]
    return None if rows.empty else str(rows["Value"].iloc[0])


def validate_joins(export: Export, image_keys: list[str] = IMAGE_KEYS) -> JoinReport:
    """Check that image keys, object counts and parent links are consistent.

    Parameters
    ----------
    export : Export
        Export to check.
    image_keys : list of str
        Image table columns that identify a field of view.

    Returns
    -------
    JoinReport
        Table sizes and every problem found.
    """
    image = export.image
    report = JoinReport(
        n_images=len(image), n_objects={n: len(t) for n, t in export.objects.items()}
    )
    missing_keys = [k for k in image_keys if k not in image]
    if missing_keys:
        report.errors.append(f"Image.csv lacks key columns {missing_keys}")
    elif image.duplicated(image_keys).any():
        report.errors.append("Image keys are not unique")
    if image["ImageNumber"].duplicated().any():
        report.errors.append("ImageNumber is not unique in Image.csv")

    image_numbers = set(image["ImageNumber"])
    object_ids = {
        name: set(zip(t["ImageNumber"], t["ObjectNumber"], strict=True))
        for name, t in export.objects.items()
    }
    for name, table in export.objects.items():
        orphans = ~table["ImageNumber"].isin(image_numbers)
        if orphans.any():
            report.errors.append(f"{name}: {orphans.sum()} rows with unknown image")
        if table.duplicated(["ImageNumber", "ObjectNumber"]).any():
            report.errors.append(f"{name}: duplicate (ImageNumber, ObjectNumber)")
        count_column = f"Count_{name}"
        if count_column in image:
            counts = table.groupby("ImageNumber").size()
            expected = image.set_index("ImageNumber")[count_column]
            observed = counts.reindex(expected.index, fill_value=0)
            # An image set skipped by FlagImage ("Skip image set if flagged") has no
            # count and no rows; that is consistent, not a broken join.
            skipped = expected.isna() & (observed == 0)
            mismatched = ((observed != expected) & ~skipped).sum()
            if mismatched:
                report.errors.append(
                    f"{name}: row count differs from {count_column} "
                    f"in {mismatched} images"
                )
        for parent in object_ids:
            column = f"Parent_{parent}"
            if column not in table:
                continue
            linked = table[table[column] > 0]
            pairs = zip(linked["ImageNumber"], linked[column], strict=True)
            unknown = sum(p not in object_ids[parent] for p in pairs)
            if unknown:
                report.errors.append(
                    f"{name}: {unknown} rows point to a missing {parent} object"
                )
    return report
