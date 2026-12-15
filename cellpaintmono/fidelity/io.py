"""Loading and aligning CellProfiler CSV outputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

IMAGE_ID = "image_id"
WELL_ID = "well_id"
TEXT_PREFIXES = ("MD5Digest_", "FileName_", "PathName_", "URL_")


def read_cellprofiler_csv(path: str | Path) -> pd.DataFrame:
    """Read a CellProfiler CSV export with its text columns kept as strings.

    Checksum columns look like floats with huge exponents and crash pandas 2.3 when parsed.
    """
    header = pd.read_csv(path, nrows=0).columns
    text = {column: str for column in header if column.startswith(TEXT_PREFIXES)}
    return pd.read_csv(path, dtype=text)


@dataclass
class CellProfilerRun:
    """One CellProfiler run: `Image.csv` and one table per compartment, each with `image_id` and `well_id`."""

    image: pd.DataFrame
    objects: dict[str, pd.DataFrame]


def make_id(df: pd.DataFrame, keys: list[str]) -> pd.Series:
    """Join key columns into ids of the form `value1_value2_...`."""
    return df[keys].astype(str).agg("_".join, axis=1)


def load_run(
    folder: str | Path,
    compartments: list[str],
    image_keys: list[str],
    well_keys: list[str],
) -> CellProfilerRun:
    """Load `Image.csv` and `<compartment>.csv` from a folder; raises ValueError if image ids are not unique."""
    folder = Path(folder)
    image = read_cellprofiler_csv(folder / "Image.csv")
    image[IMAGE_ID] = make_id(image, image_keys)
    image[WELL_ID] = make_id(image, well_keys)
    if image[IMAGE_ID].duplicated().any():
        raise ValueError(f"Image keys {image_keys} are not unique in {folder}")
    image_map = image.set_index("ImageNumber")[IMAGE_ID]
    well_map = image.set_index("ImageNumber")[WELL_ID]
    objects = {}
    for comp in compartments:
        df = read_cellprofiler_csv(folder / f"{comp}.csv")
        df[IMAGE_ID] = df["ImageNumber"].map(image_map)
        df[WELL_ID] = df["ImageNumber"].map(well_map)
        objects[comp] = df
    return CellProfilerRun(image=image, objects=objects)


def common_images(reference: CellProfilerRun, test: CellProfilerRun) -> list[str]:
    """Image ids present in both runs, in reference order; raises ValueError if there are none."""
    shared = set(test.image[IMAGE_ID])
    ids = [i for i in reference.image[IMAGE_ID] if i in shared]
    if not ids:
        raise ValueError("Reference and test runs share no image id")
    return ids


def restrict_to_images(run: CellProfilerRun, image_ids: list[str]) -> CellProfilerRun:
    """Copy of a run with only the given images, image table in the order of `image_ids`."""
    image = run.image.set_index(IMAGE_ID).loc[image_ids].reset_index()
    objects = {
        comp: df[df[IMAGE_ID].isin(image_ids)].reset_index(drop=True)
        for comp, df in run.objects.items()
    }
    return CellProfilerRun(image=image, objects=objects)


def well_labels(image: pd.DataFrame, well_column: str = "Metadata_Well") -> dict:
    """Well id to display label: the plate position if unique across plates, else the full well id."""
    wells = image.drop_duplicates(WELL_ID)
    if well_column in wells and wells[well_column].is_unique:
        return dict(zip(wells[WELL_ID], wells[well_column].astype(str), strict=True))
    return dict(zip(wells[WELL_ID], wells[WELL_ID], strict=True))
