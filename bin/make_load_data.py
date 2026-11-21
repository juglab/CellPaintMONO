#!/usr/bin/env python3
"""Write a CellProfiler LoadData CSV for the fields of view staged in one task.

Runs inside the CellProfiler container, so it uses the standard library only.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def build_rows(
    fovs: list[dict[str, str]],
    channels: list[str],
    image_dir: Path,
    illum_dir: Path | None = None,
) -> list[dict[str, str]]:
    """Build LoadData rows with absolute paths to the staged files.

    Parameters
    ----------
    fovs : list of dict of str to str
        One entry per field of view with `batch`, `plate`, `well`, `site` and one
        file name per channel.
    channels : list of str
        Channel names; images are loaded as `Orig<channel>`.
    image_dir : pathlib.Path
        Folder holding the staged images.
    illum_dir : pathlib.Path or None
        Folder holding `<plate>_Illum<channel>.npy` files. No illumination
        columns are written when None.

    Returns
    -------
    list of dict of str to str
        LoadData rows.

    Raises
    ------
    FileNotFoundError
        If a referenced image or illumination file is not staged.
    """
    rows = []
    for fov in fovs:
        row = {
            "Metadata_Plate": fov["plate"],
            "Metadata_Well": fov["well"],
            "Metadata_Site": fov["site"],
            "Metadata_Batch": fov["batch"],
        }
        for channel in channels:
            _require(image_dir / fov[channel])
            row[f"PathName_Orig{channel}"] = str(image_dir)
            row[f"FileName_Orig{channel}"] = fov[channel]
        if illum_dir is not None:
            for channel in channels:
                name = f"{fov['plate']}_Illum{channel}.npy"
                _require(illum_dir / name)
                row[f"PathName_Illum{channel}"] = str(illum_dir)
                row[f"FileName_Illum{channel}"] = name
        rows.append(row)
    return rows


def _require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Staged file missing: {path}")


def main() -> None:
    """Parse arguments and write the LoadData CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fovs", required=True, type=Path, help="Task FOV table")
    parser.add_argument("--channels", required=True, help="Comma-separated channels")
    parser.add_argument("--image_dir", required=True, type=Path)
    parser.add_argument("--illum_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    with args.fovs.open(newline="") as f:
        fovs = list(csv.DictReader(f))
    rows = build_rows(
        fovs,
        args.channels.split(","),
        args.image_dir.resolve(),
        args.illum_dir.resolve() if args.illum_dir else None,
    )
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
