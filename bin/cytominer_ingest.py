#!/usr/bin/env python
"""Write the merged CellProfiler CSVs of one plate as a cytominer-database style SQLite backend.

Table `Image` holds `TableNumber` plus the Image.csv columns; one table per compartment holds
`TableNumber`, `ImageNumber`, `ObjectNumber` and the other columns prefixed with the compartment
name. `TableNumber` is constant per plate. Python 3.7, pandas and numpy only.

Usage:
    cytominer_ingest.py --merged DIR --compartments Cells,Cytoplasm,Nuclei \
        --output PLATE.sqlite [--exclude excluded_fovs.csv] [--plate PLATE]
"""

import argparse
import os
import sqlite3

import pandas as pd

CHUNK = 20000
KEYS = ["ImageNumber", "ObjectNumber"]


def text_columns(path):
    """Read MD5/URL/path columns as text."""
    header = pd.read_csv(path, nrows=0).columns
    return {c: str for c in header if c.startswith(("MD5Digest_", "URL_", "PathName_", "FileName_"))}


def write_table(conn, name, path, rename, keep_images, table_number):
    first = True
    for chunk in pd.read_csv(path, chunksize=CHUNK, dtype=text_columns(path), low_memory=False):
        if keep_images is not None:
            chunk = chunk[chunk["ImageNumber"].isin(keep_images)]
        chunk = chunk.rename(columns=rename)
        chunk.insert(0, "TableNumber", table_number)
        chunk.to_sql(name, conn, if_exists="replace" if first else "append", index=False)
        first = False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--merged", required=True)
    parser.add_argument("--compartments", required=True, help="Comma-separated, as the CSV file names")
    parser.add_argument("--output", required=True)
    parser.add_argument("--exclude", help="CSV of FOVs to leave out: Metadata_Well, Metadata_Site or well, site[, plate_id]")
    parser.add_argument("--plate", help="Keep only this Metadata_Plate (merged folders may hold one plate only)")
    args = parser.parse_args()

    image_path = os.path.join(args.merged, "Image.csv")
    image = pd.read_csv(image_path, dtype=text_columns(image_path), low_memory=False)
    if args.plate:
        names = sorted(image["Metadata_Plate"].astype(str).unique())
        image = image[image["Metadata_Plate"].astype(str) == args.plate]
        if image.empty:
            raise SystemExit("--plate {}: no images with that Metadata_Plate (found: {})".format(args.plate, names))
    if args.exclude:
        excluded = pd.read_csv(args.exclude, dtype=str)
        # Our excluded_fovs.csv files name the columns plate_id / well / site.
        excluded = excluded.rename(columns={"well": "Metadata_Well", "site": "Metadata_Site"})
        if args.plate and "plate_id" in excluded.columns:
            excluded = excluded[excluded["plate_id"] == args.plate]
        excluded["Metadata_Site"] = excluded["Metadata_Site"].astype(float).astype(int).astype(str)
        key = ["Metadata_Well", "Metadata_Site"]
        excluded = excluded[key].astype(str).drop_duplicates()
        sites = image[key].copy()
        sites["Metadata_Site"] = sites["Metadata_Site"].astype(float).astype(int).astype(str)
        merged = sites.astype(str).merge(excluded, how="left", indicator=True)
        image = image[(merged["_merge"] == "left_only").values]
    if image["ImageNumber"].duplicated().any():
        raise SystemExit("ImageNumber is not unique in {}".format(image_path))
    keep = set(image["ImageNumber"])

    table_number = "1"
    if os.path.exists(args.output):
        os.remove(args.output)
    conn = sqlite3.connect(args.output)
    image.insert(0, "TableNumber", table_number)
    image.to_sql("Image", conn, index=False)
    for compartment in args.compartments.split(","):
        path = os.path.join(args.merged, compartment + ".csv")
        header = pd.read_csv(path, nrows=0).columns
        rename = {c: "{}_{}".format(compartment, c) for c in header if c not in KEYS}
        write_table(conn, compartment, path, rename, keep, table_number)
    conn.execute("CREATE INDEX image_idx ON Image (TableNumber, ImageNumber)")
    for compartment in args.compartments.split(","):
        conn.execute("CREATE INDEX {0}_idx ON {0} (TableNumber, ImageNumber)".format(compartment))
    conn.commit()
    conn.close()


if __name__ == "__main__":
    main()
