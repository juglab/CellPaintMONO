"""cpg0036: our per-well profiles -> the authors' `_raw.csv` and `_norm.csv` files.

    conda run -n cpm-cpg0036 python examples/cpg0036/profiling/prepare_figure_inputs.py [PROFILES] [OUT]

1. Rename to the published aggregated_data layout (Cells_ / Cyto_ / Nuc_, published column order).
2. The authors' 1_Collect: inner join with the site's annotation -> `<OUT>/<series>/results/<date>_<SITE>_<line>_raw.csv`.
3. The authors' 2_Normalization (cell 7): mad_robustize on DMSO per batch and plate -> `..._norm.csv`.

The subsets have plate B1001 only (R1-R4), so 4 plates per site instead of 7 x 4.
"""

import os
import sys
from datetime import date

import pandas as pd
import pycytominer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "original_notebooks"))
import utility_functions as UTIL  # noqa: E402  (the authors' helpers)

ZENODO = "/project/cell_paint_mono/cpg0036-EU-OS-bioactives"
AGG = f"{ZENODO}/zenodo_13309566/aggregated_data"
ANNOT = f"{ZENODO}/zenodo_14776021/Profile_Analysis_Results/annotations"
PROFILES = sys.argv[1] if len(sys.argv) > 1 else "/project/cell_paint_mono/downstream_reproduction/cpg0036/profiles"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/project/cell_paint_mono/downstream_reproduction/cpg0036/three_way"
SERIES = ["original_subset", "microsplit_predicted_subset"]
# annotation file each site's 1_Collect notebook reads
SITES = {
    "FMP_HepG2": "2022-07-08_Annotation_Bioactives_HepG2.csv",
    "FMP_U2OS": "2023-05-23_Annotation_Bioactives_U2OS_Corrected.csv",
    "IMTM_HepG2": "2023-08-14_Annotation2_IMTM_HepG2.csv",
    "MEDINA_HepG2": "2023-11-28_Annotation_MEDINA_HepG2.csv",
    "USC_HepG2": "2023-11-28_Annotation_USC_HepG2.csv",
}
PREFIX = {"Cells_": "Cells_", "Cytoplasm_": "Cyto_", "Nuclei_": "Nuc_"}


def published_columns(site_line):
    folder = f"{AGG}/{site_line}"
    first = sorted(f for f in os.listdir(folder) if "B1001" in f)[0]
    return list(pd.read_csv(f"{folder}/{first}", nrows=0).columns)


def to_authors_layout(df, columns):
    rename = {}
    for col in df.columns:
        for ours, theirs in PREFIX.items():
            if col.startswith(ours):
                rename[col] = theirs + col[len(ours):]
    df = df.rename(columns=rename)
    plate_batch = df["Metadata_Plate"].astype(str).str.split("_", n=1, expand=True)
    df["Metadata_Plate"], df["Metadata_Batch"] = plate_batch[0], plate_batch[1]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SystemExit(f"{len(missing)} published columns missing from our profiles, e.g. {missing[:5]}")
    return df[columns]


def normalize_like_authors(data):
    """2_Normalization.ipynb cell 7, unchanged apart from looping over the batches/plates present."""
    features = UTIL.get_feature_vector(data)
    meta = list(set(data.columns) - set(features))
    normalized = []
    for (batch, plate), _ in data.groupby(["Metadata_Batch", "Metadata_Plate"], sort=True):
        normalized.append(pycytominer.normalize(
            profiles=data.loc[(data["Metadata_Batch"] == batch) & (data["Metadata_Plate"] == plate)],
            features=features,
            meta_features=meta,
            method="mad_robustize",
            samples="Metadata_EOS == 'DMSO'",
        ))
    return pd.concat(normalized).reset_index(drop=True)


def main():
    today = str(date.today())
    for series in SERIES:
        for site_line, annotation_file in SITES.items():
            columns = published_columns(site_line)
            base = f"{PROFILES}/profiling/{series}/{site_line}"
            if not os.path.isdir(base):
                print(f"{series} {site_line}: no profiles yet ({base})")
                continue
            plates = []
            agg_out = f"{OUT}/{series}/aggregated_data/{site_line}"
            os.makedirs(agg_out, exist_ok=True)
            for plate in sorted(os.listdir(base)):
                df = to_authors_layout(pd.read_csv(f"{base}/{plate}/{plate}.csv.gz"), columns)
                batch = df["Metadata_Batch"].iloc[0]
                df.to_csv(f"{agg_out}/{today}_{batch}_B1001_CP_Profiles_Aggregated.csv", index=False)
                plates.append(df)
            aggregated = pd.concat(plates, ignore_index=True)
            annotation = pd.read_csv(f"{ANNOT}/{annotation_file}")
            raw = pd.merge(annotation, aggregated, on=["Metadata_Batch", "Metadata_Plate", "Metadata_Well"], how="inner")
            results = f"{OUT}/{series}/results"
            os.makedirs(results, exist_ok=True)
            raw.to_csv(f"{results}/{today}_{site_line}_raw.csv", index=False)
            norm = normalize_like_authors(raw)
            norm.to_csv(f"{results}/{today}_{site_line}_norm.csv", index=False)
            print(f"{series} {site_line}: {len(plates)} plates, {len(aggregated)} wells, "
                  f"{len(raw)} annotated, median {int(raw['Metadata_Object_Count'].median())} cells per well")


if __name__ == "__main__":
    main()
