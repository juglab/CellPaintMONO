"""cpg0039: the authors' steps after per-plate normalisation, on the two subset series.

    conda run -n cpm-cpg0039 python examples/cpg0039/profiling/prepare_figure_inputs.py

Needs the authors' environment (pycytominer 0.2.0, their pyComBat). Input: the PROFILING output
`<PROFILES>/<agnp|dili>/profiling/<series>/<batch>/<plate>/<plate>_normalized_negcon.csv.gz`.
Output per series under `<OUT>/<series>/`, with the authors' file names so their notebooks read
them unchanged: join the plates (published order; DILI: the wells, row order and metadata of the
published joined table), the authors' feature selection, then pyComBat by plate.

Only the three 2022 plates have images, so the DILI subsets have 3 plates where the published file
has 5. A well with no cells in a series has no profile there and is left out (reported).
"""

import os
import sys

import pandas as pd
import pycytominer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "original_notebooks"))
from scripts_notebooks_fossa.pycombat_umap import combat_util  # noqa: E402  (the authors' helper)
sys.path.insert(0, os.path.join(HERE, ".."))
import three_way_cpg0039 as tw  # noqa: E402  (AgNP plate 211008 controls, deviation D-39-1)

PUB = "/project/cell_paint_mono/cpg0039-garcia-fossa-livecellpainting/unicamp/workspace/profiles"
PROFILES = "/project/cell_paint_mono/downstream_reproduction/cpg0039/profiles"
OUT = "/project/cell_paint_mono/downstream_reproduction/cpg0039/three_way"
SERIES = ["original_subset", "microsplit_predicted_subset"]
OPS = ["correlation_threshold", "variance_threshold", "drop_na_columns", "drop_outliers"]


def normalized(which, series, batch, plates):
    frames = []
    for plate in plates:
        path = f"{PROFILES}/{which}/profiling/{series}/{batch}/{plate}/{plate}_normalized_negcon.csv.gz"
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)


def select_and_correct(df, out_stem):
    """The authors' feature selection (cell 28), then pyComBat by plate (rows grouped by plate)."""
    selected = pycytominer.feature_select(df, operation=OPS, outlier_cutoff=500)
    # pyComBat refuses blanks. drop_na_columns allows 5 % blanks, so a feature blank in a few wells
    # survives selection: e.g. 11 vesicle Zernike features of DILI etoposide B9/B10 of 220607 in
    # Original (subset) (no cell there had every vesicle's Zernike value; the wells do have
    # vesicles). Those features are left out here, keeping all wells.
    feats = [c for c in selected.columns if c.startswith(("Cells_", "Cytoplasm_", "Nuclei_"))]
    blank = [c for c in feats if selected[c].isna().any()]
    if blank:
        pd.DataFrame({"feature": blank, "wells_blank": [int(selected[c].isna().sum()) for c in blank]}).to_csv(
            out_stem + "_blank_features.csv", index=False)
        print(f"  {len(blank)} features blank in some well, left out before pyComBat")
        selected = selected.drop(columns=blank)
    selected.to_csv(out_stem + ".csv")
    corrected = combat_util.pycombat_generator(selected.copy(), well_column="Metadata_Well",
                                               batch_column="Metadata_Plate")
    corrected.to_csv(out_stem + "_pycombat.csv")
    n = len([c for c in selected.columns if c.startswith(("Cells_", "Cytoplasm_", "Nuclei_"))])
    return n


def agnp(series):
    pub = pd.read_csv(f"{PUB}/2021_10_08_AgNPViability/2_FeatSelect_negconNonTrAndAgNP.csv", usecols=["Metadata_Plate"])
    plates = list(dict.fromkeys(pub["Metadata_Plate"]))
    # Deviation D-39-1: plate 211008 normalised to its Non-treated + lowest-Ag100 wells
    df = pd.concat([tw.agnp_normalized(series, p) for p in plates], ignore_index=True)
    out = f"{OUT}/{series}/2021_10_08_AgNPViability"
    os.makedirs(out, exist_ok=True)
    n = select_and_correct(df, f"{out}/2_FeatSelect_negconNonTrAndAgNP")
    print(f"{series} AgNP: {len(df)} wells, {n} features kept")


def dili(series):
    con = pd.read_csv(f"{PUB}/2022_06_07_DILI/concatenate/2023_2022_DILI_normalized_to_negcon.csv")
    plates = ["220607_092050_Plate_1", "220608_152238_Plate_1", "220617_090443_Plate_1"]
    meta_cols = [c for c in con.columns if c.startswith("Metadata_")]
    wanted = con.loc[con["Metadata_Plate"].isin(plates), meta_cols].reset_index(drop=True)
    df = normalized("dili", series, "2022_06_07_DILI", plates)
    features = [c for c in df.columns if not c.startswith("Metadata_")]
    joined = wanted.merge(df[["Metadata_Plate", "Metadata_Well"] + features],
                          on=["Metadata_Plate", "Metadata_Well"], how="left", indicator=True)
    missing = joined[joined["_merge"] == "left_only"][["Metadata_Plate", "Metadata_Well", "Metadata_compound"]]
    if len(missing):
        print(f"{series} DILI: {len(missing)} figure wells have no profile (no cells):\n{missing.to_string(index=False)}")
    joined = joined[joined["_merge"] == "both"].drop(columns="_merge")[meta_cols + features]
    out = f"{OUT}/{series}/2022_06_07_DILI/concatenate"
    os.makedirs(out, exist_ok=True)
    joined.to_csv(f"{out}/2023_2022_DILI_normalized_to_negcon.csv")
    n = select_and_correct(joined, f"{out}/2023_2022_DILI_normalized_to_negcon_feature_selected")
    print(f"{series} DILI: {len(joined)} wells, {n} features kept")


if __name__ == "__main__":
    for series in SERIES:
        agnp(series)
        dili(series)
