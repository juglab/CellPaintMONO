"""Which pycytominer version reproduces the published feature-selected cpg0039 profiles?

Runs the authors' feature-selection call (2_AggAnnNormFeat.ipynb cell 28: correlation_threshold,
variance_threshold, drop_na_columns, drop_outliers, outlier_cutoff=500) on every published
*normalized* (not yet selected) profile that has a published selected counterpart, and compares
the kept feature list with the published one.

Run once per environment:
  conda run -n cpm-cpg0039        python feature_select_version_check.py   # pycytominer 0.2.0
  conda run -n cpm-cpg0039-1.0.1  python feature_select_version_check.py   # pycytominer 1.0.1
Writes /project/cell_paint_mono/downstream_reproduction/cpg0039/original_full/checks/feature_select_pycytominer_<version>.csv
"""
import os

import numpy as np
import pandas as pd
import pycytominer
from importlib.metadata import version
VER = version("pycytominer")

P = "/project/cell_paint_mono/cpg0039-garcia-fossa-livecellpainting/unicamp/workspace/profiles"
OUT = "/project/cell_paint_mono/downstream_reproduction/cpg0039/original_full/checks"
PAIRS = [  # (normalized input, published feature-selected file)
    ("2022_06_07_DILI/2022_06_07_DILI_normalized_negcon.csv",
     "2022_06_07_DILI/2022_06_07_DILI_agg_median_normalized_negcon_feature_select.csv"),
    ("2022_06_07_DILI/2022_06_07_DILI_normalized.csv",
     "2022_06_07_DILI/2022_06_07_DILI_agg_median_normalized_feature_select.csv"),
    ("2022_06_07_DILI/2023_newbatch_DILI_normalized_negcon.csv",
     "2022_06_07_DILI/2023_new_batch_DILI_normalized_negcon_feature_select.csv"),
    ("2022_06_07_DILI/2023_newbatch_DILI_normalized.csv",
     "2022_06_07_DILI/2023_new_batch_DILI_normalized_feature_select.csv"),
    ("2022_06_07_DILI/concatenate/2023_2022_DILI_normalized_to_negcon.csv",
     "2022_06_07_DILI/concatenate/2023_2022_DILI_normalized_to_negcon_feature_selected.csv"),
    ("2022_03_24_Acidification_AO/2022_03_24_Acidification_AO_normalized_negcon.csv",
     "2022_03_24_Acidification_AO/2022_03_24_Acidification_AO_normalized_negcon_feature_select.csv"),
    ("2022_03_24_Acidification_AO/2022_03_24_Acidification_AO_normalized.csv",
     "2022_03_24_Acidification_AO/2022_03_24_Acidification_AO_normalized_feature_select.csv"),
    ("2022_03_24_Acidification_LT/2022_03_24_Acidification_LT_normalized.csv",
     "2022_03_24_Acidification_LT/2022_03_24_Acidification_LT_normalized_feature_select.csv"),
]
OPS = ["correlation_threshold", "variance_threshold", "drop_na_columns", "drop_outliers"]


def feats(df):
    return [c for c in df.columns if c.startswith(("Cells_", "Cytoplasm_", "Nuclei_"))]


rows = []
for inp, pub in PAIRS:
    a, b = pd.read_csv(f"{P}/{inp}"), pd.read_csv(f"{P}/{pub}")
    sel = pycytominer.feature_select(a, operation=OPS, outlier_cutoff=500)
    ours, theirs = set(feats(sel)), set(feats(b))
    same_values = None
    if ours == theirs:
        key = ["Metadata_Plate", "Metadata_Well"]
        m = sel.merge(b, on=key, suffixes=("", "_pub"))
        f = sorted(ours)
        same_values = float(np.nanmax(np.abs(m[f].to_numpy(float) - m[[x + "_pub" for x in f]].to_numpy(float))))
    rows.append({"pycytominer": VER, "input": inp, "published": pub,
                 "n_input_features": len(feats(a)), "n_published": len(theirs), "n_ours": len(ours),
                 "only_ours": len(ours - theirs), "only_published": len(theirs - ours),
                 "identical_list": ours == theirs, "max_abs_value_diff": same_values})
    print(rows[-1], flush=True)

os.makedirs(OUT, exist_ok=True)
pd.DataFrame(rows).to_csv(f"{OUT}/feature_select_pycytominer_{VER}.csv", index=False)
