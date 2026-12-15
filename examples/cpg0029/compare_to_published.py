"""Largest difference per column between the A3 re-run CSVs and the authors' published CSVs (cpg0029).

Run:  conda run -n cpm-cpg0029 python compare_to_published.py
"""
import glob
import os

import numpy as np
import pandas as pd

OUT = "/project/cell_paint_mono/downstream_reproduction/cpg0029/original_full"
REPO = "/project/cell_paint_mono/2022_09_07_New_phenotypic_dye_testing_CDoT_Broad_Analysis"
PUB = f"{REPO}/copairs_csv/UpdatedCopairsVersion"

NUM_RESULT = ["average_precision", "n_pos_pairs", "n_total_pairs"]
NUM_AGG = ["mean_average_precision", "p_value", "corrected_p_value"]
BOOL_AGG = ["below_p", "below_corrected_p"]


def read(path):
    return pd.read_csv(path, index_col=0)


def compare(ours_path, pub_path):
    o, p = read(ours_path), read(pub_path)
    if "mean_average_precision" in o.columns:
        key = "Metadata_broad_sample"
        m = o.merge(p, on=key, suffixes=("_o", "_p"), how="outer", indicator=True)
        info = {"rows_ours": len(o), "rows_pub": len(p), "unmatched": int((m["_merge"] != "both").sum())}
        for c in NUM_AGG:
            info[c] = float(np.nanmax(np.abs(m[c + "_o"] - m[c + "_p"])))
        for c in BOOL_AGG:
            info[c + "_disagree"] = int((m[c + "_o"] != m[c + "_p"]).sum())
    else:
        info = {"rows_ours": len(o), "rows_pub": len(p)}
        if len(o) == len(p):
            for c in NUM_RESULT:
                if c in o and c in p:
                    info[c] = float(np.nanmax(np.abs(o[c].values - p[c].values)))
            info["nan_ap_ours"] = int(o["average_precision"].isna().sum())
            info["nan_ap_pub"] = int(p["average_precision"].isna().sum())
    return info


def main():
    rows = []
    for ours in sorted(glob.glob(f"{OUT}/**/*_mAP_*.csv", recursive=True)):
        rel = os.path.relpath(ours, OUT)
        bn = os.path.basename(ours)
        sub = "EarlyTimePointProfiles/" if "EarlyTimePointProfiles" in ours else ""
        pub = f"{PUB}/{sub}{bn}"
        if not os.path.exists(pub):
            rows.append({"file": rel, "status": "no published file of that name"})
            continue
        rows.append({"file": rel, **compare(ours, pub)})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 120)
    print(df.to_string())
    df.to_csv(f"{OUT}/comparison_to_published.csv", index=False)


if __name__ == "__main__":
    main()
