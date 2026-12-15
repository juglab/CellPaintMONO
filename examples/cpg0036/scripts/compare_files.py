"""Compare the CSV files our working copies wrote with the authors' published ones.

Ours:      /project/cell_paint_mono/downstream_reproduction/cpg0036/original_full/{results,revision_results}/
Published: Zenodo 14776021 Profile_Analysis_Results/{results,revision_results}/
Files are matched by name without the leading date (the newest published file of that name).
For each pair: shape, columns, metadata values, and the largest numeric difference.
Usage: python compare_files.py [name-substring ...]   (run with the cpm-cpg0036 env)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OURS = Path("/project/cell_paint_mono/downstream_reproduction/cpg0036/original_full")
PUB = Path("/project/cell_paint_mono/cpg0036-EU-OS-bioactives/zenodo_14776021/Profile_Analysis_Results")


def strip_date(name):
    return re.sub(r"^\d{4}-\d{2}-\d{2}_", "", name)


def newest_published(folder, stem):
    cands = sorted(p for p in (PUB / folder).rglob("*.csv") if strip_date(p.name) == stem and not p.name.startswith("."))
    return cands[-1] if cands else None


def compare(ours, pub):
    a = pd.read_csv(ours, low_memory=False)
    b = pd.read_csv(pub, low_memory=False)
    res = {"ours_shape": a.shape, "pub_shape": b.shape}
    ca, cb = list(a.columns), list(b.columns)
    res["cols_same_order"] = ca == cb
    res["only_ours"] = [c for c in ca if c not in cb][:5]
    res["only_pub"] = [c for c in cb if c not in ca][:5]
    common = [c for c in ca if c in cb]
    if a.shape[0] != b.shape[0]:
        return res
    num = [c for c in common if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])
           and not c.startswith("Metadata_")]
    meta = [c for c in common if c not in num]
    if meta:
        ka = a[meta].astype(str).agg("|".join, axis=1)
        kb = b[meta].astype(str).agg("|".join, axis=1)
        if not (ka.values == kb.values).all():
            if sorted(ka) == sorted(kb) and ka.is_unique:
                b = b.set_index(kb).loc[ka.values].reset_index(drop=True)
                res["rows_reordered"] = True
            else:
                res["meta_rows_differ"] = int((ka.values != kb.values).sum())
                return res
    if num:
        x = a[num].to_numpy(float)
        y = b[num].to_numpy(float)
        nan_mismatch = int((np.isnan(x) != np.isnan(y)).sum())
        d = np.abs(x - y)
        d[np.isnan(x) & np.isnan(y)] = 0
        scale = np.maximum(np.abs(y), 1e-12)
        rel = d / scale
        res["n_num_cols"] = len(num)
        res["nan_mismatch"] = nan_mismatch
        res["max_abs_diff"] = float(np.nanmax(d)) if d.size else 0.0
        res["n_cells_rel_gt_1e-6"] = int(np.nansum(rel > 1e-6))
        res["n_cells"] = int(d.size)
    return res


if __name__ == "__main__":
    pats = sys.argv[1:]
    for folder in ("results", "revision_results"):
        for ours in sorted((OURS / folder).rglob("*.csv")):
            stem = strip_date(ours.name)
            if pats and not any(p in ours.name for p in pats):
                continue
            pub = newest_published(folder, stem)
            if pub is None:
                print(f"{folder}/{ours.name}: no published file of that name")
                continue
            print(f"{folder}/{ours.name} vs {pub.relative_to(PUB)}: {compare(ours, pub)}", flush=True)
