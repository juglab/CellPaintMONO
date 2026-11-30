"""Compare the A / B / C series of run_check.py and write summary tables.

    python3 compare.py [--out DIR]

A = original uint16 + biological_channels/, B = float32 copy of the same pixels + float32/,
C = MicroSplit mmse prediction + float32/ (see run_check.py). Reads the merged exports
<out>/runs/<case>/{A,B,C}/merged/ and writes to <out>/summary/:

  illum.csv          per illumination function: max relative difference A vs B
  feature_diffs.csv  per case, table and feature: relative difference A vs B
                     (|a - b| / max(|a|, |b|), per object; 0 when both are 0)
  families.csv       the same pooled by feature family (Costes split from other Correlation)
  counts.csv         objects per FOV and object type for A, B and C
  intensity.csv      per FOV and channel: mean over cells of the per-cell mean intensity, A, B, C
  columns.csv        per case and table: columns only in A or only in B, after removing
                     the expected loader / module-number differences
  summary.txt        the main numbers
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

OUT = "/project/cell_paint_mono/cellpaintmono/workflow_tests/float32_pipeline_check"
SERIES = ("A", "B", "C")
# Not features: identifiers, loader metadata, timings, counts (compared separately).
NOT_FEATURES = ("ImageNumber", "ObjectNumber", "Metadata_", "FileName_", "PathName_", "URL_",
                "MD5Digest_", "Scaling_", "Height_", "Width_", "Series_", "Frame_", "Group_",
                "ExecutionTime_", "ModuleError_", "Count_", "Parent_", "Children_", "Number_Object_Number",
                "ImageQuality_Scaling")
THRESHOLD = 1e-3


def is_feature(column):
    return not column.startswith(NOT_FEATURES)


def family(column):
    if column.startswith("Correlation_Costes"):
        return "Correlation (Costes)"
    if column.startswith("Correlation_"):
        return "Correlation (other)"
    return column.split("_")[0]


def read(base, key, table):
    path = os.path.join(base, key, "merged", table)
    return pd.read_csv(path, low_memory=False) if os.path.exists(path) else None


def relative_difference(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = np.maximum(np.abs(a), np.abs(b))
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.where(scale > 0, np.abs(a - b) / scale, 0.0)
    rel[(a == b) | (np.isnan(a) & np.isnan(b))] = 0.0  # equal, also both inf (e.g. FormFactor of 1-pixel objects)
    rel[np.isnan(a) ^ np.isnan(b)] = np.nan  # NaN in one series only: reported separately
    return rel


def normalise(column):
    """Column name with the expected A/B differences removed: float32 loader names; timing and
    error columns per module (B has extra ImageMath modules and shifted module numbers) -> ""."""
    if column.startswith(("ExecutionTime_", "ModuleError_")):
        return ""
    return column.replace("Float32", "")


def cases(out):
    """Cases whose three series are merged; the others are reported and skipped."""
    done = []
    for d in sorted(glob.glob(os.path.join(out, "runs", "*"))):
        if all(os.path.exists(os.path.join(d, k, "merged", "DONE")) for k in SERIES):
            done.append(os.path.basename(d))
        elif os.path.isdir(d):
            print("not finished, skipped:", os.path.basename(d))
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    summary_dir = os.path.join(args.out, "summary")
    os.makedirs(summary_dir, exist_ok=True)

    illum, diffs, counts, intensity, columns = [], [], [], [], []
    done = cases(args.out)
    for case in done:
        base = os.path.join(args.out, "runs", case)
        for fa in sorted(glob.glob(os.path.join(base, "A", "illum", "*.npy"))):
            a, b = np.load(fa), np.load(fa.replace("/A/illum/", "/B/illum/"))
            illum.append(dict(case=case, function=os.path.basename(fa), shape="x".join(map(str, a.shape)),
                              max_rel_diff=float(np.nanmax(relative_difference(a, b)))))
        tables = sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, "A", "merged", "*.csv")))
        for table in tables:
            if table in ("Experiment.csv",) or "relationships" in table.lower():
                continue
            frames = {k: read(base, k, table) for k in SERIES}
            a, b = frames["A"], frames["B"]
            ca, cb = {normalise(c) for c in a.columns} - {""}, {normalise(c) for c in b.columns} - {""}
            columns.append(dict(case=case, table=table, only_A=" ".join(sorted(ca - cb)),
                                only_B=" ".join(sorted(cb - ca))))
            obj = table[:-4]
            if table == "Image.csv":
                for k, df in frames.items():
                    for _, row in df.iterrows():
                        fov = "{}_s{}".format(row["Metadata_Well"], row["Metadata_Site"])
                        for c in df.columns:
                            if c.startswith("Count_"):
                                counts.append(dict(case=case, series=k, fov=fov, object=c[6:], count=row[c]))
            if table == "Cells.csv":
                # Mean over cells of each channel's per-cell mean intensity, per FOV.
                fovs = read(base, "A", "Image.csv")[["ImageNumber", "Metadata_Well", "Metadata_Site"]]
                means = [c for c in a.columns if c.startswith("Intensity_MeanIntensity_")]
                per = {k: df.groupby("ImageNumber")[means].mean() for k, df in frames.items()}
                for _, f in fovs.iterrows():
                    for c in means:
                        get = lambda k: per[k][c].get(f.ImageNumber, np.nan)
                        intensity.append(dict(case=case, fov="{}_s{}".format(f.Metadata_Well, f.Metadata_Site),
                                              channel=c[len("Intensity_MeanIntensity_"):],
                                              A=get("A"), B=get("B"), C=get("C")))
            if len(a) != len(b):
                diffs.append(dict(case=case, table=table, feature="(row count differs)", family="", n=0))
                continue
            key = ["ImageNumber", "ObjectNumber"] if "ObjectNumber" in a.columns else ["ImageNumber"]
            a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
            for c in a.columns:
                if not is_feature(c) or c not in b.columns or not np.issubdtype(a[c].dtype, np.number):
                    continue
                rel = relative_difference(a[c], b[c])
                finite = rel[~np.isnan(rel)]
                diffs.append(dict(case=case, table=obj, feature=c, family=family(c), n=len(rel),
                                  n_nan_one_side=int(np.isnan(rel).sum()),
                                  max_rel_diff=float(finite.max()) if len(finite) else np.nan,
                                  median_rel_diff=float(np.median(finite)) if len(finite) else np.nan,
                                  n_over_threshold=int((finite > THRESHOLD).sum())))

    illum, diffs = pd.DataFrame(illum), pd.DataFrame(diffs)
    counts, intensity, columns = pd.DataFrame(counts), pd.DataFrame(intensity), pd.DataFrame(columns)
    diffs = diffs[diffs["n"] > 0]
    fam = (diffs.groupby("family")
           .agg(features=("feature", "nunique"), values=("n", "sum"),
                values_over_threshold=("n_over_threshold", "sum"), max_rel_diff=("max_rel_diff", "max"))
           .reset_index())
    fam["fraction_over_threshold"] = fam["values_over_threshold"] / fam["values"]
    fam = fam.sort_values("fraction_over_threshold", ascending=False)
    for name, df in (("illum", illum), ("feature_diffs", diffs), ("families", fam), ("counts", counts),
                     ("intensity", intensity), ("columns", columns)):
        df.to_csv(os.path.join(summary_dir, name + ".csv"), index=False)

    # Text summary
    lines = ["A vs B (rescaling check) and C vs A (predictions), threshold {:g} relative".format(THRESHOLD), ""]
    wide = counts.pivot_table(index=["case", "fov", "object"], columns="series", values="count").reset_index()
    for case in done:
        il = illum[illum.case == case]
        d = diffs[diffs.case == case]
        w = wide[wide.case == case]
        col = columns[columns.case == case]
        lines.append("== " + case)
        lines.append("  illumination functions: {}, max rel diff {:.1e}".format(len(il), il.max_rel_diff.max()))
        lines.append("  object counts A == B in every FOV and object type: {}".format(bool((w.A == w.B).all())))
        ab = d.groupby("table").agg(values=("n", "sum"), over=("n_over_threshold", "sum"), mx=("max_rel_diff", "max"),
                                    nan1=("n_nan_one_side", "sum"))
        for table, r in ab.iterrows():
            lines.append("  {:<12} values {:>8}  > threshold {:>5} ({:.3%})  max {:.1e}  NaN in one series {}".format(
                table, int(r["values"]), int(r.over), r.over / r["values"], r.mx, int(r.nan1)))
        worst = d[d.n_over_threshold > 0].sort_values("n_over_threshold", ascending=False).head(5)
        if len(worst):
            lines.append("  most affected: " + ", ".join("{}:{} ({})".format(r.table, r.feature, r.n_over_threshold)
                                                        for r in worst.itertuples()))
        unexpected = col[(col.only_A != "") | (col.only_B != "")]
        lines.append("  columns A vs B identical after loader renames: {}".format(len(unexpected) == 0))
        for r in unexpected.itertuples():
            lines.append("    {} only A: {} | only B: {}".format(r.table, r.only_A, r.only_B))
        for obj in sorted(w.object.unique()):
            r = w[w.object == obj]
            lines.append("  {:<22} A {}  B {}  C {}".format(obj, r.A.astype(int).tolist(), r.B.astype(int).tolist(),
                                                              r.C.astype(int).tolist()))
        lines.append("")
    lines.append("Feature families (all cases pooled):")
    for r in fam.itertuples():
        lines.append("  {:<22} features {:>4}  values {:>9}  > threshold {:>6} ({:.3%})  max {:.2g}".format(
            r.family, r.features, r.values, r.values_over_threshold, r.fraction_over_threshold, r.max_rel_diff))
    ratio = intensity.C / intensity.A
    lines += ["", "C / A mean intensity per FOV and channel: median {:.3f}, range {:.3f} to {:.3f} (n = {})".format(
        ratio.median(), ratio.min(), ratio.max(), len(ratio))]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(summary_dir, "summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
