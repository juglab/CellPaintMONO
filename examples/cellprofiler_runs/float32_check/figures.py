"""Figures for the float32 pipeline check (after run_check.py and compare.py).

    python3 figures.py [--out DIR]

Writes PNG and PDF to <out>/figures/:
  1_a_vs_b_features   per case: every feature value of A vs B (per-feature z-scores), hexbin
  2_a_vs_b_families   share of values differing by more than 1e-3 per feature family
  3_object_counts     objects per FOV (Nuclei, Cells) for A, B and C
  4_a_vs_c_intensity  per experiment: mean intensity per FOV and channel, C vs A
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from compare import OUT, THRESHOLD, cases, is_feature, read  # noqa: E402

# Validated categorical slots (blue, orange, aqua; all-pairs CVD check passes). Light theme.
SERIES_COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
SERIES_LABELS = {"A": "A original (uint16)", "B": "B float32 copy", "C": "C MicroSplit mmse"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 9, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
})


def save(fig, out, name):
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, "figures", "{}.{}".format(name, ext)), bbox_inches="tight")
    plt.close(fig)


def paired_values(base):
    """All per-object and per-image feature values of A and B as z-scores per feature (A's mean/sd)."""
    xs, ys = [], []
    for path in sorted(glob.glob(os.path.join(base, "A", "merged", "*.csv"))):
        table = os.path.basename(path)
        if table == "Experiment.csv" or "relationships" in table.lower():
            continue
        a, b = read(base, "A", table), read(base, "B", table)
        if len(a) != len(b):
            continue
        key = ["ImageNumber", "ObjectNumber"] if "ObjectNumber" in a.columns else ["ImageNumber"]
        a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
        for c in a.columns:
            if is_feature(c) and c in b.columns and np.issubdtype(a[c].dtype, np.number):
                va, vb = a[c].to_numpy(float), b[c].to_numpy(float)
                sd = np.nanstd(va)
                if not np.isfinite(sd) or sd == 0:
                    continue
                ok = np.isfinite(va) & np.isfinite(vb)
                xs.append((va[ok] - np.nanmean(va)) / sd)
                ys.append((vb[ok] - np.nanmean(va)) / sd)
    return np.concatenate(xs), np.concatenate(ys)


def fig_scatter(out, diffs):
    names = cases(out)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8), sharex=True, sharey=True)
    for ax, case in zip(axes.flat, names):
        x, y = paired_values(os.path.join(out, "runs", case))
        lim = 6
        keep = (np.abs(x) < lim) & (np.abs(y) < lim)
        hb = ax.hexbin(x[keep], y[keep], gridsize=60, bins="log", cmap="Blues", mincnt=1, linewidths=0)
        ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.8, ls="--")
        d = diffs[diffs.case == case]
        share = d.n_over_threshold.sum() / d.n.sum()
        n = int(d.n.sum())
        ax.set_title("{}\n{:.3f}% of {} differ".format(case, 100 * share,
                                                    "{:.1f}M".format(n / 1e6) if n >= 1e6 else "{:,}k".format(n // 1000)),
                     fontsize=8.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    fig.supxlabel("A: original uint16, value as z-score per feature", color=INK2, fontsize=9)
    fig.supylabel("B: float32 copy, same z-score", color=INK2, fontsize=9)
    cb = fig.colorbar(hb, ax=axes, shrink=0.7, pad=0.02)
    cb.set_label("values per hexagon", color=INK2)
    fig.suptitle("A vs B: same pixels, uint16 path vs float32 + ImageMath path. Panel titles: share of values "
                 "differing by more than 0.1%. Dashed: identity", color=INK, x=0.45, fontsize=9)
    save(fig, out, "1_a_vs_b_features")


def fig_families(out, fam):
    fam = fam.sort_values("fraction_over_threshold")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(fam) + 1.2))
    colors = [SERIES_COLORS["B"] if f == "Correlation (Costes)" else SERIES_COLORS["A"] for f in fam.family]
    y = np.arange(len(fam))
    ax.barh(y, 100 * fam.fraction_over_threshold, color=colors, height=0.6)
    for yi, r in zip(y, fam.itertuples()):
        ax.text(100 * r.fraction_over_threshold, yi, "  {:.3f}% of {:,}".format(100 * r.fraction_over_threshold, r.values),
                va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(fam.family)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(100 * fam.fraction_over_threshold.max() * 1.45, 0.1))
    ax.set_xlabel("values with relative difference A vs B > {:g} (%)".format(THRESHOLD))
    ax.set_title("A vs B by feature family, all 8 cases pooled. Costes colocalization is the only outlier", loc="left")
    save(fig, out, "2_a_vs_b_families")


def fig_counts(out, counts):
    names = cases(out)
    counts = counts[counts.object.isin(["Nuclei", "Cells"])]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.4))
    width = 0.26
    for ax, case in zip(axes.flat, names):
        c = counts[counts.case == case]
        groups = [(f, o) for f in sorted(c.fov.unique()) for o in ("Nuclei", "Cells")]
        x = np.arange(len(groups))
        for i, k in enumerate("ABC"):
            vals = [c[(c.series == k) & (c.fov == f) & (c.object == o)]["count"].sum() for f, o in groups]
            ax.bar(x + (i - 1) * (width + 0.02), vals, width, color=SERIES_COLORS[k], label=SERIES_LABELS[k])
        ax.set_xticks(x)
        ax.set_xticklabels(["{}\n{}".format(f, o) for f, o in groups], fontsize=7)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
        ax.grid(axis="x", visible=False)
        ax.set_title(case)
    for ax in axes[:, 0]:
        ax.set_ylabel("objects per FOV")
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Object counts per FOV: A and B identical, C (predictions) close", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, out, "3_object_counts")


def fig_intensity(out, intensity, fovs):
    raw = {}
    for r in fovs.itertuples():
        for ch in str(r.raw_channels).split(","):
            if ch and ch != "nan":
                raw.setdefault(r.case, set()).add(ch.replace("Orig", ""))
    intensity = intensity.copy()
    intensity["experiment"] = intensity.case.str.split("_").str[0]
    intensity["raw"] = [ch in raw.get(case, set()) for case, ch in zip(intensity.case, intensity.channel)]
    exps = sorted(intensity.experiment.unique())
    fig, axes = plt.subplots(1, len(exps), figsize=(3.0 * len(exps), 3.4))
    for ax, exp in zip(np.atleast_1d(axes), exps):
        d = intensity[intensity.experiment == exp]
        pred, rawd = d[~d.raw], d[d.raw]
        ax.scatter(pred.A, pred.C, s=22, color=SERIES_COLORS["A"], edgecolor="white", linewidth=0.6,
                   label="predicted channel", zorder=3)
        if len(rawd):
            ax.scatter(rawd.A, rawd.C, s=22, facecolor="none", edgecolor=INK2, linewidth=0.9,
                       label="raw brightfield (same image)", zorder=3)
        lo = np.nanmin(d[["A", "C"]].to_numpy()) / 1.5
        hi = np.nanmax(d[["A", "C"]].to_numpy()) * 1.5
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(matplotlib.ticker.LogLocator(numticks=4))
            axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ratio = (pred.C / pred.A).median()
        ax.set_title("{}\nmedian C/A {:.2f} ({} points)".format(exp, ratio, len(pred)))
        ax.set_xlabel("A original: mean intensity")
        if len(rawd):
            ax.legend(loc="upper left", fontsize=7)
    np.atleast_1d(axes)[0].set_ylabel("C MicroSplit mmse: mean intensity")
    fig.suptitle("Predictions after rescaling are on the original scale (0 to 1). Without it they would be "
                 "65535x higher. One point per FOV and channel", color=INK, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, "4_a_vs_c_intensity")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    s = os.path.join(args.out, "summary")
    diffs = pd.read_csv(os.path.join(s, "feature_diffs.csv"))
    fig_scatter(args.out, diffs)
    fig_families(args.out, pd.read_csv(os.path.join(s, "families.csv")))
    fig_counts(args.out, pd.read_csv(os.path.join(s, "counts.csv")))
    fig_intensity(args.out, pd.read_csv(os.path.join(s, "intensity.csv")), pd.read_csv(os.path.join(args.out, "fovs.csv")))
    print("figures in", os.path.join(args.out, "figures"))


if __name__ == "__main__":
    main()
