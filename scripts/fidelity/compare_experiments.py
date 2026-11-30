"""Compare feature fidelity across experiments and groups.

Reads the summary tables of every fidelity group of one prediction run (groups.tsv
written by scripts/hpc/cellprofiler_runs/fidelity_inputs.py) and puts them side by side.
Only summary tables are combined, never the per-cell features.

    python scripts/fidelity/compare_experiments.py --run RUN [--output DIR]
    python scripts/fidelity/compare_experiments.py --groups TSV --fidelity_dir DIR --output DIR

--run reads <runs>/<run>/fidelity/groups.tsv and the results in
/project/cell_paint_mono/fidelity/dataset/<run>/, and writes to <that>/comparison/.

Outputs in <output>/tables/:

- overview.csv: one row per group (segmentation, multivariate, profile measures).
- feature_groups.csv: feature group summary of every group (rho, ratio_to_noise,
  fraction_of_well; median over all features of the feature group).
- multivariate.csv: multivariate distance per group and compartment.
- profiles.csv: well profile retrieval per group.

and figures in <output>/figures/. Groups whose fidelity run is missing are listed and
skipped.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RUNS = Path("/project/cell_paint_mono/cellprofiler_runs")
FIDELITY_DIR = Path("/project/cell_paint_mono/fidelity/dataset")


def read_groups(path):
    with open(path, newline="") as handle:
        return [(r["experiment"], r["group"]) for r in csv.DictReader(handle, delimiter="\t")]


def load(fidelity_dir, groups):
    found, missing = {}, []
    needed = ["feature_group_summary", "multivariate_summary", "profile_summary",
              "segmentation_per_image"]
    for exp, group in groups:
        tables = fidelity_dir / exp / group / "tables"
        if not all((tables / f"{n}.csv").exists() for n in needed):
            missing.append(f"{exp}/{group}")
            continue
        found[(exp, group)] = {n: pd.read_csv(tables / f"{n}.csv") for n in needed}
    return found, missing


def tag(table, exp, group):
    return table.assign(experiment=exp, group=group)


def overview_row(exp, group, t):
    seg = t["segmentation_per_image"]
    seg = seg[seg["n_ref"] > 0]
    mv = t["multivariate_summary"]
    prof = t["profile_summary"].iloc[0]
    row = dict(
        experiment=exp, group=group, n_images=len(seg),
        objects_ref=int(seg["n_ref"].sum()), objects_test=int(seg["n_test"].sum()),
        median_count_change=seg["count_change"].median(),
        median_matched_fraction=(seg["n_matched"] / seg["n_ref"]).median(),
        median_shift_px=seg["median_shift_px"].median(),
        profile_hit_rate=prof["hit_rate"],
        profile_hit_rate_offset_removed=prof["hit_rate_offset_removed"],
        profile_distance_spearman=prof["distance_spearman"],
    )
    for _, r in mv.iterrows():
        row[f"mv_fraction_of_well_{r['compartment']}"] = r["fraction_of_well"]
    return row


def heatmap(table, value, title, path, cmap, center=None):
    pivot = table.pivot_table(index="feature_group", columns="label", values=value, sort=False)
    fig, ax = plt.subplots(figsize=(1.0 + 0.7 * pivot.shape[1], 1.2 + 0.5 * pivot.shape[0]))
    data = pivot.to_numpy(dtype=float)
    kwargs = {}
    if center is not None:
        span = np.nanmax(np.abs(data - center)) or 1
        kwargs = dict(vmin=center - span, vmax=center + span)
    image = ax.imshow(data, cmap=cmap, aspect="auto", **kwargs)
    ax.set_xticks(range(pivot.shape[1]), pivot.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(pivot.shape[0]), pivot.index, fontsize=8)
    for (i, j), v in np.ndenumerate(data):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, shrink=0.8, label=value)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bars(table, columns, title, ylabel, path):
    fig, ax = plt.subplots(figsize=(1.5 + 0.45 * len(table), 3.5))
    x = np.arange(len(table))
    width = 0.8 / len(columns)
    for k, col in enumerate(columns):
        ax.bar(x + (k - (len(columns) - 1) / 2) * width, table[col], width, label=col)
    ax.set_xticks(x, table["label"], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", help="prediction run (mmse, sample_0, ...): sets the defaults below")
    parser.add_argument("--runs_root", type=Path, default=RUNS)
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--fidelity_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.run:
        args.groups = args.groups or args.runs_root / args.run / "fidelity" / "groups.tsv"
        args.fidelity_dir = args.fidelity_dir or FIDELITY_DIR / args.run
    if not (args.groups and args.fidelity_dir):
        parser.error("give --run, or --groups and --fidelity_dir")
    args.output = args.output or args.fidelity_dir / "comparison"

    found, missing = load(args.fidelity_dir, read_groups(args.groups))
    for name in missing:
        print(f"no fidelity tables yet, skipped: {name}")
    if not found:
        raise SystemExit("no fidelity results found")
    tables_dir, figures_dir = args.output / "tables", args.output / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    overview = pd.DataFrame([overview_row(e, g, t) for (e, g), t in found.items()])
    feature_groups = pd.concat(
        [tag(t["feature_group_summary"].rename(columns={"group": "feature_group"}), e, g)
         for (e, g), t in found.items()], ignore_index=True
    )
    multivariate = pd.concat(
        [tag(t["multivariate_summary"], e, g) for (e, g), t in found.items()], ignore_index=True
    )
    profiles = pd.concat([tag(t["profile_summary"], e, g) for (e, g), t in found.items()],
                         ignore_index=True)
    first = ["experiment", "group"]
    for name, table in (("overview", overview), ("feature_groups", feature_groups),
                        ("multivariate", multivariate), ("profiles", profiles)):
        table = table[first + [c for c in table.columns if c not in first]]
        table.to_csv(tables_dir / f"{name}.csv", index=False)

    for table in (feature_groups, overview, profiles):
        table["label"] = table["experiment"] + " " + table["group"]
    heatmap(feature_groups, "fraction_of_well_all",
            "Distortion as a fraction of well-to-well differences (median per feature group)",
            figures_dir / "feature_groups_fraction_of_well.png", "magma_r")
    heatmap(feature_groups, "rho_all", "Per-cell agreement, Spearman rho (median per feature group)",
            figures_dir / "feature_groups_rho.png", "viridis")
    heatmap(feature_groups, "ratio_to_noise_all", "Distortion / shuffle noise (median per feature group)",
            figures_dir / "feature_groups_ratio_to_noise.png", "RdBu_r", center=1.0)
    bars(profiles, ["hit_rate", "hit_rate_offset_removed"], "Well profile retrieval",
         "hit rate", figures_dir / "profile_hit_rate.png")
    mv_cols = [c for c in overview.columns if c.startswith("mv_fraction_of_well_")]
    bars(overview, mv_cols, "Multivariate distance as a fraction of well-to-well distance",
         "fraction of well", figures_dir / "multivariate_fraction_of_well.png")
    bars(overview, ["median_count_change", "median_matched_fraction"], "Segmentation",
         "per image (median)", figures_dir / "segmentation.png")
    print(f"{len(found)} groups compared -> {args.output}")


if __name__ == "__main__":
    main()
