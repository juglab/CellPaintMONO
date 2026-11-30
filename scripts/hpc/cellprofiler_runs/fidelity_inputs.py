"""Feature fidelity inputs: one export per fidelity group and series, plus its config.

A fidelity group is a set of plate folders run with the same analysis pipeline that
are compared together (CP-RUN-1):

    cpg0000  design x cell line   gene_subset_A549, gene_subset_U2OS, random_wells_...
    cpg0029  one plate each       chromalive, mitobrilliant, phalloidin_400ls, ...
    cpg0036  cell line            HepG2 (4 sites), U2OS
    cpg0039  batch                AgNP (2021_10_08_AgNPViability), DILI (2022_06_07_DILI)

    python fidelity_inputs.py plan                # configs + groups.tsv (login node)
    python fidelity_inputs.py merge <group index>  # merge one group (Slurm array task)

`plan` reads each experiment's plan/units.tsv, keeps the units whose merged/DONE
exists, writes <root>/fidelity_groups.tsv and one config per group to
configs/fidelity/<experiment>/<group>.yaml. `merge` combines the per-plate merged
exports of a group into <root>/<experiment>/fidelity_inputs/<group>/<series>/ with
two additions the fidelity code needs:

- Cells.Parent_Nuclei for cpg0036, whose Cells table has no nucleus column. FilterObjects
  makes Nuclei and Cells together (CellsIncludingEdges as additional object), so cell k
  belongs to nucleus k; Cytoplasm agrees (Parent_Cells == Parent_Nuclei). Checked: same
  object numbers in both tables. (Parent_CellsIncludingEdges is not used: CellProfiler
  writes 0 there for the odd cell.)
- Metadata_Plate for cpg0036 set to the plate folder name (e.g. FMP_HepG2_B1001_R1):
  the four sites all name their plates B1001_R1..R4, so FOVs of different sites would
  share keys.
- Metadata_control (True for wells with a Metadata_control_type, e.g. negcon), so
  control wells are not drawn as replicate sets.

Only the compartments compared by the fidelity analysis are written.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path("/project/cell_paint_mono/cellprofiler_runs")
FIDELITY_OUT = Path("/project/cell_paint_mono/fidelity")
REPO = Path(__file__).resolve().parents[3]
COMPARTMENTS = ["Nuclei", "Cells", "Cytoplasm"]
SERIES = ("original", "microsplit")


def feature_groups(channels):
    """Same groups for every experiment so the summaries can be compared."""
    return [
        {"name": "Shape, size, neighbours", "families": ["Shape", "Neighbours"]},
        {"name": "Intensity and radial distribution",
         "families": ["Intensity", "Radial distrib."], "channels": list(channels)},
        {"name": "Texture", "families": ["Texture"], "channels": list(channels)},
        {"name": "Granularity beyond scale 1", "families": ["Granularity"], "min_scale": 2},
        {"name": "Colocalisation", "families": ["Colocalisation"]},
    ]


def cells_features(channels, extra=()):
    return (["Nuclei:AreaShape_Area"]
            + ["Cells:Intensity_MeanIntensity_" + c for c in channels] + list(extra))


# Channels: the ones MicroSplit predicted. The others (brightfield, phase, 647) are
# the same raw images in both series, so their features are excluded.
EXPERIMENTS = {
    "cpg0000": dict(
        group=lambda parts, pipe: parts[0] + "_" + parts[1],
        channels=["DNA", "ER", "RNA", "AGP", "Mito"],
        exclude=["RescaleIntensity", "Brightfield", "HighZBF", "LowZBF"],
        well_pairs="same_plate",
        replicate=dict(replicate_column="Metadata_broad_sample",
                       replicate_group_column=["Metadata_Plate"])),
    "cpg0029": dict(
        group=lambda parts, pipe: parts[0],
        channels=["DNA", "CL488R", "CL488Y", "CL561YE"],
        exclude=["RescaleIntensity", "Brightfield", "Phase", "_647"],
        well_pairs="all",
        replicate=dict(replicate_column="Metadata_compound", replicate_group_column=None)),
    "cpg0036": dict(
        group=lambda parts, pipe: parts[0],
        channels=["DNA", "ER", "AGP", "Mito"],
        exclude=["RescaleIntensity"],
        well_pairs="same_plate",
        replicate={}),  # no plate maps in Image.csv: replicate step is skipped
    "cpg0039": dict(
        # batch in the pipeline path: deposited .../<batch>/analysis.cppipe (first run) or
        # cellprofiler_pipelines/<variant>/cpg0039/<batch>_analysis.cppipe
        group=lambda parts, pipe: next(name for batch, name in (("2021_10_08_AgNPViability", "AgNP"),
                                                                ("2022_06_07_DILI", "DILI")) if batch in pipe),
        channels=["CorrGFP", "CorrPI"],
        exclude=["RescaleIntensity"],
        well_pairs="same_plate",
        extra=["Cells:Children_Vesicles_Count", "Nuclei:Children_Nucleoli_Count"],
        replicate={}),
}
GROUP_FIELDS = ["index", "experiment", "group", "n_plates", "original", "microsplit", "config"]


def read_tsv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def plan(root):
    import yaml

    rows = []
    for exp, settings in EXPERIMENTS.items():
        groups = {}
        for unit in read_tsv(root / exp / "plan" / "units.tsv"):
            out = Path(unit["out_dir"])
            if not (out / "merged" / "DONE").exists():
                print(f"{exp}: unit {unit['unit']} not merged yet, left out: {out}")
                continue
            parts = out.relative_to(root / exp).parts
            name = settings["group"](parts, unit["analysis_pipe"])
            groups.setdefault(name, {s: [] for s in SERIES})[unit["series"]].append(out / "merged")
        for name, series in sorted(groups.items()):
            if len(series["original"]) != len(series["microsplit"]):
                print(f"{exp}/{name}: series have different plate counts, check before running")
            inputs = root / exp / "fidelity_inputs" / name
            channels = settings["channels"]
            config = dict(
                reference_dir=str(inputs / "original"),
                test_dir=str(inputs / "microsplit"),
                output_dir=str(FIDELITY_OUT / exp / name),
                reference_label="original",
                test_label="MicroSplit",
                compartments=COMPARTMENTS,
                channels=list(channels),
                exclude_images=settings["exclude"],
                well_pairs=settings["well_pairs"],
                feature_groups=feature_groups(channels),
                example_features=cells_features(channels, settings.get("extra", [])),
                worked_example_features=["Cells:Intensity_MeanIntensity_" + channels[0],
                                         "Cells:Intensity_StdIntensity_" + channels[-1]],
                replicate_features=(cells_features(channels, settings.get("extra", []))
                                    + ["Image:Count_Nuclei"]),
                replicate_control_column="Metadata_control",
                **settings["replicate"],
            )
            path = REPO / "configs" / "fidelity" / exp / f"{name}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as handle:
                handle.write(f"# Written by scripts/hpc/cellprofiler_runs/fidelity_inputs.py plan\n"
                             f"# {exp} group {name}: {len(series['original'])} plate folders.\n")
                yaml.safe_dump(config, handle, sort_keys=False)
            rows.append(dict(index=len(rows) + 1, experiment=exp, group=name,
                             n_plates=len(series["original"]),
                             original=",".join(map(str, series["original"])),
                             microsplit=",".join(map(str, series["microsplit"])),
                             config=str(path.relative_to(REPO))))
    with open(root / "fidelity_groups.tsv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=GROUP_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['index']:>2} {r['experiment']} {r['group']}: {r['n_plates']} plate folders -> {r['config']}")


def add_columns(export, exp):
    if exp == "cpg0036":
        cells, nuclei = export.objects["Cells"], export.objects["Nuclei"]
        same = (cells[["ImageNumber", "ObjectNumber"]].reset_index(drop=True)
                .equals(nuclei[["ImageNumber", "ObjectNumber"]].reset_index(drop=True)))
        if not same:
            raise SystemExit("cpg0036 Cells and Nuclei do not have the same object numbers")
        export.objects["Cells"] = cells.assign(Parent_Nuclei=cells["ObjectNumber"])
    if "Metadata_control_type" in export.image:
        kind = export.image["Metadata_control_type"]
        export.image["Metadata_control"] = kind.notna() & (kind.astype(str).str.strip() != "")
    return export


def merge(root, index):
    from cellpaintmono.workflow.exports import merge_exports, read_export, validate_joins, write_export
    from cellpaintmono.workflow.merge_exports import drop_experiment_wide_values

    row = read_tsv(root / "fidelity_groups.tsv")[index - 1]
    exp, name = row["experiment"], row["group"]
    for series in SERIES:
        out = root / exp / "fidelity_inputs" / name / series
        if (out / "DONE").exists():
            print(f"{exp}/{name}/{series}: already done")
            continue
        folders = row[series].split(",")
        print(f"{exp}/{name}/{series}: merging {len(folders)} plate folders", flush=True)
        exports = []
        for folder in folders:
            export = read_export(folder)
            if exp == "cpg0036":  # sites reuse plate names (B1001_R1..R4): use the folder name
                export.image["Metadata_Plate"] = Path(folder).parts[-3]
            export.objects = {k: v for k, v in export.objects.items() if k in COMPARTMENTS}
            exports.append(export)
        merged = merge_exports(exports)
        del exports
        merged.experiment, _ = drop_experiment_wide_values(merged.experiment)
        merged = add_columns(merged, exp)
        report = validate_joins(merged)
        if report.errors:
            raise SystemExit("Join validation failed:\n" + "\n".join(report.errors))
        write_export(merged, out)
        (out / "DONE").write_text(f"{len(merged.image)} images from {len(folders)} plate folders\n")
        print(f"{exp}/{name}/{series}: {len(merged.image)} images, "
              + ", ".join(f"{k} {len(v)}" for k, v in merged.objects.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["plan", "merge"])
    parser.add_argument("index", nargs="?", type=int,
                        default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.step == "plan":
        plan(args.root)
    else:
        if args.index < 1:
            sys.exit("merge needs a group index (or SLURM_ARRAY_TASK_ID)")
        merge(args.root, args.index)


if __name__ == "__main__":
    main()
