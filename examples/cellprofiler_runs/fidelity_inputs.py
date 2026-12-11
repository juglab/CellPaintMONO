"""Feature fidelity inputs of one prediction run against the original run.

Dataset comparison: the MicroSplit predictions of one run (mmse, sample_0, ...) against
the original images (run `original`, shared by every prediction run; see plan.py).

A fidelity group is a set of plate folders run with the same analysis pipeline that
are compared together (CP-RUN-1):

    cpg0000  design x cell line   gene_subset_A549, gene_subset_U2OS, random_wells_...
    cpg0029  one plate each       chromalive, mitobrilliant, phalloidin_400ls, ...
    cpg0036  cell line            HepG2 (4 sites), U2OS
    cpg0039  batch                AgNP (2021_10_08_AgNPViability), DILI (2022_06_07_DILI)

    python fidelity_inputs.py plan <run>                  # configs + groups.tsv (login node)
    python fidelity_inputs.py merge <run> <group index>   # merge one group (Slurm array task)

`plan` pairs the plate folders of <runs_root>/original/<experiment>/plan/units.tsv and
<runs_root>/<run>/<experiment>/plan/units.tsv (experiments without both plans are left
out). A group is planned only when every one of its plate folders is merged (merged/DONE)
in both runs, so the original side of a group is the same for every prediction run. It
writes <runs_root>/<run>/fidelity/groups.tsv and one config per group to
<runs_root>/<run>/fidelity/configs/<experiment>/<group>.yaml, with outputs in
<fidelity_root>/<run>/<experiment>/<group>/. --fidelity_root defaults to
/project/cell_paint_mono/fidelity/dataset for the real runs root and to
<runs_root>/../fidelity/dataset for any other (a test root never writes to the real one).

The well-to-well yardstick (original cells of two different wells) depends only on the
original run, so it is computed once per group and shared by every prediction run:
<fidelity_root>/yardstick/<experiment>/<group>/, from MAX_WELL_PAIRS randomly chosen
well pairs (the same number for every group, so every yardstick is about equally
precise; all pairs if a group has fewer), in YARDSTICK_PARTS parts that run as a Slurm
array (submit_fidelity.sh). A test run (plan.py --test) uses TEST_YARDSTICK_PARTS parts.

`merge` combines the per-plate merged exports of a group into
<runs_root>/<run>/<experiment>/fidelity_inputs/<group>/ for the predictions and
<runs_root>/original/<experiment>/fidelity_inputs/<group>/ for the originals. The original
inputs are merged once and reused by every prediction run (a file lock keeps concurrent
merges of two runs from writing them at the same time; the DONE file lists the plate
folders and a reuse with other folders is refused). The merge adds what the fidelity
code needs:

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

FOVs in EXCLUDE_FOVS are left out of both series before merging (the images and their
objects), so every prediction run and the original compare the same FOVs.

Only the compartments compared by the fidelity analysis are written.
"""

import argparse
import csv
import fcntl
import os
import sys
from pathlib import Path

RUNS = Path("/project/cell_paint_mono/cellprofiler_runs")
FIDELITY_OUT = Path("/project/cell_paint_mono/fidelity/dataset")
ORIGINAL_RUN = "original"
YARDSTICK = "yardstick"  # <fidelity_root>/yardstick/<experiment>/<group>/
MAX_WELL_PAIRS = 1000  # well pairs of each group's yardstick (decided 2026-12-01)
YARDSTICK_PARTS = 20  # at most 50 pairs per part: about 2 h for a full cpg0029 group
TEST_YARDSTICK_PARTS = 2  # a test group has 4 wells, 6 pairs
COMPARTMENTS = ["Nuclei", "Cells", "Cytoplasm"]
SERIES = ("original", "microsplit")
# FOVs left out of the fidelity inputs of every run and the originals: (experiment, plate
# folder name, well, site). Each is also skipped by CellProfiler in some runs (plan.py
# EXCLUDE_FOVS); the list of excluded FOVs with reasons is cellpaintmono-hub
# experiments/excluded_fovs.csv. The 5 empty cpg0029 FOVs are not here: they are already
# missing from the LoadData files of both series.
EXCLUDE_FOVS = {
    ("cpg0000", "BR00116995__2020-11-06T02_41_05-Measurement1", "I07", "3"),  # empty field
    ("cpg0000", "BR00116995__2020-11-06T02_41_05-Measurement1", "C03", "7"),  # empty field
    ("cpg0039", "220607_092050_Plate_1", "C11", "1"),  # CellProfiler fails in sample_1
}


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
# the same raw images in both series, so their features are excluded. A list, or a
# function of the group's analysis pipeline path (cpg0029: each batch stains other
# channels; the predicted channels of examples/cellprofiler_pipelines/channels.json without "Orig").
CPG0029_CHANNELS = {
    "2023_05_15_Batch1": ["DNA", "ER", "RNA", "AGP", "Mito"],          # standard_cp, mitobrilliant
    "2023_05_17_Batch2": ["DNA", "ER", "RNA", "GP", "Mito", "Actin"],  # phalloidin_400ls
    "2023_05_17_Batch3": ["DNA", "ER", "RNA", "AGP", "Mito"],          # post_chromalive_cp
    "2023_08_02_Batch5": ["DNA", "CL488R", "CL488Y", "CL561YE"],       # chromalive
}


def cpg0029_channels(pipe):
    batches = [b for b in CPG0029_CHANNELS if b in Path(pipe).name]
    if len(batches) != 1:
        raise SystemExit(f"cpg0029: no channel list for pipeline {pipe}")
    return CPG0029_CHANNELS[batches[0]]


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
        channels=cpg0029_channels,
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
        # batch in the pipeline path: examples/cellprofiler_pipelines/<variant>/cpg0039/<batch>_analysis.cppipe
        group=lambda parts, pipe: next(name for batch, name in (("2021_10_08_AgNPViability", "AgNP"),
                                                                ("2022_06_07_DILI", "DILI")) if batch in pipe),
        channels=["CorrGFP", "CorrPI"],
        exclude=["RescaleIntensity"],
        well_pairs="same_plate",
        extra=["Cells:Children_Vesicles_Count", "Nuclei:Children_Nucleoli_Count"],
        replicate={}),
}
GROUP_FIELDS = ["index", "experiment", "group", "n_plates", "original", "microsplit",
                "original_inputs", "microsplit_inputs", "config", "yardstick", "yardstick_parts"]


def read_tsv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def groups_tsv(runs_root, run):
    return runs_root / run / "fidelity" / "groups.tsv"


def merged_units(runs_root, run, exp):
    """{plate folder relative to the run: (merged dir, analysis pipeline)}, or None without a plan."""
    path = runs_root / run / exp / "plan" / "units.tsv"
    if not path.exists():
        return None
    units = {}
    for unit in read_tsv(path):
        out = Path(unit["out_dir"])
        units[out.relative_to(runs_root / run / exp)] = (out / "merged", unit["analysis_pipe"])
    return units


def default_fidelity_root(runs_root):
    """The real fidelity folder for the real runs root, a sibling folder for any other."""
    if runs_root.resolve() == RUNS.resolve():
        return FIDELITY_OUT
    return runs_root.resolve().parent / "fidelity" / "dataset"


def is_test(runs_root, exp):
    """Whether the original run of an experiment was planned with plan.py --test."""
    import json

    with open(runs_root / ORIGINAL_RUN / exp / "plan" / "run.json") as handle:
        return json.load(handle).get("test") is not None


def plan(runs_root, run, fidelity_root):
    import yaml

    if run == ORIGINAL_RUN:
        raise SystemExit("give a prediction run; the original run is the reference of every comparison")
    if run == YARDSTICK:
        raise SystemExit(f"run name {YARDSTICK!r} is taken by the shared yardstick folder")
    rows = []
    for exp, settings in EXPERIMENTS.items():
        original, predicted = merged_units(runs_root, ORIGINAL_RUN, exp), merged_units(runs_root, run, exp)
        if original is None or predicted is None:
            print(f"{exp}: no plan for run {ORIGINAL_RUN if original is None else run}, left out")
            continue
        if set(original) != set(predicted):  # plan.py refuses this; a stale plan could still do it
            raise SystemExit(f"{exp}: runs {ORIGINAL_RUN} and {run} have different plate folders")
        groups = {}
        for rel, (merged, pipe) in sorted(original.items()):
            groups.setdefault(settings["group"](rel.parts, pipe), []).append(rel)
        for name, plates in sorted(groups.items()):
            pending = [f"{r} ({side})" for r in plates
                       for side, units in ((ORIGINAL_RUN, original), (run, predicted))
                       if not (units[r][0] / "DONE").exists()]
            if pending:
                print(f"{exp}/{name}: left out, not merged yet: " + ", ".join(pending))
                continue
            inputs = {ORIGINAL_RUN: runs_root / ORIGINAL_RUN / exp / "fidelity_inputs" / name,
                      run: runs_root / run / exp / "fidelity_inputs" / name}
            channels = settings["channels"]
            if callable(channels):  # per pipeline: every plate folder of a group shares it
                pipes = {original[r][1] for r in plates}
                if len(pipes) != 1:
                    raise SystemExit(f"{exp}/{name}: plate folders with different pipelines {sorted(pipes)}")
                channels = channels(pipes.pop())
            yardstick = fidelity_root / YARDSTICK / exp / name
            parts = TEST_YARDSTICK_PARTS if is_test(runs_root, exp) else YARDSTICK_PARTS
            config = dict(
                reference_dir=str(inputs[ORIGINAL_RUN]),
                test_dir=str(inputs[run]),
                output_dir=str(fidelity_root / run / exp / name),
                reference_label="original",
                test_label=f"MicroSplit {run}",
                compartments=COMPARTMENTS,
                channels=list(channels),
                exclude_images=settings["exclude"],
                well_pairs=settings["well_pairs"],
                max_well_pairs=MAX_WELL_PAIRS,
                yardstick_dir=str(yardstick),
                yardstick_parts=parts,
                feature_groups=feature_groups(channels),
                example_features=cells_features(channels, settings.get("extra", [])),
                worked_example_features=["Cells:Intensity_MeanIntensity_" + channels[0],
                                         "Cells:Intensity_StdIntensity_" + channels[-1]],
                replicate_features=(cells_features(channels, settings.get("extra", []))
                                    + ["Image:Count_Nuclei"]),
                replicate_control_column="Metadata_control",
                **settings["replicate"],
            )
            path = runs_root / run / "fidelity" / "configs" / exp / f"{name}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as handle:
                handle.write(f"# Written by examples/cellprofiler_runs/fidelity_inputs.py plan {run}\n"
                             f"# {exp} group {name}: {len(plates)} plate folders, original vs {run}.\n")
                yaml.safe_dump(config, handle, sort_keys=False)
            rows.append(dict(index=len(rows) + 1, experiment=exp, group=name, n_plates=len(plates),
                             original=",".join(str(original[r][0]) for r in plates),
                             microsplit=",".join(str(predicted[r][0]) for r in plates),
                             original_inputs=str(inputs[ORIGINAL_RUN]), microsplit_inputs=str(inputs[run]),
                             config=str(path), yardstick=str(yardstick), yardstick_parts=parts))
    out = groups_tsv(runs_root, run)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=GROUP_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['index']:>2} {r['experiment']} {r['group']}: {r['n_plates']} plate folders -> {r['config']}")
    print(f"{len(rows)} groups -> {out}")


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


def drop_excluded(export, exp, plate):
    """Remove the FOVs of EXCLUDE_FOVS (images and their objects) from one plate export.

    Returns the export and the (well, site) pairs removed."""
    wanted = {(well, site) for e, p, well, site in EXCLUDE_FOVS if e == exp and p == plate}
    if not wanted:
        return export, []
    import pandas as pd

    image = export.image
    sites = image["Metadata_Site"].astype(str).str.replace(r"\.0$", "", regex=True)
    hit = [(w, s) in wanted for w, s in zip(image["Metadata_Well"].astype(str), sites)]
    hit = pd.Series(hit, index=image.index)
    numbers = set(image.loc[hit, "ImageNumber"])
    export.image = image.loc[~hit]
    export.objects = {k: v.loc[~v["ImageNumber"].isin(numbers)] for k, v in export.objects.items()}
    removed = sorted(zip(image.loc[hit, "Metadata_Well"].astype(str), sites[hit]))
    return export, removed


def merge(runs_root, run, index):
    from cellpaintmono.workflow.exports import merge_exports, read_export, validate_joins, write_export
    from cellpaintmono.workflow.merge_exports import drop_experiment_wide_values

    row = read_tsv(groups_tsv(runs_root, run))[index - 1]
    exp, name = row["experiment"], row["group"]
    for series in SERIES:
        out = Path(row[series + "_inputs"])
        folders = row[series].split(",")
        label = f"{exp}/{name}/{series} ({out.parents[2].name})"
        out.parent.mkdir(parents=True, exist_ok=True)
        # The original inputs are shared: two runs' merge tasks may reach them together.
        with open(out.parent / f".{out.name}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            done = out / "DONE"
            if done.exists():
                if done.read_text().splitlines()[1:] != folders:
                    raise SystemExit(f"{label}: merged from other plate folders than this group's; "
                                     f"see {done}")
                print(f"{label}: already done")
                continue
            print(f"{label}: merging {len(folders)} plate folders", flush=True)
            exports, removed = [], []
            for folder in folders:
                export = read_export(folder)
                plate = Path(folder).parent.name  # <plate folder>/merged
                export, gone = drop_excluded(export, exp, plate)
                removed += [f"{plate} {well} site {site}" for well, site in gone]
                if exp == "cpg0036":  # sites reuse plate names (B1001_R1..R4): use the folder name
                    export.image["Metadata_Plate"] = plate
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
            if removed:
                (out / "excluded_fovs.txt").write_text("".join(r + "\n" for r in removed))
            done.write_text(f"{len(merged.image)} images from {len(folders)} plate folders:\n"
                            + "".join(f + "\n" for f in folders))
            print(f"{label}: {len(merged.image)} images, "
                  + ", ".join(f"{k} {len(v)}" for k, v in merged.objects.items())
                  + (f"; left out (EXCLUDE_FOVS): {', '.join(removed)}" if removed else ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["plan", "merge"])
    parser.add_argument("run", help="prediction run (mmse, sample_0, ...)")
    parser.add_argument("index", nargs="?", type=int,
                        default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--runs_root", type=Path, default=RUNS)
    parser.add_argument("--fidelity_root", type=Path,
                        help="fidelity outputs (default: see above, from --runs_root)")
    args = parser.parse_args()
    if args.step == "plan":
        root = args.fidelity_root or default_fidelity_root(args.runs_root)
        if args.fidelity_root and root.resolve() == FIDELITY_OUT.resolve() and \
                args.runs_root.resolve() != RUNS.resolve():
            sys.exit(f"--fidelity_root {root} is the real fidelity folder; give another for runs root "
                     f"{args.runs_root}")
        print(f"fidelity outputs in {root}")
        plan(args.runs_root, args.run, root)
    else:
        if args.index < 1:
            sys.exit("merge needs a group index (or SLURM_ARRAY_TASK_ID)")
        merge(args.runs_root, args.run, args.index)


if __name__ == "__main__":
    main()
