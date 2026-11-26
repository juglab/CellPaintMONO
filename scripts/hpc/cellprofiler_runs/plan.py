"""Plan the CellProfiler runs of one experiment: one unit per plate folder and series.

Each experiment runs its own pipelines in the CellProfiler version of its paper (level 2
tests, CP-NF-3c). Per unit: the illum pipeline on all FOVs of the plate folder (our own
illumination functions per series, DECISIONS 2026-11-23), then the analysis pipeline in
chunks of FOVs, then a merge of the chunks.

    python3 plan.py <experiment> [--root DIR]

Writes <root>/<experiment>/plan/units.tsv (one row per plate folder and series) and
chunks.tsv (one row per analysis chunk), read by run_step.sh. Standard library only.
"""

import argparse
import csv
import glob
import os
import re

PROJECT = "/project/cell_paint_mono"
PRED = PROJECT + "/predictions"
IMAGES = PROJECT + "/containers/apptainer"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SERIES = {"original": "load_data_with_illum_original.csv", "microsplit": "load_data_with_illum.csv"}

CPG0039_MODEL_BIND = (
    PROJECT + "/scripts_notebooks_fossa/cellpose/Acridine_Orange_Model_Huh7:"
    "/home/ubuntu/bucket/projects/2022_09_09_LiveCellPainting_fossa_Cimini/workspace/model:ro"
)


def batch_of(row):
    """Batch folder from the first image path (.../images/<batch>/...)."""
    path = next(v for k, v in row.items() if k.startswith("URL_") and "Illum" not in k)
    match = re.search(r"/images/([^/]+)/", path)
    return match.group(1) if match else ""


def cpg0000(plate_dir, row):
    pipes = PROJECT + "/2024_Chandrasekaran_NatureMethods/pipelines/2020_11_04_CPJUMP1"
    return dict(version="4.0.6", illum=pipes + "/illum_without_batchfile.cppipe",
                analysis=pipes + "/CPJUMP1_analysis_without_batchfile_406.cppipe")


def cpg0029(plate_dir, row):
    pipes = PROJECT + "/cpg0029-chroma-pilot/workspace/pipelines/" + batch_of(row)
    return dict(version="4.2.4", illum=pipes + "/illum.cppipe", analysis=pipes + "/analysis.cppipe")


def cpg0036(plate_dir, row):
    pipes = REPO + "/cellprofiler_pipelines/cpg0036"
    return dict(version="4.1.3", illum=pipes + "/cpg0036_illum.cppipe",
                analysis=pipes + "/cpg0036_analysis.cppipe")


def cpg0039(plate_dir, row):
    batch = batch_of(row)
    pipes = PROJECT + "/cpg0039-garcia-fossa-livecellpainting/unicamp/workspace/pipelines/" + batch
    spec = dict(version="4.2.5", illum=REPO + "/cellprofiler_pipelines/cpg0039/cpg0039_illum.cppipe",
                analysis=pipes + "/analysis.cppipe",
                image=IMAGES + "/cellprofiler-4.2.5-runcellpose-ec1a85e.sif",
                cp_args="--plugins-directory /opt/cellprofiler-plugins", binds=CPG0039_MODEL_BIND)
    if batch == "2021_10_08_AgNPViability":  # this pipeline names the AO images GFP / PropidiumIodide
        spec["rename"] = "AOGFP=GFP,AOPI=PropidiumIodide,IllumAOGFP=IllumGFP,IllumAOPI=IllumPI"
    elif batch != "2022_06_07_DILI":
        raise SystemExit("cpg0039: no tested pipeline for batch " + batch)
    return spec


# chunk: FOVs per analysis task (about 1 h each from the level 2 timings); mem per task.
EXPERIMENTS = {
    "cpg0000": dict(folder="cpg0000-jump-pilot", spec=cpg0000, chunk=20, mem="8G", cpus=1),
    "cpg0029": dict(folder="cpg0029-chroma-pilot", spec=cpg0029, chunk=10, mem="16G", cpus=1),
    "cpg0036": dict(folder="cpg0036-EU-OS-bioactives", spec=cpg0036, chunk=40, mem="8G", cpus=1),
    "cpg0039": dict(folder="cpg0039-garcia-fossa-livecellpainting", spec=cpg0039, chunk=30, mem="8G", cpus=2),
}
# FOVs left out of the analysis step: (experiment, plate folder name, series, well, site).
# BR00116995 I07 site 3 (original) is an empty field (background only, no cells); the
# nuclei threshold falls into the noise and IdentifyPrimaryObjects ran past the 6 h limit
# twice (jobs 46052845, 46067861). Fidelity compares only FOVs present in both series, so
# the MicroSplit copy of this FOV drops out there.
EXCLUDE_FOVS = {
    ("cpg0000", "BR00116995__2020-11-06T02_41_05-Measurement1", "original", "I07", "3"),
}


def kept_runs(rows, excluded, size):
    """Chunks (first, last) of image set numbers on the regular grid of `size`; a grid
    chunk holding excluded image sets is split around them (other chunks unchanged)."""
    runs = []
    for grid_first in range(1, len(rows) + 1, size):
        start = None
        for i in range(grid_first, min(grid_first + size, len(rows) + 1) + 1):
            keep = i < min(grid_first + size, len(rows) + 1) and i not in excluded
            if keep and start is None:
                start = i
            elif not keep and start is not None:
                runs.append((start, i - 1))
                start = None
    return runs


UNIT_FIELDS = ["unit", "experiment", "plate_dir", "series", "source_csv", "out_dir", "n_fovs",
               "version", "image", "illum_pipe", "analysis_pipe", "rename", "cp_args", "binds"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("--root", default=PROJECT + "/cellprofiler_runs")
    args = parser.parse_args()
    exp = EXPERIMENTS[args.experiment]
    base = os.path.join(PRED, exp["folder"])
    root = os.path.join(args.root, args.experiment)

    units, chunks = [], []
    for src0 in sorted(glob.glob(base + "/**/" + SERIES["original"], recursive=True)):
        plate_dir = os.path.dirname(src0)
        rel = os.path.relpath(plate_dir, base)
        # Pipelines are chosen from the original images' paths (the batch folder); the
        # predicted images live under predictions/ and carry no batch.
        with open(src0, newline="") as handle:
            spec = exp["spec"](plate_dir, next(csv.DictReader(handle)))
        for series, name in SERIES.items():
            src = os.path.join(plate_dir, name)
            with open(src, newline="") as handle:
                rows = list(csv.DictReader(handle))
            for pipe in (spec["illum"], spec["analysis"]):
                if not os.path.isfile(pipe):
                    raise SystemExit("missing pipeline: " + pipe)
            excluded = {i + 1 for i, row in enumerate(rows)
                        if (args.experiment, os.path.basename(plate_dir), series,
                            row.get("Metadata_Well"), row.get("Metadata_Site")) in EXCLUDE_FOVS}
            image = spec.get("image", IMAGES + "/cellprofiler-cellprofiler-{}.img".format(spec["version"]))
            unit = len(units) + 1
            units.append(dict(unit=unit, experiment=args.experiment, plate_dir=plate_dir, series=series,
                              source_csv=src, out_dir=os.path.join(root, rel, series), n_fovs=len(rows) - len(excluded),
                              version=spec["version"], image=image, illum_pipe=spec["illum"],
                              analysis_pipe=spec["analysis"], rename=spec.get("rename", ""),
                              cp_args=spec.get("cp_args", ""), binds=spec.get("binds", "")))
            for first, last in kept_runs(rows, excluded, exp["chunk"]):
                chunks.append(dict(chunk=len(chunks) + 1, unit=unit, first=first, last=last))
            if excluded:
                print(f"{rel} [{series}]: image sets {sorted(excluded)} excluded (EXCLUDE_FOVS)")

    plan = os.path.join(root, "plan")
    os.makedirs(plan, exist_ok=True)
    for name, fields, table in (("units.tsv", UNIT_FIELDS, units),
                                ("chunks.tsv", ["chunk", "unit", "first", "last"], chunks)):
        with open(os.path.join(plan, name), "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    with open(os.path.join(plan, "resources.env"), "w") as handle:
        handle.write("MEM={mem}\nCPUS={cpus}\n".format(**exp))
    print("{}: {} units ({} plate folders x 2 series), {} FOVs, {} analysis chunks -> {}".format(
        args.experiment, len(units), len(units) // 2, sum(u["n_fovs"] for u in units), len(chunks), plan))


if __name__ == "__main__":
    main()
