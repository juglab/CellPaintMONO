"""Plan one CellProfiler run of one experiment: one unit per plate folder.

The run `original` processes the original images (load_data_with_illum_original.csv); every
other run processes one MicroSplit prediction tree (load_data_with_illum.csv) and is planned
only if the tree's original CSVs match those of the original run (checksums in
<runs_root>/original/<experiment>/plan/original_csvs.tsv).

Per unit: the illum pipeline on all FOVs, the analysis pipeline in chunks of FOVs, then a merge.
Pipelines come from examples/cellprofiler_pipelines/ (biological_channels/ or float32/, by the
dtype of the first predicted TIFF), run in each paper's CellProfiler version.

    python3 plan.py <experiment> original --predictions TREE [--runs_root DIR] [--test]
    python3 plan.py <experiment> <run> [--predictions TREE] [--runs_root DIR] [--test]

--predictions defaults to /project/cell_paint_mono/predictions_posterior/<run> for prediction runs.
--test (needs its own --runs_root): one plate folder per fidelity group and --test_wells whole
wells of it (a replicate pair and a control where possible), in chunks of half a plate folder.

Writes <runs_root>/<run>/<experiment>/plan/: units.tsv, chunks.tsv (read by run_step.sh),
run.json and resources.env. Standard library only.
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import struct

PROJECT = "/project/cell_paint_mono"
RUNS = PROJECT + "/cellprofiler_runs"
POSTERIOR = PROJECT + "/predictions_posterior"
IMAGES = PROJECT + "/containers/apptainer"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PIPELINES = REPO + "/examples/cellprofiler_pipelines"
SERIES = {"original": "load_data_with_illum_original.csv", "microsplit": "load_data_with_illum.csv"}
ORIGINAL_RUN = "original"  # the run of the original images; every other run is predictions
CHECKSUMS = "original_csvs.tsv"

CPG0039_MODEL_BIND = (
    PROJECT + "/scripts_notebooks_fossa/cellpose/Acridine_Orange_Model_Huh7:"
    "/home/ubuntu/bucket/projects/2022_09_09_LiveCellPainting_fossa_Cimini/workspace/model:ro"
)


def batch_of(row):
    """Batch folder from the first image path (.../images/<batch>/...)."""
    path = next(v for k, v in row.items() if k.startswith("URL_") and "Illum" not in k)
    match = re.search(r"/images/([^/]+)/", path)
    return match.group(1) if match else ""


# illum / analysis: pipeline names in examples/cellprofiler_pipelines/{biological_channels,float32}/.
def cpg0000(plate_dir, row):
    return dict(version="4.0.6", illum="cpg0000/illum.cppipe", analysis="cpg0000/analysis.cppipe")


def cpg0029(plate_dir, row):
    batch = batch_of(row)
    return dict(version="4.2.4", illum="cpg0029/{}_illum.cppipe".format(batch),
                analysis="cpg0029/{}_analysis.cppipe".format(batch))


def cpg0036(plate_dir, row):
    return dict(version="4.1.3", illum="cpg0036/illum.cppipe", analysis="cpg0036/analysis.cppipe")


def cpg0039(plate_dir, row):
    batch = batch_of(row)
    spec = dict(version="4.2.5", illum="cpg0039/illum.cppipe",
                analysis="cpg0039/{}_analysis.cppipe".format(batch),
                image=IMAGES + "/cellprofiler-4.2.5-runcellpose-ec1a85e.sif",
                cp_args="--plugins-directory /opt/cellprofiler-plugins", binds=CPG0039_MODEL_BIND)
    if batch == "2021_10_08_AgNPViability":  # this pipeline names the AO images GFP / PropidiumIodide
        spec["rename"] = "AOGFP=GFP,AOPI=PropidiumIodide,IllumAOGFP=IllumGFP,IllumAOPI=IllumPI"
    elif batch != "2022_06_07_DILI":
        raise SystemExit("cpg0039: no tested pipeline for batch " + batch)
    return spec


# chunk: FOVs per analysis task (about 1 h each); mem, merge_mem and cpus per task, sized from
# measured peak usage (cpg0029 merges peak near 18 G; some cpg0036 merges exceed 4 G).
EXPERIMENTS = {
    "cpg0000": dict(folder="cpg0000-jump-pilot", spec=cpg0000, chunk=20, mem="4G", merge_mem="4G", cpus=1),
    "cpg0029": dict(folder="cpg0029-chroma-pilot", spec=cpg0029, chunk=10, mem="4G", merge_mem="28G", cpus=1),
    "cpg0036": dict(folder="cpg0036-EU-OS-bioactives", spec=cpg0036, chunk=40, mem="4G", merge_mem="12G", cpus=1),
    "cpg0039": dict(folder="cpg0039-garcia-fossa-livecellpainting", spec=cpg0039, chunk=30, mem="4G",
                    merge_mem="4G", cpus=2),
}
TEST_WELLS = 4  # --test: whole wells per plate folder
# FOVs CellProfiler cannot finish: (experiment, plate folder, series or run, well, site).
# Empty fields make segmentation hang (BR00116995 I07/3, C03/7); in cpg0039 C11/1 of sample_1
# the three-class Otsu fails. fidelity_inputs.py drops these FOVs from every run.
EXCLUDE_FOVS = {
    ("cpg0000", "BR00116995__2020-11-06T02_41_05-Measurement1", "original", "I07", "3"),
    ("cpg0000", "BR00116995__2020-11-06T02_41_05-Measurement1", "sample_0", "C03", "7"),
    ("cpg0000", "BR00116995__2020-11-06T02_41_05-Measurement1", "sample_2", "C03", "7"),
    ("cpg0039", "220607_092050_Plate_1", "sample_1", "C11", "1"),
}


def kept_runs(rows, excluded, size):
    """Chunks (first, last) of image set numbers on a grid of `size`, split around excluded image sets."""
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


UNIT_FIELDS = ["unit", "run", "experiment", "plate_dir", "series", "source_csv", "out_dir", "n_fovs",
               "version", "image", "illum_pipe", "analysis_pipe", "rename", "cp_args", "binds",
               "dtype", "keep", "float32"]

TIFF_DTYPES = {(1, 8): "uint8", (1, 16): "uint16", (3, 32): "float32", (3, 64): "float64"}


def tiff_dtype(path):
    """Sample type of the first image of a TIFF from its BitsPerSample and SampleFormat tags (stdlib only)."""
    with open(path, "rb") as handle:
        head = handle.read(16)
        order = {b"II": "<", b"MM": ">"}[head[:2]]
        version = struct.unpack(order + "H", head[2:4])[0]
        if version == 42:
            handle.seek(struct.unpack(order + "I", head[4:8])[0])
            count, = struct.unpack(order + "H", handle.read(2))
            entries = [handle.read(12) for _ in range(count)]
            fmt, value_at = "HHI4s", 8
        elif version == 43:  # BigTIFF
            handle.seek(struct.unpack(order + "Q", head[8:16])[0])
            count, = struct.unpack(order + "Q", handle.read(8))
            entries = [handle.read(20) for _ in range(count)]
            fmt, value_at = "HHQ8s", 12
        else:
            raise SystemExit("not a TIFF: " + path)
        tags = {}
        for entry in entries:
            tag, typ, n, _ = struct.unpack(order + fmt, entry)
            if tag in (258, 339):  # BitsPerSample, SampleFormat (SHORT; first sample's value)
                field = entry[value_at:]
                if n * 2 > len(field):  # values do not fit in the entry: field is an offset
                    handle.seek(struct.unpack(order + ("I" if version == 42 else "Q"), field)[0])
                    field = handle.read(2)
                tags[tag] = struct.unpack(order + "H", field[:2])[0]
    key = (tags.get(339, 1), tags.get(258))
    if key not in TIFF_DTYPES:
        raise SystemExit("unsupported TIFF sample type {} in {}".format(key, path))
    return TIFF_DTYPES[key]


def load_channels(manifest, spec):
    """LoadData image columns the pipelines use (predicted + raw) and the predicted ones.

    The illum pipeline sees the CSV names, the analysis pipeline the renamed ones (spec `rename`).
    """
    illum, analysis = manifest[spec["illum"]], manifest[spec["analysis"]]
    renames = dict(pair.split("=") for pair in spec.get("rename", "").split(",") if pair)
    for key in ("predicted_channels", "raw_channels"):
        if sorted(renames.get(c, c) for c in illum[key]) != sorted(analysis[key]):
            raise SystemExit("{} differ between {} and {}".format(key, spec["illum"], spec["analysis"]))
    return illum["predicted_channels"] + illum["raw_channels"], illum["predicted_channels"]


def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def write_tsv(path, fields, table):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def fidelity_group(experiment, rel, analysis_pipe):
    """Fidelity group of a plate folder, as fidelity_inputs.py plans it (for --test)."""
    import fidelity_inputs  # same folder; standard library at import time
    return fidelity_inputs.EXPERIMENTS[experiment]["group"](tuple(rel.split(os.sep)), analysis_pipe)


def test_wells(rows, n, skip):
    """--test: `n` whole wells of a plate folder, excluding `skip`.

    Two wells of one non-control perturbation and one control well where available, then well order.
    """
    wells = sorted({r["Metadata_Well"] for r in rows} - skip)
    column = next((c for c in ("Metadata_compound", "Metadata_broad_sample") if c in rows[0]), None)

    def control(r):
        return bool((r.get("Metadata_control_type") or "").strip())

    chosen = []
    if column:
        perturbations = {}
        for r in rows:
            name = (r[column] or "").strip()
            if r["Metadata_Well"] in wells and not control(r) and name not in ("", "nan", "NA"):
                perturbations.setdefault(name, set()).add(r["Metadata_Well"])
        replicates = sorted(sorted(w) for w in perturbations.values() if len(w) >= 2)
        if replicates:
            chosen += replicates[0][:2]
        chosen += sorted({r["Metadata_Well"] for r in rows if r["Metadata_Well"] in wells and control(r)})[:1]
    chosen += [w for w in wells if w not in chosen]
    return set(chosen[:n])


def check_originals(runs_root, experiment, checksums, test):
    """Refuse a prediction run whose original CSVs or test settings differ from the original run's."""
    path = os.path.join(runs_root, ORIGINAL_RUN, experiment, "plan", CHECKSUMS)
    if not os.path.isfile(path):
        raise SystemExit("{}: plan the original run first (submit.sh {} {} --predictions TREE); "
                         "no {}".format(experiment, experiment, ORIGINAL_RUN, path))
    with open(os.path.join(os.path.dirname(path), "run.json")) as handle:
        original_test = json.load(handle).get("test")
    if original_test != test:
        raise SystemExit("{}: test settings {} differ from the original run's {}".format(
            experiment, test, original_test))
    with open(path, newline="") as handle:
        reference = {r["plate"]: r["sha256"] for r in csv.DictReader(handle, delimiter="\t")}
    problems = (["only in the original run: " + p for p in sorted(set(reference) - set(checksums))]
                + ["not in the original run: " + p for p in sorted(set(checksums) - set(reference))]
                + ["original CSV differs: " + p for p in sorted(set(reference) & set(checksums))
                   if reference[p] != checksums[p]])
    if problems:
        raise SystemExit("{}: this tree's original images differ from the original run ({}):\n  {}".format(
            experiment, path, "\n  ".join(problems)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("run", help="'{}' or a prediction run name (mmse, sample_0, ...)".format(ORIGINAL_RUN))
    parser.add_argument("--predictions", help="prediction tree with <experiment folder>/.../load_data_with_illum*.csv")
    parser.add_argument("--runs_root", default=RUNS)
    parser.add_argument("--test", action="store_true",
                        help="small test: one plate folder per fidelity group, --test_wells wells each")
    parser.add_argument("--test_wells", type=int, default=TEST_WELLS)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run):
        parser.error("run name: letters, digits, _ . - only")
    if args.test and os.path.realpath(args.runs_root) == os.path.realpath(RUNS):
        parser.error("--test needs its own --runs_root (not {})".format(RUNS))
    if args.test_wells < 2:
        parser.error("--test_wells: at least 2 (the fidelity yardstick needs two wells per plate)")
    test = dict(plates="one per fidelity group", wells=args.test_wells) if args.test else None
    series = "original" if args.run == ORIGINAL_RUN else "microsplit"
    if args.predictions is None:
        if series == "original":
            parser.error("the original run needs --predictions (a tree whose original CSVs to use)")
        args.predictions = os.path.join(POSTERIOR, args.run)
    predictions = os.path.realpath(args.predictions)
    exp = EXPERIMENTS[args.experiment]
    base = os.path.join(predictions, exp["folder"])
    if not os.path.isdir(base):
        raise SystemExit("no {} in {}".format(exp["folder"], predictions))
    root = os.path.join(args.runs_root, args.run, args.experiment)
    plan = os.path.join(root, "plan")
    run_json = os.path.join(plan, "run.json")
    if os.path.isfile(run_json):
        with open(run_json) as handle:
            planned = json.load(handle)
        if planned["predictions"] != predictions:
            raise SystemExit("run {} of {} was planned from {}, not {}; use another run name".format(
                args.run, args.experiment, planned["predictions"], predictions))
        if planned.get("test") != test:
            raise SystemExit("run {} of {} was planned with test settings {}, not {}".format(
                args.run, args.experiment, planned.get("test"), test))
    with open(os.path.join(PIPELINES, "channels.json")) as handle:
        manifest = json.load(handle)

    units, chunks, checksums, test_csvs, groups = [], [], {}, [], set()
    for src0 in sorted(glob.glob(base + "/**/" + SERIES["original"], recursive=True)):
        plate_dir = os.path.dirname(src0)
        rel = os.path.relpath(plate_dir, base)
        # Pipelines are chosen from the original images' batch folder; predicted paths have none.
        with open(src0, newline="") as handle:
            original_rows = list(csv.DictReader(handle))
        spec = exp["spec"](plate_dir, original_rows[0])
        if test:
            group = fidelity_group(args.experiment, rel, spec["analysis"])
            if group in groups:
                continue
            groups.add(group)
        checksums[rel] = sha256(src0)
        keep, predicted = load_channels(manifest, spec)
        src = os.path.join(plate_dir, SERIES[series])
        with open(src, newline="") as handle:
            reader = csv.DictReader(handle)
            fields, rows = reader.fieldnames, list(reader)
        if test:
            skip = {well for (e, plate, _, well, _) in EXCLUDE_FOVS
                    if e == args.experiment and plate == os.path.basename(plate_dir)}
            wells = test_wells(original_rows, args.test_wells, skip)
            rows = [r for r in rows if r["Metadata_Well"] in wells]
            fovs = sorted((r["Metadata_Well"], r["Metadata_Site"]) for r in rows)
            if fovs != sorted((r["Metadata_Well"], r["Metadata_Site"]) for r in original_rows
                              if r["Metadata_Well"] in wells):
                raise SystemExit("{}: the test wells {} have other FOVs than in the original CSV".format(
                    src, sorted(wells)))
            src = os.path.join(plan, "test_csvs", rel, SERIES[series])
            test_csvs.append((src, fields, rows))
            print("{} [test]: wells {}, {} FOVs".format(rel, " ".join(sorted(wells)), len(rows)))
        missing = [c for c in keep if "URL_" + c not in rows[0]]
        if missing:
            raise SystemExit("{}: no image columns {}".format(src, missing))
        # Every predicted channel of the first FOV must have the same dtype.
        dtypes = {tiff_dtype(rows[0]["URL_" + c]) for c in predicted}
        if len(dtypes) != 1 or dtypes - {"uint16", "float32"}:
            raise SystemExit("{}: predicted images are {}, need all uint16 or all float32".format(src, dtypes))
        dtype = dtypes.pop()
        if series == "original" and dtype != "uint16":
            raise SystemExit("{}: original images are {}".format(src, dtype))
        variant = "float32" if dtype == "float32" else "biological_channels"
        pipes = {k: os.path.join(PIPELINES, variant, spec[k]) for k in ("illum", "analysis")}
        for pipe in pipes.values():
            if not os.path.isfile(pipe):
                raise SystemExit("missing pipeline: " + pipe)
        excluded = {i + 1 for i, row in enumerate(rows)
                    if any((args.experiment, os.path.basename(plate_dir), key,
                            row.get("Metadata_Well"), row.get("Metadata_Site")) in EXCLUDE_FOVS
                           for key in (series, args.run))}
        image = spec.get("image", IMAGES + "/cellprofiler-cellprofiler-{}.img".format(spec["version"]))
        unit = len(units) + 1
        units.append(dict(unit=unit, run=args.run, experiment=args.experiment, plate_dir=plate_dir,
                          series=series, source_csv=src, out_dir=os.path.join(root, rel),
                          n_fovs=len(rows) - len(excluded), version=spec["version"], image=image,
                          illum_pipe=pipes["illum"], analysis_pipe=pipes["analysis"],
                          rename=spec.get("rename", ""), cp_args=spec.get("cp_args", ""),
                          binds=spec.get("binds", ""), dtype=dtype, keep=",".join(keep),
                          float32=",".join(predicted) if dtype == "float32" else ""))
        size = -(-len(rows) // 2) if test else exp["chunk"]  # test: two chunks per plate folder
        for first, last in kept_runs(rows, excluded, size):
            chunks.append(dict(chunk=len(chunks) + 1, unit=unit, first=first, last=last))
        if excluded:
            print(f"{rel} [{series}]: image sets {sorted(excluded)} excluded (EXCLUDE_FOVS)")
    if not units:
        raise SystemExit("no {} under {}".format(SERIES["original"], base))
    if series == "microsplit":
        check_originals(args.runs_root, args.experiment, checksums, test)

    os.makedirs(plan, exist_ok=True)
    for path, fields, rows in test_csvs:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    write_tsv(os.path.join(plan, "units.tsv"), UNIT_FIELDS, units)
    write_tsv(os.path.join(plan, "chunks.tsv"), ["chunk", "unit", "first", "last"], chunks)
    if series == "original":
        write_tsv(os.path.join(plan, CHECKSUMS), ["plate", "sha256"],
                  [dict(plate=p, sha256=h) for p, h in sorted(checksums.items())])
    with open(run_json, "w") as handle:
        json.dump(dict(run=args.run, experiment=args.experiment, series=series, predictions=predictions,
                       test=test), handle, indent=1)
        handle.write("\n")
    with open(os.path.join(plan, "resources.env"), "w") as handle:
        handle.write("MEM={mem}\nMERGE_MEM={merge_mem}\nCPUS={cpus}\n".format(**exp))
    print("{} run {} ({} images {}): {} plate folders, {} FOVs, {} analysis chunks -> {}".format(
        args.experiment, args.run, series, sorted({u["dtype"] for u in units}), len(units),
        sum(u["n_fovs"] for u in units), len(chunks), plan))


if __name__ == "__main__":
    main()
