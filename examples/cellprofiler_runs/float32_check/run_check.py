"""Check the biological_channels / float32 pipeline variants on a few FOVs (local, no Slurm).

    python3 run_check.py <case> [--fovs 2] [--out DIR]
    python3 run_check.py all  [--fovs 2] [--out DIR] [--jobs 3]

Per case (one plate folder of the posterior mmse predictions), three series run through
the real runner (run_step.sh illum, analysis, merge) with a small plan of three units:

  A  original uint16 images                     -> examples/cellprofiler_pipelines/biological_channels/
  B  float32 copies of the same pixel values    -> examples/cellprofiler_pipelines/float32/
  C  MicroSplit mmse predictions (float32)      -> examples/cellprofiler_pipelines/float32/

A and B must agree (B tests the rescaling only); C vs A shows that predictions land on the
original intensity scale. Raw channels (cpg0029 brightfield) are the same real image in
all three. Output: <out>/runs/<case>/{plan,A,B,C,float_copies,source}/ and <out>/fovs.csv.
Needs numpy, tifffile and imagecodecs (some original images are LZW-compressed; the system
python3 has them, the CellPaintMONO .venv lacks imagecodecs) and apptainer. run_step.sh's
merge step uses the CellPaintMONO .venv itself.
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.dirname(HERE)
sys.path.insert(0, RUNNER)
import plan  # noqa: E402

OUT = "/project/cell_paint_mono/cellpaintmono/workflow_tests/float32_pipeline_check"
PRED = "/project/cell_paint_mono/predictions_posterior/mmse"
# case: (experiment, plate folder under PRED, or a batch name to find the first such folder)
CASES = {
    "cpg0000": ("cpg0000", "cpg0000-jump-pilot/random_wells/U2OS/BR00117025__2020-11-06T06_00_19-Measurement1"),
    "cpg0029_batch1": ("cpg0029", "cpg0029-chroma-pilot/standard_cp/BR00122250"),
    "cpg0029_batch2": ("cpg0029", "cpg0029-chroma-pilot/phalloidin_400ls/BR00122247"),
    "cpg0029_batch3": ("cpg0029", "cpg0029-chroma-pilot/post_chromalive_cp/BR00122248"),
    "cpg0029_batch5": ("cpg0029", "cpg0029-chroma-pilot/chromalive/BR00122249"),
    "cpg0036": ("cpg0036", "cpg0036-EU-OS-bioactives/U2OS/FMP_U2OS_B1001_R2"),
    "cpg0039_dili": ("cpg0039", "batch:2022_06_07_DILI"),
    "cpg0039_agnp": ("cpg0039", "batch:2021_10_08_AgNPViability"),
}
SERIES = {"A": ("original", "biological_channels"), "B": ("float32_copy", "float32"),
          "C": ("microsplit_mmse", "float32")}


def plate_folder(exp, where):
    if not where.startswith("batch:"):
        return os.path.join(PRED, where)
    folder = plan.EXPERIMENTS[exp]["folder"]
    for f in sorted(glob.glob("{}/{}/**/load_data_with_illum_original.csv".format(PRED, folder), recursive=True)):
        with open(f, newline="") as handle:
            if plan.batch_of(next(csv.DictReader(handle))) == where[6:]:
                return os.path.dirname(f)
    raise SystemExit("no plate folder for " + where)


def write_csv(path, rows, fields=None):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]), delimiter="\t" if path.endswith(".tsv") else ",",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_case(case, n_fovs, out):
    exp, where = CASES[case]
    plate_dir = plate_folder(exp, where)
    with open(os.path.join(plate_dir, "load_data_with_illum_original.csv"), newline="") as handle:
        orig = list(csv.DictReader(handle))
    with open(os.path.join(plate_dir, "load_data_with_illum.csv"), newline="") as handle:
        pred = list(csv.DictReader(handle))
    spec = plan.EXPERIMENTS[exp]["spec"](plate_dir, orig[0])
    with open(os.path.join(plan.PIPELINES, "channels.json")) as handle:
        keep, predicted = plan.load_channels(json.load(handle), spec)

    base = os.path.join(out, "runs", case)
    for sub in ("plan", "float_copies", "source"):
        os.makedirs(os.path.join(base, sub), exist_ok=True)
    # FOVs a third into the plate (away from edge wells), same rows in both CSVs
    rows = [len(orig) // 3 + i for i in range(n_fovs)]
    sources = {"A": [], "B": [], "C": []}
    for i in rows:
        o, p = orig[i], pred[i]
        if (o["Metadata_Well"], o["Metadata_Site"]) != (p["Metadata_Well"], p["Metadata_Site"]):
            raise SystemExit("row {} differs between the two CSVs".format(i))
        b = dict(o)
        for ch in predicted:
            image = tifffile.imread(o["URL_" + ch])
            if image.dtype != np.uint16:
                raise SystemExit("original not uint16: " + o["URL_" + ch])
            copy = os.path.join(base, "float_copies", "{}_{}_{}.tif".format(o["Metadata_Well"], o["Metadata_Site"], ch))
            if not os.path.exists(copy):
                tifffile.imwrite(copy, image.astype(np.float32))
            b["URL_" + ch] = copy
        sources["A"].append(o)
        sources["B"].append(b)
        sources["C"].append(p)

    image = spec.get("image", plan.IMAGES + "/cellprofiler-cellprofiler-{}.img".format(spec["version"]))
    units, chunks = [], []
    for n, (key, (series, variant)) in enumerate(SERIES.items(), 1):
        src = os.path.join(base, "source", key + "_load_data.csv")
        write_csv(src, sources[key])
        dtype = plan.tiff_dtype(sources[key][0]["URL_" + predicted[0]])
        if dtype != ("uint16" if variant == "biological_channels" else "float32"):
            raise SystemExit("{} {}: predicted images are {}".format(case, key, dtype))
        units.append(dict(unit=n, experiment=exp, plate_dir=plate_dir, series=series, source_csv=src,
                          out_dir=os.path.join(base, key), n_fovs=len(rows), version=spec["version"],
                          image=image, illum_pipe=os.path.join(plan.PIPELINES, variant, spec["illum"]),
                          analysis_pipe=os.path.join(plan.PIPELINES, variant, spec["analysis"]),
                          rename=spec.get("rename", ""), cp_args=spec.get("cp_args", ""),
                          binds=spec.get("binds", ""), dtype=dtype, keep=",".join(keep),
                          float32=",".join(predicted) if variant == "float32" else ""))
        chunks.append(dict(chunk=n, unit=n, first=1, last=len(rows)))
    write_csv(os.path.join(base, "plan", "units.tsv"), units, plan.UNIT_FIELDS)
    write_csv(os.path.join(base, "plan", "chunks.tsv"), chunks, ["chunk", "unit", "first", "last"])

    env = dict(os.environ, CP_RUNS_DIR=RUNNER)
    for n, key in enumerate(SERIES, 1):
        for step in ("illum", "analysis", "merge"):
            print("{} {} {}".format(case, key, step), flush=True)
            log = os.path.join(base, key + "_" + step + ".log")
            with open(log, "w") as handle:
                result = subprocess.run(["bash", os.path.join(RUNNER, "run_step.sh"), step,
                                         os.path.join(base, "plan"), str(n)],
                                        stdout=handle, stderr=subprocess.STDOUT, env=env)
            if result.returncode:
                raise SystemExit("{} {} {} failed, see {}".format(case, key, step, log))
    return [dict(case=case, experiment=exp, plate_folder=os.path.relpath(plate_dir, PRED),
                 batch=plan.batch_of(orig[0]), row=i + 1, well=orig[i]["Metadata_Well"],
                 site=orig[i]["Metadata_Site"], cellprofiler=spec["version"],
                 illum_pipeline=spec["illum"], analysis_pipeline=spec["analysis"],
                 predicted_channels=",".join(predicted),
                 raw_channels=",".join(c for c in keep if c not in predicted)) for i in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", choices=sorted(CASES) + ["all"])
    parser.add_argument("--fovs", type=int, default=2)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    cases = sorted(CASES) if args.case == "all" else [args.case]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda c: run_case(c, args.fovs, args.out), cases))
    fovs = [row for rows in results for row in rows]
    path = os.path.join(args.out, "fovs.csv")
    if args.case != "all" and os.path.exists(path):  # keep the other cases' rows
        with open(path, newline="") as handle:
            fovs = [r for r in csv.DictReader(handle) if r["case"] not in cases] + fovs
    write_csv(path, sorted(fovs, key=lambda r: (r["case"], int(r["row"]))))
    print("done:", ", ".join(cases))


if __name__ == "__main__":
    main()
