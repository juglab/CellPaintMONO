"""Write the PROFILING samplesheet of the cpg0036 subsets (run with any Python 3).

    python examples/cpg0036/profiling/make_samplesheet.py CONFIG OUT.csv

One row per plate folder and series. No platemaps (the authors' notebooks annotate later), no
excluded FOVs.
"""
import csv
import os
import sys

RUNS = "/project/cell_paint_mono/cellprofiler_runs"
SERIES = {"original_subset": "original", "microsplit_predicted_subset": "mmse"}


def main(config, out):
    rows = []
    for series, folder in SERIES.items():
        for line in ["HepG2", "U2OS"]:
            base = f"{RUNS}/{folder}/cpg0036/{line}"
            for plate in sorted(os.listdir(base)):
                merged = f"{base}/{plate}/merged"
                if not os.path.exists(f"{merged}/Image.csv"):
                    raise SystemExit(f"missing: {merged}")
                site = plate.split("_")[0]
                # plate = B1001_R<n>, the Metadata_Plate inside the files
                rows.append([series, f"{site}_{line}", plate.split("_", 2)[2], merged, "", "", "", config])
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["series", "batch", "plate", "merged", "platemap", "external", "exclude", "config"])
        writer.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
