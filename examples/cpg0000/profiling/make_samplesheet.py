"""Write the PROFILING samplesheet of the cpg0000 subsets (run with any Python 3).

    python examples/cpg0000/profiling/make_samplesheet.py CONFIG OUT.csv

One row per plate, design (gene_subset, random_wells), cell line (A549, U2OS) and series
(original_subset, microsplit_predicted_subset). The batch is the design: feature selection runs
over all subset plates of a design together, both cell lines (the authors ran it over all plates
of the batch). Platemaps and external metadata are the authors' (2024_Chandrasekaran_NatureMethods).
"""

import csv
import os
import sys

RUNS = "/project/cell_paint_mono/cellprofiler_runs"
META = "/project/cell_paint_mono/2024_Chandrasekaran_NatureMethods/metadata"
UNMIX = "/project/cell_paint_mono/claude/cpg0000-jump-pilot/data_for_unmixing"
SERIES = {"original_subset": "original", "microsplit_predicted_subset": "mmse"}


def main(config, out):
    with open(f"{META}/platemaps/2020_11_04_CPJUMP1/barcode_platemap.csv") as handle:
        platemap_of = {r["Assay_Plate_Barcode"]: r["Plate_Map_Name"] for r in csv.DictReader(handle)}
    rows = []
    for series, folder in SERIES.items():
        for design in ["gene_subset", "random_wells"]:
            for line in ["A549", "U2OS"]:
                base = f"{RUNS}/{folder}/cpg0000/{design}/{line}"
                exclude = f"{UNMIX}/{design}_{line}_test/excluded_fovs.csv"
                for plate_dir in sorted(os.listdir(base)):
                    merged = f"{base}/{plate_dir}/merged"
                    if not os.path.exists(f"{merged}/DONE"):
                        raise SystemExit(f"not finished: {merged}")
                    plate = plate_dir.split("__")[0]
                    platemap = platemap_of[plate]  # e.g. JUMP-Target-1_compound_platemap
                    kind = platemap.split("_")[1]   # compound, crispr, orf
                    rows.append([series, f"2020_11_04_CPJUMP1_{design}", plate, merged,
                                 f"{META}/platemaps/2020_11_04_CPJUMP1/platemap/{platemap}.txt",
                                 f"{META}/external_metadata/JUMP-Target-1_{kind}_metadata.tsv",
                                 exclude if os.path.exists(exclude) else "", config])
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["series", "batch", "plate", "merged", "platemap", "external", "exclude", "config"])
        writer.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
