"""Write a PROFILING samplesheet for the cpg0039 subsets (plain Python 3).

    python examples/cpg0039/profiling/make_samplesheet.py agnp|dili CONFIG OUT.csv

AgNP and DILI are two runs because the authors aggregate them differently (mean vs median).
AgNP uses the authors' figure labels in platemaps_agnp_figure/, DILI the deposited platemap.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = "/project/cell_paint_mono/cellprofiler_runs"
META = "/project/cell_paint_mono/cpg0039-garcia-fossa-livecellpainting/unicamp/workspace/metadata/platemaps"
EXCLUDE = "/project/cell_paint_mono/claude/cpg0039-garcia-fossa-livecellpainting/data_for_unmixing/Huh7_test/excluded_fovs.csv"
SERIES = {"original_subset": "original", "microsplit_predicted_subset": "mmse"}
PLATES = {
    "agnp": ("2021_10_08_AgNPViability", ["211008_092824_Plate_1", "211015_065907_Plate_1", "211020_085918_Plate_1"]),
    "dili": ("2022_06_07_DILI", ["220607_092050_Plate_1", "220608_152238_Plate_1", "220617_090443_Plate_1"]),
}


def main(which, config, out):
    batch, plates = PLATES[which]
    rows = []
    for series, folder in SERIES.items():
        for plate in plates:
            merged = f"{RUNS}/{folder}/cpg0039/Huh7/{plate}/merged"
            if not os.path.exists(f"{merged}/Image.csv"):
                raise SystemExit(f"missing: {merged}")
            platemap = (f"{HERE}/platemaps_agnp_figure/{plate}.txt" if which == "agnp"
                        else f"{META}/2022_06_07_DILI/platemap/platemap_dili.txt")
            rows.append([series, batch, plate, merged, platemap, "", EXCLUDE, config])
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["series", "batch", "plate", "merged", "platemap", "external", "exclude", "config"])
        writer.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
