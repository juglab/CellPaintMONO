"""Write LoadData CSVs for the CellProfiler runs from a prediction-folder load_data file.

The prediction folders hold `load_data_with_illum{,_original}.csv` with `URL_<image>`
columns (plain absolute paths). Their `URL_Illum*` columns point at deposited
illumination functions and are dropped: every series computes its own (DECISIONS
2026-11-23).

    illum:    all rows, image columns only            -> input of the illum pipeline
    analysis: all rows (or the first --rows) + Illum columns for every <plate>_Illum<name>.npy
              found in --illum_dir                    -> input of the analysis pipeline

--keep lists the image columns the pipelines use (examples/cellprofiler_pipelines/channels.json);
the others (channels MicroSplit did not unmix) are left out, because LoadData loads every
image column it is given. --float32 lists the float32 predicted channels: they are named
<name>Float32 (after --rename), the input of the float32/ pipelines' ImageMath rescaling.

Standard library only; runs with the Python inside the CellProfiler image.
"""

import argparse
import csv
import os
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["illum", "analysis"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--illum_dir", help="Folder with <plate>_Illum<name>.npy")
    parser.add_argument("--rows", type=int, help="Analysis rows to keep (default: all)")
    parser.add_argument("--rename", default="", help="old=new image names, comma-separated")
    parser.add_argument("--keep", default="", help="image columns to keep (default: all), comma-separated")
    parser.add_argument("--float32", default="", help="image columns loaded as <name>Float32, comma-separated")
    args = parser.parse_args()
    renames = dict(pair.split("=") for pair in args.rename.split(",") if pair)
    keep = set(filter(None, args.keep.split(",")))
    float32 = set(filter(None, args.float32.split(",")))
    if keep and not float32 <= keep:
        sys.exit("--float32 channels not in --keep: " + ",".join(sorted(float32 - keep)))

    with open(args.input, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.mode == "analysis" and args.rows:
        rows = rows[: args.rows]

    missing = sorted(c for c in keep | float32 if "URL_" + c not in rows[0])
    if missing:
        sys.exit("no image columns for " + ",".join(missing) + " in " + args.input)
    out_rows = []
    for row in rows:
        out = {}
        for key, value in row.items():
            if key.startswith("URL_Illum"):
                continue
            if key.startswith("URL_"):
                if keep and key[4:] not in keep:
                    continue
                name = renames.get(key[4:], key[4:]) + ("Float32" if key[4:] in float32 else "")
                if not os.path.isfile(value):
                    sys.exit("missing image: " + value)
                out["PathName_" + name] = os.path.dirname(value)
                out["FileName_" + name] = os.path.basename(value)
            else:
                out[key] = value
        if args.mode == "analysis":
            plate = row["Metadata_Plate"]
            prefix = plate + "_Illum"
            found = sorted(f for f in os.listdir(args.illum_dir)
                           if f.startswith(prefix) and f.endswith(".npy"))
            if not found:
                sys.exit("no " + prefix + "*.npy in " + args.illum_dir)
            for fname in found:
                name = "Illum" + fname[len(prefix):-4]
                name = renames.get(name, name)
                out["PathName_" + name] = os.path.abspath(args.illum_dir)
                out["FileName_" + name] = fname
        out_rows.append(out)

    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    print("{}: {} rows -> {}".format(args.mode, len(out_rows), args.output))


if __name__ == "__main__":
    main()
