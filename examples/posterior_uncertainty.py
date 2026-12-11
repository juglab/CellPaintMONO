"""Posterior uncertainty against error, per CellProfiler feature, for one group.

Follows each original cell into the mmse run and the posterior sample runs through
the nucleus matches the fidelity runs saved (`tables/object_pairs.csv`), and writes
per feature the error, the uncertainty (disagreement between samples) and their
calibration (`cellpaintmono.fidelity.posterior`).

    python examples/posterior_uncertainty.py cpg0036 U2OS [--max_images 300]

Outputs in <out_root>/<experiment>/<group>/:

* metrics.csv: one row per compartment and feature,
* reliability.csv: error against uncertainty in 10 uncertainty bins per feature,
* cells.npz: values of up to --keep_cells random linked cells (all features, float16),
* info.json: images, cells and runs used.

Large object tables are streamed, so memory holds only the chosen images. Images
are a random subset of those with cells linked in every run (--max_images).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

from cellpaintmono.fidelity import posterior as post

RUNS_ROOT = Path("/project/cell_paint_mono/cellprofiler_runs")
FIDELITY_ROOT = Path("/project/cell_paint_mono/fidelity/dataset")
OUT_ROOT = Path("/project/cell_paint_mono/fidelity/posterior_comparison")
COMPARTMENTS = ["Nuclei", "Cells", "Cytoplasm"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("experiment")
    parser.add_argument("group")
    parser.add_argument("--samples", nargs="+", default=[f"sample_{i}" for i in range(5)])
    parser.add_argument("--max_images", type=int, default=300)
    parser.add_argument("--keep_cells", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs_root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--fidelity_root", type=Path, default=FIDELITY_ROOT)
    parser.add_argument("--out_root", type=Path, default=OUT_ROOT)
    args = parser.parse_args()
    exp, group = args.experiment, args.group
    runs = ["original", "mmse", *args.samples]
    pred_runs = runs[1:]
    out = args.out_root / exp / group
    out.mkdir(parents=True, exist_ok=True)
    # a rerun: the group counts as unfinished until all outputs are rewritten
    (out / "DONE").unlink(missing_ok=True)
    start = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - start:7.0f} s] {msg}", flush=True)

    config = yaml.safe_load(
        open(args.runs_root / "mmse" / "fidelity" / "configs" / exp / f"{group}.yaml")
    )
    channels = config.get("channels")
    pair_files = {
        r: args.fidelity_root / r / exp / group / "tables" / "object_pairs.csv"
        for r in pred_runs
    }
    nuclei = post.linked_nuclei(pair_files)
    all_images = sorted(nuclei[post.IMAGE_ID].unique())
    rng = np.random.default_rng(args.seed)
    if args.max_images and len(all_images) > args.max_images:
        chosen = sorted(rng.choice(all_images, args.max_images, replace=False))
    else:
        chosen = all_images
    nuclei = nuclei[nuclei[post.IMAGE_ID].isin(chosen)].reset_index(drop=True)
    log(f"{exp}/{group}: {len(all_images)} images with linked cells, using {len(chosen)}; "
        f"{len(nuclei)} nuclei linked in all {len(pred_runs)} prediction runs")

    images, tables = {}, {c: {} for c in COMPARTMENTS}
    for run in runs:
        folder = args.runs_root / run / exp / "fidelity_inputs" / group
        images[run] = post.read_images(folder)
        numbers = set(images[run].loc[images[run][post.IMAGE_ID].isin(chosen), "ImageNumber"])
        for comp in COMPARTMENTS:
            tables[comp][run] = post.read_objects(folder / f"{comp}.csv", numbers)
        log(f"  read {run}: " + ", ".join(f"{c} {len(tables[c][run])}" for c in COMPARTMENTS))

    metrics, reliability, saved = [], [], {}
    pick = None
    for comp in COMPARTMENTS:
        linked = post.link_compartment(
            comp, nuclei, tables[comp], images, args.samples, channels=channels
        )
        tables[comp] = None
        metrics.append(post.feature_metrics(linked))
        reliability.append(post.reliability(linked))
        if pick is None:
            n = len(linked.cells)
            pick = np.sort(rng.choice(n, min(n, args.keep_cells), replace=False))
            keys = linked.cells.iloc[pick]
            saved["image_id"] = keys[post.IMAGE_ID].to_numpy().astype(str)
            saved["ref_object"] = keys["ref_object"].to_numpy()
            key_set = set(zip(saved["image_id"], saved["ref_object"], strict=True))
        rows = np.array(
            [(i, r) in key_set for i, r in zip(linked.cells[post.IMAGE_ID],
                                                linked.cells["ref_object"], strict=True)]
        )
        saved[f"{comp}/cells"] = np.flatnonzero(rows)
        saved[f"{comp}/image_id"] = linked.cells.loc[rows, post.IMAGE_ID].to_numpy().astype(str)
        saved[f"{comp}/ref_object"] = linked.cells.loc[rows, "ref_object"].to_numpy()
        saved[f"{comp}/features"] = linked.features["feature"].to_numpy().astype(str)
        saved[f"{comp}/original"] = linked.original[rows].astype(np.float16)
        saved[f"{comp}/mmse"] = linked.mmse[rows].astype(np.float16)
        saved[f"{comp}/samples"] = linked.samples[:, rows].astype(np.float16)
        log(f"  {comp}: {len(linked.cells)} linked cells, {len(linked.features)} features")

    import pandas as pd

    m = pd.concat(metrics, ignore_index=True)
    m.insert(0, "group", group)
    m.insert(0, "experiment", exp)
    # write to a temporary name first, so readers never see a half-written table
    m.to_csv(out / "metrics.csv.tmp", index=False)
    os.replace(out / "metrics.csv.tmp", out / "metrics.csv")
    r = pd.concat(reliability, ignore_index=True)
    r.insert(0, "group", group)
    r.insert(0, "experiment", exp)
    r.to_csv(out / "reliability.csv.tmp", index=False)
    os.replace(out / "reliability.csv.tmp", out / "reliability.csv")
    np.savez_compressed(out / "cells.tmp.npz", **saved)
    os.replace(out / "cells.tmp.npz", out / "cells.npz")
    info = {
        "experiment": exp,
        "group": group,
        "runs": runs,
        "images_with_linked_cells": len(all_images),
        "images_used": len(chosen),
        "linked_nuclei": int(len(nuclei)),
        "channels": channels,
        "seed": args.seed,
        "seconds": round(time.time() - start),
    }
    (out / "info.json").write_text(json.dumps(info, indent=1))
    (out / "DONE").write_text("ok\n")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
