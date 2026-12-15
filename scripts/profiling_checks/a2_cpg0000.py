"""A2 check for cpg0000: our profiling steps on the authors' published data must reproduce their profiles.

Each step starts from the published output of the previous step:
1. aggregate: published sqlite -> vs published per-plate profiles
2. annotate -> vs published _augmented
3. normalize(_negcon) -> vs published _normalized(_negcon)
4. feature_select(_negcon), level batch, all plates -> vs published _feature_select(_negcon)_batch

Results go to <out>/a2_summary.json.

Usage:
    uv run python scripts/profiling_checks/a2_cpg0000.py --sif PATH.sif --out DIR [--steps 1,2,3,4]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

from cellpaintmono.profiling.check import compare_profiles

REPO = Path(__file__).resolve().parents[2]
AUTHORS = Path("/project/cell_paint_mono/2024_Chandrasekaran_NatureMethods")
BATCH = "2020_11_04_CPJUMP1"
PLATE = "BR00116991"
BACKEND = Path("/project/cell_paint_mono/downstream_reproduction/cpg0000/published_backend") / PLATE / f"{PLATE}.sqlite"
CONFIG = REPO / "configs/profiling/cpg0000/cpg0000.yml"


def published(plate: str, suffix: str = "") -> Path:
    return AUTHORS / "profiles" / BATCH / plate / f"{plate}{suffix}.csv.gz"


def step(sif: Path, *args: str, cwd: Path) -> None:
    binds = ["/project/cell_paint_mono", str(REPO), str(cwd)]
    cmd = ["apptainer", "exec", "--cleanenv", *sum((["-B", b] for b in binds), []), str(sif),
           "python", str(REPO / "bin/pycytominer_step.py"), *args]
    print("+", " ".join(cmd[-12:]), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


def check(ours: Path, theirs: Path) -> dict:
    result = compare_profiles(pd.read_csv(ours, low_memory=False), pd.read_csv(theirs, low_memory=False))
    out = asdict(result)
    out.update(passed=result.passed, identical_structure=result.identical_structure,
               ours=str(ours), published=str(theirs))
    for key in ("features_only_ours", "features_only_published"):
        out[key + "_n"] = len(out[key])
        out[key] = out[key][:20]
    print(f"  {'PASS' if result.passed else 'DIFF'}  rows {result.n_rows_matched}/{result.n_rows_published}  "
          f"features {result.n_features_ours}/{result.n_features_published}  max rel {result.max_rel_diff:.3g}  "
          f"outside tol {result.n_values_outside_tolerance}", flush=True)
    return out


def platemap_of(plate: str) -> tuple[Path, Path]:
    meta = AUTHORS / "metadata"
    barcodes = pd.read_csv(meta / "platemaps" / BATCH / "barcode_platemap.csv", dtype=str)
    name = barcodes.set_index("Assay_Plate_Barcode").loc[plate, "Plate_Map_Name"]
    modality = name.split("_")[1]  # JUMP-Target-1_<modality>_platemap
    return meta / "platemaps" / BATCH / "platemap" / f"{name}.txt", meta / "external_metadata" / f"JUMP-Target-1_{modality}_metadata.tsv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sif", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", default="1,2,3,4")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    steps = set(args.steps.split(","))
    summary_path = out / "a2_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    cfg = ["--config", str(CONFIG)]

    if "1" in steps:
        step(args.sif, "aggregate", *cfg, "--sqlite", str(BACKEND), "--output", str(out / f"{PLATE}.csv.gz"),
             "--versions", str(out / "versions_aggregate.yml"), cwd=out)
        summary["1_aggregate"] = check(out / f"{PLATE}.csv.gz", published(PLATE))

    if "2" in steps:
        platemap, external = platemap_of(PLATE)
        step(args.sif, "annotate", *cfg, "--profiles", str(published(PLATE)), "--platemap", str(platemap),
             "--external", str(external), "--output", str(out / f"{PLATE}_augmented.csv.gz"),
             "--versions", str(out / "versions_annotate.yml"), cwd=out)
        summary["2_annotate"] = check(out / f"{PLATE}_augmented.csv.gz", published(PLATE, "_augmented"))

    if "3" in steps:
        for section, suffix in [("normalize", "_normalized"), ("normalize_negcon", "_normalized_negcon")]:
            step(args.sif, "normalize", *cfg, "--section", section, "--profiles", str(published(PLATE, "_augmented")),
                 "--output", str(out / f"{PLATE}{suffix}.csv.gz"), "--versions", str(out / f"versions_{section}.yml"), cwd=out)
            summary[f"3_{section}"] = check(out / f"{PLATE}{suffix}.csv.gz", published(PLATE, suffix))

    if "4" in steps:
        fs_config = yaml.safe_load_all(open(REPO / "configs/profiling/cpg0000/authors/config_compounds_crispr_orf_feature_select.yml"))
        plates = [str(p["name"]) for doc in fs_config if "batch" in doc for p in doc["plates"] if p["process"]]
        for section, norm_suffix, suffix in [("feature_select", "_normalized", ""), ("feature_select_negcon", "_normalized_negcon", "negcon")]:
            fs_out = out / section
            step(args.sif, "feature_select", *cfg, "--section", section, "--batch", BATCH,
                 "--profiles", *[str(published(p, norm_suffix)) for p in plates], "--suffix", suffix,
                 "--outdir", str(fs_out), "--versions", str(out / f"versions_{section}.yml"), cwd=out)
            tag = f"_normalized_feature_select{'_' + suffix if suffix else ''}_batch"
            summary[f"4_{section}"] = {p: check(fs_out / f"{p}{tag}.csv.gz", published(p, tag)) for p in plates[:3]}
            summary[f"4_{section}"]["n_plates"] = len(plates)

    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
