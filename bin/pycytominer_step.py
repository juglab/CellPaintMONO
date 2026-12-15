#!/usr/bin/env python
"""One pycytominer profiling step, configured by a profiling-recipe style YAML.

Runs in the reproduced paper's container: Python 3.7 syntax and only the standard library,
pandas, numpy, yaml and pycytominer. Steps mirror the Broad profiling recipe
(`profiles/profile.py`, RunPipeline); steps and keys the recipe lacks are off by default.

Usage:
    pycytominer_step.py aggregate      --config C --sqlite P.sqlite --plate P --output P.csv.gz
    pycytominer_step.py annotate       --config C --profiles P.csv.gz --platemap M.txt
                                       [--external E.tsv] --output P_augmented.csv.gz
    pycytominer_step.py normalize      --config C --section normalize_negcon
                                       --profiles P_augmented.csv.gz --output P_normalized_negcon.csv.gz
    pycytominer_step.py drop_features  --config C --profiles IN.csv.gz --output OUT.csv.gz
    pycytominer_step.py feature_select --config C --section feature_select_negcon
                                       --batch B --profiles P1.csv.gz P2.csv.gz ...
                                       --suffix negcon --outdir DIR
"""

import argparse
import os
import re
import sys

import pandas as pd
import yaml

import pycytominer
from pycytominer import annotate, feature_select, normalize
from pycytominer.cyto_utils import get_default_linking_cols, infer_cp_features, output


# --------------------------------------------------------------------------- config


def deep_merge(base, overlay):
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path):
    """Read the pipeline document (first YAML document) of a recipe config.

    `based_on: <path or list>` loads those configs first (relative to this config's folder);
    the remaining keys override them section by section.
    """
    with open(path) as handle:
        documents = [doc for doc in yaml.safe_load_all(handle) if doc]
    pipeline = documents[0]
    bases = pipeline.pop("based_on", [])
    if isinstance(bases, str):
        bases = [bases]
    merged = {}
    for base in bases:
        base_path = base if os.path.isabs(base) else os.path.join(os.path.dirname(os.path.abspath(path)), base)
        merged = deep_merge(merged, load_config(base_path))
    return deep_merge(merged, pipeline)


def pipeline_options(pipeline):
    """Mirror of recipe utils.get_pipeline_options / process_pipeline."""
    options = pipeline["options"]
    compression = options["compression"] if "compression" in options else "None"
    # The recipe passes the text "None"; pycytominer 0.2.0+ accepts only the value None.
    if compression == "None" and not package_version("pycytominer").startswith("0.1"):
        compression = None
    return {
        "compression": compression,
        "float_format": options["float_format"] if "float_format" in options else None,
    }


def compartments_of(pipeline):
    return pipeline["compartments"]


def noncanonical(pipeline):
    canonical = ["cells", "cytoplasm", "nuclei"]
    return [c for c in compartments_of(pipeline) if c.lower() not in canonical]


def features_for(pipeline, section, df):
    """Recipe rule: 'infer' with noncanonical compartments infers features of all compartments."""
    features = section.get("features", "infer")
    if features == "infer" and noncanonical(pipeline):
        features = infer_cp_features(df, compartments=compartments_of(pipeline))
    return features


def package_version(name):
    try:
        from importlib.metadata import version
    except ImportError:  # Python 3.7
        from pkg_resources import get_distribution

        return get_distribution(name).version
    return version(name)


def write_versions(path, process):
    """nf-core style versions.yml (pycytominer commit builds report their version string)."""
    with open(path, "w") as handle:
        handle.write('"{}":\n'.format(process))
        handle.write("    pycytominer: {}\n".format(package_version("pycytominer")))
        handle.write("    pandas: {}\n".format(pd.__version__))
        handle.write("    python: {}\n".format(sys.version.split()[0]))


# --------------------------------------------------------------------------- steps


def step_aggregate(args, pipeline):
    """Mirror of RunPipeline.pipeline_aggregate (SingleCells on the SQLite backend)."""
    from pycytominer.cyto_utils.cells import SingleCells

    steps = pipeline["aggregate"]
    opts = pipeline_options(pipeline)
    strata = [steps["plate_column"], steps["well_column"]]
    if "site_column" in steps:
        strata += [steps["site_column"]]

    # Mirror of recipe utils.create_linking_columns.
    linking = get_default_linking_cols()
    for compartment in noncanonical(pipeline):
        linking[compartment] = {"cytoplasm": "ObjectNumber"}
        linking["cytoplasm"][compartment] = "Cytoplasm_Parent_{}".format(compartment.capitalize())

    # Positional, as in the recipe: the keyword name changed between pycytominer versions.
    sql = "sqlite:///" + os.path.abspath(args.sqlite)
    kwargs = dict(
        strata=strata,
        compartments=compartments_of(pipeline),
        compartment_linking_cols=linking,
        aggregation_operation=steps["method"],
        fields_of_view=steps["fields"],
        object_feature=steps.get("object_feature", "Metadata_ObjectNumber"),
    )
    categories = list(steps.get("image_feature_categories") or [])  # null switches it off
    # "Count": newer pycytominer adds per-well sums of Image Count_* as Metadata_Count_*;
    # older versions cannot, so this step adds them itself.
    add_counts = "Count" in categories
    categories = [c for c in categories if c != "Count"]
    if categories:
        kwargs["add_image_features"] = True
        kwargs["image_feature_categories"] = categories
    if steps.get("blank_as_zero"):
        count_blanks_as_zero()
    sc = SingleCells(sql, **kwargs)
    if steps.get("cell_filter"):
        profiles = aggregate_filtered_cells(sc, steps, strata)
        output(df=profiles, output_filename=args.output,
               compression_options=opts["compression"], float_format=opts["float_format"])
        return
    if not add_counts:
        sc.aggregate_profiles(
            output_file=args.output,
            compression_options=opts["compression"],
            float_format=opts["float_format"],
        )
        return
    profiles = sc.aggregate_profiles()
    counts = image_counts(args.sqlite, strata)
    profiles = profiles.merge(counts, on=strata, how="left")
    metadata = [c for c in profiles.columns if c.startswith("Metadata_") and c not in counts.columns]
    before = metadata.index("Metadata_Object_Count") if "Metadata_Object_Count" in metadata else len(metadata)
    order = metadata[:before] + [c for c in counts.columns if c not in strata] + metadata[before:]
    profiles = profiles[order + [c for c in profiles.columns if c not in order]]
    output(df=profiles, output_filename=args.output,
           compression_options=opts["compression"], float_format=opts["float_format"])


def count_blanks_as_zero():
    """Make blank per-cell measurements count as 0 in well aggregates (`aggregate.blank_as_zero`).

    The published cpg0000 databases store blanks as the text 'nan' and the authors' well means
    counted them as 0; our tables store NULL, which pycytominer would skip.
    """
    import pycytominer.cyto_utils.cells as cells_module

    original = cells_module.aggregate

    def aggregate_blank_as_zero(population_df, features, **kwargs):
        population_df = population_df.copy()
        population_df[features] = population_df[features].fillna(0)
        return original(population_df=population_df, features=features, **kwargs)

    cells_module.aggregate = aggregate_blank_as_zero


def aggregate_filtered_cells(sc, steps, strata):
    """Drop cells with non-finite values and HBOS outliers, then aggregate per well.

    Follows the cpg0036 Methods text (the authors' code is unpublished). Config `aggregate.cell_filter`:
    method hbos, HBOS arguments, and `drop_feature_patterns` excluded from the filter and profiles.
    """
    import numpy as np
    from pycytominer import aggregate

    settings = dict(steps["cell_filter"])
    if settings.pop("method", "hbos") != "hbos":
        raise SystemExit("aggregate.cell_filter: only method hbos is implemented")
    from pyod.models.hbos import HBOS

    drop = settings.pop("drop_feature_patterns", [])
    cells = sc.merge_single_cells()
    features = [f for f in infer_cp_features(cells) if not any(p in f for p in drop)]
    values = cells[features].apply(pd.to_numeric, errors="coerce").astype("float64")
    finite = np.isfinite(values.to_numpy()).all(axis=1)
    detector = HBOS(**settings)
    detector.fit(values.to_numpy()[finite])
    keep = np.zeros(len(cells), dtype=bool)
    keep[np.flatnonzero(finite)[detector.labels_ == 0]] = True
    print("cell filter: {} cells, {} with missing or infinite values, {} HBOS outliers, {} kept".format(
        len(cells), int((~finite).sum()), int((detector.labels_ == 1).sum()), int(keep.sum())), file=sys.stderr)
    kept = cells.loc[keep, strata + features].copy()
    kept[features] = values.loc[keep, features]
    profiles = aggregate(kept, strata=strata, features=features, operation=steps["method"])
    counts = kept.groupby(strata).size().rename("Metadata_Object_Count").reset_index()
    profiles = counts.merge(profiles, on=strata, how="right")
    return profiles[strata + ["Metadata_Object_Count"] + features]


def image_counts(sqlite_path, strata):
    """Image-table Count_* columns summed per well, named Metadata_Count_*."""
    import sqlite3

    con = sqlite3.connect("file:{}?mode=ro".format(os.path.abspath(sqlite_path)), uri=True)
    try:
        columns = [row[1] for row in con.execute("PRAGMA table_info(Image)")]

        def find(name):
            for candidate in (name, "Image_" + name):
                if candidate in columns:
                    return candidate
            raise SystemExit("Image table has no column {}".format(name))

        keys = [find(c) for c in strata]
        count_cols = [c for c in columns if c.startswith("Count_") or c.startswith("Image_Count_")]
        query = "SELECT {} FROM Image".format(", ".join('"{}"'.format(c) for c in keys + count_cols))
        image = pd.read_sql_query(query, con)
    finally:
        con.close()
    image.columns = strata + ["Metadata_" + c.replace("Image_", "", 1) for c in count_cols]
    counts = image.groupby(strata, dropna=False).sum().reset_index()
    for column in counts.columns[len(strata):]:  # whole numbers, as published
        if counts[column].notna().all() and (counts[column] % 1 == 0).all():
            counts[column] = counts[column].astype("int64")
    return counts


def step_annotate(args, pipeline):
    """Mirror of RunPipeline.pipeline_annotate."""
    steps = pipeline["annotate"]
    opts = pipeline_options(pipeline)
    plate_map = pd.read_csv(args.platemap, sep="\t")
    plate_map.columns = [c if c.startswith("Metadata_") else "Metadata_" + c for c in plate_map.columns]
    join_on = [pipeline["platemap_well_column"], steps["well_column"]]
    kwargs = dict(
        profiles=args.profiles,
        platemap=plate_map,
        join_on=join_on,
        output_file=args.output,
        compression_options=opts["compression"],
        float_format=opts["float_format"],
        clean_cellprofiler=True,
    )
    if steps.get("external", {}).get("perform"):
        if not args.external:
            raise SystemExit("annotate.external.perform is true but --external was not given")
        merge_column = steps["external"]["merge_column"]
        column = merge_column if merge_column.startswith("Metadata") else "Metadata_" + merge_column
        kwargs.update(
            external_metadata=pd.read_csv(args.external, sep="\t"),
            external_join_left=[column],
            external_join_right=[column],
        )
    annotate(**kwargs)


def step_normalize(args, pipeline):
    """Mirror of RunPipeline.pipeline_normalize.

    Default samples: "all", or negcon wells for `*negcon` sections; a section may set `samples:`.
    """
    section = pipeline[args.section]
    opts = pipeline_options(pipeline)
    default_samples = "Metadata_control_type == 'negcon'" if args.section.endswith("negcon") else "all"
    samples = section.get("samples", default_samples)
    profiles = args.profiles
    features = section["features"]
    if features == "infer" and noncanonical(pipeline):
        features = infer_cp_features(pd.read_csv(profiles), compartments=compartments_of(pipeline))
    kwargs = dict(
        profiles=profiles,
        features=features,
        image_features=section.get("image_features", False),
        samples=samples,
        method=section["method"],
        output_file=args.output,
        compression_options=opts["compression"],
        float_format=opts["float_format"],
    )
    if "mad_robustize_fudge_factor" in section:
        kwargs["mad_robustize_epsilon"] = float(section["mad_robustize_fudge_factor"])
    normalize(**kwargs)


def step_drop_features(args, pipeline):
    """Drop feature columns matching `drop_features.pattern` and write the dropped names."""
    section = pipeline["drop_features"]
    opts = pipeline_options(pipeline)
    df = pd.read_csv(args.profiles)
    pattern = re.compile(section["pattern"])
    dropped = [c for c in df.columns if not c.startswith("Metadata_") and pattern.search(c)]
    output(
        df=df.drop(columns=dropped),
        output_filename=args.output,
        compression_options=opts["compression"],
        float_format=opts["float_format"],
    )
    pd.DataFrame({"feature": dropped, "rule": "drop_features:" + section["pattern"]}).to_csv(
        args.output.replace(".csv.gz", "_dropped.csv"), index=False
    )


FEATURE_SELECT_ARGS = ["samples", "na_cutoff", "corr_threshold", "corr_method", "freq_cut",
                       "unique_cut", "outlier_cutoff", "blocklist_file"]


def selection_is_sequential():
    """True if this pycytominer runs selection operations one after another.

    Up to 0.2.0 every operation sees all features; from 1.0.1 each sees only the features kept so far.
    """
    import inspect

    from pycytominer import feature_select as module

    source = inspect.getsource(module if inspect.ismodule(module) else sys.modules[module.__module__])
    return "feat not in excluded_features" in source


def dropped_by_rule(profiles, features, operations, kwargs):
    """Which operation removed each feature, following this pycytominer's own semantics.

    Independent versions may list a feature under several rules, sequential ones under the first.
    The union is checked against a single feature_select call.
    """
    if features == "infer":
        features = infer_cp_features(profiles, image_features=kwargs.get("image_features", False))
    sequential = selection_is_sequential()
    rows = []
    remaining = list(features)
    for op in operations:
        use = remaining if sequential else list(features)
        dropped_columns = [c for c in profiles.columns if c not in use and c in features]
        subset = profiles.drop(columns=dropped_columns)
        selected = feature_select(profiles=subset, features=use, operation=[op], **kwargs)
        removed = sorted(set(subset.columns) - set(selected.columns))
        rows += [{"feature": name, "rule": op} for name in removed]
        remaining = [f for f in remaining if f not in removed]
    table = pd.DataFrame(rows, columns=["feature", "rule"])
    full = feature_select(profiles=profiles, features=features, operation=operations, **kwargs)
    expected = set(profiles.columns) - set(full.columns)
    if set(table["feature"]) != expected:
        raise SystemExit("dropped_by_rule does not reproduce feature_select: {} vs {}".format(
            sorted(set(table["feature"]) ^ expected)[:10], "symmetric difference"))
    return table


def step_feature_select(args, pipeline):
    """Mirror of RunPipeline.pipeline_feature_select for one batch, per plate or over the whole batch."""
    section = pipeline[args.section]
    opts = pipeline_options(pipeline)
    operations = section["operations"]
    image_features = section.get("image_features", False)
    extra = {k: section[k] for k in FEATURE_SELECT_ARGS if k in section}
    os.makedirs(args.outdir, exist_ok=True)
    suffix = "_" + args.suffix if args.suffix else ""

    frames = []
    for path in args.profiles:
        df = pd.read_csv(path).assign(Metadata_batch=args.batch).astype({"Metadata_Plate": str})
        frames.append(df)

    if section["level"] == "plate":
        for df in frames:
            df = df.drop(columns=["Metadata_batch"])
            plate = df["Metadata_Plate"].iloc[0]
            features = features_for(pipeline, section, df)
            selected = feature_select(profiles=df, features=features, image_features=image_features,
                                      operation=operations, **extra)
            output(df=selected, output_filename=os.path.join(
                args.outdir, "{}_normalized_feature_select{}_plate.csv.gz".format(plate, suffix)),
                compression_options=opts["compression"], float_format=opts["float_format"])
            dropped_by_rule(df, features, operations, dict(extra, image_features=image_features)).to_csv(
                os.path.join(args.outdir, "{}_feature_select{}_plate_dropped.csv".format(plate, suffix)),
                index=False)
        return

    if section["level"] != "batch":
        raise SystemExit("feature_select level {!r} is not supported".format(section["level"]))

    # Mirror of recipe utils.concat_dataframes, applied plate by plate.
    batch_df = pd.DataFrame()
    for df in frames:
        if batch_df.shape[0] == 0:
            batch_df = df.copy()
        else:
            batch_df = pd.concat([batch_df, df], ignore_index=True)
            metadata_cols = infer_cp_features(batch_df, metadata=True)
            feature_cols = infer_cp_features(batch_df, image_features=image_features)
            batch_df = batch_df.reindex(columns=metadata_cols + feature_cols)
    features = features_for(pipeline, section, batch_df)
    selected = feature_select(profiles=batch_df, features=features, image_features=image_features,
                              operation=operations, **extra)
    for df in frames:
        plate = df["Metadata_Plate"].iloc[0]
        out = selected.query("Metadata_Plate == @plate").reset_index(drop=True).drop(columns=["Metadata_batch"])
        output(df=out, output_filename=os.path.join(
            args.outdir, "{}_normalized_feature_select{}_batch.csv.gz".format(plate, suffix)),
            compression_options=opts["compression"], float_format=opts["float_format"])
    dropped_by_rule(batch_df, features, operations, dict(extra, image_features=image_features)).to_csv(
        os.path.join(args.outdir, "{}_feature_select{}_batch_dropped.csv".format(args.batch, suffix)),
        index=False)


# --------------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["aggregate", "annotate", "normalize", "drop_features", "feature_select", "resolve"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--section")
    parser.add_argument("--sqlite")
    parser.add_argument("--plate")
    parser.add_argument("--profiles", nargs="+")
    parser.add_argument("--platemap")
    parser.add_argument("--external")
    parser.add_argument("--batch")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--output")
    parser.add_argument("--outdir")
    parser.add_argument("--versions", default="versions.yml")
    parser.add_argument("--process", default="PYCYTOMINER")
    args = parser.parse_args()
    if args.profiles and args.step != "feature_select":
        args.profiles = args.profiles[0]

    pipeline = load_config(args.config)
    if args.step == "resolve":
        yaml.safe_dump(pipeline, sys.stdout, sort_keys=False)
        return
    {
        "aggregate": step_aggregate,
        "annotate": step_annotate,
        "normalize": step_normalize,
        "drop_features": step_drop_features,
        "feature_select": step_feature_select,
    }[args.step](args, pipeline)
    write_versions(args.versions, args.process)


if __name__ == "__main__":
    main()
