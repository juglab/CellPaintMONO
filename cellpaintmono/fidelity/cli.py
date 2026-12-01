"""Command-line entry for the numbered scripts in `scripts/fidelity/`."""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from . import pipeline, plotting
from .config import FidelityConfig
from .io import well_labels
from .summary import group_summary

logger = logging.getLogger(__name__)
Tables = dict[str, pd.DataFrame]


def _labels(data: pipeline.FidelityData) -> tuple[str, str]:
    return data.config.reference_label, data.config.test_label


def _figure_segmentation(data: pipeline.FidelityData, t: Tables) -> dict:
    fig = plotting.plot_segmentation(
        t["segmentation_per_image"],
        t["object_pairs"],
        t["primary_object_sizes"],
        data.config.primary_compartment,
        _labels(data),
    )
    return {"segmentation": fig}


def _figure_agreement(data: pipeline.FidelityData, t: Tables) -> dict:
    fig = plotting.plot_agreement(
        t["agreement_per_feature"],
        t["agreement_family"],
        t["agreement_examples"],
        data.config.spread_compartment,
        labels=_labels(data),
    )
    return {"agreement": fig}


def _figure_distances(data: pipeline.FidelityData, t: Tables) -> dict:
    figs = {
        "distortion": plotting.plot_distortion(
            t["distortion_per_feature"],
            t["distortion_well_channel"],
            t["multivariate_summary"],
            _labels(data),
            data.config.seed,
        )
    }
    if not t["worked_example"].empty:
        figs["worked_example"] = plotting.plot_worked_example(
            t["worked_example"],
            t["worked_example_null"],
            pipeline.worked_example_values(data, t["worked_example"]),
            _labels(data),
        )
    return figs


def _figure_profiles(data: pipeline.FidelityData, t: Tables) -> dict:
    fig = plotting.plot_profiles(
        t["profile_correlation"],
        t["profile_correlation_offset_removed"],
        t["profile_distances"],
        t["profile_summary"],
        well_labels(data.reference.image),
        _labels(data),
    )
    return {"profiles": fig}


def _figure_spread(data: pipeline.FidelityData, t: Tables) -> dict:
    fig = plotting.plot_spread(
        t["spread_ratios"],
        t["spread_values"],
        data.config.spread_compartment,
        labels=_labels(data),
    )
    return {"spread": fig}


def _figure_replicates(data: pipeline.FidelityData, t: Tables) -> dict:
    if "replicate_summary" not in t:
        return {}
    wells = pipeline.replicate_wells(data)
    group_of = dict(zip(wells["well_id"], wells["group"], strict=True))
    values = {}
    for entry in data.config.replicate_features:
        v = pipeline.replicate_values(data, entry)
        if v is not None:
            values[entry] = v
    labels = well_labels(data.reference.image)
    figs = {}
    for row in t["replicate_sets"].itertuples():
        reps = row.wells.split(";")
        rest = [w for w, g in group_of.items() if g == row.group and w not in reps]
        summary = t["replicate_summary"]
        summary = summary[
            (summary["group"] == row.group)
            & (summary["replicate_set"] == row.replicate_set)
        ]
        title = f"{row.group}: {row.replicate_set} ({len(reps)} replicate wells)"
        name = re.sub(r"[^A-Za-z0-9.-]+", "_", f"{row.group}_{row.replicate_set}")
        figs[f"replicates/{name}"] = plotting.plot_replicates(
            title, reps, rest, values, summary, labels, _labels(data)
        )
    return figs


STEPS: dict[str, tuple[Callable, Callable]] = {
    "segmentation": (pipeline.run_segmentation, _figure_segmentation),
    "agreement": (pipeline.run_agreement, _figure_agreement),
    "distances": (pipeline.run_distances, _figure_distances),
    "profiles": (pipeline.run_profiles, _figure_profiles),
    "spread": (pipeline.run_spread, _figure_spread),
    "replicates": (pipeline.run_replicates, _figure_replicates),
}


def run_summary(config: FidelityConfig) -> None:
    """Summarise agreement and distortion per feature group.

    Reads the tables written by the agreement and distances steps.

    Parameters
    ----------
    config : FidelityConfig
        The configuration.
    """
    agreement = pd.read_csv(config.table_dir / "agreement_per_feature.csv")
    distortion = pd.read_csv(config.table_dir / "distortion_per_feature.csv")
    summary = group_summary(agreement, distortion, config.feature_groups)
    pipeline.write_tables({"feature_group_summary": summary}, config.table_dir)


DONE = "DONE"  # in output_dir: every step finished


def run_steps(config: FidelityConfig, steps: list[str]) -> None:
    """Run analysis steps and write their tables and figures.

    Parameters
    ----------
    config : FidelityConfig
        The configuration.
    steps : list of str
        Step names: keys of `STEPS`, and `summary`, which needs the tables of
        `agreement` and `distances`.
    """
    analysis = [s for s in steps if s != "summary"]
    if analysis:
        logger.info("Loading %s and %s", config.reference_dir, config.test_dir)
        data = pipeline.prepare(config)
    for step in analysis:
        logger.info("Running %s", step)
        run, figures = STEPS[step]
        tables = run(data)
        pipeline.write_tables(tables, config.table_dir)
        for name, fig in figures(data, tables).items():
            plotting.save_figure(fig, config.figure_dir, name)
            plt.close(fig)
    if "summary" in steps:
        logger.info("Running summary")
        run_summary(config)
    logger.info("Outputs in %s", config.output_dir)


def draw_figures(config: FidelityConfig, steps: list[str]) -> None:
    """Draw the figures of finished steps from their saved tables.

    Nothing is recomputed (no shuffles, no distances): the tables are read from
    `<output_dir>/tables/`, and the runs are loaded only for the few raw values
    some figures show.

    Parameters
    ----------
    config : FidelityConfig
        The configuration.
    steps : list of str
        Step names (keys of `STEPS`); `summary` has no figure and is ignored.
    """
    steps = [s for s in steps if s != "summary"]
    if not steps:
        return
    tables = pipeline.read_tables(config.table_dir)
    logger.info("Loading %s and %s", config.reference_dir, config.test_dir)
    data = pipeline.prepare(config)
    for step in steps:
        logger.info("Figures of %s", step)
        for name, fig in STEPS[step][1](data, tables).items():
            plotting.save_figure(fig, config.figure_dir, name)
            plt.close(fig)
    logger.info("Figures in %s", config.figure_dir)


def _parser(description: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="YAML configuration file")
    parser.add_argument("--reference_dir", help="Override the reference run folder")
    parser.add_argument("--test_dir", help="Override the test run folder")
    parser.add_argument("--output_dir", help="Override the output folder")
    parser.add_argument("--test_label", help="Override the test series name")
    return parser


def _config(args: argparse.Namespace) -> FidelityConfig:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logger.setLevel(logging.INFO)
    logging.getLogger("cellpaintmono.fidelity").setLevel(logging.INFO)
    return FidelityConfig.from_yaml(
        args.config,
        reference_dir=args.reference_dir,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        test_label=args.test_label,
    )


def main(steps: list[str] | None = None) -> None:
    """Parse arguments and run one step, or all steps.

    With all steps, a `DONE` file is written to the output folder at the end,
    and a finished output folder is skipped unless `--force` is given.
    `--figures_only` redraws the figures from the saved tables.

    Parameters
    ----------
    steps : list of str or None
        Steps run by the calling script; all steps if None.
    """
    parser = _parser(__doc__)
    parser.add_argument(
        "--figures_only",
        action="store_true",
        help="Redraw the figures from the saved tables; nothing is recomputed",
    )
    parser.add_argument(
        "--force", action="store_true", help="Run again although DONE exists"
    )
    args = parser.parse_args()
    config = _config(args)
    every = steps is None
    steps = steps or [*STEPS, "summary"]
    if args.figures_only:
        draw_figures(config, steps)
        return
    done = config.output_dir / DONE
    if every and done.exists() and not args.force:
        logger.info("Already done (%s); --force to run again", done)
        return
    run_steps(config, steps)
    if every:
        done.write_text("every step finished\n")


def yardstick_main() -> None:
    """Compute one part of the yardstick of a configuration.

    The part number comes from `--part` or from `SLURM_ARRAY_TASK_ID`.
    """
    import os

    from . import yardstick

    parser = _parser("Compute one part of the well-to-well yardstick.")
    parser.add_argument(
        "--part",
        type=int,
        default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)),
        help="Part number, 1 ... yardstick_parts (default: SLURM_ARRAY_TASK_ID)",
    )
    args = parser.parse_args()
    config = _config(args)
    if args.part < 1:
        parser.error("--part (or SLURM_ARRAY_TASK_ID) is required")
    logger.info("Loading %s", config.reference_dir)
    ref = yardstick.load_reference(config)
    path = yardstick.compute_part(config, ref, args.part)
    logger.info("Yardstick part in %s", path)
