"""Configuration of a feature fidelity comparison."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

import yaml

from .summary import DEFAULT_GROUPS


@dataclass
class FidelityConfig:
    """Settings for comparing a reference and a test CellProfiler run.

    Parameters
    ----------
    reference_dir : pathlib.Path
        Folder with the reference run (`Image.csv` and one CSV per compartment).
    test_dir : pathlib.Path
        Folder with the test run, same layout as the reference.
    output_dir : pathlib.Path
        Folder for the `tables/` and `figures/` outputs.
    reference_label : str
        Name of the reference series in tables and figures.
    test_label : str
        Name of the test series in tables and figures.
    compartments : list of str
        Object tables to compare; each is read from `<name>.csv`.
    primary_compartment : str
        Compartment matched by centroid; the others are paired through
        `Parent_<primary_compartment>`.
    image_keys : list of str
        `Image.csv` columns that identify one field of view in both runs.
    well_keys : list of str
        `Image.csv` columns that identify one well.
    channels : list of str or None
        Channel names as they appear in feature names. Detected from
        `Intensity_MeanIntensity_*` columns when None.
    exclude_images : list of str
        Image names whose features are dropped (pipeline helper images).
    max_match_distance : dict of str to float
        Largest centroid distance, in pixels, for a matched object pair.
    clip : float
        Robust z-scores are clipped to [-clip, clip].
    max_missing : float
        Features with a larger fraction of missing reference values are dropped
        from the distance analyses.
    n_shuffles : int
        Label shuffles per feature for the one-dimensional noise floors.
    n_shuffles_multivariate : int
        Label shuffles for the multivariate noise floor and p-value.
    n_components : int
        Principal components used for the multivariate distance.
    max_cells_multivariate : int or None
        Cells per image and series subsampled for exact optimal transport.
    well_pairs : {"all", "same_plate"}
        Which pairs of wells make up the well-to-well yardstick.
    max_well_pairs : int or None
        Random subset of well pairs used for the yardstick (the same number for
        every group, so every yardstick is about equally precise); all pairs if
        None or if there are fewer.
    yardstick_dir : pathlib.Path or None
        Where the yardstick is saved and read. It depends only on the reference
        run, so test runs compared with the same reference can share one folder.
        `<output_dir>/yardstick` if None.
    yardstick_parts : int
        The yardstick is computed in this many parts (each part can be its own
        job, `scripts/fidelity/yardstick.py --part k`).
    seed : int
        Seed of every random step.
    example_features : list of str
        `Compartment:Feature` entries shown as per-cell scatter plots.
    worked_example_image : str or None
        Image id used for the worked example; the first image if None.
    worked_example_features : list of str
        `Compartment:Feature` entries used in the worked example.
    spread_compartment : str
        Compartment used for the spread and intensity shift analysis.
    feature_groups : list of dict
        Feature groups of the summary table: `name`, `families`, and optionally
        `channels` and `min_scale` (see `summary.group_mask`).
    replicate_metadata : pathlib.Path or None
        CSV with one row per well giving its perturbation (e.g. built from the
        plate maps). The replicate step reads the columns from `Image.csv` if
        None, and is skipped if they are not there either.
    replicate_metadata_keys : dict of str to str
        `well_keys` column of `Image.csv` to the matching CSV column.
    replicate_column : str
        Perturbation column; wells sharing it within a group are replicates.
    replicate_group_column : str or list of str or None
        Group column(s) (cell line, plate, time point, ...); replicates are
        compared with the other wells of their group only, and a group is one
        combination of the values of all listed columns. One group for all wells
        if None.
    replicate_control_column : str or None
        Boolean column marking control wells, which are left out of the random
        choice of sets (they stay in the rest). Ignored if absent.
    replicate_sets : list of str or None
        Perturbations to plot; a random choice of non-control sets if None.
    max_replicate_sets : int or None
        Sets drawn when `replicate_sets` is None; all sets if None.
    min_replicates : int
        Fewest wells for a set to be analysed.
    replicate_features : list of str
        `Compartment:Feature` entries to compare; `Image:Feature` for image-level
        measurements of `Image.csv`. Entries missing from a run are skipped.
    """

    reference_dir: Path
    test_dir: Path
    output_dir: Path
    reference_label: str = "original"
    test_label: str = "MicroSplit"
    compartments: list[str] = field(
        default_factory=lambda: ["Nuclei", "Cells", "Cytoplasm"]
    )
    primary_compartment: str = "Nuclei"
    image_keys: list[str] = field(
        default_factory=lambda: ["Metadata_Plate", "Metadata_Well", "Metadata_Site"]
    )
    well_keys: list[str] = field(
        default_factory=lambda: ["Metadata_Plate", "Metadata_Well"]
    )
    channels: list[str] | None = None
    exclude_images: list[str] = field(default_factory=lambda: ["RescaleIntensity"])
    max_match_distance: dict[str, float] = field(
        default_factory=lambda: {"Nuclei": 8.0, "Cells": 15.0, "Cytoplasm": 15.0}
    )
    clip: float = 10.0
    max_missing: float = 0.05
    n_shuffles: int = 10
    n_shuffles_multivariate: int = 100
    n_components: int = 30
    max_cells_multivariate: int | None = 2000
    well_pairs: Literal["all", "same_plate"] = "all"
    max_well_pairs: int | None = 1000
    yardstick_dir: Path | None = None
    yardstick_parts: int = 1
    seed: int = 0
    example_features: list[str] = field(
        default_factory=lambda: [
            "Nuclei:AreaShape_Area",
            "Cells:Intensity_MeanIntensity_DNA",
            "Cells:Intensity_MeanIntensity_RNA",
            "Cells:Intensity_MeanIntensity_Mito",
            "Cells:Granularity_3_Mito",
            "Cells:Correlation_K_AGP_RNA",
        ]
    )
    worked_example_image: str | None = None
    worked_example_features: list[str] = field(
        default_factory=lambda: [
            "Cells:Intensity_MeanIntensity_DNA",
            "Cells:Intensity_StdIntensity_Mito",
        ]
    )
    spread_compartment: str = "Cells"
    feature_groups: list[dict[str, Any]] = field(
        default_factory=lambda: [dict(g) for g in DEFAULT_GROUPS]
    )
    replicate_metadata: Path | None = None
    replicate_metadata_keys: dict[str, str] = field(
        default_factory=lambda: {"Metadata_Plate": "plate", "Metadata_Well": "well"}
    )
    replicate_column: str = "perturbation"
    replicate_group_column: str | list[str] | None = "group"
    replicate_control_column: str | None = "control"
    replicate_sets: list[str] | None = None
    max_replicate_sets: int | None = 6
    min_replicates: int = 2
    replicate_features: list[str] = field(
        default_factory=lambda: [
            "Nuclei:AreaShape_Area",
            "Nuclei:Intensity_MeanIntensity_DNA",
            "Cells:Intensity_MeanIntensity_RNA",
            "Cells:Intensity_MeanIntensity_AGP",
            "Cytoplasm:Intensity_MeanIntensity_Mito",
            "Cytoplasm:Granularity_3_Mito",
            "Image:Count_Nuclei",
            "Image:Granularity_3_Mito",
        ]
    )

    def __post_init__(self) -> None:
        """Convert path fields to pathlib.Path."""
        self.reference_dir = Path(self.reference_dir)
        self.test_dir = Path(self.test_dir)
        self.output_dir = Path(self.output_dir)
        if self.replicate_metadata is not None:
            self.replicate_metadata = Path(self.replicate_metadata)
        if self.yardstick_dir is not None:
            self.yardstick_dir = Path(self.yardstick_dir)
        if self.yardstick_parts < 1:
            raise ValueError("yardstick_parts must be at least 1")

    @property
    def table_dir(self) -> Path:
        """Folder for CSV tables."""
        return self.output_dir / "tables"

    @property
    def raw_dir(self) -> Path:
        """Folder for the detailed numbers behind the tables (`.npz`)."""
        return self.output_dir / "raw"

    @property
    def figure_dir(self) -> Path:
        """Folder for figures."""
        return self.output_dir / "figures"

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides: Any) -> FidelityConfig:
        """Read a configuration from YAML.

        Parameters
        ----------
        path : str or pathlib.Path
            YAML file whose keys are the field names of this class.
        **overrides : Any
            Values that replace those in the file (e.g. from the command line).

        Returns
        -------
        FidelityConfig
            The configuration.

        Raises
        ------
        ValueError
            If the file contains unknown keys.
        """
        with open(path) as f:
            values = yaml.safe_load(f) or {}
        values.update({k: v for k, v in overrides.items() if v is not None})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**values)
