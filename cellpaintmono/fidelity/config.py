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

    Fields whose meaning is not obvious from their name:

    primary_compartment: matched by centroid; others are paired through `Parent_<primary>`.
    image_keys, well_keys: `Image.csv` columns identifying a field of view and a well.
    channels: channel names in feature names; detected from `Intensity_MeanIntensity_*` if None.
    exclude_images: image names whose features are dropped (pipeline helper images).
    max_match_distance: largest centroid distance (px) of a matched pair, per compartment.
    clip: robust z-scores are clipped to [-clip, clip].
    max_missing: largest fraction of missing reference values for a distance feature.
    max_cells_multivariate: cells per image and series subsampled for exact optimal transport.
    well_pairs, max_well_pairs: which well pairs form the yardstick, and a random subset size.
    yardstick_dir: shared yardstick folder (depends only on the reference); `<output_dir>/yardstick` if None.
    yardstick_parts: number of parts (`scripts/fidelity/yardstick.py --part k`).
    example_features, worked_example_features, replicate_features: `Compartment:Feature` entries
        (`Image:Feature` for `Image.csv` measurements in `replicate_features`).
    feature_groups: summary groups with `name`, `families`, optional `channels` and `min_scale`.
    replicate_metadata: per-well perturbation CSV; read from `Image.csv` if None, step skipped if absent.
    replicate_metadata_keys: `well_keys` column to the matching CSV column.
    replicate_group_column: column(s) defining a group; one group for all wells if None.
    replicate_control_column: control wells are left out of the random choice of sets.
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
        """Read a configuration from YAML, with non-None `overrides` replacing file values; unknown keys raise ValueError."""
        with open(path) as f:
            values = yaml.safe_load(f) or {}
        values.update({k: v for k, v in overrides.items() if v is not None})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**values)
