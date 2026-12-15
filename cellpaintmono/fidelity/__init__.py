"""Feature fidelity: compare a test CellProfiler run with a reference run.

Segmentation, per-object agreement, per-image distances calibrated by a noise floor and a
well-to-well yardstick, well-profile retrieval, spread loss and replicate separation.
"""

from .config import FidelityConfig
from .pipeline import (
    FidelityData,
    prepare,
    run_agreement,
    run_distances,
    run_profiles,
    run_replicates,
    run_segmentation,
    run_spread,
    write_tables,
)

__all__ = [
    "FidelityConfig",
    "FidelityData",
    "prepare",
    "run_agreement",
    "run_distances",
    "run_profiles",
    "run_replicates",
    "run_segmentation",
    "run_spread",
    "write_tables",
]
