"""Compare two profile tables value by value.

Usage:
    python -m cellpaintmono.profiling.check OURS.csv.gz PUBLISHED.csv.gz [--keys Metadata_Plate,Metadata_Well]

Rows are matched on the key columns, columns by name. The default rtol of 1e-4 suits values
written with 5 significant digits ("%.5g"); atol is a floor for values near zero.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ProfileComparison:
    n_rows_ours: int
    n_rows_published: int
    n_rows_matched: int
    n_features_ours: int
    n_features_published: int
    features_only_ours: list[str] = field(default_factory=list)
    features_only_published: list[str] = field(default_factory=list)
    metadata_only_ours: list[str] = field(default_factory=list)
    metadata_only_published: list[str] = field(default_factory=list)
    max_abs_diff: float = float("nan")
    max_rel_diff: float = float("nan")
    n_values_outside_tolerance: int = 0
    worst_features: list[dict] = field(default_factory=list)
    nan_mismatches: int = 0

    @property
    def identical_structure(self) -> bool:
        return (
            self.n_rows_ours == self.n_rows_published == self.n_rows_matched
            and not self.features_only_ours
            and not self.features_only_published
        )

    @property
    def passed(self) -> bool:
        return self.identical_structure and self.n_values_outside_tolerance == 0 and self.nan_mismatches == 0


def compare_profiles(
    ours: pd.DataFrame,
    published: pd.DataFrame,
    keys: list[str] | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> ProfileComparison:
    """Compare two profile tables matched on `keys`; see the module docstring for the tolerance."""
    keys = keys or ["Metadata_Plate", "Metadata_Well"]
    for table in (ours, published):
        table[keys] = table[keys].astype(str)
    meta_o = {c for c in ours.columns if c.startswith("Metadata_")}
    meta_p = {c for c in published.columns if c.startswith("Metadata_")}
    feat_o = [c for c in ours.columns if c not in meta_o]
    feat_p = [c for c in published.columns if c not in meta_p]
    common = [c for c in feat_p if c in set(feat_o)]
    merged = ours[keys + common].merge(published[keys + common], on=keys, suffixes=("_o", "_p"))
    a = merged[[c + "_o" for c in common]].to_numpy(dtype=float)
    b = merged[[c + "_p" for c in common]].to_numpy(dtype=float)
    nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
    diff = np.abs(a - b)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = diff / np.maximum(np.abs(b), atol)
    outside = (diff > atol + rtol * np.abs(b)) & ~np.isnan(diff)
    per_feature = pd.Series(np.nanmax(np.where(np.isnan(rel), -np.inf, rel), axis=0), index=common)
    worst = per_feature.sort_values(ascending=False).head(10)
    return ProfileComparison(
        n_rows_ours=len(ours),
        n_rows_published=len(published),
        n_rows_matched=len(merged),
        n_features_ours=len(feat_o),
        n_features_published=len(feat_p),
        features_only_ours=sorted(set(feat_o) - set(feat_p)),
        features_only_published=sorted(set(feat_p) - set(feat_o)),
        metadata_only_ours=sorted(meta_o - meta_p),
        metadata_only_published=sorted(meta_p - meta_o),
        max_abs_diff=float(np.nanmax(diff)) if diff.size else 0.0,
        max_rel_diff=float(np.nanmax(rel)) if rel.size else 0.0,
        n_values_outside_tolerance=int(outside.sum()),
        worst_features=[{"feature": k, "max_rel_diff": float(v)} for k, v in worst.items()],
        nan_mismatches=nan_mismatch,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ours")
    parser.add_argument("published")
    parser.add_argument("--keys", default="Metadata_Plate,Metadata_Well")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--json", help="Write the result here")
    args = parser.parse_args()
    result = compare_profiles(pd.read_csv(args.ours, low_memory=False), pd.read_csv(args.published, low_memory=False),
                              args.keys.split(","), args.rtol, args.atol)
    summary = {**asdict(result), "identical_structure": result.identical_structure, "passed": result.passed}
    text = json.dumps(summary, indent=2)
    if args.json:
        with open(args.json, "w") as handle:
            handle.write(text)
    print(text if len(text) < 4000 else json.dumps({k: summary[k] for k in summary if not isinstance(summary[k], list)}, indent=2))


if __name__ == "__main__":
    main()
