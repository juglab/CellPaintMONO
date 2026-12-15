"""Compare which features each series kept after feature selection.

Optionally attributes each removal to a rule via the `*_dropped.csv` tables of the profiling step.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

COMPARTMENT_RE = re.compile(r"^(Cells|Cytoplasm|Nuclei|Nucleoli|Vesicles|Image)_")
# CellProfiler feature names: <Compartment>_<Category>_<Measurement>_<Channel...>
CATEGORY_RE = re.compile(r"^[A-Za-z]+_([A-Za-z]+)_")


def feature_columns(table: pd.DataFrame) -> list[str]:
    """Feature columns (everything that is not Metadata_*)."""
    return [c for c in table.columns if not c.startswith("Metadata_")]


def kept_features(path: str | Path) -> list[str]:
    """Feature names of a feature-selected profile file (header only is read)."""
    return feature_columns(pd.read_csv(path, nrows=0))


def describe_feature(name: str, channels: list[str] | None = None) -> dict[str, str]:
    """Compartment, measurement category and channel of a CellProfiler feature name."""
    compartment = COMPARTMENT_RE.match(name)
    category = CATEGORY_RE.match(name)
    channel = ""
    for ch in channels or []:
        if re.search(rf"(^|_){re.escape(ch)}(_|$)", name):
            channel = ch
            break
    return {
        "compartment": compartment.group(1) if compartment else "",
        "category": category.group(1) if category else "",
        "channel": channel,
    }


@dataclass
class SelectionComparison:
    """Result of compare(): counts and the per-feature table."""

    counts: pd.DataFrame
    features: pd.DataFrame
    outside_measurable: pd.DataFrame


def compare(
    kept: dict[str, list[str]],
    measurable: list[str] | None = None,
    dropped: dict[str, pd.DataFrame] | None = None,
    channels: list[str] | None = None,
    reference: str = "original_full",
    pair: tuple[str, str] = ("original_subset", "microsplit_predicted_subset"),
) -> SelectionComparison:
    """Compare the kept feature lists (`kept`: series to feature names) of the series.

    `measurable` limits every comparison to features the subsets measure (default: all features
    seen in `pair`, kept or dropped); `dropped` maps series to `feature`, `rule` tables.
    Returns counts per comparison, one row per feature not kept by all series, and the
    `reference` features outside `measurable`.
    """
    dropped = dropped or {}
    sets = {series: set(names) for series, names in kept.items()}
    if measurable is None:
        measurable = set().union(*(sets[s] for s in pair if s in sets))
        for s in pair:
            if s in dropped:
                measurable |= set(dropped[s]["feature"])
    measurable = set(measurable)

    in_scope = {s: names & measurable for s, names in sets.items()}
    a, b = pair
    rows = []
    for series, names in in_scope.items():
        rows.append({"comparison": f"kept by {series}", "n_features": len(names)})
    if a in in_scope and b in in_scope:
        rows += [
            {"comparison": f"kept by both {a} and {b}", "n_features": len(in_scope[a] & in_scope[b])},
            {"comparison": f"kept only by {a}", "n_features": len(in_scope[a] - in_scope[b])},
            {"comparison": f"kept only by {b}", "n_features": len(in_scope[b] - in_scope[a])},
        ]
    if reference in in_scope:
        for s in pair:
            if s in in_scope:
                rows += [
                    {"comparison": f"kept by both {reference} and {s}",
                     "n_features": len(in_scope[reference] & in_scope[s])},
                    {"comparison": f"kept only by {reference} (vs {s})",
                     "n_features": len(in_scope[reference] - in_scope[s])},
                    {"comparison": f"kept only by {s} (vs {reference})",
                     "n_features": len(in_scope[s] - in_scope[reference])},
                ]
    counts = pd.DataFrame(rows)

    every = set().union(*in_scope.values())
    differing = sorted(name for name in every if not all(name in names for names in in_scope.values()))
    rules = {
        s: d.groupby("feature")["rule"].apply(lambda r: ", ".join(sorted(set(r)))).to_dict()
        for s, d in dropped.items()
    }
    records = []
    for name in differing:
        record = {"feature": name, **describe_feature(name, channels)}
        for series, names in in_scope.items():
            record[f"kept_{series}"] = name in names
            if series in rules:
                record[f"removed_by_{series}"] = rules[series].get(name, "")
        records.append(record)
    features = pd.DataFrame(records)

    outside = sorted(sets.get(reference, set()) - measurable)
    outside_table = pd.DataFrame([{"feature": n, **describe_feature(n, channels)} for n in outside])
    return SelectionComparison(counts=counts, features=features, outside_measurable=outside_table)


def correlation_swaps(
    features: pd.DataFrame,
    profiles: dict[str, pd.DataFrame],
    pair: tuple[str, str] = ("original_subset", "microsplit_predicted_subset"),
    threshold: float = 0.9,
) -> pd.DataFrame:
    """Feature pairs where the correlation rule kept a different member in each series of `pair`.

    For each feature kept by only one series, lists features kept only by the other that
    correlate with it at `threshold` or more in the other series' profiles.
    """
    a, b = pair
    only_a = features.loc[features[f"kept_{a}"] & ~features[f"kept_{b}"], "feature"].tolist()
    only_b = features.loc[features[f"kept_{b}"] & ~features[f"kept_{a}"], "feature"].tolist()
    rows = []
    for kept_in, other, mine, theirs in [(a, b, only_a, only_b), (b, a, only_b, only_a)]:
        table = profiles[other]
        cols = [c for c in mine + theirs if c in table.columns]
        if not cols:
            continue
        corr = table[cols].corr()
        for f in mine:
            for g in theirs:
                if f in corr.index and g in corr.columns and abs(corr.loc[f, g]) >= threshold:
                    rows.append({"kept_in_" + kept_in: f, "kept_in_" + other: g,
                                 "pearson_r": corr.loc[f, g], "measured_in": other})
    return pd.DataFrame(rows)
