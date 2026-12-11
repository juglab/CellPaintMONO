"""Interactive (plotly) views of the feature fidelity results: hover over a point to
see which cell or feature it is.

The figures are plain plotly figures (dropdown menus, no widgets), so they work in
Jupyter, VS Code and in saved HTML files (`fig.write_html(path)`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from .posterior_plots import (
    FAMILIES,
    FAMILY_COLOR,
    MMSE,
    ORIGINAL,
    SAMPLE,
    family_label,
    present_families,
)

# one output format per figure (JupyterLab and VS Code render it); the default also
# stores an HTML copy and the plotly library, which makes notebooks several times larger
pio.renderers.default = "plotly_mimetype"

COMPARTMENT_SYMBOL = {"Nuclei": "circle", "Cells": "square", "Cytoplasm": "diamond"}


def split_image_id(image_ids: np.ndarray) -> pd.DataFrame:
    """Plate, well and site from `plate_well_site` image ids.

    Parameters
    ----------
    image_ids : numpy.ndarray
        Ids as written by the fidelity runs (`Metadata_Plate`, `Metadata_Well`,
        `Metadata_Site` joined by `_`; plate names may contain `_`).

    Returns
    -------
    pandas.DataFrame
        Columns `plate`, `well`, `site`.
    """
    parts = pd.Series(image_ids).str.rsplit("_", n=2, expand=True)
    return pd.DataFrame({"plate": parts[0], "well": parts[1], "site": parts[2]})


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3:
        return float("nan")
    ra = pd.Series(a[ok]).rank().to_numpy()
    rb = pd.Series(b[ok]).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def cell_scatter(cells: dict, compartment: str, feature: str, title: str = "") -> go.Figure:
    """Original (x) against prediction (y) for every saved cell, one feature.

    A dropdown switches between mmse and each posterior sample. Hover: plate,
    well, site, original nucleus number, the original and predicted values, and
    the range of the five samples for that cell. Values are robust z-scores
    (units of the original cell-to-cell spread).

    Parameters
    ----------
    cells : dict
        Contents of a `cells.npz` written by `scripts/fidelity/posterior_uncertainty.py`.
    compartment : str
        Nuclei, Cells or Cytoplasm.
    feature : str
        Feature name, e.g. `Intensity_MeanIntensity_DNA`.
    title : str
        Title prefix, e.g. the group.

    Returns
    -------
    plotly.graph_objects.Figure
        The scatter plot.
    """
    names = list(cells[f"{compartment}/features"])
    if feature not in names:
        raise KeyError(f"{feature} not in {compartment} (saved features: {len(names)})")
    j = names.index(feature)
    o = cells[f"{compartment}/original"][:, j].astype(float).round(3)
    m = cells[f"{compartment}/mmse"][:, j].astype(float).round(3)
    s = cells[f"{compartment}/samples"][:, :, j].astype(float).round(3)
    # cell identities: per compartment if saved, else the shared list (same order)
    ids = cells.get(f"{compartment}/image_id", cells["image_id"])
    nucleus = np.asarray(cells.get(f"{compartment}/ref_object", cells["ref_object"]))
    if len(ids) != len(o):
        raise ValueError(f"{len(ids)} cell ids for {len(o)} {compartment} cells in this cells.npz")
    where = split_image_id(np.asarray(ids))
    lo, hi = np.nanmin(s, axis=0), np.nanmax(s, axis=0)
    inside = np.where((o >= lo) & (o <= hi), "yes", "no")
    custom = np.column_stack([where["plate"], where["well"], where["site"], nucleus, lo, hi, inside])
    hover = (
        "plate %{customdata[0]}<br>well %{customdata[1]}, site %{customdata[2]}<br>"
        "nucleus %{customdata[3]}<br>original %{x:.2f}<br>prediction %{y:.2f}<br>"
        "5 samples: %{customdata[4]:.2f} to %{customdata[5]:.2f}<br>"
        "original inside sample range: %{customdata[6]}<extra></extra>"
    )
    series = [("mmse", m, MMSE)] + [(f"sample_{i}", s[i], SAMPLE) for i in range(s.shape[0])]
    fig = go.Figure()
    for i, (name, y, color) in enumerate(series):
        fig.add_trace(
            go.Scattergl(
                x=o, y=y, mode="markers", name=name, visible=i == 0, customdata=custom,
                hovertemplate=hover, marker={"size": 4, "color": color, "opacity": 0.5},
            )
        )
    finite = np.concatenate([o, m, s.ravel()])
    finite = finite[np.isfinite(finite)]
    lim = [float(np.percentile(finite, 0.5)), float(np.percentile(finite, 99.5))]
    fig.add_trace(
        go.Scatter(x=lim, y=lim, mode="lines", line={"color": "black", "dash": "dash", "width": 1},
                   hoverinfo="skip", showlegend=False)
    )
    buttons = []
    for i, (name, y, _) in enumerate(series):
        visible = [k == i for k in range(len(series))] + [True]
        rho = _rank_corr(o, y)
        buttons.append(
            {"label": name, "method": "update",
             "args": [{"visible": visible},
                      {"title.text": f"{title} {compartment} {feature}: {name}, Spearman rho = {rho:.2f}"}]}
        )
    fig.update_layout(
        title=f"{title} {compartment} {feature}: mmse, Spearman rho = {_rank_corr(o, m):.2f}",
        xaxis_title="original (robust z)", yaxis_title="prediction (robust z)",
        width=650, height=560, template="simple_white", showlegend=False,
        updatemenus=[{"buttons": buttons, "x": 1.0, "xanchor": "right", "y": 1.12, "yanchor": "top"}],
    )
    fig.update_xaxes(range=lim)
    fig.update_yaxes(range=lim, scaleanchor="x")
    return fig


def feature_agreement(metrics: pd.DataFrame, title: str = "") -> go.Figure:
    """Per-cell agreement (Spearman rho) of every feature, grouped by family.

    One dot per feature and compartment (and group, if several are given). A
    dropdown switches between mmse vs original, one sample vs original, and
    sample vs sample. Hover: feature, compartment, family, channel, group, the
    three rho values, the uncertainty and the number of cells.

    Parameters
    ----------
    metrics : pandas.DataFrame
        `metrics.csv` of one or more groups (`posterior_plots.load_groups`).
    title : str
        Figure title.

    Returns
    -------
    plotly.graph_objects.Figure
        The strip plot.
    """
    d = metrics.dropna(subset=["rho_mmse"]).copy()
    num = ["rho_mmse", "rho_sample", "rho_between_samples", "spread"]
    d[num] = d[num].round(3)
    fams = present_families(d)
    pos = {f: i for i, f in enumerate(fams)}
    rng = np.random.default_rng(0)
    d["x"] = (d["family"].map(pos) + rng.uniform(-0.35, 0.35, len(d))).round(3)
    group = (d["experiment"] + " " + d["group"]) if "group" in d else pd.Series("", index=d.index)
    custom = np.column_stack([
        d["feature"], d["compartment"], d["family"].map(family_label), d["channel"].fillna("-"), group,
        d["rho_mmse"], d["rho_sample"], d["rho_between_samples"], d["spread"], d["n_cells"],
    ])
    hover = (
        "<b>%{customdata[1]} %{customdata[0]}</b><br>%{customdata[2]}, channel %{customdata[3]}<br>"
        "%{customdata[4]}<br>rho mmse vs original %{customdata[5]:.3f}<br>"
        "rho sample vs original %{customdata[6]:.3f}<br>rho sample vs sample %{customdata[7]:.3f}<br>"
        "uncertainty (spread) %{customdata[8]:.2f}<br>%{customdata[9]} cells<extra></extra>"
    )
    columns = [("rho_mmse", "mmse vs original"), ("rho_sample", "one sample vs original"),
               ("rho_between_samples", "sample vs sample")]
    fig = go.Figure()
    parts = []
    for comp, sym in COMPARTMENT_SYMBOL.items():
        c = d[d["compartment"] == comp]
        if c.empty:
            continue
        parts.append(c)
        fig.add_trace(
            go.Scattergl(
                x=c["x"], y=c["rho_mmse"], mode="markers", name=comp,
                customdata=custom[d.index.get_indexer(c.index)], hovertemplate=hover,
                marker={"size": 5, "symbol": sym, "opacity": 0.6,
                        "color": [FAMILY_COLOR.get(f, "#999999") for f in c["family"]]},
            )
        )
    # the menu swaps only the y values; hover text is stored once
    buttons = [
        {"label": label, "method": "update",
         "args": [{"y": [c[col].tolist() for c in parts]}, {"yaxis.title.text": f"Spearman rho, {label}"}]}
        for col, label in columns
    ]
    fig.update_layout(
        title=title or "Per-cell agreement per feature (hover a dot for the feature)",
        yaxis_title="Spearman rho, mmse vs original", width=900, height=520, template="simple_white",
        xaxis={"tickmode": "array", "tickvals": list(pos.values()),
               "ticktext": [family_label(f) for f in fams]},
        legend_title_text="compartment (colour = family)",
        updatemenus=[{"buttons": buttons, "x": 1.0, "xanchor": "right", "y": 1.15, "yanchor": "top"}],
    )
    return fig


def feature_map(rank: pd.DataFrame, title: str = "") -> go.Figure:
    """Every measurement: error (x) against uncertainty (y), with hover.

    Interactive version of `posterior_plots.plot_feature_map`.

    Parameters
    ----------
    rank : pandas.DataFrame
        `posterior.feature_ranking` output.
    title : str
        Figure title.

    Returns
    -------
    plotly.graph_objects.Figure
        The scatter plot (log axes).
    """
    name = rank.columns[0]
    d = rank.assign(error=(rank["error_mmse"] + rank["error_sample"]) / 2)
    d = d[(d["error"] > 0) & (d["uncertainty"] > 0)]
    hover = (
        "<b>%{customdata[1]} %{customdata[0]}</b><br>%{customdata[2]}<br>"
        "difference index %{customdata[3]:.0f} / 100 (0 = best)<br>"
        "uncertainty index %{customdata[4]:.0f} / 100<br>error mmse %{customdata[5]:.2f}, "
        "one sample %{customdata[6]:.2f}<br>rho mmse %{customdata[7]:.2f}<br>"
        "original inside sample range %{customdata[8]:.0%}<br>experiments: %{customdata[9]}<extra></extra>"
    )
    fig = go.Figure()
    for fam in [f for f in FAMILIES if f in set(d["family"])]:
        f = d[d["family"] == fam]
        custom = np.column_stack([
            f[name], f["compartment"], [family_label(fam)] * len(f), f["difference_index"],
            f["uncertainty_index"], f["error_mmse"], f["error_sample"], f["rho_mmse"],
            f["inside_sample_range"], f["experiments"],
        ])
        fig.add_trace(go.Scattergl(
            x=f["error"], y=f["uncertainty"], mode="markers", name=family_label(fam),
            customdata=custom, hovertemplate=hover,
            marker={"size": 6, "color": FAMILY_COLOR[fam], "opacity": 0.7},
        ))
    lim = [min(d["error"].min(), d["uncertainty"].min()) / 1.2, max(d["error"].max(), d["uncertainty"].max()) * 1.2]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", hoverinfo="skip", showlegend=False,
                             line={"color": "black", "dash": "dash", "width": 1}))
    fig.update_layout(
        title=title or "Every measurement: how much MicroSplit changes it and how uncertain it is",
        xaxis_title="error (robust z)", yaxis_title="uncertainty: spread of the samples (robust z)",
        width=850, height=600, template="simple_white",
    )
    fig.update_xaxes(type="log")
    fig.update_yaxes(type="log")
    return fig


__all__ = ["cell_scatter", "feature_agreement", "feature_map", "split_image_id", "ORIGINAL"]
