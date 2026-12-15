"""Publication figure style for plotly: physical sizes in mm, 300 dpi export, uniform 7 pt type.

The plotly canvas is laid out in points (1 px = 1 pt), so ``mm(180)`` is the width of a
two-column figure and a font size of 7 is 7 pt on the page.
"""
from __future__ import annotations

import io
import math
from pathlib import Path

MM_PER_IN, PT_PER_IN, DPI = 25.4, 72.0, 300
SINGLE_MM, MID_MM, DOUBLE_MM = 89.0, 120.0, 180.0  # 1, 1.5 and 2 columns
MAX_HEIGHT_MM = 225.0

FONT_FAMILY = "Arial"
FONT_PT = 7
PANEL_LETTER_PT = 8
FONT = dict(family=FONT_FAMILY, size=FONT_PT, color="black")

AXIS_PT = 0.5
LINE_PT = 0.75
TICK_LEN_PT = 2.5
MARKER_PT = 3

# Wong colour-blind-safe palette.
FULL, SUBSET, PREDICTED = "original_full", "original_subset", "microsplit_predicted_subset"
SERIES_LABELS = {FULL: "Original (full)", SUBSET: "Original (subset)", PREDICTED: "MicroSplit (subset)"}
SERIES_RGB = {FULL: (0, 158, 115), SUBSET: (230, 159, 0), PREDICTED: (0, 114, 178)}
LIGHT_FULL_FILL = "rgb(166,221,206)"

FONT_TTF = "/usr/share/fonts/liberation-sans/LiberationSans-{}.ttf"  # metric clone of Arial


def mm(x: float) -> float:
    """Millimetres -> plotly px (= points)."""
    return x / MM_PER_IN * PT_PER_IN


def rgba(rgb, a=1.0) -> str:
    return "rgba({},{},{},{})".format(*rgb, a)


def apply(fig, legend_title=None):
    """Apply uniform type, thin black axes and no grid. Call after the figure is built."""
    fig.update_layout(
        font=FONT, title_font=dict(FONT), legend_font=dict(FONT), legend_title_font=dict(FONT),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(itemwidth=30, tracegroupgap=2, bgcolor="rgba(0,0,0,0)"),
        hoverlabel_font=dict(FONT),
    )
    if legend_title is not None:
        fig.update_layout(legend_title_text=legend_title)
    if fig.layout.title.text:
        t = fig.layout.title.text
        if not t.startswith("<b>"):
            fig.update_layout(title_text=f"<b>{t}</b>")
        fig.update_layout(title=dict(x=0, xref="paper", xanchor="left", y=1, yref="container",
                                     yanchor="top", pad=dict(t=mm(1.5))))
    for ax in list(fig.select_xaxes()) + list(fig.select_yaxes()):
        if ax.title.text is not None:
            ax.title.font = dict(FONT)
        if ax.title.standoff is None:
            ax.title.standoff = mm(1.2)
    axis = dict(showline=True, linecolor="black", linewidth=AXIS_PT, ticks="outside",
                ticklen=TICK_LEN_PT, tickwidth=AXIS_PT, tickcolor="black", showgrid=False,
                zeroline=False, tickfont=dict(FONT), title_font=dict(FONT))
    fig.update_xaxes(**axis, selector=lambda ax: ax.visible is not False)
    fig.update_yaxes(**axis, selector=lambda ax: ax.visible is not False)
    fig.update_annotations(font_family=FONT_FAMILY, font_size=FONT_PT)
    for tr in fig.data:
        if getattr(tr, "legendgrouptitle", None) is not None and tr.legendgrouptitle.text:
            tr.legendgrouptitle.font = dict(FONT)
    after = getattr(fig, "_after_apply", None)  # optional per-figure override hook
    if after is not None:
        after(fig)
    return fig


def bottom_legend(fig, y=None, x=0.5, xanchor="center", y_px=None):
    """Horizontal legend under the plot area; ``y`` in paper units."""
    fig.update_layout(legend=dict(orientation="h", x=x, xanchor=xanchor, y=y if y is not None else -0.15,
                                  yanchor="top", title_text=""))
    return fig


def legend_below(fig, below_mm, height_mm, x=0.5, xanchor="center"):
    """Horizontal legend ``below_mm`` under the plot area. Set the margins first."""
    plot_h = mm(height_mm) - fig.layout.margin.t - fig.layout.margin.b
    return bottom_legend(fig, y=-mm(below_mm) / plot_h, x=x, xanchor=xanchor)


def inside_legend(fig, x=0.99, y=0.99, xanchor="right", yanchor="top"):
    """Vertical legend inside the plot area (paper coordinates)."""
    fig.update_layout(legend=dict(orientation="v", x=x, xanchor=xanchor, y=y, yanchor=yanchor))
    return fig


def legend_strip(fig, width_mm, height_mm=6.0, entry_fraction=None):
    """Render only the legend of ``fig`` as an image, as a shared key for ``compose``."""
    import copy

    import plotly.graph_objects as go

    traces = []
    for tr in fig.data:
        if tr.showlegend is False:
            continue
        t = copy.deepcopy(tr)
        t.update(xaxis="x", yaxis="y")
        traces.append(t)
    strip = go.Figure(traces)
    strip.update_layout(margin=dict(l=0, r=0, t=0, b=0), showlegend=True,
                        legend=dict(orientation="h", x=0.5, xanchor="center", y=0.5, yanchor="middle",
                                    title_text=""),
                        xaxis=dict(visible=False, range=[1e6, 1e6 + 1]),
                        yaxis=dict(visible=False, range=[1e6, 1e6 + 1]))
    if entry_fraction:
        strip.update_layout(legend=dict(entrywidthmode="fraction", entrywidth=entry_fraction))
    im = render(strip, width_mm, height_mm)
    return im


def _set_dpi(path: Path):
    from PIL import Image

    im = Image.open(path)
    im.load()
    im.convert("RGB").save(path, dpi=(DPI, DPI))


def render(fig, width_mm: float, height_mm: float):
    """Render to a 300 dpi PIL image of the given size."""
    from PIL import Image

    assert width_mm <= DOUBLE_MM + 1e-6, f"{width_mm} mm is wider than the 180 mm maximum"
    apply(fig)
    # Render a whole number of points and crop: a fractional canvas leaves a black edge.
    w_pt, h_pt = math.ceil(mm(width_mm)) + 1, math.ceil(mm(height_mm)) + 1
    fig.update_layout(width=w_pt, height=h_pt)
    png = fig.to_image(format="png", width=w_pt, height=h_pt, scale=DPI / PT_PER_IN)
    return Image.open(io.BytesIO(png)).convert("RGB").crop((0, 0, px_of(width_mm), px_of(height_mm)))


def text_block(text: str, width_mm: float, indent_mm: float = 1.0):
    """Word-wrapped note as an image; supports ``<br>`` and ``<b>...</b>``."""
    import re

    from PIL import Image, ImageDraw

    fonts = {False: pil_font(FONT_PT), True: pil_font(FONT_PT, bold=True)}
    space = fonts[False].getlength(" ")
    line_h = round(FONT_PT * 1.25 / PT_PER_IN * DPI)
    max_w = px_of(width_mm - 2 * indent_mm)
    lines = []
    for para in text.split("<br>"):
        words, cur, bold = [], [], False
        for part in re.split(r"(</?b>|\s+)", para):
            if part in ("<b>", "</b>"):
                bold = part == "<b>"
            elif part.isspace():
                if cur:
                    words.append(cur); cur = []
            elif part:
                cur.append((part, bold))
        if cur:
            words.append(cur)
        line, x = [], 0.0
        for w in words:
            wl = sum(fonts[b].getlength(t) for t, b in w)
            if line and x + space + wl > max_w:
                lines.append(line); line, x = [], 0.0
            x += (space if line else 0) + wl
            line.append(w)
        lines.append(line)
    im = Image.new("RGB", (px_of(width_mm), line_h * len(lines) + px_of(1)), "white")
    draw = ImageDraw.Draw(im)
    for i, line in enumerate(lines):
        x = px_of(indent_mm)
        for w in line:
            for t, b in w:
                draw.text((x, i * line_h), t, font=fonts[b], fill="black")
                x += fonts[b].getlength(t)
            x += space
    return im


def save(fig, path, width_mm: float, height_mm: float, note: str | None = None):
    """Save a 300 dpi PNG of width_mm x height_mm, with an optional footnote included in the height."""
    path = Path(path).with_suffix(".png")
    if height_mm > MAX_HEIGHT_MM:
        print(f"  note: {path.name} is {height_mm:.0f} mm tall (> {MAX_HEIGHT_MM:.0f} mm page height)")
    if note:
        from PIL import Image

        block = text_block(note, width_mm)
        plot = render(fig, width_mm, height_mm - block.height / DPI * MM_PER_IN)
        im = Image.new("RGB", (plot.width, plot.height + block.height), "white")
        im.paste(plot, (0, 0)); im.paste(block, (0, plot.height))
    else:
        im = render(fig, width_mm, height_mm)
    im.save(path, dpi=(DPI, DPI))
    print(f"Wrote {path}  ({width_mm:.0f} x {height_mm:.0f} mm, {DPI} dpi)")
    return path


def px_of(mm_: float) -> int:
    """Millimetres -> pixels in the 300 dpi PNG."""
    return round(mm_ / MM_PER_IN * DPI)


def pil_font(pt: float, bold=False):
    from PIL import ImageFont

    return ImageFont.truetype(FONT_TTF.format("Bold" if bold else "Regular"), round(pt / PT_PER_IN * DPI))


def compose(panels, path, width_mm=DOUBLE_MM, gap_mm=2.0, title=None):
    """Combine rendered panels into one 300 dpi figure.

    ``panels`` is a list of rows, each a list of (panel letter or None, PIL image).
    """
    from PIL import Image, ImageDraw

    W = px_of(width_mm)
    gap = px_of(gap_mm)
    title_h = px_of(5) if title else 0
    rows_h = [max(im.height for _, im in row) for row in panels]
    H = title_h + sum(rows_h) + gap * (len(panels) - 1)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((0, title_h // 2), title, font=pil_font(FONT_PT, bold=True), fill="black", anchor="lm")
    y = title_h
    letter_font = pil_font(PANEL_LETTER_PT, bold=True)
    for row, h in zip(panels, rows_h):
        x = 0
        for letter, im in row:
            canvas.paste(im, (x, y))
            if letter:
                draw.text((x + px_of(0.3), y + px_of(0.3)), letter, font=letter_font, fill="black", anchor="lt")
            x += im.width
        y += h + gap
    path = Path(path).with_suffix(".png")
    canvas.save(path, dpi=(DPI, DPI))
    print(f"Wrote {path}  ({W / DPI * MM_PER_IN:.0f} x {H / DPI * MM_PER_IN:.0f} mm, {DPI} dpi)")
    return path
