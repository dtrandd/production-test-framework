# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2025 Delos Data, Inc.
"""
Inline SVG figures for the report.
"""

import html
from collections.abc import Callable

from .formatting import format_number

__all__ = [
    "FILTERABLE_LINES",
    "Line",
    "latency_percentile_figure",
    "percentile_figure",
    "scatter_figure",
    "styled_timeline_figure",
    "timeline_figure",
]

LATENCY_FAMILIES = (
    ("ttft", "TTFT", "time to first token"),
    ("tpot", "TPOT", "time per output token"),
    ("itl", "ITL", "inter-token latency"),
    ("e2el", "E2EL", "end-to-end latency"),
)

PERCENTILES = (
    ("mean", "mean"),
    ("median", "p50"),
    ("p90", "p90"),
    ("p99", "p99"),
    ("p99_9", "p99.9"),
)

MIN_BARS = 2

_WIDTH = 360
_ROW = 20
_BAR = 13
_LABEL_GUTTER = 46
_VALUE_GUTTER = 74
_RADIUS = 4


def _bar_path(x: float, y: float, width: float, height: float, radius: float = _RADIUS) -> str:
    """
    A bar with its data-end rounded and its baseline end square.
    """
    r = min(radius, width, height / 2)
    if r <= 0:
        return f"M{x},{y} h{width} v{height} h{-width} Z"
    right = x + width
    return (
        f"M{x},{y} H{right - r} A{r},{r} 0 0 1 {right},{y + r} "
        f"V{y + height - r} A{r},{r} 0 0 1 {right - r},{y + height} H{x} Z"
    )


def _family_values(latency: dict[str, float], suffix: str) -> list[tuple[str, float]]:
    """``[(label, value)]`` for one family, in percentile order, skipping what the run omitted."""
    found = []
    for key, label in PERCENTILES:
        value = latency.get(f"{key}_{suffix}")
        if value is not None:
            found.append((label, float(value)))
    return found


def _panel(name: str, description: str, values: list[tuple[str, float]], unit: str = "ms") -> str:
    """One small multiple: a horizontal bar per percentile, on this family's own scale."""
    height = _ROW * len(values)
    largest = max(value for _, value in values) or 1.0
    span = _WIDTH - _LABEL_GUTTER - _VALUE_GUTTER

    last = len(values) - 1
    steps = [round(index * 4 / last) if last else 0 for index in range(len(values))]

    marks = []
    for index, ((label, value), step) in enumerate(zip(values, steps, strict=True)):
        y = index * _ROW + (_ROW - _BAR) / 2
        width = max(value / largest * span, 1.0)
        reading = f"{format_number(value, ',.1f').removesuffix('.0')} {unit}"
        marks.append(
            f"<g><title>{html.escape(f'{name} {label}: {reading}')}</title>"
            f"<text class='cl' x='{_LABEL_GUTTER - 8}' y='{y + _BAR / 2}'>{html.escape(label)}</text>"
            f"<path class='cb{step}' d='{_bar_path(_LABEL_GUTTER, y, width, _BAR)}'/>"
            f"<text class='cv' x='{_LABEL_GUTTER + width + 6}' y='{y + _BAR / 2}'>{html.escape(reading)}</text>"
            "</g>"
        )

    return (
        "<figure class='chart'>"
        f"<figcaption class='above'><b>{html.escape(name)}</b> — {html.escape(description)} "
        f"({html.escape(unit)})</figcaption>"
        f"<svg viewBox='0 0 {_WIDTH} {height}' role='img' "
        f"aria-label='{html.escape(f'{name} percentiles, {unit}')}'>"
        f"<line class='ca' x1='{_LABEL_GUTTER}' y1='0' x2='{_LABEL_GUTTER}' y2='{height}'/>"
        f"{''.join(marks)}</svg>"
        "</figure>"
    )


def latency_percentile_figure(latency: dict[str, float]) -> str:
    """
    The latency distribution as small multiples, or "" when the run reported too little.

    One panel per family, each on **its own scale** -- TTFT and TPOT differ by two orders of
    magnitude, and a shared axis would flatten whichever is smaller into nothing. Every bar is
    labelled with its value so the panels are never compared by length alone.
    """
    return percentile_figure(
        [(name, description, "ms", _family_values(latency, suffix)) for suffix, name, description in LATENCY_FAMILIES]
    )


def percentile_figure(families: list[tuple[str, str, str, list[tuple[str, float]]]]) -> str:
    """
    Small multiples of percentile bars, one panel per ``(name, description, unit, [(label, value)])``
    family on its own scale, or "" when no family has :data:`MIN_BARS` values.
    """
    panels = [
        _panel(name, description, values, unit)
        for name, description, unit, values in families
        if len(values) >= MIN_BARS
    ]
    if not panels:
        return ""
    return f"<div class='charts'>{''.join(panels)}</div>"


_SCATTER_W = 360
_SCATTER_H = 200
_SCATTER_PAD = (78, 12, 14, 30)  # left, right, top, bottom


def _two_places(value: float, unit: str) -> str:
    return format_number(value, significant=2)


#: A y-axis title longer than this puts its "(unit)" on a second line.
_Y_TITLE_ONE_LINE = 18


def _y_axis_title(text: str, middle: float, axis_x: float) -> str:
    """
    The rotated y-axis title, centred on the axis and just left of it, its unit on a second line
    when it is long. The axis's numbers sit only at its ends, so the title never meets them.
    """
    name, separator, unit = text.rpartition(" (")
    lines = [name, f"({unit}"] if separator and len(text) > _Y_TITLE_ONE_LINE else [text]
    # Rotated -90 degrees, each later line sits to the right of the one before, nearer the plot.
    spans = "".join(
        f"<tspan x='0' dy='{'0' if index == 0 else '1.15em'}'>{html.escape(line)}</tspan>"
        for index, line in enumerate(lines)
    )
    # Each line's baseline is its right edge once rotated; the last one sits 6px off the axis.
    x = axis_x - 6 - 11.5 * (len(lines) - 1)
    return (
        f"<text class='cv' x='0' y='0' text-anchor='middle' transform='translate({x} {middle}) rotate(-90)'>"
        f"{spans}</text>"
    )


def _scatter_panel(
    title: str,
    x_label: str,
    y_label: str,
    points: list[tuple[float, float, str, bool]],
    x_title: str = "",
    y_title: str = "",
    *,
    formatter: Callable[[float, str], str] = _two_places,
) -> str:
    left, right, top, bottom = _SCATTER_PAD
    width, height = _SCATTER_W - left - right, _SCATTER_H - top - bottom
    xs = [x for x, _, _, _ in points]
    ys = [y for _, y, _, _ in points]
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(0.0, min(ys)), max(ys)
    x_span = (x_hi - x_lo) or abs(x_hi) or 1.0
    y_span = (y_hi - y_lo) or abs(y_hi) or 1.0
    x_lo, x_hi = x_lo - x_span * 0.1, x_hi + x_span * 0.1
    if min(xs) >= 0:
        x_lo = max(0.0, x_lo)
    y_hi += y_span * 0.1

    def place(x: float, y: float) -> tuple[float, float]:
        return left + (x - x_lo) / (x_hi - x_lo) * width, top + height - (y - y_lo) / (y_hi - y_lo) * height

    marks = []
    for x, y, label, current in sorted(points, key=lambda point: point[3]):
        px, py = place(x, y)
        reading = f"{label}: {formatter(x, x_label)} {x_label}, {formatter(y, y_label)} {y_label}"
        marks.append(
            f"<g><title>{html.escape(reading)}</title>"
            f"<circle class='{'cb4' if current else 'cb1'}' cx='{px:.1f}' cy='{py:.1f}' r='{5 if current else 3.5}'/>"
            "</g>"
        )
    tick = {
        name: html.escape(formatter(value, unit))
        for name, value, unit in (
            ("x_lo", x_lo, x_label),
            ("x_hi", x_hi, x_label),
            ("y_lo", y_lo, y_label),
            ("y_hi", y_hi, y_label),
        )
    }
    base, middle = top + height, left + width / 2
    axes = (
        f"<line class='ca' x1='{left}' y1='{base}' x2='{left + width}' y2='{base}'/>"
        f"<line class='ca' x1='{left}' y1='{top}' x2='{left}' y2='{base}'/>"
        f"<text class='cl' x='{left - 4}' y='{top}'>{tick['y_hi']}</text>"
        f"<text class='cl' x='{left - 4}' y='{base}'>{tick['y_lo']}</text>"
        f"<text class='cv' x='{left}' y='{base + 12}'>{tick['x_lo']}</text>"
        f"<text class='cl' x='{left + width}' y='{base + 12}'>{tick['x_hi']}</text>"
        f"<text class='cv' x='{middle}' y='{base + 24}' text-anchor='middle'>{html.escape(x_title or x_label)}</text>"
        f"{_y_axis_title(y_title or y_label, top + height / 2, left)}"
    )
    return (
        "<figure class='chart'>"
        f"<figcaption class='above'><b>{html.escape(title)}</b> ({html.escape(y_label)})</figcaption>"
        f"<svg viewBox='0 0 {_SCATTER_W} {_SCATTER_H}' role='img' aria-label='{html.escape(title)}'>"
        f"{axes}{''.join(marks)}</svg>"
        "</figure>"
    )


def _scatter_legend(entries: list[tuple[str, bool]]) -> str:
    """One row naming each kind of point the panels draw."""
    marks, x = [], 6.0
    for label, current in entries:
        marks.append(
            f"<circle class='{'cb4' if current else 'cb1'}' cx='{x}' cy='9' r='{5 if current else 3.5}'/>"
            f"<text class='cv' x='{x + 10}' y='9'>{html.escape(label)}</text>"
        )
        x += 24 + 6.5 * len(label)
    # Drawn 1.4x so its text matches the panels' scaled-up labels.
    size = f"viewBox='0 0 {x:.0f} 18' style='width:{x * 1.4:.0f}px'"
    return f"<div class='chart'><svg {size} role='img' aria-label='legend'>{''.join(marks)}</svg></div>"


def scatter_figure(
    panels: list[tuple],
    legend: tuple[str, str] = ("this run", "other runs"),
    formatter: Callable[[float, str], str] = _two_places,
) -> str:
    """
    Small-multiple scatter plots, one per ``(title, x_unit, y_unit, points[, x_title, y_title])``
    panel, under a legend. The axis titles default to the units.

    Each point is ``(x, y, label, current)``; current points are drawn larger and darker and named
    by ``legend[0]``, the rest by ``legend[1]``. Panels with no point are left out, and "" is
    returned when none remain.
    """
    drawn = [_scatter_panel(*panel, formatter=formatter) for panel in panels if panel[3]]
    if not drawn:
        return ""
    kinds = {current for panel in panels for *_, current in panel[3]}
    entries = [(name, current) for name, current in ((legend[0], True), (legend[1], False)) if current in kinds]
    return f"{_scatter_legend(entries)}<div class='charts'>{''.join(drawn)}</div>"


_LINE_W = 360
_LINE_H = 180
_LINE_PAD = (44, 12, 10, 30)  # left, right, top, bottom


#: Gridline spacing on a 0-100% timeline panel.
_PERCENT_STEP = 10

#: A timeline's line: ``(label, [(seconds, value)], css class)``.
Line = tuple[str, list[tuple[float, float]], str]


def _timeline_panel(title: str, unit: str, lines: list[Line], y_top: float) -> str:
    left, right, top, bottom = _LINE_PAD
    width, height = _LINE_W - left - right, _LINE_H - top - bottom
    end = max(x for _, points, _ in lines for x, _ in points) or 1.0
    top_value = max([y_top, *(y for _, points, _ in lines for _, y in points)]) or 1.0

    def path(points: list[tuple[float, float]]) -> str:
        return " ".join(f"{left + x / end * width:.1f},{top + height - y / top_value * height:.1f}" for x, y in points)

    marks = [
        f"<polyline class='{css}' points='{path(points)}'><title>{html.escape(label)}</title></polyline>"
        for label, points, css in lines
    ]
    base = top + height
    minutes = html.escape(format_number(end / 60, significant=2))
    if unit == "%" and top_value == 100:
        steps = range(_PERCENT_STEP, 100 + _PERCENT_STEP, _PERCENT_STEP)
    else:
        steps = ()
    grid = "".join(
        f"<line class='cg' x1='{left}' y1='{(y := base - pct / 100 * height):.1f}' x2='{left + width}' y2='{y:.1f}'/>"
        f"<text class='cl' x='{left - 4}' y='{y:.1f}'>{pct}</text>"
        for pct in steps
    )
    y_top_label = (
        ""
        if steps
        else (
            f"<text class='cl' x='{left - 4}' y='{top}'>{html.escape(format_number(top_value, significant=3))}</text>"
        )
    )
    axes = (
        f"{grid}<line class='ca' x1='{left}' y1='{base}' x2='{left + width}' y2='{base}'/>"
        f"<line class='ca' x1='{left}' y1='{top}' x2='{left}' y2='{base}'/>"
        f"{y_top_label}"
        f"<text class='cl' x='{left - 4}' y='{base}'>0</text>"
        f"<text class='cv' x='{left}' y='{base + 12}'>0</text>"
        f"<text class='cl' x='{left + width}' y='{base + 12}'>{minutes}</text>"
        f"<text class='cv' x='{left + width / 2}' y='{base + 24}' text-anchor='middle'>minutes into the run</text>"
    )
    return (
        "<figure class='chart'>"
        f"<figcaption class='above'><b>{html.escape(title)}</b> ({html.escape(unit)})</figcaption>"
        f"<svg viewBox='0 0 {_LINE_W} {_LINE_H}' role='img' aria-label='{html.escape(title)} over the run'>"
        f"{axes}{''.join(marks)}</svg>"
        "</figure>"
    )


#: Line classes the legend can filter by; report.css hides each one whose box is clear while another is ticked.
FILTERABLE_LINES = ("cs1", "cs4", "cp1", "cp4", "cd1", "cd4")


def _timeline_legend(entries: list[tuple[str, str]]) -> str:
    """A legend whose entries are checkboxes: ticking some shows only their lines in the figure's panels."""
    filterable = all(css in FILTERABLE_LINES for css, _ in entries) and len(entries) > 1
    items = []
    for css, label in entries:
        box = f"<input type='checkbox' value='{html.escape(css)}'>" if filterable else ""
        items.append(
            f"<label>{box}<svg viewBox='0 0 20 10' aria-hidden='true'>"
            f"<line class='{html.escape(css)}' x1='0' y1='5' x2='20' y2='5'/></svg>{html.escape(label)}</label>"
        )
    hint = "<span class='hint'>Tick entries to show only those lines.</span>" if filterable else ""
    return f"<div class='chart legend' role='group' aria-label='legend'>{''.join(items)}{hint}</div>"


def styled_timeline_figure(panels: list[tuple[str, str, list[Line], float]], legend: list[tuple[str, str]]) -> str:
    """
    Line charts over a run, one per ``(title, unit, lines, y_top)`` panel, each line drawn in order
    in its own css class, under a legend of ``(css class, label)``. The y axis runs from 0 to *y_top*
    or the highest value. Panels with no line of two points are left out, and "" is returned when
    none remain. When every class is in :data:`FILTERABLE_LINES`, the legend's entries filter the lines.
    """
    drawn = [_timeline_panel(*panel) for panel in panels if any(len(points) >= 2 for _, points, _ in panel[2])]
    if not drawn:
        return ""
    return f"<div class='timeline'>{_timeline_legend(legend)}<div class='charts'>{''.join(drawn)}</div></div>"


def timeline_figure(
    panels: list[tuple[str, str, list[tuple[str, list[tuple[float, float]]]], float]],
    legend: tuple[str, str] = ("each GPU", "mean of the GPUs"),
) -> str:
    """
    Line charts over a run, one per ``(title, unit, lines, y_top)`` panel, under a legend naming the
    thin and bold lines. *lines* are ``(label, [(seconds, value)])``: each GPU's, drawn thin, then
    their mean, drawn bold. The y axis runs from 0 to *y_top* or the highest value. Panels with fewer
    than two points in their mean are left out, and "" is returned when none remain.
    """
    styled = [
        (title, unit, [*((label, points, "cs1") for label, points in lines[:-1]), (*lines[-1], "cs4")], y_top)
        for title, unit, lines, y_top in panels
        if lines and len(lines[-1][1]) >= 2
    ]
    return styled_timeline_figure(styled, [("cs1", legend[0]), ("cs4", legend[1])])
