"""The windows of the event types on the traces: a panel per type.

The view of the event-related transients (``ErtView``) shows the
windows of the event types on a grid of panels, one per type that the
ERTs cut (checked in their form), each on its own time axis: the window
of the type with a margin each side, as the traces are cut
(``panel_span``). A panel has the means of the traces of
its type, a curve per group, or their heat map, a row per recording or
another unit, which the view gives it (``set_curves``, ``set_heat``);
the window of the type, which a drag sets (its own with solid edges,
that of all types dashed); with a method of the traces, its baseline,
hatched; and, in a strip under it, where the other events fall around
those of the type (``behapy.workbench.summaries.relative_onsets``). The
windows are the ``TypeWindows`` of the traces and the templates, so the
forms change as a window is dragged. The notes say which windows often
hold events of another type, and how many (``window_overlaps``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from behapy.workbench.recipes import MARGIN, widened
from behapy.workbench.summaries import only_recordings, relative_onsets, window_overlaps

from .theme import STALE_OPACITY, colors, restyle, type_colors

if TYPE_CHECKING:
    from .recipe_forms import TypeChecks

__all__ = [
    "COLUMNS", "OVERLAP_NOTE", "PER_WINDOW_NOTE", "Curve", "HeatRows", "WindowPanels",
    "bin_width", "panel_span", "sequence_colors", "snapped",
]

# the share of the windows of a type that hold another type, from which
# the notes name it, and the mean number of events of another type per
# window from which they say how many
OVERLAP_NOTE = 0.3
PER_WINDOW_NOTE = 1.5
# the columns of the grid of panels, at most, and the least width of a
# column in pixels
COLUMNS = 3
_COLUMN_WIDTH = 300
# a panel whose axis is this many times longer than the median of the
# others takes two columns
_LONG = 2.5
_TITLE_HEIGHT = 20
_PANEL_HEIGHT = 160
_STRIP_HEIGHT = 46
_AXIS_WIDTH = 64
# the part of the height of a strip that the tallest stack of bars
# takes, and where the ticks of a basis are
_BARS = 0.72
_TICKS = (0.8, 1.0)
_STEPS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)


def bin_width(span) -> float:
    """The width of the bars over a span: a round number of seconds, so
    that the span holds about 60 bars or fewer."""
    length = float(span[1]) - float(span[0])
    for step in _STEPS:
        if length / step <= 60:
            return step
    return _STEPS[-1]


def snapped(window, fs: float) -> tuple:
    """A window with its ends at whole samples of ``fs``, as the offsets
    of a template are (``round(start * fs)``); at least a sample long."""
    a, b = round(float(window[0]) * fs), round(float(window[1]) * fs)
    if b <= a:
        b = a + 1
    return (a / fs, b / fs)


def panel_span(window, margin=MARGIN) -> tuple:
    """The time axis of the panel of a type: its window with the margin
    each side, as the traces are cut (``ErtRecipe.wide``). A window that
    does not end after it starts, as it is being typed, has the axis of
    its ends with the least margin."""
    a, b = float(window[0]), float(window[1])
    if b > a:
        return widened((a, b), margin)
    least = float(margin[1]) or 1.0
    return (min(a, b, 0.0) - least, max(a, b, 0.0) + least)


def sequence_colors(n: int) -> list:
    """``n`` colours in a sequence (viridis), for the groups of the
    curves, from dark to light; in dark mode, from the middle."""
    if n <= 0:
        return []
    cmap = pg.colormap.get("viridis")
    lo, hi = (0.3, 1.0) if colors().dark else (0.0, 0.85)
    points = np.linspace(lo, hi, n) if n > 1 else np.array([lo])
    return [cmap.map(float(p), mode="qcolor").name() for p in points]


def _seconds(value: float) -> str:
    return f"{value:g}"


class _Title(pg.LabelItem):
    """The title of a panel: a long one is cut rather than widening the
    grid past the view."""

    def updateMin(self) -> None:
        super().updateMin()
        self.setMinimumWidth(1)


@dataclass
class Curve:
    """A curve of a panel: a mean over the offsets of the traces, with
    its spread as a band when it has one.

    Attributes:
        label: What the curve is the mean of, for the legend.
        seconds: The offsets in seconds.
        mean: The mean at each offset.
        spread: The half-height of the band at each offset; None for no
            band.
        color: Its colour.
        dashed: Drawn dashed: the mean of every group together.
    """

    label: str
    seconds: np.ndarray
    mean: np.ndarray
    spread: np.ndarray | None = None
    color: str = "#000000"
    dashed: bool = False


@dataclass
class HeatRows:
    """The heat map of a panel, a row per recording or another unit.

    Attributes:
        values: The traces, a row per unit and a column per offset.
        seconds: The offsets in seconds.
        ticks: ``(row, text)``: the labels of the rows, at the middle of
            a group or of a row.
        lines: The rows that start a group, after the first, where a
            line is drawn.
    """

    values: np.ndarray
    seconds: np.ndarray
    ticks: list = field(default_factory=list)
    lines: list = field(default_factory=list)


class WindowPanels(QtWidgets.QWidget):
    """A panel per event type, on which its window is set.

    The panels are the checked types of a ``TypeChecks``
    (``set_checks``), those of the traces, in the order of its table;
    without one, a hint says to check the types to cut. On a panel, a
    drag of the window, or of one of its ends, gives the type its own
    window, its ends at whole samples while "Snap to the samples" is
    checked; a double click gives it the window of all types again. A
    type whose axis is much longer than the others takes two columns.

    What the panels show is given to them: ``set_mode`` ("means" or
    "heat maps"), ``set_curves`` or ``set_heat`` (the traces, by the
    view), ``set_events`` (the events after the steps, for the strips
    and the notes), ``set_only`` (the recordings shown), ``set_fs``,
    ``set_margin``, ``set_baselines_shown``, ``set_bases`` (where the
    basis of each type puts its functions, ticks in the strips) and
    ``set_stale``.

    Signals:
        recording_changed: What the trace of a recording shows changed:
            the windows, or "Show on the recording".
    """

    recording_changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.checks: TypeChecks | None = None
        self.mode = "means"
        self.events = None
        self.only = None
        self.fs = None
        self.margin = MARGIN
        self.stale = False
        self.bases: dict = {}
        self.curves: dict = {}
        self.curves_title = ""
        self.legend_entries: list = []
        self.heat: dict = {}
        self.heat_note = ""
        self.panels: dict = {}
        # the strip of each type: (edges, {other type: rates}) of its bars
        self.strips: dict = {}
        # the notes: (type, other type, share, per window) of the windows
        # that hold another type often
        self.overlaps: list = []
        self._rows: list | None = None
        # the cells of the panels in the grid, as _layout gives them
        self._cells = None
        self._baselines = False
        self._updating = False
        self._dragging = None
        self._build()

    # ------------------------------------------------------------------
    # Building

    def _build(self) -> None:
        self.other_events = QtWidgets.QCheckBox("Other events")
        self.other_events.setToolTip(
            "In a strip under each panel, where the events after the steps fall around the "
            "events of its type: per event of the type and per second, coloured by type"
        )
        self.snap = QtWidgets.QCheckBox("Snap to the samples")
        self.snap.setToolTip("Put the ends of a window dragged at whole samples of the data")
        self.on_recording = QtWidgets.QCheckBox("Show on the recording")
        self.on_recording.setToolTip(
            "The trace of the recording under the views shows these windows as spans"
        )
        for box in (self.other_events, self.snap, self.on_recording):
            box.setChecked(True)
        self.other_events.toggled.connect(lambda _: self._draw_strips())
        self.on_recording.toggled.connect(lambda _: self.recording_changed.emit())
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        # what is shown instead of the panels while there are none
        self.empty = QtWidgets.QLabel("")
        self.empty.setWordWrap(True)
        self.empty.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.empty.setContentsMargins(24, 24, 24, 24)
        self.empty.setVisible(False)
        self.plots = pg.GraphicsLayoutWidget()
        self.plots.scene().sigMouseClicked.connect(self._clicked)
        # the legend, in a cell of the grid of the panels
        self.legend_text = ""
        self.legend = self._legend_label()
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self.plots)
        self.scroll = scroll
        # the notes and the strips are made once the windows rest
        self.later = QtCore.QTimer(self)
        self.later.setSingleShot(True)
        self.later.setInterval(150)
        self.later.timeout.connect(self._rested)
        row = QtWidgets.QHBoxLayout()
        for box in (self.other_events, self.snap, self.on_recording):
            row.addWidget(box)
        row.addStretch(1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        layout.addWidget(self.info)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.empty, 1)

    def set_checks(self, checks: TypeChecks) -> None:
        """The types of the panels and their windows: those of the
        traces."""
        if self.checks is not None:
            self.checks.changed.disconnect(self._checks_changed)
        self.checks = checks
        checks.changed.connect(self._checks_changed)
        self._rows = None
        self._checks_changed()

    def rows(self) -> list:
        """The types of the panels, in their order: those checked."""
        return [] if self.checks is None else self.checks.checked()

    def empty_text(self) -> str:
        """What is shown instead of the panels while there are none; ""
        while there are."""
        if self.rows():
            return ""
        if self.checks is None or not self.checks.windows.types():
            return "No event types: the events after the steps of the Events tab have none."
        return (
            "Check the event types to cut, in the table of the form beside: a panel per type "
            "checked, to set its window on its traces."
        )

    def _show_empty(self) -> None:
        text = self.empty_text()
        self.empty.setText(text)
        self.empty.setVisible(bool(text))
        self.scroll.setVisible(not text)
        self.info.setVisible(not text)

    def span_of(self, name: str) -> tuple:
        """The time axis of the panel of a type."""
        return panel_span(self.checks.windows.window_of(name), self.margin)

    def columns(self) -> int:
        """The columns of the grid: ``COLUMNS``, fewer in a narrow view."""
        return max(1, min(COLUMNS, int(self.width() // _COLUMN_WIDTH)))

    def _layout(self, names: list) -> tuple:
        """The cell of each panel, ``(row, column, columns)``, and that of
        the legend, in a grid of ``columns()`` columns at most; a long
        panel takes two columns, and starts a row when one is left."""
        n = len(names)
        columns = max(1, min(self.columns(), n + 1))
        lengths = {name: self.span_of(name)[1] - self.span_of(name)[0] for name in names}
        cells, r, c = {}, 0, 0
        for name in names:
            others = [lengths[o] for o in names if o != name]
            wide = (
                columns > 1 and others
                and lengths[name] > _LONG * float(np.median(others))
            )
            width = 2 if wide else 1
            if c + width > columns:
                r, c = r + 1, 0
            cells[name] = (r, c, width)
            c += width
            if c >= columns:
                r, c = r + 1, 0
        legend = (r, c, columns - c)
        return cells, legend, columns

    def _build_panels(self) -> None:
        """A panel and its strip per type, and the legend in the first
        free cell."""
        self.plots.clear()
        self.panels = {}
        names = self.rows()
        self._rows = names
        self._show_empty()
        c = colors()
        palette = type_colors(self.checks.windows.types()) if self.checks is not None else {}
        cells, legend, columns = self._cells = self._layout(names)
        grid = self.plots.ci.layout
        n_rows = max([r for r, _, _ in cells.values()] + [legend[0]]) + 1
        for name in names:
            r, col, width = cells[name]
            color = palette.get(name, c.trace)
            title = _Title(justify="center")
            self.plots.addItem(title, row=3 * r, col=col, colspan=width)
            plot = self.plots.addPlot(row=3 * r + 1, col=col, colspan=width)
            strip = self.plots.addPlot(row=3 * r + 2, col=col, colspan=width)
            for item in (plot, strip):
                item.hideButtons()
                item.setMenuEnabled(False)
                item.getViewBox().setMouseEnabled(x=False, y=False)
                item.getAxis("left").setWidth(_AXIS_WIDTH)
                item.showGrid(x=True, y=False, alpha=0.15)
            plot.hideAxis("bottom")
            plot.showGrid(x=True, y=self.mode == "means", alpha=0.15)
            strip.setXLink(plot)
            strip.setYRange(0.0, 1.0, padding=0.0)
            strip.getAxis("left").setStyle(showValues=False)
            strip.getAxis("left").setTicks([[]])
            strip.getAxis("bottom").setHeight(24)
            zero = pg.mkPen((120, 120, 120), style=QtCore.Qt.PenStyle.DashLine)
            plot.addLine(x=0, pen=zero)
            strip.addLine(x=0, pen=zero)
            region = pg.LinearRegionItem(self.checks.windows.window_of(name), swapMode="block")
            region.setZValue(10)
            region.sigRegionChanged.connect(
                lambda item, name=name: self._region_moved(name, item, "window")
            )
            region.sigRegionChangeFinished.connect(lambda _, name=name: self._drag_finished(name))
            plot.addItem(region)
            baseline = pg.LinearRegionItem(self.checks.windows.baseline_of(name), swapMode="block")
            baseline.setZValue(9)
            baseline.sigRegionChanged.connect(
                lambda item, name=name: self._region_moved(name, item, "baseline")
            )
            baseline.sigRegionChangeFinished.connect(lambda _, name=name: self._drag_finished(name))
            plot.addItem(baseline)
            shade = pg.LinearRegionItem(self.checks.windows.window_of(name), movable=False)
            shade.setZValue(-10)
            strip.addItem(shade)
            ticks = strip.plot([], [], pen=pg.mkPen(c.ink, width=1), connect="pairs")
            ticks.setZValue(6)
            if self.mode == "heat maps":
                plot.invertY(True)
            else:
                plot.getViewBox().setAutoVisible(y=True)
            self.panels[name] = SimpleNamespace(
                name=name, color=color, title=title, plot=plot, strip=strip, region=region,
                baseline=baseline, shade=shade, ticks=ticks, items=[], bars=[], lines=[],
                span=None,
            )
        for r in range(n_rows):
            # the plots take the height that the view has to spare
            grid.setRowFixedHeight(3 * r, _TITLE_HEIGHT)
            grid.setRowMinimumHeight(3 * r + 1, _PANEL_HEIGHT)
            grid.setRowStretchFactor(3 * r + 1, 1)
            grid.setRowFixedHeight(3 * r + 2, _STRIP_HEIGHT)
        proxy = QtWidgets.QGraphicsProxyWidget()
        # the label of the legend is gone with the grid cleared
        self.legend = self._legend_label()
        proxy.setWidget(self.legend)
        # the legend takes the width the panels leave it
        proxy.setMinimumSize(0, 0)
        proxy.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored)
        self.plots.addItem(proxy, row=3 * legend[0], col=legend[1], rowspan=3, colspan=max(1, legend[2]))
        for col in range(columns):
            grid.setColumnStretchFactor(col, 1)
        self.plots.setMinimumHeight(n_rows * (_TITLE_HEIGHT + _PANEL_HEIGHT + _STRIP_HEIGHT + 24) + 20)
        restyle(self.plots)
        for panel in self.panels.values():
            self._place(panel)
            self._range(panel)
        self._fit()
        self._draw_data()
        self._compute_strips()
        self._draw_strips()
        self._draw_ticks()
        self.update_notes()

    def _fit(self) -> None:
        """The grid as wide as the view, and its panels placed at once,
        so that a click finds them before Qt lays them out."""
        self.plots.resizeEvent(None)
        self.plots.ci.layout.activate()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # the panels laid out again when the view takes more or fewer
        # columns
        if self.checks is not None and self._cells is not None \
                and self._dragging is None and self._layout(self.rows()) != self._cells:
            self._build_panels()

    def _legend_label(self) -> QtWidgets.QLabel:
        """A label of the legend, with its text."""
        label = QtWidgets.QLabel(self.legend_text)
        label.setWordWrap(True)
        label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        label.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        label.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
        label.setStyleSheet(f"background: transparent; color: {QtGui.QColor(*colors().foreground).name()}")
        label.setContentsMargins(12, 24, 6, 6)
        label.setMinimumSize(1, 1)
        label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored)
        return label

    # ------------------------------------------------------------------
    # What the panels are given

    def set_mode(self, mode: str) -> None:
        """Show the means of the traces ("means") or their heat maps
        ("heat maps")."""
        if mode not in ("means", "heat maps"):
            raise ValueError(f"The mode is 'means' or 'heat maps', not {mode!r}.")
        if mode != self.mode:
            self.mode = mode
            if self.checks is not None:
                self._build_panels()

    def set_curves(self, curves: dict, legend=(), title: str = "") -> None:
        """The curves of each type (a list of ``Curve``), and the entries
        of the legend, ``(label, color, dashed)``, under ``title``."""
        self.curves = dict(curves)
        self.legend_entries = list(legend)
        self.curves_title = title
        self._draw_data()
        self._write_legend()

    def set_heat(self, heat: dict, note: str = "") -> None:
        """The heat map of each type (a ``HeatRows``), and what it shows,
        for the legend."""
        self.heat = dict(heat)
        self.heat_note = note
        self._draw_data()
        self._write_legend()

    def set_events(self, events) -> None:
        """The events after the steps (None when a step fails): the
        strips and the notes."""
        self.events = events
        self._compute_strips()
        self._draw_strips()
        self.update_notes()

    def set_only(self, only: dict | None) -> None:
        """The recordings whose events the strips and the notes count: the
        values kept of some recording levels (``only_recordings``)."""
        if only != self.only:
            self.only = only
            self._compute_strips()
            self._draw_strips()
            self.update_notes()

    def set_fs(self, fs: float | None) -> None:
        """The sampling rate of the data, to snap to and to count the
        offsets of a window; None when it is not known."""
        self.fs = fs
        self.snap.setEnabled(fs is not None)
        self.snap.setText("Snap to the samples" if fs is None else f"Snap to the samples ({fs:g} Hz)")
        self.update_notes()

    def set_margin(self, margin) -> None:
        """The margin of the axes each side of the windows, as the traces
        are cut: ``(share, seconds)``."""
        margin = tuple(float(v) for v in margin)
        if margin != tuple(self.margin):
            self.margin = margin
            if self.checks is not None:
                self._build_panels()

    def set_baselines_shown(self, shown: bool) -> None:
        """Show the baselines, or not: those of the traces with a method."""
        shown = bool(shown)
        if shown != self._baselines:
            self._baselines = shown
            for panel in self.panels.values():
                self._place(panel)

    def set_bases(self, bases: dict) -> None:
        """Where the basis of the templates of each type puts its
        functions: the time of the peak of each, in seconds; a type not
        in it has a free value per offset."""
        bases = {name: np.asarray(t, dtype=float) for name, t in dict(bases).items()}
        if bases.keys() == self.bases.keys() and all(
            np.array_equal(t, self.bases[name]) for name, t in bases.items()
        ):
            return
        self.bases = bases
        self._draw_ticks()
        self._write_legend()

    def set_stale(self, stale: bool) -> None:
        """Grey the traces out when they are out of date; the windows stay
        as they are."""
        stale = bool(stale)
        if stale != self.stale:
            self.stale = stale
            for panel in self.panels.values():
                for item in panel.items:
                    item.setOpacity(STALE_OPACITY if stale else 1.0)

    # ------------------------------------------------------------------
    # The windows

    def windows_shown(self) -> dict:
        """The window of each type that the traces take."""
        if self.checks is None:
            return {}
        return self.checks.windows_of_checked()

    def snapped(self, window) -> tuple:
        """A window at whole samples while "Snap to the samples" is
        checked."""
        if self.snap.isChecked() and self.fs:
            return snapped(window, self.fs)
        return (float(window[0]), float(window[1]))

    def _region_moved(self, name: str, item, what: str) -> None:
        if self._updating or self.checks is None:
            return
        self._dragging = name
        window = self.snapped(item.getRegion())
        windows = self.checks.windows
        if what == "window":
            windows.set_own_window(name, window)
        else:
            windows.set_own_baseline(name, window)
        # at the snapped ends even when the windows did not change
        self._place(self.panels.get(name))

    def _drag_finished(self, name: str) -> None:
        """A drag ended: the axis of the panel follows its window."""
        self._dragging = None
        if self._layout(self.rows()) != self._cells:
            self._build_panels()
            return
        panel = self.panels.get(name)
        if panel is not None and self._range(panel):
            self.later.start()

    def _clicked(self, event) -> None:
        """A double click on a panel gives its type the window of all
        types again."""
        if not event.double() or self.checks is None:
            return
        panel = self.panel_at(event.scenePos())
        if panel is not None:
            self.checks.windows.reset(panel.name, self._baselines)
            event.accept()

    def panel_at(self, pos):
        """The panel at a point of the scene (its plot or its strip), or
        None."""
        for panel in self.panels.values():
            for item in (panel.plot, panel.strip):
                if item.getViewBox().sceneBoundingRect().contains(pos):
                    return panel
        return None

    def _checks_changed(self) -> None:
        """The types, their checks or their windows changed."""
        if self.checks is None:
            return
        rows = self.rows()
        if rows != self._rows or (self._dragging is None and self._layout(rows) != self._cells):
            # new types, or a window long enough to take two columns, or
            # one that no longer is
            self._build_panels()
        else:
            ranged = False
            for panel in self.panels.values():
                self._place(panel)
                if self._dragging is None:
                    ranged |= self._range(panel)
            if ranged:
                self._draw_data()
            self._fit()
        self.later.start()
        if self.on_recording.isChecked():
            self.recording_changed.emit()

    def _range(self, panel) -> bool:
        """Set the axis of a panel to the window of its type with the
        margin; whether it changed."""
        span = self.span_of(panel.name)
        if span == panel.span:
            return False
        panel.span = span
        panel.plot.setXRange(*span, padding=0.0)
        if self.mode == "means":
            panel.plot.getViewBox().enableAutoRange(axis="y")
        return True

    def _place(self, panel) -> None:
        """Put the regions of a panel where the windows of its type are,
        and draw them as its own or those of all types."""
        if panel is None or self.checks is None:
            return
        name, windows = panel.name, self.checks.windows
        heat = self.mode == "heat maps"
        self._updating = True
        try:
            for item, window, own in (
                (panel.region, windows.window_of(name), windows.own_window(name) is not None),
                (panel.baseline, windows.baseline_of(name), windows.own_baseline(name) is not None),
            ):
                if tuple(item.getRegion()) != tuple(window):
                    item.setRegion(window)
                style = QtCore.Qt.PenStyle.SolidLine if own else QtCore.Qt.PenStyle.DashLine
                for line in item.lines:
                    line.setPen(pg.mkPen(panel.color, width=2.5 if own else 1.5, style=style))
                    line.setHoverPen(pg.mkPen(panel.color, width=4, style=style))
                color = QtGui.QColor(panel.color)
                if item is panel.region:
                    color.setAlpha(0 if heat else (55 if own else 35))
                    item.setBrush(QtGui.QBrush(color))
                else:
                    color.setAlpha(150)
                    item.setBrush(QtGui.QBrush(color, QtCore.Qt.BrushStyle.BDiagPattern))
                hover = QtGui.QColor(panel.color)
                hover.setAlpha(40 if heat else 90)
                item.setHoverBrush(QtGui.QBrush(hover))
            panel.shade.setRegion(windows.window_of(name))
            shade = QtGui.QColor(panel.color)
            shade.setAlpha(35)
            panel.shade.setBrush(QtGui.QBrush(shade))
            for line in panel.shade.lines:
                line.setPen(pg.mkPen(panel.color, width=1))
        finally:
            self._updating = False
        panel.baseline.setVisible(self._baselines)
        a, b = windows.window_of(name)
        own = windows.own_window(name) is not None
        n = windows.count(name)
        grey = QtGui.QColor(*colors().foreground).name()
        events = "no events" if not windows.has_events(name) else (
            "" if n is None else f"{n} event{'' if n == 1 else 's'}"
        )
        panel.title.setText(
            f"<span style='color:{panel.color}; font-weight:600'>{name}</span>"
            f"<span style='color:{grey}'> {events} · {_seconds(a)} to {_seconds(b)} s"
            f"{'' if own else ' (all types)'}</span>",
            size="9pt",
        )

    # ------------------------------------------------------------------
    # The traces

    def _draw_data(self) -> None:
        """Draw the curves or the heat map of each panel."""
        heat = self.mode == "heat maps"
        for panel in self.panels.values():
            for item in panel.items + panel.lines:
                panel.plot.removeItem(item)
            panel.items, panel.lines = [], []
            if heat:
                self._draw_heat(panel, self.heat.get(panel.name))
            else:
                for curve in self.curves.get(panel.name, ()):
                    self._draw_curve(panel, curve)
            for item in panel.items:
                item.setOpacity(STALE_OPACITY if self.stale else 1.0)
            if not heat:
                panel.plot.getViewBox().enableAutoRange(axis="y")

    def _draw_curve(self, panel, curve: Curve) -> None:
        style = QtCore.Qt.PenStyle.DashLine if curve.dashed else QtCore.Qt.PenStyle.SolidLine
        item = panel.plot.plot(
            curve.seconds, curve.mean, pen=pg.mkPen(curve.color, width=2 if curve.dashed else 1.5, style=style),
        )
        item.setZValue(12 if curve.dashed else 11)
        # a long window has more samples than the panel has pixels: each
        # pixel draws the mean of its samples
        item.setDownsampling(auto=True, method="mean")
        item.setClipToView(True)
        panel.items.append(item)
        if curve.spread is not None:
            spread = np.nan_to_num(curve.spread)
            upper = pg.PlotCurveItem(curve.seconds, curve.mean + spread)
            lower = pg.PlotCurveItem(curve.seconds, curve.mean - spread)
            brush = pg.mkColor(curve.color)
            brush.setAlpha(40)
            fill = pg.FillBetweenItem(upper, lower, brush=brush)
            fill.setZValue(3)
            panel.plot.addItem(fill)
            panel.items.append(fill)

    def _draw_heat(self, panel, rows: HeatRows | None) -> None:
        axis = panel.plot.getAxis("left")
        if rows is None or rows.values.size == 0:
            axis.setTicks(None)
            return
        values = rows.values
        seconds = rows.seconds
        step = float(np.median(np.diff(seconds))) if len(seconds) > 1 else 1.0
        # the mean of the samples of each pixel, for a long window
        image = pg.ImageItem(axisOrder="row-major", autoDownsample=True)
        image.setColorMap(pg.colormap.get("CET-D1"))
        finite = np.abs(values[np.isfinite(values)])
        top = float(np.percentile(finite, 99)) if finite.size else 1.0
        top = top if top > 0 and math.isfinite(top) else 1.0
        image.setImage(values, levels=(-top, top))
        image.setRect(QtCore.QRectF(seconds[0] - step / 2, 0, seconds[-1] - seconds[0] + step, len(values)))
        image.setZValue(-5)
        panel.plot.addItem(image)
        panel.items.append(image)
        background = colors().background
        for row in rows.lines:
            line = pg.InfiniteLine(pos=row, angle=0, pen=pg.mkPen(background, width=2))
            line.setZValue(5)
            panel.plot.addItem(line)
            panel.lines.append(line)
        axis.setTicks([list(rows.ticks)])
        panel.plot.setYRange(0, len(values), padding=0.0)

    # ------------------------------------------------------------------
    # The strips of the other events

    def _events_shown(self):
        if self.events is None:
            return None
        return only_recordings(self.events, self.only)

    def _compute_strips(self) -> None:
        """The rate of the events of each type around the events of the
        type of each panel, per event and per second, in bars over its
        axis."""
        self.strips = {}
        events = self._events_shown()
        if events is None or len(events) == 0 or self.checks is None:
            return
        ids = events.index.get_level_values("event_id")
        present = set(ids)
        for name, panel in self.panels.items():
            if name not in present:
                continue
            start, end = self.span_of(name)
            width = bin_width((start, end))
            n_bins = max(1, int(math.ceil((end - start) / width - 1e-9)))
            edges = start + width * np.arange(n_bins + 1)
            pairs = relative_onsets(events, (start, end), event_types=[name])
            types = list(pairs["other"].cat.categories)
            bins = np.minimum(((pairs["latency"].to_numpy() - start) / width).astype(np.int64), n_bins - 1)
            codes = pairs["other"].cat.codes.to_numpy(dtype=np.int64) * n_bins + bins
            counts = np.bincount(codes, minlength=len(types) * n_bins).reshape(len(types), n_bins)
            n_events = max(int((ids == name).sum()), 1)
            rates = counts / (n_events * width)
            self.strips[name] = (edges, {t: rates[k] for k, t in enumerate(types) if rates[k].any()})
            panel.span_counted = (start, end)

    def _draw_strips(self) -> None:
        palette = type_colors(self.checks.windows.types()) if self.checks is not None else {}
        for name, panel in self.panels.items():
            for item in panel.bars:
                panel.strip.removeItem(item)
            panel.bars = []
            strip = self.strips.get(name)
            if strip is None or not self.other_events.isChecked():
                continue
            edges, rates = strip
            stacks = np.sum(list(rates.values()), axis=0) if rates else np.zeros(len(edges) - 1)
            top = float(stacks.max()) if len(stacks) else 0.0
            if top <= 0:
                continue
            scale = _BARS / top
            stack = np.zeros(len(edges) - 1)
            for other, rate in rates.items():
                color = QtGui.QColor(palette.get(other, colors().trace))
                color.setAlpha(210)
                item = pg.BarGraphItem(
                    x0=edges[:-1], width=edges[1] - edges[0], y0=stack.copy(), height=rate * scale,
                    brush=color, pen=pg.mkPen(None),
                )
                item.setZValue(5)
                panel.strip.addItem(item)
                panel.bars.append(item)
                stack += rate * scale
        self._write_legend()

    def _draw_ticks(self) -> None:
        """The ticks of the basis of each type at the top of its strip."""
        for name, panel in self.panels.items():
            seconds = self.bases.get(name)
            if seconds is None or len(seconds) == 0:
                panel.ticks.setData([], [])
                continue
            x = np.repeat(seconds, 2)
            y = np.tile(np.array(_TICKS), len(seconds))
            panel.ticks.setData(x, y, connect="pairs")
            panel.ticks.setPen(pg.mkPen(colors().ink, width=1))

    def _rested(self) -> None:
        """The windows rest: the strips of the axes that changed, and the
        notes."""
        changed = [
            name for name, panel in self.panels.items()
            if getattr(panel, "span_counted", None) not in (None, panel.span)
        ]
        if changed:
            self._compute_strips()
            self._draw_strips()
        self.update_notes()

    # ------------------------------------------------------------------
    # The notes and the legend

    def update_notes(self) -> None:
        """Find which windows often hold events of another type, and how
        many."""
        self.later.stop()
        self.overlaps = []
        events = self._events_shown()
        names = self.rows()
        if events is not None and len(events) and names and self.checks is not None:
            # a window being typed that ends before it starts is left out
            windows = {
                name: w for name in names
                if (w := self.checks.windows.window_of(name))[1] > w[0]
            }
            table = window_overlaps(events, windows)
            for name in names:
                if name not in table.index.get_level_values("event_id"):
                    continue
                rows = table.xs(name, level="event_id").dropna(subset=["share"])
                rows = rows.sort_values("per_window", ascending=False, kind="stable")
                for other, row in rows.iterrows():
                    if row["share"] >= OVERLAP_NOTE:
                        self.overlaps.append((name, other, float(row["share"]), float(row["per_window"])))
        self._write_legend()

    def note_lines(self) -> list:
        """The notes, as text: ``"pel: 45% of its windows hold an event of
        REWmag"``, or, from ``PER_WINDOW_NOTE`` events of the other type
        per window, ``"CS: 14 press events per window"``."""
        lines = []
        for name, other, share, per_window in self.overlaps:
            if per_window >= PER_WINDOW_NOTE:
                lines.append(f"{name}: {per_window:.3g} {other} events per window")
            else:
                held = "another event" if other == name else "an event"
                lines.append(f"{name}: {share:.0%} of its windows hold {held} of {other}")
        return lines

    def _write_legend(self) -> None:
        c = colors()
        palette = type_colors(self.checks.windows.types()) if self.checks is not None else {}
        parts = []
        if self.mode == "means":
            if self.legend_entries:
                lines = [f"<b>{self.curves_title}</b>"] if self.curves_title else []
                for label, color, dashed in self.legend_entries:
                    # a dashed line and a solid one; escaped, so that the source reads in
                    # any code page
                    mark = "\u2505\u2505" if dashed else "\u2501\u2501"
                    lines.append(f"<span style='color:{color}'>{mark}</span> {label}")
                parts.append("<br>".join(lines))
        elif self.heat_note:
            parts.append(self.heat_note)
        if self.strips and self.other_events.isChecked():
            names = sorted({t for _, rates in self.strips.values() for t in rates})
            swatches = " ".join(
                f"<span style='color:{palette.get(t, c.trace)}'>■</span>&nbsp;{t}" for t in names
            )
            parts.append(
                "<b>Strips</b>: where the other events fall, per event of the panel's type and "
                f"per second, each strip on its own scale: {swatches}"
            )
        if any(len(t) for t in self.bases.values()):
            parts.append(
                "<b>Ticks</b> at the top of a strip: the peaks of the basis functions of the "
                "templates of the type, where its template has its detail."
            )
        notes = self.note_lines()
        if notes:
            parts.append(
                "<b>What the windows hold</b><br>"
                + "<br>".join(f"<span style='color:{c.warning}'>• {line}</span>" for line in notes)
            )
        elif self.events is not None and self.panels:
            parts.append(
                f"No window holds another event in {OVERLAP_NOTE:.0%} or more of the events of "
                "its type."
            )
        longest = self._longest()
        if longest:
            parts.append(longest)
        self.legend_text = "<br><br>".join(parts)
        self.legend.setText(self.legend_text)

    def _longest(self) -> str:
        """The longest window, in seconds and in offsets."""
        if self.checks is None or not self.rows():
            return ""
        windows = {name: self.checks.windows.window_of(name) for name in self.rows()}
        name, (a, b) = max(windows.items(), key=lambda item: item[1][1] - item[1][0])
        text = f"The longest window, {name}, is {_seconds(round(b - a, 6))} s"
        if self.fs:
            text += f": {round(b * self.fs) - round(a * self.fs)} offsets at {self.fs:g} Hz"
        return text + "."

    def refresh_colors(self) -> None:
        """Draw again in the colours of the mode of the app."""
        if self.checks is not None:
            self._build_panels()
