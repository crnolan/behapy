"""The trace view: long recordings on linked time axes, and their marks.

``TraceView`` draws curves of up to tens of millions of samples in rows
of plots that share one time axis. Each curve is drawn from a min/max
pyramid computed once (``PyramidCurve``): for the view on screen it
draws one (max, min) pair per bin of half a pixel to a pixel, made of
whole blocks of the coarsest level of the pyramid that are no wider
than a pixel and aligned to the data, so that the trace neither aliases
nor shimmers as it pans. A view of fewer samples than twice its pixels
draws every sample. Marks, the rejected intervals and the steps, are
drawn by one item per kind and plot (``SpansItem``, ``LinesItem``),
which stays cheap with hundreds of intervals.

Dragging pans the time axis and the wheel zooms it. Shift and a drag
select a stretch of time (``boxSelected``), a click names a time
(``clicked``) and a double click another (``doubleTapped``); what they
do is up to the window. A click gives the trace the keyboard focus, so
that shortcuts of the trace work, and ``set_selection`` outlines a
stretch, such as a selected interval.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from behapy.workbench.panels import MARK_STYLES

from .theme import colors, restyle

__all__ = ["LinesItem", "PyramidCurve", "SpansItem", "TraceView", "channel_color"]

LEFT = QtCore.Qt.MouseButton.LeftButton
SHIFT = QtCore.Qt.KeyboardModifier.ShiftModifier

# The colours of the channels: the colour-blind palette of the dashboard
_PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00", "#F0E442")
_CHANNEL_COLORS: dict[str, str] = {}

# The width of the value axis of every plot, so that plots one above the
# other line up whatever the labels of their ticks
AXIS_WIDTH = 70

_DASHES = {
    "solid": QtCore.Qt.PenStyle.SolidLine,
    "dashed": QtCore.Qt.PenStyle.DashLine,
    "dotted": QtCore.Qt.PenStyle.DotLine,
}


def channel_color(channel: str) -> str:
    """One colour for each channel name, the same in every plot."""
    if channel not in _CHANNEL_COLORS:
        n = len(_CHANNEL_COLORS)
        _CHANNEL_COLORS[channel] = _PALETTE[n] if n < len(_PALETTE) else ""
    # past the palette, black, or white in dark mode
    return _CHANNEL_COLORS[channel] or colors().ink


def _rgba(color: str, alpha: float) -> tuple:
    c = QtGui.QColor(color)
    return (c.red(), c.green(), c.blue(), int(round(255 * alpha)))


class PyramidCurve:
    """One curve drawn from a min/max pyramid of its samples.

    The levels have blocks of 8, 64, 512, ... samples; NaN samples are
    gaps, and a block is NaN only when all its samples are. ``update``
    draws the samples between two times for a view so many pixels wide.

    Args:
        time: The time of each sample in seconds, increasing.
        values: The value of each sample.
        pen: The pen of the curve.
        name: The name of the curve in a legend, or None.

    Attributes:
        time, values: The samples, as float64 arrays.
        item: The ``PlotCurveItem`` that draws it.
    """

    FACTOR = 8

    def __init__(self, time, values, pen, name: str | None = None) -> None:
        self.time = np.asarray(time, dtype=np.float64)
        self.values = np.asarray(values, dtype=np.float64)
        if self.time.shape != self.values.shape or self.time.ndim != 1:
            raise ValueError("time and values must be 1-d arrays of one length.")
        self.n = len(self.values)
        self.levels = []
        lo = hi = self.values
        block = 1
        while len(lo) >= 2 * self.FACTOR and (block == 1 or len(lo) > 4096):
            m = len(lo) // self.FACTOR * self.FACTOR
            lo = np.fmin.reduce(lo[:m].reshape(-1, self.FACTOR), axis=1)
            hi = np.fmax.reduce(hi[:m].reshape(-1, self.FACTOR), axis=1)
            block *= self.FACTOR
            self.levels.append((block, lo, hi))
        self.item = pg.PlotCurveItem(pen=pen, name=name, connect="finite", antialias=False)

    def bounds(self) -> tuple:
        """The first and last time, or (0, 0) without samples."""
        if self.n == 0:
            return (0.0, 0.0)
        return (float(self.time[0]), float(self.time[-1]))

    def value_range(self) -> tuple | None:
        """The smallest and largest value, or None when all are NaN."""
        finite = self.values[np.isfinite(self.values)]
        if len(finite) == 0:
            return None
        return (float(finite.min()), float(finite.max()))

    def envelope(self, x0: float, x1: float, pixels: int) -> tuple:
        """The points to draw for the view from ``x0`` to ``x1`` s,
        ``pixels`` wide."""
        pixels = max(1, int(pixels))
        i0 = max(0, int(np.searchsorted(self.time, x0, "left")) - 1)
        i1 = min(self.n, int(np.searchsorted(self.time, x1, "right")) + 1)
        count = i1 - i0
        if count <= 0:
            return np.zeros(0), np.zeros(0)
        if count <= 2 * pixels:
            return self.time[i0:i1], self.values[i0:i1]
        per_pixel = count / pixels
        block, lo, hi = 1, self.values, self.values
        for b, l, h in self.levels:
            if b > per_pixel:
                break
            block, lo, hi = b, l, h
        k = max(1, int(per_pixel // block))  # blocks per bin
        size = k * block
        b0 = i0 // size * k
        b1 = min(len(lo) // k * k, -(-i1 // size) * k)
        nb = max(0, (b1 - b0) // k)
        b1 = b0 + nb * k
        centres = np.minimum((b0 + k * np.arange(nb)) * block + size // 2, self.n - 1)
        x = np.repeat(self.time[centres], 2)
        y = np.empty(2 * nb)
        y[0::2] = np.fmax.reduce(hi[b0:b1].reshape(nb, k), axis=1)
        y[1::2] = np.fmin.reduce(lo[b0:b1].reshape(nb, k), axis=1)
        # the samples after the last whole bin, as one more bin
        tail = b1 * block
        if tail < i1:
            rest = self.values[tail:i1]
            x = np.append(x, [self.time[(tail + i1 - 1) // 2]] * 2)
            y = np.append(y, [np.fmax.reduce(rest), np.fmin.reduce(rest)])
        return x, y

    def update(self, x0: float, x1: float, pixels: int) -> None:
        """Draw the samples between ``x0`` and ``x1`` s for ``pixels``."""
        x, y = self.envelope(x0, x1, pixels)
        self.item.setData(x, y, connect="finite")


class SpansItem(pg.GraphicsObject):
    """Bands across the whole height of a plot, one per ``(start, end)``.

    Args:
        color: A colour name.
        alpha: The opacity of the bands.
    """

    def __init__(self, color: str, alpha: float) -> None:
        super().__init__()
        self.spans = np.zeros((0, 2))
        self.brush = pg.mkBrush(_rgba(color, alpha))
        self.pen = pg.mkPen(_rgba(color, min(1.0, alpha + 0.2)))

    def set_spans(self, spans) -> None:
        """Draw these bands, ``(start, end)`` in s; overlapping is fine."""
        self.prepareGeometryChange()
        spans = np.asarray(list(spans), dtype=float).reshape(-1, 2)
        spans.sort(axis=1)
        self.spans = spans[np.argsort(spans[:, 0], kind="stable")]
        self.update()

    def viewRangeChanged(self):
        self.prepareGeometryChange()

    def boundingRect(self):
        view = self.viewRect()
        if view is None or len(self.spans) == 0:
            return QtCore.QRectF()
        view = view.normalized()
        a, b = self.spans[:, 0].min(), self.spans[:, 1].max()
        return QtCore.QRectF(a, view.top(), b - a, view.height())

    def paint(self, p, *args):
        view = self.viewRect()
        if view is None or len(self.spans) == 0:
            return
        view = view.normalized()
        p.setBrush(self.brush)
        p.setPen(self.pen)
        ends = np.maximum.accumulate(self.spans[:, 1])
        i0 = int(np.searchsorted(ends, view.left()))
        i1 = int(np.searchsorted(self.spans[:, 0], view.right(), "right"))
        for a, b in self.spans[i0:i1]:
            p.drawRect(QtCore.QRectF(a, view.top(), b - a, view.height()))


class LinesItem(pg.GraphicsObject):
    """Vertical lines across the whole height of a plot, one per time.

    Args:
        color: A colour name.
        dash: ``"solid"``, ``"dashed"`` or ``"dotted"``.
    """

    def __init__(self, color: str, dash: str = "solid") -> None:
        super().__init__()
        self.times = np.zeros(0)
        self.pen = pg.mkPen(color, width=1.5, style=_DASHES[dash])

    def set_times(self, times) -> None:
        """Draw these lines, at times in s."""
        self.prepareGeometryChange()
        self.times = np.sort(np.asarray(list(times), dtype=float))
        self.update()

    def viewRangeChanged(self):
        self.prepareGeometryChange()

    def boundingRect(self):
        view = self.viewRect()
        if view is None or len(self.times) == 0:
            return QtCore.QRectF()
        view = view.normalized()
        a, b = self.times[0], self.times[-1]
        # a line has no width: the rectangle is widened by a pixel's worth
        pad = max(view.width() * 1e-3, 1e-9)
        return QtCore.QRectF(a - pad, view.top(), b - a + 2 * pad, view.height())

    def paint(self, p, *args):
        view = self.viewRect()
        if view is None or len(self.times) == 0:
            return
        view = view.normalized()
        p.setPen(self.pen)
        i0 = int(np.searchsorted(self.times, view.left()))
        i1 = int(np.searchsorted(self.times, view.right(), "right"))
        for t in self.times[i0:i1]:
            p.drawLine(QtCore.QPointF(t, view.top()), QtCore.QPointF(t, view.bottom()))


def mark_item(group: str):
    """The item that draws a kind of mark of ``MARK_STYLES``, in its style."""
    style = MARK_STYLES[group]
    if style["line"]:
        return LinesItem(style["color"], style["dash"])
    return SpansItem(style["color"], style["alpha"])


class _ViewBox(pg.ViewBox):
    """Pans and zooms the time axis; Shift and a drag select, a click and
    a double click name a time."""

    def __init__(self, owner: "TraceView") -> None:
        super().__init__(enableMenu=False)
        self.owner = owner
        self.setMouseEnabled(x=True, y=False)

    def mouseDragEvent(self, ev, axis=None):
        if self.owner.gestures and ev.button() == LEFT and ev.modifiers() & SHIFT:
            ev.accept()
            x0 = self.mapSceneToView(ev.buttonDownScenePos()).x()
            x1 = self.mapSceneToView(ev.scenePos()).x()
            if ev.isFinish():
                self.owner._show_band(None)
                self.owner.boxSelected.emit(*sorted((x0, x1)))
            else:
                self.owner._show_band((x0, x1))
            return
        super().mouseDragEvent(ev, axis)

    def mouseClickEvent(self, ev):
        if self.owner.gestures and ev.button() == LEFT:
            ev.accept()
            time = self.mapSceneToView(ev.scenePos()).x()
            if ev.double():
                self.owner.doubleTapped.emit(time)
            else:
                self.owner.layout_widget.setFocus(QtCore.Qt.FocusReason.MouseFocusReason)
                self.owner.clicked.emit(time)
            return
        super().mouseClickEvent(ev)


class TraceView(QtWidgets.QWidget):
    """Rows of plots on one time axis, with curves and marks.

    Args:
        parent: The parent widget.
        gestures: Whether Shift and a drag, a click and a double click
            emit ``boxSelected``, ``clicked`` and ``doubleTapped``.

    Signals:
        boxSelected(start, end): A stretch of time was selected, in s,
            ``start <= end``.
        clicked(time): A click at a time, in s. A double click sends one
            first, for its first click.
        doubleTapped(time): A double click at a time, in s.
    """

    boxSelected = QtCore.Signal(float, float)
    clicked = QtCore.Signal(float)
    doubleTapped = QtCore.Signal(float)

    def __init__(self, parent=None, *, gestures: bool = True) -> None:
        super().__init__(parent)
        self.gestures = gestures
        self.layout_widget = pg.GraphicsLayoutWidget()
        self.layout_widget.setBackground(colors().background)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.layout_widget)
        self.plots: list[pg.PlotItem] = []
        self.curves: dict = {}
        self._row_curves: list[list[PyramidCurve]] = []
        self._marks: dict = {}
        self._bands: list[SpansItem] = []
        self._selection_items: list[SpansItem] = []
        self._selection = None
        self._fit_y = True

    # -- building

    def clear(self) -> None:
        """Remove every plot."""
        self.layout_widget.clear()
        self.plots, self.curves, self._row_curves = [], {}, []
        self._marks, self._bands = {}, []
        self._selection_items, self._selection = [], None

    def add_plot(self, label: str = "", legend: bool = False) -> int:
        """Add a plot under the others, on their time axis.

        Returns:
            Its row.
        """
        row = len(self.plots)
        plot = self.layout_widget.addPlot(row=row, col=0, viewBox=_ViewBox(self))
        plot.hideButtons()
        plot.setMenuEnabled(False)
        plot.setLabel("left", label)
        plot.getAxis("left").setWidth(AXIS_WIDTH)
        plot.showGrid(x=True, y=True, alpha=0.15)
        if legend:
            plot.addLegend(offset=(5, 5), labelTextSize="8pt", brush=colors().legend)
        if self.plots:
            plot.setXLink(self.plots[0])
            # the time axis is labelled under the last plot only
            self.plots[-1].getAxis("bottom").setStyle(showValues=False)
            self.plots[-1].getAxis("bottom").showLabel(False)
        plot.setLabel("bottom", "Time (s)")
        vb = plot.getViewBox()
        vb.setAutoVisible(y=True)
        vb.enableAutoRange(axis=pg.ViewBox.YAxis, enable=self._fit_y)
        vb.sigXRangeChanged.connect(self._range_changed)
        restyle(self.layout_widget)
        vb.sigResized.connect(lambda vb: self._range_changed(vb, vb.viewRange()[0]))
        band = SpansItem("gray", 0.25)
        band.setZValue(-5)
        plot.addItem(band, ignoreBounds=True)
        self._bands.append(band)
        selection = SpansItem(colors().ink, 0.08)
        selection.pen = pg.mkPen(colors().ink, width=2)
        selection.setZValue(-9)
        selection.set_spans([] if self._selection is None else [self._selection])
        plot.addItem(selection, ignoreBounds=True)
        self._selection_items.append(selection)
        self.plots.append(plot)
        self._row_curves.append([])
        return row

    def add_curve(self, row: int, key, time, values, color: str, *, dashed: bool = False,
                  name: str | None = None, width: float = 1.0) -> PyramidCurve:
        """Add a curve to the plot of ``row``; ``key`` names it in ``curves``."""
        pen = pg.mkPen(color, width=width, style=_DASHES["dashed" if dashed else "solid"])
        curve = PyramidCurve(time, values, pen, name)
        self.plots[row].addItem(curve.item)
        self.curves[key] = curve
        self._row_curves[row].append(curve)
        vb = self.plots[row].getViewBox()
        if vb.width() > 0:
            x0, x1 = vb.viewRange()[0]
            curve.update(x0, x1, vb.width())
        return curve

    def set_marks(self, group: str, data, rows=None) -> None:
        """Draw one kind of mark of ``MARK_STYLES`` on the plots of
        ``rows`` (None: every plot): ``(start, end)`` pairs for a band,
        times for a line. It replaces what that kind drew before on
        those plots."""
        rows = range(len(self.plots)) if rows is None else rows
        data = list(data)
        for row in rows:
            item = self._marks.get((group, row))
            if item is None:
                item = mark_item(group)
                item.setZValue(-10)
                self.plots[row].addItem(item, ignoreBounds=True)
                self._marks[(group, row)] = item
            if isinstance(item, LinesItem):
                item.set_times(data)
            else:
                item.set_spans(data)

    def set_selection(self, span) -> None:
        """Outline ``(start, end)`` in s on every plot, or nothing (None)."""
        self._selection = None if span is None else (float(span[0]), float(span[1]))
        for item in self._selection_items:
            item.set_spans([] if self._selection is None else [self._selection])

    def selection(self):
        """The stretch that ``set_selection`` outlines, or None."""
        return self._selection

    def marks(self, group: str, row: int = 0):
        """What one kind of mark draws on the plot of ``row``: an array of
        ``(start, end)`` or of times; empty when it draws nothing."""
        item = self._marks.get((group, row))
        if item is None:
            return np.zeros(0)
        return item.times if isinstance(item, LinesItem) else item.spans

    # -- the view

    def bounds(self) -> tuple | None:
        """The first and last time of all curves, or None without curves."""
        ends = [c.bounds() for c in self.curves.values() if c.n]
        if not ends:
            return None
        return (min(a for a, _ in ends), max(b for _, b in ends))

    def show_all(self) -> None:
        """Show every sample."""
        bounds = self.bounds()
        if bounds is not None and self.plots:
            a, b = bounds
            self.plots[0].setXRange(a, b if b > a else a + 1.0, padding=0)

    def set_x_range(self, start: float, end: float) -> None:
        if self.plots:
            self.plots[0].setXRange(start, end, padding=0)

    def x_range(self) -> tuple | None:
        if not self.plots:
            return None
        return tuple(self.plots[0].getViewBox().viewRange()[0])

    def set_fit_y(self, fit: bool) -> None:
        """Whether each plot fits its value axis to the curves in view."""
        self._fit_y = bool(fit)
        for plot in self.plots:
            plot.getViewBox().enableAutoRange(axis=pg.ViewBox.YAxis, enable=self._fit_y)

    def link_x(self, other: "TraceView") -> None:
        """Pan and zoom the time axis of ``other`` with this one."""
        if self.plots and other.plots:
            other.plots[0].setXLink(self.plots[0])

    def _range_changed(self, vb, rng) -> None:
        if vb not in [p.getViewBox() for p in self.plots]:
            return
        row = [p.getViewBox() for p in self.plots].index(vb)
        pixels = max(1, int(vb.width()))
        for curve in self._row_curves[row]:
            curve.update(rng[0], rng[1], pixels)

    def _show_band(self, span) -> None:
        for band in self._bands:
            band.set_spans([] if span is None else [span])
