"""The session raster: every recording as a row of its events in time.

A row holds a lane for each type of the events files whose events are
short, with the types made from it in its lane in their own colours; the
types whose events are long (a CS of a minute) are bands behind the
lanes. The rejected data is hatched, the time that the recipe leaves out
is shaded, the events that are gone after the steps shown are grey, and
a recording left out is greyed out as a whole.

It stays quick with hundreds of recordings and a hundred thousand
events: each type is one item that draws, for the rows on screen, one
tick per pixel column and lane (``TicksItem``), and the bands of a kind
are one item too (``RectsItem``); both draw in pixels, so the hatching
and the line widths do not scale with the zoom.

The wheel zooms the time axis, and with Shift scrolls the rows; a drag
pans, or, as ``mode`` says, picks the events in a box (``"pick"``) or
marks a stretch of time (``"stretch"``), when Shift pans. A click
chooses a row, Alt and a click picks the event nearest to it, and a
double click shows everything.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt.internals import PrimitiveArray
from PySide6 import QtCore, QtGui, QtWidgets

from .theme import colors, restyle

__all__ = ["EventRaster", "RectsItem", "TicksItem", "time_text"]

LEFT = QtCore.Qt.MouseButton.LeftButton
SHIFT = QtCore.Qt.KeyboardModifier.ShiftModifier
ALT = QtCore.Qt.KeyboardModifier.AltModifier
# the spacings of the ticks of the time axis, in seconds
_SPACINGS = (0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200)


def time_text(seconds: float, precise: bool = False) -> str:
    """Seconds as "m:ss", or "h:mm:ss"; with tenths when ``precise``."""
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    if precise:
        whole = int(seconds)
        tenths = int(round((seconds - whole) * 10))
        if tenths == 10:
            whole, tenths = whole + 1, 0
    else:
        whole, tenths = int(round(seconds)), None
    h, rest = divmod(whole, 3600)
    m, s = divmod(rest, 60)
    text = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
    return sign + text + (f".{tenths}" if tenths is not None else "")


class _TimeAxis(pg.AxisItem):
    """Seconds, labelled as minutes and seconds at round spacings."""

    def tickSpacing(self, minVal, maxVal, size):
        span = max(maxVal - minVal, 1e-9)
        pixels = max(size, 1.0)
        # about one tick per 90 pixels
        wanted = span * 90 / pixels
        major = next((s for s in _SPACINGS if s >= wanted), _SPACINGS[-1])
        minor = next((s for s in reversed(_SPACINGS) if s <= major / 4), major / 5)
        return [(major, 0), (minor, 0)]

    def tickStrings(self, values, scale, spacing):
        return [time_text(v, precise=spacing < 1) for v in values]


def _device(p: QtGui.QPainter):
    """The scale and offset of the painter's transform, in x and y."""
    t = p.transform()
    return t.m11(), t.dx(), t.m22(), t.dy()


class TicksItem(pg.GraphicsObject):
    """Vertical ticks, each from ``top`` to ``bottom`` at ``x``: one item
    for all the events of a type.

    Each paint draws the ticks of the rows on screen, at most one per
    pixel column and lane, so that a view of a hundred thousand events
    costs what one of a few thousand does.

    Args:
        color: The colour of the ticks.
        width: Their width in pixels.
    """

    def __init__(self, color, width: float = 1.0) -> None:
        super().__init__()
        self.pen = pg.mkPen(color, width=width)
        self.pen.setCapStyle(QtCore.Qt.PenCapStyle.FlatCap)
        self.x = self.top = self.bottom = np.zeros(0)
        self.lane = np.zeros(0, dtype=np.int64)
        self._lines = PrimitiveArray(QtCore.QLineF, 4)
        self._rect = QtCore.QRectF()

    def set_color(self, color, width: float | None = None) -> None:
        self.pen = pg.mkPen(color, width=self.pen.widthF() if width is None else width)
        self.pen.setCapStyle(QtCore.Qt.PenCapStyle.FlatCap)
        self.update()

    def set_ticks(self, x, top, bottom) -> None:
        """Draw these ticks; ``x`` in seconds, ``top`` and ``bottom`` in
        rows."""
        self.prepareGeometryChange()
        x = np.asarray(x, dtype=float)
        order = np.argsort(x, kind="stable")
        self.x = x[order]
        self.top = np.asarray(top, dtype=float)[order]
        self.bottom = np.asarray(bottom, dtype=float)[order]
        # the lane of each tick: its own number for each top
        self.lane = np.unique(self.top, return_inverse=True)[1].astype(np.int64) if len(x) else self.lane[:0]
        if len(x):
            self._rect = QtCore.QRectF(
                self.x[0], self.top.min(), max(self.x[-1] - self.x[0], 1e-9),
                max(self.bottom.max() - self.top.min(), 1e-9),
            )
        else:
            self._rect = QtCore.QRectF()
        self.update()

    def boundingRect(self):
        if not len(self.x):
            return QtCore.QRectF()
        # a tick has no width: the rectangle is widened by a pixel or so
        pad = self.pixelWidth() * 2 if self.getViewBox() is not None else 0.0
        return self._rect.adjusted(-pad, 0, pad, 0)

    def visible(self, view: QtCore.QRectF) -> np.ndarray:
        """The positions of the ticks inside ``view``."""
        i0 = int(np.searchsorted(self.x, view.left()))
        i1 = int(np.searchsorted(self.x, view.right(), "right"))
        rows = slice(i0, i1)
        inside = (self.bottom[rows] >= view.top()) & (self.top[rows] <= view.bottom())
        return np.flatnonzero(inside) + i0

    def paint(self, p, *args):
        view = self.viewRect()
        if view is None or not len(self.x):
            return
        view = view.normalized()
        at = self.visible(view)
        if not len(at):
            return
        sx, dx, sy, dy = _device(p)
        px = np.round(self.x[at] * sx + dx)
        # one tick per pixel column and lane
        columns = (px - px.min()).astype(np.int64)
        keys = self.lane[at] * (int(columns.max()) + 2) + columns
        _, first = np.unique(keys, return_index=True)
        at, px = at[first], px[first]
        self._lines.resize(len(at))
        lines = self._lines.ndarray()
        lines[:, 0] = px
        lines[:, 1] = self.top[at] * sy + dy
        lines[:, 2] = px
        lines[:, 3] = self.bottom[at] * sy + dy
        # drawn in pixels; the scene sets the pen of the next item itself
        transform = p.transform()
        p.resetTransform()
        p.setPen(self.pen)
        p.drawLines(*self._lines.drawargs())
        p.setTransform(transform)


class RectsItem(pg.GraphicsObject):
    """Rectangles from ``x0`` to ``x1`` and ``top`` to ``bottom``: the
    long events of a type, the rejected data or the time left out.

    Args:
        brush: Their fill.
        pen: Their outline, or None.
    """

    def __init__(self, brush: QtGui.QBrush, pen=None) -> None:
        super().__init__()
        self.brush = brush
        self.pen = pg.mkPen(None) if pen is None else pen
        self.x0 = self.x1 = self.top = self.bottom = np.zeros(0)
        self._rects = PrimitiveArray(QtCore.QRectF, 4)
        self._rect = QtCore.QRectF()

    def set_style(self, brush: QtGui.QBrush, pen=None) -> None:
        self.brush = brush
        self.pen = pg.mkPen(None) if pen is None else pen
        self.update()

    def set_rects(self, x0, x1, top, bottom) -> None:
        self.prepareGeometryChange()
        x0 = np.asarray(x0, dtype=float)
        order = np.argsort(x0, kind="stable")
        self.x0 = x0[order]
        self.x1 = np.asarray(x1, dtype=float)[order]
        self.top = np.asarray(top, dtype=float)[order]
        self.bottom = np.asarray(bottom, dtype=float)[order]
        if len(self.x0):
            right = self.x1[np.isfinite(self.x1)]
            right = right.max() if len(right) else self.x0.max()
            self._rect = QtCore.QRectF(
                self.x0.min(), self.top.min(), max(right - self.x0.min(), 1e-9),
                max(self.bottom.max() - self.top.min(), 1e-9),
            )
        else:
            self._rect = QtCore.QRectF()
        self.update()

    def boundingRect(self):
        if not len(self.x0):
            return QtCore.QRectF()
        view = self.viewRect()
        if view is not None and np.isinf(self.x1).any():
            # a rectangle to the end of time reaches the right of the view
            return self._rect.united(QtCore.QRectF(self._rect.left(), self._rect.top(),
                                                   max(view.normalized().right() - self._rect.left(), 1e-9),
                                                   self._rect.height()))
        return self._rect

    def paint(self, p, *args):
        view = self.viewRect()
        if view is None or not len(self.x0):
            return
        view = view.normalized()
        inside = (
            (self.x0 <= view.right()) & (self.x1 >= view.left())
            & (self.bottom >= view.top()) & (self.top <= view.bottom())
        )
        at = np.flatnonzero(inside)
        if not len(at):
            return
        sx, dx, sy, dy = _device(p)
        left = np.maximum(self.x0[at], view.left() - 1) * sx + dx
        right = np.minimum(self.x1[at], view.right() + 1) * sx + dx
        top = self.top[at] * sy + dy
        bottom = self.bottom[at] * sy + dy
        self._rects.resize(len(at))
        rects = self._rects.ndarray()
        rects[:, 0] = np.minimum(left, right)
        rects[:, 1] = np.minimum(top, bottom)
        # a band of less than a pixel is drawn a pixel wide
        rects[:, 2] = np.maximum(np.abs(right - left), 1.0)
        rects[:, 3] = np.abs(bottom - top)
        transform = p.transform()
        p.resetTransform()
        p.setPen(self.pen)
        p.setBrush(self.brush)
        p.drawRects(*self._rects.drawargs())
        p.setTransform(transform)


class _RasterBox(pg.ViewBox):
    def __init__(self, owner: "EventRaster") -> None:
        super().__init__(enableMenu=False, invertY=True)
        self.owner = owner
        self.setMouseEnabled(x=True, y=True)

    def wheelEvent(self, ev, axis=None):
        ev.accept()
        steps = ev.delta() / 120
        if ev.modifiers() & SHIFT:
            # three rows a notch
            self.translateBy(y=-3 * steps)
            return
        scale = 0.85 ** steps
        center = self.mapSceneToView(ev.scenePos())
        self.scaleBy(x=scale, center=center)

    def mouseDragEvent(self, ev, axis=None):
        mode = self.owner.mode
        if ev.button() == LEFT and mode in ("pick", "stretch") and not ev.modifiers() & SHIFT:
            ev.accept()
            a = self.mapSceneToView(ev.buttonDownScenePos())
            b = self.mapSceneToView(ev.scenePos())
            if ev.isFinish():
                self.owner._show_band(None)
                self.owner._selected(a, b)
            else:
                self.owner._show_band((a, b))
            return
        super().mouseDragEvent(ev, axis)

    def mouseClickEvent(self, ev):
        if ev.button() == LEFT:
            ev.accept()
            pos = self.mapSceneToView(ev.scenePos())
            if ev.double():
                self.owner.show_all()
            elif ev.modifiers() & ALT:
                self.owner._alt_clicked(pos)
            else:
                self.owner._clicked(pos)
            return
        super().mouseClickEvent(ev)


def _rgba(color, alpha: float) -> QtGui.QColor:
    c = QtGui.QColor(color)
    c.setAlphaF(alpha)
    return c


class EventRaster(QtWidgets.QWidget):
    """The events of every recording, a row each.

    Signals:
        rowClicked(object, float): A row was clicked: its recording (the
            tuple of its names) and the time.
        eventPicked(object, float, float): Alt and a click: the
            recording, the time, and where in the row (0 at the top to 1).
        boxSelected(object, float, float, float, float): A box was
            dragged in ``"pick"`` or ``"stretch"`` mode: the recordings of
            the rows it covers, its start and end in seconds, and its top
            and bottom in rows.
    """

    rowClicked = QtCore.Signal(object, float)
    eventPicked = QtCore.Signal(object, float, float)
    boxSelected = QtCore.Signal(object, float, float, float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.mode = "pan"
        self.keys: list = []
        self.y0 = np.zeros(0)
        self.end = 0.0
        self.layers = None
        self.box = _RasterBox(self)
        self.widget = pg.GraphicsLayoutWidget()
        self.plot = self.widget.addPlot(viewBox=self.box, axisItems={"bottom": _TimeAxis("bottom")})
        self.plot.hideButtons()
        self.plot.setMenuEnabled(False)
        self.plot.getAxis("left").setStyle(tickLength=0)
        self.plot.getAxis("left").setWidth(64)
        self.plot.setLabel("bottom", "time in the session (min:s)")
        self.plot.showGrid(x=True, y=False, alpha=0.12)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.widget)
        # the items, made once and filled again
        self.items: dict = {}
        self.current_item = RectsItem(QtGui.QBrush(_rgba("#3a7bd5", 0.13)))
        self.current_item.setZValue(-30)
        self.plot.addItem(self.current_item)
        self.band = QtWidgets.QGraphicsRectItem()
        self.band.setZValue(30)
        self.band.setVisible(False)
        self.plot.addItem(self.band, ignoreBounds=True)
        self.marked_item = RectsItem(QtGui.QBrush(QtCore.Qt.BrushStyle.NoBrush))
        self.marked_item.setZValue(25)
        self.plot.addItem(self.marked_item)
        self.current = None
        self.refresh_colors()

    # ------------------------------------------------------------------

    def refresh_colors(self) -> None:
        restyle(self.widget)
        ink = colors().ink
        self.band.setPen(pg.mkPen(ink, width=1, style=QtCore.Qt.PenStyle.DashLine))
        self.band.setBrush(QtGui.QBrush(_rgba("#3a7bd5", 0.10)))
        self.marked_item.set_style(
            QtGui.QBrush(QtCore.Qt.BrushStyle.NoBrush),
            pg.mkPen(ink, width=1.2, style=QtCore.Qt.PenStyle.DashLine),
        )

    def _item(self, key: str, make):
        item = self.items.get(key)
        if item is None:
            item = make()
            self.items[key] = item
            self.plot.addItem(item)
        item.setVisible(True)
        return item

    def set_rows(self, keys, y0, labels, groups=()) -> None:
        """The rows: the recordings, the top of each and their labels;
        ``groups`` are the rows that start a group, labelled first when
        the labels do not all fit."""
        self.keys = [tuple(k) for k in keys]
        self.y0 = np.asarray(y0, dtype=float)
        first = set(groups)
        major = [(y + 0.5, text) for i, (y, text) in enumerate(zip(self.y0, labels)) if i in first]
        minor = [(y + 0.5, text) for i, (y, text) in enumerate(zip(self.y0, labels)) if i not in first]
        self.plot.getAxis("left").setTicks([major, minor])
        self._limits()

    def _limits(self) -> None:
        bottom = (self.y0.max() + 1.2) if len(self.y0) else 1.0
        end = max(self.end, 1.0)
        self.box.setLimits(xMin=-0.02 * end, xMax=end * 1.02, yMin=-0.3, yMax=bottom,
                           minXRange=0.5, minYRange=0.8)

    def set_layers(self, layers, colors_of: dict, shown=None) -> None:
        """Draw the layers of ``raster_layers``: the types in
        ``colors_of`` (a type to its colour), those of ``shown`` only when
        given."""
        self.layers = layers
        self.end = max(layers.end, 1.0)
        self._limits()
        used = set()
        grey = colors().foreground
        ink_grey = QtGui.QColor(*grey)

        def rects(key, data, brush, pen=None, z=-10.0):
            item = self._item(key, lambda: RectsItem(brush, pen))
            item.set_style(brush, pen)
            item.set_rects(*data[:4])
            item.setZValue(z)
            used.add(key)

        def ticks(key, data, color, width, z=0.0):
            item = self._item(key, lambda: TicksItem(color, width))
            item.set_color(color, width)
            item.set_ticks(*data[:3])
            item.setZValue(z)
            used.add(key)

        # the rows left out, the time left out and the rejected data
        if len(layers.left_out):
            rows = layers.left_out
            rects("left out", (np.zeros(len(rows)), np.full(len(rows), np.inf), layers.y0[rows],
                               layers.y0[rows] + 1.0), QtGui.QBrush(_rgba(ink_grey, 0.18)), z=-25)
        if len(layers.cut[0]):
            rects("cut", layers.cut, QtGui.QBrush(_rgba(ink_grey, 0.22)), z=-24)
        if len(layers.rejected[0]):
            hatch = QtGui.QBrush(_rgba(colors().ink, 0.55), QtCore.Qt.BrushStyle.BDiagPattern)
            rects("rejected", layers.rejected, hatch, pg.mkPen(_rgba(colors().ink, 0.5), width=1), z=5)
        if len(layers.grey_spans[0]):
            rects("grey spans", layers.grey_spans, QtGui.QBrush(_rgba(ink_grey, 0.25)), z=-21)
        if len(layers.grey_ticks[0]):
            ticks("grey ticks", layers.grey_ticks, _rgba(ink_grey, 0.8), 1.0, z=-2)
        for name, data in layers.spans.items():
            if shown is not None and name not in shown:
                continue
            color = colors_of.get(name, colors().ink)
            rects(f"span {name}", data, QtGui.QBrush(_rgba(color, 0.32)), z=-20)
        # the types with fewer events on top of those with more
        order = sorted(layers.ticks, key=lambda n: -len(layers.ticks[n][0]))
        for z, name in enumerate(order):
            if shown is not None and name not in shown:
                continue
            ticks(f"ticks {name}", layers.ticks[name], colors_of.get(name, colors().ink), 1.3, z=float(z))
        for key, item in self.items.items():
            if key not in used:
                item.setVisible(False)
        self._draw_current()

    def clear(self) -> None:
        """Draw nothing."""
        self.layers = None
        for item in self.items.values():
            item.setVisible(False)
        self.set_marked([])
        self.set_rows([], [], [])

    def set_current(self, key) -> None:
        """Mark the row of a recording, or none."""
        self.current = None if key is None else tuple(key)
        self._draw_current()

    def _draw_current(self) -> None:
        if self.current is None or self.current not in self.keys:
            self.current_item.set_rects([], [], [], [])
            return
        y = self.y0[self.keys.index(self.current)]
        self.current_item.set_rects([0.0], [np.inf], [y - 0.02], [y + 1.02])

    def set_marked(self, boxes) -> None:
        """Outline boxes: ``(start, end, top, bottom)`` in seconds and rows,
        such as the events picked."""
        boxes = list(boxes)
        if not boxes:
            self.marked_item.set_rects([], [], [], [])
            return
        a, b, t, u = (np.array(v, dtype=float) for v in zip(*boxes))
        self.marked_item.set_rects(a, b, t, u)

    # ------------------------------------------------------------------

    def row_at(self, y: float) -> int:
        """The row at ``y``, or -1."""
        if not len(self.y0):
            return -1
        i = int(np.searchsorted(self.y0, y, "right")) - 1
        return i if 0 <= i < len(self.y0) and y <= self.y0[i] + 1.0 else -1

    def show_all(self) -> None:
        if not len(self.y0):
            return
        self.box.setXRange(0, self.end, padding=0.01)
        self.box.setYRange(-0.2, self.y0.max() + 1.1, padding=0)

    def show_rows(self, first: int, last: int) -> None:
        """Show the rows ``first`` to ``last``, whole sessions."""
        if not len(self.y0):
            return
        first, last = max(first, 0), min(last, len(self.y0) - 1)
        self.box.setXRange(0, self.end, padding=0.01)
        self.box.setYRange(self.y0[first] - 0.2, self.y0[last] + 1.1, padding=0)

    def x_range(self) -> tuple:
        (a, b), _ = self.box.viewRange()
        return a, b

    def set_x_range(self, start: float, end: float) -> None:
        self.box.setXRange(start, end, padding=0)

    def _show_band(self, corners) -> None:
        if corners is None:
            self.band.setVisible(False)
            return
        a, b = corners
        if self.mode == "stretch":
            row = self.row_at(a.y())
            top, bottom = (self.y0[row], self.y0[row] + 1.0) if row >= 0 else (a.y(), b.y())
        else:
            top, bottom = sorted((a.y(), b.y()))
        x0, x1 = sorted((a.x(), b.x()))
        self.band.setRect(QtCore.QRectF(x0, top, x1 - x0, bottom - top))
        self.band.setVisible(True)

    def _selected(self, a, b) -> None:
        x0, x1 = sorted((a.x(), b.x()))
        if self.mode == "stretch":
            row = self.row_at(a.y())
            if row < 0:
                return
            top, bottom = self.y0[row], self.y0[row] + 1.0
        else:
            top, bottom = sorted((a.y(), b.y()))
        rows = [i for i, y in enumerate(self.y0) if y + 1.0 >= top and y <= bottom]
        self.boxSelected.emit([self.keys[i] for i in rows], x0, x1, top, bottom)

    def _clicked(self, pos) -> None:
        row = self.row_at(pos.y())
        if row >= 0:
            self.rowClicked.emit(self.keys[row], pos.x())

    def _alt_clicked(self, pos) -> None:
        row = self.row_at(pos.y())
        if row >= 0:
            self.eventPicked.emit(self.keys[row], pos.x(), pos.y() - self.y0[row])
