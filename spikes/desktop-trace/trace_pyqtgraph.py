"""Desktop trace trial with pyqtgraph (phase D0 of the desktop UI plan).

Three channels of 10 million samples in a bare Qt (PySide6) window.
Drag to pan, wheel to zoom (time axis only), Shift + drag to select a
time range (it becomes a rejected interval, overlaps merged), double
click on an interval to remove it. The status bar shows the frame cost
and memory.

    python trace_pyqtgraph.py              # stock pyqtgraph: peak downsampling + clip to view
    python trace_pyqtgraph.py --pyramid    # a precomputed min/max pyramid, drawn in bins of a pixel
    python trace_pyqtgraph.py --pyramid --no-rebin   # the pyramid block by block (aliases)
    python trace_pyqtgraph.py --bench --out results/pyqtgraph.json
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

import pyqtgraph as pg

import common as C

LEFT = QtCore.Qt.MouseButton.LeftButton
SHIFT = QtCore.Qt.KeyboardModifier.ShiftModifier


class TraceViewBox(pg.ViewBox):
    """Pan and zoom on the time axis; Shift + drag selects; double click removes."""

    def __init__(self, owner: "TraceWindow") -> None:
        super().__init__(enableMenu=False)
        self.owner = owner
        self.setMouseEnabled(x=True, y=False)

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() == LEFT and ev.modifiers() & SHIFT:
            ev.accept()
            x0 = self.mapSceneToView(ev.buttonDownScenePos()).x()
            x1 = self.mapSceneToView(ev.scenePos()).x()
            if ev.isFinish():
                self.owner.hide_band()
                self.owner.on_box_select(x0, x1)
            else:
                self.owner.show_band(x0, x1)
            return
        super().mouseDragEvent(ev, axis)

    def mouseClickEvent(self, ev):
        if ev.button() == LEFT and ev.double():
            ev.accept()
            self.owner.on_double_tap(self.mapSceneToView(ev.scenePos()).x())
            return
        super().mouseClickEvent(ev)


class PyramidCurve:
    """One channel drawn from a precomputed min/max pyramid.

    The levels have blocks of 8, 64, 512, ... samples. With ``rebin`` (the
    default) the view is drawn as one (max, min) pair per bin, each bin
    between half a pixel and a pixel wide: the bins are whole numbers of
    blocks of the coarsest level whose blocks are no wider than a pixel,
    and they are aligned to the data, not to the screen, so they do not
    shimmer as the view pans. Without it (``--no-rebin``, the first
    version) the level is drawn block by block, and just after a switch to
    a coarser level a block is up to 4 pixels wide: the trace then turns
    from a filled band into a zigzag (the "pyramid aliasing").
    """

    FACTOR = 8

    def __init__(self, y: np.ndarray, fs: float, pen, rebin: bool = True) -> None:
        self.y, self.fs, self.n = y, fs, len(y)
        self.rebin = rebin
        self.levels = []
        block = self.FACTOR
        m = self.n // block * block
        lo = y[:m].reshape(-1, block).min(axis=1)
        hi = y[:m].reshape(-1, block).max(axis=1)
        self.levels.append((block, lo, hi))
        while len(lo) > 4096:
            m = len(lo) // self.FACTOR * self.FACTOR
            lo = lo[:m].reshape(-1, self.FACTOR).min(axis=1)
            hi = hi[:m].reshape(-1, self.FACTOR).max(axis=1)
            block *= self.FACTOR
            self.levels.append((block, lo, hi))
        self.item = pg.PlotCurveItem(pen=pen, skipFiniteCheck=True)

    def envelope(self, x0: float, x1: float, pixels: int) -> tuple[np.ndarray, np.ndarray]:
        """The points to draw for the view x0 to x1 s, ``pixels`` wide."""
        i0 = max(0, int(np.floor(x0 * self.fs)) - 1)
        i1 = min(self.n, int(np.ceil(x1 * self.fs)) + 2)
        count = i1 - i0
        if count <= 1:
            return np.zeros(0), np.zeros(0)
        if count <= 2 * pixels:
            return np.arange(i0, i1) / self.fs, self.y[i0:i1]
        if not self.rebin:
            for block, lo, hi in self.levels:
                if count / block <= 2 * pixels:
                    break
            k = 1
        else:
            per_pixel = count / pixels
            block, lo, hi = 1, self.y, self.y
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
        x = np.repeat(((b0 + k * np.arange(nb)) * block + size / 2) / self.fs, 2)
        y = np.empty(2 * nb)
        y[0::2] = hi[b0:b1].reshape(nb, k).max(axis=1)
        y[1::2] = lo[b0:b1].reshape(nb, k).min(axis=1)
        return x, y

    def update(self, x0: float, x1: float, pixels: int) -> None:
        x, y = self.envelope(x0, x1, pixels)
        self.item.setData(x, y, skipFiniteCheck=True)


class IntervalsItem(pg.GraphicsObject):
    """All intervals of one plot in one item: a rectangle across the plot for each.

    One LinearRegionItem per interval is the ready-made way, but each costs
    two InfiniteLines whose bounds are worked out on every frame, which
    shows from a few tens of intervals (--region-items measures it).
    """

    def __init__(self, rgba, y0: float, y1: float) -> None:
        super().__init__()
        self.spans = np.zeros((0, 2))
        self.y0, self.y1 = y0, y1
        self.brush = pg.mkBrush([int(255 * c) for c in rgba])
        self.pen = pg.mkPen([int(255 * c) for c in rgba[:3]] + [90])

    def set_spans(self, spans) -> None:
        self.prepareGeometryChange()
        self.spans = np.asarray(spans, dtype=float).reshape(-1, 2)
        self.update()

    def boundingRect(self):
        if len(self.spans) == 0:
            return QtCore.QRectF()
        a, b = self.spans[:, 0].min(), self.spans[:, 1].max()
        return QtCore.QRectF(a, self.y0, b - a, self.y1 - self.y0)

    def paint(self, p, *args):
        view = self.viewRect()
        if view is None or len(self.spans) == 0:
            return
        i0 = np.searchsorted(self.spans[:, 1], view.left())
        i1 = np.searchsorted(self.spans[:, 0], view.right())
        p.setBrush(self.brush)
        p.setPen(self.pen)
        for a, b in self.spans[i0:i1]:
            p.drawRect(QtCore.QRectF(a, view.top(), b - a, view.height()))


class TimedLayout(pg.GraphicsLayoutWidget):
    """Counts paints and tells the frame meter when one ends."""

    def __init__(self, meter: C.FrameMeter) -> None:
        super().__init__()
        self.meter = meter
        self.paints = 0
        self.paint_ms: list[float] = []

    def paintEvent(self, ev):
        t0 = time.perf_counter()
        super().paintEvent(ev)
        self.paint_ms.append((time.perf_counter() - t0) * 1000.0)
        self.paints += 1
        self.meter.painted()


class TraceWindow(QtWidgets.QMainWindow):
    def __init__(self, args, channels: list[np.ndarray]) -> None:
        super().__init__()
        self.args = args
        self.fs = args.fs
        self.channels = channels
        self.n = len(channels[0])
        self.duration = self.n / self.fs
        self.intervals = C.random_intervals(args.intervals, self.duration)
        self.meter = C.FrameMeter()
        variant = "min/max pyramid" if args.pyramid else "peak downsampling, clip to view"
        self.setWindowTitle(
            f"pyqtgraph {pg.__version__}: {len(channels)} x {self.n / 1e6:.0f} M samples ({variant})"
        )

        pg.setConfigOptions(antialias=False, background="w", foreground="k")
        self.layout_widget = TimedLayout(self.meter)
        self.setCentralWidget(self.layout_widget)

        toolbar = self.addToolBar("View")
        toolbar.addAction("Show all", self.show_all)
        toolbar.addAction("Clear intervals", self.clear_intervals)
        toolbar.addSeparator()
        toolbar.addWidget(QtWidgets.QLabel(
            "  Drag: pan    Wheel: zoom    Shift + drag: reject a range    Double click: remove it"
        ))

        groups = [list(range(len(channels)))] if args.overlay else [[k] for k in range(len(channels))]
        self.time = np.arange(self.n, dtype=np.float64) / self.fs if not args.pyramid else None
        self.plots = []
        self.pyramids: list[list[PyramidCurve]] = []
        for row, group in enumerate(groups):
            plot = self.layout_widget.addPlot(row=row, col=0, viewBox=TraceViewBox(self))
            plot.hideButtons()
            plot.setMenuEnabled(False)
            lims = [C.y_limits(channels[k]) for k in group]
            plot.setYRange(min(a for a, _ in lims), max(b for _, b in lims), padding=0)
            plot.setLabel("left", ", ".join(f"ch{k}" for k in group))
            if row < len(groups) - 1:
                plot.getAxis("bottom").setStyle(showValues=False)
            else:
                plot.setLabel("bottom", "Time (s)")
            if self.plots:
                plot.setXLink(self.plots[0])
            pyramids = []
            for k in group:
                pen = pg.mkPen(C.COLOURS[k % len(C.COLOURS)], width=1)
                if args.pyramid:
                    curve = PyramidCurve(channels[k], self.fs, pen, rebin=not args.no_rebin)
                    plot.addItem(curve.item)
                    pyramids.append(curve)
                else:
                    # set on the PlotItem, which passes them on once the item is in
                    # its ViewBox (pyqtgraph 0.14.0 raises when clipToView is given
                    # to the item before that)
                    plot.setDownsampling(auto=True, mode="peak")
                    plot.setClipToView(True)
                    item = pg.PlotDataItem(x=self.time, y=channels[k], pen=pen, skipFiniteCheck=True)
                    plot.addItem(item)
            self.pyramids.append(pyramids)
            vb = plot.getViewBox()
            vb.sigXRangeChanged.connect(self._range_changed)
            vb.sigResized.connect(lambda vb: self._range_changed(vb, vb.viewRange()[0]))
            self.plots.append(plot)

        self.region_items: list[list[pg.LinearRegionItem]] = [[] for _ in self.plots]
        self.interval_items, self.bands = [], []
        for plot in self.plots:
            y0, y1 = plot.getViewBox().viewRange()[1]
            pad = 10 * (y1 - y0)
            item = IntervalsItem(C.INTERVAL_RGBA, y0 - pad, y1 + pad)
            item.setZValue(-10)
            plot.addItem(item, ignoreBounds=True)
            self.interval_items.append(item)
            band = IntervalsItem(C.BAND_RGBA, y0 - pad, y1 + pad)
            band.setZValue(-5)
            plot.addItem(band, ignoreBounds=True)
            self.bands.append(band)
        self.redraw_intervals()
        self.plots[0].setXRange(0, self.duration, padding=0)

        self.status_timer = QtCore.QTimer(self)
        self.status_timer.timeout.connect(self._show_status)
        self.status_timer.start(250)

    # -- view

    def _range_changed(self, vb, rng):
        self.meter.changed()
        if self.args.pyramid:
            row = [p.getViewBox() for p in self.plots].index(vb)
            pixels = max(1, int(vb.width()))
            for curve in self.pyramids[row]:
                curve.update(rng[0], rng[1], pixels)

    def show_all(self):
        self.plots[0].setXRange(0, self.duration, padding=0)

    def set_xrange(self, x0: float, x1: float) -> None:
        self.plots[0].setXRange(x0, x1, padding=0)

    def _show_status(self):
        self.statusBar().showMessage(f"{self.meter.text()}   intervals {len(self.intervals)}")

    # -- intervals

    def redraw_intervals(self):
        if not self.args.region_items:
            for item in self.interval_items:
                item.set_spans(self.intervals.items)
            return
        brush = pg.mkBrush([int(255 * c) for c in C.INTERVAL_RGBA])
        pen = pg.mkPen((200, 50, 50, 90))
        for plot, items in zip(self.plots, self.region_items):
            for item in items:
                plot.removeItem(item)
            items.clear()
            for a, b in self.intervals.items:
                item = pg.LinearRegionItem((a, b), movable=False, brush=brush, pen=pen)
                item.setZValue(-10)
                plot.addItem(item, ignoreBounds=True)
                items.append(item)

    def on_box_select(self, x0: float, x1: float) -> None:
        self.intervals.add(x0, x1)
        self.redraw_intervals()

    def on_double_tap(self, x: float) -> None:
        if self.intervals.remove_at(x):
            self.redraw_intervals()

    def clear_intervals(self):
        self.intervals.clear()
        self.redraw_intervals()

    def set_intervals(self, intervals: C.Intervals) -> None:
        self.intervals = intervals
        self.redraw_intervals()

    def show_band(self, x0, x1):
        for band in self.bands:
            band.set_spans([sorted((x0, x1))])

    def hide_band(self):
        for band in self.bands:
            band.set_spans([])

    # -- measurement

    def frame(self) -> float:
        """Process what is pending and paint once; the time taken in ms."""
        app = QtWidgets.QApplication.instance()
        before = self.layout_widget.paints
        t0 = time.perf_counter()
        app.processEvents()
        if self.layout_widget.paints == before:
            self.layout_widget.viewport().repaint()
        return (time.perf_counter() - t0) * 1000.0

    def paint_stats(self) -> dict:
        return {"paint_event": C.summarise(self.layout_widget.paint_ms)}

    def timed_step(self, x0: float, x1: float) -> float:
        t0 = time.perf_counter()
        self.set_xrange(x0, x1)
        self.frame()
        return (time.perf_counter() - t0) * 1000.0


def main() -> None:
    parser = C.parse_args(__doc__.splitlines()[0])
    parser.add_argument("--pyramid", action="store_true", help="draw from a precomputed min/max pyramid")
    parser.add_argument("--no-rebin", action="store_true",
                        help="with --pyramid: draw the level block by block (the first version, which aliases)")
    parser.add_argument("--region-items", action="store_true",
                        help="one LinearRegionItem per interval instead of one item for all")
    args = parser.parse_args()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    gpu_before = C.gpu_memory_used_mb()
    channels = C.make_channels(int(args.samples), args.fs, args.channels)
    result = {
        "toolkit": f"pyqtgraph {pg.__version__}",
        "variant": (("min/max pyramid, block by block" if args.no_rebin else "min/max pyramid, bins of a pixel")
                    if args.pyramid else "stock: peak downsampling, clip to view")
        + (", a LinearRegionItem per interval" if args.region_items else ""),
        "args": vars(args),
        "memory": {"data_only": C.memory()},
        "gpu_mb_before": gpu_before,
    }
    t0 = time.perf_counter()
    win = TraceWindow(args, channels)
    win.resize(*C.window_size(args))
    win.show()
    while win.layout_widget.paints == 0:
        app.processEvents()
    result["first_frame_s"] = round(time.perf_counter() - t0, 3)
    result["memory"]["first_frame"] = C.memory()
    result["environment"] = C.environment({
        "PySide6": QtCore.qVersion(),
        "pyqtgraph": pg.__version__,
        "device_pixel_ratio": win.devicePixelRatioF(),
        "refresh_hz": win.screen().refreshRate(),
        "plot_width_px": int(win.plots[0].getViewBox().width()),
    })
    if args.bench:
        tag = (("pyqtgraph-pyramid" + ("-blocks" if args.no_rebin else "")) if args.pyramid else "pyqtgraph")             + ("-regions" if args.region_items else "")
        QtCore.QTimer.singleShot(200, lambda: C.run_bench(win, args, result, tag))
    else:
        print(f"first frame after {result['first_frame_s']:.2f} s; memory {result['memory']}")
    app.exec()


if __name__ == "__main__":
    main()
