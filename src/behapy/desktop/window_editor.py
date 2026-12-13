"""The window editor: the windows of the event types of a run, a lane
per type on one time axis.

A form of a run (the traces or the templates) opens it beside the app
with "Edit the windows…". It edits the ``TypeWindows`` of the form, as
the table of the form does, so the form changes as a window is dragged.
In each lane are the window of the type (its own with solid edges, that
of all types dashed) and, for the traces with a method, its baseline,
hatched; where the other events fall around the events of the type
(``behapy.workbench.summaries.relative_onsets``), as stacked bars per
event and per second; and the mean of the traces shown, dark inside the
window. The notes say which windows often hold events of another type
(``window_overlaps``) and how many offsets the longest window has.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from behapy.workbench.summaries import ert_summary, relative_onsets, window_overlaps

from .recipe_forms import TypeWindows, WindowTable, type_colors
from .theme import STALE_OPACITY, colors, restyle

__all__ = ["OVERLAP_NOTE", "WindowEditor", "bin_width", "snapped"]

# the share of the windows of a type that hold another type, from which
# the notes name it
OVERLAP_NOTE = 0.3
# the part of the height of a lane that the tallest stack of bars takes,
# and where the mean of the traces is drawn
_BARS = 0.34
_MEAN = (0.42, 0.95)
_LANE_HEIGHT = 92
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


def _seconds(value: float) -> str:
    return f"{value:g}"


class WindowEditor(QtWidgets.QWidget):
    """The windows of the event types of a run, a lane per type, beside
    the app.

    It edits ``model`` as the table of the form does, and shows the same
    table (without the numbers of events) on its right with the notes.
    In a lane, a drag of the window, or of one of its ends, gives the
    type its own window, its ends at whole samples while "Snap to the
    samples" is checked; a double click gives it the window of all types
    again. The window shows:

    - "Other events": stacked bars of where the events after the steps
      fall around the events of the type, per event of the type and per
      second, coloured by type, on one scale for every lane;
    - "Mean of the traces shown": the mean over the events of the type of
      the traces of the view of the traces, scaled to the lane, dark
      inside the window and faint outside, greyed when those traces are
      out of date;
    - "Show on the recording": while the editor is open, the trace of a
      recording under the views shows these windows (``recording_windows``),
      and ``recording_changed`` is emitted when they change.

    The app gives it what it shows: ``set_events`` (the events after the
    steps), ``set_traces``, ``set_fs`` (the sampling rate of the data),
    ``set_basis`` (the templates) and ``set_baselines_shown`` (the
    traces with a method).

    Args:
        model: The types and their windows, those of a run form.
        kind: ``"traces"`` or ``"templates"``.

    Signals:
        recording_changed: What the trace of a recording should show
            changed: the windows, "Show on the recording", or the editor
            was opened or closed.
    """

    recording_changed = QtCore.Signal()

    def __init__(self, model: TypeWindows, kind: str = "templates", parent=None):
        super().__init__(parent, QtCore.Qt.WindowType.Tool)
        self.model = model
        self.kind = kind
        self.setWindowTitle(f"Windows of the event types: {kind}")
        self.events = None
        self.erts = None
        self.ert_fs = None
        self.traces_stale = False
        self.fs = None
        self.basis = None
        self.lanes: dict = {}
        # (types, edges, rates per event per second) of the bars, and the
        # height of the tallest stack
        self.rates = None
        self.bar_top = 0.0
        # the mean trace of each type: (offsets in s, mean)
        self.means: dict = {}
        # the notes: (type, other type, share) of the windows that hold
        # another type often
        self.overlaps: list = []
        self._baselines = False
        self._updating = False
        self._build()
        self.model.rows_changed.connect(self._build_lanes)
        self.model.changed.connect(self._model_changed)
        self._build_lanes()
        self.set_span(self.default_span())
        self.resize(1250, 680)

    # ------------------------------------------------------------------
    # Building

    def _build(self) -> None:
        self.span_start = QtWidgets.QDoubleSpinBox()
        self.span_end = QtWidgets.QDoubleSpinBox()
        for box, value in ((self.span_start, -5.0), (self.span_end, 10.0)):
            box.setRange(-1e4, 1e4)
            box.setDecimals(2)
            box.setSingleStep(1.0)
            box.setValue(value)
            box.setKeyboardTracking(False)
            box.valueChanged.connect(lambda _: self._span_changed())
        self.span_start.setToolTip("The start of the lanes in seconds from the event")
        self.span_end.setToolTip("The end of the lanes in seconds from the event")
        self.other_events = QtWidgets.QCheckBox("Other events")
        self.other_events.setToolTip(
            "Where the events after the steps fall around the events of the lane's type: "
            "per event of the type and per second, coloured by type"
        )
        self.means_box = QtWidgets.QCheckBox("Mean of the traces shown")
        self.means_box.setToolTip(
            "The mean over the events of the type of the traces in the view of the "
            "traces, dark inside the window"
        )
        self.snap = QtWidgets.QCheckBox("Snap to the samples")
        self.snap.setToolTip("Put the ends of a window dragged at whole samples of the data")
        self.on_recording = QtWidgets.QCheckBox("Show on the recording")
        self.on_recording.setToolTip(
            "The trace of the recording under the views shows these windows as spans, "
            "while this window is open"
        )
        for box in (self.other_events, self.means_box, self.snap, self.on_recording):
            box.setChecked(True)
        self.other_events.toggled.connect(lambda _: self._draw_bars())
        self.means_box.toggled.connect(lambda _: self._draw_means())
        self.on_recording.toggled.connect(lambda _: self.recording_changed.emit())
        self.legend = QtWidgets.QLabel("")
        self.legend.setWordWrap(True)
        self.plots = pg.GraphicsLayoutWidget()
        self.plots.scene().sigMouseClicked.connect(self._clicked)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.plots)
        self.table = WindowTable(self.model, counts=False, compact=True)
        self.notes_title = QtWidgets.QLabel("<b>What the windows hold</b>")
        self.notes = QtWidgets.QLabel("")
        self.notes.setWordWrap(True)
        self.notes.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.notes.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        # the notes are made once the windows rest
        self.notes_timer = QtCore.QTimer(self)
        self.notes_timer.setSingleShot(True)
        self.notes_timer.setInterval(150)
        self.notes_timer.timeout.connect(self.update_notes)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Lanes from"))
        top.addWidget(self.span_start)
        top.addWidget(QtWidgets.QLabel("to"))
        top.addWidget(self.span_end)
        top.addWidget(QtWidgets.QLabel("s"))
        top.addSpacing(16)
        for box in (self.other_events, self.means_box, self.snap, self.on_recording):
            top.addWidget(box)
        top.addStretch(1)
        right = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(right)
        side.setContentsMargins(6, 0, 0, 0)
        side.addWidget(self.table)
        side.addWidget(self.notes_title)
        side.addWidget(self.notes, 1)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addWidget(close)
        side.addLayout(row)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.addWidget(scroll)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setSizes([850, 380])
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.legend)
        layout.addWidget(split, 1)

    def _build_lanes(self) -> None:
        """A lane per row of the table."""
        self.plots.clear()
        self.lanes = {}
        names = self.model.rows()
        palette = type_colors(self.model.types())
        c = colors()
        first = None
        for row, name in enumerate(names):
            color = palette.get(name, c.trace)
            label = self.plots.addLabel(row=row, col=0, justify="right")
            label.setFixedWidth(110)
            plot = self.plots.addPlot(row=row, col=1)
            plot.hideButtons()
            plot.setMenuEnabled(False)
            vb = plot.getViewBox()
            vb.setMouseEnabled(x=False, y=False)
            vb.enableAutoRange(enable=False)
            plot.setYRange(0.0, 1.0, padding=0.0)
            plot.hideAxis("left")
            plot.showGrid(x=True, y=False, alpha=0.15)
            if row == len(names) - 1:
                plot.setLabel("bottom", "Time from the event", units="s")
            else:
                plot.getAxis("bottom").setStyle(showValues=False)
            plot.getAxis("bottom").setHeight(None if row == len(names) - 1 else 4)
            if first is None:
                first = plot
            else:
                plot.setXLink(first)
            plot.addLine(x=0, pen=pg.mkPen((120, 120, 120), style=QtCore.Qt.PenStyle.DashLine))
            region = pg.LinearRegionItem(self.model.window_of(name), swapMode="block")
            region.setZValue(10)
            region.sigRegionChanged.connect(
                lambda item, name=name: self._region_moved(name, item, "window")
            )
            plot.addItem(region)
            baseline = pg.LinearRegionItem(self.model.baseline_of(name), swapMode="block")
            baseline.setZValue(9)
            baseline.sigRegionChanged.connect(
                lambda item, name=name: self._region_moved(name, item, "baseline")
            )
            plot.addItem(baseline)
            text = pg.TextItem(anchor=(0, 0))
            text.setZValue(11)
            plot.addItem(text)
            faint = plot.plot([], [], pen=pg.mkPen(c.trace, width=1))
            dark = plot.plot([], [], pen=pg.mkPen(c.ink, width=2), connect="finite")
            faint.setZValue(12)
            dark.setZValue(13)
            self.lanes[name] = SimpleNamespace(
                name=name, color=color, label=label, plot=plot, region=region,
                baseline=baseline, text=text, bars=[], faint=faint, dark=dark,
            )
        self.plots.setMinimumHeight(max(300, _LANE_HEIGHT * len(names) + 50))
        restyle(self.plots)
        self._apply_span()
        self._model_changed()
        self._draw_bars()
        self._draw_means()

    # ------------------------------------------------------------------
    # What the app gives it

    def set_events(self, events) -> None:
        """The events after the steps (None when a step fails): the bars
        and the notes."""
        self.events = events
        self._compute_bars()
        self._draw_bars()
        self.update_notes()

    def set_traces(self, erts, fs, stale: bool = False) -> None:
        """The traces shown in the view of the traces, at ``fs`` Hz, and
        whether they are out of date; None for none."""
        self.erts, self.ert_fs = erts, fs
        self.means = {}
        if erts is not None and fs and len(erts):
            summary = ert_summary(erts, fs)
            for name, rows in summary.groupby(level="event_id", sort=False):
                rows = rows.droplevel("event_id")
                self.means[name] = (rows.index.to_numpy(dtype=float), rows["mean"].to_numpy(dtype=float))
        self.traces_stale = bool(stale)
        self._draw_means()

    def set_traces_stale(self, stale: bool) -> None:
        """Grey the means out when the traces shown are out of date."""
        if bool(stale) != self.traces_stale:
            self.traces_stale = bool(stale)
            self._draw_means()

    def set_fs(self, fs: float | None) -> None:
        """The sampling rate of the data, to snap to and to count the
        offsets of a window; None when it is not known."""
        self.fs = fs
        self.snap.setEnabled(fs is not None)
        self.snap.setText("Snap to the samples" if fs is None else f"Snap to the samples ({fs:g} Hz)")
        self.update_notes()

    def set_basis(self, basis) -> None:
        """The basis of the templates: ``(name, number of functions)``, or
        None."""
        if basis != self.basis:
            self.basis = basis
            self.update_notes()

    def set_baselines_shown(self, shown: bool) -> None:
        """Show the baselines, or not: those of the traces with a method."""
        shown = bool(shown)
        if shown != self._baselines:
            self._baselines = shown
            self.table.set_baselines_shown(shown)
            self._model_changed()

    # ------------------------------------------------------------------
    # The span of the lanes

    def span(self) -> tuple:
        return (self.span_start.value(), self.span_end.value())

    def default_span(self) -> tuple:
        """From 5 s before the event to 10 s after it, or more to hold
        every window, with a second to spare, in whole seconds."""
        names = self.model.rows()
        ends = [self.model.window_of(n) for n in names]
        if self._baselines:
            ends += [self.model.baseline_of(n) for n in names]
        start = min([-5.0, *(a - 1.0 for a, _ in ends)])
        end = max([10.0, *(b + 1.0 for _, b in ends)])
        return (float(math.floor(start)), float(math.ceil(end)))

    def set_span(self, span) -> None:
        """The time from the event that the lanes cover."""
        for box, value in ((self.span_start, span[0]), (self.span_end, span[1])):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)
        self._span_changed()

    def _span_changed(self) -> None:
        if self.span_end.value() <= self.span_start.value():
            return
        self._apply_span()
        self._compute_bars()
        self._draw_bars()

    def _apply_span(self) -> None:
        if self.lanes:
            start, end = self.span()
            next(iter(self.lanes.values())).plot.setXRange(start, end, padding=0.0)

    # ------------------------------------------------------------------
    # The windows

    def snapped(self, window) -> tuple:
        """A window at whole samples while "Snap to the samples" is
        checked."""
        if self.snap.isChecked() and self.fs:
            return snapped(window, self.fs)
        return (float(window[0]), float(window[1]))

    def _region_moved(self, name: str, item, what: str) -> None:
        if self._updating:
            return
        window = self.snapped(item.getRegion())
        if what == "window":
            self.model.set_own_window(name, window)
        else:
            self.model.set_own_baseline(name, window)
        # at the snapped ends even when the model did not change
        self._place(self.lanes.get(name))

    def _clicked(self, event) -> None:
        """A double click in a lane gives its type the window of all
        types again."""
        if not event.double():
            return
        lane = self.lane_at(event.scenePos())
        if lane is not None:
            self.model.reset(lane.name, self._baselines)
            event.accept()

    def lane_at(self, pos):
        """The lane at a point of the scene, or None."""
        for lane in self.lanes.values():
            if lane.plot.getViewBox().sceneBoundingRect().contains(pos):
                return lane
        return None

    def _place(self, lane) -> None:
        """Put the regions of a lane where the windows of its type are,
        and draw them as their own or those of all types."""
        if lane is None:
            return
        name, model = lane.name, self.model
        checked = model.is_checked(name)
        self._updating = True
        try:
            for item, window, own in (
                (lane.region, model.window_of(name), model.own_window(name) is not None),
                (lane.baseline, model.baseline_of(name), model.own_baseline(name) is not None),
            ):
                if tuple(item.getRegion()) != tuple(window):
                    item.setRegion(window)
                item.setMovable(checked)
                style = QtCore.Qt.PenStyle.SolidLine if own else QtCore.Qt.PenStyle.DashLine
                for line in item.lines:
                    line.setPen(pg.mkPen(lane.color, width=2.0 if own else 1.5, style=style))
                    line.setHoverPen(pg.mkPen(lane.color, width=3.5, style=style))
                color = QtGui.QColor(lane.color)
                if item is lane.region:
                    color.setAlpha(60 if own else 40)
                    item.setBrush(QtGui.QBrush(color))
                else:
                    color.setAlpha(150)
                    item.setBrush(QtGui.QBrush(color, QtCore.Qt.BrushStyle.BDiagPattern))
                hover = QtGui.QColor(lane.color)
                hover.setAlpha(90)
                item.setHoverBrush(QtGui.QBrush(hover))
        finally:
            self._updating = False
        lane.baseline.setVisible(self._baselines)
        a, b = model.window_of(name)
        own = model.own_window(name) is not None
        lane.text.setText(f"{_seconds(a)} to {_seconds(b)} s" + ("" if own else "  (all types)"))
        lane.text.setColor(lane.color)
        lane.text.setPos(b, 0.98)
        lane.plot.setOpacity(1.0 if checked else STALE_OPACITY)
        n = model.count(name)
        grey = QtGui.QColor(*colors().foreground).name()
        events = "no events" if not model.has_events(name) else (
            "" if n is None else f"{n} event{'' if n == 1 else 's'}"
        )
        lane.label.setText(
            f"<span style='color:{lane.color}; font-weight:600'>{name}</span>"
            f"<br><span style='color:{grey}'>{events}</span>"
        )
        self._clip_mean(lane)

    def _model_changed(self) -> None:
        for lane in self.lanes.values():
            self._place(lane)
        self.notes_timer.start()
        if self.on_recording.isChecked():
            self.recording_changed.emit()

    # ------------------------------------------------------------------
    # The bars of the other events

    def _compute_bars(self) -> None:
        """The rate of the events of each type around the events of each
        type, per event and per second, in bars over the span."""
        self.rates = None
        events = self.events
        start, end = self.span()
        if events is None or len(events) == 0 or end <= start:
            return
        width = bin_width((start, end))
        n_bins = int(math.ceil((end - start) / width - 1e-9))
        edges = start + width * np.arange(n_bins + 1)
        pairs = relative_onsets(events, (start, end))
        types = list(pairs["event_id"].cat.categories)
        n_types = len(types)
        bins = np.minimum(((pairs["latency"].to_numpy() - start) / width).astype(np.int64), n_bins - 1)
        codes = (
            pairs["event_id"].cat.codes.to_numpy(dtype=np.int64) * n_types
            + pairs["other"].cat.codes.to_numpy(dtype=np.int64)
        ) * n_bins + bins
        counts = np.bincount(codes, minlength=n_types * n_types * n_bins).reshape(n_types, n_types, n_bins)
        ids = events.index.get_level_values("event_id")
        n_events = np.array([(ids == name).sum() for name in types], dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            rates = counts / (np.maximum(n_events, 1.0)[:, None, None] * width)
        self.rates = (types, edges, rates)

    def _draw_bars(self) -> None:
        for lane in self.lanes.values():
            for item in lane.bars:
                lane.plot.removeItem(item)
            lane.bars = []
        self.bar_top = 0.0
        if self.rates is not None:
            types, edges, rates = self.rates
            self.bar_top = float(rates.sum(axis=1).max()) if rates.size else 0.0
        self._legend()
        if self.rates is None or not self.other_events.isChecked() or self.bar_top <= 0:
            return
        types, edges, rates = self.rates
        palette = type_colors(types)
        scale = _BARS / self.bar_top
        width = edges[1] - edges[0]
        for name, lane in self.lanes.items():
            if name not in types:
                continue
            stack = np.zeros(len(edges) - 1)
            for k, other in enumerate(types):
                height = rates[types.index(name), k] * scale
                if not height.any():
                    continue
                color = QtGui.QColor(palette[other])
                color.setAlpha(200)
                item = pg.BarGraphItem(
                    x0=edges[:-1], width=width, y0=stack.copy(), height=height,
                    brush=color, pen=pg.mkPen(None),
                )
                item.setZValue(5)
                lane.plot.addItem(item)
                lane.bars.append(item)
                stack += height

    def _legend(self) -> None:
        c = colors()
        parts = []
        if self.rates is not None and self.other_events.isChecked():
            palette = type_colors(self.rates[0])
            swatches = " ".join(
                f"<span style='color:{palette[name]}'>■</span> {name}" for name in self.rates[0]
            )
            parts.append(
                f"Bars: where the other events fall, per event of the lane's type and per "
                f"second (the tallest {self.bar_top:.2g}): {swatches}."
            )
        elif self.other_events.isChecked():
            parts.append("Bars: no events after the steps.")
        if self.means_box.isChecked():
            if not self.means:
                parts.append("Curve: no traces are shown; run the traces to see their means.")
            else:
                stale = (
                    f" <span style='color:{c.warning}'>The traces shown are out of date.</span>"
                    if self.traces_stale else ""
                )
                parts.append(
                    f"Curve: the mean of the traces shown, dark inside the window.{stale}"
                )
        self.legend.setText("&nbsp;&nbsp;".join(parts))

    # ------------------------------------------------------------------
    # The means of the traces

    def _draw_means(self) -> None:
        c = colors()
        faint = QtGui.QColor(c.trace)
        faint.setAlpha(110)
        for name, lane in self.lanes.items():
            mean = self.means.get(name)
            shown = mean is not None and self.means_box.isChecked()
            if not shown:
                lane.faint.setData([], [])
                lane.dark.setData([], [])
                continue
            x, y = mean
            finite = y[np.isfinite(y)]
            lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
            top, bottom = _MEAN[1], _MEAN[0]
            scaled = (
                np.full_like(y, (top + bottom) / 2) if hi <= lo
                else bottom + (top - bottom) * (y - lo) / (hi - lo)
            )
            lane.faint.setData(x, scaled)
            lane.faint.setPen(pg.mkPen(faint, width=1))
            lane.dark.setPen(pg.mkPen(c.ink, width=2))
            lane.scaled = (x, scaled)
            opacity = STALE_OPACITY if self.traces_stale else 1.0
            lane.faint.setOpacity(opacity)
            lane.dark.setOpacity(opacity)
            self._clip_mean(lane)
        self._legend()

    def _clip_mean(self, lane) -> None:
        """The dark part of the mean of a lane: inside its window."""
        scaled = getattr(lane, "scaled", None)
        if scaled is None or lane.name not in self.means or not self.means_box.isChecked():
            return
        x, y = scaled
        a, b = self.model.window_of(lane.name)
        lane.dark.setData(x, np.where((x >= a) & (x < b), y, np.nan), connect="finite")

    # ------------------------------------------------------------------
    # The notes

    def update_notes(self) -> None:
        """Say which windows often hold events of another type, and how
        many offsets the longest window has."""
        self.notes_timer.stop()
        c = colors()
        palette = type_colors(self.model.types())
        windows = self.model.windows()
        lines = []
        self.overlaps = []
        if self.events is not None and len(self.events) and windows:
            shares = window_overlaps(self.events, windows)
            for name in windows:
                if name not in shares.index.get_level_values("event_id"):
                    continue
                rows = shares.xs(name, level="event_id")["share"].dropna()
                for other, share in rows.sort_values(ascending=False, kind="stable").items():
                    if share < OVERLAP_NOTE:
                        continue
                    self.overlaps.append((name, other, float(share)))
                    held = "another event" if other == name else "an event"
                    lines.append(
                        f"<span style='color:{c.warning}'>• <b style='color:{palette.get(name, c.warning)}'>"
                        f"{name}</b>: {share:.0%} of its windows hold {held} of "
                        f"<span style='color:{palette.get(other, c.warning)}'>{other}</span></span>"
                    )
        if self.events is not None and windows and not self.overlaps:
            lines.append(
                f"No window holds another event in {OVERLAP_NOTE:.0%} or more of the events "
                "of its type."
            )
        if windows:
            name, (a, b) = max(windows.items(), key=lambda item: item[1][1] - item[1][0])
            text = f"The longest window, {name}, is {_seconds(round(b - a, 6))} s"
            if self.fs:
                offsets = round(b * self.fs) - round(a * self.fs)
                text += f": {offsets} offsets at {self.fs:g} Hz"
                if self.kind == "templates" and self.basis is not None:
                    basis, n = self.basis
                    text += (
                        f", {n} {basis.replace('_', ' ')} functions "
                        f"(one per {(b - a) / n:.2g} s)"
                    )
            lines.append("<br>" + text + ".")
        self.notes.setText("<br>".join(lines))

    # ------------------------------------------------------------------
    # The trace of a recording, and the colours

    def recording_windows(self) -> dict | None:
        """The windows that the trace of a recording shows while the
        editor is open and "Show on the recording" is checked; None
        otherwise."""
        if self.isVisible() and self.on_recording.isChecked():
            return self.model.windows()
        return None

    def refresh_colors(self) -> None:
        """Draw again in the colours of the mode of the app."""
        self.table.refresh_colors()
        self._build_lanes()
        self.update_notes()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.recording_changed.emit()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.recording_changed.emit()
