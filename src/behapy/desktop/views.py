"""The views of event extraction: the event-related traces, the
templates with their event scales, and the trace of one recording with
its events and the fit of the templates.

They draw the summaries of ``behapy.workbench.summaries`` with
pyqtgraph, and show the tables of a fit as tables.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from behapy.fp import index_seconds
from behapy.workbench.summaries import (
    ert_matrix,
    ert_recording_means,
    ert_summary,
    template_curves,
)

from .trace import AXIS_WIDTH, SpansItem, TraceView
from .widgets import DictTree, FrameModel

__all__ = ["ErtView", "RecordingView", "TemplateView", "type_color"]

# A palette that people with the common colour blindness tell apart
# (Okabe and Ito), in the order the types are listed
_PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00", "#000000")
_GREY = (150, 150, 150, 110)
_SHOWS = ("Mean ± SEM per event type", "Traces of one type (heat map)", "Mean per recording")


def type_color(n: int) -> str:
    """The colour of the n-th type of a list."""
    return _PALETTE[n % len(_PALETTE)]


def _plot_widget(y_label: str) -> pg.PlotWidget:
    widget = pg.PlotWidget(background="w")
    plot = widget.getPlotItem()
    plot.showGrid(x=True, y=True, alpha=0.2)
    plot.setLabel("bottom", "Time from the event", units="s")
    plot.setLabel("left", y_label)
    plot.getAxis("left").setWidth(AXIS_WIDTH)
    plot.addLine(x=0, pen=pg.mkPen((120, 120, 120), style=QtCore.Qt.PenStyle.DashLine))
    return widget


def _table(model: FrameModel) -> QtWidgets.QTableView:
    view = QtWidgets.QTableView()
    view.setModel(model)
    view.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    view.setAlternatingRowColors(True)
    view.verticalHeader().setVisible(False)
    return view


def _row_name(key) -> str:
    if isinstance(key, tuple):
        return " ".join(str(k) for k in key)
    return str(key)


class ErtView(QtWidgets.QWidget):
    """The event-related traces: the mean and its standard error per
    event type, the traces of one type as a heat map (one row per event),
    or the mean of one type per recording.

    ``set_erts(erts, fs)`` shows the traces of ``extract_erts``.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.erts = None
        self.fs = None
        self.summary = None
        self.mean_curves: dict = {}
        self.recording_curves: dict = {}
        self.show = QtWidgets.QComboBox()
        self.show.addItems(_SHOWS)
        self.show.currentIndexChanged.connect(self._shown)
        self.event_type = QtWidgets.QComboBox()
        self.event_type.setToolTip("The event type of the heat map and of the means per recording")
        self.event_type.currentIndexChanged.connect(lambda _: self._draw_type())
        self.types = QtWidgets.QListWidget()
        self.types.setToolTip("The event types whose mean is drawn")
        self.types.setMaximumWidth(220)
        self.types.itemChanged.connect(lambda _: self._draw_means())
        self.info = QtWidgets.QLabel("No traces yet: run the event-related traces.")
        self.info.setWordWrap(True)

        self.mean_plot = _plot_widget("Mean")
        self.mean_plot.getPlotItem().addLegend(brush=(255, 255, 255, 190))
        self.heatmap = pg.GraphicsLayoutWidget()
        self.heatmap.setBackground("w")
        self.heatmap_plot = self.heatmap.addPlot()
        self.heatmap_plot.setLabel("bottom", "Time from the event", units="s")
        self.heatmap_plot.setLabel("left", "Event")
        self.heatmap_plot.getAxis("left").setWidth(AXIS_WIDTH)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.heatmap_plot.addItem(self.image)
        self.colorbar = pg.ColorBarItem(colorMap=pg.colormap.get("CET-D1"), interactive=False)
        self.colorbar.setImageItem(self.image, insert_in=self.heatmap_plot)
        self.recording_plot = _plot_widget("Mean")
        self.recording_plot.getPlotItem().addLegend(brush=(255, 255, 255, 190))
        self.stack = QtWidgets.QStackedWidget()
        for widget in (self.mean_plot, self.heatmap, self.recording_plot):
            self.stack.addWidget(widget)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Show"))
        row.addWidget(self.show, 1)
        row.addWidget(QtWidgets.QLabel("Type"))
        row.addWidget(self.event_type, 1)
        body = QtWidgets.QHBoxLayout()
        body.addWidget(self.types)
        body.addWidget(self.stack, 1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        layout.addWidget(self.info)
        layout.addLayout(body, 1)
        self._shown()

    def _shown(self, *_) -> None:
        index = self.show.currentIndex()
        self.stack.setCurrentIndex(index)
        self.types.setVisible(index == 0)
        self.event_type.setEnabled(index != 0)

    def clear(self) -> None:
        self.erts = self.summary = self.fs = None
        self.types.clear()
        self.event_type.clear()
        self._draw_means()
        self._draw_type()
        self.info.setText("No traces yet: run the event-related traces.")

    def set_erts(self, erts: pd.DataFrame, fs: float) -> None:
        """Show the traces of ``extract_erts``, taken at ``fs`` Hz."""
        self.erts = erts
        self.fs = fs
        self.summary = ert_summary(erts, fs)
        types = sorted(set(self.summary.index.get_level_values("event_id")))
        self.types.blockSignals(True)
        self.types.clear()
        for name in types:
            item = QtWidgets.QListWidgetItem(name)
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.CheckState.Checked)
            self.types.addItem(item)
        self.types.blockSignals(False)
        self.event_type.blockSignals(True)
        self.event_type.clear()
        self.event_type.addItems(types)
        self.event_type.blockSignals(False)
        n_events = erts.droplevel(["time", "offset"]).index.unique().size if len(erts) else 0
        column = erts.columns[0] if len(erts.columns) else ""
        self.info.setText(
            f"{n_events} events of {len(types)} types, {column} at {fs:g} Hz."
            if types else "The traces hold no event."
        )
        self._draw_means()
        self._draw_type()

    def checked_types(self) -> list:
        return [
            self.types.item(i).text() for i in range(self.types.count())
            if self.types.item(i).checkState() == QtCore.Qt.CheckState.Checked
        ]

    def _draw_means(self) -> None:
        plot = self.mean_plot.getPlotItem()
        for curve, fill in self.mean_curves.values():
            plot.removeItem(curve)
            plot.removeItem(fill)
        self.mean_curves = {}
        if self.summary is None:
            return
        types = [self.types.item(i).text() for i in range(self.types.count())]
        for n, name in enumerate(types):
            if name not in self.checked_types():
                continue
            of_type = self.summary.xs(name, level="event_id")
            t = of_type.index.to_numpy()
            mean = of_type["mean"].to_numpy()
            sem = np.nan_to_num(of_type["sem"].to_numpy())
            color = type_color(n)
            curve = plot.plot(t, mean, pen=pg.mkPen(color, width=2), name=f"{name} (n={of_type['n'].max()})")
            # curves that are not drawn: the edges of the band
            upper = pg.PlotCurveItem(t, mean + sem)
            lower = pg.PlotCurveItem(t, mean - sem)
            brush = pg.mkColor(color)
            brush.setAlpha(60)
            fill = pg.FillBetweenItem(upper, lower, brush=brush)
            plot.addItem(fill)
            self.mean_curves[name] = (curve, fill)

    def _draw_type(self) -> None:
        plot = self.recording_plot.getPlotItem()
        for curve in self.recording_curves.values():
            plot.removeItem(curve)
        self.recording_curves = {}
        name = self.event_type.currentText()
        if self.erts is None or not name:
            self.image.clear()
            return
        matrix = ert_matrix(self.erts, name, self.fs)
        values = matrix.to_numpy(dtype=float)
        offsets = matrix.columns.to_numpy()
        step = 1.0 / self.fs
        self.image.setImage(values, autoLevels=False)
        self.image.setRect(
            QtCore.QRectF(offsets[0] - step / 2, 0, offsets[-1] - offsets[0] + step, len(values))
        )
        finite = np.abs(values[np.isfinite(values)])
        top = float(np.percentile(finite, 99)) if finite.size else 1.0
        top = top if top > 0 and math.isfinite(top) else 1.0
        self.colorbar.setLevels((-top, top))
        self.heatmap_plot.setLabel("left", f"Event of {name}")
        means = ert_recording_means(self.erts, name, self.fs)
        for n, (key, row) in enumerate(means.iterrows()):
            curve = plot.plot(
                means.columns.to_numpy(), row.to_numpy(), pen=pg.mkPen(type_color(n), width=1.5),
                name=_row_name(key),
            )
            self.recording_curves[key] = curve


class TemplateView(QtWidgets.QWidget):
    """The templates of a fit, one event type at a time, with the tables
    of the fit: the events placed and skipped per recording, what the fit
    used (``rss``, ``n_obs``, or the penalties and ``cv_error``), and the
    scales of the events with their distribution.

    ``set_tables(tables, info)`` shows the tables of a ``TemplateRecipe``
    (``templates``, ``intercepts``, ``n_events``, ``n_unmatched`` and,
    with ``per_event``, ``scales``) and a dict about the fit.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tables: dict = {}
        self.curves: dict = {}
        self.event_type = QtWidgets.QComboBox()
        self.event_type.currentIndexChanged.connect(lambda _: self._type_changed())
        self.unit = QtWidgets.QComboBox()
        self.unit.setToolTip("The recording or group whose template is drawn in colour")
        self.unit.currentIndexChanged.connect(lambda _: self._draw_templates())
        self.info = QtWidgets.QLabel("No templates yet: run the templates.")
        self.info.setWordWrap(True)
        self.plot = _plot_widget("Template")
        self.plot.getPlotItem().addLegend(brush=(255, 255, 255, 190))

        self.n_events = FrameModel()
        self.n_unmatched = FrameModel()
        self.scales = FrameModel()
        self.fit_tree = DictTree()
        self.histogram = _plot_widget("Events")
        self.histogram.getPlotItem().setLabel("bottom", "Scale")
        self.histogram_item = None
        scales = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        scales.addWidget(_table(self.scales))
        scales.addWidget(self.histogram)
        scales.setSizes([600, 300])
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(_table(self.n_events), "Events placed")
        self.tabs.addTab(_table(self.n_unmatched), "Events skipped")
        self.tabs.addTab(scales, "Scales")
        self.tabs.addTab(self.fit_tree, "Fit")

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Type"))
        row.addWidget(self.event_type, 1)
        row.addWidget(QtWidgets.QLabel("Drawn in colour"))
        row.addWidget(self.unit, 2)
        top = QtWidgets.QWidget()
        top_layout = QtWidgets.QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.addLayout(row)
        top_layout.addWidget(self.info)
        top_layout.addWidget(self.plot, 1)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(top)
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(split)

    def clear(self) -> None:
        self.set_tables({}, None)
        self.info.setText("No templates yet: run the templates.")

    def set_tables(self, tables: dict, info: dict | None = None) -> None:
        self.tables = dict(tables)
        templates = tables.get("templates")
        types = (
            sorted(set(templates.index.get_level_values("event_id")))
            if templates is not None and len(templates) else []
        )
        self.event_type.blockSignals(True)
        self.event_type.clear()
        self.event_type.addItems(types)
        self.event_type.blockSignals(False)
        n_events = tables.get("n_events")
        self.n_events.set_frame(n_events)
        self.n_unmatched.set_frame(tables.get("n_unmatched"))
        self.fit_tree.clear()
        if info:
            self.fit_tree.add_root("The fit", info, expand=2)
        if templates is not None:
            total = int(n_events.to_numpy().sum()) if n_events is not None else 0
            self.info.setText(
                f"Templates of {len(types)} event types from {total} events"
                + ("" if "scales" in tables else "; the scales of the events were not fitted.")
            )
        self._type_changed()

    def _type_changed(self) -> None:
        name = self.event_type.currentText()
        templates = self.tables.get("templates")
        self.unit.blockSignals(True)
        self.unit.clear()
        if templates is not None and name:
            curves = template_curves(templates, name)
            for key in curves.index:
                self.unit.addItem(_row_name(key), key)
        self.unit.blockSignals(False)
        self._draw_templates()
        self._show_scales()

    def _draw_templates(self) -> None:
        plot = self.plot.getPlotItem()
        for curve in self.curves.values():
            plot.removeItem(curve)
        self.curves = {}
        name = self.event_type.currentText()
        templates = self.tables.get("templates")
        if templates is None or not name:
            return
        curves = template_curves(templates, name)
        chosen = self.unit.currentIndex()
        t = curves.columns.to_numpy()
        for n, (key, row) in enumerate(curves.iterrows()):
            if n == chosen:
                continue
            self.curves[key] = plot.plot(t, row.to_numpy(), pen=pg.mkPen(_GREY, width=1))
        if 0 <= chosen < len(curves):
            key = curves.index[chosen]
            self.curves[key] = plot.plot(
                t, curves.iloc[chosen].to_numpy(), pen=pg.mkPen(type_color(0), width=2.5),
                name=_row_name(key),
            )

    def _show_scales(self) -> None:
        plot = self.histogram.getPlotItem()
        if self.histogram_item is not None:
            plot.removeItem(self.histogram_item)
            self.histogram_item = None
        scales = self.tables.get("scales")
        name = self.event_type.currentText()
        if scales is None or not name:
            self.scales.set_frame(None)
            return
        of_type = scales[scales.index.get_level_values("event_id") == name]
        self.scales.set_frame(of_type)
        values = of_type["scale"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            counts, edges = np.histogram(values, bins=min(50, max(5, int(np.sqrt(values.size)))))
            self.histogram_item = pg.PlotDataItem(
                edges, counts, stepMode="center", fillLevel=0,
                brush=(0, 114, 178, 120), pen=pg.mkPen(type_color(0)),
            )
            plot.addItem(self.histogram_item)


EVENTS_AS = ("Raster above the trace", "Spans on the trace", "No events")
_TRACE_COLOR = "#707070"
_RASTER_ROW = 16  # pixels per event type
_FIT_COLOR = "#000000"


class RecordingView(QtWidgets.QWidget):
    """The trace of one recording, its events, and the fit of the
    templates on it.

    The events are drawn as a raster above the trace (a row per event
    type), as spans on the trace (the window of each event, or its
    duration), or not at all; the fit of the templates, each event's
    template scaled by its fitted scale or not, is drawn over the trace.
    The time axis pans with a drag and zooms with the wheel.

    ``set_recordings`` lists the recordings, ``draw`` draws one; the
    window draws again when a control changes (``changed``).

    Signals:
        changed(): The recording or what is drawn was changed.
    """

    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.recording = QtWidgets.QComboBox()
        self.recording.setToolTip("The recording whose trace is drawn")
        self.events_as = QtWidgets.QComboBox()
        self.events_as.addItems(EVENTS_AS)
        self.events_as.setToolTip(
            "The events as a raster above the trace, or as spans on it: the window of "
            "the traces or templates shown, or the duration of each event"
        )
        self.show_fit = QtWidgets.QCheckBox("Fit of the templates")
        self.show_fit.setToolTip(
            "The templates placed at the events of the recording, on the constant "
            "of the recording; where events overlap, their templates add"
        )
        self.show_fit.setChecked(True)
        self.scaled = QtWidgets.QCheckBox("Scaled per event")
        self.scaled.setToolTip(
            "Each template times the scale fitted for its event, on the constant of "
            "its cluster of events"
        )
        self.scaled.setChecked(True)
        self.info = QtWidgets.QLabel("No recording is drawn.")
        self.info.setWordWrap(True)
        self.trace = TraceView(gestures=False)
        self.raster: dict = {}
        self.spans: dict = {}
        self._key = None
        for signal in (self.recording.currentIndexChanged, self.events_as.currentIndexChanged):
            signal.connect(lambda _: self.changed.emit())
        for box in (self.show_fit, self.scaled):
            box.toggled.connect(lambda _: self.changed.emit())

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Recording"))
        row.addWidget(self.recording, 2)
        row.addWidget(QtWidgets.QLabel("Events"))
        row.addWidget(self.events_as, 1)
        row.addWidget(self.show_fit)
        row.addWidget(self.scaled)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        layout.addWidget(self.info)
        layout.addWidget(self.trace, 1)
        self.setMinimumHeight(260)
        self.set_fit_available(False, False)

    def set_recordings(self, recordings: list) -> None:
        """List these recordings (``RecordingId``), keeping the chosen one
        when it is among them."""
        current = self.current()
        self.recording.blockSignals(True)
        self.recording.clear()
        for rec in recordings:
            self.recording.addItem(rec.stem, rec)
        if current in recordings:
            self.recording.setCurrentIndex(recordings.index(current))
        self.recording.blockSignals(False)

    def current(self):
        """The chosen recording, or None."""
        return self.recording.currentData()

    def choose(self, rec) -> None:
        """Choose a recording; ``changed`` is emitted when it is another."""
        for i in range(self.recording.count()):
            if self.recording.itemData(i) == rec:
                self.recording.setCurrentIndex(i)
                return

    def set_fit_available(self, templates: bool, scales: bool) -> None:
        """Whether there are templates to draw, and scales of their events."""
        self.show_fit.setEnabled(templates)
        self.scaled.setEnabled(templates and scales)

    def events_shown_as(self) -> str:
        """``"raster"``, ``"spans"`` or ``"none"``."""
        return ("raster", "spans", "none")[self.events_as.currentIndex()]

    def draw(self, key, trace: pd.Series | None, events: pd.DataFrame | None = None, *,
             label: str = "", types: list | None = None, windows: dict | None = None,
             fit: pd.Series | None = None, fit_label: str = "", info: str = "") -> None:
        """Draw a trace with its events and a fit.

        Args:
            key: What is drawn: the time axis stays where it is when the
                key is that of the trace drawn before.
            trace: The trace, indexed by ``time``; None draws nothing.
            events: The events of the recording, indexed by ``onset``
                and ``event_id`` (a ``duration`` column is read for
                spans); None or empty draws none.
            label: The name of the value axis and of the trace.
            types: The event types, in the order of their colours.
            windows: The window ``(start, end)`` in s of each type, for
                spans; None spans the duration of each event. A type
                without a window gets no span.
            fit: The fit, on the index of ``trace``; None draws none.
            fit_label: Its name in the legend.
            info: What the line above the plots says.
        """
        same = key is not None and key == self._key and trace is not None
        x_range = self.trace.x_range() if same else None
        self.trace.clear()
        self.raster, self.spans = {}, {}
        self._key = key if trace is not None else None
        self.info.setText(info)
        if trace is None:
            return
        types = list(types or [])
        if events is not None and len(events):
            found = sorted(set(events.index.get_level_values("event_id")) - set(types))
            types += found
        shown = self.events_shown_as() if events is not None and len(events) else "none"
        if shown == "raster" and types:
            row = self.trace.add_plot()
            plot = self.trace.plots[row]
            vb = plot.getViewBox()
            vb.enableAutoRange(axis=pg.ViewBox.YAxis, enable=False)
            vb.invertY(True)
            plot.setYRange(-0.6, len(types) - 0.4, padding=0)
            axis = plot.getAxis("left")
            axis.setTicks([[(n, name) for n, name in enumerate(types)], []])
            # every name of a type is written
            font = QtGui.QFont(self.font())
            font.setPointSizeF(max(6.0, font.pointSizeF() - 1))
            axis.setStyle(textFillLimits=[(0, 1.0)], tickFont=font)
            plot.showGrid(x=True, y=False, alpha=0.15)
            height = 14 + _RASTER_ROW * len(types)
            plot.setMaximumHeight(height)
            plot.setMinimumHeight(height)
            onsets = index_seconds(events.index.get_level_values("onset"))
            names = events.index.get_level_values("event_id")
            for n, name in enumerate(types):
                at = onsets[names == name]
                if len(at) == 0:
                    continue
                color = type_color(n)
                item = pg.ScatterPlotItem(
                    x=at, y=np.full(len(at), n), symbol="|", size=14, pxMode=True,
                    pen=pg.mkPen(color, width=1.5), brush=pg.mkBrush(color),
                )
                plot.addItem(item)
                self.raster[name] = item
        row = self.trace.add_plot(label, legend=True)
        plot = self.trace.plots[row]
        seconds = index_seconds(trace.index)
        self.trace.add_curve(row, "trace", seconds, trace.to_numpy(dtype=float), _TRACE_COLOR,
                             name=label)
        if fit is not None:
            self.trace.add_curve(row, "fit", seconds, fit.to_numpy(dtype=float), _FIT_COLOR,
                                 name=fit_label, width=2.0)
        if shown == "spans":
            onsets = index_seconds(events.index.get_level_values("onset"))
            names = events.index.get_level_values("event_id")
            durations = (
                events["duration"].to_numpy(dtype=float) if "duration" in events
                else np.zeros(len(events))
            )
            for n, name in enumerate(types):
                of_type = names == name
                if windows is None:
                    ends = np.c_[onsets[of_type], onsets[of_type] + np.nan_to_num(durations[of_type])]
                elif name in windows:
                    a, b = windows[name]
                    ends = np.c_[onsets[of_type] + a, onsets[of_type] + b]
                else:
                    continue
                if len(ends) == 0:
                    continue
                item = SpansItem(type_color(n), 0.18)
                item.setZValue(-10)
                plot.addItem(item, ignoreBounds=True)
                item.set_spans(ends)
                self.spans[name] = item
        if x_range is not None:
            self.trace.set_x_range(*x_range)
        else:
            self.trace.show_all()
