"""The views of event extraction: the event-related transients (ERTs), the
templates with their event scales, and the trace of one recording with
its events and the fit of the templates.

They draw the summaries of ``behapy.workbench.summaries`` with
pyqtgraph, and show the tables of a fit as tables.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from behapy.dataset import RecordingId
from behapy.fp import index_seconds
from behapy.workbench.summaries import (
    ert_matrix,
    ert_recording_means,
    ert_summary,
    ert_unit_means,
    group_template_tables,
    level_facets,
    level_means,
    level_order,
    only_recordings,
    template_panels,
    template_top,
)

from .recipe_forms import CHECK_TYPES, NO_TYPES
from .theme import PALETTE, STALE_OPACITY, colors, error_style, restyle, type_color
from .trace import AXIS_WIDTH, SpansItem, TraceView
from .widgets import DictTree, FrameModel
from .window_panels import Curve, HeatRows, WindowPanels, sequence_colors

__all__ = ["ErtView", "HEAT_MAP_FROM", "LEVEL_MODES", "LevelView", "NO_ERTS", "RecordingView",
           "TemplateView", "type_color"]

_PALETTE = PALETTE
_GREY = (150, 150, 150, 110)
_SHOWS = (
    "Mean ± spread per event type",
    "Traces of one type (heat map)",
    "Mean per recording",
    "Mean ± spread per group, of one type",
    "Windows on the means, per type",
    "Windows on the heat maps, per type",
)
# the choices of Show whose panels set the windows, and their modes
_WINDOWS = {4: "means", 5: "heat maps"}
_LEVELS = RecordingId.LEVELS
# the unit of the means whose levels are all those of a recording but
# the groups
_RECORDING = "recording"
_SPREADS = {"SEM": "sem", "SD": "sd"}
# the group of no recording level: one curve, or the rows in their order
_NO_GROUP = ""
# what the view of the ERTs says before a run
NO_ERTS = "No ERTs yet: run the event-related transients."


def _unit_word(unit, n: int = 2) -> str:
    """What the units of a mean are called: events, recordings, subjects;
    one of them for ``n`` 1."""
    word = "event" if unit is None else unit
    return word if n == 1 else f"{word}s"


def _stale_label() -> QtWidgets.QLabel:
    """The label that says why a view is out of date; hidden when it is
    not."""
    label = QtWidgets.QLabel("")
    label.setWordWrap(True)
    label.setVisible(False)
    return label


def _show_stale(label: QtWidgets.QLabel, plots, text) -> None:
    label.setText(text or "")
    label.setStyleSheet(error_style(warning=True))
    label.setVisible(bool(text))
    for plot in plots:
        plot.setOpacity(STALE_OPACITY if text else 1.0)


def _plot_widget(y_label: str) -> pg.PlotWidget:
    widget = pg.PlotWidget(background=colors().background)
    plot = widget.getPlotItem()
    plot.showGrid(x=True, y=True, alpha=0.2)
    plot.setLabel("bottom", "Time from the event", units="s")
    plot.setLabel("left", y_label)
    plot.getAxis("left").setWidth(AXIS_WIDTH)
    plot.addLine(x=0, pen=pg.mkPen((120, 120, 120), style=QtCore.Qt.PenStyle.DashLine))
    restyle(widget)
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


# How the Level view of the templates draws a level of a fit
LEVEL_MODES = ("Small multiples", "Overlaid, with means", "Heat map")
# a level with more templates than this opens as a heat map
HEAT_MAP_FROM = 24
# the most values that the curves are coloured by; more draw one colour
_MOST_COLOURS = len(PALETTE) - 1
# no level chosen in a box of the Level view
_NONE = "—"
# the height of a row of small multiples, in pixels
_FACET_HEIGHT = 120
# the lines of the means of the values of a level, beyond their colours
_DASHES = (
    QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenStyle.DashLine, QtCore.Qt.PenStyle.DotLine,
    QtCore.Qt.PenStyle.DashDotLine,
)


class LevelView(QtWidgets.QWidget):
    """The templates of one event type at one level of a fit.

    ``Level`` picks the level: the top of the fit (``top``, the widget
    given, which draws every checked type), or a level of
    ``template_panels`` (the groups, a pooling level, the recordings).
    A level is drawn as:

    - small multiples: a plot per value of the levels chosen for the
      rows and the columns (``level_facets``), the templates of the
      level in it, those of the level below that belong to them faint
      behind, coloured by a level when one is chosen;
    - curves by colour: the templates of the level in one plot,
      coloured by a level, and beside it their mean ± SEM over another
      level (``level_means``), coloured as well when the level of the
      colours is left;
    - a heat map: a row per template, sorted by a level and then by the
      others (``level_order``), with a line between the blocks of the
      first and the mean of each block above.

    A level of more than ``HEAT_MAP_FROM`` templates opens as a heat
    map. A click on a curve or a row of the heat map names it above.
    """

    def __init__(self, top: QtWidgets.QWidget, parent=None):
        super().__init__(parent)
        self.panels: list = []
        self.color = PALETTE[0]
        self.stale = False
        # what is drawn, for the tests and for greying out
        self.plots: list = []
        self.curves: dict = {}
        self.heat_rows: list = []
        self.level = QtWidgets.QComboBox()
        self.level.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.level.setToolTip(
            "The level of the fit drawn: its top, its groups, a pooling level, or the recordings"
        )
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(LEVEL_MODES)
        self.rows_by = QtWidgets.QComboBox()
        self.rows_by.setToolTip("The level whose values are the rows of the small multiples")
        self.columns_by = QtWidgets.QComboBox()
        self.columns_by.setToolTip("The level whose values are the columns of the small multiples")
        self.colour_by = QtWidgets.QComboBox()
        self.colour_by.setToolTip("The level whose values colour the templates")
        self.average_over = QtWidgets.QComboBox()
        self.average_over.setToolTip(
            "The level the mean beside is taken over, each template counted once"
        )
        self.sort_by = QtWidgets.QComboBox()
        self.sort_by.setToolTip("The level the rows of the heat map are sorted by first")
        self.labels = {}
        # the level and how it is drawn; below, the boxes of the way it is
        # drawn
        controls = QtWidgets.QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        details = QtWidgets.QHBoxLayout()
        details.setContentsMargins(0, 0, 0, 0)
        for row, text, box in (
            (controls, "Level", self.level), (controls, "Show", self.mode),
            (details, "Rows", self.rows_by), (details, "Columns", self.columns_by),
            (details, "Colour by", self.colour_by), (details, "Average over", self.average_over),
            (details, "Sort by", self.sort_by),
        ):
            label = QtWidgets.QLabel(text)
            self.labels[text] = label
            row.addWidget(label)
            row.addWidget(box)
        controls.addStretch(1)
        details.addStretch(1)
        self.picked = QtWidgets.QLabel("")
        self.picked.setToolTip("The template clicked last")
        self.top = top
        self.grid = pg.GraphicsLayoutWidget()
        self.grid_scroll = QtWidgets.QScrollArea()
        self.grid_scroll.setWidgetResizable(True)
        self.grid_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.grid_scroll.setWidget(self.grid)
        self.overlay = _plot_widget("Template")
        self.mean_plot = _plot_widget("Mean")
        self.mean_plot.getPlotItem().setYLink(self.overlay.getPlotItem())
        overlay = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        overlay.addWidget(self.overlay)
        overlay.addWidget(self.mean_plot)
        self.heat = pg.GraphicsLayoutWidget()
        self.stack = QtWidgets.QStackedWidget()
        for widget in (top, self.grid_scroll, overlay, self.heat):
            self.stack.addWidget(widget)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(controls)
        layout.addLayout(details)
        layout.addWidget(self.picked)
        layout.addWidget(self.stack, 1)
        self.level.currentIndexChanged.connect(lambda _: self._level_changed())
        self.mode.currentIndexChanged.connect(lambda _: self.draw())
        for box in (self.rows_by, self.columns_by, self.colour_by, self.average_over, self.sort_by):
            box.currentIndexChanged.connect(lambda _: self.draw())
        self._show_controls()

    # ------------------------------------------------------------------
    # The levels and the boxes

    def set_panels(self, panels: list, color: str, *, start: int | None = None) -> None:
        """The levels of the fit for the selected type, from the top down.

        The level shown stays when the new panels have one of the same
        title (another event type); otherwise ``start``, the position of
        a panel, or the top.
        """
        before = self.level.currentText().split(":")[0] if self.level.count() else None
        self.panels = list(panels)
        self.color = color
        boxes = (self.level, self.rows_by, self.columns_by, self.colour_by, self.average_over,
                 self.sort_by, self.mode)
        for box in boxes:
            box.blockSignals(True)
        self.level.clear()
        self.level.addItem("Top of the fit, every checked type", None)
        for k, panel in enumerate(self.panels):
            self.level.addItem(f"{panel.title}: {len(panel.curves)}", k)
        titles = [panel.title for panel in self.panels]
        if before in titles and before is not None:
            self.level.setCurrentIndex(titles.index(before) + 1)
        elif start is not None and 0 <= start < len(self.panels):
            self.level.setCurrentIndex(start + 1)
        else:
            self.level.setCurrentIndex(0)
        self._fill_boxes(keep=before in titles)
        for box in boxes:
            box.blockSignals(False)
        self.draw()

    def panel(self):
        """The panel of the level shown, or None for the top."""
        k = self.level.currentData()
        return None if k is None else self.panels[k]

    def _varied(self, panel) -> list:
        """The levels of a panel with more than one value, in order."""
        out = []
        for i, name in enumerate(panel.names):
            values = {(key if isinstance(key, tuple) else (key,))[i] for key in panel.curves.index}
            if len(values) > 1:
                out.append(name)
        return out

    def _fill_boxes(self, keep: bool = False) -> None:
        """The levels of the panel shown in the boxes, with defaults, or
        the choices kept where the level stays."""
        panel = self.panel()
        names = list(panel.names) if panel is not None else []
        varied = self._varied(panel) if panel is not None else []
        rows = varied[0] if varied else None
        columns = varied[-1] if len(varied) > 1 else None
        # the colours tell apart what shares a plot of the small multiples
        rest = [name for name in varied if name not in (rows, columns)]
        defaults = {
            self.rows_by: rows,
            self.columns_by: columns,
            self.colour_by: rest[0] if rest else columns,
            self.average_over: rows if len(varied) > 1 else None,
            self.sort_by: columns or rows,
        }
        for box, default in defaults.items():
            kept = box.currentData() if keep else None
            box.blockSignals(True)
            box.clear()
            box.addItem(_NONE, None)
            for name in names:
                box.addItem(name, name)
            choice = kept if kept in names else default
            box.setCurrentIndex(box.findData(choice) if choice is not None else 0)
            box.blockSignals(False)
        if panel is not None and not keep:
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(2 if len(panel.curves) > HEAT_MAP_FROM else 0)
            self.mode.blockSignals(False)

    def _level_changed(self) -> None:
        self._fill_boxes()
        self.draw()

    def _show_controls(self) -> None:
        top = self.panel() is None
        mode = self.mode.currentIndex()
        shown = {
            "Show": not top,
            "Rows": not top and mode == 0,
            "Columns": not top and mode == 0,
            "Colour by": not top and mode in (0, 1),
            "Average over": not top and mode == 1,
            "Sort by": not top and mode == 2,
        }
        boxes = {"Show": self.mode, "Rows": self.rows_by, "Columns": self.columns_by,
                 "Colour by": self.colour_by, "Average over": self.average_over,
                 "Sort by": self.sort_by}
        for text, visible in shown.items():
            self.labels[text].setVisible(visible)
            boxes[text].setVisible(visible)

    # ------------------------------------------------------------------
    # Drawing

    def _colours(self, panel, name) -> dict | None:
        """The colour of each value of a level, in the order of the sorted
        values; None without a level, or with more values than colours."""
        if name is None:
            return None
        i = list(panel.names).index(name)
        values = sorted({(key if isinstance(key, tuple) else (key,))[i] for key in panel.curves.index},
                        key=str)
        if len(values) > _MOST_COLOURS:
            return None
        return {value: type_color(n) for n, value in enumerate(values)}

    def _value(self, panel, key, name):
        return (key if isinstance(key, tuple) else (key,))[list(panel.names).index(name)]

    def _name(self, panel, key) -> str:
        values = key if isinstance(key, tuple) else (key,)
        return " · ".join(f"{name} {value}" for name, value in zip(panel.names, values))

    def _short(self, panel, key) -> str:
        """The values of the varied levels of a template, as a row of the
        heat map is named."""
        values = key if isinstance(key, tuple) else (key,)
        varied = self._varied(panel) or list(panel.names)
        return " · ".join(str(value) for name, value in zip(panel.names, values) if name in varied)

    def pick(self, text: str) -> None:
        self.picked.setText(text)

    def draw(self) -> None:
        self._show_controls()
        self.plots, self.curves, self.heat_rows = [], {}, []
        self.picked.setText("")
        panel = self.panel()
        if panel is None:
            self.stack.setCurrentIndex(0)
            return
        mode = self.mode.currentIndex()
        if mode == 0:
            self._draw_facets(panel)
        elif mode == 1:
            self._draw_overlay(panel)
        else:
            self._draw_heat(panel)
        self.stack.setCurrentIndex(mode + 1)
        self.set_stale(self.stale)

    def _children(self, panel) -> list:
        """For each row of the panel, the rows of the level below that
        belong to it."""
        k = self.panels.index(panel)
        out = [[] for _ in range(len(panel.curves))]
        if k + 1 < len(self.panels):
            below = self.panels[k + 1]
            for row, parent in enumerate(below.parents or []):
                if parent is not None:
                    out[parent].append(row)
        return out

    def _curve(self, plot, t, values, pen, text) -> pg.PlotDataItem:
        curve = pg.PlotDataItem(t, values, pen=pen)
        curve.setCurveClickable(True, width=8)
        curve.sigClicked.connect(lambda *_, text=text: self.pick(text))
        plot.addItem(curve)
        return curve

    def _draw_facets(self, panel) -> None:
        self.grid.clear()
        rows, columns = self.rows_by.currentData(), self.columns_by.currentData()
        colours = self._colours(panel, self.colour_by.currentData())
        cells = level_facets(panel, rows, columns)
        row_values = list(dict.fromkeys(cell[0] for cell in cells))
        column_values = list(dict.fromkeys(cell[1] for cell in cells))
        children = self._children(panel)
        below = self.panels[self.panels.index(panel) + 1] if self.panels.index(panel) + 1 < len(self.panels) else None
        t = panel.curves.columns.to_numpy()
        # one range for every plot, that of all the curves drawn
        drawn = [panel.curves.to_numpy(dtype=float)]
        if below is not None:
            drawn.append(below.curves.to_numpy(dtype=float))
        finite = np.concatenate([values[np.isfinite(values)] for values in drawn])
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (-1.0, 1.0)
        first = None
        for (row_value, column_value), positions in cells.items():
            i, j = row_values.index(row_value), column_values.index(column_value)
            plot = self.grid.addPlot(row=i, col=j)
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.addLine(x=0, pen=pg.mkPen((120, 120, 120), style=QtCore.Qt.PenStyle.DashLine))
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(40)
            # the values of the axes on the edges of the grid only
            if j > 0:
                plot.getAxis("left").setStyle(showValues=False)
            if i + 1 < len(row_values) and (row_values[i + 1], column_value) in cells:
                plot.getAxis("bottom").setStyle(showValues=False)
            if len(t):
                plot.setXRange(float(t[0]), float(t[-1]), padding=0.02)
            plot.setYRange(low, high, padding=0.05)
            if first is None:
                first = plot
            else:
                # zoomed together; the same range, so the plots stay aligned
                plot.setXLink(first)
                plot.setYLink(first)
            title = " · ".join(str(v) for v in (row_value, column_value) if v is not None)
            plot.setTitle(title, size="9pt")
            for position in positions:
                key = panel.curves.index[position]
                colour = colours[self._value(panel, key, self.colour_by.currentData())] if colours else self.color
                if below is not None:
                    faint = pg.mkColor(colour)
                    faint.setAlpha(70)
                    for child in children[position]:
                        self._curve(plot, below.curves.columns.to_numpy(),
                                    below.curves.iloc[child].to_numpy(dtype=float),
                                    pg.mkPen(faint, width=1), self._name(below, below.curves.index[child]))
                curve = self._curve(plot, t, panel.curves.iloc[position].to_numpy(dtype=float),
                                    pg.mkPen(colour, width=2.2), self._name(panel, key))
                curve.setZValue(5)
                self.curves[self._name(panel, key)] = curve
            self.plots.append(plot)
        self.grid.setMinimumHeight(_FACET_HEIGHT * max(1, len(row_values)))
        restyle(self.grid)

    def _draw_overlay(self, panel) -> None:
        plot = self.overlay.getPlotItem()
        means = self.mean_plot.getPlotItem()
        for item in (plot, means):
            item.clear()
            item.addLine(x=0, pen=pg.mkPen((120, 120, 120), style=QtCore.Qt.PenStyle.DashLine))
            if item.legend is not None:
                item.legend.scene().removeItem(item.legend)
                item.legend = None
        colour_by = self.colour_by.currentData()
        colours = self._colours(panel, colour_by)
        plot.setTitle(f"{panel.title}: {len(panel.curves)}", size="9pt")
        t = panel.curves.columns.to_numpy()
        if colours:
            legend = plot.addLegend(brush=colors().legend)
            for value, colour in colours.items():
                legend.addItem(pg.PlotDataItem(pen=pg.mkPen(colour, width=2)), str(value))
        for position, key in enumerate(panel.curves.index):
            colour = colours[self._value(panel, key, colour_by)] if colours else self.color
            pen = pg.mkColor(colour)
            pen.setAlpha(200)
            self.curves[self._name(panel, key)] = self._curve(
                plot, t, panel.curves.iloc[position].to_numpy(dtype=float), pg.mkPen(pen, width=1.3),
                self._name(panel, key),
            )
        self.plots = [plot, means]
        over = self.average_over.currentData()
        if over is None:
            means.setTitle("Choose a level to average over", size="9pt")
            return
        result = level_means(panel, over)
        means.setTitle(f"Mean ± SEM over {over}", size="9pt")
        means.addLegend(brush=colors().legend)
        # the means that share a colour told apart by their dashes: those
        # of the first level left that does not give the colours
        names = list(result.names)
        styled = next((name for name in names if not colours or name != colour_by), None)
        dashes = {}
        if styled is not None:
            values = sorted({(key if isinstance(key, tuple) else (key,))[names.index(styled)]
                             for key in result.mean.index}, key=str)
            if 1 < len(values) <= len(_DASHES):
                dashes = dict(zip(values, _DASHES))
        for key in result.mean.index:
            mean = result.mean.loc[key].to_numpy(dtype=float)
            sem = np.nan_to_num(result.sem.loc[key].to_numpy(dtype=float))
            values = key if isinstance(key, tuple) else (key,)
            colour = self.color
            if colours and colour_by in names:
                colour = colours[values[names.index(colour_by)]]
            dash = dashes.get(values[names.index(styled)]) if dashes else None
            n = int(result.n.loc[key].max())
            name = (" · ".join(str(v) for v in values) if names else "all") + f" ({n})"
            brush = pg.mkColor(colour)
            brush.setAlpha(50)
            means.addItem(pg.FillBetweenItem(pg.PlotCurveItem(t, mean + sem), pg.PlotCurveItem(t, mean - sem),
                                             brush=brush))
            pen = pg.mkPen(colour, width=2.2, style=dash or QtCore.Qt.PenStyle.SolidLine)
            curve = pg.PlotDataItem(t, mean, pen=pen, name=name)
            means.addItem(curve)
            self.curves["mean " + (" · ".join(str(v) for v in values) if names else "all")] = curve

    def _draw_heat(self, panel) -> None:
        self.heat.clear()
        sort_by = self.sort_by.currentData()
        order, blocks = level_order(panel, [sort_by] if sort_by else [])
        curves = panel.curves
        t = curves.columns.to_numpy()
        values = curves.iloc[order].to_numpy(dtype=float)
        self.heat_rows = [self._name(panel, curves.index[i]) for i in order]
        labels = [self._short(panel, curves.index[i]) for i in order]
        top = self.heat.addPlot(row=0, col=0)
        top.showGrid(x=True, y=True, alpha=0.2)
        top.setMaximumHeight(140)
        top.addLine(x=0, pen=pg.mkPen((120, 120, 120), style=QtCore.Qt.PenStyle.DashLine))
        top.setTitle(f"The mean of each {sort_by}" if sort_by else "The mean", size="9pt")
        colours = self._colours(panel, sort_by) if sort_by else None
        if colours and len(blocks) > 1:
            top.addLegend(brush=colors().legend, offset=(-10, 5))
        for start, stop, value in blocks or [(0, len(order), None)]:
            colour = colours[value] if colours and value is not None else self.color
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(values[start:stop], axis=0)
            top.plot(t, mean, pen=pg.mkPen(colour, width=2),
                     name=str(value) if value is not None else None)
        plot = self.heat.addPlot(row=1, col=0)
        image = pg.ImageItem(axisOrder="row-major")
        image.setColorMap(pg.colormap.get("CET-D1"))
        finite = values[np.isfinite(values)]
        limit = float(np.abs(finite).max()) if finite.size else 1.0
        image.setImage(np.nan_to_num(values), levels=(-limit, limit))
        step = float(t[1] - t[0]) if len(t) > 1 else 1.0
        image.setRect(QtCore.QRectF(float(t[0]) - step / 2, 0.0, step * len(t), float(len(order))))
        plot.addItem(image)
        plot.invertY(True)
        plot.addLine(x=0, pen=pg.mkPen((60, 60, 60), style=QtCore.Qt.PenStyle.DashLine))
        for start, _, _ in blocks[1:]:
            plot.addLine(y=start, pen=pg.mkPen(colors().background, width=3))
        # a name per row while they fit; past that, those of the blocks
        if len(order) <= HEAT_MAP_FROM:
            ticks = [(k + 0.5, name) for k, name in enumerate(labels)]
        elif len(blocks) > 1:
            ticks = [((start + stop) / 2, str(value)) for start, stop, value in blocks]
        else:
            ticks = []
        plot.getAxis("left").setTicks([ticks])
        plot.setLabel("left", f"{len(order)} templates" if len(order) > HEAT_MAP_FROM else "")
        plot.getAxis("bottom").enableAutoSIPrefix(False)
        plot.setLabel("bottom", "Time from the event", units="s")
        # not linked to the means above: pyqtgraph would line them up on
        # the screen, and the names of the rows make the heat map narrower
        if len(t):
            for item in (top, plot):
                item.setXRange(float(t[0]) - step / 2, float(t[-1]) + step / 2, padding=0)
        plot.setYRange(0, len(order), padding=0)
        bar = pg.ColorBarItem(colorMap=pg.colormap.get("CET-D1"), interactive=False,
                              values=(-limit, limit))
        bar.setImageItem(image)
        self.heat.addItem(bar, row=1, col=1)
        # the means above and the heat map on the same times: their left
        # axes as wide as the names of the rows
        metrics = QtGui.QFontMetrics(QtWidgets.QApplication.font())
        width = max([metrics.horizontalAdvance(name) for _, name in ticks] + [30]) + 24
        for item in (top, plot):
            item.getAxis("left").setWidth(min(width, 240))
        image.mouseClickEvent = lambda event: self._heat_clicked(event)
        self.plots = [top, plot]
        restyle(self.heat)

    def _heat_clicked(self, event) -> None:
        row = int(event.pos().y())
        if 0 <= row < len(self.heat_rows):
            self.pick(self.heat_rows[row])

    def set_stale(self, stale: bool) -> None:
        self.stale = stale
        for plot in self.plots:
            plot.setOpacity(STALE_OPACITY if stale else 1.0)


class ErtView(QtWidgets.QWidget):
    """The event-related transients (ERTs): the mean and its spread per event type,
    the traces of one type as a heat map (one row per event), the mean
    of one type per recording, or the mean and its spread of one type in
    each group of a recording level (each session, say).

    A mean is over the events, or over the means of units (recordings,
    or the values of a recording level such as subjects), each unit
    counted once (``ert_summary``, ``behapy.events.mean_erts``); its
    spread is the standard error or the standard deviation across them.

    Two more choices show the windows of the event types on a panel per
    type (``WindowPanels``), where they are set: "Windows on the means",
    a curve per group of the level chosen, each the mean over the unit
    chosen, with the mean of every group dashed; and "Windows on the
    heat maps", a row per unit (per event, per recording, or per subject
    in each group, say), sorted by the groups with a line between them.
    "Only" keeps the recordings of some values of their levels in these
    panels, which changes nothing of the runs.

    ``set_erts(erts, fs, wide=...)`` shows the traces of
    ``extract_erts``: the panels show those cut wider than the windows
    when they are given. ``set_stale(text)`` greys them out with the
    reason when they are out of date. The panels are those of the types
    checked in the form of the ERTs (``set_checks``); with none, and
    before a run, a hint takes the place of the empty plots.

    Signals:
        recording_changed: The windows that the trace of a recording
            should show changed (``recording_windows``).
    """

    recording_changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.erts = None
        self.wide = None
        self.fs = None
        self.summary = None
        self.mean_curves: dict = {}
        self.recording_curves: dict = {}
        self.group_curves: dict = {}
        # the summaries made, by (unit, by), and the recording levels
        # with more than one value
        self._summaries: dict = {}
        self._varied: list = []
        # the summaries of the panels, by (unit, by, only), and whether
        # their units and groups were chosen for them
        self._window_summaries: dict = {}
        self._window_defaults = False
        self._in_windows = False
        self.show = QtWidgets.QComboBox()
        self.show.addItems(_SHOWS)
        self.show.currentIndexChanged.connect(self._shown)
        self.event_type = QtWidgets.QComboBox()
        self.event_type.setToolTip(
            "The event type of the heat map, of the means per recording and of the means per group"
        )
        self.event_type.currentIndexChanged.connect(lambda _: self._draw_type())
        self.event_type.currentIndexChanged.connect(lambda _: self._draw_groups())
        self.unit = QtWidgets.QComboBox()
        self.unit.setToolTip(
            "What a mean is taken over: the events, or the means of each recording or of each "
            "subject (or another recording level), each counted once"
        )
        self.unit.currentIndexChanged.connect(lambda _: self._unit_changed())
        self.group_by = QtWidgets.QComboBox()
        self.group_by.setToolTip("The recording level whose values make the groups")
        self.group_by.currentIndexChanged.connect(lambda _: self._draw_groups())
        self.spread = QtWidgets.QComboBox()
        for text, column in _SPREADS.items():
            self.spread.addItem(text, column)
        self.spread.setToolTip(
            "The band around a mean: the standard error, or the standard deviation, across "
            "what the mean is taken over"
        )
        self.spread.currentIndexChanged.connect(lambda _: self._draw_means())
        self.spread.currentIndexChanged.connect(lambda _: self._draw_groups())
        self.spread.currentIndexChanged.connect(lambda _: self._draw_windows())
        self.group_by.currentIndexChanged.connect(lambda _: self._draw_windows())
        # the recordings of the panels: the values kept of each level
        self.only = QtWidgets.QToolButton()
        self.only.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.only.setToolTip(
            "The recordings whose traces and events the panels show, by the values of their "
            "levels; the runs take every recording"
        )
        self.only_menu = QtWidgets.QMenu(self.only)
        self.only.setMenu(self.only_menu)
        self.only_actions: dict = {}
        self.only.setText("every recording")
        self.panels = WindowPanels()
        self.panels.recording_changed.connect(self.recording_changed.emit)
        self.types = QtWidgets.QListWidget()
        self.types.setToolTip("The event types whose mean is drawn")
        self.types.setMaximumWidth(220)
        self.types.itemChanged.connect(lambda _: self._draw_means())
        self.info = QtWidgets.QLabel(NO_ERTS)
        self.info.setWordWrap(True)
        # what is shown instead of the plots while there are no traces
        self.hint = QtWidgets.QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.hint.setContentsMargins(24, 24, 24, 24)
        self.checks = None
        self._panel_types = None
        self.stale = _stale_label()
        self.stale_text = None

        self.mean_plot = _plot_widget("Mean")
        self.mean_plot.getPlotItem().addLegend(brush=colors().legend)
        self.heatmap = pg.GraphicsLayoutWidget()
        self.heatmap.setBackground(colors().background)
        self.heatmap_plot = self.heatmap.addPlot()
        self.heatmap_plot.setLabel("bottom", "Time from the event", units="s")
        self.heatmap_plot.setLabel("left", "Event")
        self.heatmap_plot.getAxis("left").setWidth(AXIS_WIDTH)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.heatmap_plot.addItem(self.image)
        self.colorbar = pg.ColorBarItem(colorMap=pg.colormap.get("CET-D1"), interactive=False)
        self.colorbar.setImageItem(self.image, insert_in=self.heatmap_plot)
        restyle(self.heatmap)
        self.recording_plot = _plot_widget("Mean")
        self.recording_plot.getPlotItem().addLegend(brush=colors().legend)
        self.group_plot = _plot_widget("Mean")
        self.group_plot.getPlotItem().addLegend(brush=colors().legend)
        self.stack = QtWidgets.QStackedWidget()
        for widget in (
            self.mean_plot, self.heatmap, self.recording_plot, self.group_plot, self.panels, self.hint,
        ):
            self.stack.addWidget(widget)

        self.type_label = QtWidgets.QLabel("Type")
        self.unit_label = QtWidgets.QLabel("Mean over")
        self.group_label = QtWidgets.QLabel("Groups by")
        self.band_label = QtWidgets.QLabel("Band")
        self.only_label = QtWidgets.QLabel("Only")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Show"))
        row.addWidget(self.show, 1)
        row.addWidget(self.type_label)
        row.addWidget(self.event_type, 1)
        means = QtWidgets.QHBoxLayout()
        means.addWidget(self.unit_label)
        means.addWidget(self.unit, 1)
        means.addWidget(self.group_label)
        means.addWidget(self.group_by, 1)
        means.addWidget(self.only_label)
        means.addWidget(self.only)
        means.addWidget(self.band_label)
        means.addWidget(self.spread)
        body = QtWidgets.QHBoxLayout()
        body.addWidget(self.types)
        body.addWidget(self.stack, 1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        layout.addLayout(means)
        layout.addWidget(self.stale)
        layout.addWidget(self.info)
        layout.addLayout(body, 1)
        self._fill_levels([])
        self._shown()

    def set_stale(self, text: str | None) -> None:
        """Grey out the traces and say why, when ``text``; or show them as
        they are."""
        self.stale_text = text or None
        plots = (
            self.mean_plot.getPlotItem(), self.heatmap_plot, self.recording_plot.getPlotItem(),
            self.group_plot.getPlotItem(),
        )
        _show_stale(self.stale, plots, self.stale_text)
        self.panels.set_stale(bool(self.stale_text))

    def windows_mode(self) -> str | None:
        """The mode of the panels shown ("means" or "heat maps"), or None
        when the windows are not shown."""
        return _WINDOWS.get(self.show.currentIndex())

    def show_windows(self) -> None:
        """Show the windows on the panels, on the means unless they are
        shown already."""
        if self.windows_mode() is None:
            self.show.setCurrentIndex(4)

    def set_checks(self, checks) -> None:
        """The types of the panels and their windows: the ``TypeChecks``
        of the traces."""
        if self.checks is not None:
            self.checks.changed.disconnect(self._checks_changed)
        self.checks = checks
        self.panels.set_checks(checks)
        checks.changed.connect(self._checks_changed)
        self._checks_changed()

    def _checks_changed(self) -> None:
        """The types checked changed, or their windows: the panels of
        the types newly checked are drawn, and the hint follows."""
        self.hint.setText(self.hint_text())
        types = self.panels.rows()
        if types != self._panel_types:
            self._panel_types = types
            self._draw_windows()
        self._page()

    def hint_text(self) -> str:
        """What the view shows instead of its plots while it has no
        traces to show."""
        if self.checks is not None and not self.checks.windows.types():
            return NO_TYPES
        if self.checks is not None and not self.checks.checked():
            return f"{CHECK_TYPES}, in the table of the form beside, then run the ERTs."
        return "Run the ERTs to see them here."

    def recording_windows(self) -> dict | None:
        """The windows that the trace of a recording shows: those of the
        panels while they are shown with "Show on the recording"
        checked; None otherwise."""
        if self.windows_mode() is not None and self.panels.on_recording.isChecked():
            return self.panels.windows_shown()
        return None

    def _page(self) -> None:
        """The page of the choice of Show: its plot, the panels, or the
        hint while there are no traces to plot."""
        index = self.show.currentIndex()
        empty = self.erts is None or self.fs is None
        if _WINDOWS.get(index) is None and empty:
            self.stack.setCurrentWidget(self.hint)
        else:
            self.stack.setCurrentIndex(min(index, 4))
        self.types.setVisible(index == 0 and not empty)

    def _shown(self, *_) -> None:
        index = self.show.currentIndex()
        mode = _WINDOWS.get(index)
        self._page()
        self.type_label.setVisible(mode is None)
        self.event_type.setVisible(mode is None)
        self.event_type.setEnabled(index != 0)
        self.unit_label.setText("Rows" if mode == "heat maps" else "Mean over")
        self.group_label.setText(
            {"means": "Curves per", "heat maps": "Sorted by"}.get(mode, "Groups by")
        )
        self.unit.setEnabled(index in (0, 3, 4, 5))
        self.spread.setEnabled(index in (0, 3, 4))
        self.group_by.setEnabled(index in (3, 4, 5))
        for widget in (self.only_label, self.only):
            widget.setVisible(mode is not None)
        if mode is not None:
            self._choose_window_defaults()
            self._fill_groups()
            self.panels.set_mode(mode)
            self._draw_windows()
        if (mode is not None) != self._in_windows:
            self._in_windows = mode is not None
            self.recording_changed.emit()

    def _choose_window_defaults(self) -> None:
        """The first time the panels show traces: the means over the
        subjects, a curve per session when they vary, else per the first
        level that varies."""
        if self._window_defaults or self.erts is None:
            return
        self._window_defaults = True
        for level in ("subject", _RECORDING):
            index = self.unit.findData(level)
            if index >= 0:
                self.unit.blockSignals(True)
                self.unit.setCurrentIndex(index)
                self.unit.blockSignals(False)
                break
        self._fill_groups()
        # the levels that vary come first, then none
        self.group_by.blockSignals(True)
        self.group_by.setCurrentIndex(max(self.group_by.findData("session"), 0))
        self.group_by.blockSignals(False)

    def clear(self) -> None:
        self.erts = self.summary = self.fs = self.wide = None
        self._summaries = {}
        self._window_summaries = {}
        self._fill_only(None)
        self.types.clear()
        self.event_type.clear()
        self._fill_levels([])
        self._draw_means()
        self._draw_type()
        self._draw_groups()
        self._draw_windows()
        self.info.setText(NO_ERTS)
        self._page()

    def _fill_levels(self, varied: list) -> None:
        """The choices of the units and of the groups: the recording
        levels with more than one value; the choices made stay when they
        can."""
        unit = self.unit.currentData()
        self.unit.blockSignals(True)
        self.unit.clear()
        self.unit.addItem("events", None)
        if varied:
            self.unit.addItem("recordings", _RECORDING)
        for level in varied:
            self.unit.addItem(_unit_word(level), level)
        index = self.unit.findData(unit)
        self.unit.setCurrentIndex(max(index, 0))
        self.unit.blockSignals(False)
        self._varied = list(varied)
        self._fill_groups()

    def _fill_groups(self) -> None:
        """The choices of the groups: the recording levels with more than
        one value but that of the unit, and, on the panels of the windows,
        none (one curve, or the rows of the heat maps in their order)."""
        group = self.group_by.currentData()
        unit = self.unit.currentData()
        self.group_by.blockSignals(True)
        self.group_by.clear()
        for level in self._varied:
            if level != unit:
                self.group_by.addItem(level, level)
        mode = self.windows_mode()
        if mode is not None:
            self.group_by.addItem("their levels" if mode == "heat maps" else "none: one curve", _NO_GROUP)
        index = self.group_by.findData(group)
        if index < 0:
            index = self.group_by.findData("session")
        self.group_by.setCurrentIndex(max(index, 0))
        self.group_by.blockSignals(False)

    def _unit_changed(self) -> None:
        self._fill_groups()
        self._draw_means()
        self._draw_groups()
        self._draw_windows()

    def group_level(self) -> str | None:
        """The recording level of the groups chosen; None for none."""
        return self.group_by.currentData() or None

    def unit_levels(self, by=()) -> list | None:
        """The recording levels of the unit chosen, with the groups of
        ``by``; None for the events."""
        unit = self.unit.currentData()
        if unit is None:
            return None
        if unit == _RECORDING:
            return [name for name in _LEVELS if name not in by]
        return [unit]

    def summary_by(self, by=()) -> pd.DataFrame:
        """``ert_summary`` of the traces, over the unit chosen, in the
        groups of ``by``."""
        by = tuple(by)
        unit = self.unit_levels(by)
        key = (None if unit is None else tuple(unit), by)
        if key not in self._summaries:
            self._summaries[key] = ert_summary(self.erts, self.fs, unit=unit, by=by)
        return self._summaries[key]

    def set_erts(self, erts: pd.DataFrame, fs: float, wide: pd.DataFrame | None = None) -> None:
        """Show the traces of ``extract_erts``, taken at ``fs`` Hz; the
        panels of the windows show ``wide``, the same traces cut wider
        than their windows, when it is given."""
        self.erts = erts
        self.wide = wide
        self.fs = fs
        self._summaries = {}
        self._window_summaries = {}
        recordings = erts.index.droplevel(
            [name for name in erts.index.names if name not in _LEVELS]
        ).unique() if len(erts) else pd.MultiIndex.from_tuples([], names=list(_LEVELS))
        self._fill_levels([
            name for name in _LEVELS
            if name in recordings.names and recordings.get_level_values(name).nunique() > 1
        ])
        self._fill_only(recordings if len(erts) else None)
        if self.windows_mode() is not None:
            self._choose_window_defaults()
        self.summary = self.summary_by()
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
            if types else "The ERTs hold no event."
        )
        self._draw_means()
        self._draw_type()
        self._draw_groups()
        self._draw_windows()
        self._page()

    def refresh_colors(self) -> None:
        """Draw the curves again in the colours of the mode of the app."""
        self._draw_means()
        self._draw_type()
        self._draw_groups()
        self.panels.refresh_colors()
        self._draw_windows()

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
        if self.erts is None:
            return
        self.summary = self.summary_by()
        types = [self.types.item(i).text() for i in range(self.types.count())]
        checked = self.checked_types()
        for n, name in enumerate(types):
            if name not in checked:
                continue
            of_type = self.summary.xs(name, level="event_id")
            self.mean_curves[name] = self._mean_curve(plot, of_type, type_color(n), name)

    def _mean_curve(self, plot, rows: pd.DataFrame, color: str, name: str) -> tuple:
        """Draw a mean with its band, named with the number of what it
        is over; gives (curve, band)."""
        t = rows.index.to_numpy()
        mean = rows["mean"].to_numpy()
        spread = np.nan_to_num(rows[self.spread.currentData() or "sem"].to_numpy())
        n = int(rows["n"].max()) if len(rows) else 0
        word = _unit_word(self.unit.currentData(), n)
        curve = plot.plot(t, mean, pen=pg.mkPen(color, width=2), name=f"{name} (n={n} {word})")
        # curves that are not drawn: the edges of the band
        upper = pg.PlotCurveItem(t, mean + spread)
        lower = pg.PlotCurveItem(t, mean - spread)
        brush = pg.mkColor(color)
        brush.setAlpha(60)
        fill = pg.FillBetweenItem(upper, lower, brush=brush)
        plot.addItem(fill)
        return curve, fill

    def _draw_groups(self) -> None:
        """The mean of the type chosen in each group of the level chosen."""
        plot = self.group_plot.getPlotItem()
        for curve, fill in self.group_curves.values():
            plot.removeItem(curve)
            plot.removeItem(fill)
        self.group_curves = {}
        plot.setTitle(None)
        name = self.event_type.currentText()
        level = self.group_by.currentData()
        if self.erts is None or not name:
            return
        if level is None:
            plot.setTitle("No recording level has more than one value to group by", size="9pt")
            return
        if level == _NO_GROUP:
            rows = self.summary_by()
            rows = rows[rows.index.get_level_values("event_id") == name].droplevel("event_id")
            self.group_curves["all"] = self._mean_curve(plot, rows, type_color(0), "all")
            plot.setTitle(name, size="9pt")
            return
        summary = self.summary_by((level,))
        of_type = summary[summary.index.get_level_values("event_id") == name].droplevel("event_id")
        groups = list(dict.fromkeys(of_type.index.get_level_values(level)))
        for n, group in enumerate(groups):
            rows = of_type.xs(group, level=level)
            self.group_curves[group] = self._mean_curve(plot, rows, type_color(n), f"{level} {group}")
        plot.setTitle(f"{name} by {level}", size="9pt")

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


    # ------------------------------------------------------------------
    # The panels of the windows

    def _fill_only(self, recordings) -> None:
        """The values of the levels of the recordings that "Only" can
        keep; those left out before stay left out."""
        left_out = {key for key, action in self.only_actions.items() if not action.isChecked()}
        self.only_menu.clear()
        self.only_actions = {}
        varied = [] if recordings is None else [
            name for name in _LEVELS
            if name in recordings.names and recordings.get_level_values(name).nunique() > 1
        ]
        for level in varied:
            self.only_menu.addSection(level)
            for value in sorted(set(recordings.get_level_values(level)), key=str):
                action = self.only_menu.addAction(f"{level} {value}")
                action.setCheckable(True)
                action.setChecked((level, value) not in left_out)
                action.toggled.connect(lambda _: self._only_changed())
                self.only_actions[(level, value)] = action
        self.only.setEnabled(bool(varied))
        self._only_changed(draw=False)

    def only_value(self) -> dict | None:
        """The values kept of each recording level in which some are left
        out, as ``only_recordings`` takes them; None for every
        recording."""
        kept, left = {}, set()
        for (level, value), action in self.only_actions.items():
            kept.setdefault(level, [])
            if action.isChecked():
                kept[level].append(value)
            else:
                left.add(level)
        only = {level: values for level, values in kept.items() if level in left}
        return only or None

    def set_only(self, only: dict | None) -> None:
        """Keep the recordings of these values of their levels in the
        panels; None keeps every recording."""
        for (level, value), action in self.only_actions.items():
            action.blockSignals(True)
            action.setChecked(only is None or level not in only or value in list(only[level]))
            action.blockSignals(False)
        self._only_changed()

    def _only_changed(self, draw: bool = True) -> None:
        only = self.only_value()
        if only is None:
            self.only.setText("every recording")
        else:
            self.only.setText("; ".join(
                f"{level} {', '.join(str(v) for v in values) or 'none'}" for level, values in only.items()
            ))
        self.panels.set_only(only)
        if draw:
            self._draw_windows()

    def _window_erts(self) -> pd.DataFrame | None:
        """The traces of the panels: those cut wider when they are given,
        of the recordings kept by "Only"."""
        erts = self.wide if self.wide is not None else self.erts
        if erts is None:
            return None
        return only_recordings(erts, self.only_value())

    def window_summary(self, by=()) -> pd.DataFrame:
        """``ert_summary`` of the traces of the panels, over the unit
        chosen, in the groups of ``by``."""
        by = tuple(by)
        unit = self.unit_levels(by)
        only = self.only_value()
        key = (
            None if unit is None else tuple(unit), by,
            None if only is None else tuple((k, tuple(v)) for k, v in sorted(only.items())),
        )
        if key not in self._window_summaries:
            self._window_summaries[key] = ert_summary(self._window_erts(), self.fs, unit=unit, by=by)
        return self._window_summaries[key]

    def _recordings_text(self, erts: pd.DataFrame) -> str:
        """"4 subjects × 6 sessions": the levels of the traces with more
        than one value."""
        recordings = erts.index.droplevel(
            [name for name in erts.index.names if name not in _LEVELS]
        ).unique()
        parts = [
            f"{recordings.get_level_values(name).nunique()} {name}s" for name in _LEVELS
            if name in recordings.names and recordings.get_level_values(name).nunique() > 1
        ]
        return " × ".join(parts) or "One recording"

    def _draw_windows(self) -> None:
        """Give the panels of the windows their curves or their heat
        maps."""
        mode = self.windows_mode()
        if mode is None:
            return
        erts = self._window_erts()
        drag = (
            "Drag a window's edges, or inside it; double-click a panel for the window of all "
            "types."
        )
        if erts is None or self.fs is None or not len(erts):
            self.panels.set_curves({})
            self.panels.set_heat({})
            what = "No ERTs yet: run the ERTs to see them here."
            if erts is not None:
                what = "No traces of the recordings chosen."
            self.panels.info.setText(f"{what} {drag}")
            return
        # the types of the panels only: those checked
        shown = set(self.panels.rows())
        types = sorted(set(erts.index.get_level_values("event_id")) & shown)
        group = self.group_level()
        unit = self.unit.currentData()
        recordings = self._recordings_text(erts)
        if mode == "means":
            self._draw_window_means(types, group, unit, recordings, drag)
        else:
            self._draw_window_heat(erts, types, group, unit, recordings, drag)

    def _draw_window_means(self, types, group, unit, recordings, drag) -> None:
        spread = self.spread.currentData() or "sem"
        summary = self.window_summary((group,) if group else ())
        every = self.window_summary() if group else summary
        palette = {name: type_color(n) for n, name in enumerate(types)}
        groups = list(dict.fromkeys(summary.index.get_level_values(group))) if group else []
        shades = dict(zip(groups, sequence_colors(len(groups))))
        ink = colors().ink
        curves = {}
        for name in types:
            of_type = summary[summary.index.get_level_values("event_id") == name].droplevel("event_id")
            if group:
                lines = []
                for value in dict.fromkeys(of_type.index.get_level_values(group)):
                    rows = of_type.xs(value, level=group)
                    lines.append(Curve(
                        f"{group} {value}", rows.index.to_numpy(dtype=float),
                        rows["mean"].to_numpy(dtype=float), rows[spread].to_numpy(dtype=float),
                        shades[value],
                    ))
                rows = every[every.index.get_level_values("event_id") == name].droplevel("event_id")
                lines.append(Curve(
                    f"every {group}", rows.index.to_numpy(dtype=float),
                    rows["mean"].to_numpy(dtype=float), None, ink, dashed=True,
                ))
            else:
                lines = [Curve(
                    name, of_type.index.to_numpy(dtype=float), of_type["mean"].to_numpy(dtype=float),
                    of_type[spread].to_numpy(dtype=float), palette[name],
                )]
            curves[name] = lines
        over = {None: "events", _RECORDING: "recording means"}.get(unit, f"{unit} means")
        if group:
            legend = [(f"{group} {value}", shades[value], False) for value in groups]
            legend.append((f"every {group}", ink, True))
            title = f"Curves per {group}"
            text = (
                f"{recordings}. A curve per {group}, each the mean of the {over}; dashed: "
                f"every {group} together."
            )
        else:
            legend, title = [], ""
            text = f"{recordings}. The mean of the {over}, with its {self.spread.currentText()}."
        self.panels.set_curves(curves, legend, title)
        self.panels.info.setText(
            f"{text} {drag} The strip under each panel: the other events around those of the type."
        )

    def _draw_window_heat(self, erts, types, group, unit, recordings, drag) -> None:
        heat = {}
        for name in types:
            try:
                if unit is None:
                    matrix = ert_matrix(erts, name, self.fs)
                    if group:
                        codes, _ = pd.factorize(matrix.index.get_level_values(group), sort=True)
                        matrix = matrix.iloc[np.argsort(codes, kind="stable")]
                else:
                    levels = None if unit == _RECORDING else [unit] + ([group] if group else [])
                    matrix = ert_unit_means(
                        erts, name, self.fs, unit=levels, order=[group] if group else None
                    )
            except KeyError:
                continue
            heat[name] = HeatRows(
                matrix.to_numpy(dtype=float), matrix.columns.to_numpy(dtype=float),
                *_row_ticks(matrix.index, group),
            )
        row = {None: "event", _RECORDING: "recording"}.get(unit, unit)
        if unit is None:
            what = "A row per event, its trace"
        elif unit == _RECORDING:
            what = "A row per recording, its mean trace; nothing is averaged across recordings"
        else:
            what = f"A row per {unit}{f' in each {group}' if group else ''}, the mean of its events"
        lines = f" Lines between the {group}s." if group else ""
        self.panels.set_heat(
            heat,
            f"<b>Rows</b>: each {row}{f', by {group}' if group else ''}. Blue below 0, red above, "
            "on the scale of each panel.",
        )
        self.panels.info.setText(f"{recordings}. {what}.{lines} {drag}")


def _row_ticks(index: pd.Index, group: str | None) -> tuple:
    """The labels of the rows of a heat map and the rows that start a
    group: one label per group, at its middle; or, without groups and
    with few rows, one per row."""
    n = len(index)
    if group:
        values = list(index.get_level_values(group))
        starts = [0] + [i for i in range(1, n) if values[i] != values[i - 1]]
        ends = starts[1:] + [n]
        ticks = []
        for a, b in zip(starts, ends):
            value = str(values[a])
            text = f"{group[:3]} {value}" if value.isdigit() else value
            ticks.append(((a + b) / 2, text))
        return ticks, starts[1:]
    if n <= 24:
        return [(i + 0.5, _row_name(key)) for i, key in enumerate(index)], []
    return [], []


class TemplateView(QtWidgets.QWidget):
    """The templates of a fit and the tables of the fit.

    On top, the templates of all recordings: one curve per checked event
    type (``template_top``), with the standard error across the
    templates of the recordings or groups when the fit has none of all
    recordings. Its Level box (``LevelView``) draws instead one level of
    the fit, for the selected type, as small multiples, as curves by
    colour beside their means, or as a heat map; a fit whose groups were
    each fitted alone opens on them. Beside it, a panel per level of the fit
    (``template_panels``) with the templates of the selected type, from
    the groups of the top level down to the recordings; a dashed curve is
    the template they belong to, and a click on a curve picks it, so that
    what it pools is drawn darker in the panels to its right. Below, the
    events placed and skipped per recording, the scales of the events of
    the selected type with their distribution, and what the fit used.

    ``set_tables(tables, info, order=)`` shows the tables of a
    ``TemplateRecipe`` (``templates``, ``intercepts``, ``n_events``,
    ``n_unmatched``, ``scales`` with ``per_event``, and the
    ``group_templates_<k>`` of a shrunk fit) and a dict about the fit;
    ``set_stale(text)`` greys them out with the reason when they are out
    of date.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tables: dict = {}
        self.order: list = []
        self.top = None
        self.top_curves: dict = {}
        self.panels: list = []
        self.panel_plots: list = []
        self.panel_curves: list = []
        self.references: list = []
        self.picks: list = []
        self.types = QtWidgets.QListWidget()
        self.types.setToolTip(
            "Checked: drawn on top. Selected: drawn in the panels of the levels, "
            "and its scales in the table below"
        )
        self.types.setMaximumWidth(150)
        self.types.setMinimumWidth(90)
        self.types.itemChanged.connect(lambda _: self._draw_top())
        self.types.currentRowChanged.connect(lambda _: self._type_changed())
        self.info = QtWidgets.QLabel("No templates yet: run the templates.")
        self.info.setWordWrap(True)
        self.stale = _stale_label()
        self.stale_text = None
        self.top_plot = _plot_widget("Template")
        self.top_plot.getPlotItem().setTitle("All recordings", size="9pt")
        self.top_plot.setMinimumWidth(200)
        # in seconds and in the units of the data, as in the panels beside it
        self.top_plot.getPlotItem().getAxis("bottom").enableAutoSIPrefix(False)
        self.top_plot.getPlotItem().getAxis("left").enableAutoSIPrefix(False)
        # the plot on top, or a level of the fit picked in its Level box
        self.level_view = LevelView(self.top_plot)
        # the panels of the levels scroll sideways when they do not fit
        self.levels_inner = QtWidgets.QWidget()
        self.levels_layout = QtWidgets.QHBoxLayout(self.levels_inner)
        self.levels_layout.setContentsMargins(0, 0, 0, 0)
        self.levels_layout.setSpacing(0)
        self.levels = QtWidgets.QScrollArea()
        self.levels.setWidgetResizable(True)
        self.levels.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.levels.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.levels.setWidget(self.levels_inner)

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

        plots = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        plots.setChildrenCollapsible(False)
        plots.addWidget(self.types)
        plots.addWidget(self.level_view)
        plots.addWidget(self.levels)
        plots.setStretchFactor(1, 2)
        plots.setStretchFactor(2, 3)
        plots.setSizes([110, 320, 480])
        top = QtWidgets.QWidget()
        top_layout = QtWidgets.QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.addWidget(self.stale)
        top_layout.addWidget(self.info)
        top_layout.addWidget(plots, 1)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(top)
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([420, 150])
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(split)

    def clear(self) -> None:
        self.set_tables({}, None)
        self.info.setText("No templates yet: run the templates.")

    def set_stale(self, text: str | None) -> None:
        """Grey out the templates and say why, when ``text``; or show them
        as they are."""
        self.stale_text = text or None
        plots = [self.top_plot.getPlotItem(), self.histogram.getPlotItem()]
        plots += [widget.getPlotItem() for widget in self.panel_plots]
        _show_stale(self.stale, plots, self.stale_text)
        self.level_view.set_stale(bool(self.stale_text))

    def set_tables(self, tables: dict, info: dict | None = None, *, order=None) -> None:
        """Show the tables of a fit.

        Args:
            tables: The tables of a ``TemplateRecipe``.
            info: What the fit holds besides its tables, or None.
            order: The event types whose places give the colours, as in
                the trace of a recording; the types of the templates
                when None.
        """
        self.tables = dict(tables)
        templates = tables.get("templates")
        types = (
            sorted(set(templates.index.get_level_values("event_id")))
            if templates is not None and len(templates) else []
        )
        self.order = list(order) if order is not None else list(types)
        self.order += [name for name in types if name not in self.order]
        self.top = template_top(self.tables) if types else None
        self.types.blockSignals(True)
        self.types.clear()
        for name in types:
            item = QtWidgets.QListWidgetItem(name)
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.CheckState.Checked)
            item.setIcon(self._swatch(name))
            self.types.addItem(item)
        if types:
            self.types.setCurrentRow(0)
            # the names whole, if they are not long
            self.types.setMinimumWidth(min(150, self.types.sizeHintForColumn(0) + 12))
        self.types.blockSignals(False)
        n_events = tables.get("n_events")
        self.n_events.set_frame(n_events)
        self.n_unmatched.set_frame(tables.get("n_unmatched"))
        self.fit_tree.clear()
        if info:
            self.fit_tree.add_root("The fit", info, expand=2)
        if templates is not None:
            total = int(n_events.to_numpy().sum()) if n_events is not None else 0
            self.info.setText(
                f"Templates of {len(types)} event types from {total} events; {self._top_text()}"
                + ("" if "scales" in tables else " The scales of the events were not fitted.")
            )
        self.top_plot.getPlotItem().setTitle(self._top_title(), size="9pt")
        self._type_changed()

    def _top_of_fit(self) -> tuple | None:
        """What the top of the fit is a mean of: (the number of templates,
        "recordings" or "groups"); None when it is one template, of all
        recordings or the root of a shrunk fit, and "root" for the latter."""
        groups = group_template_tables(self.tables)
        # the root of a shrunk fit, unless it has groups: then the last
        # table is that of its groups
        if groups and not [n for n in groups[-1].index.names if n not in ("event_id", "offset")]:
            return "root"
        templates = groups[-1] if groups else self.tables["templates"]
        names = [n for n in templates.index.names if n not in ("event_id", "offset")]
        if not names:
            return None
        n = templates.index.droplevel(["event_id", "offset"]).nunique()
        recordings = "intercepts" in self.tables and names == list(self.tables["intercepts"].index.names)
        return n, "recordings" if recordings else "groups"

    def _top_text(self) -> str:
        top = self._top_of_fit()
        if top == "root":
            return ("on top, the template of all recordings that the groups are pulled "
                    "towards.")
        if top is None:
            return "on top, the template of all recordings."
        return f"on top, the mean ± SEM of the templates of the {top[0]} {top[1]}."

    def _top_title(self) -> str:
        top = self._top_of_fit() if "templates" in self.tables else None
        if top is None or top == "root":
            return "All recordings"
        return f"Mean ± SEM of the {top[0]} {top[1]}"

    def _swatch(self, name: str) -> QtGui.QIcon:
        pixmap = QtGui.QPixmap(12, 12)
        pixmap.fill(QtGui.QColor(self.color(name)))
        return QtGui.QIcon(pixmap)

    def color(self, name: str) -> str:
        """The colour of an event type."""
        return type_color(self.order.index(name)) if name in self.order else _PALETTE[-1]

    def refresh_colors(self) -> None:
        """Draw the curves again in the colours of the mode of the app."""
        for i in range(self.types.count()):
            item = self.types.item(i)
            item.setIcon(self._swatch(item.text()))
        self._draw_top()
        self._style_panels()
        self._show_scales()
        self.level_view.color = self.color(self.selected_type())
        self.level_view.draw()

    def checked_types(self) -> list:
        return [
            self.types.item(i).text() for i in range(self.types.count())
            if self.types.item(i).checkState() == QtCore.Qt.CheckState.Checked
        ]

    def selected_type(self) -> str:
        item = self.types.currentItem()
        return item.text() if item is not None else ""

    def _draw_top(self) -> None:
        plot = self.top_plot.getPlotItem()
        for curve, fill in self.top_curves.values():
            plot.removeItem(curve)
            if fill is not None:
                plot.removeItem(fill)
        self.top_curves = {}
        if self.top is None:
            return
        selected = self.selected_type()
        for name in self.checked_types():
            of_type = self.top.xs(name, level="event_id")
            t = of_type.index.to_numpy()
            mean = of_type["mean"].to_numpy()
            color = self.color(name)
            # the type of the panels stands out
            curve = pg.PlotDataItem(t, mean, pen=pg.mkPen(color, width=3 if name == selected else 1.6))
            curve.setZValue(2 if name == selected else 1)
            curve.setCurveClickable(True, width=8)
            curve.sigClicked.connect(lambda *_, name=name: self._select(name))
            plot.addItem(curve)
            fill = None
            sem = of_type["sem"].to_numpy()
            if np.isfinite(sem).any():
                sem = np.nan_to_num(sem)
                brush = pg.mkColor(color)
                brush.setAlpha(60)
                fill = pg.FillBetweenItem(
                    pg.PlotCurveItem(t, mean + sem), pg.PlotCurveItem(t, mean - sem), brush=brush
                )
                plot.addItem(fill)
            self.top_curves[name] = (curve, fill)
        if len(self.top):
            t = self.top.index.get_level_values("offset_s")
            plot.setXRange(float(t.min()), float(t.max()), padding=0.02)

    def _select(self, name: str) -> None:
        items = self.types.findItems(name, QtCore.Qt.MatchFlag.MatchExactly)
        if items:
            self.types.setCurrentItem(items[0])

    def _type_changed(self) -> None:
        name = self.selected_type()
        self.panels = template_panels(self.tables, name) if name else []
        self.picks = [None] * len(self.panels)
        self._build_panels()
        self._draw_top()
        self._show_scales()
        self.level_view.set_panels(self.panels, self.color(name), start=self._start_level())

    def _start_level(self) -> int | None:
        """The level the Level box opens on: the groups of a fit whose top
        is their mean (``Group``, or ``Shrink`` with groups), as they were
        fitted each alone; otherwise the top."""
        if not self.panels or self._top_of_fit() in (None, "root"):
            return None
        return None if self.panels[0].title == "recording" else 0

    def _build_panels(self) -> None:
        while self.levels_layout.count():
            widget = self.levels_layout.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()
        self.panel_plots, self.panel_curves, self.references = [], [], []
        name = self.selected_type()
        for i, panel in enumerate(self.panels):
            widget = pg.PlotWidget(background=colors().background)
            plot = widget.getPlotItem()
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.setTitle(f"{panel.title}: {len(panel.curves)}", size="9pt")
            # the time in seconds, without a label: that of the plot on
            # top; the values of the shared y axis in the first panel only
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.setLabel("bottom", "s")
            left = plot.getAxis("left")
            if self.panel_plots:
                left.setStyle(showValues=False)
                left.setWidth(6)
                widget.setMinimumWidth(130)
            else:
                left.setWidth(46)
                widget.setMinimumWidth(170)
            plot.addLine(x=0, pen=pg.mkPen((120, 120, 120), style=QtCore.Qt.PenStyle.DashLine))
            if self.panel_plots:
                plot.setYLink(self.panel_plots[0].getPlotItem())
            t = panel.curves.columns.to_numpy()
            if t.size:
                plot.setXRange(float(t[0]), float(t[-1]), padding=0.02)
            curves = []
            for row, values in enumerate(panel.curves.to_numpy(dtype=float)):
                curve = pg.PlotDataItem(t, values, name=_row_name(panel.curves.index[row]))
                curve.setCurveClickable(True, width=8)
                curve.sigClicked.connect(lambda *_, i=i, row=row: self.pick(i, row))
                plot.addItem(curve)
                curves.append(curve)
            reference = pg.PlotDataItem()
            plot.addItem(reference)
            restyle(widget)
            self.references.append(reference)
            self.panel_curves.append(curves)
            self.panel_plots.append(widget)
            self.levels_layout.addWidget(widget, 1)
            # a panel made while the fit is out of date is greyed out too
            plot.setOpacity(STALE_OPACITY if self.stale_text else 1.0)
        if not self.panels and name:
            note = QtWidgets.QLabel(
                "One template for all recordings: it is the curve on top."
            )
            note.setWordWrap(True)
            note.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.levels_layout.addWidget(note, 1)
        self._style_panels()

    def pick(self, panel: int, row: int | None) -> None:
        """Pick a curve of a panel, or none; a second click on it lets it go."""
        if row is not None and self.picks[panel] == row:
            row = None
        self.picks[panel] = row
        for j in range(panel + 1, len(self.picks)):
            self.picks[j] = None
        self._style_panels()

    def highlighted(self, panel: int) -> set | None:
        """The rows of a panel that the last pick to its left pools, or
        None when no curve to its left is picked."""
        for j in range(panel - 1, -1, -1):
            if self.picks[j] is not None:
                rows = {self.picks[j]}
                for k in range(j + 1, panel + 1):
                    rows = {r for r, parent in enumerate(self.panels[k].parents) if parent in rows}
                return rows
        return None

    def _style_panels(self) -> None:
        if not self.panels:
            return
        color = self.color(self.selected_type())
        for i, curves in enumerate(self.panel_curves):
            rows = self.highlighted(i)
            for row, curve in enumerate(curves):
                pen = pg.mkColor(color)
                if row == self.picks[i]:
                    width = 3.0
                elif rows is None:
                    width = 1.3
                    pen.setAlpha(200)
                elif row in rows:
                    width = 2.0
                else:
                    width = 1.0
                    pen.setAlpha(55)
                curve.setPen(pg.mkPen(pen, width=width))
                curve.setZValue(width)
            # the template the curves belong to: that on top, or the
            # curve picked in the panel to the left
            reference = self.references[i]
            reference.setPen(pg.mkPen(colors().ink, width=2, style=QtCore.Qt.PenStyle.DashLine))
            if i == 0 and self.top is not None:
                of_type = self.top.xs(self.selected_type(), level="event_id")
                reference.setData(of_type.index.to_numpy(), of_type["mean"].to_numpy())
            elif i > 0 and self.picks[i - 1] is not None:
                before = self.panels[i - 1].curves
                reference.setData(before.columns.to_numpy(), before.iloc[self.picks[i - 1]].to_numpy())
            else:
                reference.setData([], [])
            reference.setZValue(10)

    def _show_scales(self) -> None:
        plot = self.histogram.getPlotItem()
        if self.histogram_item is not None:
            plot.removeItem(self.histogram_item)
            self.histogram_item = None
        scales = self.tables.get("scales")
        name = self.selected_type()
        if scales is None or not name:
            self.scales.set_frame(None)
            return
        of_type = scales[scales.index.get_level_values("event_id") == name]
        self.scales.set_frame(of_type)
        values = of_type["scale"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            counts, edges = np.histogram(values, bins=min(50, max(5, int(np.sqrt(values.size)))))
            brush = pg.mkColor(self.color(name))
            brush.setAlpha(120)
            self.histogram_item = pg.PlotDataItem(
                edges, counts, stepMode="center", fillLevel=0,
                brush=brush, pen=pg.mkPen(self.color(name)),
            )
            plot.addItem(self.histogram_item)


EVENTS_AS = ("Raster above the trace", "Spans on the trace", "No events")
_RASTER_ROW = 16  # pixels per event type


class RecordingView(QtWidgets.QWidget):
    """The trace of one recording, its events, and the fit of the
    templates on it.

    The events are drawn as a raster above the trace (a row per event
    type), as spans on the trace (the window of each event, or its
    duration), or not at all; the fit of the templates, each event's
    template scaled by its fitted scale or not, is drawn over the trace.
    The time axis pans with a drag and zooms with the wheel.

    ``set_recordings`` lists the recordings, ``draw`` draws one, and
    ``set_windows`` draws the spans of other windows on it, such as
    those of the window editor as they are dragged; the window draws
    again when a control changes (``changed``).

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
        # the windows of the spans, and what they are drawn on
        self.windows = None
        self._span_data = None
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

    def set_events_shown_as(self, shown: str) -> None:
        """Draw the events as ``"raster"``, ``"spans"`` or ``"none"``."""
        self.events_as.setCurrentIndex(("raster", "spans", "none").index(shown))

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
        self._span_data = None
        self.windows = windows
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
        self.trace.add_curve(row, "trace", seconds, trace.to_numpy(dtype=float), colors().trace,
                             name=label)
        if fit is not None:
            self.trace.add_curve(row, "fit", seconds, fit.to_numpy(dtype=float), colors().ink,
                                 name=fit_label, width=2.0)
        if shown == "spans":
            durations = (
                events["duration"].to_numpy(dtype=float) if "duration" in events
                else np.zeros(len(events))
            )
            self._span_data = (
                plot, index_seconds(events.index.get_level_values("onset")),
                events.index.get_level_values("event_id"), durations, types,
            )
            self._draw_spans(windows)
        if x_range is not None:
            self.trace.set_x_range(*x_range)
        else:
            self.trace.show_all()

    def _draw_spans(self, windows: dict | None) -> None:
        plot, onsets, names, durations, types = self._span_data
        for item in self.spans.values():
            plot.removeItem(item)
        self.spans = {}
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

    def set_windows(self, windows: dict | None) -> None:
        """Draw the spans of other windows over the trace drawn, as
        ``draw`` takes them, without drawing the trace again."""
        self.windows = windows
        if self._span_data is not None:
            self._draw_spans(windows)
