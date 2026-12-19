"""The desktop app: its windows, under the offscreen platform.

Smoke tests of the preprocessing window driven as a person drives it
(real mouse events for the gestures on the trace, typed fields), each
checked against the files that ``Dataset`` reads back; the parity of the
preview with what ``Dataset.preprocess`` stores; the trace view's
drawing from its min/max pyramid; the event extraction window, whose
runs, saved analyses and exports are checked against the recipes of the
workbench to the last bit; and the rules of the layer. They need
PySide6, pyqtgraph and pytest-qt, and are skipped without them.
"""

import ast
import dataclasses
import datetime
import importlib.util
from dataclasses import astuple
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("pytestqt")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from intervaltree import Interval, IntervalTree  # noqa: E402

import behapy  # noqa: E402
from behapy import fp  # noqa: E402
from behapy.config import PreprocessConfig  # noqa: E402
from behapy.dataset import Dataset, PreprocessStatus, RecordingId  # noqa: E402
from behapy.desktop import main  # noqa: E402
from behapy.desktop import analysis as analysis_module  # noqa: E402
from behapy.columns import Column  # noqa: E402
from behapy.desktop.analysis import AnalysisWindow  # noqa: E402
from behapy.desktop.columns_dialog import ColumnsDialog  # noqa: E402
from behapy.desktop.app import MainWindow  # noqa: E402
from behapy.desktop import events_tab as events_tab_module  # noqa: E402
from behapy.desktop.events_tab import USE_EVENT_TYPES  # noqa: E402
from behapy.desktop.icon import ICON_SIZES, app_icon, set_app_id  # noqa: E402
from behapy.desktop.recipe_forms import (  # noqa: E402
    BASE_END,
    BASE_START,
    CHECK_TYPES,
    END,
    NO_TYPES,
    RESET,
    START,
    STEP_FORMS,
    VALUES,
    BasisDialog,
    StepDialog,
    TypeBases,
    TypeChecks,
    TypeWindows,
    USE_TYPES,
    WindowTable,
    WindowTextDialog,
    basis_text,
    describe_step,
    type_colors,
)
from behapy.desktop.saving import result_counts, table_notes, when_text  # noqa: E402
from behapy.desktop import window_panels  # noqa: E402
from behapy.desktop.window_panels import (  # noqa: E402
    OVERLAP_NOTE,
    PER_WINDOW_NOTE,
    WindowPanels,
    bin_width,
    panel_span,
    snapped,
)
from behapy.desktop.trace import PyramidCurve, TraceView  # noqa: E402
from behapy.desktop.window import PreprocessWindow  # noqa: E402
from behapy.workbench import (  # noqa: E402
    CombineTypes,
    EventsRecipe,
    FindEvents,
    JobPool,
    JobState,
    LeaveOutEvents,
    Mode,
    TemplateRecipe,
    preprocess_recordings,
    recipe_from_dict,
    recipe_to_dict,
)
from behapy.desktop import theme as themes  # noqa: E402
from behapy.desktop.views import TemplateView, type_color  # noqa: E402
from behapy.workbench import summaries  # noqa: E402
from behapy.workbench.panels import joint_marks  # noqa: E402
from behapy.workbench.summaries import (  # noqa: E402
    ert_matrix,
    event_counts,
    template_fit,
    window_overlaps,
)

from test_workbench import (  # noqa: E402
    EVENTS,
    FILE_CALLS,
    FILE_MODULES,
    HEMISPHERE,
    RECIPES,
    REC,
    REC2,
    REGION,
    STEPS,
    _core_names_used,
    _defined,
    _files,
    _project,
)

SRC = Path(behapy.__file__).parent
DESKTOP = SRC / "desktop"
JOINT = {"downsample_factor": 1, "normalisation": {"isosbestic": "joint"}, "joint": {"n_starts": 4}}
LEFT = QtCore.Qt.MouseButton.LeftButton
NO_BUTTON = QtCore.Qt.MouseButton.NoButton
SHIFT = QtCore.Qt.KeyboardModifier.ShiftModifier
NO_MODIFIER = QtCore.Qt.KeyboardModifier.NoModifier


# ----------------------------------------------------------------------
# Helpers


@pytest.fixture(scope="module")
def pools():
    """One pool for the previews and one for the batches, for all tests:
    a worker takes seconds to start."""
    with JobPool(1) as preview, JobPool(1) as batch:
        yield preview, batch


@pytest.fixture
def window(qtbot, pools):
    """A function that opens the window on a project folder."""

    def make(root):
        w = PreprocessWindow(root, preview_pool=pools[0], batch_pool=pools[1])
        qtbot.addWidget(w)
        w.resize(1400, 900)
        w.show()
        qtbot.waitExposed(w)
        return w

    return make


def _send(widget, kind, pos, button, buttons, modifiers):
    pos = QtCore.QPointF(pos)
    event = QtGui.QMouseEvent(kind, pos, widget.mapToGlobal(pos), button, buttons, modifiers)
    QtWidgets.QApplication.sendEvent(widget, event)
    QtWidgets.QApplication.processEvents()


def _point(view: TraceView, time: float, row: int = 0) -> QtCore.QPoint:
    """Where a time is on the screen of a plot of the view."""
    vb = view.plots[row].getViewBox()
    scene = vb.mapViewToScene(QtCore.QPointF(time, vb.viewRect().center().y()))
    return view.layout_widget.mapFromScene(scene)


def drag(view: TraceView, start: float, end: float, modifiers=SHIFT) -> None:
    """A drag on the trace from ``start`` to ``end`` s, as the mouse does it.

    The moves are 15 ms apart: pyqtgraph drops moves that come faster
    than 100 a second.
    """
    widget = view.layout_widget.viewport()
    a, b = _point(view, start), _point(view, end)
    _send(widget, QtCore.QEvent.Type.MouseButtonPress, a, LEFT, LEFT, modifiers)
    for x in np.linspace(a.x(), b.x(), 12)[1:]:
        QTest.qWait(15)
        _send(widget, QtCore.QEvent.Type.MouseMove, QtCore.QPoint(int(x), a.y()), NO_BUTTON, LEFT, modifiers)
    _send(widget, QtCore.QEvent.Type.MouseButtonRelease, b, LEFT, NO_BUTTON, modifiers)


def double_click(view: TraceView, time: float) -> None:
    """A double click on the trace at ``time`` s: press, release, double
    click, release, as a mouse sends them."""
    widget = view.layout_widget.viewport()
    p = _point(view, time)
    _send(widget, QtCore.QEvent.Type.MouseButtonPress, p, LEFT, LEFT, NO_MODIFIER)
    _send(widget, QtCore.QEvent.Type.MouseButtonRelease, p, LEFT, NO_BUTTON, NO_MODIFIER)
    _send(widget, QtCore.QEvent.Type.MouseButtonDblClick, p, LEFT, LEFT, NO_MODIFIER)
    _send(widget, QtCore.QEvent.Type.MouseButtonRelease, p, LEFT, NO_BUTTON, NO_MODIFIER)


def click(view: TraceView, time: float) -> None:
    """A click on the trace at ``time`` s: press and release."""
    widget = view.layout_widget.viewport()
    p = _point(view, time)
    _send(widget, QtCore.QEvent.Type.MouseButtonPress, p, LEFT, LEFT, NO_MODIFIER)
    _send(widget, QtCore.QEvent.Type.MouseButtonRelease, p, LEFT, NO_BUTTON, NO_MODIFIER)


def press(key) -> None:
    """A key pressed, as the keyboard sends it to the widget with the focus."""
    QTest.keyClick(QtWidgets.QApplication.focusWidget(), key)
    QtWidgets.QApplication.processEvents()


def _open(w: PreprocessWindow, row: int = 0) -> None:
    w.table.selectRow(row)
    QtWidgets.QApplication.processEvents()
    assert w.editor is not None


def _type(field: QtWidgets.QLineEdit, text: str) -> None:
    field.setText(text)
    field.editingFinished.emit()


def _spans(view: TraceView, group: str, row: int = 0) -> list:
    return [tuple(float(v) for v in s) for s in view.marks(group, row)]


def _us(*times):
    """Times, or one ``(start, end)`` pair, rounded to the microsecond."""
    if len(times) == 1 and isinstance(times[0], tuple):
        times = times[0]
    return tuple(round(float(v), 6) for v in times)


def _us_spans(spans) -> list:
    """``(start, end)`` pairs rounded to the microsecond."""
    return [_us(span) for span in spans]


def _stored(dataset, rec=REC) -> list:
    """The rejected intervals of the file, ``(start, end, mark)``, to the microsecond."""
    return [(*_us(i.begin, i.end), i.data) for i in sorted(dataset.load_rejections(rec))]


# ----------------------------------------------------------------------
# The trace view


class TestPyramid:
    def test_every_sample_when_zoomed_in(self):
        t = np.arange(1000) / 10.0
        y = np.sin(t)
        curve = PyramidCurve(t, y, "k")
        x, v = curve.envelope(10.0, 20.0, 500)
        np.testing.assert_array_equal(x, t[99:202])
        np.testing.assert_array_equal(v, y[99:202])

    @pytest.mark.parametrize("pixels", [97, 400, 1000])
    def test_the_envelope_holds_the_extremes_of_every_pixel(self, pixels):
        rng = np.random.default_rng(1)
        n = 1_000_003
        t = np.arange(n) / 1000.0
        y = np.cumsum(rng.standard_normal(n))
        y[200_000:250_000] = np.nan
        curve = PyramidCurve(t, y, "k")
        for x0, x1 in ((0.0, t[-1]), (123.4, 456.7), (190.0, 260.0), (999.0, 1000.1)):
            x, v = curve.envelope(x0, x1, pixels)
            i0 = max(0, np.searchsorted(t, x0) - 1)
            i1 = min(n, np.searchsorted(t, x1, "right") + 1)
            # at most a (max, min) pair per half pixel, and one more bin
            assert len(x) <= 4 * pixels + 2
            # the band drawn spans the samples in view, NaN aside
            assert np.nanmax(v) == np.nanmax(y[i0:i1])
            assert np.nanmin(v) == np.nanmin(y[i0:i1])
            # each bin is no wider than a pixel
            if i1 - i0 > 2 * pixels:
                assert np.max(np.diff(x[::2])) <= (x1 - x0) / pixels * 1.01 + 1e-9
            # a bin that is all in the NaN stretch is a gap
            width = (x1 - x0) / pixels
            inside = (x > 200.0 + width) & (x < 250.0 - width)
            if inside.any():
                assert np.isnan(v[inside]).all()

    def test_the_bins_are_aligned_to_the_data(self):
        t = np.arange(100_000) / 100.0
        curve = PyramidCurve(t, np.cos(t), "k")
        x1, _ = curve.envelope(100.0, 600.0, 500)
        x2, _ = curve.envelope(100.5, 600.5, 500)
        # a pan keeps the bins where they were
        common = np.intersect1d(x1, x2)
        assert len(common) > 0.9 * len(np.unique(x1))


def test_marks_are_one_item_per_kind_and_plot(qtbot):
    view = TraceView()
    qtbot.addWidget(view)
    view.add_plot("a")
    view.add_plot("b")
    view.add_curve(0, "a", np.arange(10.0), np.arange(10.0), "#000000")
    view.set_marks("Rejected", [(5.0, 6.0), (1.0, 2.0)])
    view.set_marks("Instrument_steps", [7.0, 3.0], rows=[1])
    assert _spans(view, "Rejected", 1) == [(1.0, 2.0), (5.0, 6.0)]
    assert view.marks("Instrument_steps", 0).tolist() == []
    assert view.marks("Instrument_steps", 1).tolist() == [3.0, 7.0]
    view.set_marks("Rejected", [])
    assert _spans(view, "Rejected") == []
    kinds = {type(i).__name__ for p in view.plots for i in p.items}
    assert {"SpansItem", "LinesItem"} <= kinds


# ----------------------------------------------------------------------
# The window


def test_the_table_and_the_first_opening(window, tmp_path):
    dataset = _project(tmp_path, (REC, REC2), rejections=None, drop=(100.0, 130.0))
    w = window(tmp_path)
    frame = w.status_model.frame()
    assert w.status_model.rowCount() == 2
    assert list(frame["rejections"]) == [False, False]
    _open(w)
    # the first opening saves what find_disconnects finds
    found = fp.find_disconnects(fp.downsample(dataset.load_raw(REC), 1))
    assert dataset.load_rejections(REC) == found
    assert _spans(w.trace, "Rejected") == sorted((i.begin, i.end) for i in found)
    w.refresh_status()
    assert list(w.status_model.frame()["rejections"]) == [True, False]
    # a plot for each channel, and every sample in the view
    assert len(w.trace.plots) == 2
    assert w.trace.x_range() == pytest.approx((0.0, 299.9))


def test_the_gestures_and_keys_with_undo(window, tmp_path):
    dataset = _project(tmp_path, (REC,), rejections=((50.0, 53.0),))
    dataset.update_overrides(REC, {"detrend": {"hp_cutoff": 0.1}})
    w = window(tmp_path)
    w.activateWindow()
    qtbot_wait = QtWidgets.QApplication.processEvents
    _open(w)
    view = w.trace
    view.set_x_range(0.0, 300.0)
    qtbot_wait()
    # two modes: the marks of the steps are keys on a selected interval
    assert list(w.mode_actions) == [Mode.REJECT, Mode.REFERENCE_WINDOW]
    # Reject: Shift + drag rejects, a plain drag pans (to the left: later)
    before = view.x_range()
    drag(view, 150.0, 100.0, modifiers=NO_MODIFIER)
    assert view.x_range()[0] == pytest.approx(before[0] + 50.0, abs=2.0)
    assert dataset.load_rejections(REC) == IntervalTree.from_tuples([(50.0, 53.0)])
    view.set_x_range(0.0, 300.0)
    qtbot_wait()
    drag(view, 200.0, 220.0)
    (added,) = [i for i in dataset.load_rejections(REC) if i.begin > 100]
    assert added.begin == pytest.approx(200.0, abs=1.0)
    assert added.end == pytest.approx(220.0, abs=1.0)
    assert added.data is None
    # (each write of the file can move an end by a bit, as pandas reads it
    # back: compared to the microsecond)
    span = _us(added.begin, added.end)
    assert _us_spans(_spans(view, "Rejected")) == [(50.0, 53.0), span]
    # the interval made is selected, and outlined
    assert _us(w.selected) == span and _us(view.selection()) == span
    # a click selects the interval under it, or nothing
    click(view, 150.0)
    assert w.selected is None and view.selection() is None
    click(view, 52.0)
    assert w.selected == (50.0, 53.0)
    click(view, 210.0)
    assert _us(w.selected) == span and _us(view.selection()) == span
    # I, K and D mark its step, once a click has given the trace the focus
    assert view.isAncestorOf(QtWidgets.QApplication.focusWidget())
    press(QtCore.Qt.Key.Key_I)
    assert _stored(dataset) == [(50.0, 53.0, None), (*span, "instrument")]
    assert _us_spans(_spans(view, "Instrument")) == [span]
    assert _spans(view, "Rejected") == [(50.0, 53.0)]
    press(QtCore.Qt.Key.Key_K)
    assert _stored(dataset) == [(50.0, 53.0, None), (*span, "keep")]
    assert _us_spans(_spans(view, "Keep")) == [span]
    assert _spans(view, "Instrument") == []
    press(QtCore.Qt.Key.Key_D)
    assert _stored(dataset) == [(50.0, 53.0, None), (*span, None)]
    assert _spans(view, "Keep") == []
    # undone, the mark is back and the interval stays selected
    w.undo_action.trigger()
    assert _stored(dataset) == [(50.0, 53.0, None), (*span, "keep")]
    assert _us(w.selected) == span
    # a box that overlaps a marked interval keeps the mark, and selects
    # what it merged into
    drag(view, 215.0, 230.0)
    (merged,) = [i for i in dataset.load_rejections(REC) if i.begin > 100]
    assert merged.data == "keep" and merged.end == pytest.approx(230.0, abs=1.0)
    assert _us(w.selected) == _us(merged.begin, merged.end)
    w.undo_action.trigger()
    assert _us(w.selected) == span
    # the settings of the recording are left as they were
    assert dataset.load_overrides(REC) == {"detrend": {"hp_cutoff": 0.1}}
    # Delete removes the selected interval; with nothing selected the keys do nothing
    press(QtCore.Qt.Key.Key_Delete)
    assert dataset.load_rejections(REC) == IntervalTree.from_tuples([(50.0, 53.0)])
    assert w.selected is None and view.selection() is None
    press(QtCore.Qt.Key.Key_I)
    press(QtCore.Qt.Key.Key_Delete)
    assert dataset.load_rejections(REC) == IntervalTree.from_tuples([(50.0, 53.0)])
    # a double click removes the interval under it
    double_click(view, 52.0)
    assert len(dataset.load_rejections(REC)) == 0
    assert w.selected is None
    w.undo_action.trigger()
    assert dataset.load_rejections(REC) == IntervalTree.from_tuples([(50.0, 53.0)])
    # Reference window
    w.mode_actions[Mode.REFERENCE_WINDOW].trigger()
    drag(view, 100.0, 160.0)
    window_set = dataset.load_overrides(REC)["joint"]["reference_window"]
    assert window_set == pytest.approx([100.0, 160.0], abs=1.0)
    assert _spans(view, "Window") == [tuple(window_set)]
    # undo and redo, by the shortcuts' actions
    assert w.undo_action.isEnabled()
    w.undo_action.trigger()
    assert dataset.load_overrides(REC) == {"detrend": {"hp_cutoff": 0.1}}
    assert _spans(view, "Window") == []
    w.redo_action.trigger()
    assert dataset.load_overrides(REC)["joint"]["reference_window"] == window_set
    # in this mode a click still selects, and the keys still mark
    click(view, 51.0)
    press(QtCore.Qt.Key.Key_I)
    assert dataset.load_rejections(REC) == IntervalTree([Interval(50.0, 53.0, "instrument")])
    # another recording opens with nothing selected
    w.open_recording(REC)
    assert w.selected is None and view.selection() is None


def test_the_settings_of_the_recording(window, tmp_path):
    dataset = _project(tmp_path, (REC,))
    dataset.update_overrides(REC, {"downsample_factor": 1, "joint": {"n_starts": 2}})
    w = window(tmp_path)
    _open(w)
    form = w.settings_form
    assert form.isEnabled()
    _type(form.start, "30")
    # one end only: nothing is written
    assert "both ends" in form.message.text()
    assert "reference_window" not in dataset.load_overrides(REC)["joint"]
    _type(form.end, "10")
    assert dataset.load_overrides(REC) == {
        "downsample_factor": 1, "joint": {"n_starts": 2, "reference_window": [10.0, 30.0]}
    }
    assert form.message.isHidden()
    # no field for steps: they are marks of the rejected intervals
    assert not hasattr(form, "steps")
    # emptied: the setting of the project again, the other keys stay
    form.clear_window.click()
    assert dataset.load_overrides(REC) == {"downsample_factor": 1, "joint": {"n_starts": 2}}
    # the tree shows the file and the config the recording gets
    assert form.tree.find("Settings file of the recording", "joint", "n_starts").text(1) == "2"
    assert form.tree.find("Config the recording gets", "joint", "n_starts").text(1) == "2"
    # the typed edits are edits of the marks: they undo
    w.undo_action.trigger()
    assert dataset.load_overrides(REC)["joint"]["reference_window"] == [10.0, 30.0]


def test_the_kind_of_step_of_the_project(window, tmp_path):
    dataset = _project(tmp_path, (REC,))
    w = window(tmp_path)
    _open(w)
    combo = w.config_form.field("joint", "gap_step_kind")
    assert isinstance(combo, QtWidgets.QComboBox)
    assert [combo.itemText(i) for i in range(combo.count())] == ["instrument", "keep"]
    assert combo.currentText() == "instrument"
    combo.setCurrentText("keep")
    assert dataset.load_config().joint.gap_step_kind == "keep"
    assert w.editor.step_kind() == "keep"


def test_the_start_rejected_by_the_settings(window, tmp_path):
    dataset = _project(tmp_path, (REC,))
    w = window(tmp_path)
    _open(w)
    first = float(fp.index_seconds(w.editor.raw.data.index)[0])
    assert w.editor.start_interval() is None
    assert _spans(w.trace, "Start") == []
    # the setting of the recording: drawn on every plot of the trace
    form = w.settings_form
    _type(form.reject_start, "10")
    assert dataset.load_overrides(REC) == {"reject_start_s": 10.0}
    assert form.message.isHidden()
    assert form.tree.find("Settings file of the recording", "reject_start_s").text(1) == "10"
    for row in range(len(w.trace.plots)):
        assert _spans(w.trace, "Start", row) == [(first, first + 10.0)]
    # a value that the config refuses is not written
    _type(form.reject_start, "-1")
    assert "not negative" in form.message.text()
    assert dataset.load_overrides(REC) == {"reject_start_s": 10.0}
    _type(form.reject_start, "soon")
    assert "not a number" in form.message.text()
    # emptied: that of the project, which is 0
    _type(form.reject_start, "")
    assert dataset.load_overrides(REC) == {}
    assert _spans(w.trace, "Start") == []
    # the setting of the project, in the config form
    field = w.config_form.field(None, "reject_start_s")
    _type(field, "5")
    assert dataset.load_config().reject_start_s == 5.0
    assert _spans(w.trace, "Start") == [(first, first + 5.0)]
    # the preview rejects it, as preprocess does
    pre = w.editor.preview()
    signal = pre.data.columns[0]
    dff = pre.data[signal]
    seconds = fp.index_seconds(dff.index)
    assert dff[(seconds >= first) & (seconds <= first + 5.0)].isna().all()


def test_a_settings_file_that_does_not_load(window, tmp_path):
    dataset = _project(tmp_path, (REC, REC2))
    dataset.overrides_path(REC).write_text("{not json")
    w = window(tmp_path)
    w.refresh_status()
    assert w.status_model.frame()["problem"].iloc[0] != ""
    _open(w)
    form = w.settings_form
    assert form.message.text() != ""
    w.mode_actions[Mode.REFERENCE_WINDOW].trigger()
    w.box_select(100.0, 101.0)
    assert "Nothing was written" in form.message.text()
    assert dataset.overrides_path(REC).read_text() == "{not json"


def test_the_config_of_the_project(window, tmp_path):
    dataset = _project(tmp_path, (REC,))
    w = window(tmp_path)
    _open(w)
    form = w.config_form
    assert form.isEnabled()
    assert len(w.trace.curves["sig"].values) == 3000
    factor = form.field(None, "downsample_factor")
    _type(factor, "2")
    assert dataset.load_config().downsample_factor == 2
    # the trace takes the new factor
    assert len(w.trace.curves["sig"].values) == 1500
    # a value that the config refuses is shown and not written
    saved = (Path(tmp_path) / "etc" / "preprocess.json").read_text()
    window_field = form.field("joint", "reference_window")
    _type(window_field, "50, 10")
    assert "start < end" in form.error.text() and not form.error.isHidden()
    assert window_field.text() == ""
    _type(form.field("detrend", "hp_cutoff"), "inf")
    assert "must be a number" in form.error.text()
    _type(form.field("detrend", "hp_cutoff"), "fast")
    assert "not a number" in form.error.text()
    _type(factor, "2.5")
    assert "not a whole number" in form.error.text()
    assert factor.text() == "2"
    assert (Path(tmp_path) / "etc" / "preprocess.json").read_text() == saved
    form.field("normalisation", "isosbestic").setCurrentText("joint")
    assert dataset.load_config().normalisation["isosbestic"] == "joint"
    assert form.error.isHidden()


def test_a_project_without_a_config_file(window, tmp_path):
    dataset = _project(tmp_path, (REC,))
    dataset.config_path().unlink()
    w = window(tmp_path)
    _open(w)
    form = w.config_form
    assert form.isEnabled() and not form.defaults_row.isHidden()
    assert "no etc/preprocess.json" in form.defaults.text()
    assert form.field(None, "downsample_factor").text() == str(PreprocessConfig().downsample_factor)
    form.write_defaults.click()
    assert form.defaults_row.isHidden()
    assert dataset.has_config() and dataset.load_config() == PreprocessConfig()
    assert json.loads(dataset.config_path().read_text()) == PreprocessConfig().to_dict()
    # changing a field writes the file too
    dataset.config_path().unlink()
    form.show_project(dataset)
    assert not form.defaults_row.isHidden()
    _type(form.field(None, "downsample_factor"), "2")
    assert form.defaults_row.isHidden()
    assert dataset.load_config().downsample_factor == 2
    # a project with the file says nothing of it
    form.show_project(dataset)
    assert form.defaults_row.isHidden()


def test_a_config_that_does_not_load(window, tmp_path):
    _project(tmp_path, (REC,))
    (Path(tmp_path) / "etc" / "preprocess.json").write_text('{"downsample_factor": "x"}')
    w = window(tmp_path)
    assert not w.config_form.isEnabled()
    assert "does not load" in w.config_form.error.text()


def test_the_preview_is_what_preprocess_stores(window, tmp_path):
    dataset = _project(tmp_path, (REC,), config=JOINT, drop=(100.0, 130.0))
    w = window(tmp_path)
    _open(w)
    w.box_select(249.5, 250.5)
    assert w.mark_selected("instrument")
    assert "Update the preview" in w.preview_state.text()
    w.update_preview()
    job = w.preview_job[0]
    w.wait_for(job, 120)
    assert job.state is JobState.DONE
    assert "what preprocess would store now" in w.preview_state.text()
    assert dataset.preprocess(REC, "d") is PreprocessStatus.WRITTEN
    stored = dataset.load_preprocessed(REC, "d")
    labels = [p.getAxis("left").labelText for p in w.preview.plots]
    assert labels == ["F", "Control ratio", "dF/F", "z"]
    # the dF/F drawn is the dF/F stored, to the last bit
    dff = w.preview.curves[("dff", "sig", "dff")]
    np.testing.assert_array_equal(dff.values, stored["sig"]["dff"].to_numpy())
    np.testing.assert_array_equal(dff.time, fp.index_seconds(stored.data.index))
    np.testing.assert_array_equal(
        w.preview.curves[("F", "sig", "control_raw")].values, stored["sig"]["control_raw"].to_numpy()
    )
    # the marks of the joint fit are those of the stored fit record
    marks = joint_marks(stored.fits["sig"])
    assert marks["instrument_steps"] == [pytest.approx(250.0, abs=0.1)]
    for row in (0, 2):
        assert _spans(w.preview, "Reference", row) == [tuple(marks["reference"])]
        assert w.preview.marks("Instrument_steps", row).tolist() == marks["instrument_steps"]
        assert w.preview.marks("Gap_steps", row).tolist() == sorted(marks["gap_steps"])
        assert _spans(w.preview, "Transitions", row) == sorted(map(tuple, marks["transitions"]))
    assert w.preview.marks("Reference", 1).tolist() == []
    # the fit record in the tree, and the reference it used
    assert w.fit_tree.find("sig", "method").text(1) == "joint"
    assert "reference" in w.settings_form.automatic.text()
    # the preview and the trace pan together
    w.trace.set_x_range(40.0, 60.0)
    QtWidgets.QApplication.processEvents()
    assert w.preview.x_range() == pytest.approx((40.0, 60.0), abs=0.5)
    # a later edit makes it out of date; the job's warnings are in the log
    w.mode_actions[Mode.REJECT].trigger()
    w.box_select(10.0, 12.0)
    assert "changed since" in w.preview_state.text()
    assert any(source.startswith("preview of") for *_, source in w.log.entries)


def test_the_stored_result_in_the_preview(window, tmp_path):
    derivative = _preprocessed(tmp_path)
    dataset = Dataset(tmp_path)
    w = window(tmp_path)
    assert w.derivative_name() == "d"

    def greyed() -> list:
        return [p.opacity() < 1 for p in w.preview.plots]

    # a recording opened shows what the derivative stores of it
    _open(w)
    stored = derivative.load(REC)
    assert w.stored_from == "d" and w.preview_job is None
    np.testing.assert_array_equal(
        w.preview.curves[("dff", "sig", "dff")].values, stored["sig"]["dff"].to_numpy()
    )
    assert w.fit_tree.find("sig", "method").text(1) == "sequential"
    assert "Stored in d" in w.preview_state.text() and "as they are now" in w.preview_state.text()
    assert not w.preview_stale and greyed() == [False] * len(w.preview.plots)
    # an edit of the marks greys it out; undone, it is up to date again
    w.mode_actions[Mode.REJECT].trigger()
    w.box_select(10.0, 12.0)
    assert dataset.preprocessed_is_stale(REC, "d") == ["rejections"]
    assert w.preview_stale and all(greyed())
    assert "rejected intervals changed" in w.preview_state.text()
    w.undo()
    assert not w.preview_stale and not any(greyed())
    # a setting of the recording
    w.mode_actions[Mode.REFERENCE_WINDOW].trigger()
    w.box_select(150.0, 200.0)
    assert w.preview_stale and all(greyed())
    assert "settings changed" in w.preview_state.text()
    # another derivative that does not store it: nothing to show
    _type(w.derivative.lineEdit(), "e")
    assert w.preprocessed is None and w.preview.plots == []
    assert "Update the preview" in w.preview_state.text()
    _type(w.derivative.lineEdit(), "d")
    assert w.stored_from == "d" and w.preview_stale
    # a preview made now is up to date, until the next edit
    w.update_preview()
    w.wait_for(w.preview_job[0], 120)
    assert w.stored_from is None and not w.preview_stale and not any(greyed())
    assert "what preprocess would store now" in w.preview_state.text()
    w.mode_actions[Mode.REJECT].trigger()
    w.box_select(20.0, 22.0)
    assert w.preview_stale and all(greyed())
    # preprocessed again: the stored result is shown, up to date
    w.overwrite.setChecked(True)
    w.start_batch(selected=True)
    w.wait_for(w.batch_job, 120)
    assert w.stored_from == "d" and not w.preview_stale and not any(greyed())
    np.testing.assert_array_equal(
        w.preview.curves[("dff", "sig", "dff")].values,
        dataset.load_preprocessed(REC, "d")["sig"]["dff"].to_numpy(),
    )
    # the next recording, stored too
    _open(w, 1)
    assert w.editor.recording == REC2 and w.stored_from == "d" and not w.preview_stale


def test_a_preview_that_fails_and_one_that_is_cancelled(window, tmp_path):
    _project(tmp_path, (REC,), config=JOINT)
    w = window(tmp_path)
    _open(w)
    w.update_preview()
    job = w.preview_job[0]
    w.cancel_preview()
    assert job.state is JobState.CANCELLED
    assert w.preview_job is None
    # a recording that does not normalise
    w.config_form.field("joint", "control_ranges").setText("1, 0.5, 0.2")
    w.config_form.field("joint", "control_ranges").editingFinished.emit()
    assert w.config_form.error.isHidden()
    w.update_preview()
    job = w.preview_job[0]
    w.wait_for(job, 120)
    assert job.state is JobState.FAILED
    assert "does not normalise" in w.preview_state.text()
    assert w.preprocessed is None


def test_the_batch(window, tmp_path):
    dataset = _project(tmp_path, (REC, REC2))
    w = window(tmp_path)
    # without a name and without a default, nothing starts
    w.start_batch()
    assert w.batch_job is None
    assert "Name the derivative" in w.batch_state.text()
    w.derivative.setCurrentText("d")
    w.table.selectRow(1)
    QtWidgets.QApplication.processEvents()
    w.start_batch(selected=True)
    w.wait_for(w.batch_job, 120)
    assert dataset.preprocessed("d") == [REC2]
    assert "1 written" in w.batch_state.text()
    frame = w.status_model.frame()
    assert list(frame["stored"]) == [False, True]
    assert frame["methods"].iloc[1] == {"sig": "sequential"}
    w.start_batch()
    w.wait_for(w.batch_job, 120)
    assert "1 written, 1 already stored" in w.batch_state.text()
    assert w.batch_progress.value() == 2
    # a cancelled batch keeps what it wrote
    w.overwrite.setChecked(True)
    w.start_batch()
    job = w.batch_job
    w.cancel_batch()
    assert job.state is JobState.CANCELLED
    assert "Cancelled" in w.batch_state.text()
    assert w.batch_all_button.isEnabled()
    assert dataset.preprocessed("d") == [REC, REC2]


# ----------------------------------------------------------------------
# Event extraction


@pytest.fixture(scope="module")
def analysis_pool():
    with JobPool(1) as pool:
        yield pool


@pytest.fixture
def analysis(qtbot, analysis_pool):
    """A function that opens the event extraction window on a project."""

    def make(root):
        w = AnalysisWindow(root, pool=analysis_pool)
        qtbot.addWidget(w)
        w.resize(1400, 900)
        w.show()
        qtbot.waitExposed(w)
        return w

    return make


def _preprocessed(root, recordings=(REC, REC2), overrides=None):
    """A project whose recordings are preprocessed into ``d``; returns
    the Derivative."""
    dataset = _project(root, recordings)
    for rec, values in (overrides or {}).items():
        dataset.save_overrides(rec, values)
    logging.disable(logging.WARNING)
    try:
        preprocess_recordings(dataset, name="d")
    finally:
        logging.disable(logging.NOTSET)
    return dataset.derivative("d")


def _run(w: AnalysisWindow, kind: str):
    assert w.run(kind), w.state.text()
    job = w.job[0]
    w.wait_for(job, 240)
    return job


def _cut_every_type(w: AnalysisWindow) -> None:
    """Check every event type in the form of the ERTs, whose types are
    opt-in."""
    w.ert_form.event_types.all_button.click()


def _use_every_type(w: AnalysisWindow) -> None:
    """Check every event type of the events files in the Events tab, whose
    types are opt-in."""
    w.events_tab.types_card.all_button.click()


def test_the_forms_give_the_recipes_back(analysis, tmp_path):
    _preprocessed(tmp_path)
    # the columns that the recipes name, in the project
    Dataset(tmp_path).save_columns([REGION, HEMISPHERE])
    w = analysis(tmp_path)
    steps = [*STEPS, *RECIPES["events_in_bins"].steps, *RECIPES["events_combined"].steps[2:],
             *RECIPES["events_kept"].steps]
    for step in steps:
        form = STEP_FORMS[type(step).__name__](step)
        assert form.value() == step
    for name, recipe in RECIPES.items():
        if not hasattr(recipe, "signal"):
            continue
        w.set_events_recipe(recipe.events)
        w.quantity_box.setCurrentText(recipe.quantity)
        kind = "templates" if isinstance(recipe, TemplateRecipe) else "erts"
        (w.template_form if kind == "templates" else w.ert_form).set_recipe(recipe)
        assert w.recipe(kind) == recipe, name


def test_the_data_and_the_events(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    assert w.derivative_box.currentText() == "d"
    assert w.signal_box.currentText() == "sig"
    assert w.recordings_grid.keys == [tuple(k[:5]) for k in pre.recordings.index]
    assert "2 recordings of 'sig' at 10 Hz" in w.data_message.text()
    # steps made in their dialog; one the step refuses keeps it open
    dialog = StepDialog("FindEvents", None, ["mag", "pel"])
    dialog.form.reference.setText("mag")
    dialog.form.source.setText("pel")
    dialog.accept()
    assert dialog.result() != QtWidgets.QDialog.DialogCode.Accepted
    assert "concatenate_as or bins" in dialog.error.text()
    dialog.form.concatenate_as.setText("REWmag")
    dialog.form.add_inverse_as.setText("NOREWmag")
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    assert dialog.step == STEPS[1]
    dialog = StepDialog("SelectTypes", None, ["pel", "mag"])
    assert dialog.form.types.text() == "mag, pel"
    for step in STEPS:
        w.add_step(step)
    assert [w.step_list.item(i).text() for i in range(w.step_list.count())] == [
        describe_step(s) for s in STEPS
    ]
    pd.testing.assert_frame_equal(w.counts_model.frame(), event_counts(EVENTS.run(pre)))
    # the dialog of a step names the types that the step is given
    before = type(EVENTS)(STEPS[:3]).run(pre)
    assert w._types_before(3) == sorted(set(before.index.get_level_values("event_id")))
    w.move_step(3, -1)
    assert w.steps == [STEPS[0], STEPS[1], STEPS[3], STEPS[2]]
    w.remove_step(2)
    assert w.steps == list(STEPS[:3])
    # a step that fails shows why, and the counts before it
    w.add_step(FindEvents("mag", "pel", bins=(5.0, 1.0), labels=("a",)))
    assert "Step 4 fails" in w.events_message.text()
    assert "monotonically" in w.events_message.text()
    pd.testing.assert_frame_equal(
        w.counts_model.frame(), event_counts(type(EVENTS)(STEPS[:3]).run(pre))
    )
    w.remove_step(3)
    assert "Step" not in w.events_message.text()


def test_the_event_types_left_out(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    raw = pre.events.index.get_level_values("event_id")
    counts = raw.value_counts()
    types = sorted(set(raw))
    assert w.raw_types() == types
    card, tab = w.events_tab.types_card, w.events_tab
    # the types of the events files, each with its number of events, are
    # opt-in: with no saved steps none is checked, and every event is left out
    assert list(card.boxes) == types
    assert [box.text() for box in card.boxes.values()] == [f"{n}  {counts[n]:,}" for n in types]
    assert not any(box.isChecked() for box in card.boxes.values())
    assert w.excluded_types == set(types) and w.types_opt_in()
    assert w.events_recipe() == type(EVENTS)(exclude_types=types)
    assert card.checked() == []
    # hints where the events would be: the card, the raster, the types
    # after the steps, the forms and the views of the runs
    assert card.note.text().startswith(f"{USE_EVENT_TYPES}: none is checked")
    assert w.events_message.text() == "No events: no type of the events files is checked."
    assert tab.no_types.isVisibleTo(tab) and USE_EVENT_TYPES in tab.no_types.text()
    assert tab.type_checks == {} and tab.types_table.rowCount() == 0
    assert tab.types_hint.isVisibleTo(tab) and USE_EVENT_TYPES in tab.types_hint.text()
    # the raster draws none of the unchecked types, not even in grey
    assert len(tab.layers.grey_ticks[0]) + len(tab.layers.grey_spans[0]) == 0
    assert tab.layers.lanes == {}
    assert w.windows.types() == [] and w.no_types()
    for kind in ("erts", "templates"):
        button = getattr(w, f"run_{kind}_button")
        assert button.text() == USE_TYPES and not button.isEnabled()
        assert not w.run(kind) and w.job is None and w.state.text() == NO_TYPES
    assert w.ert_form.event_types.hint.text() == NO_TYPES
    assert w.template_form.event_types.hint.text() == NO_TYPES
    assert w.ert_view.hint.text() == NO_TYPES
    assert w.ert_view.panels.empty_text() == NO_TYPES
    # one checked: its events, and the hints go
    card.boxes["pel"].setChecked(True)
    assert w.excluded_types == set(types) - {"pel"}
    assert card.note.text().startswith(f"{len(types)} types in 2 recordings, 1 checked")
    assert w.events_message.text() == f"{counts['pel']} events of 1 types (llp, mag, rlp left out)."
    assert not tab.no_types.isVisibleTo(tab) and list(tab.type_checks) == ["pel"]
    assert not tab.types_hint.isVisibleTo(tab) and tab.types_table.rowCount() == 1
    assert w.windows.types() == ["pel"] and not w.no_types()
    assert w.run_templates_button.text() == "Run the templates" and w.run_templates_button.isEnabled()
    assert w.run_erts_button.text() == CHECK_TYPES
    assert w.ert_view.hint.text().startswith(CHECK_TYPES)
    # All and None check and uncheck every type
    card.all_button.click()
    assert w.excluded_types == set() and all(box.isChecked() for box in card.boxes.values())
    assert w.events_recipe() == type(EVENTS)()
    card.none_button.click()
    assert w.excluded_types == set(types) and card.checked() == []
    for box in card.boxes.values():
        box.setChecked(True)
    assert w.excluded_types == set()
    for step in STEPS:
        w.add_step(step)
    # unchecked: its events are left out before the steps
    card.boxes["llp"].setChecked(False)
    assert w.excluded_types == {"llp"}
    recipe = w.events_recipe()
    assert recipe == type(EVENTS)(STEPS, exclude_types=["llp"])
    events = recipe.run(pre)
    assert len(events) < len(EVENTS.run(pre))
    assert w.events_message.text() == (
        f"{len(events)} events of {events.index.get_level_values('event_id').nunique()} "
        "types (llp left out)."
    )
    pd.testing.assert_frame_equal(w.counts_model.frame(), event_counts(events))
    assert "llp" not in w._types_before(0) and "rlp" in w._types_before(0)
    # the runs take it, and so does the trace of a recording
    _cut_every_type(w)
    assert w.recipe("erts").events == recipe
    drawn, expected = _raster(
        w.recording_view, events.xs(astuple(REC), level=list(RecordingId.LEVELS)),
        sorted(set(events.index.get_level_values("event_id"))),
    )
    assert drawn == expected
    # a name that another derivative held is kept, and not in the recipe
    w.set_excluded_types({"llp", "gone"})
    assert w.events_recipe().exclude_types == ("llp",)
    assert not card.boxes["llp"].isChecked()
    # checked again
    card.boxes["llp"].setChecked(True)
    assert w.events_recipe() == type(EVENTS)(STEPS)
    pd.testing.assert_frame_equal(w.counts_model.frame(), event_counts(EVENTS.run(pre)))


def _grey(layers) -> int:
    return len(layers.grey_ticks[0]) + len(layers.grey_spans[0])


def test_the_raster_draws_the_checked_types_and_the_others_in_grey_when_asked(analysis, tmp_path, monkeypatch):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    tab, card = w.events_tab, w.events_tab.types_card
    raw = pre.events.index.get_level_values("event_id")
    counts = raw.value_counts()
    seconds = pre.events.index.get_level_values("onset").total_seconds()
    # none checked: nothing drawn, and the box, off at first, would draw
    # them all in grey; the time axis still reaches the last event
    assert not tab.grey_box.isChecked() and tab.grey_box.isEnabled()
    assert tab.layers.ticks == {} and _grey(tab.layers) == 0 and tab.layers.lanes == {}
    assert tab.layers.end >= seconds.max()
    assert "the unchecked types are not drawn" in tab.help.text()
    assert f"{len(pre.events):,} events" in tab.grey_box.toolTip()
    tab.grey_box.setChecked(True)
    assert _grey(tab.layers) == len(pre.events) and set(tab.layers.lanes) == set(raw)
    assert "by an unchecked type too" in tab.help.text()
    # the 240 events are too few for the warning
    assert not tab.grey_warning.isVisibleTo(tab)
    tab.grey_box.setChecked(False)
    # pel checked: only its events, in its lane
    card.boxes["pel"].setChecked(True)
    assert list(tab.layers.ticks) == ["pel"] and len(tab.layers.ticks["pel"][0]) == counts["pel"]
    assert _grey(tab.layers) == 0 and list(tab.layers.lanes) == ["pel"]
    # the events of a checked type that a stretch or a step takes stay grey
    w.leave_out_stretches([(astuple(REC), 100.0, 150.0, "")])
    pel = pre.events.xs("pel", level="event_id")
    rec = pel.xs(astuple(REC), level=list(RecordingId.LEVELS)).index.total_seconds()
    in_stretch = int(((rec >= 100) & (rec < 150)).sum())
    assert in_stretch and _grey(tab.layers) == in_stretch
    assert len(tab.layers.ticks["pel"][0]) == counts["pel"] - in_stretch
    shown = w.raster_events()
    picks = [(tuple(i[:5]), "pel", i[5].total_seconds()) for i in shown.index[-2:]]
    w.leave_out_picks(picks, "by hand")
    assert _grey(tab.layers) == in_stretch + 2 and list(tab.layers.lanes) == ["pel"]
    # the box brings back the unchecked types, grey, in their lanes
    tab.grey_box.setChecked(True)
    assert _grey(tab.layers) == in_stretch + 2 + len(pre.events) - counts["pel"]
    assert set(tab.layers.lanes) == set(raw) and list(tab.layers.ticks) == ["pel"]
    # above the threshold, a warning names the biggest unchecked types
    monkeypatch.setattr(events_tab_module, "GREY_EVENTS_WARNING", 100)
    w.redraw_raster()
    unchecked = counts.drop("pel").sort_values(ascending=False, kind="stable")
    assert tab.grey_warning.isVisibleTo(tab)
    assert tab.grey_warning.text().startswith(f"{unchecked.sum():,} unchecked events (")
    assert tab.grey_warning.text().endswith("): drawing them may be slow")
    for name, n in unchecked.items():
        assert f"{name} {n:,}" in tab.grey_warning.text()
    # not with the box off, nor below the threshold
    tab.grey_box.setChecked(False)
    assert not tab.grey_warning.isVisibleTo(tab)
    tab.grey_box.setChecked(True)
    assert tab.grey_warning.isVisibleTo(tab)
    monkeypatch.setattr(events_tab_module, "GREY_EVENTS_WARNING", int(unchecked.sum()) + 1)
    w.redraw_raster()
    assert not tab.grey_warning.isVisibleTo(tab)
    # every type checked: the box has nothing to draw
    card.all_button.click()
    assert not tab.grey_box.isEnabled() and not tab.grey_warning.isVisibleTo(tab)
    # the box keeps its state while the app is open, a project opened again too
    w.open_project(tmp_path)
    assert tab.grey_box.isChecked() and _grey(tab.layers) == len(pre.events)


def test_the_checks_of_the_events_files_saved_read_again_and_in_another_derivative(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    dataset = pre.dataset
    w = analysis(tmp_path)
    card = w.events_tab.types_card
    types = w.raw_types()
    assert card.checked() == [] and w.types_opt_in()
    # two checked, without a step: the runs take them
    card.boxes["pel"].setChecked(True)
    card.boxes["mag"].setChecked(True)
    kept = EventsRecipe(exclude_types=sorted(set(types) - {"mag", "pel"}))
    assert w.events_recipe() == kept and w.windows.types() == ["mag", "pel"]
    # read again, the checks stay; a type new to the events files comes unchecked
    w.refresh()
    assert card.checked() == ["mag", "pel"]
    events_file = dataset.events_path(REC)
    with events_file.open("a") as f:
        f.write("291.0,0.1,newlp\n")
    w.refresh()
    assert "newlp" in card.boxes and not card.boxes["newlp"].isChecked()
    assert card.checked() == ["mag", "pel"] and "newlp" in w.events_recipe().exclude_types
    # saved without a step and opened again: exactly its checks
    _cut_every_type(w)
    assert _run(w, "erts").state is JobState.DONE
    assert w.save_analysis("checks")
    w.wait_for_analyses()
    other = analysis(tmp_path)
    assert other.events_tab.types_card.checked() == []
    assert other.open_analysis("checks")
    assert other.steps == [] and other.events_tab.types_card.checked() == ["mag", "pel"]
    assert other.events_recipe() == w.events_recipe() and not other.types_opt_in()
    assert other.recipe("erts") == w.recipe("erts")
    # a type that its recipe does not leave out comes checked, as its
    # script keeps it; in the first window, still opt-in, unchecked
    with events_file.open("a") as f:
        f.write("292.0,0.1,newer\n")
    other.refresh()
    assert other.events_tab.types_card.boxes["newer"].isChecked()
    assert "newer" not in other.events_recipe().exclude_types
    w.refresh()
    assert not card.boxes["newer"].isChecked() and card.checked() == ["mag", "pel"]
    # more than three left out are counted, not named
    assert w.events_message.text().endswith(" types (4 types left out).")
    # another derivative: with no steps, none is checked; with steps, the
    # checks stay, as the steps were made on them
    logging.disable(logging.WARNING)
    try:
        preprocess_recordings(dataset, name="e")
    finally:
        logging.disable(logging.NOTSET)
    w.refresh()
    w.derivative_box.setCurrentText("e")
    assert w.derivative.name == "e" and card.checked() == []
    card.boxes["pel"].setChecked(True)
    w.add_step(CombineTypes(["pel"], "pel_any"))
    w.derivative_box.setCurrentText("d")
    assert w.derivative.name == "d" and card.checked() == ["pel"]
    assert w.windows.types() == ["pel", "pel_any"]


def test_the_events_tab(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    tab = w.events_tab
    levels = list(RecordingId.LEVELS)
    # a row of the raster per recording, its events in the lanes of the types
    assert tab.raster.keys == [astuple(REC), astuple(REC2)]
    raw = pre.events.index.get_level_values("event_id")
    assert sorted(tab.layers.ticks) == sorted(set(raw))
    assert sum(len(t[0]) for t in tab.layers.ticks.values()) == len(pre.events)
    assert len(tab.layers.rejected[0]) == 2
    for step in STEPS[:2]:
        w.add_step(step)
    # a card per step, what it changed, and the raster after any of them
    card = tab.step_list.itemWidget(tab.step_list.item(1))
    trail_counts = EventsRecipe(STEPS[:2]).run(pre).index.get_level_values("event_id").value_counts()
    assert f"+{trail_counts['REWmag']:,} REWmag" in card.counts.text()
    assert "% of pel matched" in card.counts.text()
    assert tab.after() == 2 and "REWmag" in tab.layers.ticks
    tab.after_box.setCurrentIndex(tab.after_box.findData(0))
    assert "REWmag" not in tab.layers.ticks
    tab.after_box.setCurrentIndex(tab.after_box.findData(2))
    # the types after the steps, and where they come from
    names = [tab.types_table.item(i, 0).text() for i in range(tab.types_table.rowCount())]
    assert names == sorted(trail_counts.index)
    made = {names[i]: tab.types_table.item(i, 1).text() for i in range(len(names))}
    assert made["REWmag"] == "2. Find events around others: found (mag)"
    assert made["pel"] == "events file"
    # where the events go, made when its tab is shown
    tab.tables.setCurrentIndex(2)
    # a row per type: of the events files, and made by a step
    assert set(tab.accounting_model.frame().index) == set(trail_counts.index) | set(raw)
    assert tab.methods.toPlainText().startswith("Events were taken from 2 of 2 recordings")
    # a new find step, edited beside its preview
    assert w.edit_step(kind="FindEvents")
    form = tab.editor.form
    assert tab.side.currentIndex() == 1 and tab.center.currentIndex() == 1
    form.source.setText("pel")
    form.reference.setText("rlp")
    form.direction.setCurrentIndex(form.direction.findData("backward"))
    form.within.setChecked(True)
    form.tolerance.setText("20")
    form.concatenate_as.setText("lp_before")
    w.preview_step(wait=True)
    assert tab.editor.error.text() == ""
    assert "pel found a rlp" in tab.editor.note.text()
    assert "find_events(" in tab.editor.script.toPlainText()
    summary = tab.find_preview.summary
    found = FindEvents("rlp", "pel", direction="backward", tolerance=20.0, concatenate_as="lp_before")
    expected = found.apply(EventsRecipe(STEPS[:2]).run(pre))
    assert summary["found"] == int((expected.index.get_level_values("event_id") == "lp_before").sum())
    # a form that does not read says why, and Done keeps it open
    form.concatenate_as.setText("")
    w.preview_step(wait=True)
    assert "concatenate_as or bins" in tab.editor.error.text()
    assert not w.finish_edit() and tab.side.currentIndex() == 1
    form.concatenate_as.setText("lp_before")
    assert w.finish_edit()
    assert w.steps == [*STEPS[:2], found] and tab.side.currentIndex() == 0
    # a keep step: its preview reads the traces in a thread
    assert w.edit_step(kind="KeepEvents")
    form = tab.editor.form
    form.types.setText("pel")
    form.where.setText("onset < 150")
    form.name.setText("pel_early")
    form.others.setText("pel_late")
    w.preview_step(wait=True)
    assert tab.center.currentIndex() == 2
    assert "pel_early kept" in tab.keep_preview.note.text()
    w.cancel_edit()
    assert len(w.steps) == 3 and tab.center.currentIndex() == 0
    # events picked after the steps are left out as the events they were made from
    last = EventsRecipe(w.steps).run(pre)
    rew = last.xs("REWmag", level="event_id", drop_level=False).iloc[:2]
    picks = [(tuple(i[:5]), i[6], i[5].total_seconds()) for i in rew.index]
    steps = list(w.steps)
    w.leave_out_picks(picks, "dropped")
    hand = w.steps[0]
    assert isinstance(hand, LeaveOutEvents) and hand.n_events == 2 and w.steps[1:] == steps
    assert {p[1] for p in hand.picks} == {"mag"} and hand.picks[0][3] == "dropped"
    assert len(EventsRecipe(w.steps[:1]).run(pre)) == len(pre.events) - 2
    assert tab.after() == 4
    # with a step of them, the next picks go into it
    mag = last.xs("mag", level="event_id", drop_level=False).iloc[-1:]
    w.leave_out_picks([(tuple(i[:5]), "mag", i[5].total_seconds()) for i in mag.index])
    assert len(w.steps) == 4 and w.steps[0].n_events == 3
    # a stretch of a recording left out: its events and its data
    w.leave_out_stretches([(astuple(REC), 100.0, 150.0, "asleep")])
    assert w.events_recipe().exclude_stretches == ((astuple(REC), 100.0, 150.0, "asleep"),)
    assert tab.stretch_table.rowCount() == 1 and tab.stretch_table.item(0, 3).text() == "asleep"
    events = w.events_recipe().run(pre)
    onsets = events.xs(astuple(REC), level=levels).index.get_level_values("onset").total_seconds()
    assert not ((onsets >= 100) & (onsets < 150)).any()
    tab.stretch_table.selectRow(0)
    tab._remove_stretches()
    assert w.stretches == [] and tab.stretch_table.rowCount() == 0
    # the time analysed, in minutes
    w.part_time.setChecked(True)
    w.time_from.setText("1")
    w.time_to.setText("4")
    w._time_changed()
    assert w.events_recipe().time_range == (60.0, 240.0)
    w.time_to.setText("x")
    w._time_changed()
    assert "number of minutes" in w.time_message.text()
    assert w.events_recipe().time_range == (60.0, 240.0)
    w.whole_time.setChecked(True)
    assert w.events_recipe().time_range is None
    # saved with an analysis, and opened again with it
    w.set_time_range((30.0, None))
    w.leave_out_stretches([(None, 200.0, 210.0, "")])
    _cut_every_type(w)
    saved = w.recipe("erts")
    saved.save_analysis(pre, saved.run(pre), "cut")
    w.set_events_recipe(EventsRecipe())
    assert w.steps == [] and w.time_range is None
    assert w.open_analysis("cut")
    assert w.recipe("erts") == saved
    assert w.time_from.text() == "0.5" and w.part_time.isChecked()
    # a row of the raster draws its recording
    tab.raster.rowClicked.emit(astuple(REC2), 10.0)
    assert w.recording_view.current() == REC2


def test_the_steps_run_in_a_thread(analysis, tmp_path):
    """With many events the steps run in a thread: the cards show at once
    without counts, and the events once the run is done."""
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    w.BACKGROUND_EVENTS = 0
    tab = w.events_tab
    w.add_step(STEPS[0])
    w.add_step(STEPS[1])
    # the cards at once, and what is shown waits for the run
    assert tab.step_list.count() == 2 and not tab.step_list.isEnabled()
    assert "Going through the steps" in w.events_message.text()
    w.wait_for_events()
    assert tab.step_list.isEnabled() and w._trail_job is None
    expected = EventsRecipe(STEPS[:2]).run(pre)
    assert len(w._trail.last) == len(expected)
    card = tab.step_list.itemWidget(tab.step_list.item(1))
    assert "REWmag" in card.counts.text()
    # a run overtaken by another is not shown: only the last is
    w.remove_step(1)
    w.add_step(STEPS[1])
    w.wait_for_events()
    assert len(w._trail.last) == len(expected)
    # what needs the events waits for them
    w.remove_step(1)
    tab.step_list.setCurrentRow(0)
    assert w.edit_step() and w._trail_job is None
    w.cancel_edit()


def test_the_raster_zooms_once_the_events_read_in_a_thread_are_drawn(analysis, tmp_path, monkeypatch):
    pre = _preprocessed(tmp_path)
    end = pre.events.index.get_level_values("onset").total_seconds().max()
    # the steps run in a thread from the opening on: the raster has not
    # the end of the sessions when the derivative is read, and zooms to
    # them once their events are first drawn
    monkeypatch.setattr(AnalysisWindow, "BACKGROUND_EVENTS", 0)
    w = analysis(tmp_path)
    tab = w.events_tab
    w.wait_for_events()
    x0, x1 = tab.raster.x_range()
    assert x0 <= 0 and x1 >= end and not w._zoom_pending
    # later draws keep the zoom of the person
    tab.raster.set_x_range(100.0, 200.0)
    tab.types_card.boxes["pel"].setChecked(True)
    assert w._trail_job is not None
    w.wait_for_events()
    assert tab.raster.x_range() == pytest.approx((100.0, 200.0))
    # the project read again zooms to the whole sessions again
    w.read_again_action.trigger()
    w.wait_for_events()
    x0, x1 = tab.raster.x_range()
    assert x0 <= 0 and x1 >= end


def test_the_tab_shown_again_reads_the_derivative_only_when_it_changed(analysis, tmp_path, monkeypatch):
    pre = _preprocessed(tmp_path)
    dataset = pre.dataset
    w = analysis(tmp_path)
    tab = w.events_tab
    tab.types_card.boxes["pel"].setChecked(True)
    reads, rejections = [], []
    derivative_of, rejected_of = Dataset.derivative, analysis_module.rejected_intervals

    def counted_derivative(self, *args, **kwargs):
        reads.append(args)
        return derivative_of(self, *args, **kwargs)

    def counted_rejections(derivative):
        rejections.append(derivative.name)
        return rejected_of(derivative)

    monkeypatch.setattr(Dataset, "derivative", counted_derivative)
    monkeypatch.setattr(analysis_module, "rejected_intervals", counted_rejections)

    def later(fn) -> None:
        st = os.stat(fn)
        os.utime(fn, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))

    # shown again with nothing changed: nothing is read, and the steps,
    # the checks and the zoom stay
    derivative = w.derivative
    assert w._read_print == dataset.derivative_state("d")
    tab.raster.set_x_range(50.0, 60.0)
    w.refresh(force=False)
    assert reads == [] and rejections == [] and w.derivative is derivative
    assert tab.types_card.checked() == ["pel"]
    assert tab.raster.x_range() == pytest.approx((50.0, 60.0))
    # an events file touched: read again, then not again
    later(dataset.events_path(REC))
    w.refresh(force=False)
    assert len(reads) == 1 and len(rejections) == 1 and w.derivative is not derivative
    w.refresh(force=False)
    assert len(reads) == 1
    # a rejections file rewritten, as the preprocessing tab saves it: read
    # again, with the new interval
    tree = dataset.load_rejections(REC)
    tree.addi(10.0, 12.0, None)
    dataset.save_rejections(REC, tree)
    w.refresh(force=False)
    assert len(reads) == 2 and len(rejections) == 2
    assert [10.0, 12.0] in w._rejected[astuple(REC)].tolist()
    # a recording of the derivative written again, or the config: read again
    later(dataset.preprocessed_path(REC2, "d", "json"))
    w.refresh(force=False)
    assert len(reads) == 3
    later(dataset.config_path())
    w.refresh(force=False)
    assert len(reads) == 4
    # "Read the project again" reads in any case
    w.read_again_action.trigger()
    assert len(reads) == 5 and len(rejections) == 5
    # what was read is what a fresh read gives
    w.refresh(force=False)
    assert len(reads) == 5
    fresh = derivative_of(Dataset(tmp_path), "d")
    pd.testing.assert_frame_equal(w.derivative.events, fresh.events)
    pd.testing.assert_frame_equal(w.derivative.recordings, fresh.recordings)
    assert {k: v.tolist() for k, v in w._rejected.items()} == {
        k: v.tolist() for k, v in rejected_of(fresh).items()
    }


def test_the_time_left_of_a_run(analysis, tmp_path, monkeypatch):
    _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    clock = [100.0]
    monkeypatch.setattr(analysis_module.time, "monotonic", lambda: clock[0])
    rec = ("s1", "a", "t", "1", "RDMS")
    # nothing for the first 10 s of a count
    assert w._time_left(1, 40, rec) == ""
    clock[0] = 105.0
    assert w._time_left(2, 40, rec) == ""
    # then the rest at the pace so far: 10 done in 30 s, 29 left
    clock[0] = 130.0
    assert w._time_left(11, 40, rec) == ", about 1 min left"
    # the penalty search is a count of its own
    assert w._time_left(1, 573, "penalty search") == ""
    clock[0] = 130.0 + 20 * 25.0
    assert w._time_left(21, 573, "penalty search") == ", about 3 h 50 min left"
    assert analysis_module._duration(20) == "under a minute"


def test_the_recordings_left_out(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    # the names with more than one value: subjects down the side, labels across
    assert w.level_values() == {"subject": ["s1", "s2"], "label": ["LDMS", "RDMS"]}
    grid = w.recordings_grid
    assert grid.levels() == ("subject", "label")
    assert grid.row_values == ["s1", "s2"] and grid.column_values == ["LDMS", "RDMS"]
    table = grid.table
    counts = EVENTS.run(pre).groupby(level=list(RecordingId.LEVELS)).size()
    assert table.item(0, 1).text() == f"{counts[astuple(REC)]:,}"
    assert table.item(1, 0).text() == f"{counts[astuple(REC2)]:,}"
    assert not table.item(0, 0).flags() & QtCore.Qt.ItemFlag.ItemIsEnabled
    # a subject left out by its header: its events and its data
    grid._header_clicked(0, 1)
    assert w.excluded_levels == {"subject": {"s2"}}
    recipe = w.events_recipe()
    assert recipe == type(EVENTS)(STEPS, exclude_levels={"subject": "s2"})
    assert "1 recordings of 'sig' at 10 Hz" in w.data_message.text() or (
        "1 recording" in w.data_message.text()
    )
    assert "(1 left out)" in w.data_message.text()
    events = recipe.run(pre)
    assert set(events.index.get_level_values("subject")) == {"s1"}
    assert w.events_message.text().endswith(" 1 recording left out.")
    pd.testing.assert_frame_equal(w.counts_model.frame(), event_counts(events))
    assert table.verticalHeaderItem(1).text().startswith("☐")
    assert table.item(1, 0).text() == "out"
    view = w.recording_view
    assert [view.recording.itemData(i) for i in range(view.recording.count())] == [REC]
    _cut_every_type(w)
    job = _run(w, "erts")
    assert job.state is JobState.DONE
    erts = w.tab_results["erts"]["tables"]["erts"]
    assert set(erts.index.get_level_values("subject")) == {"s1"}
    pd.testing.assert_frame_equal(erts, w.recipe("erts").run(pre), check_exact=True)
    # the header again keeps it; a cell leaves out its recording alone
    grid._header_clicked(0, 1)
    assert w.excluded_levels == {"subject": set()}
    grid.table.item(1, 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
    assert w.excluded_recordings == {astuple(REC2)}
    assert w.events_recipe() == type(EVENTS)(STEPS, exclude_recordings=[REC2])
    assert w.events_message.text().endswith(" 1 recording left out.")
    grid.table.item(1, 0).setCheckState(QtCore.Qt.CheckState.Checked)
    assert w.excluded_recordings == set()
    # every recording left out
    w.set_excluded_levels({"label": ["LDMS", "RDMS"]})
    assert "No recording that is kept" in w.data_message.text()
    assert not w.run("erts")
    # saved with the analysis, and opened again with it
    saved = dataclasses.replace(w.recipe("erts"), events=recipe)
    saved.save_analysis(pre, saved.run(pre), "without-s2")
    w.set_excluded_levels({})
    assert w.events_recipe().exclude_levels == ()
    assert w.open_analysis("without-s2")
    assert w.excluded_levels == {"subject": {"s2"}}
    assert grid.table.verticalHeaderItem(1).text().startswith("☐")
    assert w.recipe("erts") == saved


def test_recordings_of_different_methods(analysis, tmp_path):
    pre = _preprocessed(
        tmp_path, overrides={REC2: {"normalisation": {"isosbestic": "debleach"}}}
    )
    w = analysis(tmp_path)
    _use_every_type(w)
    _cut_every_type(w)
    assert set(pre.recordings["method"]) == {"sequential", "debleach"}
    with pytest.raises(ValueError) as caught:
        pre.dff("sig")
    assert str(caught.value) in w.data_message.text()
    assert "Tick the box" in w.data_message.text()
    assert not w.run("erts")
    assert w.job is None
    w.mixed.setChecked(True)
    assert "normalised with debleach, sequential" in w.data_message.text()
    assert w.recipe("erts").mixed_methods == "allow"


def test_a_step_that_combines_types(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    dialog = StepDialog("CombineTypes", None, ["mag", "pel"])
    assert "Types here: mag, pel" in [label.text() for label in dialog.findChildren(QtWidgets.QLabel)]
    dialog.form.types.setText("mag, pel")
    dialog.form.name.setText("pel")
    dialog.accept()
    assert dialog.step is None and "repeated" in dialog.error.text()
    dialog.form.name.setText("either")
    dialog.accept()
    step = dialog.step
    assert step == CombineTypes(["mag", "pel"], "either")
    assert describe_step(step) == "Combine mag, pel → either"
    assert describe_step(CombineTypes("pel", "rew", keep=False)) == "Combine pel → rew (replacing them)"
    w.add_step(step)
    assert w.step_list.item(0).text() == "Combine mag, pel → either"
    counts = w.counts_model.frame()
    assert "either" in counts.columns
    assert (counts["either"] == counts["mag"] + counts["pel"]).all()
    # the new type is one to fit
    assert "either" in [text for text, _ in _types_listed(w.template_form)]
    events = type(EVENTS)([step]).run(pre)
    assert (events.index.get_level_values("event_id") == "either").sum() == counts["either"].sum()


def test_the_means_over_units_and_by_groups(analysis, tmp_path):
    _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    _cut_every_type(w)
    assert _run(w, "erts").state is JobState.DONE
    view = w.ert_view
    erts = w.tab_results["erts"]["tables"]["erts"]
    # the levels with more than one value: the subject and the label
    units = [view.unit.itemText(i) for i in range(view.unit.count())]
    assert units == ["events", "recordings", "subjects", "labels"]
    assert view.unit.currentText() == "events"
    curve, _ = view.mean_curves["pel"]
    assert curve.name().endswith("events)")
    # the mean of the subject means, with their standard deviation
    view.unit.setCurrentText("subjects")
    view.spread.setCurrentText("SD")
    summary = summaries.ert_summary(erts, 10.0, unit=["subject"])
    curve, fill = view.mean_curves["pel"]
    assert curve.name() == "pel (n=2 subjects)"
    of_pel = summary.xs("pel", level="event_id")
    np.testing.assert_array_equal(curve.yData, of_pel["mean"].to_numpy())
    np.testing.assert_array_equal(
        fill.curves[0].yData, (of_pel["mean"] + np.nan_to_num(of_pel["sd"])).to_numpy()
    )
    # the groups: the unit is not one of them
    assert [view.group_by.itemText(i) for i in range(view.group_by.count())] == ["label"]
    view.show.setCurrentIndex(3)
    assert view.group_by.isEnabled() and view.unit.isEnabled() and not view.types.isVisible()
    view.event_type.setCurrentText("pel")
    assert sorted(view.group_curves) == ["LDMS", "RDMS"]
    by_label = summaries.ert_summary(erts, 10.0, unit=["subject"], by=["label"])
    curve, _ = view.group_curves["RDMS"]
    assert curve.name() == "label RDMS (n=1 subject)"
    np.testing.assert_array_equal(
        curve.yData, by_label.xs(("RDMS", "pel"), level=["label", "event_id"])["mean"].to_numpy()
    )
    # the recordings as units: all the levels of a recording but the groups
    view.unit.setCurrentText("recordings")
    assert view.unit_levels(("label",)) == ["subject", "session", "task", "run"]
    assert sorted(view.group_curves) == ["LDMS", "RDMS"]
    view.unit.setCurrentText("labels")
    assert [view.group_by.itemText(i) for i in range(view.group_by.count())] == ["subject"]
    assert sorted(view.group_curves) == ["s1", "s2"]
    view.show.setCurrentIndex(1)
    assert not view.group_by.isEnabled() and not view.unit.isEnabled()


def test_the_traces_are_run_saved_and_opened_again(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    dataset = pre.dataset
    w = analysis(tmp_path)
    _use_every_type(w)
    # with a raw type left out, which the saved recipe keeps; the types
    # cut are those checked
    recipe = dataclasses.replace(
        RECIPES["erts_per_type"], events=type(EVENTS)(STEPS, exclude_types=["rlp"]),
        event_types=("REWmag", "pel"),
    )
    for step in STEPS:
        w.add_step(step)
    w.set_excluded_types(["rlp"])
    # two types checked, pel with its own window and its own baseline;
    # REWmag takes those of all types
    table = w.ert_form.event_types
    table.none_button.click()
    _check(table, "REWmag")
    _check(table, "pel")
    table.box("pel", START).setValue(-0.5)
    table.box("pel", END).setValue(1.5)
    w.ert_form.method.setCurrentIndex(w.ert_form.method.findData("baseline"))
    assert table.baselines_shown() and not table.table.isColumnHidden(BASE_START)
    table.box("pel", BASE_START).setValue(-0.5)
    assert table.box("pel", BASE_START).is_own() and not table.box("REWmag", BASE_START).is_own()
    assert w.recipe("erts") == recipe
    job = _run(w, "erts")
    assert job.state is JobState.DONE
    expected = recipe.run(pre)
    pd.testing.assert_frame_equal(w.tab_results["erts"]["tables"]["erts"], expected, check_exact=True)
    assert w.progress.value() == 1
    assert w.script.toPlainText() == recipe.to_script(pre)
    view = w.ert_view
    assert sorted(view.mean_curves) == ["REWmag", "pel"]
    view.event_type.setCurrentText("pel")
    assert view.image.image.shape == ert_matrix(expected, "pel", 10.0).shape
    assert len(view.recording_curves) == 2
    # saved: the tables, the recipe and the script, read back; the Save
    # dialog suggests the name
    dialog = w.open_save_dialog()
    assert dialog.name.text() == "erts-sig"
    dialog.reject()
    assert w.save_analysis("ana")
    w.wait_for_analyses()
    analysis_ = dataset.load_analysis("ana")
    pd.testing.assert_frame_equal(analysis_.tables["erts"], expected, check_exact=True)
    assert recipe_from_dict(analysis_.recipe) == recipe
    assert analysis_.script == recipe.to_script(pre, analysis="ana")
    frame = w.analyses_model.frame()
    assert list(frame["analysis"]) == ["ana"]
    assert list(frame["state"]) == ["up to date"]
    assert not w.save_analysis("ana")
    assert "exists" in w.bars["erts"].note.text()
    assert w.save_analysis("ana", overwrite=True)
    # the events of a run change: the analysis is stale, and says which
    _events = dataset.events_path(REC)
    _events.write_text(_events.read_text().replace("pel", "mag", 1))
    w.refresh_analyses(wait=True)
    state = w.analyses_model.frame()["state"].iloc[0]
    assert state.startswith("stale: 1 changed") and REC.stem in state
    # a new window opens it again: the forms hold its recipe
    other = analysis(tmp_path)
    assert other.open_analysis("ana")
    assert other.recipe("erts") == recipe
    assert other.ert_form.checks.checked() == ["REWmag", "pel"]
    assert other.excluded_types == {"rlp"}
    boxes = other.events_tab.types_card.boxes
    assert not boxes["rlp"].isChecked() and boxes["llp"].isChecked()
    pd.testing.assert_frame_equal(other.tab_results["erts"]["tables"]["erts"], expected, check_exact=True)
    assert other.bars["erts"].pills() == ["Saved analysis ana"]
    assert sorted(other.ert_view.mean_curves) == ["REWmag", "pel"]
    assert not other.bars["erts"].save_button.isEnabled()
    assert other.bars["erts"].export_button.isEnabled()


def test_the_event_types_of_the_erts_are_opt_in(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    types = ["NOREWmag", "REWmag", "chain_ipsilp", "first_ipsilp", "pel"]
    traces, fitted = w.ert_form.event_types, w.template_form.event_types
    view, panels = w.ert_view, w.ert_view.panels
    # the tab of the event-related transients: its types come unchecked,
    # those of the templates checked
    assert w.results.tabText(w.results.indexOf(w.ert_tab)) == "Event-related transients"
    assert traces.checks.rows() == types and traces.checks.checked() == []
    assert not traces.checks.comes_checked and fitted.checks.comes_checked
    assert fitted.checks.checked() == types
    assert w._traced_fitted() == (set(), None)
    # none to cut: the run says so, and the views show a hint, not plots
    assert w.run_erts_button.text() == CHECK_TYPES and not w.run_erts_button.isEnabled()
    assert not w.run("erts") and CHECK_TYPES in w.state.text()
    assert view.stack.currentWidget() is view.hint
    assert view.hint.text() == f"{CHECK_TYPES}, in the table of the form beside, then run the ERTs."
    assert traces.hint.text().startswith(f"{CHECK_TYPES}: none is checked.")
    w.show_windows()
    assert view.stack.currentWidget() is panels and panels.panels == {}
    assert panels.empty.isVisibleTo(panels) and panels.empty_text().startswith(CHECK_TYPES)
    # two checked: a panel each, the run says so, the Events tab marks them
    _check(traces, "pel")
    _check(traces, "REWmag")
    assert list(panels.panels) == ["REWmag", "pel"] and not panels.empty.isVisibleTo(panels)
    assert w.run_erts_button.text() == "Run the ERTs" and w.run_erts_button.isEnabled()
    assert w._traced_fitted() == ({"REWmag", "pel"}, None)
    table = w.events_tab.types_table
    column = [table.horizontalHeaderItem(j).text() for j in range(table.columnCount())].index("ERTs")
    marks = {table.item(i, 0).text(): table.item(i, column).text() for i in range(table.rowCount())}
    assert {name for name, mark in marks.items() if mark} == {"REWmag", "pel"}
    # the run cuts them alone, with one window for both
    recipe = w.recipe("erts")
    assert recipe.event_types == ("REWmag", "pel") and recipe.window == (-1.0, 2.0)
    assert _run(w, "erts").state is JobState.DONE
    erts = w.tab_results["erts"]["tables"]["erts"]
    pd.testing.assert_frame_equal(erts, recipe.run(pre), check_exact=True)
    assert set(erts.index.get_level_values("event_id")) == {"REWmag", "pel"}
    assert w.script.toPlainText() == recipe.to_script(pre)
    assert sorted(panels.curves) == ["REWmag", "pel"]
    view.show.setCurrentIndex(0)
    assert view.stack.currentWidget() is view.mean_plot and sorted(view.mean_curves) == ["REWmag", "pel"]
    # another type checked: its panel, without a curve until a run
    _check(traces, "NOREWmag")
    assert list(panels.panels) == ["NOREWmag", "REWmag", "pel"]
    assert w.stale_changes("erts") == ["form"]
    _check(traces, "NOREWmag", False)
    assert w.stale_changes("erts") == []
    # a type that a step adds comes unchecked here and checked there
    w.add_step(CombineTypes(["REWmag", "NOREWmag"], "mag_any"))
    assert "mag_any" in traces.checks.rows() and not traces.checks.is_checked("mag_any")
    assert fitted.checks.is_checked("mag_any")
    assert w.recipe("erts").event_types == ("REWmag", "pel")
    w.remove_step(len(w.steps) - 1)
    # the project read again keeps the checks, here and of the events
    # files; opened again, none is checked, here or of the events files
    w.refresh()
    assert traces.checks.checked() == ["REWmag", "pel"] and w.excluded_types == set()
    assert w.save_analysis("two")
    w.wait_for_analyses()
    w.open_project(tmp_path)
    assert w.steps == [] and w.events_tab.types_card.checked() == []
    assert traces.checks.rows() == [] and w.run_erts_button.text() == USE_TYPES
    _use_every_type(w)
    assert traces.checks.rows() == ["llp", "mag", "pel", "rlp"]
    assert traces.checks.checked() == [] and fitted.checks.checked() == traces.checks.rows()
    assert w.run_erts_button.text() == CHECK_TYPES
    # a saved analysis opened: exactly its types checked, its recipe back
    assert w.open_analysis("two")
    assert traces.checks.checked() == ["REWmag", "pel"]
    assert w.recipe("erts") == recipe
    assert list(panels.panels) == ["REWmag", "pel"]


def test_the_top_of_templates_of_groups_and_of_all(qtbot):
    view = TemplateView()
    qtbot.addWidget(view)
    offsets = [0.0, 0.1]

    def frame(rows, names, values):
        index = pd.MultiIndex.from_tuples(
            [(*row, "x", o) for row in rows for o in offsets], names=[*names, "event_id", "offset"]
        )
        return pd.DataFrame({"template": values}, index=index)

    recordings = pd.MultiIndex.from_tuples([astuple(REC), astuple(REC2)], names=list(RecordingId.LEVELS))
    intercepts = pd.DataFrame({"intercept": [0.0, 0.0]}, index=recordings)
    # one template per subject: their mean and its error on top
    view.set_tables({"templates": frame([("s1",), ("s2",)], ("subject",), [1.0, 2.0, 3.0, 6.0]),
                     "intercepts": intercepts})
    curve, fill = view.top_curves["x"]
    np.testing.assert_array_equal(curve.yData, [2.0, 4.0])
    assert fill is not None
    assert "mean ± SEM of the templates of the 2 groups" in view.info.text()
    assert [(p.title, p.parents) for p in view.panels] == [("subject", None)]
    np.testing.assert_array_equal(view.references[0].yData, [2.0, 4.0])
    # per recording
    view.set_tables({"templates": frame([astuple(REC), astuple(REC2)], RecordingId.LEVELS, [1.0] * 4),
                     "intercepts": intercepts})
    assert "of the 2 recordings" in view.info.text()
    assert [p.title for p in view.panels] == ["recording"]
    # one for all: on top alone
    view.set_tables({"templates": frame([()], (), [1.0, 2.0]), "intercepts": intercepts})
    assert view.top_curves["x"][1] is None
    assert view.panels == [] and view.panel_curves == []
    assert "the template of all recordings." in view.info.text()
    view.clear()
    assert view.top_curves == {} and view.panels == []


def test_the_templates_and_the_export(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    recipe = RECIPES["shrink"]
    for step in STEPS:
        w.add_step(step)
    form = w.template_form
    form.pooling.setCurrentIndex(form.pooling.findData("shrink"))
    form.penalty.setText("30, inf")
    form.block_s.setValue(60.0)
    form.event_types.set_names(["REWmag", "pel"])
    assert w.recipe("templates") == recipe
    job = _run(w, "templates")
    assert job.state is JobState.DONE
    expected = recipe.tables(recipe.run(pre))
    assert sorted(w.tab_results["templates"]["tables"]) == sorted(expected)
    for name, frame in expected.items():
        pd.testing.assert_frame_equal(w.tab_results["templates"]["tables"][name], frame, check_exact=True)
    view = w.template_view
    assert [view.types.item(i).text() for i in range(view.types.count())] == ["REWmag", "pel"]
    assert view.selected_type() == "REWmag"
    # the colours are those of the event types in the trace below
    types = sorted(set(EVENTS.run(pre).index.get_level_values("event_id")))
    assert [view.color(name) for name in ("REWmag", "pel")] == [
        type_color(types.index("REWmag")), type_color(types.index("pel"))
    ]
    # on top, the template of all recordings, without an error
    top = summaries.template_top(expected)
    assert sorted(view.top_curves) == ["REWmag", "pel"]
    curve, fill = view.top_curves["pel"]
    assert fill is None
    np.testing.assert_array_equal(curve.yData, top.loc["pel", "mean"].to_numpy())
    assert "pulled towards" in view.info.text()
    view.types.item(1).setCheckState(QtCore.Qt.CheckState.Unchecked)
    assert sorted(view.top_curves) == ["REWmag"]
    view.types.item(1).setCheckState(QtCore.Qt.CheckState.Checked)
    # a panel per level: the sites, then the recordings
    assert [(p.title, p.parents) for p in view.panels] == [("subject × label", None), ("recording", [0, 1])]
    assert [len(curves) for curves in view.panel_curves] == [2, 2]
    np.testing.assert_array_equal(view.references[0].yData, top.loc["REWmag", "mean"].to_numpy())
    assert view.references[1].yData is None or len(view.references[1].yData) == 0
    # a pick: what it pools stands out, and it is the dashed curve of the
    # panel to its right; a second click lets it go
    view.pick(0, 1)
    assert view.highlighted(0) is None and view.highlighted(1) == {1}
    assert view.panel_curves[0][1].opts["pen"].widthF() == 3.0
    assert view.panel_curves[1][0].opts["pen"].color().alpha() < 100
    np.testing.assert_array_equal(
        view.references[1].yData, view.panels[0].curves.iloc[1].to_numpy()
    )
    view.pick(0, 1)
    assert view.picks == [None, None] and view.highlighted(1) is None
    # a click on a curve on top selects its type
    view._select("pel")
    assert view.selected_type() == "pel"
    assert view.top_curves["pel"][0].opts["pen"].widthF() == 3.0
    np.testing.assert_array_equal(
        view.panel_curves[1][0].yData,
        summaries.template_curves(expected["templates"], "pel").iloc[0].to_numpy(),
    )
    n_pel = (expected["scales"].index.get_level_values("event_id") == "pel").sum()
    assert len(view.scales.frame()) == n_pel
    assert view.fit_tree.topLevelItemCount() == 1
    # the forms of the runs fold away
    w.fold_forms(True)
    assert all(form.isHidden() for form in w.run_forms)
    assert w.fold_button.isChecked() and w.fold_button.text() == "Show the run forms"
    w.fold_button.setChecked(False)
    assert not any(form.isHidden() for form in w.run_forms)
    # the export: the tables, the recipe and a script that writes them there
    before = _files(tmp_path)
    out = tmp_path.parent / f"{tmp_path.name}-export"
    written = w.export(out, fmt="csv")
    assert _files(tmp_path) == before
    assert sorted(fn.name for fn in written) == sorted(
        [f"{name}.csv" for name in expected] + ["recipe.json", "script.py"]
    )
    assert json.loads((out / "recipe.json").read_text()) == recipe_to_dict(recipe)
    assert (out / "script.py").read_text() == recipe.to_script(pre, str(out))
    got = pd.read_csv(out / "intercepts.csv", index_col=list(range(5)))
    np.testing.assert_array_equal(got["intercept"].to_numpy(), expected["intercepts"]["intercept"].to_numpy())
    w.export(out, fmt="parquet")
    pd.testing.assert_frame_equal(
        pd.read_parquet(out / "scales.parquet"), expected["scales"], check_exact=True
    )


def test_the_groups_of_a_shrink(analysis, tmp_path):
    # the groups of a Shrink are typed in the form and kept with the recipe;
    # the levels of a Shrink are its pooling levels
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    form = w.template_form
    groups = ("subject", "label", "task")
    recipe = dataclasses.replace(
        RECIPES["shrink"],
        pooling=dataclasses.replace(RECIPES["shrink"].pooling, levels=(), penalty=30.0, groups=groups),
    )
    form.set_recipe(recipe)
    assert form.groups.text() == "subject, label, task" and form.groups.isEnabled()
    assert form.layout().labelForField(form.levels).text() == "Pooling levels"
    assert w.recipe("templates") == recipe
    job = _run(w, "templates")
    assert job.state is JobState.DONE
    expected = recipe.tables(recipe.run(pre))
    for name, frame in expected.items():
        pd.testing.assert_frame_equal(w.tab_results["templates"]["tables"][name], frame, check_exact=True)
    # one table of group templates: the groups, at the top of the tree
    assert [name for name in expected if name.startswith("group_")] == ["group_templates_0"]
    assert list(expected["group_templates_0"].index.names) == [*groups, "event_id", "offset"]
    # on top, the mean of the groups, which are pulled towards nothing
    view = w.template_view
    n = expected["group_templates_0"].index.droplevel(["event_id", "offset"]).nunique()
    assert f"mean ± SEM of the templates of the {n} groups" in view.info.text()
    assert "pulled towards" not in view.info.text()
    assert [p.title for p in view.panels][0] == "subject × label × task"
    form.groups.setText("")
    assert w.recipe("templates").pooling.groups == ()
    form.pooling.setCurrentIndex(form.pooling.findData("group"))
    assert not form.groups.isEnabled()
    assert form.layout().labelForField(form.levels).text() == "Group levels"


def test_the_columns_dialog(qtbot):
    from behapy.desktop.columns_dialog import _MISSING

    recordings = pd.MultiIndex.from_tuples(
        [astuple(REC), astuple(REC2), ("s3", "a", "t", "1", "RNAc")], names=list(RecordingId.LEVELS)
    )
    dialog = ColumnsDialog([REGION], recordings)
    qtbot.addWidget(dialog)
    assert dialog.list.count() == 1 and dialog.name.text() == "region"
    assert [level for level, box in dialog.by.items() if box.isChecked()] == ["label"]
    # a row per label of the recordings; RNAc has no value, and is flagged
    table = dialog.table
    rows = [(table.item(r, 0).text(), table.item(r, 1).text()) for r in range(table.rowCount())]
    assert rows == [("LDMS", "DMS"), ("RDMS", "DMS"), ("RNAc", "")]
    assert table.item(2, 1).background().color() == _MISSING
    assert "1 of the 3 labels has no region yet" in dialog.note.text()
    table.item(2, 1).setText("NAc")
    assert dialog.columns() == [Column("region", "label", {"LDMS": "DMS", "RDMS": "DMS", "RNAc": "NAc"})]
    assert "Every label has a region (3)" in dialog.note.text()
    # a column by subject, named and pasted from a sheet, one value missing
    dialog.add_column()
    assert dialog.name.text() == "column" and dialog.list.currentRow() == 1
    dialog.name.selectAll()
    QTest.keyClicks(dialog.name, "condition")
    assert dialog.list.item(1).text() == "condition"
    dialog.by["label"].setChecked(False)
    dialog.by["subject"].setChecked(True)
    assert [table.item(r, 0).text() for r in range(table.rowCount())] == ["s1", "s2", "s3"]
    table.setCurrentCell(0, 1)
    dialog.paste("s1\tHH\ns2\tLL\n")
    assert dialog.columns()[1] == Column("condition", "subject", {"s1": "HH", "s2": "LL"})
    assert "1 of the 3 subjects has no condition yet" in dialog.note.text()
    # by two levels: tuples of their values
    dialog.by["label"].setChecked(True)
    assert table.columnCount() == 3 and table.item(0, 1).text() == "RDMS"
    table.item(0, 2).setText("x")
    assert dialog.columns()[1] == Column("condition", ("subject", "label"), {("s1", "RDMS"): "x"})
    # names that are refused: the dialog stays open and says why
    for name, message in (("subject", "a level has that name"), ("region", "Two columns"), ("", "no name")):
        dialog.name.selectAll()
        QTest.keyClicks(dialog.name, name) if name else dialog._name_edited("")
        dialog.accept()
        assert message in dialog.error.text() and dialog.result() != QtWidgets.QDialog.DialogCode.Accepted
    dialog.remove_column()
    assert dialog.list.count() == 1
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted


def test_the_columns_of_the_recordings_are_saved(window, tmp_path):
    _project(tmp_path, (REC, REC2))
    w = window(tmp_path)
    assert w.columns() == [] and "region" not in w.status_model.frame().columns
    dialog = ColumnsDialog(w.columns(), w.session.status(None).index, w)
    dialog.add_column()
    dialog.name.selectAll()
    QTest.keyClicks(dialog.name, "region")
    dialog.table.setCurrentCell(0, 1)
    dialog.paste("DMS\nDMS")
    assert w.edit_columns(dialog)
    assert Dataset(tmp_path).load_columns() == [Column("region", "label", {"LDMS": "DMS", "RDMS": "DMS"})]
    # the table of the recordings has the column, its index the recordings
    frame = w.status_model.frame()
    assert list(frame["region"]) == ["DMS", "DMS"]
    assert list(frame.index.names) == list(RecordingId.LEVELS)
    # a file that does not load is said under the table
    (Path(tmp_path) / "etc" / "columns.json").write_text("{", encoding="utf-8")
    w.refresh_status()
    assert w.columns_message.isVisible() and "columns.json" in w.columns_message.text()
    assert "region" not in w.status_model.frame().columns


def test_templates_with_a_column_of_the_recordings(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    Dataset(tmp_path).save_columns([REGION])
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    form = w.template_form
    assert "region (by label)" in form.columns_note.text()
    recipe = RECIPES["shrink_region"]
    form.set_recipe(dataclasses.replace(recipe, columns=()))
    # the recipe takes the columns that its pooling names from the project
    assert w.recipe("templates") == recipe and recipe.columns == (REGION,)
    job = _run(w, "templates")
    assert job.state is JobState.DONE, job.error
    expected = recipe.tables(recipe.run(pre))
    for name, frame in expected.items():
        pd.testing.assert_frame_equal(w.tab_results["templates"]["tables"][name], frame, check_exact=True)
    assert list(expected["group_templates_0"].index.names) == ["region", "event_id", "offset"]
    # the Level view opens on the groups, the regions
    view = w.template_view
    assert view.level_view.level.currentText() == "region: 1"
    assert "Mean ± SEM of the 1 groups" == view.top_plot.getPlotItem().titleLabel.text
    assert view.stale.isHidden()
    # the column changed in the project: the templates are out of date
    Dataset(tmp_path).save_columns([Column("region", "label", {"LDMS": "DMS", "RDMS": "VS"})])
    w.read_columns()
    assert "columns of the recordings" in view.stale.text() and not view.stale.isHidden()
    # without the column, the level is not one of the recordings
    Dataset(tmp_path).save_columns([])
    w.read_columns()
    assert w.recipe("templates").columns == ()
    job = _run(w, "templates")
    assert job.state is JobState.FAILED and "region" in job.error


def test_templates_with_a_window_per_type(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    recipe = RECIPES["templates_per_type"]
    for step in STEPS:
        w.add_step(step)
    form = w.template_form
    form.set_recipe(recipe)
    table = form.event_types
    traces = w.ert_form.event_types
    # the types without a window of the recipe are not fitted; they have
    # the window of all types, that of the first type of the recipe
    assert _types_listed(form) == [
        (name, name in recipe.window) for name in
        ["NOREWmag", "REWmag", "chain_ipsilp", "first_ipsilp", "pel"]
    ]
    assert (table.all_start.value(), table.all_end.value()) == (-1.0, 2.0)
    # each type of the recipe has its own window, bold, in both tables;
    # ↺ is in the table of the traces, where the windows are set
    assert _own_shown(form) == set(recipe.window) == _own_shown(w.ert_form)
    assert table.table.isColumnHidden(RESET) and not traces.table.isColumnHidden(RESET)
    assert traces.reset_button("pel").isEnabled() and not traces.reset_button("chain_ipsilp").isEnabled()
    assert _windows_shown(form) == _windows_shown(w.ert_form) == {
        "NOREWmag": (0.0, 1.0), "REWmag": (-1.0, 2.0), "chain_ipsilp": (-1.0, 2.0),
        "first_ipsilp": (-1.0, 2.0), "pel": (-0.5, 1.5),
    }
    assert w.recipe("templates") == recipe
    job = _run(w, "templates")
    assert job.state is JobState.DONE
    expected = recipe.tables(recipe.run(pre))
    for name, frame in expected.items():
        pd.testing.assert_frame_equal(w.tab_results["templates"]["tables"][name], frame, check_exact=True)
    view = w.template_view
    assert [view.types.item(i).text() for i in range(view.types.count())] == ["NOREWmag", "REWmag", "pel"]
    # each template on top spans the window of its type
    top = summaries.template_top(expected)
    for name, start in (("NOREWmag", 0.0), ("REWmag", -1.0), ("pel", -0.5)):
        curve, _ = view.top_curves[name]
        np.testing.assert_array_equal(curve.yData, top.loc[name, "mean"].to_numpy())
        assert curve.xData[0] == start
    assert analysis_module._fit_info(job.result.fit)["window (s)"] == {
        "NOREWmag": [0.0, 1.0], "REWmag": [-1.0, 2.0], "pel": [-0.5, 1.5]
    }


def test_one_set_of_windows_for_the_traces_and_the_templates(analysis, tmp_path):
    _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    assert w.ert_form.checks.windows is w.template_form.checks.windows is w.windows
    traces, fitted = w.ert_form.event_types, w.template_form.event_types
    types = ["NOREWmag", "REWmag", "chain_ipsilp", "first_ipsilp", "pel"]
    # the table of the traces edits the windows: the window of all types
    # above it, a box per value, ↺, "As text…"; that of the templates
    # shows them, with "Set them on the ERTs…"
    assert traces.is_editable() and not fitted.is_editable()
    assert traces.all_row.isVisibleTo(traces) and not fitted.all_row.isVisibleTo(fitted)
    assert isinstance(traces.box("pel", START), QtWidgets.QDoubleSpinBox)
    assert isinstance(fitted.box("pel", START), QtWidgets.QLabel)
    assert not traces.table.isColumnHidden(RESET) and fitted.table.isColumnHidden(RESET)
    assert traces.text_button.isVisibleTo(traces) and not fitted.text_button.isVisibleTo(fitted)
    assert fitted.traces_button.isVisibleTo(fitted) and not traces.traces_button.isVisibleTo(traces)
    assert fitted.traces_button.text() == "Set them on the ERTs…"
    assert "use the windows of the ERTs" in fitted.note.text()
    assert fitted.hint.text().startswith("Check boxes: the types fitted. Basis:")
    # the types of the ERTs are opt-in; those of the templates come checked
    assert traces.checks.checked() == [] and fitted.checks.checked() == types
    assert traces.hint.text().startswith(f"{CHECK_TYPES}: none is checked.")
    traces.all_button.click()
    # one window for every type: every value is that of all types, grey
    # italic, and both recipes have one window
    assert traces.table.isColumnHidden(BASE_START) and not traces.baseline_row.isVisibleTo(traces)
    assert _windows_shown(w.ert_form) == _windows_shown(w.template_form) == {name: (-1.0, 2.0) for name in types}
    assert _own_shown(w.ert_form) == _own_shown(w.template_form) == set()
    assert w.recipe("erts").window == w.recipe("templates").window == (-1.0, 2.0)
    assert "Every type takes the window of all types" in traces.hint.text()
    # the window of all types, then one of a type's own, set in the
    # table of the traces: the templates have them too
    traces.all_start.setValue(-0.5)
    traces.all_end.setValue(1.5)
    assert w.template_form.values()["window"] == (-0.5, 1.5)
    traces.box("pel", START).setValue(0.0)
    traces.box("pel", END).setValue(3.0)
    assert fitted.box("pel", END).text() == "3.00" and fitted.box("pel", END).is_own()
    assert _own_shown(w.template_form) == {"pel"}
    every = {name: (0.0, 3.0) if name == "pel" else (-0.5, 1.5) for name in types}
    assert w.recipe("templates").window == w.recipe("erts").window == every
    assert "1 of 5 types have their own window" in traces.hint.text()
    # each run its own checks: the traces cut pel, the templates do not
    # fit it; and the other way round
    _check(fitted, "pel", False)
    assert w.recipe("templates").window == (-0.5, 1.5)
    assert w.recipe("templates").event_types == tuple(n for n in types if n != "pel")
    assert w.recipe("erts").window == every
    _check(traces, "first_ipsilp", False)
    assert "first_ipsilp" not in w.recipe("erts").window
    assert w.recipe("erts").event_types == tuple(n for n in types if n != "first_ipsilp")
    assert "first_ipsilp" in w.recipe("templates").event_types
    # a type that the traces do not cut keeps its window editable there,
    # as the templates take it
    assert traces.box("first_ipsilp", START).isEnabled()
    traces.box("first_ipsilp", START).setValue(-0.2)
    assert w.recipe("templates").window["first_ipsilp"] == (-0.2, 1.5)
    assert traces.window_of("first_ipsilp") == fitted.window_of("first_ipsilp") == (-0.2, 1.5)
    # the events tab marks the types each run takes
    traced, fitted_ = w._traced_fitted()
    assert traced == set(types) - {"first_ipsilp"} and fitted_ == set(types) - {"pel"}
    # the order of the types fitted counts: one not in the order of the
    # names, as a Shrink with penalties per type needs
    fitted.set_names(["pel", "REWmag"])
    values = w.template_form.values()
    assert list(values["window"]) == ["pel", "REWmag"] and values["event_types"] == ("pel", "REWmag")
    # ↺ gives a type the window of all types again, in both runs
    traces.reset_button("pel").click()
    assert w.template_form.values()["window"] == (-0.5, 1.5)
    traces.reset_button("first_ipsilp").click()
    fitted.all_button.click()
    traces.all_button.click()
    assert w.recipe("templates").window == w.recipe("erts").window == (-0.5, 1.5)
    # a window that ends before it starts: both forms refuse it
    traces.box("REWmag", END).setValue(-2.0)
    for form in (w.ert_form, w.template_form):
        with pytest.raises(ValueError, match="The window of 'REWmag' must end after it starts"):
            form.values()
    traces.reset_button("REWmag").click()
    traces.all_start.setValue(2.0)
    traces.all_end.setValue(1.0)
    with pytest.raises(ValueError, match="The window of all types must end after it starts"):
        w.template_form.values()
    traces.all_start.setValue(-1.0)
    traces.all_end.setValue(2.0)
    # a recipe of the templates in the form: its windows are those of
    # the traces too; a recipe whose windows say which types are fitted
    # is given back as it is until a type is checked or unchecked
    recipe = RECIPES["templates_per_type"]
    other = analysis(tmp_path)
    _use_every_type(other)
    for step in STEPS:
        other.add_step(step)
    other.template_form.set_recipe(recipe)
    assert other.recipe("templates") == recipe
    assert _windows_shown(other.ert_form) == {
        "NOREWmag": (0.0, 1.0), "REWmag": (-1.0, 2.0), "chain_ipsilp": (-1.0, 2.0),
        "first_ipsilp": (-1.0, 2.0), "pel": (-0.5, 1.5),
    }
    named = dataclasses.replace(recipe, event_types=("NOREWmag", "REWmag", "pel"))
    other.template_form.set_recipe(named)
    assert other.recipe("templates") == named
    other.template_form.set_recipe(recipe)
    assert other.recipe("templates") == recipe
    _check(other.template_form.event_types, "pel", False)
    _check(other.template_form.event_types, "pel", True)
    assert other.recipe("templates") == named


def test_a_window_of_a_type_changed_greys_both_runs_out(analysis, tmp_path):
    _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    form = w.template_form
    form.min_events.setValue(1)
    form.event_types.set_names(["REWmag", "pel"])
    traces = w.ert_form.event_types
    traces.all_button.click()
    traces.box("pel", START).setValue(-0.5)
    assert _run(w, "templates").state is JobState.DONE
    assert _run(w, "erts").state is JobState.DONE
    assert w.stale_changes("templates") == w.stale_changes("erts") == []
    traces.box("pel", START).setValue(0.0)
    assert w.stale_changes("templates") == w.stale_changes("erts") == ["form"]
    traces.box("pel", START).setValue(-0.5)
    assert w.stale_changes("templates") == w.stale_changes("erts") == []
    # the window of all types again: one window, not the recipes run
    traces.reset_button("pel").click()
    assert w.stale_changes("templates") == w.stale_changes("erts") == ["form"]
    # a type the templates do not fit: the traces are out of date, the
    # templates are not
    traces.box("pel", START).setValue(-0.5)
    traces.box("chain_ipsilp", END).setValue(4.0)
    assert w.stale_changes("templates") == [] and w.stale_changes("erts") == ["form"]


def test_the_fit_information_of_a_window_per_type():
    from types import SimpleNamespace

    fit = SimpleNamespace(
        pooling="all", event_types=["a", "b"], window={"a": (-1.0, 2.0), "b": (0.0, 1.0)},
        fs=10.0, rss=None, n_obs=None, penalties=None, cv_error=None,
    )
    assert analysis_module._fit_info(fit)["window (s)"] == {"a": [-1.0, 2.0], "b": [0.0, 1.0]}
    fit.window = (-1.0, 2.0)
    assert analysis_module._fit_info(fit)["window (s)"] == [-1.0, 2.0]


# ----------------------------------------------------------------------
# The windows of the event types: the model, the tables and the panels


def test_the_windows_of_the_types_and_the_values_of_the_forms(qtbot):
    windows = TypeWindows()
    model = TypeChecks(windows)
    changes = []
    model.changed.connect(lambda: changes.append(1))
    windows.set_types(["b", "a", "c"], {"a": 3, "b": 1, "c": 2})
    assert model.rows() == ["a", "b", "c"] and windows.count("a") == 3 and changes
    # one window for every type: pairs, and event_types None
    assert model.template_values() == {"window": (-1.0, 2.0), "event_types": None}
    assert model.trace_values(None) == {
        "window": (-1.0, 2.0), "method": None, "baseline_window": None, "event_types": None,
    }
    assert model.trace_values("z")["baseline_window"] == (-1.0, 0.0)
    # a type unchecked: both runs name the others, with one window still
    model.set_checked("b", False)
    assert model.template_values() == {"window": (-1.0, 2.0), "event_types": ("a", "c")}
    assert model.trace_values(None) == {
        "window": (-1.0, 2.0), "method": None, "baseline_window": None, "event_types": ("a", "c"),
    }
    model.set_checked("b", True)
    # a type with its own window: a dict, and event_types None while
    # every type is checked in the order of the names
    windows.set_own_window("c", (0.0, 1.0))
    every = {"a": (-1.0, 2.0), "b": (-1.0, 2.0), "c": (0.0, 1.0)}
    assert model.template_values() == {"window": every, "event_types": None}
    assert model.trace_values(None)["window"] == every
    model.set_checked("a", False)
    assert model.template_values() == {"window": {"b": (-1.0, 2.0), "c": (0.0, 1.0)},
                                       "event_types": ("b", "c")}
    model.set_checked("a", True)
    # another run over the same windows: its own checks, the same windows
    other = TypeChecks(windows)
    other.set_checked("c", False)
    assert other.template_values() == {"window": (-1.0, 2.0), "event_types": ("a", "b")}
    assert model.checked() == ["a", "b", "c"]
    other.set_checked("c", True)
    # the window of all types moves the types without their own
    windows.set_window((-2.0, 3.0))
    assert model.windows_of_checked() == {"a": (-2.0, 3.0), "b": (-2.0, 3.0), "c": (0.0, 1.0)}
    assert other.windows_of_checked() == model.windows_of_checked()
    # the baselines: one for every type, until one has its own; the
    # windows can be one pair with a baseline per type
    windows.reset("c")
    assert not windows.has_own("c") and windows.window_of("c") == (-2.0, 3.0)
    windows.set_own_baseline("a", (-0.5, 0.0))
    values = model.trace_values("baseline")
    assert values == {
        "window": (-2.0, 3.0), "method": "baseline",
        "baseline_window": {"a": (-0.5, 0.0), "b": (-1.0, 0.0), "c": (-1.0, 0.0)},
        "event_types": None,
    }
    assert model.trace_values(None)["baseline_window"] is None
    assert model.trace_values(None, keep_baseline=True)["baseline_window"] == values["baseline_window"]
    again = TypeChecks()
    again.windows.set_types(["a", "b", "c"])
    again.set_trace_recipe(values["window"], values["baseline_window"])
    assert again.trace_values("baseline") == values
    # a reset of the window alone keeps the own baseline
    windows.set_own_window("a", (0.0, 1.0))
    windows.reset("a", baseline=False)
    assert windows.own_window("a") is None and windows.own_baseline("a") == (-0.5, 0.0)
    windows.reset("a")
    assert not windows.has_own("a")
    # what the forms refuse
    windows.set_own_window("b", (1.0, 1.0))
    with pytest.raises(ValueError, match="The window of 'b' must end after it starts"):
        model.template_values()
    windows.reset("b")
    windows.set_baseline((0.0, -1.0))
    with pytest.raises(ValueError, match="The baseline of all types must end after it starts"):
        model.trace_values("z")
    windows.set_baseline((-1.0, 0.0))
    model.check_all(False)
    with pytest.raises(ValueError, match="Check at least one event type to fit"):
        model.template_values()
    with pytest.raises(ValueError, match=f"{CHECK_TYPES}: none is checked"):
        model.trace_values(None)
    model.check_all(True)
    # a recipe given to one run puts its windows into those of both
    model.set_template_recipe({"b": (0.5, 1.5), "c": (0.0, 2.0)}, None)
    assert windows.window() == (0.5, 1.5) and windows.own_windows() == {"b": (0.5, 1.5), "c": (0.0, 2.0)}
    assert model.checked() == ["b", "c"] and other.checked() == ["a", "b", "c"]
    assert other.trace_values(None)["window"] == {"a": (0.5, 1.5), "b": (0.5, 1.5), "c": (0.0, 2.0)}
    # a type that a step adds comes checked; one gone leaves the table
    # unless a recipe named it; the windows of the types stay
    windows.set_types(["a", "b", "d"])
    assert model.rows() == ["a", "b", "c", "d"] and model.checked() == ["b", "c", "d"]
    assert other.rows() == ["a", "b", "d"] and other.checked() == ["a", "b", "d"]
    model.set_names(None)
    model.set_checked("b", False)
    windows.set_types(["a", "b", "e"])
    assert model.rows() == ["a", "b", "e"] and model.checked() == ["a", "e"]
    assert windows.own_window("c") == (0.0, 2.0)
    # the traces: their types are opt-in, a type new to the table comes
    # unchecked, and one checked keeps its check while it is gone
    opt_in = TypeChecks(windows, checked=False)
    assert not opt_in.comes_checked and model.comes_checked
    assert opt_in.rows() == ["a", "b", "e"] and opt_in.checked() == []
    with pytest.raises(ValueError, match=f"{CHECK_TYPES}: none is checked"):
        opt_in.trace_values(None)
    opt_in.set_checked("e", True)
    assert opt_in.trace_values(None) == {
        "window": (0.5, 1.5), "method": None, "baseline_window": None, "event_types": ("e",),
    }
    windows.set_types(["a", "b", "f"])
    assert opt_in.checked() == [] and model.checked() == ["a", "f"]
    windows.set_types(["a", "b", "e", "f"])
    assert opt_in.checked() == ["e"]
    # every type checked is every type: event_types None
    opt_in.check_all(True)
    assert opt_in.trace_values(None)["event_types"] is None
    # reset: none is checked, as in another derivative
    opt_in.reset()
    assert opt_in.checked() == [] and opt_in.rows() == ["a", "b", "e", "f"]
    # a recipe given back checks exactly its types, in their order
    opt_in.set_trace_recipe((-1.0, 2.0), None, ("f", "a"))
    assert opt_in.checked() == ["f", "a"]
    assert opt_in.trace_values(None) == {
        "window": (-1.0, 2.0), "method": None, "baseline_window": None, "event_types": ("f", "a"),
    }
    opt_in.set_trace_recipe((-1.0, 2.0), None)
    assert opt_in.checked() == ["a", "b", "e", "f"] and opt_in.trace_values(None)["event_types"] is None


def test_the_recipes_given_back_by_the_windows_of_the_types(qtbot):
    types = ["NOREWmag", "REWmag", "chain_ipsilp", "first_ipsilp", "pel"]
    for name, recipe in RECIPES.items():
        if not hasattr(recipe, "window"):
            continue
        # the types of the traces are opt-in; those of the templates not
        model = TypeChecks(checked=isinstance(recipe, TemplateRecipe))
        model.windows.set_types(types)
        if isinstance(recipe, TemplateRecipe):
            model.set_template_recipe(recipe.window, recipe.event_types)
            assert model.template_values() == {
                "window": recipe.window, "event_types": recipe.event_types,
            }, name
        else:
            model.set_trace_recipe(recipe.window, recipe.baseline_window, recipe.event_types)
            keep = recipe.method is None and recipe.baseline_window is not None
            assert model.trace_values(recipe.method, keep_baseline=keep) == {
                "window": recipe.window, "method": recipe.method,
                "baseline_window": recipe.baseline_window, "event_types": recipe.event_types,
            }, name
            # exactly its types checked, or every type
            expected = types if recipe.event_types is None and not isinstance(recipe.window, dict) else (
                list(recipe.event_types or recipe.window)
            )
            assert model.checked() == expected, name
        # a dict: the window of all types is its first; every type in it
        # has its own, and the others are unchecked
        if isinstance(recipe.window, dict):
            assert model.windows.window() == tuple(next(iter(recipe.window.values())))
            assert set(model.windows.own_windows()) == set(recipe.window)
            if getattr(recipe, "event_types", None) is None:
                assert set(model.checked()) == set(recipe.window)


def test_the_bases_of_the_types(qtbot):
    windows = TypeWindows()
    checks = TypeChecks(windows)
    bases = TypeBases(windows)
    table = WindowTable(checks, editable=False, bases=bases)
    qtbot.addWidget(table)
    windows.set_types(["cs", "press"], {"cs": 12, "press": 300})
    windows.set_own_window("cs", (-4.0, 132.0))
    both = ["cs", "press"]

    def values(name):
        return table.table.cellWidget(table.row_of(name), VALUES)

    # before the rate of the signal: free values, and no count of them
    assert bases.basis_of("cs") is None and bases.recipe_value(both) is None
    assert values("cs").text() == ""
    # the guidance: a long window on break_basis, with a break at the end
    # of events of a fixed duration; a short one free
    bases.set_context(15.9, {"cs": 120.0})
    long = ("break", 32, {"breaks": (0.0, 120.0)})
    assert bases.basis_of("cs") == long and bases.basis_of("press") is None
    assert not bases.has_own("cs") and bases.recipe_value(both) == {"cs": long}
    cell = table.basis_cell("cs")
    assert cell.kind.currentText() == "break" and cell.n_basis.value() == 32
    assert cell.kind.font().italic() and not cell.kind.font().bold() and not cell.reset.isEnabled()
    assert values("cs").text() == "32 for 2163 samples"
    assert "sum of 32 functions (break, 32 · 0, 120 s)" in values("cs").toolTip()
    assert values("press").text() == "48, one per sample"
    assert not table.basis_cell("press").n_basis.isVisibleTo(table)
    # the default follows the window
    windows.set_own_window("cs", (-1.0, 2.0))
    assert bases.basis_of("cs") is None and table.basis_cell("cs").kind.currentText() == "free"
    windows.set_own_window("cs", (-4.0, 132.0))
    # a basis of its own, chosen in the table
    cell = table.basis_cell("cs")
    cell.kind.setCurrentIndex(cell.kind.findData("bspline"))
    assert bases.basis_of("cs") == ("bspline", 32) and bases.has_own("cs")
    assert cell.kind.font().bold() and cell.reset.isEnabled()
    cell.n_basis.setValue(24)
    assert bases.basis_of("cs") == ("bspline", 24)
    press = table.basis_cell("press")
    press.kind.setCurrentIndex(press.kind.findData("break"))
    assert bases.recipe_value(both) == {"cs": ("bspline", 24), "press": ("break", 32)}
    assert values("press").text() == "32 for 48 samples"
    # one basis for every type: given as one
    bases.set_basis("cs", ("break", 32))
    assert bases.recipe_value(both) == ("break", 32)
    assert bases.recipe_value(["press"]) == ("break", 32)
    # ↺: the default of the window again
    table.basis_cell("cs").reset.click()
    assert not bases.has_own("cs") and bases.basis_of("cs") == long
    # what a window refuses: more functions than samples, too few for
    # the breaks
    bases.set_basis("press", ("bspline", 60))
    with pytest.raises(ValueError, match="60 functions for the 48 samples"):
        bases.recipe_value(both)
    assert values("press").text() == "refused"
    bases.set_basis("press", None)
    bases.set_basis("cs", ("break", 6, {"breaks": (0.0, 120.0)}))
    with pytest.raises(ValueError, match="The basis of 'cs'"):
        bases.recipe_value(both)
    bases.reset("cs")
    # the keywords in their dialog; one that the window refuses keeps it
    # open, and the basis as it was
    dialog = BasisDialog(bases, "cs")
    assert dialog.breaks.text() == "0, 120" and dialog.n_basis.value() == 32
    assert dialog.first.value() == 1.0 and dialog.ratio.value() == 1.5
    dialog.breaks.setText("0, 60")
    dialog.multiplicity.setValue(4)
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    own = ("break", 32, {"breaks": (0.0, 60.0), "multiplicity": 4})
    assert bases.basis_of("cs") == own
    dialog = BasisDialog(bases, "cs")
    dialog.n_basis.setValue(5)
    dialog.accept()
    assert dialog.result() != QtWidgets.QDialog.DialogCode.Accepted
    assert "The basis of 'cs'" in dialog.error.text() and bases.basis_of("cs") == own
    dialog = BasisDialog(bases, "press")
    assert not dialog._rows.isRowVisible(dialog.breaks) and not dialog._rows.isRowVisible(dialog.n_basis)
    dialog.kind.setCurrentIndex(dialog.kind.findData("raised_cosine"))
    dialog.n_basis.setValue(12)
    dialog.accept()
    assert bases.basis_of("press") == ("raised_cosine", 12)
    # where the functions are largest, for the ticks on the traces
    peaks = bases.peaks(both)
    assert set(peaks) == {"cs", "press"} and len(peaks["cs"]) == 32 and len(peaks["press"]) == 12
    # a recipe given back: each type the basis that it gives it
    bases.set_recipe({"cs": ("break", 16)})
    assert bases.basis_of("press") is None and bases.has_own("press") and bases.has_own("cs")
    assert bases.recipe_value(both) == {"cs": ("break", 16)}
    bases.set_recipe(("bspline", 8))
    assert bases.recipe_value(both) == ("bspline", 8)
    same = {"cs": ("bspline", 8), "press": ("bspline", 8)}
    bases.set_recipe(same)
    assert bases.recipe_value(both) == same
    assert bases.recipe_value(["cs"]) == same
    table.basis_cell("press").n_basis.setValue(9)
    assert bases.recipe_value(both) == {"cs": ("bspline", 8), "press": ("bspline", 9)}
    assert basis_text(("break", 32, {"breaks": (0.0, 120.0), "ratio": 2.0})) == "break, 32 · 0, 120 s · ratio 2"
    assert basis_text(None) == "free" and basis_text(("raised_cosine", 6)) == "raised cosine, 6"


def test_the_bases_of_the_templates_in_the_app(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    form = w.template_form
    panels = w.ert_view.panels
    # windows of -1 to 2 s at 10 Hz: free values, no ticks
    assert form.bases.fs() == 10.0
    assert w.recipe("templates").basis is None and panels.bases == {}
    # a long window: break_basis by default, its peaks ticked on the
    # panel of its type
    w.ert_form.event_types.box("pel", END).setValue(20.0)
    recipe = w.recipe("templates")
    assert recipe.basis == {"pel": ("break", 32)}
    assert set(panels.bases) == {"pel"} and len(panels.bases["pel"]) == 32
    np.testing.assert_allclose(
        panels.bases["pel"], form.bases.peaks(["pel"])["pel"]
    )
    # a basis chosen in the table: the recipe, and the result greyed out
    w.ert_form.event_types.box("pel", END).setValue(1.5)
    assert w.recipe("templates").basis is None
    assert _run(w, "templates").state is JobState.DONE
    assert w.stale_changes("templates") == []
    cell = form.event_types.basis_cell("REWmag")
    cell.kind.setCurrentIndex(cell.kind.findData("bspline"))
    cell.n_basis.setValue(6)
    assert w.recipe("templates").basis == {"REWmag": ("bspline", 6)}
    assert w.stale_changes("templates") == ["form"]
    assert set(panels.bases) == {"REWmag"}
    job = _run(w, "templates")
    assert job.state is JobState.DONE and w.stale_changes("templates") == []
    expected = w.recipe("templates")
    for name, table in expected.tables(expected.run(pre)).items():
        pd.testing.assert_frame_equal(w.tab_results["templates"]["tables"][name], table, check_exact=True)
    # a type that the templates do not fit has no basis in the recipe
    _check(form.event_types, "REWmag", False)
    assert w.recipe("templates").basis is None and panels.bases == {}
    _check(form.event_types, "REWmag", True)
    # saved and opened again: the bases come back with it
    assert w.save_analysis("bases")
    cell.reset.click()
    assert w.recipe("templates").basis is None
    w.open_analysis("bases")
    assert w.recipe("templates") == expected
    assert form.bases.has_own("REWmag") and form.bases.basis_of("REWmag") == ("bspline", 6)


def test_the_table_of_the_windows_and_their_text(qtbot):
    table = WindowTable(counts=True)
    qtbot.addWidget(table)
    model, windows = table.checks, table.windows
    table.set_types(["pel", "mag"], {"pel": 12, "mag": 30})
    table.show()
    colors_ = type_colors(["mag", "pel"])
    # a row per type: its box, its colour and name, and its events
    assert [table.table.item(r, 0).text() for r in range(2)] == ["mag", "pel"]
    assert [table.table.item(r, 1).text() for r in range(2)] == ["30", "12"]
    icon = table.table.item(1, 0).icon().pixmap(11, 11).toImage()
    assert icon.pixelColor(5, 5).name() == QtGui.QColor(colors_["pel"]).name()
    # the baselines only when they are asked for
    assert table.table.isColumnHidden(BASE_START) and not table.baselines_shown()
    table.set_baselines_shown(True)
    assert not table.table.isColumnHidden(BASE_END) and table.baseline_row.isVisibleTo(table)
    # a value typed gives the type its own; the windows and the table agree
    table.box("pel", BASE_END).setValue(-0.2)
    assert windows.own_baseline("pel") == (-1.0, -0.2)
    assert table.box("pel", BASE_START).is_own() and not table.box("pel", START).is_own()
    assert table.reset_button("pel").isEnabled() and not table.reset_button("mag").isEnabled()
    windows.set_own_window("mag", (0.0, 4.0))
    assert (table.box("mag", START).value(), table.box("mag", END).value()) == (0.0, 4.0)
    table.all_start.setValue(-3.0)
    assert windows.window() == (-3.0, 2.0) and table.box("pel", START).value() == -3.0
    # without the baselines, ↺ leaves a baseline of the type's own alone
    table.set_baselines_shown(False)
    assert not table.reset_button("pel").isEnabled()
    table.set_baselines_shown(True)
    table.reset_button("pel").click()
    assert not windows.has_own("pel")
    # the windows as text, and back
    assert model.windows_text() == "mag: 0.0, 4.0; pel: -3.0, 2.0"
    assert model.baselines_text() == "-1.0, 0.0"
    dialog = WindowTextDialog(model, baselines=True)
    qtbot.addWidget(dialog)
    assert dialog.windows.text() == model.windows_text()
    dialog.windows.setText("pel: -0.5, 1.5")
    dialog.baselines.setText("pel: -0.5, x")
    dialog.accept()
    assert "is not a number" in dialog.error.text()
    assert windows.own_windows() == {"mag": (0.0, 4.0)}
    dialog.baselines.setText("-2, 0")
    dialog.accept()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    assert model.checked() == ["pel"] and windows.own_windows() == {"pel": (-0.5, 1.5)}
    assert windows.baseline() == (-2.0, 0.0) and windows.window() == (-0.5, 1.5)
    model.set_text("-1, 2")
    assert windows.window() == (-1.0, 2.0) and windows.own_windows() == {}
    assert model.checked() == ["pel"]
    with pytest.raises(ValueError, match="give one"):
        model.set_text("")
    # a table that shows the windows: labels, no ↺, and the button that
    # asks for the traces
    shown = WindowTable(TypeChecks(windows), editable=False)
    qtbot.addWidget(shown)
    asked = []
    shown.traces_requested.connect(lambda: asked.append(1))
    windows.set_own_window("mag", (0.5, 1.0))
    assert shown.box("mag", START).text() == "0.50" and shown.box("mag", START).is_own()
    assert shown.box("pel", START).font().italic()
    shown.traces_button.click()
    assert asked == [1]


def _panel_point(panels, name, time, strip=False):
    """Where a time is, half way up the panel of a type (or its strip),
    on the screen of the panels, once Qt has laid them out."""
    QtWidgets.QApplication.processEvents()
    panel = panels.panels[name]
    vb = (panel.strip if strip else panel.plot).getViewBox()
    y = sum(vb.viewRange()[1]) / 2
    return panels.plots.mapFromScene(vb.mapViewToScene(QtCore.QPointF(time, y)))


def _double_click_panel(panels, name, time) -> None:
    """A double click on the panel of a type, as a mouse sends it."""
    widget = panels.plots.viewport()
    p = _panel_point(panels, name, time, strip=True)
    for kind, buttons in (
        (QtCore.QEvent.Type.MouseButtonPress, LEFT),
        (QtCore.QEvent.Type.MouseButtonRelease, NO_BUTTON),
        (QtCore.QEvent.Type.MouseButtonDblClick, LEFT),
        (QtCore.QEvent.Type.MouseButtonRelease, NO_BUTTON),
    ):
        _send(widget, kind, p, LEFT, buttons, NO_MODIFIER)


def _pen_style(panel):
    return panel.region.lines[0].pen.style()


def _span(grid, plot) -> int:
    """The columns of the grid that a plot takes."""
    return len({col for _, col in grid.items[plot]})


def test_the_window_panels_of_simulated_presses_and_rewards(qtbot):
    from test_workbench import _simulated_events

    events = _simulated_events()
    ids = events.index.get_level_values("event_id")
    counts = ids.value_counts()
    checks = TypeChecks()
    checks.windows.set_types(["press", "reward"], counts.to_dict())
    panels = WindowPanels()
    qtbot.addWidget(panels)
    panels.set_checks(checks)
    panels.set_fs(10.0)
    panels.set_events(events)
    panels.resize(1200, 800)
    panels.show()
    qtbot.waitExposed(panels)
    assert panels.snap.text() == "Snap to the samples (10 Hz)" and panels.snap.isChecked()
    # a panel per type, titled in its colour with its number of events
    # and its window, on the axis of its window and the margin
    assert list(panels.panels) == ["press", "reward"]
    for name, color in type_colors(["press", "reward"]).items():
        title = panels.panels[name].title.text
        assert color in title and f"{counts[name]} events" in title and "-1 to 2 s (all types)" in title
    assert panel_span((-1.0, 2.0)) == (-3.0, 4.0)
    for panel in panels.panels.values():
        np.testing.assert_allclose(panel.plot.getViewBox().viewRange()[0], (-3.0, 4.0))
        np.testing.assert_allclose(panel.strip.getViewBox().viewRange()[0], (-3.0, 4.0))
        assert panel.region.getRegion() == (-1.0, 2.0)
        assert _pen_style(panel) == QtCore.Qt.PenStyle.DashLine
    # a window dragged: the type's own, at whole samples, solid; the
    # table of a form over the same windows follows
    table = WindowTable(checks)
    qtbot.addWidget(table)
    panel = panels.panels["reward"]
    panel.region.setRegion((-1.53, -0.04))
    assert checks.windows.own_window("reward") == (-1.5, 0.0)
    assert tuple(panel.region.getRegion()) == (-1.5, 0.0)
    assert _pen_style(panel) == QtCore.Qt.PenStyle.SolidLine
    assert table.box("reward", START).value() == -1.5 and table.box("reward", START).is_own()
    assert "-1.5 to 0 s" in panel.title.text and "all types" not in panel.title.text
    # the axis follows the window once the drag ends
    panel.region.sigRegionChangeFinished.emit(panel.region)
    np.testing.assert_allclose(panel.plot.getViewBox().viewRange()[0], panel_span((-1.5, 0.0)))
    # at whole samples, as the offsets of a template are, and a sample
    # long at least
    assert snapped((0.03, 3.04), 10.0) == (0.0, 3.0)
    assert snapped((0.21, 0.24), 10.0) == (0.2, 0.3)
    # not snapped: where it is dropped
    panels.snap.setChecked(False)
    panel.region.setRegion((-1.53, -0.04))
    assert checks.windows.own_window("reward") == (-1.53, -0.04)
    panels.snap.setChecked(True)
    panel.region.setRegion((-1.5, 0.0))
    # a value typed in the table moves the panel, and its axis
    table.box("press", END).setValue(3.0)
    assert tuple(panels.panels["press"].region.getRegion()) == (-1.0, 3.0)
    np.testing.assert_allclose(panels.panels["press"].plot.getViewBox().viewRange()[0], (-3.0, 5.0))
    # the notes: the press that earned each reward is in its window
    panels.update_notes()
    table_ = window_overlaps(events, {"press": (-1.0, 3.0), "reward": (-1.5, 0.0)})
    expected = [
        (name, other, row["share"], row["per_window"]) for (name, other), row in table_.iterrows()
        if row["share"] >= OVERLAP_NOTE
    ]
    assert sorted(panels.overlaps) == sorted(expected)
    assert any(name == "reward" and other == "press" and share == 1.0
               for name, other, share, _ in panels.overlaps)
    assert "reward: 100% of its windows hold an event of press" in panels.legend_text
    assert "The longest window, press, is 4 s: 40 offsets at 10 Hz." in panels.legend_text
    # a long window counts the events of another type in it
    checks.windows.set_own_window("press", (-30.0, 30.0))
    panels.update_notes()
    per_window = window_overlaps(events, {"press": (-30.0, 30.0)}).loc[("press", "press"), "per_window"]
    assert per_window >= PER_WINDOW_NOTE
    assert f"press: {per_window:.3g} press events per window" in panels.legend_text
    # ... and takes two columns of the grid, on its own row when one is
    # left
    assert panels.panels["press"].plot.getViewBox().viewRange()[0][1] == pytest.approx(45.0)
    assert _span(panels.plots.ci, panels.panels["press"].plot) == 2
    assert _span(panels.plots.ci, panels.panels["reward"].plot) == 1
    table.box("press", START).setValue(-1.0)
    table.box("press", END).setValue(3.0)
    assert _span(panels.plots.ci, panels.panels["press"].plot) == 1
    # the strips: the events of each type around those of the panel's
    # type, per event and per second, as a loop over the pairs counts them
    panels.set_events(events)
    for name in ("press", "reward"):
        span = panels.span_of(name)
        edges, rates = panels.strips[name]
        width = bin_width(span)
        np.testing.assert_allclose(edges[1] - edges[0], width)
        assert edges[0] == span[0] and edges[-1] >= span[1]
        pairs = summaries.relative_onsets(events, span)
        for other in ("press", "reward"):
            of = pairs[(pairs["event_id"] == name) & (pairs["other"] == other)]
            n = np.histogram(of["latency"].to_numpy(), edges)[0]
            got = rates.get(other, np.zeros(len(edges) - 1))
            np.testing.assert_allclose(got * counts[name] * width, n, atol=1e-9)
        # stacked: the tallest stack takes most of its strip
        panel = panels.panels[name]
        top = max(float(np.max(item.opts["y0"] + item.opts["height"])) for item in panel.bars)
        assert top == pytest.approx(0.72)
    assert "<b>Strips</b>: where the other events fall" in panels.legend_text
    panels.other_events.setChecked(False)
    assert all(panel.bars == [] for panel in panels.panels.values())
    assert "Strips" not in panels.legend_text
    panels.other_events.setChecked(True)
    # the recordings kept: the strips and the notes count their events
    subjects = sorted(set(events.index.get_level_values("subject")))
    panels.set_only({"subject": subjects[:1]})
    kept = events[events.index.get_level_values("subject") == subjects[0]]
    edges, rates = panels.strips["reward"]
    pairs = summaries.relative_onsets(kept, panels.span_of("reward"), event_types=["reward"])
    n = np.histogram(pairs[pairs["other"] == "press"]["latency"].to_numpy(), edges)[0]
    n_reward = int((kept.index.get_level_values("event_id") == "reward").sum())
    np.testing.assert_allclose(rates["press"] * n_reward * (edges[1] - edges[0]), n, atol=1e-9)
    panels.set_only(None)
    # where the basis of a type puts its functions: ticks in its strip
    panels.set_bases({"reward": [-1.0, -0.5, 0.0]})
    x, y = panels.panels["reward"].ticks.getData()
    np.testing.assert_allclose(x, [-1.0, -1.0, -0.5, -0.5, 0.0, 0.0])
    assert panels.panels["press"].ticks.getData()[0] is None or not len(panels.panels["press"].ticks.getData()[0])
    assert "<b>Ticks</b>" in panels.legend_text
    # a double click on a panel gives its type the window of all types
    _double_click_panel(panels, "reward", panels.span_of("reward")[1] - 0.5)
    panel = panels.panels["reward"]
    assert checks.windows.own_window("reward") is None
    assert tuple(panel.region.getRegion()) == checks.windows.window()
    assert _pen_style(panel) == QtCore.Qt.PenStyle.DashLine
    # a type that the run does not take has no panel; with none, a hint
    assert not panels.empty.isVisibleTo(panels) and panels.empty_text() == ""
    checks.set_checked("reward", False)
    assert list(panels.panels) == ["press"]
    checks.set_checked("press", False)
    assert panels.panels == {} and panels.rows() == []
    assert panels.empty.isVisibleTo(panels) and not panels.scroll.isVisibleTo(panels)
    assert panels.empty.text() == panels.empty_text()
    assert panels.empty_text().startswith(f"{CHECK_TYPES}, in the table of the form beside")
    checks.set_checked("press", True)
    assert list(panels.panels) == ["press"] and not panels.empty.isVisibleTo(panels)
    assert panels.panels["press"].region.movable
    # the curves given, greyed out of date while the windows are not
    curves = {"press": [
        window_panels.Curve("session 1", np.array([-1.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.5]),
                            np.array([0.1, 0.1, 0.1]), "#440154"),
        window_panels.Curve("every session", np.array([-1.0, 0.0, 1.0]), np.array([0.0, 0.8, 0.4]),
                            None, "#000000", dashed=True),
    ]}
    panels.set_curves(curves, [("session 1", "#440154", False), ("every session", "#000000", True)],
                      "Curves per session")
    press = panels.panels["press"]
    drawn = [item for item in press.items if type(item).__name__ == "PlotDataItem"]
    assert len(drawn) == 2 and len(press.items) == 3  # two curves and a band
    assert drawn[1].opts["pen"].style() == QtCore.Qt.PenStyle.DashLine
    assert "<b>Curves per session</b>" in panels.legend_text and "every session" in panels.legend_text
    panels.set_stale(True)
    assert all(item.opacity() == themes.STALE_OPACITY for item in press.items)
    assert press.region.opacity() == 1.0
    panels.set_stale(False)
    # the heat maps: a row per unit, a line between the groups, and the
    # windows drawn over them as lines
    panels.set_mode("heat maps")
    rows = window_panels.HeatRows(
        np.arange(12.0).reshape(4, 3) - 6, np.array([-1.0, 0.0, 1.0]),
        [(1.0, "ses 1"), (3.0, "ses 2")], [2],
    )
    panels.set_heat({"press": rows}, "<b>Rows</b>: each recording")
    press = panels.panels["press"]
    image = press.items[0]
    assert image.image.shape == (4, 3) and image.levels[0] == -image.levels[1]
    assert [line.value() for line in press.lines] == [2]
    assert press.region.brush.color().alpha() == 0
    assert press.plot.getViewBox().yInverted()
    assert "<b>Rows</b>: each recording" in panels.legend_text
    # the margin of the axes, as the traces are cut
    panels.set_margin((0.5, 0.0))
    np.testing.assert_allclose(panels.panels["press"].plot.getViewBox().viewRange()[0], (-3.0, 5.0))
    # the windows of the types the run takes, for the trace of a recording
    assert panels.windows_shown() == {"press": (-1.0, 3.0)}


def test_the_windows_on_the_traces_in_the_app(analysis, qtbot, tmp_path):
    pre = _preprocessed(tmp_path)
    dataset = pre.dataset
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    events = EVENTS.run(pre)
    counts = events.index.get_level_values("event_id").value_counts().to_dict()
    view, panels = w.ert_view, w.ert_view.panels
    traces, fitted = w.ert_form.event_types, w.template_form.event_types
    # "Set them on the traces…" in the form of the templates shows the
    # windows on the panels of the traces
    assert view.windows_mode() is None and view.recording_windows() is None
    fitted.traces_button.click()
    assert w.results.currentWidget() is w.ert_tab
    assert view.windows_mode() == "means" and view.stack.currentWidget() is panels
    assert not view.event_type.isVisibleTo(view) and view.only.isVisibleTo(view)
    assert (view.unit_label.text(), view.group_label.text()) == ("Mean over", "Curves per")
    # the types are opt-in: no panel but a hint until one is checked
    assert panels.rows() == [] and panels.panels == {} and panels.empty.isVisibleTo(panels)
    traces.all_button.click()
    assert not panels.empty.isVisibleTo(panels)
    assert panels.rows() == traces.checks.rows() == sorted(counts)
    assert panels.snap.text() == "Snap to the samples (10 Hz)"
    assert "No ERTs yet" in panels.info.text()
    for name, n in counts.items():
        assert f"{n} events" in panels.panels[name].title.text
    # a window dragged: both forms change, at whole samples
    panel = panels.panels["pel"]
    panel.region.setRegion((0.03, 3.04))
    assert w.windows.window_of("pel") == (0.0, 3.0)
    assert w.template_form.values()["window"]["pel"] == (0.0, 3.0)
    assert w.ert_form.values()["window"]["pel"] == (0.0, 3.0)
    assert traces.box("pel", END).value() == 3.0 and traces.box("pel", END).is_own()
    assert fitted.box("pel", END).text() == "3.00"
    # a value typed in the form moves the panel
    traces.box("REWmag", START).setValue(-2.0)
    assert tuple(panels.panels["REWmag"].region.getRegion()) == (-2.0, 2.0)
    # the trace of the recording shows the windows, as spans, live
    rec = w.recording_view
    assert rec.events_shown_as() == "spans"
    own = events.xs(astuple(REC), level=list(RecordingId.LEVELS))
    names = own.index.get_level_values("event_id")
    onsets = fp.index_seconds(own.index.get_level_values("onset"))
    pel = np.sort(onsets[names == "pel"])
    np.testing.assert_allclose(rec.spans["pel"].spans, np.c_[pel, pel + 3.0])
    panel.region.setRegion((0.5, 1.5))
    np.testing.assert_allclose(rec.spans["pel"].spans, np.c_[pel + 0.5, pel + 1.5])
    assert rec.windows == traces.checks.windows_of_checked()
    # a type that the ERTs do not cut has no span, and no panel
    _check(traces, "pel", False)
    assert "pel" not in rec.spans
    assert "pel" not in panels.panels and "REWmag" in panels.panels
    _check(traces, "pel", True)
    assert panels.panels["pel"].region.getRegion() == (0.5, 1.5)
    # "Show on the recording" off: the spans of the events' durations
    panels.on_recording.setChecked(False)
    assert rec.windows is None
    durations = own["duration"].to_numpy()[names == "pel"]
    np.testing.assert_allclose(rec.spans["pel"].spans, np.sort(np.c_[pel, pel + durations], axis=0))
    panels.on_recording.setChecked(True)
    assert rec.windows == traces.checks.windows_of_checked()
    # another view: the windows are no longer on the recording
    view.show.setCurrentIndex(0)
    assert view.recording_windows() is None and rec.windows is None
    view.show.setCurrentIndex(4)
    # a double click on a panel: the window of all types again
    _double_click_panel(panels, "pel", 3.0)
    assert w.windows.own_window("pel") is None and not traces.box("pel", START).is_own()
    # the notes, once the windows rest
    qtbot.waitUntil(lambda: not panels.later.isActive(), timeout=2000)
    shares = window_overlaps(events, {n: w.windows.window_of(n) for n in panels.rows()})
    assert sorted(o[:3] for o in panels.overlaps) == sorted(
        (name, other, row["share"]) for (name, other), row in shares.iterrows()
        if row["share"] >= OVERLAP_NOTE
    )
    # the traces, cut wider than their windows: the panels show them
    # past the windows; what is shown in the other views, saved and
    # exported is cut to the windows, as the recipe and its script cut
    w.ert_form.margin_share.setValue(50)
    w.ert_form.margin_least.setValue(1.0)
    assert w.ert_form.margin_value() == (0.5, 1.0)
    assert w.recipe("erts") == dataclasses.replace(w.recipe("erts"))  # the margin is not in it
    np.testing.assert_allclose(panels.panels["pel"].plot.getViewBox().viewRange()[0], (-2.5, 3.5))
    recipe = w.recipe("erts")
    assert _run(w, "erts").state is JobState.DONE
    expected = recipe.run(pre)
    wide = w.tab_results["erts"]["wide"]
    pd.testing.assert_frame_equal(wide, recipe.wide((0.5, 1.0)).run(pre), check_exact=True)
    pd.testing.assert_frame_equal(w.tab_results["erts"]["tables"]["erts"], expected, check_exact=True)
    # pel's window, -1 to 2 s, with a margin of half of it each side
    offsets = wide.xs("pel", level="event_id").index.get_level_values("offset")
    assert (offsets.min(), offsets.max()) == (-25, 35)
    offsets = expected.xs("pel", level="event_id").index.get_level_values("offset")
    assert (offsets.min(), offsets.max()) == (-10, 20)
    assert w.save_analysis("ana")
    pd.testing.assert_frame_equal(dataset.load_analysis("ana").tables["erts"], expected, check_exact=True)
    written = w.export(tmp_path / "out")
    exported = pd.read_parquet(next(p for p in written if p.name.startswith("erts")))
    pd.testing.assert_frame_equal(exported, expected, check_exact=True)
    # the means on the panels: a curve per group of the level chosen,
    # each the mean over the unit chosen, and the mean of every group
    # dashed, over the traces cut wide
    assert view.unit.currentData() == "subject"
    assert view.group_level() == "label"
    summary = summaries.ert_summary(wide, 10.0, unit=["subject"], by=("label",))
    every = summaries.ert_summary(wide, 10.0, unit=["subject"])
    curves = panels.curves["pel"]
    labels = sorted(set(wide.index.get_level_values("label")))
    assert [c.label for c in curves] == [f"label {v}" for v in labels] + ["every label"]
    rows = summary.xs(("pel", labels[0]), level=["event_id", "label"])
    np.testing.assert_array_equal(curves[0].mean, rows["mean"].to_numpy())
    np.testing.assert_array_equal(curves[0].seconds, rows.index.to_numpy(dtype=float))
    assert curves[0].seconds[0] == -2.5
    np.testing.assert_array_equal(curves[-1].mean, every.xs("pel", level="event_id")["mean"].to_numpy())
    assert curves[-1].dashed and curves[-1].spread is None
    assert curves[0].color != curves[1].color
    assert "A curve per label, each the mean of the subject means" in panels.info.text()
    # one curve: the mean of the type in its colour, with its band
    view.group_by.setCurrentIndex(view.group_by.findData(""))
    assert len(panels.curves["pel"]) == 1 and panels.curves["pel"][0].color == type_color(4)
    view.group_by.setCurrentIndex(view.group_by.findData("label"))
    # only some recordings: the means and the strips of theirs
    view.set_only({"label": [labels[0]]})
    assert view.only.text() == f"label {labels[0]}"
    assert [c.label for c in panels.curves["pel"]] == [f"label {labels[0]}", "every label"]
    assert panels.only == {"label": [labels[0]]}
    assert w.recipe("erts") == recipe
    view.set_only(None)
    assert view.only.text() == "every recording"
    # the heat maps: a row per recording, sorted by the groups, with a
    # line between them
    view.show.setCurrentIndex(5)
    assert panels.mode == "heat maps"
    assert (view.unit_label.text(), view.group_label.text()) == ("Rows", "Sorted by")
    view.unit.setCurrentIndex(view.unit.findData("recording"))
    heat = panels.heat["pel"]
    means = summaries.ert_unit_means(wide, "pel", 10.0, order=["label"])
    np.testing.assert_array_equal(heat.values, means.to_numpy(dtype=float))
    assert heat.lines == [1] and [text for _, text in heat.ticks] == labels
    assert "A row per recording" in panels.info.text()
    # a row per event
    view.unit.setCurrentIndex(view.unit.findData(None))
    assert panels.heat["pel"].values.shape[0] == counts["pel"]
    # out of date: the traces greyed, the windows not
    view.show.setCurrentIndex(4)
    traces.box("pel", END).setValue(2.5)
    assert w.stale_changes("erts") == ["form"]
    pel = panels.panels["pel"]
    assert all(item.opacity() == themes.STALE_OPACITY for item in pel.items)
    assert pel.region.opacity() == 1.0
    # a method: the baselines, hatched, in the panels and in the form
    assert not pel.baseline.isVisible()
    w.ert_form.method.setCurrentIndex(w.ert_form.method.findData("z"))
    assert pel.baseline.isVisible() and traces.baselines_shown()
    assert pel.baseline.brush.style() == QtCore.Qt.BrushStyle.BDiagPattern
    pel.baseline.setRegion((-0.52, 0.0))
    assert w.windows.own_baseline("pel") == (-0.5, 0.0)
    assert w.ert_form.values()["baseline_window"]["pel"] == (-0.5, 0.0)
    # a saved analysis opened: its windows are those of both runs, and
    # the result of the other run is out of date
    assert _run(w, "templates").state is JobState.DONE
    assert w.stale_changes("templates") == []
    assert w.open_analysis("ana")
    assert w.recipe("erts") == recipe
    assert w.recipe("templates").window == recipe.window
    assert panels.panels["pel"].region.getRegion() == tuple(recipe.window["pel"])
    # a saved analysis has no traces past its windows
    assert w.tab_results["erts"].get("wide") is None and view.wide is None
    assert panels.curves["pel"][0].seconds[0] == -1.0


def _raster(view, events, types):
    """What the raster should hold: the onsets of each type, on its row."""
    names = events.index.get_level_values("event_id")
    onsets = fp.index_seconds(events.index.get_level_values("onset"))
    drawn = {}
    for name, item in view.raster.items():
        x, y = item.getData()
        drawn[name] = (list(x), set(y))
    expected = {
        name: (list(onsets[names == name]), {float(types.index(name))})
        for name in sorted(set(names))
    }
    return drawn, expected


def _types_listed(form) -> list:
    """The event types of the template form, each with whether it is
    checked."""
    table = form.event_types.table
    return [
        (table.item(i, 0).text(), table.item(i, 0).checkState() == QtCore.Qt.CheckState.Checked)
        for i in range(table.rowCount())
    ]


def _windows_shown(form, columns=(START, END)) -> dict:
    """The window of each event type in the table of a form, or its
    baseline with ``columns=(BASE_START, BASE_END)``."""
    table = form.event_types.table
    return {
        table.item(i, 0).data(QtCore.Qt.ItemDataRole.UserRole): (
            table.cellWidget(i, columns[0]).value(), table.cellWidget(i, columns[1]).value()
        )
        for i in range(table.rowCount())
    }


def _own_shown(form, column=START) -> set:
    """The event types whose value in a column of the table of a form is
    shown as their own: bold, and not italic."""
    table = form.event_types
    own = {name for name in table.checks.rows() if table.box(name, column).is_own()}
    assert all(table.box(name, column).font().italic() != (name in own) for name in table.checks.rows())
    return own


def _check(table, name, checked=True) -> None:
    """Check the box of a type in the table of a form, or uncheck it, as
    a click does."""
    state = QtCore.Qt.CheckState.Checked if checked else QtCore.Qt.CheckState.Unchecked
    table.table.item(table.row_of(name), 0).setCheckState(state)


def test_the_event_types_to_fit_are_those_after_the_steps(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    form = w.template_form

    def after(steps):
        events = type(EVENTS)(steps).run(pre)
        return sorted(set(events.index.get_level_values("event_id")))

    # the raw types, all checked: every type is fitted
    assert _types_listed(form) == [(name, True) for name in w.raw_types()]
    assert form.values()["event_types"] is None
    w.add_step(STEPS[0])
    relabelled = after(STEPS[:1])
    assert _types_listed(form) == [(name, True) for name in relabelled]
    # one unchecked: the others are fitted, in the order of their names
    form.event_types.table.item(relabelled.index("pel"), 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
    rest = tuple(name for name in relabelled if name != "pel")
    assert form.values()["event_types"] == rest
    assert w.recipe("templates").event_types == rest
    # the types that a step adds come checked; the one unchecked stays so
    w.add_step(STEPS[1])
    added = after(STEPS[:2])
    assert {"REWmag", "NOREWmag"} <= set(added) - set(relabelled)
    assert _types_listed(form) == [(name, name != "pel") for name in added]
    assert form.values()["event_types"] == tuple(name for name in added if name != "pel")
    # and leave with it
    w.remove_step(1)
    assert _types_listed(form) == [(name, name != "pel") for name in relabelled]
    # none checked: nothing runs, and the form says why
    form.event_types.none_button.click()
    assert not any(checked for _, checked in _types_listed(form))
    with pytest.raises(ValueError, match="Check at least one event type"):
        form.values()
    assert not w.run("templates")
    assert "Check at least one event type" in w.state.text()
    form.event_types.all_button.click()
    assert form.values()["event_types"] is None
    # the types of a recipe keep its order; one the events do not have
    # stays while it is checked, marked
    form.event_types.set_names(["pel", "mag", "gone"])
    listed = _types_listed(form)
    assert listed[:3] == [("pel", True), ("mag", True), ("gone (no events)", True)]
    assert all(not checked for _, checked in listed[3:])
    assert form.values()["event_types"] == ("pel", "mag", "gone")
    form.event_types.table.item(2, 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
    assert form.values()["event_types"] == ("pel", "mag")
    w.add_step(STEPS[1])
    assert "gone (no events)" not in [text for text, _ in _types_listed(form)]


def test_a_result_out_of_date_is_greyed_out(analysis, tmp_path):
    _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    form = w.template_form
    form.event_types.set_names(["REWmag", "pel"])
    form.min_events.setValue(1)
    assert _run(w, "templates").state is JobState.DONE
    view = w.template_view
    plots = [view.top_plot.getPlotItem()] + [widget.getPlotItem() for widget in view.panel_plots]

    def stale(changes):
        assert w.stale_changes("templates") == changes
        if changes:
            assert view.stale_text.startswith("Out of date: the ")
            assert view.stale.isVisibleTo(view)
            assert all(plot.opacity() == themes.STALE_OPACITY for plot in plots)
        else:
            assert view.stale_text is None and not view.stale.isVisibleTo(view)
            assert all(plot.opacity() == 1.0 for plot in plots)

    stale([])
    # the events: a raw type left out
    w.set_excluded_types(["rlp"])
    stale(["events"])
    assert "the events changed since these templates ran" in view.stale_text
    w.set_excluded_types([])
    stale([])
    # the run form: a value, one that the form refuses, and the types
    all_end = form.event_types.all_end
    all_end.setValue(3.0)
    stale(["form"])
    assert "the run form changed" in view.stale_text
    all_end.setValue(-2.0)
    stale(["form"])
    all_end.setValue(2.0)
    stale([])
    form.event_types.all_button.click()
    stale(["form"])
    form.event_types.set_names(["REWmag", "pel"])
    stale([])
    # the data, and two at once
    quantity = w.quantity_box.currentText()
    w.quantity_box.setCurrentText("dff" if quantity == "z" else "z")
    stale(["data"])
    all_end.setValue(3.0)
    stale(["data", "form"])
    assert "the data and the run form changed" in view.stale_text
    w.quantity_box.setCurrentText(quantity)
    all_end.setValue(2.0)
    stale([])
    # the view of the traces shows no result, so it is not greyed out
    assert w.stale_changes("erts") == [] and w.ert_view.stale_text is None
    # a saved analysis opened again is up to date
    assert w.save_analysis("tpl")
    w.wait_for_analyses()
    other = analysis(tmp_path)
    assert other.open_analysis("tpl")
    assert other.stale_changes("templates") == []
    assert other.template_view.stale_text is None


def test_the_plots_follow_the_mode_of_the_app(analysis, qtbot, tmp_path):
    _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    app = QtWidgets.QApplication.instance()
    theme = themes.theme()
    trace = w.recording_view.trace
    template_view = w.template_view
    offsets = [0.0, 0.1]
    index = pd.MultiIndex.from_tuples(
        [(s, "x", o) for s in ("s1", "s2") for o in offsets], names=["subject", "event_id", "offset"]
    )
    template_view.set_tables({"templates": pd.DataFrame({"template": [1.0, 2.0, 3.0, 4.0]}, index=index)})

    def drawn():
        """The background of the plots, the pen of an axis, the trace and
        the dashed template of a panel."""
        return (
            template_view.top_plot.backgroundBrush().color().name(),
            trace.layout_widget.backgroundBrush().color().name(),
            template_view.top_plot.getPlotItem().getAxis("left").pen().color().getRgb()[:3],
            trace.plots[-1].getAxis("left").textPen().color().getRgb()[:3],
            trace.curves["trace"].item.opts["pen"].color().name(),
            template_view.references[0].opts["pen"].color().name(),
        )

    light = themes.LIGHT
    assert not themes.is_dark() and not theme.dark
    assert drawn() == ("#ffffff", "#ffffff", light.foreground, light.foreground, light.trace, light.ink)
    _cut_every_type(w)
    w.show_windows()
    panels = w.ert_view.panels

    def lanes():
        """The background of the panels of the windows and the pen of an
        axis."""
        plot = next(iter(panels.panels.values())).plot
        return (
            panels.plots.backgroundBrush().color().name(),
            plot.getAxis("bottom").pen().color().getRgb()[:3],
        )

    assert lanes() == ("#ffffff", light.foreground)
    original = QtGui.QPalette(app.palette())
    changes = []
    theme.changed.connect(lambda: changes.append(themes.is_dark()))
    try:
        app.setPalette(QtGui.QPalette(QtGui.QColor("#202020")))
        qtbot.waitUntil(lambda: theme.dark, timeout=5000)
        dark = themes.colors()
        assert dark.dark and QtGui.QColor(dark.background).lightness() < 128
        assert drawn() == (dark.background, dark.background, dark.foreground, dark.foreground,
                           dark.trace, dark.ink)
        assert lanes() == (dark.background, dark.foreground)
        # black is white, and an error reads on the dark
        assert type_color(6) == dark.ink and type_color(1) == "#D55E00"
        assert themes.error_style() == f"color: {dark.error}"
        # a plot made now is dark too
        later = TemplateView()
        qtbot.addWidget(later)
        assert later.top_plot.backgroundBrush().color().name() == dark.background
    finally:
        app.setPalette(original)
        qtbot.waitUntil(lambda: not theme.dark, timeout=5000)
    assert changes == [True, False]
    assert drawn() == ("#ffffff", "#ffffff", light.foreground, light.foreground, light.trace, light.ink)
    assert lanes() == ("#ffffff", light.foreground)
    assert type_color(6) == "#000000"


def test_the_trace_of_a_recording_with_its_events_and_the_fit(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    view = w.recording_view
    levels = list(RecordingId.LEVELS)
    assert [view.recording.itemData(i) for i in range(view.recording.count())] == [REC, REC2]
    assert view.current() == REC
    # before a run: the trace, and the events after the steps as a raster
    for step in STEPS:
        w.add_step(step)
    events = EVENTS.run(pre)
    types = sorted(set(events.index.get_level_values("event_id")))
    own = events.xs(astuple(REC), level=levels)
    trace = pre.load(REC)["sig"]["dff"]
    curve = view.trace.curves["trace"]
    np.testing.assert_array_equal(curve.values, trace.to_numpy())
    np.testing.assert_array_equal(curve.time, fp.index_seconds(trace.index))
    assert "fit" not in view.trace.curves
    assert not view.show_fit.isEnabled() and not view.scaled.isEnabled()
    drawn, expected = _raster(view, own, types)
    assert drawn == expected
    assert len(view.trace.plots) == 2
    assert f"{len(own)} events after the steps" in view.info.text()
    # spans of the duration of each event
    view.events_as.setCurrentIndex(1)
    assert view.raster == {} and len(view.trace.plots) == 1
    names = own.index.get_level_values("event_id")
    onsets = fp.index_seconds(own.index.get_level_values("onset"))
    assert sorted(view.spans) == sorted(set(names))
    pel = np.sort(onsets[names == "pel"])
    np.testing.assert_array_equal(view.spans["pel"].spans[:, 0], pel)
    np.testing.assert_array_equal(
        view.spans["pel"].spans[:, 1], np.sort(pel + own["duration"].to_numpy()[names == "pel"])
    )
    view.events_as.setCurrentIndex(2)
    assert view.raster == {} and view.spans == {}
    view.events_as.setCurrentIndex(0)
    # another recording, clicked in the grid of the Data pane, and z
    grid = w.recordings_grid
    grid.table.setCurrentCell(grid.row_values.index(REC2.subject), grid.column_values.index(REC2.label))
    assert view.current() == REC2
    w.quantity_box.setCurrentText("z")
    np.testing.assert_array_equal(view.trace.curves["trace"].values, pre.load(REC2).z("sig").to_numpy())
    w.quantity_box.setCurrentText("dff")
    # a step that fails: the trace without events
    w.add_step(FindEvents("mag", "pel", bins=(5.0, 1.0), labels=("a",)))
    assert "A step of the events fails" in view.info.text()
    assert view.raster == {} and "trace" in view.trace.curves
    w.remove_step(len(w.steps) - 1)
    # the templates: their fit on the trace, scaled per event or not
    recipe = RECIPES["shrink"]
    form = w.template_form
    form.pooling.setCurrentIndex(form.pooling.findData("shrink"))
    form.penalty.setText("30, inf")
    form.block_s.setValue(60.0)
    form.event_types.set_names(["REWmag", "pel"])
    assert w.recipe("templates") == recipe
    assert _run(w, "templates").state is JobState.DONE
    tables = w.tab_results["templates"]["tables"]
    assert view.show_fit.isEnabled() and view.scaled.isEnabled()
    trace = pre.load(REC2)["sig"]["dff"]
    expected = template_fit(trace, REC2, events, tables["templates"], fs=pre.fs("sig"),
                            intercepts=tables["intercepts"], scales=tables["scales"])
    assert np.isfinite(expected.to_numpy()).any()
    np.testing.assert_array_equal(view.trace.curves["fit"].values, expected.to_numpy())
    assert "of the result shown" in view.info.text()
    view.trace.set_x_range(40.0, 70.0)
    view.scaled.setChecked(False)
    expected = template_fit(trace, REC2, events, tables["templates"], fs=pre.fs("sig"),
                            intercepts=tables["intercepts"])
    np.testing.assert_array_equal(view.trace.curves["fit"].values, expected.to_numpy())
    np.testing.assert_allclose(view.trace.x_range(), (40.0, 70.0))
    view.show_fit.setChecked(False)
    assert "fit" not in view.trace.curves
    # spans of the window of the templates, for the types fitted
    view.events_as.setCurrentIndex(1)
    own = events.xs(astuple(REC2), level=levels)
    names = own.index.get_level_values("event_id")
    assert sorted(view.spans) == ["REWmag", "pel"]
    rew = np.sort(fp.index_seconds(own.index.get_level_values("onset"))[names == "REWmag"])
    np.testing.assert_array_equal(view.spans["REWmag"].spans, np.c_[rew - 1.0, rew + 2.0])


def test_a_run_that_fails_and_one_that_is_cancelled(analysis, tmp_path):
    _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    form = w.template_form
    form.pooling.setCurrentIndex(form.pooling.findData("shrink"))
    form.intercept.setChecked(False)
    form.min_events.setValue(1)
    job = _run(w, "templates")
    assert job.state is JobState.FAILED
    assert "failed: NotImplementedError" in w.state.text()
    assert w.tab_results == {"erts": None, "templates": None}
    # no type checked to cut: the run of the ERTs says so, and nothing
    # runs
    assert w.run_erts_button.text() == CHECK_TYPES and not w.run_erts_button.isEnabled()
    assert not w.run("erts") and CHECK_TYPES in w.state.text()
    _cut_every_type(w)
    assert w.run_erts_button.text() == "Run the ERTs" and w.run_erts_button.isEnabled()
    # a value that the form refuses is shown, and nothing runs
    w.ert_form.event_types.all_end.setValue(-2.0)
    assert not w.run("erts")
    assert "The window of all types must end after it starts" in w.state.text()
    w.ert_form.event_types.all_end.setValue(2.0)
    assert w.run("erts")
    job = w.job[0]
    w.cancel()
    assert job.state is JobState.CANCELLED
    assert "cancelled" in w.state.text()
    assert w.run_erts_button.isEnabled()
    job = _run(w, "erts")
    assert job.state is JobState.DONE


def _events_and_types(erts) -> tuple:
    """The number of events and of types of ERTs."""
    return (erts.droplevel(["time", "offset"]).index.unique().size,
            len(set(erts.index.get_level_values("event_id"))))


def _selected_analysis(w: AnalysisWindow):
    """The saved analysis selected in their list, or None."""
    rows = w.analyses_table.selectionModel().selectedRows()
    return w.analyses_model.frame()["analysis"].iloc[rows[0].row()] if rows else None


def _fit_two_types(w: AnalysisWindow) -> None:
    """A quick fit of the templates: two types, one event at least."""
    form = w.template_form
    form.event_types.set_names(["REWmag", "pel"])
    form.min_events.setValue(1)


def test_each_tab_of_results_holds_and_saves_its_own_result(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    dataset = pre.dataset
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    bars = w.bars
    # nothing yet: a hint of how to make one, Save and Export off
    for kind, run in (("erts", "Run the ERTs"), ("templates", "Run the templates")):
        bar = bars[kind]
        assert bar.state == "none" and bar.pills() == [] and bar.link.isHidden()
        assert f"<b>{run}</b>" in bar.text.text()
        assert not bar.save_button.isEnabled() and not bar.export_button.isEnabled()
        assert bar.run_button.isHidden()
    assert w.script.toPlainText() == "" and w.script_label.text().startswith("No ERTs are shown")
    assert not w.save_analysis("none") and "Run the ERTs or the templates first" in w.state.text()
    # the ERTs run: not saved; the bar says what they are
    _cut_every_type(w)
    ert_recipe = w.recipe("erts")
    assert _run(w, "erts").state is JobState.DONE
    bar = bars["erts"]
    assert w.results.currentWidget() is w.ert_tab
    assert bar.state == "not saved" and bar.pills() == ["Not saved"] and bar.link.isHidden()
    n, k = _events_and_types(w.tab_results["erts"]["tables"]["erts"])
    assert bar.text.text().startswith(
        f"<b>ERTs</b> of the dff of 'sig' on <i>d</i> · {n} events of {k} types · ran "
    )
    assert bar.save_button.text() == "Save to the project…" and bar.save_button.isEnabled()
    assert "Ctrl+S" in bar.save_button.toolTip() and bar.save_button.isDefault()
    assert bar.export_button.isEnabled() and bar.run_button.isHidden()
    assert bars["templates"].state == "none"
    # then the templates: each tab keeps its own
    _fit_two_types(w)
    template_recipe = w.recipe("templates")
    assert _run(w, "templates").state is JobState.DONE
    assert w.results.currentWidget() is w.template_tab
    assert (bars["erts"].state, bars["templates"].state) == ("not saved", "not saved")
    assert bars["templates"].text.text().startswith("<b>Templates</b> of the dff of 'sig' on <i>d</i> · ")
    assert w.script_label.text() == "The script of the templates shown"
    assert w.script.toPlainText() == template_recipe.to_script(pre)
    # back on the ERTs: the Script tab shows theirs, and a save saves them
    w.results.setCurrentWidget(w.ert_tab)
    assert w.tab_result() is w.tab_results["erts"]
    w.results.setCurrentWidget(w.script_tab)
    assert w.script_label.text() == "The script of the ERTs shown"
    assert w.script.toPlainText() == ert_recipe.to_script(pre)
    w.results.setCurrentWidget(w.ert_tab)
    assert w.save_analysis("first")
    saved = dataset.load_analysis("first")
    assert saved.table_names == ["erts"] and saved.recipe["type"] == "ErtRecipe"
    assert recipe_from_dict(saved.recipe) == ert_recipe
    assert bar.state == "saved" and bar.pills() == ["Saved as first"] and not bar.link.isHidden()
    assert bar.save_button.text() == "Save as…" and bar.export_button.isEnabled()
    assert bar.note.text().startswith("Saved in ")
    # on the tab of the templates, a save saves the templates
    w.results.setCurrentWidget(w.template_tab)
    assert w.save_analysis("second")
    saved = dataset.load_analysis("second")
    assert "templates" in saved.table_names and saved.recipe["type"] == "TemplateRecipe"
    assert recipe_from_dict(saved.recipe) == template_recipe
    assert bars["templates"].pills() == ["Saved as second"] and bars["erts"].pills() == ["Saved as first"]
    # each is selected in the list once listed; the link selects it again
    w.wait_for_analyses()
    assert list(w.analyses_model.frame()["analysis"]) == ["first", "second"]
    assert _selected_analysis(w) == "second"
    bars["erts"].link.linkActivated.emit("saved")
    assert _selected_analysis(w) == "first"
    # without a kind on the Events tab, with two results: it says so
    w.results.setCurrentWidget(w.events_tab)
    assert not w.save_analysis("third") and "Both tabs of results hold a result" in w.state.text()
    # out of date once the events change: Run again, Save as they ran…
    w.set_excluded_types(["rlp"])
    for kind in ("erts", "templates"):
        bar = bars[kind]
        assert bar.state == "out of date"
        assert bar.pills()[-1].startswith("Out of date: the events")
        assert not bar.run_button.isHidden() and bar.run_button.isEnabled()
        assert bar.save_button.text() == "Save as they ran…" and bar.save_button.isEnabled()
    # saved, they keep the result and the recipe they ran with
    assert w.save_analysis("third", kind="erts")
    assert recipe_from_dict(dataset.load_analysis("third").recipe) == ert_recipe
    assert bars["erts"].pills() == ["Saved as third", bars["erts"].pills()[-1]]
    # Run again runs them with the events of now
    bars["erts"].run_button.click()
    w.wait_for(w.job[0], 240)
    assert bars["erts"].state == "not saved" and bars["templates"].state == "out of date"
    assert w.tab_results["erts"]["recipe"].events == w.events_recipe()
    # a saved analysis opened goes to the tab of its kind: Save is off,
    # Export on, and Ctrl+S does nothing
    other = analysis(tmp_path)
    assert other.open_analysis("second")
    assert other.results.currentWidget() is other.template_tab
    bar = other.bars["templates"]
    assert bar.state == "opened" and bar.pills() == ["Saved analysis second"]
    assert " · saved " in bar.text.text() and not bar.link.isHidden()
    assert not bar.save_button.isEnabled() and bar.export_button.isEnabled()
    assert other.bars["erts"].state == "none"
    assert other.script.toPlainText() == dataset.load_analysis("second").script
    other.save_shortcut()
    assert other.save_dialog is None and other.open_save_dialog() is None
    assert not other.save_analysis("fourth") and "saved analysis opened" in bar.note.text()


def test_the_save_dialog(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    dataset = pre.dataset
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    # nothing to save: no dialog
    assert w.open_save_dialog("erts") is None
    _cut_every_type(w)
    assert _run(w, "erts").state is JobState.DONE
    dialog = w.open_save_dialog()
    assert w.save_dialog is dialog and dialog.isVisible()
    assert dialog.windowTitle() == "Save the event-related transients"
    assert dialog.intro.text().startswith("Saves these ERTs as an <b>analysis</b> of the project")
    assert dialog.name.text() == "erts-sig" and dialog.ok_button.text() == "Save"
    assert dialog.folder.text().endswith("<b>erts-sig</b>")
    assert dialog.folder.toolTip() == str(tmp_path / "derivatives" / "erts-sig")
    # what goes in it, from the tables
    notes = {file: label.text() for file, label in dialog.files}
    assert list(notes) == ["erts.parquet", "analysis.json", "script.py", "dataset_description.json"]
    n, k = _events_and_types(w.tab_results["erts"]["tables"]["erts"])
    assert notes["erts.parquet"].startswith(f"the traces of {n} events of {k} types (")
    assert notes["erts.parquet"].endswith("), each cut to its window")
    assert notes["analysis.json"].startswith("the recipe: the dff of 'sig' from d, ")
    assert notes["script.py"] == "makes erts.parquet again from the project, without the app"
    assert notes["dataset_description.json"] == "marks the folder as a BIDS derivative of d"
    assert "the margin past the windows" in dialog.left_out.text()
    assert dialog.warning.isHidden() and dialog.stale.isHidden() and dialog.error.isHidden()
    # the folder follows the name; no name, no save
    dialog.name.setText("mine")
    assert dialog.folder.text().endswith("<b>mine</b>")
    dialog.name.setText(" ")
    assert not dialog.ok_button.isEnabled()
    # a name refused: the error, and the dialog stays open
    for name, error in (("d", "cannot be saved into its source 'd'"),
                        ("a/b", "must be the name of a folder of derivatives/")):
        dialog.name.setText(name)
        dialog.ok_button.click()
        assert dialog.isVisible() and not dialog.error.isHidden() and error in dialog.error.text()
    assert not dialog.try_save()
    dialog.name.setText("x")
    assert dialog.error.isHidden()
    # Cancel saves nothing
    dialog.reject()
    assert w.save_dialog is None and dataset.analyses() == []
    assert w.bars["erts"].state == "not saved"
    # saved under a name: the dialog closes, the bar says so
    dialog = w.open_save_dialog()
    dialog.name.setText("ana")
    dialog.ok_button.click()
    assert not dialog.isVisible() and w.save_dialog is None
    assert dataset.analyses() == ["ana"] and w.bars["erts"].pills() == ["Saved as ana"]
    w.wait_for_analyses()
    assert _selected_analysis(w) == "ana"
    # opened again: the name saved last; it is taken, so it says so and
    # the button reads Replace
    dialog = w.open_save_dialog()
    assert dialog.name.text() == "ana"
    assert not dialog.warning.isHidden() and dialog.ok_button.text() == "Replace"
    saved = dataset.load_analysis("ana", tables=False).saved
    assert (f"An analysis named <b>ana</b> exists (ERTs, saved {when_text(saved)}). Saving replaces it."
            in dialog.warning.text())
    dialog.name.setText("ana2")
    assert dialog.warning.isHidden() and dialog.ok_button.text() == "Save"
    dialog.name.setText("ana")
    dialog.ok_button.click()
    assert not dialog.isVisible() and dataset.analyses() == ["ana"]
    # the templates, out of date: their tables, and saved as they ran
    _fit_two_types(w)
    assert _run(w, "templates").state is JobState.DONE
    tables = w.tab_results["templates"]["tables"]
    w.template_form.min_events.setValue(2)
    assert w.bars["templates"].state == "out of date"
    w.bars["templates"].save_button.click()
    dialog = w.save_dialog
    assert dialog.windowTitle() == "Save the templates" and dialog.name.text() == "templates-sig"
    assert [file for file, _ in dialog.files] == [f"{name}.parquet" for name in tables] + [
        "analysis.json", "script.py", "dataset_description.json"
    ]
    notes = {file: label.text() for file, label in dialog.files}
    assert notes["templates.parquet"].startswith("the templates of 2 event types (REWmag, pel), one ")
    assert notes["script.py"] == "makes the tables again from the project, without the app"
    assert "the ERTs, which are saved from their own tab" in dialog.left_out.text()
    assert not dialog.stale.isHidden() and "saved as they ran" in dialog.stale.text()
    # the name of an analysis of the ERTs: it names them
    dialog.name.setText("ana")
    assert "(ERTs, saved " in dialog.warning.text()
    dialog.name.setText("tpl")
    assert dialog.try_save()
    assert recipe_from_dict(dataset.load_analysis("tpl").recipe).min_events == 1


def test_the_export_dialog(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    for step in STEPS:
        w.add_step(step)
    assert w.open_export_dialog("templates") is None
    _fit_two_types(w)
    recipe = w.recipe("templates")
    assert _run(w, "templates").state is JobState.DONE
    tables = w.tab_results["templates"]["tables"]
    w.bars["templates"].export_button.click()
    dialog = w.export_dialog
    assert dialog.windowTitle() == "Export the templates" and dialog.isVisible()
    assert dialog.format.currentText() == "parquet" and dialog.folder.text() == ""
    assert not dialog.ok_button.isEnabled()
    assert dialog.writes.text().startswith("Writes templates.parquet, intercepts.parquet, ")
    assert dialog.writes.text().endswith(" recipe.json and script.py into the folder; files of the "
                                         "same names there are replaced.")
    dialog.format.setCurrentText("csv")
    assert "templates.csv" in dialog.writes.text()
    # a folder that cannot be made: the error, and the dialog stays open
    blocker = tmp_path.parent / f"{tmp_path.name}-file"
    blocker.write_text("")
    dialog.folder.setText(str(blocker / "out"))
    dialog.ok_button.click()
    assert dialog.isVisible() and dialog.error.text().startswith("The export failed: ")
    out = tmp_path.parent / f"{tmp_path.name}-export"
    dialog.folder.setText(str(out))
    assert dialog.error.isHidden()
    dialog.ok_button.click()
    assert not dialog.isVisible() and w.export_dialog is None
    assert sorted(fn.name for fn in out.iterdir()) == sorted(
        [f"{name}.csv" for name in tables] + ["recipe.json", "script.py"]
    )
    assert (out / "script.py").read_text() == recipe.to_script(pre, str(out))
    assert w.bars["templates"].note.text() == f"Exported {len(tables) + 2} files into {out}."
    # the next export starts with the folder and the format of the last
    dialog = w.open_export_dialog()
    assert (dialog.folder.text(), dialog.format.currentText()) == (str(out), "csv")
    dialog.reject()


def test_ctrl_s_saves_the_tab_of_results_on_screen(analysis, qtbot, tmp_path):
    _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    _cut_every_type(w)
    assert w.save_action.shortcut() == QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Save)
    assert _run(w, "erts").state is JobState.DONE
    w.activateWindow()
    qtbot.waitActive(w)

    def ctrl_s():
        QTest.keyClick(w.results, QtCore.Qt.Key.Key_S, QtCore.Qt.KeyboardModifier.ControlModifier)
        # Ctrl let go: else the app takes it as held, and the selections of
        # the windows of the tests after this one add to themselves
        QTest.keyRelease(w.results, QtCore.Qt.Key.Key_Control)

    # nothing on the Events tab and on the Script tab
    for tab in (w.events_tab, w.script_tab):
        w.results.setCurrentWidget(tab)
        ctrl_s()
        assert w.save_dialog is None
    # on the tab of the ERTs, their dialog; none on the templates, which
    # have no result
    w.results.setCurrentWidget(w.template_tab)
    ctrl_s()
    assert w.save_dialog is None
    w.results.setCurrentWidget(w.ert_tab)
    ctrl_s()
    assert w.save_dialog is not None and w.save_dialog.windowTitle() == "Save the event-related transients"
    w.save_dialog.reject()


def test_the_bars_and_the_dialogs_follow_the_mode_of_the_app(analysis, qtbot, tmp_path):
    _preprocessed(tmp_path)
    w = analysis(tmp_path)
    _use_every_type(w)
    _cut_every_type(w)
    assert _run(w, "erts").state is JobState.DONE
    assert w.save_analysis("ana")
    _fit_two_types(w)
    assert _run(w, "templates").state is JobState.DONE
    dialog = w.open_save_dialog()
    dialog.name.setText("ana")
    assert not dialog.warning.isHidden()
    light = themes.LIGHT
    bars = w.bars
    assert light.good.background in bars["erts"].styleSheet()
    assert light.notice.background in bars["templates"].styleSheet()
    assert light.notice.background in dialog.warning.styleSheet()
    app = QtWidgets.QApplication.instance()
    theme = themes.theme()
    original = QtGui.QPalette(app.palette())
    try:
        app.setPalette(QtGui.QPalette(QtGui.QColor("#202020")))
        qtbot.waitUntil(lambda: theme.dark, timeout=5000)
        dark = themes.colors()
        assert dark.good.background in bars["erts"].styleSheet()
        assert dark.notice.background in bars["templates"].styleSheet()
        assert dark.good.pill in bars["erts"].saved_pill.styleSheet()
        assert dark.link in bars["erts"].link.text()
        assert dark.notice.background in dialog.warning.styleSheet()
        assert dark.muted in dialog.left_out.styleSheet()
        w.refresh_colors()
        # out of date, in the dark
        w.template_form.min_events.setValue(2)
        assert dark.stale.background in bars["templates"].styleSheet()
    finally:
        app.setPalette(original)
        qtbot.waitUntil(lambda: not theme.dark, timeout=5000)
    assert light.stale.background in bars["templates"].styleSheet()
    assert light.notice.background in dialog.warning.styleSheet()
    dialog.reject()


def test_what_the_tables_of_a_result_hold_in_words():
    index = pd.MultiIndex.from_tuples(
        [(*astuple(rec), name, onset, t, o) for rec in (REC, REC2) for name, onset in (("a", 1), ("b", 2))
         for t, o in ((0, 0), (1, 1))],
        names=[*RecordingId.LEVELS, "event_id", "onset", "time", "offset"],
    )
    erts = pd.DataFrame({"dff": np.arange(len(index), dtype=float)}, index=index)
    assert result_counts({"erts": erts}) == "4 events of 2 types"
    assert table_notes({"erts": erts}) == [
        ("erts", "the traces of 4 events of 2 types (a, b), each cut to its window")
    ]
    recordings = pd.MultiIndex.from_tuples([astuple(REC), astuple(REC2)], names=list(RecordingId.LEVELS))
    templates = pd.DataFrame({"template": [1.0, 2.0]}, index=pd.MultiIndex.from_tuples(
        [("s1", "x", 0.0), ("s2", "x", 0.0)], names=["subject", "event_id", "offset"]))
    root = pd.DataFrame({"template": [1.0]}, index=pd.MultiIndex.from_tuples(
        [("x", 0.0)], names=["event_id", "offset"]))
    n_events = pd.DataFrame({"x": [3, 4]}, index=recordings)
    tables = {
        "templates": templates,
        "intercepts": pd.DataFrame({"intercept": [0.0, 0.0]}, index=recordings),
        "n_events": n_events,
        "n_unmatched": pd.DataFrame({"n_unmatched": [1, 0]}, index=recordings),
        "scales": pd.DataFrame({"status": ["ok", "ok", "skipped"]}),
        "group_templates_0": templates,
        "group_templates_1": root,
        "other": root,
    }
    assert result_counts(tables) == "7 events of 1 type"
    assert table_notes(tables) == [
        ("templates", "the templates of 1 event type (x), one per subject"),
        ("intercepts", "the constant of each of the 2 recordings"),
        ("n_events", "the number of events of each type placed in each recording (7 in all)"),
        ("n_unmatched", "the number of events of each recording skipped, with no sample at their "
                        "onset (1 in all)"),
        ("scales", "the scale of each of the 3 events (2 fitted)"),
        ("group_templates_0", "the templates of the groups per subject, which those below are "
                              "pulled towards"),
        ("group_templates_1", "the template of all recordings, which the groups are pulled towards"),
        ("other", "a table of 1 row"),
    ]
    assert table_notes({"templates": root})[0][1].endswith("one of all recordings")
    many = pd.DataFrame({"template": 0.0}, index=pd.MultiIndex.from_tuples(
        [(name, 0.0) for name in "abcdefgh"], names=["event_id", "offset"]))
    assert table_notes({"templates": many})[0][1] == (
        "the templates of 8 event types (a, b, c, d, e, f and 2 more), one of all recordings"
    )
    now = datetime.datetime(2026, 12, 15, 9, 0)
    assert when_text(datetime.datetime(2026, 12, 15, 8, 5), now) == "08:05"
    assert when_text(datetime.datetime(2026, 12, 4, 16, 2), now) == "4 Dec 16:02"
    assert when_text(datetime.datetime(2025, 12, 14, 16, 2), now) == "14 Dec 2025 16:02"


def test_the_main_window_keeps_the_tabs_on_one_project(qtbot, pools, analysis_pool, tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _preprocessed(first)
    _project(second, (REC,))
    w = MainWindow(first, preview_pool=pools[0], batch_pool=pools[1], analysis_pool=analysis_pool)
    qtbot.addWidget(w)
    w.show()
    assert w.analysis.root == w.preprocess.session.dataset.root == first
    assert w.analysis.derivative_box.currentText() == "d"
    w.analysis.open_project(second)
    assert w.preprocess.session.dataset.root == second
    assert w.analysis.derivative is None
    assert "no derivative" in w.analysis.data_message.text()
    # a derivative preprocessed in the first tab is there in the second
    w.preprocess.derivative.setCurrentText("e")
    w.preprocess.start_batch()
    w.preprocess.wait_for(w.preprocess.batch_job, 120)
    w.tabs.setCurrentWidget(w.analysis)
    assert w.analysis.derivative_box.currentText() == "e"
    assert w.analysis.derivative is not None
    # shown again with nothing changed, the derivative is not read again
    derivative = w.analysis.derivative
    w.tabs.setCurrentWidget(w.preprocess)
    w.tabs.setCurrentWidget(w.analysis)
    assert w.analysis.derivative is derivative
    w.close()


def _sizes(icon):
    return {(size.width(), size.height()) for size in icon.availableSizes()}


def test_the_icon_is_the_logo_at_every_size(qtbot):
    icon = app_icon()
    assert not icon.isNull()
    assert {(n, n) for n in (16, 32, 256, 512)} <= _sizes(icon)
    # every PNG of the resources of the package, and only those
    pngs = sorted((DESKTOP / "resources").glob("behapy-icon-*.png"))
    assert [fn.name for fn in pngs] == sorted(f"behapy-icon-{n}.png" for n in ICON_SIZES)
    assert _sizes(icon) == {(n, n) for n in ICON_SIZES}


def test_the_main_window_has_the_icon(qtbot, pools, analysis_pool):
    w = MainWindow(preview_pool=pools[0], batch_pool=pools[1], analysis_pool=analysis_pool)
    qtbot.addWidget(w)
    assert not w.windowIcon().isNull()
    assert _sizes(w.windowIcon()) == {(n, n) for n in ICON_SIZES}
    w.close()


def test_set_app_id_does_not_raise():
    set_app_id()


# ----------------------------------------------------------------------
# The rules of the layer


def _trees():
    return {fn.name: ast.parse(fn.read_text(encoding="utf-8")) for fn in sorted(DESKTOP.glob("*.py"))}


def test_only_public_names_of_the_core_and_the_workbench():
    trees = _trees()
    own = _defined(trees.values())
    found = {
        name: _core_names_used(tree, f"behapy.desktop.{name[:-3]}", own, layer="behapy.desktop")
        for name, tree in trees.items()
    }
    assert set(found) == {
        "__init__.py", "__main__.py", "analysis.py", "app.py", "columns_dialog.py", "export.py",
        "forms.py", "events_tab.py", "icon.py", "importing.py", "raster.py", "recipe_forms.py",
        "saving.py", "theme.py", "trace.py", "views.py",
        "widgets.py", "window.py", "window_panels.py",
    }
    assert {k: v for k, v in found.items() if v} == {}


def test_no_file_but_through_the_dataset():
    # export.py writes into a folder that the person chooses, outside
    # the project; it is the one module that writes files itself
    for name, tree in _trees().items():
        if name == "export.py":
            continue
        imported = {
            alias.name.split(".")[0]
            for node in ast.walk(tree) if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            (node.module or "").split(".")[0]
            for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and not node.level
        }
        assert imported & FILE_MODULES == set(), name
        # a call of the builtin open, or of a method that reads or writes a file
        names = {
            node.func.id for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        methods = {
            node.func.attr for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert names & (FILE_CALLS | {"open"}) == set(), name
        assert methods & FILE_CALLS == set(), name


def test_without_qt_main_names_the_extra():
    code = (
        "import sys; sys.modules['PySide6'] = None; "
        "from behapy.desktop import main; sys.exit(main([]))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(SRC.parent)},
    )
    assert out.returncode == 1
    assert 'pip install "behapy[desktop]"' in out.stderr


def test_the_workbench_imports_no_part_of_the_app():
    # the dashboard draws from the workbench too, when its extra is installed
    modules = "behapy.workbench, behapy.visuals" if importlib.util.find_spec("panel") \
        else "behapy.workbench"
    code = f"import sys, {modules}; print('behapy.desktop' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True,
        env={**os.environ, "PYTHONPATH": str(SRC.parent)},
    )
    assert out.stdout.strip() == "False"


def test_main_parses_a_root():
    from behapy.desktop import _parser

    assert _parser().parse_args([]).root is None
    assert _parser().parse_args(["x"]).root == "x"
    assert callable(main)



def test_a_find_step_reads_as_what_it_finds():
    # forward finds the first reference event after each source event
    assert describe_step(
        FindEvents("mag", "pel", tolerance=5, concatenate_as="REWmag", add_inverse_as="NOREWmag")
    ) == "For each pel, the first mag after it, within 5 s → REWmag; the other mag → NOREWmag"
    assert describe_step(
        FindEvents("lp", "mag", direction="backward", reject=["pel"], allow_exact_matches=False,
                   concatenate_as="late_lp")
    ) == "For each mag, the last lp before it, unless pel comes between, not at the same time → late_lp"
    assert describe_step(
        FindEvents("mag", ["pel", "suc"], bins=[0, 1, 5], labels=["fast", "slow"])
    ) == "For each pel, suc, the first mag after it; named by the delay: fast, slow"
