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
from behapy.dataset import Dataset, PreprocessStatus, RecordingId  # noqa: E402
from behapy.desktop import main  # noqa: E402
from behapy.desktop import analysis as analysis_module  # noqa: E402
from behapy.desktop.analysis import AnalysisWindow  # noqa: E402
from behapy.desktop.app import MainWindow  # noqa: E402
from behapy.desktop.icon import ICON_SIZES, app_icon, set_app_id  # noqa: E402
from behapy.desktop.recipe_forms import (  # noqa: E402
    STEP_FORMS,
    StepDialog,
    describe_step,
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
from behapy.workbench.summaries import ert_matrix, event_counts, template_fit  # noqa: E402

from test_workbench import (  # noqa: E402
    EVENTS,
    FILE_CALLS,
    FILE_MODULES,
    RECIPES,
    REC,
    REC2,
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


def test_the_forms_give_the_recipes_back(analysis, tmp_path):
    _preprocessed(tmp_path)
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
    card = w.events_tab.types_card
    # the types of the events files, each with its number of events, all kept
    assert list(card.boxes) == types
    assert [box.text() for box in card.boxes.values()] == [f"{n}  {counts[n]:,}" for n in types]
    assert all(box.isChecked() for box in card.boxes.values())
    assert w.events_recipe() == type(EVENTS)()
    # unchecked, all of them, and checked again
    for box in card.boxes.values():
        box.setChecked(False)
    assert w.excluded_types == set(types)
    assert w.events_message.text().startswith("0 events")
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


def test_the_events_tab(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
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


def test_the_time_left_of_a_run(analysis, tmp_path, monkeypatch):
    _preprocessed(tmp_path)
    w = analysis(tmp_path)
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
    job = _run(w, "erts")
    assert job.state is JobState.DONE
    erts = w.shown["tables"]["erts"]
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
    for step in STEPS:
        w.add_step(step)
    assert _run(w, "erts").state is JobState.DONE
    view = w.ert_view
    erts = w.shown["tables"]["erts"]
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
    # with a raw type left out, which the saved recipe keeps
    recipe = dataclasses.replace(
        RECIPES["erts_per_type"], events=type(EVENTS)(STEPS, exclude_types=["rlp"])
    )
    for step in STEPS:
        w.add_step(step)
    w.set_excluded_types(["rlp"])
    w.ert_form.window.setText("REWmag: -1, 2; pel: -0.5, 1.5")
    w.ert_form.method.setCurrentIndex(w.ert_form.method.findData("baseline"))
    w.ert_form.baseline_window.setText("REWmag: -1, 0; pel: -0.5, 0")
    assert w.recipe("erts") == recipe
    job = _run(w, "erts")
    assert job.state is JobState.DONE
    expected = recipe.run(pre)
    pd.testing.assert_frame_equal(w.shown["tables"]["erts"], expected, check_exact=True)
    assert w.progress.value() == 1
    assert w.script.toPlainText() == recipe.to_script(pre)
    view = w.ert_view
    assert sorted(view.mean_curves) == ["REWmag", "pel"]
    view.event_type.setCurrentText("pel")
    assert view.image.image.shape == ert_matrix(expected, "pel", 10.0).shape
    assert len(view.recording_curves) == 2
    # saved: the tables, the recipe and the script, read back
    assert w.name.text() == "erts-sig"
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
    assert "exists" in w.save_state.text()
    w.overwrite.setChecked(True)
    assert w.save_analysis("ana")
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
    assert other.excluded_types == {"rlp"}
    boxes = other.events_tab.types_card.boxes
    assert not boxes["rlp"].isChecked() and boxes["llp"].isChecked()
    pd.testing.assert_frame_equal(other.shown["tables"]["erts"], expected, check_exact=True)
    assert "the saved analysis 'ana'" in other.shown_label.text()
    assert sorted(other.ert_view.mean_curves) == ["REWmag", "pel"]
    assert not other.save_button.isEnabled()
    assert other.export_button.isEnabled()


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
    assert sorted(w.shown["tables"]) == sorted(expected)
    for name, frame in expected.items():
        pd.testing.assert_frame_equal(w.shown["tables"][name], frame, check_exact=True)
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
    w.format.setCurrentText("csv")
    out = tmp_path.parent / f"{tmp_path.name}-export"
    written = w.export(out)
    assert _files(tmp_path) == before
    assert sorted(fn.name for fn in written) == sorted(
        [f"{name}.csv" for name in expected] + ["recipe.json", "script.py"]
    )
    assert json.loads((out / "recipe.json").read_text()) == recipe_to_dict(recipe)
    assert (out / "script.py").read_text() == recipe.to_script(pre, str(out))
    got = pd.read_csv(out / "intercepts.csv", index_col=list(range(5)))
    np.testing.assert_array_equal(got["intercept"].to_numpy(), expected["intercepts"]["intercept"].to_numpy())
    w.format.setCurrentText("parquet")
    w.export(out)
    pd.testing.assert_frame_equal(
        pd.read_parquet(out / "scales.parquet"), expected["scales"], check_exact=True
    )


def test_templates_with_a_window_per_type(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
    recipe = RECIPES["templates_per_type"]
    for step in STEPS:
        w.add_step(step)
    form = w.template_form
    form.set_recipe(recipe)
    assert form.per_type.isChecked()
    assert not form.event_types.table.isColumnHidden(1)
    # the types without a window of the recipe are not fitted; they have
    # the window above, that of the first type
    assert _types_listed(form) == [
        (name, name in recipe.window) for name in
        ["NOREWmag", "REWmag", "chain_ipsilp", "first_ipsilp", "pel"]
    ]
    assert form.window.text() == "-1.0, 2.0"
    assert _windows_shown(form) == {
        "NOREWmag": (0.0, 1.0), "REWmag": (-1.0, 2.0), "chain_ipsilp": (-1.0, 2.0),
        "first_ipsilp": (-1.0, 2.0), "pel": (-0.5, 1.5),
    }
    assert w.recipe("templates") == recipe
    job = _run(w, "templates")
    assert job.state is JobState.DONE
    expected = recipe.tables(recipe.run(pre))
    for name, frame in expected.items():
        pd.testing.assert_frame_equal(w.shown["tables"][name], frame, check_exact=True)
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


def test_the_window_of_each_type_in_the_table(analysis, tmp_path):
    _preprocessed(tmp_path)
    w = analysis(tmp_path)
    for step in STEPS:
        w.add_step(step)
    form = w.template_form
    table = form.event_types.table
    types = ["NOREWmag", "REWmag", "chain_ipsilp", "first_ipsilp", "pel"]
    # one window for every type: the table has no windows
    assert not form.per_type.isChecked()
    assert table.isColumnHidden(1) and table.isColumnHidden(2)
    form.per_type.setChecked(True)
    assert not table.isColumnHidden(1) and not table.isColumnHidden(2)
    assert _windows_shown(form) == {name: (-1.0, 2.0) for name in types}
    # a type follows the window above until it is given its own
    form.window.setText("-0.5, 1.5")
    assert _windows_shown(form) == {name: (-0.5, 1.5) for name in types}
    row = types.index("pel")
    table.cellWidget(row, 1).setValue(0.0)
    table.cellWidget(row, 2).setValue(3.0)
    form.window.setText("-1, 2")
    assert _windows_shown(form) == {
        name: (0.0, 3.0) if name == "pel" else (-1.0, 2.0) for name in types
    }
    # the unchecked types are not fitted, and their windows are greyed
    for name in ("chain_ipsilp", "first_ipsilp"):
        table.item(types.index(name), 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
        assert not table.cellWidget(types.index(name), 1).isEnabled()
    # the types fitted are named, so that the fit does not warn of the
    # types without a window
    values = form.values()
    assert values["window"] == {"NOREWmag": (-1.0, 2.0), "REWmag": (-1.0, 2.0), "pel": (0.0, 3.0)}
    assert values["event_types"] == ("NOREWmag", "REWmag", "pel")
    recipe = w.recipe("templates")
    assert recipe.window == values["window"]
    # the order of the types counts: one not in the order of the names
    form.event_types.set_names(["pel", "REWmag"])
    values = form.values()
    assert list(values["window"]) == ["pel", "REWmag"] and values["event_types"] == ("pel", "REWmag")
    assert values["window"]["pel"] == (0.0, 3.0)
    # the recipe in the form again, in a form of another window
    other = analysis(tmp_path)
    for step in STEPS:
        other.add_step(step)
    other.template_form.set_recipe(recipe)
    assert other.recipe("templates") == recipe
    assert other.template_form.event_types.window_of("pel") == (0.0, 3.0)
    # a recipe whose windows say which types are fitted is given back as
    # it is, until a type is checked or unchecked
    by_windows = dataclasses.replace(recipe, event_types=None)
    other.template_form.set_recipe(by_windows)
    assert other.recipe("templates") == by_windows
    pel = other.template_form.event_types.table.item(types.index("pel"), 0)
    pel.setCheckState(QtCore.Qt.CheckState.Unchecked)
    pel.setCheckState(QtCore.Qt.CheckState.Checked)
    assert other.recipe("templates") == recipe
    # every type checked: None
    other.template_form.event_types.all_button.click()
    assert other.template_form.values()["event_types"] is None
    # a window that ends before it starts
    form.event_types.set_names(None)
    table.cellWidget(types.index("REWmag"), 2).setValue(-2.0)
    with pytest.raises(ValueError, match="The window of 'REWmag' must end after it starts"):
        form.values()
    table.cellWidget(types.index("REWmag"), 2).setValue(2.0)
    # one window for every type again: the windows of the types are kept
    form.per_type.setChecked(False)
    assert form.values()["window"] == (-1.0, 2.0)
    form.window.setText("2, 1")
    with pytest.raises(ValueError, match="The window must end after it starts"):
        form.values()
    form.window.setText("pel: 0, 3")
    with pytest.raises(ValueError, match="A window per event type"):
        form.values()
    form.window.setText("-1, 2")
    form.per_type.setChecked(True)
    assert form.event_types.window_of("pel") == (0.0, 3.0)


def test_a_window_of_a_type_changed_greys_the_templates_out(analysis, tmp_path):
    _preprocessed(tmp_path)
    w = analysis(tmp_path)
    for step in STEPS:
        w.add_step(step)
    form = w.template_form
    form.min_events.setValue(1)
    form.per_type.setChecked(True)
    form.event_types.set_names(["REWmag", "pel"])
    assert _run(w, "templates").state is JobState.DONE
    assert w.stale_changes("templates") == []
    row = [text for text, _ in _types_listed(form)].index("pel")
    form.event_types.table.cellWidget(row, 1).setValue(0.0)
    assert w.stale_changes("templates") == ["form"]
    form.event_types.table.cellWidget(row, 1).setValue(-1.0)
    assert w.stale_changes("templates") == []
    form.per_type.setChecked(False)
    assert w.stale_changes("templates") == ["form"]


def test_the_fit_information_of_a_window_per_type():
    from types import SimpleNamespace

    fit = SimpleNamespace(
        pooling="all", event_types=["a", "b"], window={"a": (-1.0, 2.0), "b": (0.0, 1.0)},
        fs=10.0, rss=None, n_obs=None, penalties=None, cv_error=None,
    )
    assert analysis_module._fit_info(fit)["window (s)"] == {"a": [-1.0, 2.0], "b": [0.0, 1.0]}
    fit.window = (-1.0, 2.0)
    assert analysis_module._fit_info(fit)["window (s)"] == [-1.0, 2.0]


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


def _windows_shown(form) -> dict:
    """The window of each event type in the table of the template form."""
    table = form.event_types.table
    return {
        table.item(i, 0).data(QtCore.Qt.ItemDataRole.UserRole): (
            table.cellWidget(i, 1).value(), table.cellWidget(i, 2).value()
        )
        for i in range(table.rowCount())
    }


def test_the_event_types_to_fit_are_those_after_the_steps(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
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
    # the run form: a value, one that does not read, and the types
    form.window.setText("-1, 3")
    stale(["form"])
    assert "the run form changed" in view.stale_text
    form.window.setText("-1")
    stale(["form"])
    form.window.setText("-1.0, 2.0")
    stale([])
    form.event_types.all_button.click()
    stale(["form"])
    form.event_types.set_names(["REWmag", "pel"])
    stale([])
    # the data, and two at once
    quantity = w.quantity_box.currentText()
    w.quantity_box.setCurrentText("dff" if quantity == "z" else "z")
    stale(["data"])
    form.window.setText("-1, 3")
    stale(["data", "form"])
    assert "the data and the run form changed" in view.stale_text
    w.quantity_box.setCurrentText(quantity)
    form.window.setText("-1.0, 2.0")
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
    assert type_color(6) == "#000000"


def test_the_trace_of_a_recording_with_its_events_and_the_fit(analysis, tmp_path):
    pre = _preprocessed(tmp_path)
    w = analysis(tmp_path)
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
    tables = w.shown["tables"]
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
    form = w.template_form
    form.pooling.setCurrentIndex(form.pooling.findData("shrink"))
    form.intercept.setChecked(False)
    form.min_events.setValue(1)
    job = _run(w, "templates")
    assert job.state is JobState.FAILED
    assert "failed: NotImplementedError" in w.state.text()
    assert w.shown is None
    # a value that the form refuses is shown, and nothing runs
    w.ert_form.window.setText("-1")
    assert not w.run("erts")
    assert "start and the end" in w.state.text()
    w.ert_form.window.setText("-1, 2")
    assert w.run("erts")
    job = w.job[0]
    w.cancel()
    assert job.state is JobState.CANCELLED
    assert "cancelled" in w.state.text()
    assert w.run_erts_button.isEnabled()
    job = _run(w, "erts")
    assert job.state is JobState.DONE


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
        "__init__.py", "__main__.py", "analysis.py", "app.py", "export.py", "forms.py",
        "events_tab.py", "icon.py", "importing.py", "raster.py", "recipe_forms.py", "theme.py",
        "trace.py", "views.py",
        "widgets.py", "window.py",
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
