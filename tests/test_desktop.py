"""The desktop app: the preprocessing window, under the offscreen platform.

Smoke tests of the window driven as a person drives it (real mouse
events for the gestures on the trace, typed fields), each checked
against the files that ``Dataset`` reads back; the parity of the preview
with what ``Dataset.preprocess`` stores; the trace view's drawing from
its min/max pyramid; and the rules of the layer. They need PySide6,
pyqtgraph and pytest-qt, and are skipped without them.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("pytestqt")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from intervaltree import IntervalTree  # noqa: E402

import behapy  # noqa: E402
from behapy import fp  # noqa: E402
from behapy.dataset import PreprocessStatus  # noqa: E402
from behapy.desktop import main  # noqa: E402
from behapy.desktop.trace import PyramidCurve, TraceView  # noqa: E402
from behapy.desktop.window import PreprocessWindow  # noqa: E402
from behapy.workbench import JobPool, JobState, Mode  # noqa: E402
from behapy.workbench.panels import joint_marks  # noqa: E402

from test_workbench import (  # noqa: E402
    FILE_CALLS,
    FILE_MODULES,
    REC,
    REC2,
    _core_names_used,
    _defined,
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


def _open(w: PreprocessWindow, row: int = 0) -> None:
    w.table.selectRow(row)
    QtWidgets.QApplication.processEvents()
    assert w.editor is not None


def _type(field: QtWidgets.QLineEdit, text: str) -> None:
    field.setText(text)
    field.editingFinished.emit()


def _spans(view: TraceView, group: str, row: int = 0) -> list:
    return [tuple(float(v) for v in s) for s in view.marks(group, row)]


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
    view.set_marks("Steps", [7.0, 3.0], rows=[1])
    assert _spans(view, "Rejected", 1) == [(1.0, 2.0), (5.0, 6.0)]
    assert view.marks("Steps", 0).tolist() == []
    assert view.marks("Steps", 1).tolist() == [3.0, 7.0]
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


def test_the_gestures_in_three_modes_with_undo(window, tmp_path):
    dataset = _project(tmp_path, (REC,), rejections=((50.0, 53.0),))
    dataset.update_overrides(REC, {"detrend": {"hp_cutoff": 0.1}})
    w = window(tmp_path)
    _open(w)
    view = w.trace
    view.set_x_range(0.0, 300.0)
    QtWidgets.QApplication.processEvents()
    # Reject: Shift + drag rejects, a plain drag pans (to the left: later)
    before = view.x_range()
    drag(view, 150.0, 100.0, modifiers=NO_MODIFIER)
    assert view.x_range()[0] == pytest.approx(before[0] + 50.0, abs=2.0)
    assert dataset.load_rejections(REC) == IntervalTree.from_tuples([(50.0, 53.0)])
    view.set_x_range(0.0, 300.0)
    QtWidgets.QApplication.processEvents()
    drag(view, 200.0, 220.0)
    (added,) = [i for i in dataset.load_rejections(REC) if i.begin > 100]
    assert added.begin == pytest.approx(200.0, abs=1.0)
    assert added.end == pytest.approx(220.0, abs=1.0)
    assert _spans(view, "Rejected") == [(50.0, 53.0), (added.begin, added.end)]
    # a double click inside keeps it again
    double_click(view, 210.0)
    assert dataset.load_rejections(REC) == IntervalTree.from_tuples([(50.0, 53.0)])
    # Fixed step: a step at the left edge of the box, kept with the other keys
    w.mode_actions[Mode.FIXED_STEP].trigger()
    assert w.mode is Mode.FIXED_STEP
    drag(view, 240.0, 245.0)
    settings = dataset.load_overrides(REC)
    assert settings["detrend"] == {"hp_cutoff": 0.1}
    (step,) = settings["joint"]["fixed_steps"]
    assert step == pytest.approx(240.0, abs=1.0)
    assert view.marks("Steps").tolist() == [step]
    # Reference window
    w.mode_actions[Mode.REFERENCE_WINDOW].trigger()
    drag(view, 100.0, 160.0)
    window_set = dataset.load_overrides(REC)["joint"]["reference_window"]
    assert window_set == pytest.approx([100.0, 160.0], abs=1.0)
    assert _spans(view, "Window") == [tuple(window_set)]
    # undo and redo, by the shortcuts' actions
    assert w.undo_action.isEnabled()
    w.undo_action.trigger()
    assert "reference_window" not in dataset.load_overrides(REC)["joint"]
    assert _spans(view, "Window") == []
    w.redo_action.trigger()
    assert dataset.load_overrides(REC)["joint"]["reference_window"] == window_set
    # Fixed step: a double click removes the nearest step
    w.mode_actions[Mode.FIXED_STEP].trigger()
    double_click(view, step + 10.0)
    assert dataset.load_overrides(REC) == {
        "detrend": {"hp_cutoff": 0.1}, "joint": {"reference_window": window_set}
    }
    assert view.marks("Steps").tolist() == []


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
    _type(form.steps, "200, 100.5")
    assert dataset.load_overrides(REC)["joint"]["fixed_steps"] == [100.5, 200.0]
    assert w.trace.marks("Steps").tolist() == [100.5, 200.0]
    # emptied: the settings of the project again, the other keys stay
    form.clear_window.click()
    _type(form.steps, "")
    assert dataset.load_overrides(REC) == {"downsample_factor": 1, "joint": {"n_starts": 2}}
    # the tree shows the file and the config the recording gets
    assert form.tree.find("Settings file of the recording", "joint", "n_starts").text(1) == "2"
    assert form.tree.find("Config the recording gets", "joint", "n_starts").text(1) == "2"
    # the typed edits are edits of the marks: they undo
    w.undo_action.trigger()
    assert dataset.load_overrides(REC)["joint"]["fixed_steps"] == [100.5, 200.0]


def test_a_settings_file_that_does_not_load(window, tmp_path):
    dataset = _project(tmp_path, (REC, REC2))
    dataset.overrides_path(REC).write_text("{not json")
    w = window(tmp_path)
    w.refresh_status()
    assert w.status_model.frame()["problem"].iloc[0] != ""
    _open(w)
    form = w.settings_form
    assert form.message.text() != ""
    w.mode_actions[Mode.FIXED_STEP].trigger()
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
    w.mode_actions[Mode.FIXED_STEP].trigger()
    w.box_select(250.0, 251.0)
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
    assert marks["instrument_steps"] == [250.0]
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
    assert set(found) == {"__init__.py", "__main__.py", "forms.py", "trace.py", "widgets.py", "window.py"}
    assert {k: v for k, v in found.items() if v} == {}


def test_no_file_but_through_the_dataset():
    for name, tree in _trees().items():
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
    code = "import sys, behapy.workbench, behapy.visuals; print('behapy.desktop' in sys.modules)"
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

