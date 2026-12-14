"""The Import tab of the desktop app (``behapy.desktop.ImportWindow``).

The TDT blocks are the fake blocks of test_importers, patched in this
process, so their jobs run in ``InlinePool``, which runs each job when
it is submitted; a MedPC import runs in a real ``JobPool``. Runs
offscreen.
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("pytestqt")
pytest.importorskip("tdt")

import numpy as np  # noqa: E402
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from behapy.dataset import Dataset, RecordingId  # noqa: E402
from behapy.desktop.app import MainWindow  # noqa: E402
from behapy.desktop.importing import ImportWindow  # noqa: E402
from behapy.importers import EventStore, StreamStore  # noqa: E402
from behapy.workbench.jobs import PROGRESS, Job, JobPool, JobState  # noqa: E402

import test_importers  # noqa: E402
from test_importers import MEDPC, PROFILE, FakeBlocks  # noqa: E402


class InlinePool:
    """A ``JobPool`` that runs each job in this process when it is
    submitted; ``poll`` gives the jobs once."""

    def __init__(self):
        self.jobs = []
        self._changed = []

    def submit(self, fn, *args, **kwargs):
        job = Job(len(self.jobs) + 1, getattr(fn, "__name__", "job"))

        def report(done, total, item=None):
            job.progress = (done, total, item)

        args = [report if a is PROGRESS else a for a in args]
        kwargs = {k: report if v is PROGRESS else v for k, v in kwargs.items()}
        try:
            job.result = fn(*args, **kwargs)
            job.state = JobState.DONE
        except Exception as e:
            job.error = f"{type(e).__name__}: {e}"
            job.state = JobState.FAILED
        self.jobs.append(job)
        self._changed.append(job)
        return job

    def poll(self, timeout=0.0):
        changed, self._changed = self._changed, []
        return changed

    def cancel(self, job):
        return False

    def close(self):
        pass


@pytest.fixture
def project(tmp_path):
    """A project with two blocks of two boxes under ``src/``."""
    root = tmp_path / "project"
    Dataset.create(root)
    blocks = FakeBlocks(root / "src")
    blocks.add("Rig1/Mag-01")
    blocks.add("Rig1/Mag-02", subject="046141_42")
    with blocks.patch():
        yield root


@pytest.fixture
def importing(qtbot):
    """A function that opens the Import tab on a project."""

    def make(root=None, pool=None):
        w = ImportWindow(root, pool=pool or InlinePool())
        qtbot.addWidget(w)
        w.resize(1400, 900)
        w.show()
        return w

    return make


def _scanned(w):
    w.scan()
    w.wait_for(w.scan_job)
    assert w.scan_job.state is JobState.DONE, w.scan_job.error


def _with_profile(root):
    Dataset(root).save_import_profile("fp", dict(PROFILE, source_root="src"))


def _key(w, source, store):
    plan, _ = w.session.plan
    return plan.index[(plan["source"] == source) & (plan["store"] == store)][0]


def _settle():
    QtWidgets.QApplication.processEvents()


def _set(model, row, column, value, role=QtCore.Qt.ItemDataRole.EditRole):
    """An edit of a cell, as the table makes it."""
    done = model.setData(model.index(row, model.column_of(column)), value, role)
    _settle()
    return done


def _cell(model, row, column, role=QtCore.Qt.ItemDataRole.DisplayRole):
    return model.data(model.index(row, model.column_of(column)), role)


def _editor(w, row, column):
    """The editor that stays open on a cell of the stores."""
    model = w.stores_model
    return w.stores_view.indexWidget(model.index(row, model.column_of(column)))


def _store_row(w, store, box=""):
    frame = w.stores_model.frame()
    return int(np.flatnonzero((frame["store"] == store) & (frame["box"] == box))[0])


EDITABLE = QtCore.Qt.ItemFlag.ItemIsEditable


def test_the_steps(importing, project):
    w = importing(project)
    assert w.step() == 0
    assert [b.text() for b in w.step_buttons] == [
        "1  Source", "2  Stores", "3  Names", "4  Plan and import"]
    w.next_button.click()
    assert (w.step(), w.next_button.text()) == (1, "Next: Names")
    w.step_buttons[3].click()
    assert w.step() == 3
    assert not w.next_button.isVisible()
    w.back_button.click()
    assert w.step() == 2


def test_the_stores_given_roles_in_the_table(importing, project):
    w = importing(project)
    w.new_profile("rig1")
    w.set_folder(project / "src")
    assert (w.session.profile.source_root, w.folder.text()) == ("src", "src")
    _scanned(w)
    assert w.sources_model.rowCount() == 2
    assert w.sources_label.text().startswith("2 sources in ")
    model = w.stores_model
    assert list(model.frame()["store"]) == ["A405", "A465", "B405", "B465", "Cam1", "PrtA",
                                            "PrtB"]
    row = _store_row(w, "A465")
    # the cells that can be edited have their editors open, with no text
    # of their own under them
    role = _editor(w, row, "role")
    assert isinstance(role, QtWidgets.QComboBox)
    assert role.currentText() == "leave out"
    assert _cell(model, row, "role") == ""
    assert model.flags(model.index(row, model.column_of("role"))) & EDITABLE
    # a store without a role has nothing else to edit
    assert not model.flags(model.index(row, model.column_of("channel"))) & EDITABLE
    assert _editor(w, row, "channel") is None
    assert [role.itemData(i) for i in range(role.count())] == [
        "", "signal", "isosbestic", "control", "ratiometric", "events"]
    # the columns fit their text, and keep the widths they are given
    view = w.stores_view
    assert view.columnWidth(model.column_of("role")) > view.fontMetrics().horizontalAdvance(
        "ratiometric")
    view.setColumnWidth(model.column_of("label"), 150)

    # a role chosen in its list, written at once; the other cells of the
    # row open
    role.setCurrentIndex(role.findData("signal"))
    role.activated.emit(role.currentIndex())
    _settle()
    assert w.session.profile.streams == [StreamStore("A465", type="signal")]
    assert isinstance(_editor(w, row, "channel"), QtWidgets.QLineEdit)
    assert _editor(w, row, "events") is None
    # a text typed, taken when the cell is left
    box = _editor(w, row, "box")
    box.setText("A")
    view.itemDelegate().commitData.emit(box)
    _settle()
    row = _store_row(w, "A465", "A")
    assert w.session.profile.streams[0].box == "A"
    for column, value in (("channel", "GCaMP"), ("label", "DLS"), ("reference", "iso")):
        assert _set(model, row, column, value)
    assert view.columnWidth(model.column_of("label")) == 150
    assert w.session.profile.streams == [
        StreamStore("A465", type="signal", channel="GCaMP", reference="iso", label="DLS", box="A")]
    assert Dataset(project).load_import_profile("rig1")["streams"][0]["store"] == "A465"
    # the events columns do not apply to a channel
    assert not model.flags(model.index(row, model.column_of("events"))) & EDITABLE
    assert _cell(model, row, "events", QtCore.Qt.ItemDataRole.ToolTipRole) == "Not for this role"
    # the reference is not there yet: a problem of each row, which the
    # plan shows; it is made when its step is shown
    assert w.step_buttons[3].text() == "4  Plan and import"
    assert w.problems.count() == 0
    w.show_step(3)
    assert w.problems.count() == 2
    assert w.step_buttons[3].text() == "4  Plan and import (0 new, 2 problems)"
    w.show_step(1)
    assert not _set(model, row, "store_channel", "two")
    assert "a number" in w.state.text()
    row = _store_row(w, "A405")
    _set(model, row, "role", "isosbestic")
    _set(model, row, "box", "A")
    row = _store_row(w, "A405", "A")
    reference = _editor(w, _store_row(w, "A465", "A"), "reference")
    assert [reference.itemText(i) for i in range(reference.count())] == ["none"]
    _set(model, row, "channel", "iso")
    _set(model, row, "label", "DLS")
    assert w.session.counts() == {"new": 4}
    assert [v for _, v in w._store_choices(_store_row(w, "A465", "A"), "reference")] == [
        "", "iso", None]
    # the list of the open editor follows the channels given
    assert [reference.itemText(i) for i in range(reference.count())] == ["none", "iso"]
    assert reference.currentText() == "iso"


    # events, with names; names that cannot be read are not taken
    row = _store_row(w, "PrtA")
    _set(model, row, "role", "events")
    _set(model, row, "box", "A")
    row = _store_row(w, "PrtA", "A")
    assert [v for _, v in w._store_choices(row, "decode")] == ["bits", "bounded"]
    assert not _set(model, row, "names", "0: lp, mag")
    assert "is not '<value>: <name>'" in w.state.text()
    assert _set(model, row, "names", "0: lp, 1: mag")
    assert w.session.profile.events == [EventStore("PrtA", box="A", names={"0": "lp", "1": "mag"})]
    assert w.session.counts() == {"new": 6}
    assert _set(model, row, "invert", QtCore.Qt.CheckState.Checked.value,
                QtCore.Qt.ItemDataRole.CheckStateRole)
    assert w.session.profile.events[0].invert
    # undone and done again
    w.undo()
    assert not w.session.profile.events[0].invert
    w.redo()
    assert w.session.profile.events[0].invert
    # a role taken away
    _set(model, _store_row(w, "A405", "A"), "role", "")
    assert [r.store for r in w.session.profile.streams] == ["A465"]
    assert _editor(w, _store_row(w, "A405"), "role").currentText() == "leave out"
    assert _editor(w, _store_row(w, "A405"), "channel") is None


def test_the_text_of_the_store_editors_is_not_selected(importing, project):
    # the view selects the text of an editor it opens, as for one about
    # to be typed in; the editors of the stores open with the project
    _with_profile(project)
    w = importing(project)
    edits = w.stores_view.viewport().findChildren(QtWidgets.QLineEdit)
    assert len([e for e in edits if e.text()]) > 10
    assert not [e.text() for e in edits if e.hasSelectedText()]


def test_names_from_the_parts_of_the_metadata(importing, project):
    Dataset(project).save_import_profile(
        "fp", dict(PROFILE, source_root="src", names={}, short_ids=False))
    w = importing(project)
    _scanned(w)
    w.show_step(2)
    meta = w.metadata_model.frame()
    assert list(meta.columns)[:3] == ["source", "path.1", "path.2"]
    assert list(meta["Subject"]) == ["046139_40", "046141_42"]
    # the defaults
    names = w.names_model.frame()
    assert list(names["subject"]) == ["046139.40"] * 2 + ["046141.42"] * 2
    assert list(names["session"]) == ["Mag.01", "Mag.01", "Mag.02", "Mag.02"]
    # the parts of a value
    w.select_value("Rig1/Mag-01", "Subject")
    assert w.part_texts() == ["{Subject}  046139_40", "{Subject.1}  046139", "{Subject.2}  40"]
    # a template per box, filled with parts clicked
    assert w.per_box["subject"].isVisibleTo(w)
    w.per_box["subject"].setChecked(True)
    assert set(w.template_edits["subject"]) == {"A", "B"}
    for box, part in (("A", 1), ("B", 2)):
        edit = w.template_edits["subject"][box]
        edit.clear()
        edit.focused.emit()
        w.part_buttons[part].click()
        _settle()
    assert w.session.profile.names["subject"] == {"A": "{Subject.1}", "B": "{Subject.2}"}
    assert list(w.names_model.frame()["subject"]) == ["046139", "40", "046141", "42"]
    assert w.short_ids.isVisibleTo(w)
    w.short_ids.setChecked(True)
    assert list(w.names_model.frame()["subject"]) == ["046139", "046140", "046141", "046142"]
    # a template typed in
    edit = w.template_edits["task"][""]
    edit.setText("{path.2.1}")
    edit.editingFinished.emit()
    assert set(w.names_model.frame()["task"]) == {"Mag"}
    # one that gives nothing is red, with why
    edit = w.template_edits["session"][""]
    edit.setText("{path.9}")
    edit.editingFinished.emit()
    model = w.names_model
    assert isinstance(_cell(model, 0, "session", QtCore.Qt.ItemDataRole.ForegroundRole),
                      QtGui.QColor)
    assert _cell(model, 0, "session", QtCore.Qt.ItemDataRole.ToolTipRole) == (
        "no session: the path has 2 folders, not 9")
    assert w.session.counts() == {"problem": 16}
    w.undo()
    assert w.session.profile.names["session"] == "{path.-1}"
    assert edit.text() == "{path.-1}"
    # a name the files do not hold, typed in the table of the names
    assert model.flags(model.index(1, model.column_of("subject"))) & EDITABLE
    assert w.names_view.editTriggers() & QtWidgets.QAbstractItemView.EditTrigger.CurrentChanged
    assert not model.flags(model.index(1, model.column_of("source"))) & EDITABLE
    assert _set(model, 1, "subject", "S07")
    assert _cell(model, 1, "subject") == "S07"
    assert _cell(model, 1, "subject", QtCore.Qt.ItemDataRole.FontRole).italic()
    plan, _ = w.session.plan
    rows = plan[(plan["source"] == "Rig1/Mag-01") & (plan["box"] == "B")]
    assert set(rows["subject"]) == {"S07"}
    assert _set(model, 1, "subject", "")
    assert _cell(model, 1, "subject") == "046140"
    assert w.session.profile.edits == []
    # one template again
    w.per_box["subject"].setChecked(False)
    assert w.session.profile.names["subject"] == "{Subject.1}"
    assert list(w.template_edits["subject"]) == [""]


def test_the_plan_edited_and_imported(importing, project, qtbot, monkeypatch):
    _with_profile(project)
    w = importing(project)
    _scanned(w)
    w.show_step(3)
    assert w.plan_model.rowCount() == 16
    assert w.summary.text() == "16 rows from 2 sources: 16 new."
    key = _key(w, "Rig1/Mag-01", "B465")
    w.select_row(key)
    assert w.selected_rows() == [key]
    # the label of one channel alone: the recording loses its reference
    w.edit_rows([key], label="DMS")
    assert w.plan_model.frame().loc[w._row_of(key), "label"] == "DMS *"
    assert w.selected_rows() == [key]
    assert w.session.counts() == {"new": 14, "problem": 2}
    assert w.problems.item(0).text() == "Rig1/Mag-01, B405: the recording has no signal"
    w.problems.itemClicked.emit(w.problems.item(0))
    assert len(w.selected_rows()) == 1
    w.edit_rows([key, _key(w, "Rig1/Mag-01", "B405")], label="DMS")
    assert w.session.counts() == {"new": 16}
    plan, _ = w.session.plan
    w.skip_rows(list(plan.index[plan["store"] == "Cam1"]))
    w.filter_box.setCurrentIndex(w.filter_box.findData("skipped"))
    assert w.plan_model.rowCount() == 4
    assert set(w.plan_model.frame()["store"]) == {"Cam1"}
    # a row hidden by the filter is shown when it is selected
    w.select_row(key)
    assert w.filter_box.currentIndex() == 0
    assert w.summary.text() == "16 rows from 2 sources: 12 new, 4 skipped."

    assert w.start_import()
    w.wait_for(w.import_job)
    assert w.import_job.state is JobState.DONE, w.import_job.error
    assert w.session.counts() == {"imported": 12, "skipped": 4}
    assert w.state.text().startswith("12 written, 0 failed. The record is ")
    assert len(list((project / "etc/import").glob("fp-*.csv"))) == 1
    rec = RecordingId("046140", "Mag.01", "Mag", "01", "DMS")
    assert Dataset(project).raw_sources(rec)["GCaMP"]["store"] == "B465"
    assert not w.start_import()
    assert w.state.text().startswith("Nothing to import")

    # Overwrite asks first, with the files it replaces
    texts = []

    def answer(button):
        def question(parent, title, text):
            texts.append(text)
            return button
        return question

    w.overwrite.setChecked(True)
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        answer(QtWidgets.QMessageBox.StandardButton.No))
    assert not w.start_import()
    assert texts[0].startswith("The import replaces 12 files:\n\nrawdata/sub-046139/")
    assert "… and 0 more" not in texts[0]
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        answer(QtWidgets.QMessageBox.StandardButton.Yes))
    assert w.start_import()
    w.wait_for(w.import_job)
    assert w.state.text().startswith("12 written")
    with qtbot.waitSignal(w.preprocessRequested) as blocker:
        w.preprocess_button.click()
    assert blocker.args == [str(Dataset(project).root)]


def test_a_preview_of_a_recording(importing, project):
    _with_profile(project)
    w = importing(project)
    _scanned(w)
    w.show_step(3)
    w.select_row(_key(w, "Rig1/Mag-01", "A465"))
    w.wait_for(w.preview_job[0])
    assert sorted(w.trace.curves) == ["GCaMP", "iso"]
    assert len(w.trace.plots) == 2
    assert w.preview_label.text().startswith("sub-046139 ses-Mag.01 label-DLS from Rig1/Mag-01")
    # a row of events has no preview
    job = w.preview_job[0]
    w.select_row(_key(w, "Rig1/Mag-01", "PrtA"))
    assert w.preview_job[0] is job


def test_a_profile_from_a_session_map(importing, project):
    etc = project / "etc"
    (etc / "map.csv").write_text(test_importers.SessionMapTests.MAP)
    (etc / "experiment.json").write_text('{"event_names": {"events": ["lp", "mag"]}}')
    w = importing(project)
    w.from_session_map(etc / "map.csv", etc / "experiment.json", project / "src")
    profile = w.session.profile
    assert profile.source_root == "src"
    assert profile.event("PrtA").names == {"0": "lp", "1": "mag"}
    assert w.undo_action.isEnabled()
    # only the blocks of the map are imported (Rig1/Mag-03 is not there)
    assert profile.include == ["Rig1/Mag-01", "Rig1/Mag-03"]
    assert w.include.text() == "Rig1/Mag-01, Rig1/Mag-03"
    _scanned(w)
    plan, status = w.session.plan
    assert set(plan["source"]) == {"Rig1/Mag-01"}
    assert set(plan["subject"]) == {"S1"}
    assert set(status) == {"new"}
    w.show_step(3)
    assert set(w.plan_model.frame()["subject"]) == {"S1 *"}
    # the names of the map in the names step
    assert list(w.names_model.frame()["subject"]) == ["S1"]
    assert list(w.names_model.frame()["session"]) == ["Mag.01"]


def test_several_sources_left_out(importing, project):
    _with_profile(project)
    w = importing(project)
    _scanned(w)
    w.sources_view.selectAll()
    assert w.selected_sources() == ["Rig1/Mag-01", "Rig1/Mag-02"]
    w.skip_sources(w.selected_sources())
    assert list(w.session.sources_table()["skipped"]) == [True, True]


def test_a_new_project(importing, tmp_path):
    w = importing()
    assert w.session is None
    assert not w.scan_button.isEnabled()
    w.new_project(tmp_path / "new")
    assert (tmp_path / "new/dataset_description.json").exists()
    assert w.root.resolve() == (tmp_path / "new").resolve()
    assert w.scan_button.isEnabled()
    assert "Not scanned yet" in w.sources_label.text()


def test_a_medpc_import_in_a_worker(importing, tmp_path):
    root = tmp_path / "project"
    dataset = Dataset.create(root)
    (root / "medpc").mkdir()
    for subject in ("S1", "S2"):
        (root / "medpc" / f"2026-01-02.Subject {subject}").write_text(MEDPC.format(subject=subject))
    dataset.save_import_profile("medpc", {
        "format": "medpc", "source_root": "medpc",
        "events": [{"store": "Y", "decode": "medpc",
                    "names": {"1": "lp", "2": "mag", "6": "ledon"}}],
        "names": {"subject": "{Subject}", "session": "{start:%Y%m%d}",
                  "task": "{Experiment}"},
    })
    with JobPool(1) as pool:
        w = importing(root, pool)
        assert w.format_box.currentData() == "medpc"
        _scanned(w)
        assert w.session.counts() == {"new": 2}
        assert w.start_import()
        w.wait_for(w.import_job, 120)
        assert w.import_job.state is JobState.DONE, w.import_job.error
        assert w.session.counts() == {"imported": 2}
        assert "Importing" in w.log.text()
        w.close()
    events = dataset.load_events(RecordingId("S2", "20260102", "Mag", "01", "events"))
    assert len(events) == 6


def test_the_main_window_opens_an_import_in_preprocessing(qtbot, project, tmp_path):
    _with_profile(project)
    with JobPool(1) as pool:
        w = MainWindow(None, preview_pool=pool, batch_pool=pool, analysis_pool=pool,
                       import_pool=InlinePool())
        qtbot.addWidget(w)
        w.show()
        assert w.tabs.currentWidget() is w.importing
        assert [w.tabs.tabText(i) for i in range(3)] == [
            "Import", "Preprocessing", "Event extraction"]
        w.importing.open_project(project)
        assert w.preprocess.session.dataset.root == w.importing.root
        assert w.analysis.root == w.importing.root
        _scanned(w.importing)
        assert w.importing.start_import()
        w.importing.wait_for(w.importing.import_job)
        w.importing.preprocess_button.click()
        assert w.tabs.currentWidget() is w.preprocess
        assert w.preprocess.status_model.rowCount() == 4
        # a project opened in another tab is opened in the Import tab
        other = tmp_path / "other"
        Dataset.create(other)
        w.preprocess.open_project(other)
        assert w.importing.root == w.preprocess.session.dataset.root
        w.close()
