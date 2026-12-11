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

from PySide6 import QtWidgets  # noqa: E402

from behapy.dataset import Dataset, RecordingId  # noqa: E402
from behapy.desktop.app import MainWindow  # noqa: E402
from behapy.desktop.importing import ImportWindow  # noqa: E402
from behapy.importers import EventStore, NameRule, StreamStore  # noqa: E402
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


def test_a_profile_made_in_the_tab(importing, project):
    w = importing(project)
    assert (w.session.name, w.profile_box.currentText()) == ("fp", "fp")
    w.new_profile("rig1")
    assert w.session.profiles() == ["rig1"]
    w.set_folder(project / "src")
    assert (w.session.profile.source_root, w.folder.text()) == ("src", "src")
    _scanned(w)
    assert w.sources_model.rowCount() == 2
    assert w.sources_label.text().startswith("2 sources in ")
    assert list(w.stores_model.frame()["store"]) == [
        "A405", "A465", "B405", "B465", "Cam1", "PrtA", "PrtB"]
    assert "No rows" in w.summary.text()

    # a role given in the form, written at once
    form = w.store_form
    w.select_store("A465")
    assert form.title.text() == "<b>A465</b>"
    form.role.setCurrentIndex(form.role.findData("signal"))
    form.box.setText("A")
    form.channel.setText("GCaMP")
    form.reference.setCurrentText("iso")
    form.label.setText("DLS")
    form.set_button.click()
    assert w.session.profile.streams == [
        StreamStore("A465", type="signal", channel="GCaMP", reference="iso", label="DLS", box="A")]
    assert Dataset(project).load_import_profile("rig1")["streams"][0]["store"] == "A465"
    role = w.stores_model.frame().set_index("store").loc["A465", "role"]
    assert role == "signal GCaMP of DLS, box A"
    # the reference is not there yet: a problem of each row
    assert w.session.counts() == {"problem": 2}
    assert w.problems.count() == 2
    assert "iso" in w.problems.item(0).text()
    w.select_store("A405")
    form.role.setCurrentIndex(form.role.findData("isosbestic"))
    form.box.setText("A")
    form.channel.setText("iso")
    form.label.setText("DLS")
    form.set_button.click()
    assert w.session.counts() == {"new": 4}
    assert not w.problems.isVisible()
    # events, with names; names that cannot be read are not taken
    w.select_store("PrtA")
    form.role.setCurrentIndex(form.role.findData("events"))
    form.box.setText("A")
    form.names.setText("0: lp, mag")
    form.set_button.click()
    assert "Names:" in form.message.text()
    assert w.session.profile.events == []
    form.names.setText("0: lp, 1: mag")
    form.set_button.click()
    assert w.session.profile.events == [EventStore("PrtA", box="A", names={"0": "lp", "1": "mag"})]
    assert w.session.counts() == {"new": 6}

    # the subject split between the boxes, and what it gives a source
    row = w.names_form.rows["subject"]
    assert row["source"].currentData() == "notes"
    # (a field is taken when it is left, as editingFinished says)
    row["split"].setText("_")
    row["split"].editingFinished.emit()
    row["boxes"].setText("A, B")
    row["boxes"].editingFinished.emit()
    row["short_ids"].setChecked(True)
    assert w.session.profile.names["subject"] == NameRule(
        "notes", field="Subject", split="_", boxes=["A", "B"], short_ids=True)
    w.sources_view.selectRow(0)
    assert row["result"].text() == "→ A: 046139, B: 046140"
    assert w.names_form.rows["session"]["result"].text() == "→ Mag.01"
    plan, _ = w.session.plan
    assert set(plan["subject"]) == {"046139", "046141"}
    # undone and done again; the profile written each time
    w.undo()
    assert w.session.profile.names["subject"].boxes == ["A", "B"]
    assert not w.session.profile.names["subject"].short_ids
    assert not row["short_ids"].isChecked()
    w.redo()
    assert row["short_ids"].isChecked()
    assert Dataset(project).load_import_profile("rig1")["names"]["subject"]["short_ids"]
    # a role taken away
    w.select_store("A405")
    form.role.setCurrentIndex(form.role.findData(""))
    form.set_button.click()
    assert [r.store for r in w.session.profile.streams] == ["A465"]


def test_the_plan_edited_and_imported(importing, project, qtbot, monkeypatch):
    _with_profile(project)
    w = importing(project)
    _scanned(w)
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
    _scanned(w)
    plan, status = w.session.plan
    ours = plan[plan["source"] == "Rig1/Mag-01"]
    assert set(ours["subject"]) == {"S1"}
    assert set(status[ours.index]) == {"new"}
    assert set(w.plan_model.frame()["subject"]) == {"S1 *", "046141.42"}


def test_a_new_project(importing, tmp_path):
    w = importing()
    assert w.session is None
    assert not w.scan_action.isEnabled()
    w.new_project(tmp_path / "new")
    assert (tmp_path / "new/dataset_description.json").exists()
    assert w.root.resolve() == (tmp_path / "new").resolve()
    assert w.scan_action.isEnabled()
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
        "names": {"subject": {"from": "notes", "field": "Subject"},
                  "session": {"from": "start", "format": "%Y%m%d"},
                  "task": {"from": "notes", "field": "Experiment"}},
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
