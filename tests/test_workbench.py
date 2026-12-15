"""The workbench: the layer of the desktop app that has no window.

The project session and the recording editor against the files that
``Dataset`` reads back, batch preprocessing, the job pool with real
worker processes, the recipes and the scripts they write (run in a
fresh interpreter and compared to the last bit), and the rules of the
layer: only public names of the core, no file but through ``Dataset``,
and no window toolkit.
"""

import ast
import json
import logging
import operator
import os
import pickle
import subprocess
import sys
import tempfile
import time
import unittest
import warnings
from dataclasses import astuple, replace
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from intervaltree import Interval, IntervalTree

import behapy
from behapy import fp
from behapy.columns import Column, add_columns
from behapy.dataset import Dataset, PreprocessStatus, RecordingId
from behapy.events import combine_events, find_events, mean_erts
from behapy.templates import Group, Shrink
from behapy import workbench
from behapy.workbench import (
    PROGRESS,
    CombineTypes,
    ErtRecipe,
    EventEnds,
    EventsRecipe,
    FindEvents,
    JobPool,
    JobState,
    KeepEvents,
    LeaveOutEvents,
    Marks,
    Mode,
    ProjectSession,
    Relabel,
    SelectTypes,
    TemplateRecipe,
    preprocess_recordings,
    recipe_from_dict,
    recipe_to_dict,
)
from behapy.workbench import panels, summaries
from behapy.workbench.recipes import (
    BASIS_FUNCTIONS,
    FREE_OFFSETS,
    MARGIN,
    basis_matrix,
    basis_peaks,
    basis_size,
    basis_spec,
    default_basis,
    fixed_durations,
    widened,
)
from behapy.workbench import session as session_module

SRC = Path(behapy.__file__).parent
WORKBENCH = SRC / "workbench"
FS = 10.0
REC = RecordingId("s1", "a", "t", "1", "RDMS")
REC2 = RecordingId("s2", "a", "t", "1", "LDMS")
SEQUENTIAL = {"downsample_factor": 1, "normalisation": {"isosbestic": "sequential"}}
# the event types of the synthetic events
TYPES = ("rlp", "llp", "mag", "pel")
LEVELS = list(RecordingId.LEVELS)


def _frame(seed=0, duration=300.0, drop=None):
    """A signal and an isosbestic control that bleach, with noise; both
    near zero in ``drop``."""
    rng = np.random.default_rng(seed)
    n = int(duration * FS)
    t = np.arange(n) / FS
    sig = 60 * (1 + 0.4 * np.exp(-t / 300)) * (1 + 0.01 * rng.standard_normal(n))
    ctl = 80 * (1 + 0.2 * np.exp(-t / 400)) * (1 + 0.01 * rng.standard_normal(n))
    if drop is not None:
        dark = (t >= drop[0]) & (t < drop[1])
        sig[dark] *= 0.01
        ctl[dark] *= 0.01
    index = pd.Index(pd.to_timedelta(t, unit="s"), name="time")
    return pd.DataFrame({"sig": sig, "ctl": ctl}, index=index)


def _write_channels(root, rec, frame):
    """A raw recording stored per channel, as tdt2bids writes it."""
    dataset = Dataset(root)
    dataset.raw_path(rec, "sig").parent.mkdir(parents=True, exist_ok=True)
    for channel, meta in (
        ("sig", {"type": "signal", "reference": "ctl"}),
        ("ctl", {"type": "isosbestic"}),
    ):
        np.save(dataset.raw_path(rec, channel), frame[channel].to_numpy())
        with open(dataset.raw_path(rec, channel, "json"), "w") as f:
            json.dump({"fs": FS, "start_time": 0.0, **meta}, f)


def _write_events(root, rec, seed, n=120):
    """An events file of the run of ``rec`` with ``n`` events of ``TYPES``."""
    rng = np.random.default_rng(100 + seed)
    onsets = np.sort(rng.uniform(5.0, 290.0, n)).round(2)
    fn = Dataset(root).events_path(rec)
    fn.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"duration": 0.1, "event_id": rng.choice(TYPES, n)},
        index=pd.Index(onsets, name="onset"),
    ).to_csv(fn)


def _events_of(seed, n=120):
    """The onsets and types that ``_write_events`` writes for ``seed``."""
    rng = np.random.default_rng(100 + seed)
    onsets = np.sort(rng.uniform(5.0, 290.0, n)).round(2)
    return onsets, rng.choice(TYPES, n)


def _project(root, recordings=(REC,), rejections=((50.0, 53.0),), config=SEQUENTIAL,
             events=True, drop=None):
    """A project; returns its Dataset. ``rejections`` None leaves the
    recordings without a rejections file."""
    dataset = Dataset(root)
    for i, rec in enumerate(recordings):
        _write_channels(root, rec, _frame(seed=i, drop=drop))
        if rejections is not None:
            dataset.save_rejections(rec, IntervalTree.from_tuples(rejections))
        if events:
            _write_events(root, rec, i)
    (Path(root) / "etc").mkdir(exist_ok=True)
    (Path(root) / "etc" / "preprocess.json").write_text(json.dumps(config))
    return dataset


def _files(root):
    root = Path(root)
    return {
        fn.relative_to(root).as_posix(): fn.read_bytes()
        for fn in sorted(root.rglob("*"))
        if fn.is_file()
    }


class _TempRoot(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.root, True)


# ----------------------------------------------------------------------
# The project session


class StatusTests(_TempRoot):
    def test_the_table_of_the_recordings(self):
        dataset = _project(self.root, (REC, REC2), rejections=None)
        dataset.save_rejections(REC, IntervalTree.from_tuples([(5.0, 8.0), (50.0, 53.0)]))
        dataset.update_overrides(REC2, {"joint": {"gap_step_kind": "keep"}, "downsample_factor": 2})
        self.assertIs(dataset.preprocess(REC, "d"), PreprocessStatus.WRITTEN)
        session = ProjectSession(self.root)
        table = session.status()
        self.assertEqual(list(table.columns), list(session_module.STATUS_COLUMNS))
        self.assertEqual(list(table.index.names), list(RecordingId.LEVELS))
        self.assertEqual(list(table.index), [astuple(REC), astuple(REC2)])
        self.assertEqual(list(table["rejections"]), [True, False])
        self.assertEqual(list(table["n_rejected"]), [2, 0])
        self.assertEqual(list(table["settings"]), [(), ("downsample_factor", "joint.gap_step_kind")])
        self.assertEqual(list(table["problem"]), ["", ""])
        # without a derivative nothing is stored
        self.assertEqual(list(table["stored"]), [False, False])
        self.assertEqual(list(table["methods"]), [{}, {}])
        table = session.status("d")
        self.assertEqual(list(table["stored"]), [True, False])
        self.assertEqual(list(table["methods"]), [{"sig": "sequential"}, {}])
        # a derivative that holds nothing yet
        self.assertEqual(list(session.status("new")["stored"]), [False, False])

    def test_problems(self):
        dataset = _project(self.root, (REC, REC2))
        fn = dataset.overrides_path(REC2)
        fn.write_text("{not json")
        table = ProjectSession(self.root).status()
        self.assertEqual(table.loc[astuple(REC), "problem"], "")
        self.assertIn("not JSON", table.loc[astuple(REC2), "problem"])
        self.assertEqual(table.loc[astuple(REC2), "settings"], ())
        with self.assertRaises(ValueError):
            ProjectSession(self.root).status("preprocess")

    def test_a_project_without_recordings(self):
        table = ProjectSession(self.root).status()
        self.assertEqual(len(table), 0)
        self.assertEqual(list(table.columns), list(session_module.STATUS_COLUMNS))
        self.assertEqual(list(table.index.names), list(RecordingId.LEVELS))

    def test_the_default_derivative(self):
        _project(self.root)
        self.assertIsNone(ProjectSession(self.root).default_derivative())
        (Path(self.root) / "etc" / "preprocess.json").write_text(
            json.dumps({**SEQUENTIAL, "default_derivative": "d"})
        )
        self.assertEqual(ProjectSession(self.root).default_derivative(), "d")

    def test_open_and_close(self):
        _project(self.root)
        session = ProjectSession(self.root)
        self.assertIsNone(session.recording)
        editor = session.open(REC)
        self.assertIs(session.editor, editor)
        self.assertEqual(session.recording, REC)
        with self.assertRaises(FileNotFoundError):
            session.open(REC2)
        self.assertIs(session.editor, editor)
        session.close()
        self.assertIsNone(session.editor)


class FirstOpeningTests(_TempRoot):
    def test_what_find_disconnects_finds_is_saved(self):
        dataset = _project(self.root, rejections=None, drop=(100.0, 130.0))
        editor = ProjectSession(self.root).open(REC)
        found = fp.find_disconnects(fp.downsample(dataset.load_raw(REC), 1))
        self.assertGreater(len(found), 0)
        self.assertEqual(dataset.load_rejections(REC), found)
        self.assertEqual(editor.intervals, found)
        self.assertFalse(editor.can_undo)

    def test_when_find_disconnects_raises(self):
        dataset = _project(self.root, rejections=None)
        with mock.patch.object(session_module.fp, "find_disconnects", side_effect=RuntimeError("boom")):
            with self.assertLogs("behapy.workbench.session", level="WARNING") as logs:
                editor = ProjectSession(self.root).open(REC)
            self.assertIn("boom", logs.output[0])
            self.assertIn("no rejections file is written", logs.output[0])
            self.assertIsNone(dataset.load_rejections(REC))
            self.assertEqual(editor.marks, Marks())
            # the button keeps what is there
            with self.assertLogs("behapy.workbench.session", level="WARNING"):
                self.assertFalse(editor.find_disconnects())
        self.assertIsNone(dataset.load_rejections(REC))
        # an interval saved by hand writes the file; undoing it leaves the
        # file, without intervals
        self.assertTrue(editor.reject(10.0, 20.0))
        self.assertEqual(dataset.load_rejections(REC), IntervalTree.from_tuples([(10.0, 20.0)]))
        self.assertTrue(editor.undo())
        self.assertEqual(dataset.load_rejections(REC), IntervalTree())

    def test_a_file_is_kept(self):
        _project(self.root, drop=(100.0, 130.0))
        before = _files(self.root)
        with mock.patch.object(session_module.fp, "find_disconnects") as find:
            editor = ProjectSession(self.root).open(REC)
        find.assert_not_called()
        self.assertEqual(_files(self.root), before)
        self.assertEqual(editor.marks.rejected, ((50.0, 53.0),))


class EditorTests(_TempRoot):
    def setUp(self):
        super().setUp()
        self.dataset = _project(self.root)
        self.editor = ProjectSession(self.root).open(REC)

    def _on_disk(self):
        """The marks as the files hold them."""
        window = self.dataset.load_overrides(REC).get("joint", {}).get("reference_window")
        rows = sorted(self.dataset.load_rejections(REC))
        return Marks(
            rejected=tuple((i.begin, i.end) for i in rows),
            marked=tuple((i.begin, i.end, i.data) for i in rows if i.data is not None),
            reference_window=None if window is None else tuple(window),
        )

    def test_the_gestures_in_each_mode(self):
        editor = self.editor
        self.assertTrue(editor.box_select(20.0, 10.0))
        self.assertTrue(editor.box_select(52.0, 60.0, Mode.REJECT))
        self.assertEqual(editor.marks.rejected, ((10.0, 20.0), (50.0, 60.0)))
        # a box inside a rejected interval changes nothing
        self.assertFalse(editor.box_select(11.0, 12.0))
        self.assertFalse(editor.box_select(30.0, 30.0))
        self.assertTrue(editor.box_select(170.0, 150.0, Mode.REFERENCE_WINDOW))
        # a box in a step mode rejects its stretch, marked with the kind of
        # the mode, which wins over the marks of what it merges with; a
        # plain box keeps them
        self.assertTrue(editor.box_select(250.0, 252.0, "instrument step"))
        self.assertTrue(editor.box_select(301.0, 300.0, Mode.KEEP_STEP))
        self.assertTrue(editor.box_select(251.0, 255.0, Mode.KEEP_STEP))
        self.assertTrue(editor.box_select(254.0, 258.0))
        self.assertFalse(editor.box_select(300.2, 300.8, Mode.KEEP_STEP))
        self.assertEqual(
            editor.marks,
            Marks(
                rejected=((10.0, 20.0), (50.0, 60.0), (250.0, 258.0), (300.0, 301.0)),
                marked=((250.0, 258.0, "keep"), (300.0, 301.0, "keep")),
                reference_window=(150.0, 170.0),
            ),
        )
        self.assertEqual(self._on_disk(), editor.marks)
        # a double tap removes the interval under it, or in a step mode
        # marks it with that kind or takes that mark off; in the reference
        # window mode it does nothing
        self.assertTrue(editor.double_tap(15.0))
        self.assertFalse(editor.double_tap(30.0, Mode.REJECT))
        self.assertTrue(editor.double_tap(255.0, Mode.INSTRUMENT_STEP))
        self.assertTrue(editor.double_tap(300.5, Mode.KEEP_STEP))
        self.assertTrue(editor.double_tap(55.0, Mode.KEEP_STEP))
        self.assertFalse(editor.double_tap(100.0, Mode.KEEP_STEP))
        self.assertFalse(editor.double_tap(160.0, Mode.REFERENCE_WINDOW))
        self.assertEqual(
            editor.marks,
            Marks(
                rejected=((50.0, 60.0), (250.0, 258.0), (300.0, 301.0)),
                marked=((50.0, 60.0, "keep"), (250.0, 258.0, "instrument")),
                reference_window=(150.0, 170.0),
            ),
        )
        self.assertEqual(self._on_disk(), editor.marks)
        # marks set by name
        self.assertTrue(editor.mark(300.0, "instrument"))
        self.assertFalse(editor.mark(300.0, "instrument"))
        self.assertTrue(editor.mark(55.0, None))
        self.assertFalse(editor.mark(100.0, "keep"))
        self.assertEqual(editor.marks.marked, ((250.0, 258.0, "instrument"), (300.0, 301.0, "instrument")))
        with self.assertRaises(ValueError):
            editor.box_select(1.0, 2.0, "sideways")
        with self.assertRaises(ValueError):
            editor.reject(1.0, 2.0, "tonic")
        with self.assertRaises(ValueError):
            editor.mark(300.0, "tonic")
        self.assertEqual(self._on_disk(), editor.marks)

    def test_marks_stay_when_intervals_merge(self):
        editor = self.editor
        self.assertTrue(editor.mark(51.0, "keep"))
        # merged with a plain interval, the mark stays; with a marked one,
        # instrument wins
        self.assertTrue(editor.reject(52.0, 70.0))
        self.assertEqual(editor.marks.marked, ((50.0, 70.0, "keep"),))
        self.assertTrue(editor.reject(80.0, 90.0, "instrument"))
        self.assertTrue(editor.reject(65.0, 85.0))
        self.assertEqual(editor.marks.marked, ((50.0, 90.0, "instrument"),))
        # and so in the file, in its column step
        text = self.dataset.rejections_path(REC).read_text()
        self.assertEqual(text, "start_time,end_time,step\n50.0,90.0,instrument\n")

    def test_unmarked_intervals_take_the_kind_of_the_config(self):
        editor = self.editor
        self.assertEqual(editor.step_kind(), "instrument")
        self.dataset.update_overrides(REC, {"joint": {"gap_step_kind": "keep"}})
        self.assertEqual(editor.step_kind(), "keep")
        # when the settings of the recording do not load, that of the project
        self.dataset.overrides_path(REC).write_text('{"joint": {"step": 1}}')
        self.assertEqual(editor.step_kind(), "instrument")

    def test_settings_that_are_emptied_are_removed(self):
        editor = self.editor
        self.dataset.save_overrides(REC, {"downsample_factor": 1, "joint": {"n_starts": 2}})
        editor = ProjectSession(self.root).open(REC)
        editor.set_reference_window(10.0, 20.0)
        self.assertEqual(
            self.dataset.load_overrides(REC),
            {"downsample_factor": 1, "joint": {"n_starts": 2, "reference_window": [10.0, 20.0]}},
        )
        # None takes the window of the project: the key goes
        editor.clear_reference_window()
        self.assertEqual(
            self.dataset.load_overrides(REC), {"downsample_factor": 1, "joint": {"n_starts": 2}}
        )
        self.assertIsNone(editor.marks.reference_window)
        # with nothing else in it, the file goes
        editor.update_settings(remove=["downsample_factor", "joint"])
        editor.set_reference_window(1.0, 2.0)
        self.assertTrue(self.dataset.overrides_path(REC).exists())
        editor.clear_reference_window()
        self.assertFalse(self.dataset.overrides_path(REC).exists())
        self.assertEqual(editor.settings, {})

    def test_undo_and_redo(self):
        editor = self.editor
        self.assertFalse(editor.undo())
        self.assertFalse(editor.redo())
        states = [editor.marks]
        for edit in (
            lambda: editor.reject(10.0, 20.0),
            lambda: editor.set_reference_window(150.0, 170.0),
            lambda: editor.reject(250.0, 252.0, "instrument"),
            lambda: editor.mark(15.0, "keep"),
            lambda: editor.remove_rejection(51.0),
            lambda: editor.clear_rejections(),
        ):
            self.assertTrue(edit())
            states.append(editor.marks)
        # an edit that changes nothing is not one to undo
        self.assertFalse(editor.clear_rejections())
        for state in reversed(states[:-1]):
            self.assertTrue(editor.can_undo)
            self.assertTrue(editor.undo())
            self.assertEqual(editor.marks, state)
            self.assertEqual(self._on_disk(), state)
        self.assertFalse(editor.can_undo)
        for state in states[1:3]:
            self.assertTrue(editor.redo())
            self.assertEqual(self._on_disk(), state)
        # a new edit ends what can be redone
        self.assertTrue(editor.can_redo)
        editor.reject(200.0, 210.0)
        self.assertFalse(editor.can_redo)
        self.assertEqual(
            self._on_disk(),
            Marks(
                rejected=((10.0, 20.0), (50.0, 53.0), (200.0, 210.0)),
                reference_window=(150.0, 170.0),
            ),
        )

    def test_a_settings_file_that_does_not_load(self):
        self.dataset.overrides_path(REC).write_text('{"joint": {"step": 1}}')
        editor = ProjectSession(self.root).open(REC)
        self.assertIn("step", editor.settings_problem)
        self.assertEqual(editor.settings, {})
        before = _files(self.root)
        with self.assertRaises(ValueError):
            editor.set_reference_window(10.0, 20.0)
        with self.assertRaises(ValueError):
            editor.update_settings({"downsample_factor": 2})
        self.assertEqual(_files(self.root), before)
        self.assertFalse(editor.can_undo)
        # the intervals are another file
        self.assertTrue(editor.reject(10.0, 20.0))
        # a file that is mended loads again
        self.dataset.overrides_path(REC).write_text('{"joint": {"n_starts": 1}}')
        editor.set_reference_window(10.0, 20.0)
        self.assertEqual(editor.settings_problem, "")
        self.assertEqual(
            self.dataset.load_overrides(REC),
            {"joint": {"n_starts": 1, "reference_window": [10.0, 20.0]}},
        )

    def test_a_change_of_the_factor_makes_the_trace_again(self):
        editor = self.editor
        self.assertEqual(len(editor.trace.data), 3000)
        self.assertEqual(editor.update_settings({"downsample_factor": 2}), {"downsample_factor": 2})
        self.assertEqual(len(editor.trace.data), 1500)
        self.assertEqual(editor.trace.fs, FS / 2)
        self.assertEqual(len(editor.raw.data), 3000)
        # not an edit of the marks
        self.assertFalse(editor.can_undo)
        # the reference window is, also through update_settings
        editor.update_settings({"joint": {"reference_window": [12.0, 20.0]}})
        self.assertTrue(editor.undo())
        self.assertEqual(self.dataset.load_overrides(REC), {"downsample_factor": 2})

    def test_a_change_of_the_project_factor_is_taken_by_refresh_trace(self):
        editor = self.editor
        self.assertFalse(editor.refresh_trace())
        config = self.dataset.load_config()
        self.dataset.save_config(config.with_overrides({"downsample_factor": 3}))
        self.assertTrue(editor.refresh_trace())
        self.assertEqual(editor.trace.fs, FS / 3)
        self.assertFalse(editor.refresh_trace())

    def test_event_bounds(self):
        editor = self.editor
        events = self.dataset.load_events(REC)
        onsets = fp.index_seconds(events.index.get_level_values("onset"))
        self.assertTrue(editor.add_event_bounds())
        end = fp.index_seconds(editor.trace.data.index)[-1]
        self.assertEqual(
            editor.marks.rejected,
            ((-1.0, onsets.min() - 1), (50.0, 53.0), (onsets.max() + 1, end + 1)),
        )
        self.assertFalse(editor.add_event_bounds())
        self.dataset.events_path(REC).unlink()
        with self.assertLogs("behapy.workbench.session", level="WARNING"):
            self.assertFalse(editor.add_event_bounds())

    def test_the_preview_is_what_preprocess_stores(self):
        editor = self.editor
        editor.reject(100.0, 110.0)
        pre = editor.preview()
        self.assertIs(self.dataset.preprocess(REC, "d"), PreprocessStatus.WRITTEN)
        stored = self.dataset.load_preprocessed(REC, "d")
        pd.testing.assert_frame_equal(pre.data, stored.data, check_exact=True)
        self.assertEqual(pre.fits, stored.fits)
        self.assertEqual(editor.config(), self.dataset.effective_config(REC))


class BatchTests(_TempRoot):
    def test_counts_progress_and_errors(self):
        recs = [REC, REC2, RecordingId("s3", "a", "t", "1", "RDMS")]
        dataset = _project(self.root, recs[:2])
        # a recording without a rejections file, and one that cannot be fitted
        _write_channels(self.root, recs[2], _frame(seed=2))
        np.save(dataset.raw_path(REC2, "sig"), np.zeros(3000))
        calls = []
        with self.assertLogs("behapy.workbench.session", level="ERROR"):
            result = preprocess_recordings(
                dataset, name="d", progress=lambda *a: calls.append(a)
            )
        self.assertEqual(calls, [(1, 3, recs[0]), (2, 3, recs[1]), (3, 3, recs[2])])
        self.assertEqual(result.derivative, "d")
        self.assertEqual(
            result.statuses,
            {REC: PreprocessStatus.WRITTEN, recs[2]: PreprocessStatus.NO_REJECTIONS_FILE},
        )
        self.assertEqual(list(result.errors), [REC2])
        self.assertEqual(
            result.counts(), {"written": 1, "exists": 0, "no_rejections_file": 1, "failed": 1}
        )
        self.assertEqual(str(result), "1 written, 0 already stored, 1 without a rejections file, 1 failed")
        # again, for the first two only
        result = preprocess_recordings(dataset, recs[:1], "d")
        self.assertEqual(result.statuses, {REC: PreprocessStatus.EXISTS})
        result = preprocess_recordings(dataset, recs[:1], "d", overwrite=True)
        self.assertEqual(result.statuses, {REC: PreprocessStatus.WRITTEN})

    def test_the_checks_before_the_first_recording(self):
        dataset = _project(self.root)
        calls = []
        for name in ("preprocess", None):
            with self.subTest(name=name), self.assertRaises(ValueError):
                preprocess_recordings(dataset, name=name, progress=lambda *a: calls.append(a))
        self.assertEqual(calls, [])
        with self.assertRaises(TypeError):
            preprocess_recordings(dataset, name="d", progress="yes")
        self.assertEqual(dataset.preprocessed("d"), [])

    def test_a_derivative_of_the_old_format_stops_it(self):
        dataset = _project(self.root)
        fn = dataset.preprocessed_path(REC, "old")
        fn.parent.mkdir(parents=True)
        _frame().to_parquet(fn)
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)
        with self.assertRaisesRegex(ValueError, "earlier version"):
            preprocess_recordings(dataset, name="old")


# ----------------------------------------------------------------------
# The job pool


class JobPoolTests(unittest.TestCase):
    """With two real worker processes, shared by the tests."""

    @classmethod
    def setUpClass(cls):
        cls.pool = JobPool(2)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()

    def _run(self, fn, *args, **kwargs):
        return self.pool.wait(self.pool.submit(fn, *args, **kwargs), timeout=120)

    def test_a_result(self):
        job = self._run(operator.add, 2, 3)
        self.assertIs(job.state, JobState.DONE)
        self.assertEqual(job.result, 5)
        self.assertEqual(job.label, "add")
        self.assertIsNone(job.error)

    def test_an_error(self):
        job = self._run(int, "x")
        self.assertIs(job.state, JobState.FAILED)
        self.assertTrue(job.error.startswith("ValueError: invalid literal"), job.error)
        self.assertIn("Traceback", job.traceback)

    def test_logs_and_warnings(self):
        job = self._run(logging.getLogger("behapy.workbench.test").warning, "careful %s", 1)
        self.assertEqual(
            [(e.level, e.logger, e.message) for e in job.logs],
            [(logging.WARNING, "behapy.workbench.test", "careful 1")],
        )
        # below the level of the pool: not kept
        job = self._run(logging.getLogger("behapy.workbench.test").debug, "detail")
        self.assertEqual(job.logs, [])
        # a warning is kept by every job that gives it
        for _ in range(2):
            job = self._run(warnings.warn, "twice")
            self.assertEqual(len(job.logs), 1)
            self.assertIn("UserWarning: twice", job.logs[0].message)
            self.assertEqual(job.logs[0].logger, "py.warnings")

    def test_progress_of_a_batch(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, (REC, REC2))
            job = self._run(preprocess_recordings, dataset, None, "d", progress=PROGRESS)
            self.assertIs(job.state, JobState.DONE, job.error)
            self.assertEqual(job.progress, (2, 2, REC2))
            self.assertEqual(job.result.counts()["written"], 2)
            self.assertEqual(dataset.preprocessed("d"), [REC, REC2])
            self.assertTrue(any("Preprocessing subject s2" in e.message for e in job.logs))

    def test_a_preview_in_a_worker(self):
        with tempfile.TemporaryDirectory() as root:
            _project(root)
            editor = ProjectSession(root).open(REC)
            editor.reject(100.0, 120.0)
            job = self._run(editor.dataset.normalise, editor.recording, intervals=editor.intervals)
            self.assertIs(job.state, JobState.DONE, job.error)
            pd.testing.assert_frame_equal(job.result.data, editor.preview().data, check_exact=True)

    def test_cancel(self):
        pool = self.pool
        first = pool.submit(time.sleep, 60)
        second = pool.submit(time.sleep, 60)
        queued = pool.submit(operator.add, 1, 1)
        self.assertEqual((first.state, second.state, queued.state),
                         (JobState.RUNNING, JobState.RUNNING, JobState.QUEUED))
        self.assertTrue(pool.cancel(queued))
        self.assertIs(queued.state, JobState.CANCELLED)
        self.assertTrue(pool.cancel(first))
        self.assertIs(first.state, JobState.CANCELLED)
        self.assertEqual(pool.workers, 2)
        # a new worker takes the next job
        job = self._run(operator.add, 1, 2)
        self.assertEqual(job.result, 3)
        self.assertIs(second.state, JobState.RUNNING)
        self.assertTrue(pool.cancel(second))
        self.assertFalse(pool.cancel(job))
        self.assertFalse(pool.cancel(second))
        self.assertIsNone(queued.result)

    def test_a_worker_that_ends(self):
        job = self._run(os._exit, 3)
        self.assertIs(job.state, JobState.FAILED)
        self.assertIn("exit code 3", job.error)
        self.assertEqual(self._run(operator.mul, 2, 4).result, 8)

    def test_what_cannot_be_pickled(self):
        before = repr(self.pool)
        with self.assertRaises((pickle.PicklingError, AttributeError, TypeError)):
            self.pool.submit(lambda: 1)
        self.assertEqual(repr(self.pool), before)
        job = self._run(memoryview, b"abc")
        self.assertIs(job.state, JobState.FAILED)
        self.assertIn("memoryview", job.error)

    def test_wait_has_a_timeout(self):
        job = self.pool.submit(time.sleep, 30)
        with self.assertRaises(TimeoutError):
            self.pool.wait(job, timeout=0.2)
        self.assertTrue(self.pool.cancel(job))


class ClosedPoolTests(unittest.TestCase):
    def test_close(self):
        with JobPool(1) as pool:
            running = pool.submit(time.sleep, 30)
            queued = pool.submit(time.sleep, 30)
        self.assertIs(running.state, JobState.CANCELLED)
        self.assertIs(queued.state, JobState.CANCELLED)
        self.assertEqual(pool.workers, 0)
        self.assertEqual(pool.poll(), [])
        with self.assertRaises(RuntimeError):
            pool.submit(operator.add, 1, 2)
        pool.close()

    def test_the_number_of_workers(self):
        for workers in (0, -1, 1.5, True):
            with self.subTest(workers=workers), self.assertRaises(ValueError):
                JobPool(workers)


# ----------------------------------------------------------------------
# Recipes

SIDES = {
    "RDMS": {"rlp": "ipsilp", "llp": "contralp"},
    "LDMS": {"rlp": "contralp", "llp": "ipsilp"},
}
STEPS = (
    Relabel("label", SIDES),
    FindEvents("mag", ["pel"], concatenate_as="REWmag", add_inverse_as="NOREWmag"),
    FindEvents(
        "ipsilp", ["ipsilp", "mag"], allow_exact_matches=False, tolerance=2,
        concatenate_as="chain_ipsilp", add_inverse_as="first_ipsilp",
    ),
    SelectTypes(["REWmag", "NOREWmag", "first_ipsilp", "chain_ipsilp", "pel"]),
)
EVENTS = EventsRecipe(STEPS)


def _picks():
    """Two magazine entries of REC and a pellet of REC2, picked by hand."""
    onsets, types = _events_of(0)
    onsets2, types2 = _events_of(1)
    return (
        (astuple(REC), "mag", tuple(onsets[types == "mag"][:2]), "beam broken by the tail"),
        (astuple(REC2), "pel", (float(onsets2[types2 == "pel"][3]),), ""),
    )


# picked by hand, kept by a condition, and the ends of long events
KEPT = EventsRecipe([
    LeaveOutEvents(_picks()),
    *STEPS[:2],
    KeepEvents("pel", 'after("REWmag") <= 1.5', name="pel_fast", others="pel_slow"),
    KeepEvents(["ipsilp", "contralp"], 'onset < 150 and number <= 10 and label in ("RDMS",)'),
    KeepEvents("NOREWmag", 'during("pel_slow") or before("pel_slow") > 20', name="far", keep=True),
    EventEnds("pel_slow", "pel_slow_end"),
])
# a recording left out alone, stretches of time and a time range
CUT = EventsRecipe(
    STEPS, exclude_recordings=[REC2],
    exclude_stretches=[(astuple(REC), 100.0, 150.0, "asleep"), (None, 200.0, 210.0, "")],
    time_range=(10.0, 280.0),
)
# columns of the recordings: one by label, and one by subject and label
REGION = Column("region", "label", {"RDMS": "DMS", "LDMS": "DMS"})
HEMISPHERE = Column("hemisphere", ("subject", "label"), {("s1", "RDMS"): "right", ("s2", "LDMS"): "left"})
RECIPES = {
    "events": EVENTS,
    # the latency of a magazine entry from the pellet before it, in bins
    # a raw type left out, before the steps
    "events_without_llp": EventsRecipe(STEPS, exclude_types=["llp", "nothing"]),
    # a recording left out, with its data
    "erts_without_s2": ErtRecipe(
        "sig", (-1, 2), events=EventsRecipe(STEPS, exclude_levels={"subject": ["s2"]}),
    ),
    "events_in_bins": EventsRecipe([
        FindEvents("mag", "pel", direction="backward", bins=(0, 1, 10), labels=("near", "far")),
        FindEvents("mag", "pel", direction="backward", bins=2, labels=("early", "late")),
    ]),
    # types combined into a new one, kept or replaced
    "events_combined": EventsRecipe([
        *STEPS[:2],
        CombineTypes(["REWmag", "NOREWmag"], "anymag"),
        CombineTypes("pel", "reward", keep=False),
    ]),
    "erts": ErtRecipe("sig", (-1, 2), events=EVENTS),
    "erts_per_type": ErtRecipe(
        "sig", {"REWmag": (-1.0, 2.0), "pel": (-0.5, 1.5)}, method="baseline",
        baseline_window={"REWmag": (-1.0, 0.0), "pel": (-0.5, 0.0)}, events=EVENTS,
    ),
    "erts_z": ErtRecipe("sig", (-1.0, 2.0), method="z", baseline_window=(-1.0, 0.0),
                        quantity="z", events=EVENTS),
    # a window per type with one baseline for every type
    "erts_per_type_one_baseline": ErtRecipe(
        "sig", {"REWmag": (-1.0, 2.0), "pel": (-0.5, 1.5)}, method="z",
        baseline_window=(-0.5, 0.0), events=EVENTS,
    ),
    # some types cut, with one window for them all
    "erts_some_types": ErtRecipe("sig", (-1.0, 2.0), event_types=("pel", "REWmag"), events=EVENTS),
    # some types cut, with a window and a baseline per type
    "erts_some_types_per_type": ErtRecipe(
        "sig", {"REWmag": (-1.0, 2.0), "pel": (-0.5, 1.5)}, method="baseline",
        baseline_window={"REWmag": (-1.0, 0.0), "pel": (-0.5, 0.0)}, event_types=["pel"],
        events=EVENTS,
    ),
    "group_bspline": TemplateRecipe(
        "sig", (-1.0, 2.0), pooling=Group(("subject",)), basis=("bspline", 8),
        min_events=1, non_negative=False, events=EVENTS,
    ),
    "all_cosine": TemplateRecipe(
        "sig", (-1.0, 2.0), pooling="all", basis=("raised_cosine", 6), per_event=False,
        intercept=False, events=EVENTS,
    ),
    "shrink": TemplateRecipe(
        "sig", (-1.0, 2.0), pooling=Shrink(penalty=[30.0, float("inf")], block_s=60.0),
        event_types=["REWmag", "pel"], events=EVENTS,
    ),
    "shrink_cv": TemplateRecipe(
        "sig", (-1.0, 2.0), pooling=Shrink(levels=(), block_s=60.0, folds=3),
        quantity="z", events=EventsRecipe(STEPS[:2]),
    ),
    # a window per type, with a basis evaluated on each; the types
    # without a window are left out
    "templates_per_type": TemplateRecipe(
        "sig", {"REWmag": (-1.0, 2.0), "pel": (-0.5, 1.5), "NOREWmag": (0.0, 1.0)},
        pooling="all", basis=("bspline", 5), min_events=1, events=EVENTS,
    ),
    "shrink_per_type": TemplateRecipe(
        "sig", {"REWmag": (-1.0, 2.0), "pel": (-0.5, 1.5)},
        pooling=Shrink(penalty=[30.0, float("inf")], block_s=60.0), events=EVENTS,
    ),
    # a basis per type: break_basis with a break at the onset and one a
    # second later, B-splines, and free values for the type not named
    "templates_bases": TemplateRecipe(
        "sig", {"REWmag": (-1.0, 2.0), "pel": (-0.5, 1.5), "NOREWmag": (0.0, 1.0)},
        pooling="all", min_events=1, events=EVENTS,
        basis={"REWmag": ("break", 12, {"breaks": (0.0, 1.0)}), "pel": ("bspline", 6)},
    ),
    "shrink_bases": TemplateRecipe(
        "sig", (-1.0, 2.0), pooling=Shrink(penalty=[30.0, float("inf")], block_s=60.0),
        basis={"REWmag": ("break", 10, {"first": 2.0})}, event_types=["REWmag", "pel"],
        events=EVENTS,
    ),
    # a column of the recordings: the groups of a Shrink, and a Group
    "shrink_region": TemplateRecipe(
        "sig", (-1.0, 2.0), pooling=Shrink((), penalty=30.0, block_s=60.0, groups=("region",)),
        event_types=["REWmag", "pel"], events=EVENTS, columns=(REGION,),
    ),
    "group_hemisphere": TemplateRecipe(
        "sig", (-1.0, 2.0), pooling=Group(("region", "hemisphere")), min_events=1, per_event=False,
        events=EVENTS, columns=(REGION, HEMISPHERE),
    ),
    "events_kept": KEPT,
    "erts_kept": ErtRecipe("sig", (-1.0, 2.0), events=KEPT),
    "erts_cut": ErtRecipe("sig", (-1.0, 2.0), events=CUT),
    "templates_cut": TemplateRecipe(
        "sig", (-1.0, 2.0), pooling="all", min_events=1,
        events=EventsRecipe(STEPS[:2], exclude_stretches=CUT.exclude_stretches, time_range=(10.0, None)),
    ),
}


class RecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp()
        dataset = _project(cls.root, (REC, REC2))
        logging.disable(logging.WARNING)
        try:
            preprocess_recordings(dataset, name="d")
        finally:
            logging.disable(logging.NOTSET)
        cls.pre = dataset.derivative("d")

    @classmethod
    def tearDownClass(cls):
        __import__("shutil").rmtree(cls.root, True)

    def test_the_steps_are_the_calls_of_the_example(self):
        events = self.pre.events
        # as examples/analyse.py names the presses
        by_side = [
            of_label.rename(index=SIDES[label], level="event_id")
            for label, of_label in events.groupby(level="label")
        ]
        expected = pd.concat(by_side).sort_index()
        pd.testing.assert_frame_equal(STEPS[0].apply(events), expected, check_exact=True)
        expected = find_events(
            expected, reference="mag", source=["pel"], direction="forward",
            concatenate_as="REWmag", add_inverse_as="NOREWmag",
        )
        pd.testing.assert_frame_equal(
            EventsRecipe(STEPS[:2]).run(self.pre), expected, check_exact=True
        )
        expected = find_events(
            expected, reference="ipsilp", source=["ipsilp", "mag"], direction="forward",
            allow_exact_matches=False, tolerance=pd.to_timedelta("2s"),
            concatenate_as="chain_ipsilp", add_inverse_as="first_ipsilp",
        )
        types = expected.index.get_level_values("event_id")
        expected = expected.loc[types.isin(STEPS[3].types)]
        got = EVENTS.run(self.pre)
        pd.testing.assert_frame_equal(got, expected, check_exact=True)
        self.assertEqual(
            set(got.index.get_level_values("event_id")),
            {"REWmag", "NOREWmag", "first_ipsilp", "chain_ipsilp", "pel"},
        )
        # a type that a value of the level does not name keeps its name
        kept = Relabel("label", {"RDMS": {"rlp": "right"}}).apply(events)
        ids = kept.index.to_frame()
        left = ids["label"] == "LDMS"
        self.assertTrue(set(ids.loc[left, "event_id"]) <= set(TYPES))
        self.assertIn("right", set(ids.loc[~left, "event_id"]))
        self.assertNotIn("rlp", set(ids.loc[~left, "event_id"]))
        # a raw type left out: its events go before the steps
        recipe = RECIPES["events_without_llp"]
        self.assertEqual(recipe.exclude_types, ("llp", "nothing"))
        without = events.loc[events.index.get_level_values("event_id") != "llp"]
        pd.testing.assert_frame_equal(
            recipe.run(self.pre), EVENTS.apply(without), check_exact=True
        )
        self.assertEqual(EventsRecipe(exclude_types="mag"), EventsRecipe(exclude_types=["mag", "mag"]))
        left_out = EventsRecipe(exclude_types=TYPES).run(self.pre)
        self.assertEqual(len(left_out), 0)
        with self.assertRaises(TypeError):
            EventsRecipe(exclude_types=[1])
        # a recording left out: its events, and its data
        recipe = RECIPES["erts_without_s2"]
        self.assertEqual(recipe.events.exclude_levels, (("subject", "s2"),))
        self.assertEqual(recipe.events.levels(), {"subject": ["s2"]})
        self.assertEqual(recipe.events, EventsRecipe(STEPS, exclude_levels=[("subject", "s2")]))
        both = EventsRecipe(exclude_levels={"task": "x", "subject": ("s2", "s1")})
        self.assertEqual(both.exclude_levels, (("subject", "s1"), ("subject", "s2"), ("task", "x")))
        self.assertEqual(both.levels(), {"subject": ["s1", "s2"], "task": ["x"]})
        # a value that no recording has leaves out nothing
        pd.testing.assert_frame_equal(
            EventsRecipe(STEPS, exclude_levels={"task": "x"}).run(self.pre), EVENTS.run(self.pre),
            check_exact=True,
        )
        without = self.pre.without(subject="s2")
        pd.testing.assert_frame_equal(
            recipe.events.run(self.pre), EVENTS.run(without), check_exact=True
        )
        erts = recipe.run(self.pre)
        self.assertEqual(set(erts.index.get_level_values("subject")), {"s1"})
        pd.testing.assert_frame_equal(
            erts, ErtRecipe("sig", (-1, 2), events=EVENTS).run(without), check_exact=True
        )
        self.assertIn("pre = pre.without(subject=('s2',))", recipe.to_script(self.pre))
        for bad in ([("colour", "x")], [("subject", 2)], ["subject"], {"subject": [None]}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                EventsRecipe(exclude_levels=bad)

    def test_the_runs_are_the_calls_of_the_api(self):
        from behapy.events import extract_erts
        from behapy.templates import two_level_fit, bspline_basis

        events = EVENTS.run(self.pre)
        data = self.pre.dff("sig")
        recipe = RECIPES["erts_per_type"]
        pd.testing.assert_frame_equal(
            recipe.run(self.pre),
            extract_erts(data, events, {"REWmag": (-1.0, 2.0), "pel": (-0.5, 1.5)}, "baseline",
                         {"REWmag": (-1.0, 0.0), "pel": (-0.5, 0.0)}, fs=FS),
            check_exact=True,
        )
        recipe = RECIPES["group_bspline"]
        fit = recipe.run(self.pre)
        expected = two_level_fit(
            data, events, (-1.0, 2.0), fs=FS, pooling=Group(("subject",)), min_events=1,
            basis=bspline_basis(np.arange(-10, 20), 8), non_negative=False,
        )
        self.assertFalse(fit.non_negative)
        for name, table in recipe.tables(fit).items():
            pd.testing.assert_frame_equal(table, recipe.tables(expected)[name], check_exact=True)
        # a window per type, with the basis of each
        recipe = RECIPES["templates_per_type"]
        windows = {"REWmag": (-1.0, 2.0), "pel": (-0.5, 1.5), "NOREWmag": (0.0, 1.0)}
        fit = recipe.run(self.pre)
        expected = two_level_fit(
            data, events, windows, fs=FS, pooling="all", min_events=1,
            basis={
                "REWmag": bspline_basis(np.arange(-10, 20), 5),
                "pel": bspline_basis(np.arange(-5, 15), 5),
                "NOREWmag": bspline_basis(np.arange(0, 10), 5),
            },
        )
        self.assertEqual(fit.fit.window, windows)
        self.assertEqual(fit.fit.event_types, ["NOREWmag", "REWmag", "pel"])
        for name, table in recipe.tables(fit).items():
            pd.testing.assert_frame_equal(table, recipe.tables(expected)[name], check_exact=True)
        offsets = fit.fit.templates.index.to_frame(index=False).groupby("event_id")["offset"]
        self.assertEqual(offsets.min().to_dict(), {"NOREWmag": 0.0, "REWmag": -1.0, "pel": -0.5})
        self.assertEqual(offsets.nunique().to_dict(), {"NOREWmag": 10, "REWmag": 30, "pel": 20})

    def test_a_basis_per_event_type(self):
        from behapy.templates import break_basis, bspline_basis, two_level_fit

        events = EVENTS.run(self.pre)
        data = self.pre.dff("sig")
        windows = {"REWmag": (-1.0, 2.0), "pel": (-0.5, 1.5), "NOREWmag": (0.0, 1.0)}
        recipe = RECIPES["templates_bases"]
        # the breaks in seconds, put in samples at the rate of the signal
        bases = {
            "REWmag": break_basis(np.arange(-10, 20), 12, np.array((0.0, 1.0)) * FS),
            "pel": bspline_basis(np.arange(-5, 15), 6),
        }
        for name, array in recipe.basis_array(FS).items():
            np.testing.assert_array_equal(array, bases[name])
        self.assertEqual(recipe.basis_of("NOREWmag"), None)
        self.assertEqual(recipe.basis_of("pel"), ("bspline", 6))
        fit = recipe.run(self.pre)
        expected = two_level_fit(
            data, events, windows, fs=FS, pooling="all", min_events=1,
            basis={**bases, "NOREWmag": None},
        )
        for name, table in recipe.tables(fit).items():
            pd.testing.assert_frame_equal(table, recipe.tables(expected)[name], check_exact=True)
        offsets = fit.fit.templates.index.to_frame(index=False).groupby("event_id")["offset"]
        self.assertEqual(offsets.nunique().to_dict(), {"NOREWmag": 10, "REWmag": 30, "pel": 20})
        # one window for every type, a basis for one of them, with Shrink
        recipe = RECIPES["shrink_bases"]
        fit = recipe.run(self.pre)
        expected = two_level_fit(
            data, events, (-1.0, 2.0), fs=FS, event_types=["REWmag", "pel"],
            pooling=Shrink(penalty=[30.0, float("inf")], block_s=60.0),
            basis={"REWmag": break_basis(np.arange(-10, 20), 10, first=2.0)},
        )
        for name, table in recipe.tables(fit).items():
            pd.testing.assert_frame_equal(table, recipe.tables(expected)[name], check_exact=True)
        # the same basis for every type, as a pair and in a dict
        one = TemplateRecipe("sig", windows, basis=("break", 12, {"breaks": (0.0, 1.0)}),
                             events=EVENTS)
        arrays = one.basis_array(FS)
        self.assertEqual(set(arrays), set(windows))
        np.testing.assert_array_equal(arrays["REWmag"], bases["REWmag"])
        self.assertIn("break_basis(np.arange(*np.round(np.array(window) * fs).astype(int)), 12, "
                      "breaks=np.array((0.0, 1.0)) * fs)", one.to_script(self.pre))

    def test_the_bases_of_a_recipe(self):
        from behapy.templates import bspline_basis

        # made canonical: keywords at their defaults left out, the breaks
        # as a tuple of seconds, None left out of a dict
        self.assertEqual(basis_spec(None), None)
        self.assertEqual(basis_spec(["bspline", 8.0, {"degree": 3}]), ("bspline", 8))
        self.assertEqual(basis_spec(("break", 32, {"breaks": [0]})), ("break", 32))
        self.assertEqual(basis_spec(("break", 32, {"breaks": 120, "ratio": 2})),
                         ("break", 32, {"breaks": (120.0,), "ratio": 2.0}))
        recipe = TemplateRecipe("sig", (-1.0, 2.0), basis={"a": ("break", 16, {}), "b": None})
        self.assertEqual(recipe.basis, {"a": ("break", 16)})
        self.assertEqual(TemplateRecipe("sig", (-1.0, 2.0), basis={"b": None}).basis, None)
        self.assertEqual(recipe_from_dict(recipe_to_dict(recipe)), recipe)
        for bad in (("splines", 4), ("break", 0), ("bspline", 2.5), "bspline", ("break",),
                    ("break", 8, {"knots": 3}), ("bspline", 8, {"degree": 2.5}), ("break", 8, [1.0])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TemplateRecipe("sig", (-1.0, 2.0), basis=bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TemplateRecipe("sig", (-1.0, 2.0), basis={"a": bad})
        with self.assertRaisesRegex(ValueError, r"types without a window: \['b'\]"):
            TemplateRecipe("sig", {"a": (-1.0, 2.0)}, basis={"b": ("bspline", 4)})
        # what a basis gives a window: the array, the number of values and
        # where its functions are largest
        offsets = np.arange(-10, 20)
        np.testing.assert_array_equal(basis_matrix(("bspline", 6), (-1.0, 2.0), FS),
                                      bspline_basis(offsets, 6))
        self.assertIsNone(basis_matrix(None, (-1.0, 2.0), FS))
        self.assertEqual(basis_size(None, (-1.0, 2.0), FS), 30)
        self.assertEqual(basis_size(("break", 12), (-1.0, 2.0), FS), 12)
        self.assertIsNone(basis_peaks(None, (-1.0, 2.0), FS))
        peaks = basis_peaks(("break", 12, {"breaks": (0.0, 1.0)}), (-1.0, 2.0), FS)
        self.assertEqual(len(peaks), 12)
        self.assertEqual((peaks[0], peaks[-1]), (-1.0, 1.9))
        # dense just after the breaks
        self.assertGreater(np.sum((peaks >= 0.0) & (peaks < 0.5)), np.sum((peaks >= -1.0) & (peaks < -0.5)))
        # the guidance: free values for a short window, break_basis on a
        # long one, with a break at the end of events of a fixed duration
        fs = 15.9
        self.assertIsNone(default_basis((-1.0, 2.0), fs))
        self.assertIsNone(default_basis((0.0, FREE_OFFSETS / fs), fs))
        self.assertEqual(default_basis((-4.0, 132.0), fs), ("break", BASIS_FUNCTIONS))
        self.assertEqual(default_basis((-4.0, 132.0), fs, 120.0),
                         ("break", BASIS_FUNCTIONS, {"breaks": (0.0, 120.0)}))
        self.assertEqual(default_basis((-4.0, 132.0), fs, 140.0), ("break", BASIS_FUNCTIONS))
        # an end close to the onset, where the knots are dense already
        self.assertEqual(default_basis((-4.0, 132.0), fs, 0.5), ("break", BASIS_FUNCTIONS))
        self.assertEqual(default_basis((-4.0, 132.0), fs, 16 / fs),
                         ("break", BASIS_FUNCTIONS, {"breaks": (0.0, 16 / fs)}))
        # the duration of the types whose events all last as long
        events = _simulated_events()
        ids = events.index.get_level_values("event_id")
        events = events.assign(duration=np.where(ids == "press", 0.5, 0.0))
        self.assertEqual(fixed_durations(events, 10.0), {"press": 0.5, "reward": None})
        varied = events.assign(duration=np.where(ids == "press", np.linspace(0.5, 0.6, len(ids)), 0.0))
        self.assertEqual(fixed_durations(varied, 10.0)["press"], None)
        self.assertAlmostEqual(fixed_durations(varied, 1.0)["press"], 0.55, delta=0.06)
        self.assertEqual(fixed_durations(events.iloc[:0], 10.0), {})

    def test_the_scripts_give_the_tables_to_the_last_bit(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            scripts = []
            for name, recipe in RECIPES.items():
                script = folder / f"{name}.py"
                script.write_text(recipe.to_script(self.pre, folder / name), encoding="utf-8")
                scripts.append(str(script))
            # one fresh interpreter runs every script, as a file
            code = "import runpy, sys\nfor fn in sys.argv[1:]:\n    runpy.run_path(fn, run_name='__main__')\n"
            out = subprocess.run(
                [sys.executable, "-c", code, *scripts], capture_output=True, text=True,
                env={**os.environ, "PYTHONPATH": str(SRC.parent)},
            )
            self.assertEqual(out.returncode, 0, out.stderr[-3000:])
            for name, recipe in RECIPES.items():
                tables = recipe.tables(recipe.run(self.pre))
                self.assertEqual(
                    sorted(fn.name for fn in (folder / name).iterdir()),
                    sorted(f"{t}.parquet" for t in tables),
                )
                for table, frame in tables.items():
                    with self.subTest(recipe=name, table=table):
                        self.assertGreater(len(frame), 0)
                        got = pd.read_parquet(folder / name / f"{table}.parquet")
                        pd.testing.assert_frame_equal(got, frame, check_exact=True)

    def test_traces_cut_wider_and_cropped_are_those_of_the_recipe(self):
        # a quarter of the window each side, at least 2 s, and the onset
        self.assertEqual(widened((-1.0, 2.0)), (-3.0, 4.0))
        self.assertEqual(widened((-4.0, 132.0)), (-38.0, 166.0))
        self.assertEqual(widened((10.0, 20.0)), (0.0, 22.5))
        self.assertEqual(widened((-1.0, 2.0), (0.5, 0.0)), (-2.5, 3.5))
        for bad in (((2.0, 1.0), MARGIN), ((-1.0, 2.0), (-0.1, 2.0))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                widened(*bad)
        # every recipe of traces: the wide cut, cropped, is the run to the
        # last bit, with baselines, windows per type and stretches left out
        for name, recipe in RECIPES.items():
            if not isinstance(recipe, ErtRecipe):
                continue
            with self.subTest(recipe=name):
                wide = recipe.wide()
                self.assertEqual(wide.method, recipe.method)
                self.assertEqual(wide.baseline_window, recipe.baseline_window)
                if isinstance(recipe.window, dict):
                    self.assertEqual(wide.window, {k: widened(w) for k, w in recipe.window.items()})
                else:
                    self.assertEqual(wide.window, widened(recipe.window))
                traces = wide.run(self.pre)
                narrow = recipe.run(self.pre)
                self.assertGreater(len(traces), len(narrow))
                pd.testing.assert_frame_equal(recipe.crop(traces), narrow, check_exact=True)
        # a window that does not hold the onset, widened to hold it
        recipe = ErtRecipe("sig", {"pel": (0.5, 1.5)}, events=EVENTS)
        traces = recipe.wide((0.0, 0.0)).run(self.pre)
        self.assertEqual(recipe.wide((0.0, 0.0)).window, {"pel": (0.0, 1.5)})
        pd.testing.assert_frame_equal(recipe.crop(traces), recipe.run(self.pre), check_exact=True)
        # traces without their sample at the onset cannot be cropped
        with self.assertRaisesRegex(ValueError, "offset 0"):
            recipe.crop(recipe.run(self.pre))
        self.assertEqual(len(recipe.crop(traces.iloc[:0])), 0)

    def test_the_event_types_that_the_traces_cut(self):
        from behapy.events import extract_erts

        events = EVENTS.run(self.pre)
        data = self.pre.dff("sig")
        ids = events.index.get_level_values("event_id")
        self.assertGreater(len(set(ids) - {"REWmag", "pel"}), 0)
        # the events of the other types are left out before the cut, and
        # one window serves the types named, without a warning
        recipe = RECIPES["erts_some_types"]
        self.assertEqual(recipe.event_types, ("pel", "REWmag"))
        self.assertEqual(recipe.window, (-1.0, 2.0))
        with self.assertNoLogs("behapy.events", level="WARNING"):
            erts = recipe.run(self.pre, progress=lambda *a: None)
        pd.testing.assert_frame_equal(
            erts,
            extract_erts(data, events.loc[ids.isin(["REWmag", "pel"])], (-1.0, 2.0), fs=FS,
                         progress=lambda *a: None),
            check_exact=True,
        )
        self.assertEqual(set(erts.index.get_level_values("event_id")), {"REWmag", "pel"})
        # the same traces as those types of a run of every type
        every = RECIPES["erts"].run(self.pre, progress=lambda *a: None)
        kept = every.index.get_level_values("event_id").isin(["REWmag", "pel"])
        pd.testing.assert_frame_equal(erts, every.loc[kept], check_exact=True)
        # a window per type: the windows and baselines of the types not
        # named are dropped, and none is missed
        recipe = ErtRecipe(
            "sig", {"REWmag": (-1.0, 2.0), "pel": (-0.5, 1.5)}, method="baseline",
            baseline_window={"REWmag": (-1.0, 0.0), "pel": (-0.5, 0.0)}, event_types="pel",
            events=EVENTS,
        )
        self.assertEqual(recipe, RECIPES["erts_some_types_per_type"])
        self.assertEqual(recipe.window, {"pel": (-0.5, 1.5)})
        self.assertEqual(recipe.baseline_window, {"pel": (-0.5, 0.0)})
        with self.assertNoLogs("behapy.events", level="WARNING"):
            erts = recipe.run(self.pre, progress=lambda *a: None)
        self.assertEqual(set(erts.index.get_level_values("event_id")), {"pel"})
        # without event_types, the types without a window are left out
        # with a warning, as extract_erts does
        with self.assertLogs("behapy.events", level="WARNING") as logs:
            RECIPES["erts_per_type"].run(self.pre, progress=lambda *a: None)
        self.assertTrue(any("Missing window for event NOREWmag" in m for m in logs.output))
        # the script cuts the same types
        script = RECIPES["erts_some_types"].to_script(self.pre)
        self.assertIn(
            "events = events.loc[\n"
            "    events.index.get_level_values(\"event_id\").isin(('pel', 'REWmag'))\n]",
            script,
        )
        self.assertIn("# the event types that the traces are cut around", script)
        self.assertNotIn("the traces are cut around", RECIPES["erts"].to_script(self.pre))
        namespace = {}
        exec(compile(script, "<script>", "exec"), namespace)
        pd.testing.assert_frame_equal(
            namespace["erts"], RECIPES["erts_some_types"].run(self.pre), check_exact=True
        )
        # the types once each, in their order; a type without a window or
        # a baseline, or a name that is not one, is refused
        self.assertEqual(ErtRecipe("sig", (-1, 2), event_types=["b", "a", "b"]).event_types, ("b", "a"))
        self.assertEqual(ErtRecipe("sig", (-1, 2), event_types=()).event_types, ())
        with self.assertRaisesRegex(ValueError, "without a window: \\['a'\\]"):
            ErtRecipe("sig", {"b": (-1, 2)}, event_types=["a", "b"])
        with self.assertRaisesRegex(ValueError, "without a baseline"):
            ErtRecipe("sig", (-1, 2), method="z", baseline_window={"b": (-1, 0)}, event_types=["a"])
        # a baseline kept without a method is not needed
        self.assertEqual(
            ErtRecipe("sig", (-1, 2), baseline_window={"b": (-1, 0)}, event_types=["a"]).baseline_window,
            {},
        )
        with self.assertRaises(TypeError):
            ErtRecipe("sig", (-1, 2), event_types=[1])
        # wide and crop keep the types
        wide = RECIPES["erts_some_types"].wide()
        self.assertEqual(wide.event_types, ("pel", "REWmag"))
        pd.testing.assert_frame_equal(
            RECIPES["erts_some_types"].crop(wide.run(self.pre)), RECIPES["erts_some_types"].run(self.pre),
            check_exact=True,
        )

    def test_a_script_without_output_writes_nothing(self):
        recipe = RECIPES["erts"]
        script = recipe.to_script(self.pre)
        self.assertNotIn("OUTPUT", script)
        before = _files(self.root)
        namespace = {}
        exec(compile(script, "<script>", "exec"), namespace)
        self.assertEqual(_files(self.root), before)
        pd.testing.assert_frame_equal(namespace["erts"], recipe.run(self.pre), check_exact=True)

    def test_a_derivative_with_filters_is_refused(self):
        part = self.pre.dataset.derivative("d", subject="s1")
        with self.assertRaisesRegex(ValueError, "whole derivative"):
            RECIPES["erts"].to_script(part)
        # it runs on what it is given
        self.assertEqual(
            set(RECIPES["erts"].run(part).index.get_level_values("subject")), {"s1"}
        )

    def test_progress(self):
        calls = []
        RECIPES["erts"].run(self.pre, progress=lambda *a: calls.append(a))
        self.assertEqual(calls, [(1, 2, astuple(REC)), (2, 2, astuple(REC2))])
        calls.clear()
        RECIPES["group_bspline"].run(self.pre, progress=lambda *a: calls.append(a))
        self.assertEqual([c[:2] for c in calls], [(1, 2), (2, 2), (1, 2), (2, 2)])

    def test_a_recipe_as_json_and_back(self):
        for name, recipe in RECIPES.items():
            with self.subTest(recipe=name):
                text = json.dumps(recipe_to_dict(recipe), allow_nan=False)
                back = recipe_from_dict(json.loads(text))
                self.assertEqual(back, recipe)
                self.assertEqual(back.to_script(self.pre), recipe.to_script(self.pre))
        self.assertEqual(
            recipe_to_dict(ErtRecipe("sig", (-1, 2))),
            {
                "type": "ErtRecipe",
                "args": {
                    "signal": "sig", "window": [-1.0, 2.0], "method": None,
                    "baseline_window": None, "event_types": None, "quantity": "dff",
                    "mixed_methods": "raise",
                    "events": {
                        "type": "EventsRecipe",
                        "args": {
                            "steps": [], "exclude_types": [], "exclude_levels": [],
                            "exclude_recordings": [], "exclude_stretches": [], "time_range": None,
                        },
                    },
                },
            },
        )
        # a list and a tuple stay apart, as do a dict and the forms
        for recipe in (
            TemplateRecipe("sig", (-1, 2), pooling=Shrink(
                levels=[("subject",), ("task",)], penalty=[30.0, float("-inf")]
            )),
            TemplateRecipe("sig", (-1, 2), pooling=Group(("subject", "task"))),
            ErtRecipe("sig", {"type": (-1, 2), "args": (0, 1)}, events=EventsRecipe([
                Relabel("label", {"list": {"a": "b"}, "dict": {"c": "d"}}),
                Relabel("label", {"float": {"a": "b"}}),
                Relabel("label", {"dict": {"type": "x", "args": "y"}}),
            ])),
        ):
            with self.subTest(recipe=recipe):
                text = json.dumps(recipe_to_dict(recipe), allow_nan=False)
                self.assertEqual(recipe_from_dict(json.loads(text)), recipe)
        # what is not a recipe of this version
        for data in (
            {"type": "Unknown", "args": {}},
            {"type": "ErtRecipe", "args": {"signal": "sig"}},
            {"type": "ErtRecipe", "args": {"signal": "sig", "window": [-1, 2], "colour": 1}},
            {"type": "ErtRecipe", "args": {"signal": "sig", "window": [-1, 2], "method": "mean"}},
            {"type": "ErtRecipe", "args": {"signal": "sig", "window": "x"}},
            {"type": "ErtRecipe", "args": [1]},
            {"type": "SelectTypes", "args": {"types": ["a"]}},
            {"steps": []},
            [1, 2],
            None,
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                recipe_from_dict(data)
        # a recipe saved before types could be left out
        self.assertEqual(
            recipe_from_dict({"type": "EventsRecipe", "args": {"steps": []}}), EventsRecipe()
        )
        # a recipe of the traces saved before they named their types cuts
        # every type
        old = recipe_to_dict(RECIPES["erts_per_type"])
        del old["args"]["event_types"]
        self.assertEqual(recipe_from_dict(old), RECIPES["erts_per_type"])
        self.assertIsNone(recipe_from_dict(old).event_types)
        with self.assertRaises(TypeError):
            recipe_to_dict(SelectTypes(["a"]))

    def test_a_recipe_saved_as_an_analysis(self):
        dataset = self.pre.dataset
        saved = {}
        for name in ("events", "erts_per_type", "erts_some_types_per_type", "group_bspline"):
            recipe = RECIPES[name]
            result = recipe.run(self.pre)
            folder = recipe.save_analysis(self.pre, result, f"saved_{name}")
            self.addCleanup(__import__("shutil").rmtree, folder, True)
            saved[name] = recipe.tables(result)
            analysis = dataset.load_analysis(f"saved_{name}")
            self.assertEqual(analysis.source, "d")
            self.assertEqual(recipe_from_dict(analysis.recipe), recipe)
            self.assertEqual(analysis.script, recipe.to_script(self.pre, analysis=f"saved_{name}"))
            self.assertEqual(sorted(analysis.tables), sorted(saved[name]))
            for table, frame in saved[name].items():
                pd.testing.assert_frame_equal(analysis.tables[table], frame, check_exact=True)
            self.assertEqual(dataset.analysis_is_stale(f"saved_{name}"), [])
            with self.assertRaises(FileExistsError):
                recipe.save_analysis(self.pre, result, f"saved_{name}")
        with self.assertRaisesRegex(ValueError, "whole derivative"):
            RECIPES["erts"].save_analysis(
                dataset.derivative("d", subject="s1"), None, "saved_part"
            )
        self.assertNotIn("saved_part", dataset.analyses())
        with self.assertRaisesRegex(ValueError, "output or analysis"):
            RECIPES["erts"].to_script(self.pre, "out", analysis="x")
        # the scripts run in the project moved elsewhere, and write the
        # tables again beside themselves
        with tempfile.TemporaryDirectory() as folder:
            moved = Path(folder) / "moved"
            __import__("shutil").copytree(self.root, moved)
            scripts = []
            for name in saved:
                for fn in (moved / "derivatives" / f"saved_{name}").glob("*.parquet"):
                    fn.unlink()
                scripts.append(str(moved / "derivatives" / f"saved_{name}" / "script.py"))
            code = (
                "import runpy, sys\n"
                "for fn in sys.argv[1:]:\n"
                "    runpy.run_path(fn, run_name='__main__')\n"
            )
            out = subprocess.run(
                [sys.executable, "-c", code, *scripts], capture_output=True, text=True,
                env={**os.environ, "PYTHONPATH": str(SRC.parent)}, cwd=folder,
            )
            self.assertEqual(out.returncode, 0, out.stderr[-3000:])
            for name, tables in saved.items():
                for table, frame in tables.items():
                    with self.subTest(recipe=name, table=table):
                        got = pd.read_parquet(
                            moved / "derivatives" / f"saved_{name}" / f"{table}.parquet"
                        )
                        pd.testing.assert_frame_equal(got, frame, check_exact=True)

    def test_types_combined(self):
        recipe = RECIPES["events_combined"]
        events = recipe.run(self.pre)
        before = EventsRecipe(STEPS[:2]).run(self.pre)
        expected = combine_events(before, ["REWmag", "NOREWmag"], "anymag")
        expected = combine_events(expected, ["pel"], "reward", keep=False)
        pd.testing.assert_frame_equal(events, expected, check_exact=True)
        ids = events.index.get_level_values("event_id")
        self.assertNotIn("pel", set(ids))
        self.assertEqual((ids == "anymag").sum(), ((ids == "REWmag") | (ids == "NOREWmag")).sum())
        self.assertEqual(CombineTypes("pel", "rew"), CombineTypes(["pel"], "rew", keep=1))
        script = recipe.to_script(self.pre)
        self.assertIn("from behapy.events import combine_events, find_events", script)
        self.assertIn("combine_events(", script)

    def test_events_picked_kept_and_ended(self):
        from behapy.events import event_ends, keep_events, leave_out_events

        events = self.pre.events
        picks = _picks()
        expected = leave_out_events(events, picks)
        # two magazine entries of REC share the onset 9.18 s: both go
        self.assertEqual(len(expected), len(events) - 4)
        expected = EventsRecipe(STEPS[:2]).apply(expected)
        expected = keep_events(expected, "pel", 'after("REWmag") <= 1.5', name="pel_fast", others="pel_slow")
        expected = keep_events(
            expected, ["ipsilp", "contralp"], 'onset < 150 and number <= 10 and label in ("RDMS",)'
        )
        expected = keep_events(
            expected, "NOREWmag", 'during("pel_slow") or before("pel_slow") > 20', name="far", keep=True
        )
        expected = event_ends(expected, "pel_slow", "pel_slow_end")
        got = KEPT.run(self.pre)
        pd.testing.assert_frame_equal(got, expected, check_exact=True)
        counts = got.index.get_level_values("event_id").value_counts()
        for name in ("pel_fast", "pel_slow", "far", "pel_slow_end"):
            self.assertGreater(counts.get(name, 0), 0, name)
        self.assertNotIn("pel", counts)
        self.assertEqual(counts["pel_slow"], counts["pel_slow_end"])
        presses = got.loc[got.index.get_level_values("event_id").isin(["ipsilp", "contralp"])]
        self.assertEqual(set(presses.index.get_level_values("label")), {"RDMS"})
        script = KEPT.to_script(self.pre)
        self.assertIn(
            "from behapy.events import event_ends, find_events, keep_events, leave_out_events", script
        )
        self.assertIn("picks_1 = [", script)
        self.assertIn("events = leave_out_events(events, picks_1)", script)
        # a pick that matches no event makes the step fail and say so
        moved = LeaveOutEvents([(astuple(REC), "mag", 1.234, "")])
        with self.assertRaisesRegex(ValueError, "not in the events"):
            EventsRecipe([moved]).run(self.pre)
        self.assertEqual(moved.picks, ((astuple(REC), "mag", (1.234,), ""),))
        self.assertEqual(LeaveOutEvents(picks).n_events, 3)
        self.assertEqual(LeaveOutEvents([(REC, "mag", [2.0, 1.0])]).picks[0][:3], (astuple(REC), "mag", (1.0, 2.0)))

    def test_recordings_and_stretches_left_out(self):
        recipe = CUT
        self.assertEqual(recipe.exclude_recordings, (astuple(REC2),))
        self.assertEqual(recipe.exclude_stretches[0], (None, 200.0, 210.0, ""))
        kept = recipe.kept(self.pre)
        self.assertEqual(set(kept.recordings.index.get_level_values("subject")), {"s1"})
        self.assertEqual(
            EventsRecipe(exclude_recordings=[astuple(REC2)]).kept(self.pre).recordings.index.tolist(),
            self.pre.without(subject="s2").recordings.index.tolist(),
        )
        events = recipe.run(self.pre)
        seconds = events.index.get_level_values("onset").total_seconds()
        self.assertTrue(((seconds >= 10) & (seconds < 280)).all())
        self.assertFalse(((seconds >= 100) & (seconds < 150)).any())
        self.assertFalse(((seconds >= 200) & (seconds < 210)).any())
        erts = RECIPES["erts_cut"].run(self.pre)
        self.assertEqual(set(erts.index.get_level_values("subject")), {"s1"})
        times = erts.index.get_level_values("time").total_seconds()
        values = erts.iloc[:, 0].to_numpy()
        self.assertTrue(np.isnan(values[(times >= 100) & (times < 150)]).all())
        self.assertTrue(np.isfinite(values[(times >= 60) & (times < 90)]).all())
        script = RECIPES["erts_cut"].to_script(self.pre)
        self.assertIn("pre = pre.without(('s2', 'a', 't', '1', 'LDMS'))", script)
        self.assertIn("data = leave_out_stretches(data, STRETCHES, keep=(10.0, 280.0))", script)
        self.assertIn("events = leave_out_stretches(events, STRETCHES, keep=(10.0, 280.0))", script)
        fit = RECIPES["templates_cut"].run(self.pre)
        self.assertGreater(len(fit.fit.templates), 0)
        for bad in (
            dict(exclude_recordings=[("s1", "a")]),
            dict(exclude_recordings=["s1"]),
            dict(exclude_stretches=[(REC, 10.0)]),
            dict(time_range=5.0),
        ):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                EventsRecipe(**bad)
        for bad in (dict(exclude_stretches=[(REC, 10.0, 5.0)]), dict(time_range=(5.0, 1.0))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                EventsRecipe(**bad)
        self.assertIsNone(EventsRecipe(time_range=(None, None)).time_range)

    def test_the_values_are_checked_and_kept_as_given(self):
        self.assertEqual(
            FindEvents(["mag"], "pel", reject=["x"], tolerance=np.float64(2), concatenate_as="m"),
            FindEvents("mag", ("pel",), reject=("x",), tolerance=2.0, concatenate_as="m"),
        )
        recipe = ErtRecipe("sig", [np.int64(-1), 2.0], events=EventsRecipe([STEPS[3]]))
        self.assertEqual(recipe.window, (-1.0, 2.0))
        self.assertIsInstance(recipe.window[0], float)
        self.assertEqual(recipe.events.steps, (STEPS[3],))
        for make in (
            lambda: FindEvents("mag", "pel"),
            lambda: FindEvents(["mag", "x"], "pel", concatenate_as="m", add_inverse_as="n"),
            lambda: FindEvents("mag", "pel", bins=3, labels=["a", "b"]),
            lambda: FindEvents("mag", "pel", bins=0, labels=[]),
            lambda: FindEvents("mag", "pel", bins=[0.0, 1.0, 2.0]),
            lambda: FindEvents("mag", "pel", concatenate_as="m", direction="up"),
            lambda: Relabel("site", {}),
            lambda: CombineTypes([], "rew"),
            lambda: CombineTypes(["pel"], ""),
            lambda: CombineTypes(["pel", "suc"], "pel"),
            lambda: KeepEvents([], "onset > 1"),
            lambda: KeepEvents("pel", "onset >"),
            lambda: KeepEvents("pel", "os.system(1)"),
            lambda: KeepEvents("pel", "onset > 1", keep=True),
            lambda: KeepEvents("pel", "onset > 1", name="pel", keep=True),
            lambda: KeepEvents("pel", "onset > 1", name=""),
            lambda: EventEnds("CS", "CS"),
            lambda: EventEnds([], "end"),
            lambda: LeaveOutEvents([(astuple(REC), "pel", ())]),
            lambda: ErtRecipe("sig", (-1, 2), quantity="raw"),
            lambda: ErtRecipe("sig", (-1, 2), method="mean"),
            lambda: ErtRecipe("sig", (-1, 2), mixed_methods="sometimes"),
            lambda: TemplateRecipe("sig", (-1, 2), pooling="group"),
            lambda: TemplateRecipe("sig", (-1, 2), basis=("splines", 4)),
        ):
            with self.assertRaises(ValueError):
                make()
        for make in (
            lambda: ErtRecipe("sig", (-1, "2")),
            lambda: ErtRecipe("sig", -1),
            lambda: EventsRecipe([find_events]),
            lambda: SelectTypes([1, 2]),
            lambda: KeepEvents("pel", 1),
            lambda: LeaveOutEvents([("s1", "pel", 1.0)]),
            lambda: LeaveOutEvents([(astuple(REC), 1, 1.0)]),
        ):
            with self.assertRaises(TypeError):
                make()


# ----------------------------------------------------------------------
# What a preview draws


class EventStepsTests(unittest.TestCase):
    """What the Events tab shows of a recipe, step by step."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp()
        dataset = _project(cls.root, (REC, REC2))
        logging.disable(logging.WARNING)
        try:
            preprocess_recordings(dataset, name="d")
        finally:
            logging.disable(logging.NOTSET)
        cls.pre = dataset.derivative("d")

    @classmethod
    def tearDownClass(cls):
        __import__("shutil").rmtree(cls.root, True)

    def test_the_trail_of_a_recipe(self):
        from behapy.workbench.event_steps import step_changes, step_trail

        trail = step_trail(KEPT, self.pre.events)
        self.assertIsNone(trail.failed)
        self.assertEqual(len(trail.frames), len(KEPT.steps) + 1)
        for k in range(len(trail.frames)):
            with self.subTest(after=k):
                expected = replace(KEPT, steps=KEPT.steps[:k]).apply(self.pre.events)
                pd.testing.assert_frame_equal(trail.after(k), expected)
        pd.testing.assert_frame_equal(trail.last, KEPT.run(self.pre))
        self.assertEqual(step_changes(trail, 1), {"mag": -3, "pel": -1})
        changes = step_changes(trail, 4)
        self.assertEqual(set(changes), {"pel", "pel_fast", "pel_slow"})
        self.assertEqual(changes["pel"], -(changes["pel_fast"] + changes["pel_slow"]))
        # a changed step makes the frames before it again from those it had
        edited = replace(KEPT, steps=(*KEPT.steps[:-1], EventEnds("pel_slow", "slow_end")))
        again = step_trail(edited, self.pre.events, start=trail)
        for k in range(len(KEPT.steps)):
            self.assertIs(again.frames[k], trail.frames[k])
        self.assertIsNot(again.frames[-1], trail.frames[-1])
        self.assertIn("slow_end", set(again.last.index.get_level_values("event_id")))
        # the steps left out change the start
        other = step_trail(replace(KEPT, exclude_types=["rlp"]), self.pre.events, start=trail)
        self.assertIsNot(other.frames[0], trail.frames[0])
        # a step that fails stops the trail and says why
        bad = EventsRecipe([*STEPS[:2], KeepEvents("pel", 'after("nothing") < 1 and speed > 2'), STEPS[3]])
        failed = step_trail(bad, self.pre.events)
        self.assertEqual(failed.failed, 3)
        self.assertEqual(len(failed.frames), 3)
        self.assertIsNone(failed.last)
        self.assertIn("speed", failed.error)

    def test_where_each_type_comes_from(self):
        from behapy.workbench.event_steps import Origin, step_trail, type_origins

        trail = step_trail(KEPT, self.pre.events)
        origins = type_origins(trail, KEPT.steps)
        self.assertEqual(
            origins,
            {
                "llp": Origin(0, None, "file"), "mag": Origin(0, None, "file"),
                "pel": Origin(0, None, "file"), "rlp": Origin(0, None, "file"),
                "ipsilp": Origin(2, "rlp", "renamed"), "contralp": Origin(2, "llp", "renamed"),
                "NOREWmag": Origin(3, "mag", "others"), "REWmag": Origin(3, "mag", "found"),
                "pel_fast": Origin(4, "pel", "kept"), "pel_slow": Origin(4, "pel", "others"),
                "far": Origin(6, "NOREWmag", "kept"), "pel_slow_end": Origin(7, "pel_slow", "ends"),
            },
        )
        trail = step_trail(EVENTS, self.pre.events)
        origins = type_origins(trail, EVENTS.steps)
        self.assertEqual(origins["chain_ipsilp"], Origin(3, "ipsilp", "found"))
        self.assertEqual(origins["first_ipsilp"], Origin(3, "ipsilp", "others"))

    def test_where_the_events_go(self):
        from behapy.workbench.event_steps import (
            accounting, methods_text, rejected_intervals, step_trail, type_origins,
        )

        rejected = rejected_intervals(self.pre)
        self.assertEqual(set(rejected), {astuple(REC), astuple(REC2)})
        for spans in rejected.values():
            np.testing.assert_array_equal(spans, [[50.0, 53.0]])
        trail = step_trail(CUT, self.pre.events)
        table = accounting(
            self.pre, CUT, trail, type_origins(trail, CUT.steps), rejected=rejected,
            traced=None, fitted={"REWmag", "pel"},
        )
        events = self.pre.events
        ids = events.index.get_level_values("event_id")
        subjects = events.index.get_level_values("subject")
        seconds = events.index.get_level_values("onset").total_seconds()
        for name in TYPES:
            with self.subTest(type=name):
                row = table.loc[name]
                self.assertEqual(row["events files"], (ids == name).sum())
                self.assertEqual(row["recordings left out"], -((ids == name) & (subjects == "s2")).sum())
                cut = (
                    (ids == name) & (subjects == "s1")
                    & ((seconds < 10) | (seconds >= 280) | ((seconds >= 100) & (seconds < 150))
                       | ((seconds >= 200) & (seconds < 210)))
                )
                self.assertEqual(row["time left out"], -cut.sum())
        last = CUT.run(self.pre)
        last_ids = last.index.get_level_values("event_id")
        on = last.index.get_level_values("onset").total_seconds()
        for name in ("REWmag", "NOREWmag", "pel", "first_ipsilp", "chain_ipsilp"):
            with self.subTest(type=name):
                row = table.loc[name]
                self.assertEqual(row["after the steps"], (last_ids == name).sum())
                hit = ((last_ids == name) & (on >= 50) & (on < 53)).sum()
                self.assertEqual(row["onset in rejected data"], hit)
                self.assertEqual(row["in the ERTs"], (last_ids == name).sum() - hit)
                if name in ("REWmag", "pel"):
                    self.assertEqual(row["in the templates"], row["in the ERTs"])
                else:
                    self.assertTrue(np.isnan(row["in the templates"]))
        self.assertEqual(table.loc["rlp", "after the steps"], 0)
        text = methods_text(self.pre, CUT, trail, table)
        self.assertTrue(text.startswith("Events were taken from 1 of 2 recordings (2 subjects, 2 labels); "
                                        "subject s2 label LDMS was left out."), text)
        self.assertIn("Only 0.2 min to 4.7 min of each recording was analysed.", text)
        self.assertIn("2 stretches of time, 1.0 min in all (asleep), were left out", text)
        trail = step_trail(KEPT, self.pre.events)
        table = accounting(self.pre, KEPT, trail, type_origins(trail, KEPT.steps))
        self.assertEqual(table.loc["mag", "picked out"], -3)
        self.assertEqual(table.loc["pel", "picked out"], -1)
        self.assertTrue(table["onset in rejected data"].isna().all())
        text = methods_text(self.pre, KEPT, trail, table)
        self.assertIn("4 events were left out by hand (beam broken by the tail).", text)
        self.assertIn("The pel events where after(\"REWmag\") <= 1.5 were named pel_fast", text)
        self.assertIn("The end of each pel_slow was marked as pel_slow_end", text)
        self.assertIn("when it was the first mag after a pel", text)

    def test_the_preview_of_a_find_step(self):
        from behapy.workbench.event_steps import find_preview

        before = STEPS[0].apply(self.pre.events)
        step = STEPS[1]
        after = step.apply(before)
        preview = find_preview(before, after, step)
        sources, pairs = preview["sources"], preview["pairs"]
        ids = before.index.get_level_values("event_id")
        self.assertEqual(len(sources), (ids == "pel").sum())
        found = after.loc[after.index.get_level_values("event_id") == "REWmag"]
        self.assertEqual(len(pairs), len(found))
        self.assertEqual(int(sources["matched"].sum()), len(pairs))
        self.assertEqual(sorted(pairs["reference_onset"]), sorted(found.index.get_level_values("onset").total_seconds()))
        matched = sources.loc[sources["matched"]].sort_values("onset")
        np.testing.assert_allclose(
            matched["delay"].to_numpy(),
            (pairs.sort_values("source_onset")["reference_onset"] - pairs.sort_values("source_onset")["source_onset"]).to_numpy(),
        )
        self.assertTrue((sources["delay"].dropna() >= 0).all())
        self.assertEqual(set(preview["share"].index), {astuple(REC), astuple(REC2)})
        self.assertEqual(len(preview["others"]), (after.index.get_level_values("event_id") == "NOREWmag").sum())
        # backward: the delay since the last reference event
        back = FindEvents("pel", "mag", direction="backward", concatenate_as="late_pel")
        preview = find_preview(before, back.apply(before), back)
        self.assertTrue((preview["sources"]["delay"].dropna() >= 0).all())
        self.assertEqual(int(preview["sources"]["matched"].sum()), len(preview["pairs"]))
        self.assertTrue((preview["pairs"]["reference_onset"] <= preview["pairs"]["source_onset"]).all())
        # a failed step: the delays without the matches
        preview = find_preview(before, None, step)
        self.assertFalse(preview["sources"]["matched"].any())
        self.assertEqual(len(preview["pairs"]), 0)

    def test_rows_of_data_around_events(self):
        from behapy.workbench.event_steps import event_rows, in_intervals

        events = pd.DataFrame(
            {"duration": 0.0},
            index=pd.MultiIndex.from_tuples(
                [(*astuple(REC), pd.Timedelta(seconds=t), "x") for t in (1.0, 0.05, 9.9)]
                + [(*astuple(REC2), pd.Timedelta(seconds=1.0), "x")],
                names=[*LEVELS, "onset", "event_id"],
            ),
        )
        data = {astuple(REC): np.arange(100.0)}
        rows = event_rows(data, 10.0, events, (-0.2, 0.3))
        np.testing.assert_array_equal(rows[0], [8, 9, 10, 11, 12, 13])
        np.testing.assert_array_equal(rows[1], [np.nan, np.nan, 0, 1, 2, 3])
        np.testing.assert_array_equal(rows[2], [97, 98, 99, np.nan, np.nan, np.nan])
        self.assertTrue(np.isnan(rows[3]).all())
        spans = {astuple(REC): np.array([[0.9, 1.1], [5.0, 9.9]])}
        np.testing.assert_array_equal(in_intervals(events, spans), [True, False, False, False])
        np.testing.assert_array_equal(in_intervals(events, spans, (-0.1, 0.1)), [True, False, True, False])

    def test_the_raster_skips_the_types_it_is_told_to(self):
        from behapy.workbench.event_steps import _in_events, raster_layers, step_trail, type_origins

        events = self.pre.events
        keys = sorted({tuple(k[:5]) for k in events.index})
        y0 = np.arange(len(keys), dtype=float)
        out = ["llp", "rlp"]
        recipe = EventsRecipe(KEPT.steps[:1], exclude_types=out,
                              exclude_stretches=[(astuple(REC), 100.0, 150.0, "")])
        trail = step_trail(recipe, events)
        origins = type_origins(trail, recipe.steps)
        every = raster_layers(keys, y0, events, trail.last, origins, recipe=trail.base)
        checked = raster_layers(keys, y0, events, trail.last, origins, recipe=trail.base, skip_types=out)

        def grey(layers):
            return len(layers.grey_ticks[0]) + len(layers.grey_spans[0])

        # the same events in colour; in grey, those of the types skipped are
        # gone, those that the stretch and the step took stay; no lane for
        # the types skipped, and the same time axis
        self.assertEqual(checked.ticks.keys(), every.ticks.keys())
        for name in every.ticks:
            np.testing.assert_array_equal(checked.ticks[name][0], every.ticks[name][0])
        ids = events.index.get_level_values("event_id")
        n_out = int(ids.isin(out).sum())
        self.assertEqual(grey(every) - grey(checked), n_out)
        taken = int((~ids.isin(out)).sum()) - len(trail.last)
        self.assertGreater(taken, 0)
        self.assertEqual(grey(checked), taken)
        self.assertEqual(set(every.lanes), set(ids))
        self.assertEqual(set(checked.lanes), set(ids) - set(out))
        self.assertEqual(checked.end, every.end)
        # every type skipped: nothing drawn, the time axis kept
        nothing = raster_layers(keys, y0, events, trail.base.apply(events).iloc[:0], origins,
                                skip_types=sorted(set(ids)))
        self.assertEqual((grey(nothing), nothing.ticks, nothing.lanes), (0, {}, {}))
        self.assertEqual(nothing.end, events.index.get_level_values("onset").max().total_seconds())
        # whether each event is after the steps, as the index says
        index = pd.MultiIndex.from_tuples(keys, names=LEVELS)
        np.testing.assert_array_equal(
            _in_events(events, trail.last, index),
            events.index.droplevel("event_id").isin(trail.last.index.droplevel("event_id")),
        )

    def test_events_picked_after_the_steps_as_those_before(self):
        from behapy.workbench.event_steps import group_picks, map_picks, step_trail, type_origins

        trail = step_trail(KEPT, self.pre.events)
        origins = type_origins(trail, KEPT.steps)
        last = trail.last
        rew = last.xs("REWmag", level="event_id", drop_level=False).iloc[:2]
        picks = [
            (tuple(i[:5]), i[6], i[5].total_seconds()) for i in rew.index
        ] + [(astuple(REC), "pel_fast", 1e6)]
        # before the steps, a REWmag event is the mag event at its onset
        mapped, missing = map_picks(picks, trail.after(0), origins)
        self.assertEqual([p[1] for p in mapped], ["mag", "mag"])
        self.assertEqual([p[2] for p in mapped], [p[2] for p in picks[:2]])
        self.assertEqual(missing, [picks[2]])
        # after the steps, each is itself
        mapped, missing = map_picks(picks[:2], last, origins)
        self.assertEqual(mapped, picks[:2])
        grouped = group_picks([*mapped, mapped[0]], "slept")
        rec = picks[0][0]
        self.assertEqual(grouped[0][:2], (rec, "REWmag"))
        self.assertEqual(grouped[0][3], "slept")
        self.assertEqual(sum(len(g[2]) for g in grouped), 2)
        kept = LeaveOutEvents(grouped).apply(last)
        self.assertEqual(len(kept), len(last) - 2)


class SummariesTests(unittest.TestCase):
    """What the views of event extraction draw, against pandas by hand."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp()
        dataset = _project(cls.root, (REC, REC2))
        logging.disable(logging.WARNING)
        try:
            preprocess_recordings(dataset, name="d")
        finally:
            logging.disable(logging.NOTSET)
        cls.pre = dataset.derivative("d")
        cls.events = EVENTS.run(cls.pre)
        cls.erts = RECIPES["erts_per_type"].run(cls.pre)

    @classmethod
    def tearDownClass(cls):
        __import__("shutil").rmtree(cls.root, True)

    def test_event_counts(self):
        counts = summaries.event_counts(self.events)
        self.assertEqual(counts.index.names, list(RecordingId.LEVELS))
        self.assertEqual(list(counts.columns), sorted(set(self.events.index.get_level_values("event_id"))))
        self.assertEqual(int(counts.to_numpy().sum()), len(self.events))
        rec = astuple(REC2)
        n = (self.events.xs(rec, level=list(RecordingId.LEVELS)).index.get_level_values("event_id") == "pel").sum()
        self.assertEqual(counts.loc[rec, "pel"], n)
        empty = summaries.event_counts(self.events.iloc[:0])
        self.assertEqual((len(empty), len(empty.columns)), (0, 0))

    def test_the_summary_over_units_in_groups(self):
        values = self.erts["dff"]
        summary = summaries.ert_summary(self.erts, FS, unit="subject", by="label")
        self.assertEqual(summary.index.names, ["label", "event_id", "offset_s"])
        self.assertEqual(list(summary.columns), ["mean", "sd", "sem", "n"])
        expected = mean_erts(values, unit="subject", by="label")
        np.testing.assert_array_equal(summary.to_numpy(), expected.to_numpy())
        np.testing.assert_array_equal(
            summary.index.get_level_values("offset_s"),
            expected.index.get_level_values("offset").to_numpy() / FS,
        )
        # each event a unit, by default
        np.testing.assert_array_equal(
            summaries.ert_summary(self.erts, FS)[["mean", "sem", "n"]].to_numpy(),
            mean_erts(values, unit=None)[["mean", "sem", "n"]].to_numpy(),
        )

    def test_the_summary_of_the_traces(self):
        summary = summaries.ert_summary(self.erts, FS)
        self.assertEqual(summary.index.names, ["event_id", "offset_s"])
        values = self.erts["dff"]
        of_pel = values[values.index.get_level_values("event_id") == "pel"]
        at = of_pel[of_pel.index.get_level_values("offset") == -3].to_numpy()
        # a rejected sample is NaN, and is not counted
        self.assertTrue(np.isnan(at).any())
        at = at[~np.isnan(at)]
        row = summary.loc[("pel", -0.3)]
        self.assertEqual(row["n"], len(at))
        self.assertAlmostEqual(row["mean"], at.mean(), places=15)
        self.assertAlmostEqual(row["sem"], at.std(ddof=1) / np.sqrt(len(at)), places=15)
        self.assertEqual(sorted(set(summary.index.get_level_values("event_id"))), ["REWmag", "pel"])
        # the windows of the types differ
        self.assertEqual(summary.loc["pel"].index.min(), -0.5)
        self.assertEqual(summary.loc["REWmag"].index.min(), -1.0)

    def test_the_traces_of_one_type(self):
        matrix = summaries.ert_matrix(self.erts, "pel", FS)
        n_events = (self.events.index.get_level_values("event_id") == "pel").sum()
        self.assertEqual(len(matrix), n_events)
        self.assertEqual(matrix.columns.name, "offset_s")
        self.assertEqual(matrix.columns[0], -0.5)
        values = self.erts["dff"]
        first = values[values.index.get_level_values("event_id") == "pel"].iloc[: matrix.shape[1]]
        np.testing.assert_array_equal(matrix.iloc[0].to_numpy(), first.to_numpy())
        means = summaries.ert_recording_means(self.erts, "pel", FS)
        self.assertEqual([tuple(k) for k in means.index], [astuple(REC), astuple(REC2)])
        by_hand = matrix.groupby(level=list(RecordingId.LEVELS)).mean()
        np.testing.assert_allclose(means.to_numpy(), by_hand.to_numpy(), rtol=0, atol=1e-15)
        with self.assertRaises(KeyError):
            summaries.ert_matrix(self.erts, "mag", FS)

    def test_the_mean_trace_of_each_unit_and_some_recordings(self):
        # each recording a unit by default, as ert_recording_means
        pd.testing.assert_frame_equal(
            summaries.ert_unit_means(self.erts, "pel", FS),
            summaries.ert_recording_means(self.erts, "pel", FS),
        )
        # a unit of some levels, sorted by the levels named first
        means = summaries.ert_unit_means(self.erts, "pel", FS, unit=["subject", "label"], order=["label"])
        self.assertEqual(means.index.names, ["label", "subject"])
        self.assertEqual(list(means.index), [("LDMS", "s2"), ("RDMS", "s1")])
        values = self.erts["dff"]
        of_pel = values[values.index.get_level_values("event_id") == "pel"]
        by_hand = of_pel.groupby(level=["label", "subject", "offset"]).mean().unstack("offset")
        np.testing.assert_array_equal(means.to_numpy(), by_hand.to_numpy())
        with self.assertRaisesRegex(ValueError, "not levels of the unit"):
            summaries.ert_unit_means(self.erts, "pel", FS, unit="subject", order=["session"])
        # the rows of some recordings, by the values of their levels
        only = summaries.only_recordings(self.erts, {"subject": ["s2"]})
        self.assertEqual(set(only.index.get_level_values("subject")), {"s2"})
        pd.testing.assert_frame_equal(
            only, self.erts[self.erts.index.get_level_values("subject") == "s2"]
        )
        self.assertIs(summaries.only_recordings(self.erts, None), self.erts)
        self.assertEqual(len(summaries.only_recordings(self.events, {"subject": "s3", "label": "RDMS"})), 0)
        with self.assertRaisesRegex(ValueError, "not a level"):
            summaries.only_recordings(self.erts, {"colour": ["red"]})

    def test_events_at_one_onset_are_two_rows(self):
        values = self.erts["dff"]
        doubled = pd.concat([self.erts, self.erts.iloc[:31]]).sort_index()
        first = values.index[0]
        matrix = summaries.ert_matrix(doubled, first[6], FS)
        single = summaries.ert_matrix(self.erts, first[6], FS)
        self.assertEqual(len(matrix), len(single) + 1)

    def test_the_curves_of_templates(self):
        for name, rows in (("all_cosine", ["all"]), ("group_bspline", ["s1", "s2"])):
            recipe = RECIPES[name]
            fit = recipe.run(self.pre)
            for templates in (fit.fit.templates, recipe.tables(fit)["templates"]):
                curves = summaries.template_curves(templates, "pel")
                self.assertEqual(list(curves.index), rows)
                self.assertEqual(curves.columns.name, "offset_s")
                self.assertEqual(curves.columns[0], -1.0)
        with self.assertRaises(KeyError):
            summaries.template_curves(fit.fit.templates, "mag")

    def test_the_top_and_the_levels_of_templates(self):
        # a shrunk fit over two levels: the root on top, then a panel
        # per level and the recordings
        recipe = TemplateRecipe(
            "sig", (-1.0, 2.0), pooling=Shrink([("subject", "label"), ("subject",)], 30.0),
            event_types=["REWmag", "pel"], per_event=False, events=EVENTS,
        )
        tables = recipe.tables(recipe.run(self.pre))
        self.assertEqual(
            sorted(name for name in tables if name.startswith("group_")),
            ["group_templates_0", "group_templates_1", "group_templates_2"],
        )
        groups = summaries.group_template_tables(tables)
        self.assertEqual([list(t.index.names)[:-2] for t in groups], [["subject", "label"], ["subject"], []])
        top = summaries.template_top(tables)
        self.assertEqual(list(top.index.names), ["event_id", "offset_s"])
        self.assertEqual(list(top.columns), ["mean", "sem", "n"])
        root = summaries.template_curves(groups[-1], "pel").iloc[0]
        np.testing.assert_array_equal(top.loc["pel", "mean"].to_numpy(), root.to_numpy())
        self.assertTrue(top["sem"].isna().all())
        self.assertTrue((top["n"] == 1).all())
        panels = summaries.template_panels(tables, "pel")
        self.assertEqual([p.title for p in panels], ["subject", "subject × label", "recording"])
        self.assertEqual([p.parents for p in panels], [None, [0, 1], [0, 1]])
        for panel, table in zip(panels, (groups[1], groups[0], tables["templates"])):
            pd.testing.assert_frame_equal(panel.curves, summaries.template_curves(table, "pel"))
        with self.assertRaises(KeyError):
            summaries.template_panels(tables, "mag")
        # groups: their mean and its error on top, and one panel
        fit = RECIPES["group_bspline"].run(self.pre)
        tables = RECIPES["group_bspline"].tables(fit)
        self.assertEqual(summaries.group_template_tables(tables), [])
        curves = summaries.template_curves(tables["templates"], "pel")
        top = summaries.template_top(tables).loc["pel"]
        np.testing.assert_allclose(top["mean"].to_numpy(), curves.mean().to_numpy(), rtol=1e-12)
        np.testing.assert_allclose(
            top["sem"].to_numpy(), (curves.std(ddof=1) / np.sqrt(2)).to_numpy(), rtol=1e-12
        )
        self.assertTrue((top["n"] == 2).all())
        panels = summaries.template_panels(tables, "pel")
        self.assertEqual([(p.title, p.parents) for p in panels], [("subject", None)])
        # one template for all: on top, without panels
        recipe = RECIPES["all_cosine"]
        tables = recipe.tables(recipe.run(self.pre))
        self.assertEqual(summaries.template_panels(tables, "pel"), [])
        top = summaries.template_top(tables).loc["pel"]
        np.testing.assert_array_equal(
            top["mean"].to_numpy(), summaries.template_curves(tables["templates"], "pel").iloc[0].to_numpy()
        )
        self.assertTrue(top["sem"].isna().all())

    def test_the_groups_of_each_level(self):
        # four recordings of two subjects: what each panel's rows belong to
        keys = [("s1", "a", "t", "1", "L"), ("s1", "a", "t", "2", "L"),
                ("s2", "a", "t", "1", "R"), ("s2", "a", "t", "1", "L")]
        offsets = [0.0, 0.1]

        def frame(rows, names, values):
            index = pd.MultiIndex.from_tuples(
                [(*row, "x", o) for row in rows for o in offsets], names=[*names, "event_id", "offset"]
            )
            return pd.DataFrame({"template": values}, index=index)

        recordings = pd.MultiIndex.from_tuples(keys, names=list(RecordingId.LEVELS))
        tables = {
            "templates": frame(keys, RecordingId.LEVELS, [1.0, 2.0, 3.0, 4.0, 5.0, np.nan, 7.0, 8.0]),
            "intercepts": pd.DataFrame({"intercept": [0.0] * 4}, index=recordings),
        }
        # as Group(subject, label) would give them: the mean and error
        # of the groups with a value at each offset
        group = dict(tables, templates=frame(
            [("s1", "L"), ("s2", "L"), ("s2", "R")], ("subject", "label"), [1.0, 2.0, 5.0, np.nan, 3.0, 8.0]
        ))
        top = summaries.template_top(group).loc["x"]
        np.testing.assert_allclose(top["mean"].to_numpy(), [3.0, 5.0])
        np.testing.assert_allclose(top["sem"].to_numpy(), [np.std([1.0, 5.0, 3.0], ddof=1) / np.sqrt(3), 3.0])
        self.assertEqual(list(top["n"]), [3, 2])
        self.assertEqual(
            [(p.title, p.parents) for p in summaries.template_panels(group, "x")],
            [("subject × label", None)],
        )
        self.assertEqual(
            [(p.title, p.parents) for p in summaries.template_panels(tables, "x")], [("recording", None)]
        )
        # shrunk over the subject and then the site
        shrunk = dict(
            tables,
            group_templates_0=frame([("s1", "L"), ("s2", "L"), ("s2", "R")], ("subject", "label"), [0.0] * 6),
            group_templates_1=frame([("s1",), ("s2",)], ("subject",), [0.0] * 4),
            group_templates_2=frame([()], (), [9.0, 10.0]),
        )
        panels = summaries.template_panels(shrunk, "x")
        self.assertEqual([p.title for p in panels], ["subject", "subject × label", "recording"])
        self.assertEqual(list(panels[1].curves.index), [("s1", "L"), ("s2", "L"), ("s2", "R")])
        # the recordings sorted: the L site of s2 comes before its R site
        self.assertEqual(list(panels[2].curves.index), [keys[0], keys[1], keys[3], keys[2]])
        self.assertEqual([p.parents for p in panels], [None, [0, 1, 1], [0, 0, 1, 2]])
        top = summaries.template_top(shrunk).loc["x"]
        np.testing.assert_array_equal(top["mean"].to_numpy(), [9.0, 10.0])


def _events_frame(rows, levels=("subject", "session")):
    """An events frame of ``(*levels, onset in s, event_id)`` rows, in
    their order."""
    index = pd.MultiIndex.from_tuples(
        [(*row[:-2], pd.to_timedelta(row[-2], unit="s"), row[-1]) for row in rows],
        names=[*levels, "onset", "event_id"],
    )
    return pd.DataFrame({"duration": 0.1}, index=index)


def _simulated_events(seed=1, recordings=2, duration=900.0):
    """Presses and the rewards they earn, each 0.5 to 1.5 s after its
    press, from the simulator: one session per subject."""
    from behapy.simulate import RandomRatio, simulate_events

    rng = np.random.default_rng(seed)
    parts = []
    for k in range(recordings):
        events = simulate_events(RandomRatio(5), duration, rng)
        events["subject"] = f"s{k}"
        parts.append(events)
    events = pd.concat(parts)
    events["onset"] = pd.to_timedelta(events["onset"], unit="s")
    return events.set_index(["subject", "onset", "event_id"])[["duration"]]


class WindowSummariesTests(unittest.TestCase):
    """Where the events fall around each other: ``relative_onsets`` and
    ``window_overlaps``, against loops over the events."""

    # two recordings of one subject and one of another; in s1/a two y at
    # the same onset, and an x 1 s before them
    ROWS = [
        ("s1", "a", 0.0, "x"),
        ("s1", "a", 1.0, "y"),
        ("s1", "a", 1.0, "y"),
        ("s1", "a", 3.0, "x"),
        ("s1", "b", 1.5, "y"),
        ("s2", "a", 0.5, "y"),
    ]

    def test_the_other_events_of_each_event(self):
        events = _events_frame(self.ROWS)
        found = summaries.relative_onsets(events, (-1.0, 2.0))
        self.assertEqual(found.index.name, "event")
        self.assertEqual(list(found.columns), ["event_id", "other", "latency"])
        self.assertEqual(list(found["event_id"].cat.categories), ["x", "y"])
        # the x at 3 s is 2 s after the y: the end of the span is out;
        # the x at 0 is 1 s before them: its start is in; each y holds
        # the other one at the same onset, not itself; the y of s1/b,
        # 0.5 s from those of s1/a, is of another recording
        self.assertEqual(
            [(int(i), e, o, l) for i, (e, o, l) in zip(found.index, found.itertuples(index=False))],
            [(0, "x", "y", 1.0), (0, "x", "y", 1.0),
             (1, "y", "x", -1.0), (1, "y", "y", 0.0),
             (2, "y", "x", -1.0), (2, "y", "y", 0.0)],
        )
        # a span that starts after the onset holds none of the same onset
        later = summaries.relative_onsets(events, (0.5, 2.0))
        self.assertEqual(list(later.index), [0, 0])
        # one recording without recording levels
        one = _events_frame([row[2:] for row in self.ROWS[:4]], levels=())
        pd.testing.assert_frame_equal(
            summaries.relative_onsets(one, (-1.0, 2.0)), found, check_exact=True
        )

    def test_relative_onsets_of_simulated_sessions(self):
        events = _simulated_events()
        span = (-2.0, 3.0)
        found = summaries.relative_onsets(events, span)
        onsets = fp.index_seconds(events.index.get_level_values("onset"))
        subjects = events.index.get_level_values("subject")
        ids = events.index.get_level_values("event_id")
        expected = sorted(
            (i, ids[i], ids[j], onsets[j] - onsets[i])
            for i in range(len(events)) for j in range(len(events))
            if i != j and subjects[i] == subjects[j] and span[0] <= onsets[j] - onsets[i] < span[1]
        )
        got = sorted(
            (int(i), e, o, l) for i, (e, o, l) in zip(found.index, found.itertuples(index=False))
        )
        self.assertEqual(len(got), len(expected))
        for a, b in zip(got, expected):
            self.assertEqual(a[:3], b[:3])
            self.assertAlmostEqual(a[3], b[3], places=6)
        # every reward is 0.5 to 1.5 s after the press that earned it
        rewards = found[found["event_id"] == "reward"]
        before = rewards[(rewards["other"] == "press") & (rewards["latency"] < 0)]
        self.assertEqual(before.index.nunique(), (ids == "reward").sum())
        # the spans of the rewards only: the same rows as those of every
        # type kept for the rewards
        for types in ("reward", ["reward"]):
            only = summaries.relative_onsets(events, span, event_types=types)
            pd.testing.assert_frame_equal(only, rewards, check_exact=True)
        self.assertEqual(len(summaries.relative_onsets(events, span, event_types=["other"])), 0)

    def test_the_share_of_windows_that_hold_another_type(self):
        events = _events_frame(self.ROWS)
        shares = summaries.window_overlaps(events, {"x": (0.0, 1.0), "y": (0.0, 2.0), "z": (0.0, 1.0)})
        self.assertEqual(shares.index.names, ["event_id", "other"])
        self.assertEqual(list(shares.columns), ["n", "share", "per_window"])
        # the y 1 s after the x at 0 is at the end of its window: out; the
        # two y at the same onset hold each other, the two others nothing;
        # a type without events has no share
        self.assertEqual(
            [(e, o, int(n)) for (e, o), n in shares["n"].items()],
            [("x", "x", 2), ("x", "y", 2), ("y", "x", 4), ("y", "y", 4), ("z", "x", 0), ("z", "y", 0)],
        )
        np.testing.assert_array_equal(shares["share"].to_numpy(), [0.0, 0.0, 0.0, 0.5, np.nan, np.nan])
        # the two y at the same onset are one other y per window of a y,
        # over the four y
        np.testing.assert_array_equal(
            shares["per_window"].to_numpy(), [0.0, 0.0, 0.0, 0.5, np.nan, np.nan]
        )
        # the start of a window is in it
        shares = summaries.window_overlaps(events, {"y": (-1.0, 0.5)})
        self.assertEqual(shares.loc[("y", "x"), "share"], 0.5)
        # one window for every type
        pd.testing.assert_frame_equal(
            summaries.window_overlaps(events, (0.0, 2.0)),
            summaries.window_overlaps(events, {"x": (0.0, 2.0), "y": (0.0, 2.0)}),
        )
        with self.assertRaisesRegex(ValueError, "The window of 'y' must end after it starts"):
            summaries.window_overlaps(events, {"y": (1.0, 1.0)})
        with self.assertRaisesRegex(ValueError, "The span must end after it starts"):
            summaries.relative_onsets(events, (2.0, -1.0))
        # no events
        self.assertEqual(len(summaries.relative_onsets(events.iloc[:0])), 0)
        self.assertEqual(len(summaries.window_overlaps(events.iloc[:0], {"y": (0.0, 1.0)})), 0)

    def test_window_overlaps_of_simulated_sessions(self):
        events = _simulated_events()
        ids = events.index.get_level_values("event_id")
        onsets = fp.index_seconds(events.index.get_level_values("onset"))
        subjects = events.index.get_level_values("subject")
        windows = {"reward": (-1.5, 0.0), "press": (-0.5, 1.0)}
        shares = summaries.window_overlaps(events, windows)
        for (name, other), (n, share, per_window) in shares.iterrows():
            own = np.flatnonzero(ids == name)
            a, b = windows[name]
            held = [
                sum(
                    j != i and subjects[j] == subjects[i] and ids[j] == other
                    and a <= onsets[j] - onsets[i] < b
                    for j in range(len(events))
                )
                for i in own
            ]
            self.assertEqual(n, len(own))
            self.assertAlmostEqual(share, np.mean(np.array(held) > 0), places=12)
            self.assertAlmostEqual(per_window, np.mean(held), places=12)
        # the press that earned it is 0.5 to 1.5 s before every reward
        self.assertEqual(shares.loc[("reward", "press"), "share"], 1.0)
        self.assertGreater(shares.loc[("press", "reward"), "share"], 0.0)


class TemplateFitTests(unittest.TestCase):
    """The fit of the templates on the trace of one recording, on a trace
    made of known templates: the fits of the core give it back."""

    REC_KEY = astuple(REC)

    @classmethod
    def setUpClass(cls):
        offsets = np.arange(20) / FS
        cls.shapes = {"a": np.sin(np.pi * offsets / 2.0), "b": -np.exp(-offsets)}
        # (onset in s, type, scale): one event 0.03 s off its sample, two
        # whose templates overlap, and one after the end, which no sample
        # is within half a sample of
        cls.placed = [(10.0, "a", 1.5), (30.03, "a", 0.5), (30.5, "b", 2.0), (60.0, "b", 1.0),
                      (90.0, "a", 1.0), (120.0, "b", 0.8), (250.0, "a", 3.0)]
        seconds = np.arange(int(200 * FS)) / FS
        values = np.full(seconds.size, 0.3)
        for onset, name, scale in cls.placed[:-1]:
            at = int(round(onset * FS))
            values[at:at + 20] += scale * cls.shapes[name]
        time = pd.to_timedelta(seconds, unit="s").rename("time")
        cls.trace = pd.Series(values, index=time, name="dff")
        cls.data = pd.concat({cls.REC_KEY: cls.trace}, names=list(RecordingId.LEVELS))
        index = pd.MultiIndex.from_tuples(
            [(*cls.REC_KEY, pd.to_timedelta(onset, unit="s"), name) for onset, name, _ in cls.placed],
            names=[*RecordingId.LEVELS, "onset", "event_id"],
        )
        cls.events = pd.DataFrame({"duration": 0.0}, index=index)
        cls.templates = pd.Series(
            np.concatenate([cls.shapes["a"], cls.shapes["b"]]),
            index=pd.MultiIndex.from_product([["a", "b"], offsets], names=["event_id", "offset"]),
            name="template",
        )
        cls.covered = np.zeros(seconds.size, dtype=bool)
        for onset, _, _ in cls.placed[:-1]:
            at = int(round(onset * FS))
            cls.covered[at:at + 20] = True

    def check(self, fit, scaled=None):
        values = fit.to_numpy()
        self.assertEqual(fit.name, "fit")
        self.assertTrue(fit.index.equals(self.trace.index))
        np.testing.assert_array_equal(np.isfinite(values), self.covered)
        np.testing.assert_allclose(values[self.covered], self.trace.to_numpy()[self.covered],
                                   rtol=0, atol=1e-9)

    def test_the_scales_of_the_events(self):
        from behapy.templates import fit_event_scales

        scales = fit_event_scales(self.data, self.events, self.templates, fs=FS)
        self.assertEqual(list(scales["status"]), ["ok"] * 6 + ["unmatched"])
        for templates in (self.templates, self.templates.to_frame()):
            self.check(summaries.template_fit(self.trace, REC, None, templates, fs=FS,
                                              scales=scales))
        # a recording levels given as a tuple, and times in seconds
        seconds = self.trace.set_axis(self.trace.index.total_seconds())
        fit = summaries.template_fit(seconds, self.REC_KEY, None, self.templates, fs=FS,
                                     scales=scales)
        np.testing.assert_array_equal(fit.to_numpy(), summaries.template_fit(
            self.trace, REC, None, self.templates, fs=FS, scales=scales).to_numpy())

    def test_the_templates_of_each_recording(self):
        from behapy.templates import build_templates

        # a trace with every scale 1, from which the templates come back
        values = np.full(len(self.trace), 0.3)
        for onset, name, _ in self.placed[:-1]:
            at = int(round(onset * FS))
            values[at:at + 20] += self.shapes[name]
        trace = self.trace.copy()
        trace[:] = values
        data = pd.concat({self.REC_KEY: trace}, names=list(RecordingId.LEVELS))
        # the end of the window is not in the templates
        fit = build_templates(data, self.events, (0.0, 2.0), fs=FS, pooling="recording",
                              min_events=1)
        np.testing.assert_allclose(fit.intercepts.loc[self.REC_KEY], 0.3, atol=1e-9)
        for templates, intercepts in ((fit.templates, fit.intercepts),
                                      (fit.templates.to_frame(), fit.intercepts.to_frame())):
            got = summaries.template_fit(trace, REC, self.events, templates, fs=FS,
                                         intercepts=intercepts)
            np.testing.assert_array_equal(np.isfinite(got.to_numpy()), self.covered)
            np.testing.assert_allclose(got.to_numpy()[self.covered], values[self.covered],
                                       rtol=0, atol=1e-9)
        # without the constant, the templates alone
        got = summaries.template_fit(trace, REC, self.events, fit.templates, fs=FS)
        np.testing.assert_allclose(got.to_numpy()[self.covered], values[self.covered] - 0.3,
                                   rtol=0, atol=1e-9)

    def test_the_templates_of_a_column_of_the_recordings(self):
        from behapy.templates import build_templates

        values = np.full(len(self.trace), 0.3)
        for onset, name, _ in self.placed[:-1]:
            at = int(round(onset * FS))
            values[at:at + 20] += self.shapes[name]
        trace = self.trace.copy()
        trace[:] = values
        region = Column("region", "label", {"RDMS": "DMS"})
        data = add_columns(pd.concat({self.REC_KEY: trace}, names=list(RecordingId.LEVELS)), region)
        events = add_columns(self.events, region)
        # templates per recording with the column as a level, and one
        # template per value of the column: the column of the recording is
        # that of its constant
        for pooling in ("recording", Group(("region",))):
            fit = build_templates(data, events, (0.0, 2.0), fs=FS, pooling=pooling, min_events=1)
            self.assertIn("region", fit.templates.index.names)
            self.assertIn("region", fit.intercepts.index.names)
            for intercepts in (fit.intercepts, fit.intercepts.to_frame()):
                got = summaries.template_fit(trace, REC, self.events, fit.templates.to_frame(), fs=FS,
                                             intercepts=intercepts)
                np.testing.assert_array_equal(np.isfinite(got.to_numpy()), self.covered)
                np.testing.assert_allclose(got.to_numpy()[self.covered], values[self.covered],
                                           rtol=0, atol=1e-9)
            # without the constants, the value of the column is not known
            if pooling != "recording":
                got = summaries.template_fit(trace, REC, self.events, fit.templates, fs=FS)
                self.assertTrue(got.isna().all())

    def test_what_has_no_template(self):
        # templates of another recording, and events of another recording
        other = pd.concat({astuple(REC2): self.templates}, names=list(RecordingId.LEVELS))
        fit = summaries.template_fit(self.trace, REC, self.events, other, fs=FS)
        self.assertTrue(fit.isna().all())
        fit = summaries.template_fit(self.trace, REC2, self.events, self.templates, fs=FS)
        self.assertTrue(fit.isna().all())
        empty = summaries.template_fit(self.trace.iloc[:0], REC, self.events, self.templates, fs=FS)
        self.assertEqual(len(empty), 0)


class PanelsTests(_TempRoot):
    def test_the_panels_of_each_method(self):
        self.assertEqual(panels.panels_for(None), panels.PANELS)
        self.assertEqual(panels.panels_for(["nope"]), panels.PANELS)
        names = lambda methods: [p.name for p in panels.panels_for(methods)]
        self.assertEqual(names(["sequential"]), ["F", "dff", "z"])
        self.assertEqual(names(["joint"]), ["F", "control_ratio", "dff", "z"])
        self.assertEqual(names(["detrend"]), ["F", "highpass", "dff", "z"])
        self.assertEqual(names(["debleach", "joint"]), ["F", "control_ratio", "dff", "z"])

    def test_the_curves_of_a_preview(self):
        dataset = _project(self.root)
        pre = dataset.normalise(REC)
        found = panels.panel_curves(pre)
        self.assertEqual([p.name for p, _ in found], [p.name for p in panels.panels_for(["sequential"])])
        (f_panel, f_curves), (_, dff_curves), (_, z_curves) = found
        self.assertEqual(
            [(c.quantity, c.channel, c.label, c.dashed) for c in f_curves],
            [
                ("raw", "sig", "sig raw", False),
                ("baseline", "sig", "sig baseline", True),
                ("control_raw", "ctl", "ctl raw (control of sig)", False),
                ("control_baseline", "ctl", "ctl baseline (control of sig)", True),
            ],
        )
        (dff,) = dff_curves
        np.testing.assert_array_equal(dff.values, pre["sig"]["dff"].to_numpy())
        np.testing.assert_array_equal(dff.time, fp.index_seconds(pre.data.index))
        (z,) = z_curves
        np.testing.assert_array_equal(z.values, pre.z("sig").to_numpy())
        self.assertIsNone(panels.joint_marks(pre.fits["sig"]))

    def test_the_marks_of_a_joint_fit(self):
        fit = {
            "method": "joint",
            "diagnostics": {
                "reference": {"start": 10.0, "end": 130.0},
                "steps": {
                    "transitions": [{"start": 50.0, "end": 52.0}],
                    "gap_steps": [{"time": 70.0}],
                    "instrument_steps": [{"time": 90.0}, {"time": 95.0}],
                    "large_steps": [95.0],
                },
            },
        }
        self.assertEqual(
            panels.joint_marks(fit),
            {
                "reference": (10.0, 130.0),
                "transitions": [(50.0, 52.0)],
                "gap_steps": [70.0],
                "instrument_steps": [90.0, 95.0],
                "large_steps": [95.0],
            },
        )
        self.assertEqual(
            panels.joint_marks({"method": "joint", "diagnostics": {}}),
            {"reference": None, "transitions": [], "gap_steps": [], "instrument_steps": [],
             "large_steps": []},
        )
        self.assertEqual(set(panels.MARK_STYLES), set(panels.TRACE_MARKS + panels.FIT_MARKS))


# ----------------------------------------------------------------------
# The rules of the layer


def _private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _defined(trees) -> set:
    """The private names that the workbench itself defines."""
    names = set()
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                names.add(node.attr)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
    return {n for n in names if _private(n)}


def _core_names_used(tree, package: str, own: set, layer: str = "behapy.workbench") -> list:
    """Uses of names of the core that are not public: imports of private
    modules or names, names missing from a module's ``__all__``, and
    private attributes that the layer does not define. The modules of
    ``layer`` itself are not checked."""
    import importlib
    import importlib.util

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                parts = package.split(".")[: -node.level]
                module = ".".join(parts + ([module] if module else []))
            if not module.startswith("behapy") or module.startswith(layer):
                continue
            if any(_private(part) for part in module.split(".")):
                found.append(module)
            imported = importlib.import_module(module)
            public = getattr(imported, "__all__", None)
            for alias in node.names:
                # a public module of a package is public too
                submodule = hasattr(imported, "__path__") and importlib.util.find_spec(
                    f"{module}.{alias.name}"
                ) is not None
                if _private(alias.name) or (
                    public is not None and alias.name not in public and not submodule
                ):
                    found.append(f"{module}.{alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if any(_private(part) for part in alias.name.split(".")):
                    found.append(alias.name)
        elif isinstance(node, ast.Attribute) and _private(node.attr):
            is_self = isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")
            if not is_self and node.attr not in own:
                found.append(f".{node.attr}")
    return found


# What reads or writes a file other than through Dataset
FILE_CALLS = {
    "to_parquet", "to_csv", "to_json", "to_pickle", "read_parquet", "read_csv", "read_json",
    "write_text", "read_text", "write_bytes", "read_bytes", "mkdir", "unlink", "rmdir",
    "rglob", "glob", "iterdir", "exists", "touch", "rename", "save", "load", "savez",
}
FILE_MODULES = {"os", "pathlib", "shutil", "glob", "io", "tempfile", "json"}


class LayerTests(unittest.TestCase):
    def setUp(self):
        self.files = sorted(WORKBENCH.glob("*.py"))
        self.trees = {fn.name: ast.parse(fn.read_text(encoding="utf-8")) for fn in self.files}

    def test_only_public_names_of_the_core(self):
        own = _defined(self.trees.values())
        # the check finds what it looks for
        sample = ast.parse(
            "from behapy.dataset import _check_overrides, Dataset\n"
            "from behapy.fp import io, downsample\n"
            "from behapy.templates import POOLING, block_statistics, solvers\n"
            "import behapy.templates.solvers\n"
            "from behapy.templates.solvers import bspline_basis\n"
            "from behapy.events import find_events\n"
            "from ..dataset import RecordingId\n"
            "from ..config import _KINDS\n"
            "dataset._derivative_name(None)\n"
            "self._own()\n"
            "other._lines()\n"
        )
        self.assertEqual(
            _core_names_used(sample, "behapy.workbench.x", {"_lines"}),
            [
                "behapy.dataset._check_overrides", "behapy.templates.block_statistics",
                "behapy.config._KINDS", "._derivative_name",
            ],
        )
        found = {
            name: _core_names_used(tree, f"behapy.workbench.{name[:-3]}", own)
            for name, tree in self.trees.items()
        }
        self.assertEqual(
            set(found),
            {"__init__.py", "event_steps.py", "imports.py", "jobs.py", "panels.py", "recipes.py",
             "session.py", "summaries.py"},
        )
        self.assertEqual({k: v for k, v in found.items() if v}, {})

    def test_no_file_but_through_the_dataset(self):
        for name, tree in self.trees.items():
            with self.subTest(module=name):
                imported = {
                    alias.name.split(".")[0]
                    for node in ast.walk(tree) if isinstance(node, ast.Import)
                    for alias in node.names
                } | {
                    (node.module or "").split(".")[0]
                    for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and not node.level
                }
                self.assertEqual(imported & FILE_MODULES, set())
                calls = {
                    node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                    for node in ast.walk(tree) if isinstance(node, ast.Call)
                }
                self.assertEqual(calls & (FILE_CALLS | {"open"}), set())

    def test_a_session_writes_what_a_script_writes(self):
        """The same edits through the workbench and through Dataset."""
        with tempfile.TemporaryDirectory() as by_app, tempfile.TemporaryDirectory() as by_hand:
            for root in (by_app, by_hand):
                dataset = _project(root, (REC, REC2), rejections=None, drop=(100.0, 130.0))
                dataset.save_rejections(REC2, IntervalTree.from_tuples([(5.0, 6.0)]))
            # the workbench
            session = ProjectSession(by_app)
            editor = session.open(REC)
            editor.box_select(20.0, 10.0)
            editor.box_select(150.0, 170.0, Mode.REFERENCE_WINDOW)
            editor.box_select(250.0, 252.0, Mode.INSTRUMENT_STEP)
            editor.box_select(280.0, 281.0, Mode.KEEP_STEP)
            editor.double_tap(280.5, Mode.KEEP_STEP)
            editor.double_tap(15.0)
            editor.undo()
            editor.box_select(30.0, 40.0)
            editor.undo()
            editor.redo()
            editor.box_select(160.0, 165.0, Mode.REFERENCE_WINDOW)
            editor.undo()
            editor.update_settings({"downsample_factor": 2})
            logging.disable(logging.WARNING)
            try:
                preprocess_recordings(session.dataset, name="d")
                # the same through Dataset
                dataset = Dataset(by_hand)
                trace = fp.downsample(dataset.load_raw(REC), 1)
                dataset.save_rejections(REC, fp.find_disconnects(trace))
                tree = dataset.load_rejections(REC)
                tree.add(Interval(10.0, 20.0))
                tree.add(Interval(30.0, 40.0))
                tree.add(Interval(250.0, 252.0, "instrument"))
                tree.add(Interval(280.0, 281.0))
                dataset.save_rejections(REC, tree)
                dataset.update_overrides(REC, {"joint": {"reference_window": [150.0, 170.0]}})
                dataset.update_overrides(REC, {"downsample_factor": 2})
                for rec in dataset.recordings():
                    dataset.preprocess(rec, "d")
            finally:
                logging.disable(logging.NOTSET)
            app, hand = _files(by_app), _files(by_hand)
            self.assertEqual(sorted(app), sorted(hand))
            self.assertIn("derivatives/d/sub-s1/ses-a/fp/sub-s1_ses-a_task-t_run-1_label-RDMS.parquet", app)
            self.assertEqual({k for k in app if app[k] != hand[k]}, set())

    def test_no_window_toolkit_is_imported(self):
        code = (
            "import sys, behapy.workbench; "
            "print(sorted(m for m in ('panel', 'holoviews', 'bokeh', 'PySide6', 'PyQt5', "
            "'PyQt6', 'pyqtgraph', 'vispy', 'matplotlib', 'tkinter') if m in sys.modules))"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONPATH": str(SRC.parent)},
        )
        self.assertEqual(out.stdout.strip(), "[]")

    def test_the_scripts_import_only_the_core(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, (REC, REC2))
            logging.disable(logging.WARNING)
            try:
                preprocess_recordings(dataset, name="d")
            finally:
                logging.disable(logging.NOTSET)
            pre = dataset.derivative("d")
            for name, recipe in RECIPES.items():
                with self.subTest(recipe=name):
                    tree = ast.parse(recipe.to_script(pre, "out"))
                    modules = {
                        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                    } | {
                        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                        for alias in node.names
                    }
                    self.assertLessEqual(
                        modules,
                        {"pathlib", "numpy", "pandas", "behapy.columns", "behapy.dataset",
                         "behapy.events", "behapy.templates"},
                    )
                    self.assertEqual(_core_names_used(tree, "__main__", set()), [])

    def test_the_names_of_the_package(self):
        self.assertEqual(
            sorted(workbench.__all__),
            sorted([
                "PROGRESS", "BatchResult", "CombineTypes", "ErtRecipe", "EventEnds", "EventsRecipe",
                "FindEvents", "KeepEvents", "LeaveOutEvents",
                "ImportSession", "Job", "JobPool", "JobState", "LogEntry", "Marks", "Mode", "ProjectSession",
                "RecordingEditor", "Relabel", "SelectTypes", "TemplateRecipe",
                "column_keys", "column_table", "pooling_columns",
                "preprocess_recordings", "recipe_from_dict", "recipe_to_dict",
            ]),
        )
        for name in workbench.__all__:
            self.assertTrue(hasattr(workbench, name), name)
