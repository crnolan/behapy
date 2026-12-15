"""Recording identity and the project folder: RecordingId and Dataset.

One identity for a recording, one place for the paths of a project, the
listings, the loaders and what they raise, the reserved name
``preprocess``, the default derivative, what ``preprocess`` returns and
stores, the old format, the config file of a project and the settings
file of a recording.
The rejections file has its tests in test_rejection.py and the stored
output of each method in the test file of that method.
"""
import ast
import dataclasses
import json
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from intervaltree import IntervalTree

import behapy
from behapy import fp
from behapy import dataset as dataset_module
from behapy.config import PreprocessConfig
from behapy.containers import (
    QUANTITIES, Derivative, OldFormatError, Preprocessed, Raw,
)
from behapy.dataset import FORMAT_VERSION, Dataset, PreprocessStatus, RecordingId
from behapy.events import check_events

SRC = Path(behapy.__file__).parent
FS = 10.0
LEVELS = ("subject", "session", "task", "run", "label")
REC = RecordingId("s1", "a", "t", "1", "L")
STEM = "sub-s1_ses-a_task-t_run-1_label-L"
SEQUENTIAL = {"downsample_factor": 1, "normalisation": {"isosbestic": "sequential"}}


def _frame(seed=0, duration=200.0, fs=FS):
    """A signal and an isosbestic control that bleach, with noise."""
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    t = np.arange(n) / fs
    frame = pd.DataFrame(
        {
            "sig": 60 * (1 + 0.4 * np.exp(-t / 300)) * (1 + 0.01 * rng.standard_normal(n)),
            "ctl": 80 * (1 + 0.2 * np.exp(-t / 400)) * (1 + 0.01 * rng.standard_normal(n)),
        },
        index=pd.Index(pd.to_timedelta(t, unit="s"), name="time"),
    )
    return frame


def _write_parquet(root, rec, frame, fs=FS):
    """A raw recording stored as one parquet file, with its JSON file."""
    meta = {
        "fs": fs,
        "types": {"sig": "signal", "ctl": "isosbestic"},
        "references": {"sig": "ctl", "ctl": None},
    }
    fn = Dataset(root).raw_path(rec)
    fn.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(frame.to_numpy(), index=frame.index, columns=frame.columns).to_parquet(fn)
    with open(fn.with_suffix(".json"), "w") as f:
        json.dump(meta, f)


def _write_channels(root, rec, frame, start_time=0.0, fs=FS):
    """A raw recording stored per channel, as tdt2bids writes it."""
    dataset = Dataset(root)
    dataset.raw_path(rec, "sig").parent.mkdir(parents=True, exist_ok=True)
    for channel, meta in (
        ("sig", {"type": "signal", "reference": "ctl"}),
        ("ctl", {"type": "isosbestic"}),
    ):
        np.save(dataset.raw_path(rec, channel), frame[channel].to_numpy())
        with open(dataset.raw_path(rec, channel, "json"), "w") as f:
            json.dump({"fs": fs, "start_time": start_time, **meta}, f)


def _write_config(root, values=SEQUENTIAL):
    (Path(root) / "etc").mkdir(exist_ok=True)
    with open(Path(root) / "etc" / "preprocess.json", "w") as f:
        json.dump(values, f)


def _write_events(root, rec, onsets=(10.0, 20.5, 31.0), ids="lp", **columns):
    """An events file of the run of ``rec``, with rows in the order given."""
    fn = Dataset(root).events_path(rec)
    fn.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"duration": 0.1, "event_id": ids, **columns}, index=pd.Index(onsets, name="onset")
    ).to_csv(fn)


def _files(root):
    """Every file under the root, with its content."""
    root = Path(root)
    return {
        fn.relative_to(root).as_posix(): fn.read_bytes()
        for fn in sorted(root.rglob("*"))
        if fn.is_file()
    }


def _project(root, recordings=(REC,), store=_write_parquet, rejections=True):
    """A project with the sequential fit; returns its Dataset."""
    dataset = Dataset(root)
    for i, rec in enumerate(recordings):
        store(root, rec, _frame(seed=i))
        if rejections:
            dataset.save_rejections(rec, IntervalTree.from_tuples([(50.0, 53.0)]))
    _write_config(root)
    return dataset


class RecordingIdTests(unittest.TestCase):
    def test_fields_levels_and_stem(self):
        self.assertEqual(
            [f.name for f in dataclasses.fields(RecordingId)], list(LEVELS)
        )
        self.assertEqual(RecordingId.LEVELS, LEVELS)
        self.assertEqual(REC.stem, STEM)
        self.assertEqual(str(REC), STEM)
        self.assertEqual(REC.run_stem, "sub-s1_ses-a_task-t_run-1")
        self.assertEqual(dataclasses.astuple(REC), ("s1", "a", "t", "1", "L"))
        self.assertEqual(RecordingId.from_stem(STEM), REC)
        # names with dots, as sessions have them
        dotted = RecordingId("012345", "O1.Right.Left", "RR5", "1", "DMS")
        self.assertEqual(RecordingId.from_stem(dotted.stem), dotted)
        for stem in ("sub-s1_ses-a_task-t_run-1", STEM + "_channel-x", "x" + STEM):
            with self.assertRaises(ValueError, msg=stem):
                RecordingId.from_stem(stem)

    def test_identity(self):
        # equal, hashable and frozen
        self.assertEqual(REC, RecordingId(subject="s1", session="a", task="t", run="1", label="L"))
        self.assertEqual(len({REC, RecordingId("s1", "a", "t", "1", "L")}), 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            REC.label = "R"
        # sorted by the five names in the order of LEVELS
        recs = [
            RecordingId("s2", "a", "t", "1", "L"),
            RecordingId("s1", "b", "t", "1", "L"),
            RecordingId("s1", "a", "t", "1", "R"),
            REC,
        ]
        self.assertEqual(
            [dataclasses.astuple(r)[:2] + (r.label,) for r in sorted(recs)],
            [("s1", "a", "L"), ("s1", "a", "R"), ("s1", "b", "L"), ("s2", "a", "L")],
        )

    def test_whole_numbers_are_names_and_other_types_raise(self):
        self.assertEqual(RecordingId("s1", "a", "t", 1, "L"), REC)
        self.assertEqual(RecordingId("s1", "a", "t", np.int64(1), "L"), REC)
        rec = RecordingId(np.str_("s1"), "a", "t", "1", "L")
        self.assertIs(type(rec.subject), str)
        for value in (None, 1.0, True, ("s1",)):
            with self.assertRaises(TypeError, msg=repr(value)):
                RecordingId("s1", "a", "t", value, "L")


class PathTests(unittest.TestCase):
    """Every path of a recording, written out."""

    def test_paths(self):
        d = Dataset("/project")
        root = Path("/project")
        raw = root / "rawdata/sub-s1/ses-a"
        inputs = root / "derivatives/preprocess/sub-s1/ses-a"
        self.assertEqual(d.root, root)
        self.assertEqual(d.config_path(), root / "etc/preprocess.json")
        self.assertEqual(d.session_path(REC), raw)
        self.assertEqual(d.session_path(REC, "dff"), root / "derivatives/dff/sub-s1/ses-a")
        self.assertEqual(d.raw_path(REC), raw / "fp" / f"{STEM}.parquet")
        self.assertEqual(d.raw_path(REC, ext="json"), raw / "fp" / f"{STEM}.json")
        self.assertEqual(d.raw_path(REC, "iso"), raw / "fp" / f"{STEM}_channel-iso.npy")
        self.assertEqual(
            d.raw_path(REC, "iso", "json"), raw / "fp" / f"{STEM}_channel-iso.json"
        )
        # the events file belongs to the run and has no label
        self.assertEqual(d.events_path(REC), raw / "sub-s1_ses-a_task-t_run-1_events.csv")
        self.assertEqual(
            d.events_path(REC), d.events_path(dataclasses.replace(REC, label="R"))
        )
        self.assertEqual(
            d.events_path(REC, name="sync"), raw / "sub-s1_ses-a_task-t_run-1_sync.csv"
        )
        self.assertEqual(d.rejections_path(REC), inputs / f"{STEM}_rejected-intervals.csv")
        self.assertEqual(d.overrides_path(REC), inputs / f"{STEM}_preprocess.json")
        stored = root / "derivatives/dff/sub-s1/ses-a/fp"
        self.assertEqual(d.preprocessed_path(REC, "dff"), stored / f"{STEM}.parquet")
        self.assertEqual(d.preprocessed_path(REC, "dff", "json"), stored / f"{STEM}.json")
        # without a name, the default derivative
        self.assertEqual(
            Dataset("/project", derivative="dff").preprocessed_path(REC),
            stored / f"{STEM}.parquet",
        )
        with self.assertRaises(ValueError):
            d.preprocessed_path(REC, "preprocess")

    def test_the_files_that_are_written_lie_at_these_paths(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            dataset.save_overrides(REC, {"joint": {"gap_step_kind": "keep"}})
            dataset.save_config(dataset.load_config())
            self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)
            self.assertEqual(
                sorted(_files(root)),
                sorted(
                    p.relative_to(root).as_posix()
                    for p in (
                        dataset.config_path(),
                        dataset.raw_path(REC),
                        dataset.raw_path(REC, ext="json"),
                        dataset.rejections_path(REC),
                        dataset.overrides_path(REC),
                        dataset.preprocessed_path(REC, "dff"),
                        dataset.preprocessed_path(REC, "dff", "json"),
                        Path(root) / "derivatives" / "dff" / "dataset_description.json",
                    )
                ),
            )


class ListingTests(unittest.TestCase):
    def test_recordings_each_once_and_sorted(self):
        recs = [
            RecordingId("s2", "a", "t", "1", "L"),
            RecordingId("s1", "b.c", "t", "1", "R"),
            RecordingId("s1", "b.c", "t", "1", "L"),
            RecordingId("s1", "a", "u", "2", "L"),
        ]
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            self.assertEqual(dataset.recordings(), [])
            # two channel files each, and one recording as a parquet file
            for rec in recs[:3]:
                _write_channels(root, rec, _frame(duration=5.0))
            _write_parquet(root, recs[3], _frame(duration=5.0))
            # files that make no recording
            fp_dir = dataset.raw_path(recs[0]).parent
            (fp_dir / "notes.txt").write_text("x")
            (fp_dir / f"{recs[0].stem}_channel-x.txt").write_text("x")
            (fp_dir / "sub-s9_ses-a_task-t_run-1_label-L_channel-sig.json").write_text("{}")
            self.assertEqual(dataset.recordings(), sorted(recs))
            self.assertEqual(len(dataset.recordings()), 4)
            self.assertEqual(dataset.recordings(subject="s1"), sorted(recs[1:]))
            self.assertEqual(dataset.recordings(session="b.c", label="R"), [recs[1]])
            self.assertEqual(dataset.recordings(run=2), [recs[3]])
            self.assertEqual(dataset.recordings(subject=None, task="u"), [recs[3]])
            self.assertEqual(dataset.recordings(subject="s3"), [])
            # a label that begins like another one
            self.assertEqual(dataset.recordings(label="L"), sorted([recs[0], recs[2], recs[3]]))
            with self.assertRaises(TypeError):
                dataset.recordings(channel="sig")
            with self.assertRaises(TypeError):
                dataset.recordings(subject=["s1"])

    def test_a_file_outside_the_folder_of_its_session_is_left_out(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            _write_channels(root, REC, _frame(duration=5.0))
            stray = dataset.raw_path(REC).parent / "sub-s7_ses-a_task-t_run-1_label-L.parquet"
            stray.write_bytes(b"")
            with self.assertLogs("behapy.dataset", level=logging.WARNING) as log:
                self.assertEqual(dataset.recordings(), [REC])
            self.assertIn(str(stray), log.output[0])

    def test_preprocessed_and_derivatives(self):
        recs = [RecordingId("s2", "a", "t", "1", "L"), REC]
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, recs)
            self.assertEqual(dataset.derivatives(), [])
            self.assertEqual(dataset.preprocessed("dff"), [])
            for rec in recs:
                dataset.preprocess(rec, "dff")
            dataset.preprocess(REC, "other")
            self.assertEqual(dataset.derivatives(), ["dff", "other"])
            self.assertEqual(dataset.preprocessed("dff"), [REC, recs[0]])
            self.assertEqual(dataset.preprocessed("other"), [REC])
            self.assertEqual(dataset.preprocessed("dff", subject="s2"), [recs[0]])
            with self.assertRaises(TypeError):
                dataset.preprocessed("dff", name2="x")


class LoadRawTests(unittest.TestCase):
    def test_a_recording_stored_per_channel(self):
        frame = _frame(duration=20.0)
        with tempfile.TemporaryDirectory() as root:
            _write_channels(root, REC, frame, start_time=3.0)
            # a recording whose label begins with this one's is another recording
            other = dataclasses.replace(REC, label="L2")
            _write_channels(root, other, _frame(seed=1, duration=10.0))
            raw = Dataset(root).load_raw(REC)
            self.assertEqual(len(Dataset(root).load_raw(other).data), 100)
        self.assertIsInstance(raw, Raw)
        # the channels are sorted by name, whatever the order of the files
        self.assertEqual(list(raw.data.columns), ["ctl", "sig"])
        for channel in ("sig", "ctl"):
            np.testing.assert_array_equal(
                raw.data[channel].to_numpy(), frame[channel].to_numpy()
            )
        self.assertIsInstance(raw.data.index, pd.TimedeltaIndex)
        self.assertEqual(raw.data.index.name, "time")
        np.testing.assert_allclose(
            raw.data.index.total_seconds(), 3.0 + np.arange(len(frame)) / FS, atol=1e-9
        )
        # what the attrs of the frame held are fields; the start time is
        # the first time of the index
        self.assertEqual(raw.data.attrs, {})
        self.assertEqual(raw.fs, FS)
        self.assertEqual(raw.id, REC)
        self.assertEqual(raw.types, {"sig": "signal", "ctl": "isosbestic"})
        self.assertEqual(raw.references, {"sig": "ctl", "ctl": None})
        self.assertEqual(raw.signals, ["sig"])
        self.assertEqual(raw.data.index[0].total_seconds(), 3.0)

    def test_a_recording_stored_as_one_parquet_file(self):
        frame = _frame(duration=20.0)
        with tempfile.TemporaryDirectory() as root:
            _write_parquet(root, REC, frame)
            raw = Dataset(root).load_raw(REC)
        self.assertIsInstance(raw, Raw)
        # stored as sig, ctl; loaded sorted by name
        self.assertEqual(list(frame.columns), ["sig", "ctl"])
        self.assertEqual(list(raw.data.columns), ["ctl", "sig"])
        np.testing.assert_array_equal(raw.data[["sig", "ctl"]].to_numpy(), frame.to_numpy())
        self.assertIsInstance(raw.data.index, pd.TimedeltaIndex)
        self.assertEqual(raw.data.index.name, "time")
        # what the JSON file beside it holds
        self.assertEqual(raw.data.attrs, {})
        self.assertEqual((raw.fs, raw.id), (FS, REC))
        self.assertEqual(raw.types, {"sig": "signal", "ctl": "isosbestic"})
        self.assertEqual(raw.references, {"sig": "ctl", "ctl": None})

    def test_a_parquet_file_whose_json_file_lacks_a_key_raises_with_the_file(self):
        frame = _frame(duration=20.0)
        with tempfile.TemporaryDirectory() as root:
            _write_parquet(root, REC, frame)
            meta_fn = Dataset(root).raw_path(REC, ext="json")
            meta = json.loads(meta_fn.read_text())
            for key in ("fs", "types", "references"):
                meta_fn.write_text(json.dumps({k: v for k, v in meta.items() if k != key}))
                with self.assertRaises(ValueError) as caught:
                    Dataset(root).load_raw(REC)
                self.assertIn(str(meta_fn), str(caught.exception))
                self.assertIn(key, str(caught.exception))

    def test_a_parquet_file_with_an_index_in_seconds(self):
        frame = _frame(duration=20.0)
        with tempfile.TemporaryDirectory() as root:
            _write_parquet(root, REC, frame.set_axis(frame.index.total_seconds()))
            raw = Dataset(root).load_raw(REC)
        self.assertIsInstance(raw.data.index, pd.TimedeltaIndex)
        self.assertEqual(raw.data.index.name, "time")
        pd.testing.assert_index_equal(raw.data.index, frame.index)

    def test_channels_of_different_lengths_are_cut_to_the_shortest(self):
        frame = _frame(duration=20.0)
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            _write_channels(root, REC, frame)
            with self.assertNoLogs("behapy.dataset", level=logging.WARNING):
                whole = dataset.load_raw(REC)
            np.save(dataset.raw_path(REC, "sig"), frame["sig"].to_numpy()[:187])
            with self.assertLogs("behapy.dataset", level=logging.WARNING) as log:
                raw = dataset.load_raw(REC)
        # one warning, with the recording and the length of each channel
        self.assertEqual(len(log.output), 1)
        for part in (STEM, "ctl: 200", "sig: 187", "187 samples"):
            self.assertIn(part, log.output[0])
        self.assertEqual(len(whole.data), 200)
        self.assertEqual(len(raw.data), 187)
        self.assertFalse(raw.data.isna().any().any())
        pd.testing.assert_frame_equal(raw.data, whole.data.iloc[:187])

    def test_no_raw_data_raises_with_the_path(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            with self.assertRaises(FileNotFoundError) as caught:
                dataset.load_raw(REC)
            self.assertIn(str(dataset.raw_path(REC)), str(caught.exception))
            # the files of another recording do not count
            _write_channels(root, dataclasses.replace(REC, label="L2"), _frame(duration=5.0))
            with self.assertRaises(FileNotFoundError):
                dataset.load_raw(REC)

    def test_channels_that_differ_in_rate_or_start_raise(self):
        with tempfile.TemporaryDirectory() as root:
            _write_channels(root, REC, _frame(duration=5.0))
            fn = Dataset(root).raw_path(REC, "ctl", "json")
            fn.write_text(json.dumps({"fs": FS * 2, "start_time": 0.0}))
            with self.assertRaisesRegex(ValueError, "Unequal sample frequencies.*" + STEM):
                Dataset(root).load_raw(REC)


class LoadEventsTests(unittest.TestCase):
    """load_events returns events frames: ``event_id`` is a level of
    the index, after ``onset``, and the rows are sorted by the index."""

    def test_the_events_of_one_run(self):
        right = dataclasses.replace(REC, label="R")
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            _write_events(root, REC)
            with self.assertNoLogs("behapy.dataset", level=logging.WARNING):
                events = dataset.load_events(REC)
            # two recordings of one run share the file
            pd.testing.assert_frame_equal(dataset.load_events(right), events)
            with self.assertRaises(TypeError):
                dataset.load_events(REC, subject="s1")
        self.assertEqual(list(events.index.names), ["onset", "event_id"])
        onset = events.index.get_level_values("onset")
        self.assertIsInstance(onset, pd.TimedeltaIndex)
        self.assertEqual(list(onset.total_seconds()), [10.0, 20.5, 31.0])
        self.assertEqual(list(events.index.get_level_values("event_id")), ["lp", "lp", "lp"])
        self.assertEqual(list(events.columns), ["duration"])
        check_events(events)

    def test_sorted_by_onset_and_type_with_the_other_columns(self):
        # the rows of the file are in no order, and two events of
        # different types share an onset
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            _write_events(
                root, REC, onsets=(31.0, 10.0, 20.5, 10.0), ids=["mag", "pel", "lp", "lp"], value=[1, 2, 3, 4]
            )
            with self.assertNoLogs("behapy.dataset", level=logging.WARNING):
                events = dataset.load_events(REC)
        rows = [(onset.total_seconds(), event_id) for onset, event_id in events.index]
        self.assertEqual(rows, [(10.0, "lp"), (10.0, "pel"), (20.5, "lp"), (31.0, "mag")])
        self.assertTrue(events.index.is_monotonic_increasing)
        self.assertTrue(events.index.is_unique)
        # every other column of the file is kept, with its event
        self.assertEqual(list(events.columns), ["duration", "value"])
        self.assertEqual(list(events["value"]), [4, 2, 3, 1])

    def test_events_that_share_onset_and_type_are_kept_with_a_warning(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            _write_events(
                root, REC, onsets=(10.0, 10.0, 20.5, 10.0, 31.0, 31.0), ids=["lp", "lp", "lp", "lp", "mag", "mag"],
                value=[1, 2, 3, 4, 5, 6],
            )
            with self.assertLogs("behapy.dataset", level=logging.WARNING) as log:
                events = dataset.load_events(REC)
            path = str(dataset.events_path(REC))
        # one warning for the file, with the number of such events
        self.assertEqual(len(log.output), 1)
        self.assertIn("5 events of", log.output[0])
        self.assertIn(path, log.output[0])
        self.assertIn("share their onset and event_id", log.output[0])
        # all of them are returned, in the order of the file among
        # themselves
        self.assertEqual(len(events), 6)
        self.assertFalse(events.index.is_unique)
        self.assertEqual(list(events["value"]), [1, 2, 4, 3, 5, 6])

    def test_a_file_without_event_id_raises_with_the_path(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            fn = dataset.events_path(REC)
            fn.parent.mkdir(parents=True)
            pd.DataFrame({"duration": 0.1}, index=pd.Index([1.0, 2.0], name="onset")).to_csv(fn)
            with self.assertRaises(ValueError) as caught:
                dataset.load_events(REC)
            self.assertIn(str(fn), str(caught.exception))
            self.assertIn("event_id", str(caught.exception))

    def test_the_events_of_every_raw_recording(self):
        recs = [
            RecordingId("s2", "a", "t", "1", "L"),
            REC,
            dataclasses.replace(REC, label="R"),
        ]
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            for rec in recs:
                _write_channels(root, rec, _frame(duration=5.0))
            _write_events(root, REC, onsets=(2.0, 1.0, 1.0), ids=["lp", "mag", "mag"])
            _write_events(root, recs[0], onsets=(3.0,))
            with self.assertLogs("behapy.dataset", level=logging.WARNING) as log:
                events = dataset.load_events()
            one = dataset.load_events(subject="s1", label="R")
            run = dataset.load_events(REC)
        # the file of a run with two recordings is read once: one warning
        self.assertEqual(len(log.output), 1)
        self.assertIn("2 events of", log.output[0])
        self.assertEqual(list(events.index.names), [*LEVELS, "onset", "event_id"])
        check_events(events)
        self.assertEqual(
            list(events.index.droplevel(["onset", "event_id"]).unique()),
            [dataclasses.astuple(rec) for rec in sorted(recs)],
        )
        self.assertEqual(len(events), 3 + 3 + 1)
        self.assertEqual(list(events.columns), ["duration"])
        self.assertTrue(events.index.is_monotonic_increasing)
        # each recording has the events of its run, as load_events(rec)
        for rec in recs[1:]:
            pd.testing.assert_frame_equal(events.loc[dataclasses.astuple(rec)], run)
        self.assertEqual(
            list(one.index.droplevel(["onset", "event_id"]).unique()), [("s1", "a", "t", "1", "R")]
        )

    def test_missing_files_raise_with_the_path(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            with self.assertRaises(FileNotFoundError) as caught:
                dataset.load_events(REC)
            self.assertIn(str(dataset.events_path(REC)), str(caught.exception))
            # no raw recording at all, or none that the filters select
            with self.assertRaises(FileNotFoundError) as caught:
                dataset.load_events()
            self.assertIn(str(Path(root) / "rawdata"), str(caught.exception))
            _write_channels(root, REC, _frame(duration=5.0))
            with self.assertRaises(FileNotFoundError):
                dataset.load_events(subject="s9")
            # a raw recording without an events file
            with self.assertRaises(FileNotFoundError) as caught:
                dataset.load_events()
            self.assertIn(str(dataset.events_path(REC)), str(caught.exception))


class ReservedNameTests(unittest.TestCase):
    """derivatives/preprocess holds the hand-made inputs to preprocessing
    and is not a derivative."""

    def test_derivatives_lists_folders_with_preprocessed_data_only(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            dataset.preprocess(REC, "dff")
            # the folder of another tool, without fp files
            tool = Path(root) / "derivatives/dlc/sub-s1/ses-a"
            tool.mkdir(parents=True)
            (tool / "tracking.parquet").write_bytes(b"")
            (Path(root) / "derivatives/notes.txt").write_text("x")
            self.assertTrue(dataset.rejections_path(REC).exists())
            self.assertEqual(
                sorted(p.name for p in (Path(root) / "derivatives").iterdir()),
                ["dff", "dlc", "notes.txt", "preprocess"],
            )
            self.assertEqual(dataset.derivatives(), ["dff"])
            # not even when somebody put fp files there
            stray = Path(root) / "derivatives/preprocess/sub-s1/ses-a/fp"
            stray.mkdir()
            (stray / f"{STEM}.parquet").write_bytes(b"")
            self.assertEqual(dataset.derivatives(), ["dff"])

    def test_the_name_raises_however_it_is_given(self):
        with tempfile.TemporaryDirectory() as root:
            _project(root)
            before = _files(root)
            given = Dataset(root)
            by_argument = Dataset(root, derivative="preprocess")
            calls = {
                "preprocess": lambda d, *name: d.preprocess(REC, *name),
                "preprocessed": lambda d, *name: d.preprocessed(*name),
                "load_preprocessed": lambda d, *name: d.load_preprocessed(REC, *name),
                "derivative": lambda d, *name: d.derivative(*name),
            }
            for method, call in calls.items():
                with self.subTest(method=method, given="name"):
                    with self.assertRaisesRegex(ValueError, "reserved"):
                        call(given, "preprocess")
                with self.subTest(method=method, given="argument of Dataset"):
                    with self.assertRaisesRegex(ValueError, "reserved"):
                        call(by_argument)
            self.assertEqual(_files(root), before)
            _write_config(root, {**SEQUENTIAL, "default_derivative": "preprocess"})
            before = _files(root)
            for method, call in calls.items():
                with self.subTest(method=method, given="config"):
                    with self.assertRaisesRegex(ValueError, "reserved"):
                        call(Dataset(root))
            with self.assertRaisesRegex(ValueError, "reserved"):
                Dataset(root).default_derivative
            self.assertEqual(_files(root), before)

    def test_a_name_that_is_no_folder_name_raises(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            for name in ("", "a/b", "..", ".", 3):
                with self.assertRaises(ValueError, msg=repr(name)):
                    dataset.preprocess(REC, name)
            _write_config(root, {**SEQUENTIAL, "default_derivative": 3})
            with self.assertRaisesRegex(ValueError, "default_derivative"):
                dataset.preprocessed()
            self.assertFalse((Path(root).parent / "sub-s1").exists())


class DefaultDerivativeTests(unittest.TestCase):
    def _two_derivatives(self, root, names=("one", "two")):
        dataset = _project(root)
        for name in names:
            self.assertIs(dataset.preprocess(REC, name), PreprocessStatus.WRITTEN)
        return dataset

    def test_the_argument_then_the_config_and_a_given_name_first(self):
        with tempfile.TemporaryDirectory() as root:
            self._two_derivatives(root, ("one", "two", "three"))
            _write_config(root, {**SEQUENTIAL, "default_derivative": "two"})
            # the config
            from_config = Dataset(root)
            self.assertEqual(from_config.default_derivative, "two")
            self.assertEqual(
                from_config.preprocessed_path(REC), from_config.preprocessed_path(REC, "two")
            )
            # the argument wins over the config
            by_argument = Dataset(root, derivative="one")
            self.assertEqual(by_argument.default_derivative, "one")
            # a name that is given wins over both
            self.assertEqual(
                by_argument.preprocessed_path(REC, "three"),
                Path(root) / f"derivatives/three/sub-s1/ses-a/fp/{STEM}.parquet",
            )
            for dataset, name in ((from_config, "two"), (by_argument, "one")):
                expected = Dataset(root).load_preprocessed(REC, name)
                pd.testing.assert_frame_equal(dataset.load_preprocessed(REC).data, expected.data)
                self.assertEqual(dataset.preprocessed(), [REC])
                self.assertEqual(dataset.derivative().name, name)
                pd.testing.assert_series_equal(
                    dataset.derivative().dff("sig").droplevel(list(LEVELS)),
                    expected["sig"]["dff"],
                )
                # preprocess writes into the default derivative
                self.assertIs(dataset.preprocess(REC), PreprocessStatus.EXISTS)
            # a derivative that the default names need not exist yet
            new = Dataset(root, derivative="four")
            self.assertEqual(new.preprocessed(), [])
            self.assertIs(new.preprocess(REC), PreprocessStatus.WRITTEN)
            self.assertTrue(new.preprocessed_path(REC, "four").exists())

    def test_without_a_name_the_call_raises_and_lists_the_derivatives(self):
        for names in (("one", "two"), ("one",), ()):
            with self.subTest(derivatives=names), tempfile.TemporaryDirectory() as root:
                dataset = self._two_derivatives(root, names)
                before = _files(root)
                listed = ", ".join(names) if names else "none"
                calls = (
                    lambda: dataset.preprocess(REC),
                    lambda: dataset.preprocess(REC, overwrite=True),
                    lambda: dataset.preprocessed(),
                    lambda: dataset.load_preprocessed(REC),
                    lambda: dataset.derivative(),
                    lambda: dataset.preprocessed_path(REC),
                    lambda: dataset.default_derivative,
                )
                for call in calls:
                    with self.assertRaises(ValueError) as caught:
                        call()
                    message = str(caught.exception)
                    self.assertIn("No derivative is named", message)
                    self.assertTrue(message.endswith(f": {listed}."), message)
                # the one derivative of a project is not taken, and
                # nothing was written
                self.assertEqual(_files(root), before)

    def test_the_key_of_the_config(self):
        self.assertIn("default_derivative", PreprocessConfig().to_dict())
        self.assertIsNone(PreprocessConfig().default_derivative)
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            _write_config(root, {**SEQUENTIAL, "default_derivative": "dff"})
            with self.assertNoLogs("behapy", level=logging.WARNING):
                loaded = dataset.load_config()
            self.assertEqual(loaded.default_derivative, "dff")
            # a config without the key is saved with the key as null
            _write_config(root)
            loaded = dataset.load_config()
            self.assertIsNone(loaded.default_derivative)
            dataset.save_config(loaded)
            with open(dataset.config_path()) as f:
                saved = json.load(f)
            self.assertIn("default_derivative", saved)
            self.assertIsNone(saved["default_derivative"])
            self.assertEqual(saved, loaded.to_dict())


class PreprocessTests(unittest.TestCase):
    def test_status(self):
        self.assertEqual(
            [s.name for s in PreprocessStatus],
            ["WRITTEN", "EXISTS", "NO_REJECTIONS_FILE", "OLD_FORMAT"],
        )
        # only WRITTEN is true, as the True that preprocess returned
        self.assertEqual([bool(s) for s in PreprocessStatus], [True, False, False, False])

    def test_what_it_returns_and_writes(self):
        for store in (_write_parquet, _write_channels):
            with self.subTest(store=store.__name__), tempfile.TemporaryDirectory() as root:
                dataset = _project(root, store=store, rejections=False)
                before = _files(root)
                # no rejections file: nothing is written, with overwrite too
                for overwrite in (False, True):
                    with self.assertLogs("behapy.dataset", level=logging.WARNING):
                        status = dataset.preprocess(REC, "dff", overwrite=overwrite)
                    self.assertIs(status, PreprocessStatus.NO_REJECTIONS_FILE)
                    self.assertEqual(_files(root), before)
                dataset.save_rejections(REC, IntervalTree.from_tuples([(50.0, 53.0)]))
                before = _files(root)
                self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)
                stored = _files(root)
                self.assertEqual(
                    sorted(set(stored) - set(before)),
                    [
                        "derivatives/dff/dataset_description.json",
                        f"derivatives/dff/sub-s1/ses-a/fp/{STEM}.json",
                        f"derivatives/dff/sub-s1/ses-a/fp/{STEM}.parquet",
                    ],
                )
                # a stored result: nothing is written without overwrite
                with self.assertLogs("behapy.dataset", level=logging.INFO) as log:
                    self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.EXISTS)
                self.assertIn("already exists in derivative dff", log.output[-1])
                self.assertEqual(_files(root), stored)
                # the check for a stored result comes first
                dataset.rejections_path(REC).unlink()
                self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.EXISTS)
                self.assertIs(
                    dataset.preprocess(REC, "dff", overwrite=True),
                    PreprocessStatus.NO_REJECTIONS_FILE,
                )
                # with overwrite it is written again, with the same content
                dataset.save_rejections(REC, IntervalTree.from_tuples([(50.0, 53.0)]))
                self.assertIs(
                    dataset.preprocess(REC, "dff", overwrite=True), PreprocessStatus.WRITTEN
                )
                self.assertEqual(_files(root), stored)

    def test_what_changed_since_it_was_stored(self):
        with tempfile.TemporaryDirectory() as root:
            other = RecordingId("s2", "a", "t", "1", "L")
            dataset = _project(root, (REC, other))
            dataset.preprocess(REC, "dff")
            self.assertEqual(dataset.preprocessed_is_stale(REC, "dff"), [])
            # the rejected intervals
            dataset.save_rejections(REC, IntervalTree.from_tuples([(50.0, 53.0), (80.0, 81.0)]))
            self.assertEqual(dataset.preprocessed_is_stale(REC, "dff"), ["rejections"])
            # and the settings of the recording
            dataset.save_overrides(REC, {"joint": {"gap_step_kind": "keep"}})
            self.assertEqual(dataset.preprocessed_is_stale(REC, "dff"), ["config", "rejections"])
            # back as they were: up to date again, whatever the times of
            # the files
            dataset.save_rejections(REC, IntervalTree.from_tuples([(50.0, 53.0)]))
            dataset.save_overrides(REC, {})
            self.assertEqual(dataset.preprocessed_is_stale(REC, "dff"), [])
            # the config of the project
            config = dataset.load_config().to_dict()
            dataset.save_config(PreprocessConfig.from_dict({**config, "downsample_factor": 2}))
            self.assertEqual(dataset.preprocessed_is_stale(REC, "dff"), ["config"])
            dataset.save_config(PreprocessConfig.from_dict(config))
            # no rejections file now
            dataset.rejections_path(REC).unlink()
            self.assertEqual(dataset.preprocessed_is_stale(REC, "dff"), ["rejections"])
            dataset.save_rejections(REC, IntervalTree.from_tuples([(50.0, 53.0)]))
            # a result stored by an earlier version does not hold its
            # intervals: the rejections file written after it counts as
            # a change
            meta_fn = dataset.preprocessed_path(REC, "dff", "json")
            meta = json.loads(meta_fn.read_text())
            del meta["rejections"]
            meta_fn.write_text(json.dumps(meta))
            stored = meta_fn.stat().st_mtime
            rejections = dataset.rejections_path(REC)
            os.utime(rejections, (stored - 10, stored - 10))
            self.assertEqual(dataset.preprocessed_is_stale(REC, "dff"), [])
            os.utime(rejections, (stored + 10, stored + 10))
            self.assertEqual(dataset.preprocessed_is_stale(REC, "dff"), ["rejections"])
            # a recording that is not stored, and the default derivative
            with self.assertRaises(FileNotFoundError):
                dataset.preprocessed_is_stale(other, "dff")
            with self.assertRaises(ValueError):
                dataset.preprocessed_is_stale(REC)
            self.assertEqual(Dataset(root, derivative="dff").preprocessed_is_stale(REC), ["rejections"])

    def test_the_stored_result_is_the_recording_normalised(self):
        for store in (_write_parquet, _write_channels):
            with self.subTest(store=store.__name__), tempfile.TemporaryDirectory() as root:
                dataset = _project(root, store=store)
                dataset.preprocess(REC, "dff")
                pre = dataset.load_preprocessed(REC, "dff")
                raw = dataset.load_raw(REC)
                expected = fp.normalise(
                    fp.reject(raw, dataset.load_rejections(REC)), dataset.load_config()
                )
                meta_bytes = dataset.preprocessed_path(REC, "dff", "json").read_bytes()
                stored = pd.read_parquet(dataset.preprocessed_path(REC, "dff"))
                config = dataset.load_config()
                fingerprint = dataset.raw_fingerprint(REC)
            meta = json.loads(meta_bytes)
            # what is loaded is what normalise returned: the samples and
            # every field
            self.assertIsInstance(pre, Preprocessed)
            pd.testing.assert_frame_equal(pre.data, expected.data, check_freq=False)
            self.assertEqual(pre.data.attrs, {})
            self.assertEqual(pre.fs, expected.fs)
            self.assertEqual(pre.fits, expected.fits)
            self.assertEqual(pre.types, expected.types)
            self.assertEqual(pre.references, expected.references)
            self.assertEqual((pre.id, expected.id), (REC, REC))
            self.assertEqual(pre.config, expected.config)
            self.assertEqual(pre.config, json.loads(json.dumps(config.to_dict())))
            self.assertEqual(pre.config["downsample_factor"], 1)
            self.assertEqual(pre.fits["sig"]["method"], "sequential")
            # the stored columns: (signal, quantity), in the order of
            # QUANTITIES, and no z
            self.assertEqual(list(stored.columns.names), ["signal", "quantity"])
            self.assertEqual(
                list(stored.columns),
                [("sig", q) for q in
                 ("dff", "raw", "baseline", "control_raw", "control_baseline")],
            )
            self.assertEqual(
                [q for q in QUANTITIES if ("sig", q) in stored.columns],
                list(stored["sig"].columns),
            )
            self.assertNotIn("z", stored.columns.get_level_values("quantity"))
            self.assertEqual(stored.index.name, "time")
            # the JSON file beside them
            self.assertEqual(
                list(meta),
                ["format_version", "behapy_version", "id", "fs", "n_samples", "duration_s",
                 "n_valid", "types", "references", "fits", "config", "rejections", "raw"],
            )
            self.assertEqual(meta["format_version"], FORMAT_VERSION)
            self.assertEqual(FORMAT_VERSION, 2)
            self.assertEqual(meta["behapy_version"], behapy.__version__)
            self.assertEqual(meta["id"], dataclasses.asdict(REC))
            self.assertEqual(meta["fs"], FS)
            self.assertEqual(meta["n_samples"], 2000)
            self.assertEqual(meta["duration_s"], 2000 / FS)
            self.assertEqual(int(pre["sig"]["dff"].isna().sum()), 31)
            self.assertEqual(meta["n_valid"], {"sig": 2000 - 31})
            self.assertEqual(meta["types"], pre.types)
            self.assertEqual(meta["references"], pre.references)
            self.assertEqual(meta["fits"], pre.fits)
            self.assertEqual(meta["config"], pre.config)
            self.assertEqual(meta["rejections"], [[50.0, 53.0]])
            # the fingerprint of the raw files it read
            self.assertEqual(meta["raw"], fingerprint)
            self.assertEqual(len(fingerprint), 64)
            self.assertNotIn(b"\r", meta_bytes)
            self.assertNotIn("root", meta)

    def test_the_raw_control_is_stored_also_where_the_method_does_not_use_it(self):
        config = {"downsample_factor": 1, "normalisation": {"isosbestic": "debleach"}}
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            _write_config(root, config)
            dataset.preprocess(REC, "dff")
            pre = dataset.load_preprocessed(REC, "dff")
            raw = dataset.load_raw(REC)
        self.assertEqual(pre.fits["sig"]["method"], "debleach")
        self.assertIsNone(pre.fits["sig"]["channels"]["control"])
        self.assertEqual(list(pre["sig"].columns), ["dff", "raw", "baseline", "control_raw"])
        # the reference channel as it was normalised: rejected samples are NaN
        rejected = pre["sig"]["raw"].isna()
        self.assertEqual(int(rejected.sum()), 31)
        np.testing.assert_array_equal(
            pre["sig"]["control_raw"][~rejected].to_numpy(),
            raw.data["ctl"][~rejected.to_numpy()].to_numpy(),
        )
        self.assertEqual(pre.references, {"sig": "ctl", "ctl": None})
        self.assertEqual(pre.types, {"sig": "signal", "ctl": "isosbestic"})

    def test_settings_of_one_recording_change_its_result_and_no_other(self):
        recs = [REC, RecordingId("s2", "a", "t", "1", "L")]
        joint = {"downsample_factor": 1, "joint": {"n_starts": 1, "gap_step_s": 20.0}}
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            for i, rec in enumerate(recs):
                _write_parquet(root, rec, _frame(seed=i, duration=400.0))
                dataset.save_rejections(rec, IntervalTree())
            _write_config(root, joint)
            for rec in recs:
                self.assertEqual(dataset.load_overrides(rec), {})
                self.assertIs(dataset.preprocess(rec, "config"), PreprocessStatus.WRITTEN)
            dataset.save_overrides(REC, {"joint": {"reference_window": (200.0, 350.0)}})
            self.assertEqual(
                dataset.load_overrides(REC), {"joint": {"reference_window": [200.0, 350.0]}}
            )
            self.assertEqual(dataset.load_overrides(recs[1]), {})
            for rec in recs:
                self.assertIs(dataset.preprocess(rec, "settings"), PreprocessStatus.WRITTEN)
            stored = {
                (name, rec): dataset.load_preprocessed(rec, name)
                for name in ("config", "settings")
                for rec in recs
            }
            same = [
                dataset.preprocessed_path(recs[1], name, ext).read_bytes()
                for ext in ("parquet", "json")
                for name in ("config", "settings")
            ]
        reference = {
            key: pre.fits["sig"]["diagnostics"]["reference"]
            for key, pre in stored.items()
        }
        # the settings of the recording replace keys of the section of the
        # config and keep its other keys
        expected = PreprocessConfig.from_dict(joint).to_dict()["joint"]
        for key, pre in stored.items():
            settings = pre.fits["sig"]["settings"]
            if key == ("settings", REC):
                self.assertEqual(
                    settings, {**expected, "reference_window": [200.0, 350.0]}
                )
            else:
                self.assertEqual(settings, expected)
            # the config that was applied, with the settings of the
            # recording in it
            self.assertEqual(pre.config["joint"], settings)
            self.assertEqual((settings["n_starts"], settings["gap_step_s"]), (1, 20.0))
        self.assertEqual(reference[("config", REC)]["rule"], "first")
        self.assertEqual(reference[("settings", REC)]["rule"], "window")
        self.assertEqual(
            (reference[("settings", REC)]["start"], reference[("settings", REC)]["end"]),
            (200.0, 350.0),
        )
        self.assertFalse(
            np.allclose(
                stored[("config", REC)]["sig"]["dff"],
                stored[("settings", REC)]["sig"]["dff"],
            )
        )
        # the other recording is stored as before, byte for byte
        self.assertEqual(same[0], same[1])
        self.assertEqual(same[2], same[3])


class NormaliseTests(unittest.TestCase):
    """``normalise``, the preview that stores nothing, and ``effective_config``."""

    METHODS = {
        "joint": {"downsample_factor": 1, "normalisation": {"isosbestic": "joint"},
                  "joint": {"n_starts": 1}},
        "sequential": SEQUENTIAL,
        "debleach": {"downsample_factor": 1, "normalisation": {"isosbestic": "debleach"}},
        # filters short enough for the recording downsampled by 2
        "detrend": {"downsample_factor": 1, "normalisation": {"isosbestic": "detrend"},
                    "detrend": {"hp_numtaps": 101, "lp_numtaps": 101}},
    }
    # settings of the recording: its own factor, window and steps at
    # rejected intervals
    SETTINGS = {"downsample_factor": 2,
                "joint": {"reference_window": [100.0, 200.0], "gap_step_s": 2.0,
                          "gap_step_kind": "keep"}}

    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)

    def assert_same(self, previewed, stored):
        """Equal to the last bit: the samples and every field."""
        pd.testing.assert_frame_equal(previewed.data, stored.data, check_exact=True)
        for field in ("fs", "fits", "types", "references", "id", "config"):
            self.assertEqual(getattr(previewed, field), getattr(stored, field), field)

    def _project(self, root, config, store=_write_parquet):
        dataset = Dataset(root)
        store(root, REC, _frame(duration=400.0))
        dataset.save_rejections(REC, IntervalTree.from_tuples([(50.0, 53.0)]))
        _write_config(root, config)
        return dataset

    def test_what_preprocess_stores_for_each_method(self):
        for method, config in self.METHODS.items():
            for store in (_write_parquet, _write_channels):
                with self.subTest(method=method, store=store.__name__), \
                        tempfile.TemporaryDirectory() as root:
                    dataset = self._project(root, config, store)
                    before = _files(root)
                    previewed = dataset.normalise(REC)
                    # nothing is written
                    self.assertEqual(_files(root), before)
                    self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)
                    self.assert_same(previewed, dataset.load_preprocessed(REC, "dff"))
                    self.assertEqual(previewed.fits["sig"]["method"], method)
                    # with a settings file
                    dataset.save_overrides(REC, self.SETTINGS)
                    with_settings = dataset.normalise(REC)
                    self.assertIs(
                        dataset.preprocess(REC, "dff", overwrite=True),
                        PreprocessStatus.WRITTEN,
                    )
                    self.assert_same(with_settings, dataset.load_preprocessed(REC, "dff"))
                    self.assertEqual(with_settings.fs, FS / 2)
                    if method == "joint":
                        reference = with_settings.fits["sig"]["diagnostics"]["reference"]
                        self.assertEqual((reference["start"], reference["end"]), (100.0, 200.0))

    def test_intervals_and_settings_that_are_not_saved(self):
        intervals = IntervalTree.from_tuples([(10.0, 20.0), (15.0, 30.0)])
        with tempfile.TemporaryDirectory() as root:
            dataset = self._project(root, self.METHODS["joint"])
            before = _files(root)
            previewed = dataset.normalise(REC, intervals=intervals, overrides=self.SETTINGS)
            self.assertEqual(_files(root), before)
            # the tree that was given is not changed
            self.assertEqual(len(intervals), 2)
            # saved, preprocess stores the same
            dataset.save_rejections(REC, intervals.copy())
            dataset.save_overrides(REC, self.SETTINGS)
            dataset.preprocess(REC, "dff")
            self.assert_same(previewed, dataset.load_preprocessed(REC, "dff"))
            # settings given stand for the file, which is not read: {} is
            # the config of the project
            project = dataset.normalise(REC, overrides={})
            self.assertEqual(project.fs, FS)
            self.assertIsNone(project.config["joint"]["reference_window"])
            # and no intervals, nothing rejected
            self.assertFalse(
                dataset.normalise(REC, intervals=IntervalTree())["sig"]["dff"].isna().any()
            )

    def test_a_recording_without_a_rejections_file(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, rejections=False)
            before = _files(root)
            logging.disable(logging.NOTSET)
            with self.assertLogs("behapy.dataset", level=logging.WARNING) as log:
                previewed = dataset.normalise(REC)
            self.assertIn("no rejections file", log.output[0])
            self.assertIn("preprocess does not process it", log.output[0])
            self.assertEqual(_files(root), before)
            self.assertFalse(previewed["sig"]["dff"].isna().any())
            self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.NO_REJECTIONS_FILE)

    def test_effective_config(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            project = dataset.load_config()
            self.assertEqual(dataset.effective_config(REC), project)
            dataset.save_overrides(REC, self.SETTINGS)
            expected = project.with_overrides(self.SETTINGS)
            self.assertEqual(dataset.effective_config(REC), expected)
            self.assertEqual(dataset.effective_config(REC).downsample_factor, 2)
            self.assertEqual(dataset.effective_config(REC).joint.n_starts, project.joint.n_starts)
            # what preprocess applied
            dataset.preprocess(REC, "dff")
            self.assertEqual(
                dataset.load_preprocessed(REC, "dff").config,
                json.loads(json.dumps(expected.to_dict())),
            )
            # settings given stand for the file
            self.assertEqual(dataset.effective_config(REC, overrides={}), project)
            self.assertEqual(
                dataset.effective_config(REC, overrides={"joint": {"n_starts": 3}}).joint.n_starts,
                3,
            )
            # settings that the file could not hold raise
            for refused, named in (
                ({"default_derivative": "x"}, "default_derivative"),
                ({"joint": {"n_start": 3}}, "joint.n_start"),
            ):
                with self.assertRaisesRegex(ValueError, named):
                    dataset.effective_config(REC, overrides=refused)
                with self.assertRaisesRegex(ValueError, named):
                    dataset.normalise(REC, overrides=refused)
            # a file that does not load raises with its name
            dataset.overrides_path(REC).write_text('{"joint": {"step": 20}}')
            for call in (dataset.effective_config, dataset.normalise):
                with self.assertRaisesRegex(ValueError, "joint.step") as caught:
                    call(REC)
                self.assertIn(str(dataset.overrides_path(REC)), str(caught.exception))
            # and so does a project config that does not load
            _write_config(root, {"downsample": {"factor": 1}})
            with self.assertRaisesRegex(ValueError, "behapy convert"):
                dataset.effective_config(REC, overrides={})

    def test_a_settings_file_of_an_earlier_version(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            old = dataset.rejections_path(REC).with_name(f"{STEM}_joint-settings.json")
            old.write_text('{"fixed_steps": [100.0]}')
            # refused where the settings file is read, as preprocess refuses it
            for call in (dataset.effective_config, dataset.normalise):
                with self.assertRaisesRegex(ValueError, "behapy convert") as caught:
                    call(REC)
                self.assertIn(str(old), str(caught.exception))
            # settings given do not read the files
            self.assertEqual(
                dataset.effective_config(REC, overrides={}), dataset.load_config()
            )


class LoadPreprocessedTests(unittest.TestCase):
    def test_a_recording_that_is_not_in_the_derivative_raises_with_the_path(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            dataset.preprocess(REC, "dff")
            missing = dataclasses.replace(REC, label="R")
            for rec, name in ((missing, "dff"), (REC, "other")):
                with self.assertRaises(FileNotFoundError) as caught:
                    dataset.load_preprocessed(rec, name)
                self.assertIn(str(dataset.preprocessed_path(rec, name)), str(caught.exception))

    def test_a_json_file_that_holds_another_recording_raises(self):
        other = RecordingId("s2", "a", "t", "1", "L")
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, [REC, other])
            for rec in (REC, other):
                dataset.preprocess(rec, "dff")
            meta_fn = dataset.preprocessed_path(REC, "dff", "json")
            meta_fn.write_bytes(dataset.preprocessed_path(other, "dff", "json").read_bytes())
            for call in (
                lambda: dataset.load_preprocessed(REC, "dff"),
                lambda: dataset.derivative("dff"),
            ):
                with self.assertRaises(ValueError) as caught:
                    call()
                self.assertNotIsInstance(caught.exception, OldFormatError)
                for part in (str(meta_fn), str(other), str(REC)):
                    self.assertIn(part, str(caught.exception))
            # the other recording loads
            self.assertEqual(dataset.load_preprocessed(other, "dff").id, other)

    def test_a_derivative_without_some_recordings(self):
        recs = [REC, RecordingId("s2", "a", "t", "1", "L"), RecordingId("s3", "b", "t", "1", "L")]
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, recs)
            for rec in recs:
                dataset.preprocess(rec, "dff")
                _write_events(root, rec)
            der = dataset.derivative("dff")
            without = der.without(subject="s2", session=["b", "nothing"])
            self.assertIsInstance(without, Derivative)
            self.assertIs(without.dataset, dataset)
            self.assertEqual(without.name, "dff")
            # the recordings and the events of the others, as a filter keeps them
            kept = dataset.derivative("dff", subject="s1")
            pd.testing.assert_frame_equal(without.recordings, kept.recordings)
            pd.testing.assert_frame_equal(without.events, kept.events)
            pd.testing.assert_series_equal(without.dff("sig"), kept.dff("sig"))
            # the derivative itself is as it was
            self.assertEqual(len(der.recordings), 3)
            # nothing left out, and every one
            pd.testing.assert_frame_equal(der.without(task="x").recordings, der.recordings)
            self.assertEqual(len(der.without(task="t").recordings), 0)
            self.assertEqual(len(der.without(task="t").events), 0)
            for bad in ({"colour": "x"}, {"subject": 1}, {"subject": ["s1", None]}):
                with self.subTest(bad=bad), self.assertRaises(TypeError):
                    der.without(**bad)

    def test_the_state_of_a_derivative_changes_with_what_it_reads(self):
        other = RecordingId("s2", "a", "t", "1", "L")
        third = RecordingId("s3", "a", "t", "1", "L")

        def later(fn):
            st = os.stat(fn)
            os.utime(fn, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))

        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, [REC, other, third])
            for rec in (REC, other):
                dataset.preprocess(rec, "dff")
            _write_events(root, REC)
            # a stat of each file, not a read
            with mock.patch.object(pd, "read_csv", side_effect=AssertionError("read")), \
                    mock.patch.object(pd, "read_parquet", side_effect=AssertionError("read")), \
                    mock.patch.object(json, "load", side_effect=AssertionError("read")):
                state = dataset.derivative_state("dff")
            self.assertEqual(dataset.derivative_state("dff"), state)
            self.assertEqual(Dataset(root).derivative_state("dff"), state)
            changes = {
                "events file touched": lambda: later(dataset.events_path(REC)),
                "events file written": lambda: _write_events(root, other),
                "rejections rewritten": lambda: dataset.save_rejections(
                    REC, IntervalTree.from_tuples([(50.0, 53.0), (60.0, 61.0)])
                ),
                "rejections removed": lambda: dataset.rejections_path(other).unlink(),
                "config touched": lambda: later(dataset.config_path()),
                "json touched": lambda: later(dataset.preprocessed_path(REC, "dff", "json")),
                "samples touched": lambda: later(dataset.preprocessed_path(other, "dff")),
                "recording added": lambda: dataset.preprocess(third, "dff"),
            }
            for what, change in changes.items():
                with self.subTest(what):
                    change()
                    now = dataset.derivative_state("dff")
                    self.assertNotEqual(now, state)
                    self.assertEqual(dataset.derivative_state("dff"), now)
                    state = now
            # what another derivative, a raw file or an analysis holds does not count
            dataset.preprocess(REC, "other")
            later(dataset.raw_path(REC))
            self.assertEqual(dataset.derivative_state("dff"), state)
            self.assertNotEqual(dataset.derivative_state("other"), state)

    def test_derivative_returns_a_derivative(self):
        recs = [RecordingId("s2", "a", "t", "1", "L"), REC]
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, recs)
            for rec in recs:
                dataset.preprocess(rec, "dff")
            _write_events(root, REC)
            _write_events(root, recs[0], onsets=(5.0,))
            with mock.patch.object(pd, "read_parquet", side_effect=AssertionError("read")):
                # the table of the recordings comes from the JSON files
                der = dataset.derivative("dff")
            one = dataset.load_preprocessed(REC, "dff")
            only = dataset.derivative("dff", subject="s2")
            dff, z = der.dff("sig"), der.z("sig")
            loaded, raw = der.load(REC), der.raw(REC)
            expected_raw = dataset.load_raw(REC)
            only_dff = only.dff("sig")
        self.assertIsInstance(der, Derivative)
        self.assertIs(der.dataset, dataset)
        self.assertEqual(der.name, "dff")
        # one row per recording and signal, sorted
        self.assertEqual(list(der.recordings.index.names), [*LEVELS, "signal"])
        self.assertEqual(
            list(der.recordings.index),
            [dataclasses.astuple(rec) + ("sig",) for rec in sorted(recs)],
        )
        self.assertEqual(
            list(der.recordings.columns),
            ["fs", "method", "zero_level", "control", "control_type", "n_samples",
             "duration_s", "n_valid", "behapy_version"],
        )
        for _, row in der.recordings.iterrows():
            self.assertEqual(
                tuple(row),
                (FS, "sequential", "regression", "ctl", "isosbestic", 2000, 200.0, 1969,
                 behapy.__version__),
            )
        self.assertEqual(der.signals, ["sig"])
        self.assertEqual(der.fs("sig"), FS)
        # dff and z: one Series for all recordings, in their order
        for series, name in ((dff, "dff"), (z, "z")):
            self.assertIsInstance(series, pd.Series)
            self.assertEqual(series.name, name)
            self.assertEqual(list(series.index.names), [*LEVELS, "time"])
            self.assertEqual(
                list(dict.fromkeys(series.index.droplevel("time"))),
                [dataclasses.astuple(rec) for rec in sorted(recs)],
            )
            self.assertEqual(len(series), 2 * 2000)
        pd.testing.assert_series_equal(
            dff.loc[dataclasses.astuple(REC)], one["sig"]["dff"], check_freq=False
        )
        pd.testing.assert_series_equal(
            z.loc[dataclasses.astuple(REC)], one.z("sig"), check_freq=False
        )
        # each recording has its own z-score
        of_rec = one["sig"]["dff"]
        np.testing.assert_array_equal(
            one.z("sig").to_numpy(), ((of_rec - of_rec.mean()) / of_rec.std()).to_numpy()
        )
        # one recording, and its raw recording
        pd.testing.assert_frame_equal(loaded.data, one.data)
        self.assertEqual(loaded.fits, one.fits)
        pd.testing.assert_frame_equal(raw.data, expected_raw.data)
        self.assertEqual((raw.fs, raw.id), (expected_raw.fs, REC))
        # the events, in the form of load_events
        self.assertEqual(list(der.events.index.names), [*LEVELS, "onset", "event_id"])
        self.assertEqual(list(der.events.columns), ["duration"])
        check_events(der.events)
        self.assertEqual(len(der.events), 3 + 1)
        # the filters select recordings
        self.assertEqual(len(only.recordings), 1)
        self.assertEqual(only_dff.index.get_level_values("subject").unique().tolist(), ["s2"])
        # a signal that no recording has
        for call in (der.dff, der.z, der.fs):
            with self.assertRaisesRegex(KeyError, r"signal 'other'.*\['sig'\]"):
                call("other")
        self.assertIn("2 recordings", repr(der))

    def test_recordings_normalised_with_different_methods(self):
        recs = [REC, RecordingId("s2", "a", "t", "1", "L"), RecordingId("s3", "a", "t", "1", "L")]
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, recs)
            dataset.preprocess(recs[0], "dff")
            dataset.preprocess(recs[1], "dff")
            _write_config(
                root, {"downsample_factor": 1, "normalisation": {"isosbestic": "debleach"}}
            )
            dataset.preprocess(recs[2], "dff")
            der = dataset.derivative("dff")
            self.assertEqual(
                list(der.recordings["method"]), ["sequential", "sequential", "debleach"]
            )
            self.assertEqual(
                [None if pd.isna(c) else c for c in der.recordings["control"]],
                ["ctl", "ctl", None],
            )
            for call, name in ((der.dff, "dff"), (der.z, "z")):
                with self.assertRaises(ValueError) as caught:
                    call("sig")
                # the methods, and how many recordings have each
                for part in ("different methods", "debleach: 1", "sequential: 2",
                             "mixed_methods='allow'"):
                    self.assertIn(part, str(caught.exception))
                with self.assertRaises(ValueError):
                    call("sig", mixed_methods="raise")
                both = call("sig", mixed_methods="allow")
                self.assertEqual(both.name, name)
                self.assertEqual(len(both), 3 * 2000)
                self.assertEqual(
                    both.index.get_level_values("subject").unique().tolist(),
                    ["s1", "s2", "s3"],
                )
                for other in ("ignore", True, None):
                    with self.assertRaisesRegex(ValueError, "mixed_methods must be"):
                        call("sig", mixed_methods=other)
            # recordings of one method raise nothing
            one = dataset.derivative("dff", subject="s3")
            self.assertEqual(len(one.dff("sig")), 2000)
            # the sampling rate is the same for all three
            self.assertEqual(der.fs("sig"), FS)

    def test_recordings_of_different_sampling_rates(self):
        recs = [REC, RecordingId("s2", "a", "t", "1", "L"), RecordingId("s3", "a", "t", "1", "L")]
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, recs)
            dataset.save_overrides(recs[1], {"downsample_factor": 2})
            for rec in recs:
                dataset.preprocess(rec, "dff")
            der = dataset.derivative("dff")
            self.assertEqual(list(der.recordings["fs"]), [FS, FS / 2, FS])
            self.assertEqual(list(der.recordings["n_samples"]), [2000, 1000, 2000])
            self.assertEqual(list(der.recordings["duration_s"]), [200.0, 200.0, 200.0])
            with self.assertRaises(ValueError) as caught:
                der.fs("sig")
            for part in ("sampling rate", "5 Hz: 1", "10 Hz: 2"):
                self.assertIn(part, str(caught.exception))
            # dff of recordings that differ in rate only is returned
            self.assertEqual(len(der.dff("sig")), 2000 + 1000 + 2000)
            self.assertEqual(dataset.derivative("dff", subject="s2").fs("sig"), FS / 2)
            self.assertEqual(der.load(recs[1]).config["downsample_factor"], 2)

    def test_a_recording_without_events_is_logged(self):
        # the first recording is the one without events: the function
        # that this replaces failed on that case
        recs = [REC, RecordingId("s2", "a", "t", "1", "L")]
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, recs)
            for rec in recs:
                dataset.preprocess(rec, "dff")
            _write_events(root, recs[1])
            with self.assertLogs("behapy.dataset", level=logging.WARNING) as log:
                pre = dataset.derivative("dff")
            dff = pre.dff("sig")
        self.assertEqual(len(log.output), 1)
        self.assertIn("No events found for subject s1, session a, task t and run 1", log.output[0])
        self.assertEqual(
            pre.events.index.get_level_values("subject").unique().tolist(), ["s2"]
        )
        self.assertEqual(len(dff.index.get_level_values("subject").unique()), 2)
        self.assertEqual(list(pre.events.index.names), [*LEVELS, "onset", "event_id"])

    def test_a_derivative_without_any_recording_raises_with_the_path(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            folder = Path(root) / "derivatives/dff"
            # no folder, and a folder that holds no recording
            for make in (False, True):
                if make:
                    folder.mkdir(parents=True)
                with self.assertRaises(FileNotFoundError) as caught:
                    dataset.derivative("dff")
                self.assertIn(str(folder), str(caught.exception))
            dataset.preprocess(REC, "dff")
            with self.assertRaises(FileNotFoundError):
                dataset.derivative("dff", subject="s9")


def _old_derivative(root, name, recordings):
    """A derivative as the code before format 2 stored it: the three
    column levels, and a JSON file of attrs without ``format_version``."""
    for rec in recordings:
        frame = _frame()
        stored = pd.DataFrame(
            {
                ("sig", "sig", "raw"): frame["sig"],
                ("sig", "ctl", "raw"): frame["ctl"],
                ("sig", "sig", "dff"): frame["sig"] / frame["sig"].mean() - 1,
                ("sig", "sig", "z"): 0.0,
            }
        )
        stored.columns.names = ["signal", "channel", "channel_type"]
        fn = Dataset(root).preprocessed_path(rec, name)
        fn.parent.mkdir(parents=True, exist_ok=True)
        stored.to_parquet(fn)
        with open(fn.with_suffix(".json"), "w") as f:
            json.dump({"fs": FS, "fit_params": {"sig": {"method": "sequential"}}}, f)


class OldFormatTests(unittest.TestCase):
    def test_loading_raises_and_names_the_code_that_reads_it(self):
        other = RecordingId("s2", "a", "t", "1", "L")
        self.assertTrue(issubclass(OldFormatError, ValueError))
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, [REC, other])
            _old_derivative(root, "old", [REC, other])
            for call in (
                lambda: dataset.load_preprocessed(REC, "old"),
                lambda: dataset.derivative("old"),
                lambda: dataset.derivative("old", subject="s2"),
            ):
                with self.assertRaises(OldFormatError) as caught:
                    call()
                for part in ("old format", "earlier version", "another derivative name"):
                    self.assertIn(part, str(caught.exception))
            with self.assertRaises(OldFormatError) as caught:
                dataset.load_preprocessed(REC, "old")
            self.assertIn(str(dataset.preprocessed_path(REC, "old")), str(caught.exception))
            # a parquet file without a JSON file counts as old
            dataset.preprocess(REC, "new")
            dataset.preprocessed_path(REC, "new", "json").unlink()
            fresh = Dataset(root)
            for call in (
                lambda: fresh.load_preprocessed(REC, "new"),
                lambda: fresh.derivative("new"),
            ):
                with self.assertRaises(OldFormatError):
                    call()
            # one file of the old format makes the derivative old, also for
            # a selection of recordings that leaves that file out
            for rec in (REC, other):
                dataset.preprocess(rec, "mixed")
            meta_fn = dataset.preprocessed_path(other, "mixed", "json")
            with open(meta_fn) as f:
                meta = json.load(f)
            del meta["format_version"]
            with open(meta_fn, "w") as f:
                json.dump(meta, f)
            fresh = Dataset(root)
            for filters in ({}, {"subject": "s1"}):
                with self.assertRaises(OldFormatError) as caught:
                    fresh.derivative("mixed", **filters)
                self.assertIn(str(meta_fn), str(caught.exception))
            # the listings do not read the files
            self.assertEqual(dataset.preprocessed("old"), [REC, other])
            self.assertEqual(dataset.derivatives(), ["mixed", "new", "old"])

    def test_preprocess_writes_nothing_into_a_derivative_of_the_old_format(self):
        other = RecordingId("s2", "a", "t", "1", "L")
        third = RecordingId("s3", "a", "t", "1", "L")
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, [REC, other, third])
            _old_derivative(root, "old", [REC, other])
            before = _files(root)
            # a recording that the derivative holds and one that it does
            # not, with and without overwrite
            for rec in (REC, third):
                for overwrite in (False, True):
                    with self.assertLogs("behapy.dataset", level=logging.WARNING) as log:
                        status = dataset.preprocess(rec, "old", overwrite=overwrite)
                    self.assertIs(status, PreprocessStatus.OLD_FORMAT)
                    self.assertFalse(status)
                    self.assertEqual(len(log.output), 1)
                    for part in ("old format", "nothing is written", "another derivative name"):
                        self.assertIn(part, log.output[0])
                    self.assertEqual(_files(root), before)
            # one file of the new format among them changes nothing: a
            # folder never holds both
            dataset.preprocess(REC, "new")
            _old_derivative(root, "new", [other])
            before = _files(root)
            for rec in (REC, other, third):
                for overwrite in (False, True):
                    self.assertIs(
                        Dataset(root).preprocess(rec, "new", overwrite=overwrite),
                        PreprocessStatus.OLD_FORMAT,
                    )
            self.assertEqual(_files(root), before)
            # under another name the recordings are written
            for rec in (REC, other, third):
                self.assertIs(dataset.preprocess(rec, "again"), PreprocessStatus.WRITTEN)
            self.assertEqual(len(dataset.derivative("again").recordings), 3)

    def test_a_file_of_a_later_format_raises(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            dataset.preprocess(REC, "dff")
            meta_fn = dataset.preprocessed_path(REC, "dff", "json")
            meta = json.loads(meta_fn.read_text())
            meta_fn.write_text(json.dumps({**meta, "format_version": FORMAT_VERSION + 1}))
            before = _files(root)
            fresh = Dataset(root)
            for call in (
                lambda: fresh.load_preprocessed(REC, "dff"),
                lambda: fresh.derivative("dff"),
                lambda: fresh.preprocess(REC, "dff", overwrite=True),
            ):
                with self.assertRaises(ValueError) as caught:
                    call()
                self.assertNotIsInstance(caught.exception, OldFormatError)
                self.assertIn("a later version", str(caught.exception))
                self.assertIn(str(meta_fn), str(caught.exception))
            self.assertEqual(_files(root), before)

    def test_each_json_file_is_read_once_and_those_it_wrote_not_at_all(self):
        recs = [REC, RecordingId("s2", "a", "t", "1", "L"), RecordingId("s3", "a", "t", "1", "L")]
        read = dataset_module._format_version
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, recs)
            with mock.patch.object(dataset_module, "_format_version", side_effect=read) as spy:
                for rec in recs:
                    self.assertIs(dataset.preprocess(rec, "dff"), PreprocessStatus.WRITTEN)
                for rec in recs:
                    self.assertIs(dataset.preprocess(rec, "dff"), PreprocessStatus.EXISTS)
                self.assertEqual(spy.call_count, 0)
                # another Dataset reads each of the three files once
                fresh = Dataset(root)
                for _ in range(2):
                    for rec in recs:
                        self.assertIs(fresh.preprocess(rec, "dff"), PreprocessStatus.EXISTS)
                self.assertEqual(spy.call_count, 3)
                self.assertEqual(
                    sorted(call.args[0] for call in spy.call_args_list),
                    sorted(fresh.preprocessed_path(rec, "dff", "json") for rec in recs),
                )


class AnalysisTests(unittest.TestCase):
    """An analysis of a derivative saved in the project, and the
    description of a derivative."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.root, True)
        self.dataset = _project(self.root)
        _write_events(self.root, REC)
        self.dataset.preprocess(REC, "dff")
        self.tables = {
            "erts": pd.DataFrame({"value": [0.5, 1.5, float("nan")]}, index=[1, 2, 3]),
            "n_events": pd.DataFrame({"n": [3]}, index=pd.Index(["lp"], name="event_id")),
        }

    def _description(self, name):
        with open(Path(self.root) / "derivatives" / name / "dataset_description.json") as f:
            return json.load(f)

    def test_preprocess_describes_the_derivative(self):
        self.assertEqual(
            self._description("dff"),
            {
                "Name": "dff",
                "BIDSVersion": "1.10.0",
                "DatasetType": "derivative",
                "GeneratedBy": [
                    {"Name": "behapy", "Version": behapy.__version__,
                     "Description": "Dataset.preprocess"}
                ],
                "SourceDatasets": [{"URL": "bids:raw:"}],
                "DatasetLinks": {"raw": "../../rawdata"},
            },
        )
        # a description that is there is kept as it is
        fn = Path(self.root) / "derivatives" / "dff" / "dataset_description.json"
        fn.write_text('{"Name": "mine"}')
        self.dataset.preprocess(REC, "dff", overwrite=True)
        self.assertEqual(fn.read_text(), '{"Name": "mine"}')

    def test_what_is_saved_is_loaded(self):
        script = "print('the tables')\n"
        recipe = {"type": "ErtRecipe", "window": [-1.0, 2.0], "inf": None}
        folder = self.dataset.save_analysis(
            "ana", self.tables, source="dff", recipe=recipe, script=script
        )
        self.assertEqual(folder, Path(self.root) / "derivatives" / "ana")
        self.assertEqual(
            sorted(fn.name for fn in folder.iterdir()),
            ["analysis.json", "dataset_description.json", "erts.parquet",
             "n_events.parquet", "script.py"],
        )
        self.assertEqual(
            self._description("ana"),
            {
                "Name": "ana",
                "BIDSVersion": "1.10.0",
                "DatasetType": "derivative",
                "GeneratedBy": [
                    {"Name": "behapy", "Version": behapy.__version__,
                     "Description": "Dataset.save_analysis"}
                ],
                "SourceDatasets": [{"URL": "bids:source:"}],
                "DatasetLinks": {"source": "../dff"},
            },
        )
        self.assertEqual(self.dataset.analyses(), ["ana"])
        self.assertEqual(self.dataset.derivatives(), ["dff"])
        analysis = self.dataset.load_analysis("ana")
        self.assertEqual(analysis.name, "ana")
        self.assertEqual(analysis.source, "dff")
        self.assertEqual(sorted(analysis.tables), ["erts", "n_events"])
        self.assertEqual(analysis.table_names, ["erts", "n_events"])
        bare_record = self.dataset.load_analysis("ana", tables=False)
        self.assertEqual((bare_record.tables, bare_record.table_names), ({}, ["erts", "n_events"]))
        self.assertEqual(bare_record.recipe, recipe)
        for name, frame in self.tables.items():
            pd.testing.assert_frame_equal(analysis.tables[name], frame, check_exact=True)
        self.assertEqual(analysis.recipe, recipe)
        self.assertEqual(analysis.script, script)
        self.assertEqual(analysis.recordings, [REC])
        self.assertEqual(
            analysis.configs, {REC: self.dataset.load_preprocessed(REC, "dff").config}
        )
        self.assertEqual(list(analysis.fingerprints), [REC])
        self.assertRegex(analysis.fingerprints[REC], "^[0-9a-f]{64}$")
        self.assertEqual(analysis.behapy_version, behapy.__version__)
        # when it was saved: when its analysis.json was written
        written = (Path(self.root) / "derivatives" / "ana" / "analysis.json").stat().st_mtime
        # to the microsecond of a datetime; the file keeps finer times
        self.assertAlmostEqual(analysis.saved.timestamp(), written, delta=1e-5)
        self.assertEqual(bare_record.saved, analysis.saved)
        self.assertIn("'ana' of 'dff'", repr(analysis))
        # without a recipe and a script, and with the default derivative
        self.dataset.save_config(self.dataset.load_config().with_overrides(
            {"default_derivative": "dff"}
        ))
        folder = self.dataset.save_analysis("bare", {"erts": self.tables["erts"]})
        self.assertFalse((folder / "script.py").exists())
        bare = self.dataset.load_analysis("bare")
        self.assertEqual((bare.source, bare.recipe, bare.script), ("dff", None, None))
        self.assertEqual(self.dataset.analyses(), ["ana", "bare"])

    def test_what_is_refused_writes_nothing(self):
        self.dataset.save_analysis("ana", self.tables, source="dff")
        before = _files(self.root)
        for name, tables, source, error in (
            (None, self.tables, "dff", ValueError),
            ("dff", self.tables, "dff", ValueError),
            ("preprocess", self.tables, "dff", ValueError),
            ("a/b", self.tables, "dff", ValueError),
            ("..", self.tables, "dff", ValueError),
            ("other", {"x y": self.tables["erts"]}, "dff", ValueError),
            ("other", {"_x": self.tables["erts"]}, "dff", ValueError),
            ("other", {"erts": self.tables["erts"]["value"]}, "dff", ValueError),
            ("other", self.tables, "none", FileNotFoundError),
            # without a name of the source and no default derivative
            ("other", self.tables, None, ValueError),
            ("ana", self.tables, "dff", FileExistsError),
        ):
            with self.subTest(name=name, source=source), self.assertRaises(error):
                self.dataset.save_analysis(name, tables, source=source)
            self.assertEqual(_files(self.root), before)
        # a derivative of preprocessed data that is another one
        (Path(self.root) / "derivatives" / "dff2" / "sub-s1" / "ses-a" / "fp").mkdir(parents=True)
        self.dataset.preprocess(REC, "dff2")
        before = _files(self.root)
        with self.assertRaisesRegex(ValueError, "holds preprocessed data"):
            self.dataset.save_analysis("dff2", self.tables, source="dff")
        self.assertEqual(_files(self.root), before)
        # preprocessing into an analysis is refused
        with self.assertRaisesRegex(ValueError, "holds an analysis"):
            self.dataset.preprocess(REC, "ana")
        self.assertEqual(_files(self.root), before)

    def test_overwrite_replaces_the_analysis(self):
        self.dataset.save_analysis("ana", self.tables, source="dff", script="x = 1\n")
        self.dataset.save_analysis(
            "ana", {"other": self.tables["erts"]}, source="dff", overwrite=True
        )
        folder = Path(self.root) / "derivatives" / "ana"
        self.assertEqual(
            sorted(fn.name for fn in folder.iterdir()),
            ["analysis.json", "dataset_description.json", "other.parquet"],
        )
        self.assertEqual(sorted(self.dataset.load_analysis("ana").tables), ["other"])

    def test_what_does_not_load(self):
        self.assertEqual(Dataset(Path(self.root) / "elsewhere").analyses(), [])
        with self.assertRaisesRegex(FileNotFoundError, "No analysis 'ana'"):
            self.dataset.load_analysis("ana")
        with self.assertRaises(FileNotFoundError):
            self.dataset.analysis_is_stale("ana")
        folder = self.dataset.save_analysis("ana", self.tables, source="dff")
        record = json.loads((folder / "analysis.json").read_text())
        record["format_version"] = 2
        (folder / "analysis.json").write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "of format 2"):
            self.dataset.load_analysis("ana")
        with self.assertRaisesRegex(ValueError, "of format 2"):
            self.dataset.analysis_is_stale("ana")
        # a folder without analysis.json is no analysis
        (folder / "analysis.json").unlink()
        self.assertEqual(self.dataset.analyses(), [])

    def test_what_makes_an_analysis_stale(self):
        rec2 = RecordingId("s2", "a", "t", "1", "L")
        self.dataset.save_analysis("ana", self.tables, source="dff")
        self.assertEqual(self.dataset.analysis_is_stale("ana"), [])
        # the events of the run
        events_fn = self.dataset.events_path(REC)
        events = events_fn.read_bytes()
        _write_events(self.root, REC, onsets=(10.0, 20.5))
        self.assertEqual(self.dataset.analysis_is_stale("ana"), [REC])
        events_fn.write_bytes(events)
        self.assertEqual(self.dataset.analysis_is_stale("ana"), [])
        # the recording preprocessed again with the same inputs, then others
        self.dataset.preprocess(REC, "dff", overwrite=True)
        self.assertEqual(self.dataset.analysis_is_stale("ana"), [])
        self.dataset.save_rejections(REC, IntervalTree.from_tuples([(60.0, 63.0)]))
        self.dataset.preprocess(REC, "dff", overwrite=True)
        self.assertEqual(self.dataset.analysis_is_stale("ana"), [REC])
        # a recording added to the source, and one taken out
        self.dataset.save_analysis("ana", self.tables, source="dff", overwrite=True)
        _write_parquet(self.root, rec2, _frame(seed=1))
        self.dataset.save_rejections(rec2, IntervalTree())
        self.dataset.preprocess(rec2, "dff")
        self.assertEqual(self.dataset.analysis_is_stale("ana"), [rec2])
        self.dataset.save_analysis("ana", self.tables, source="dff", overwrite=True)
        self.assertEqual(self.dataset.load_analysis("ana").recordings, [REC, rec2])
        self.dataset.preprocessed_path(REC, "dff").unlink()
        self.dataset.preprocessed_path(REC, "dff", "json").unlink()
        self.assertEqual(self.dataset.analysis_is_stale("ana"), [REC])


def _five_in_a_row(tree):
    """Functions whose parameters hold the five names of a recording in a row."""
    rows = (
        ["subject", "session", "task", "run", "label"],
        ["sub", "ses", "task", "run", "label"],
    )
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            names = [arg.arg for arg in a.posonlyargs + a.args + a.kwonlyargs]
            if any(names[i:i + 5] in rows for i in range(len(names) - 4)):
                found.append(node.name)
    return found


class SourceTests(unittest.TestCase):
    """What the phase leaves under src."""

    def test_no_function_takes_the_five_names(self):
        self.assertEqual(
            _five_in_a_row(ast.parse("def f(root, sub, ses, task, run, label, ext): pass")),
            ["f"],
        )
        found = {
            fn.relative_to(SRC).as_posix(): _five_in_a_row(ast.parse(fn.read_text()))
            for fn in sorted(SRC.rglob("*.py"))
        }
        self.assertGreater(len(found), 15)
        self.assertEqual({k: v for k, v in found.items() if v}, {})

    def test_the_root_is_not_kept_in_attrs(self):
        for fn in sorted(SRC.rglob("*.py")):
            text = fn.read_text()
            self.assertNotRegex(text, r"""\[\s*["']root["']\s*\]""", msg=str(fn))
            self.assertNotRegex(text, r"""attrs\.\w+\(\s*["']root["']""", msg=str(fn))

    def test_attrs_are_read_and_written_by_the_solvers_of_the_templates_only(self):
        def uses(folder):
            found = {}
            for fn in sorted(folder.rglob("*.py")):
                tree = ast.parse(fn.read_text(encoding="utf-8"))
                n = sum(
                    isinstance(node, ast.Attribute) and node.attr == "attrs"
                    for node in ast.walk(tree)
                )
                if n:
                    found[fn.relative_to(folder).as_posix()] = n
            return found

        # the solvers keep their conventions; nothing else of
        # the package has .attrs as an attribute
        self.assertEqual(set(uses(SRC)), {"templates/__init__.py", "templates/solvers.py"})
        examples = Path(__file__).resolve().parents[1] / "examples"
        self.assertEqual(uses(examples), {})
        self.assertIn("analyse.py", {fn.name for fn in examples.glob("*.py")})

    def test_removed_modules_and_moved_names(self):
        self.assertFalse((SRC / "pathutils.py").exists())
        self.assertFalse((SRC / "utils.py").exists())
        for module in ("behapy.pathutils", "behapy.utils"):
            with self.assertRaises(ModuleNotFoundError):
                __import__(module)
        moved = (
            "load_raw_parquet", "load_channel", "load_raw", "load_joint_settings",
            "save_joint_settings", "preprocess", "load_preprocessed_fibre",
            "save_rejections", "load_rejections",
        )
        for name in moved:
            self.assertFalse(hasattr(fp, name), name)
            self.assertNotIn(name, fp.__all__)
            self.assertFalse(hasattr(fp.io, name) or hasattr(fp.rejection, name), name)
        from behapy import events

        self.assertFalse(hasattr(events, "load_events"))
        self.assertFalse(hasattr(events, "_load_events"))
        # of what stays in the two modules, behapy.fp re-exports four names
        for name in ("downsample", "find_disconnects", "intervals_to_mask", "reject"):
            self.assertIn(name, fp.__all__)
            module = fp.rejection if hasattr(fp.rejection, name) else fp.io
            self.assertIs(getattr(fp, name), getattr(module, name))
        # the others are reached under behapy.fp.io
        for name in ("Event", "downsample_factor", "map_events", "epoch_events"):
            self.assertTrue(hasattr(fp.io, name), name)
            self.assertFalse(hasattr(fp, name), name)
            self.assertNotIn(name, fp.__all__)
        # series_like, which nothing called, is gone
        self.assertFalse(hasattr(fp.io, "series_like") or hasattr(fp, "series_like"))
        # the one function that turns an index into seconds
        self.assertIs(fp.index_seconds, fp.io.index_seconds)
        self.assertIn("index_seconds", fp.__all__)

    def test_importing_the_module_loads_no_dashboard_and_no_torch(self):
        code = (
            "import sys, behapy.dataset; "
            "print([m for m in ('panel', 'holoviews', 'datashader', 'bokeh', 'torch', 'tdt') "
            "if m in sys.modules])"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, check=True,
            env={"PYTHONPATH": str(SRC.parent), "PATH": "", "PYTHONDONTWRITEBYTECODE": "1",
                 "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")},
        )
        self.assertEqual(out.stdout.strip(), "[]")


class CallSiteTests(unittest.TestCase):
    """The preprocess command and the viewer of preprocessed data."""

    def test_the_preprocess_command(self):
        from behapy import console

        recs = [REC, RecordingId("s2", "a", "t", "1", "L"), RecordingId("s3", "a", "t", "1", "L")]
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, recs[:2], store=_write_channels)
            # a recording without a rejections file, and one that cannot be fitted
            _write_channels(root, recs[2], _frame(seed=2))
            dataset.save_rejections(recs[1], IntervalTree())
            np.save(dataset.raw_path(recs[1], "sig"), np.zeros(2000))
            # the command logs the error of a recording and goes on
            logging.disable(logging.ERROR)
            try:
                counts = console.preprocess(root, "dff")
                self.assertEqual(
                    counts,
                    console.PreprocessCounts(
                        "dff", written=1, no_rejections_file=1, failed=1
                    ),
                )
                self.assertEqual(dataset.preprocessed("dff"), [REC])
                stored = _files(root)
                counts = console.preprocess(root, "dff", overwrite=False)
                self.assertEqual(
                    counts,
                    console.PreprocessCounts(
                        "dff", exists=1, no_rejections_file=1, failed=1
                    ),
                )
                self.assertEqual(_files(root), stored)
            finally:
                logging.disable(logging.NOTSET)

    def test_the_preprocess_command_stops_at_a_derivative_of_the_old_format(self):
        from behapy import console

        recs = [REC, RecordingId("s2", "a", "t", "1", "L"), RecordingId("s3", "a", "t", "1", "L")]
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, recs)
            _old_derivative(root, "old", recs[:1])
            before = _files(root)
            calls = []
            preprocess = Dataset.preprocess

            def counted(self, *args, **kwargs):
                calls.append(args)
                return preprocess(self, *args, **kwargs)

            logging.disable(logging.ERROR)
            try:
                for overwrite in (False, True):
                    calls.clear()
                    with mock.patch.object(Dataset, "preprocess", counted):
                        with self.assertRaises(ValueError) as caught:
                            console.preprocess(root, "old", overwrite=overwrite)
                    # the first recording stops the run
                    self.assertEqual(len(calls), 1)
                    for part in ("'old'", "earlier version", "another name"):
                        self.assertIn(part, str(caught.exception))
                    self.assertEqual(_files(root), before)
            finally:
                logging.disable(logging.NOTSET)
            # the command ends with one line and status 1
            done = subprocess.run(
                [sys.executable, "-c",
                 "import sys; from behapy.console import main; "
                 "sys.exit(main(['preprocess', sys.argv[1], 'old']))",
                 str(root)],
                capture_output=True, text=True,
                env={**os.environ, "PYTHONPATH": str(SRC.parent),
                     "PYTHONDONTWRITEBYTECODE": "1"},
            )
            self.assertEqual(done.returncode, 1)
            self.assertIn("ERROR: ", done.stderr)
            self.assertIn("another name", done.stderr)
            self.assertNotIn("Traceback", done.stderr)
            self.assertEqual(_files(root), before)
            self.assertEqual(_files(root), before)
            self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)

    def test_the_viewer_lists_and_loads_through_the_dataset(self):
        try:
            from behapy import visuals
        except ImportError as e:  # the dashboard needs panel and holoviews
            self.skipTest(f"behapy.visuals not importable: {e}")
        recs = [RecordingId("s2", "a", "t", "1", "L"), REC]
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, recs)
            for rec in recs:
                dataset.preprocess(rec, "dff")
            viewer = visuals.PreprocessViewer(bidsroot=root, name="dff")
            self.assertEqual(
                [RecordingId(**row) for _, row in viewer.table.iterrows()], sorted(recs)
            )
            viewer.on_row_select(SimpleNamespace(new=[1]))
            # the viewer holds what load_preprocessed returns, and draws
            # it as the dashboard draws a recording (test_dashboard)
            pre = dataset.load_preprocessed(recs[0], "dff")
            pd.testing.assert_frame_equal(viewer.normalised.data, pre.data, check_exact=True)
            self.assertEqual(viewer.normalised.fits, pre.fits)


if __name__ == "__main__":
    unittest.main()
