"""Rejected intervals.

find_disconnects: it runs for both kinds of time index and finds the
interval in which a fibre was disconnected. The rule itself, the loss
of light, is tested in test_disconnects.py and
test_port_disconnects.py.

intervals_to_mask and reject: a ``Raw`` or a frame, with a
TimedeltaIndex or an index of seconds. ``reject`` with ``start_s``
rejects the first seconds of a recording as an interval from its first
sample would.

The rejections file: Dataset.load_rejections tells a recording without
a file (None) from one whose file holds no intervals (an empty tree),
and Dataset.preprocess does not process a recording without a file.
The dashboard reads and writes the file that preprocess
reads, however the raw recording is stored.
"""
import dataclasses
import json
import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from intervaltree import Interval, IntervalTree

from behapy import fp
from behapy.containers import Raw
from behapy.dataset import Dataset, PreprocessStatus, RecordingId

FS = 16.0
DROP = (600.0, 660.0)


def _recording(index="timedelta", drop=DROP, start=0.0, fs=FS, duration=1200.0):
    """A signal and a control channel that bleach, as a ``Raw``.

    Args:
        index: ``"timedelta"`` for a TimedeltaIndex, ``"seconds"`` for an
            index of seconds as floats.
        drop: ``(start, end)`` in s on the clock of the recording, during
            which both channels are near zero (0.5 raw, against 60 to 84
            and 80 to 96 raw otherwise), as with a disconnected fibre;
            None for no drop.
        start: Time of the first sample in s.
        fs: Sampling rate in Hz.
        duration: Length of the recording in s.
    """
    rng = np.random.default_rng(0)
    n = int(duration * fs)
    t = start + np.arange(n) / fs
    u = t - start
    Fa = 60 * (1 + 0.4 * np.exp(-u / 300)) * (1 + 0.01 * rng.standard_normal(n))
    Fb = 80 * (1 + 0.2 * np.exp(-u / 400)) * (1 + 0.01 * rng.standard_normal(n))
    if drop is not None:
        out = (t >= drop[0]) & (t < drop[1])
        Fa[out] = 0.5 * (1 + 0.05 * rng.standard_normal(out.sum()))
        Fb[out] = 0.5 * (1 + 0.05 * rng.standard_normal(out.sum()))
    time = pd.to_timedelta(t, unit="s") if index == "timedelta" else pd.Index(t)
    time.name = "time"
    frame = pd.DataFrame({"sig": Fa, "ctl": Fb}, index=time)
    return Raw(
        frame, fs, {"sig": "signal", "ctl": "isosbestic"}, {"sig": "ctl", "ctl": None}
    )


class FindDisconnectsTests(unittest.TestCase):
    def assert_covers(self, tree, drop, fs=FS):
        """One interval that covers the drop and little more."""
        self.assertIsInstance(tree, IntervalTree)
        self.assertEqual(len(tree), 1)
        (interval,) = tree
        # the last sample of the drop is one sample before its end
        self.assertLessEqual(interval.begin, drop[0])
        self.assertGreaterEqual(interval.end, drop[1] - 1 / fs)
        # the bounds are the first and last dark samples with 2 s of
        # padding, so they lie within a few seconds of the drop
        self.assertGreater(interval.begin, drop[0] - 6.0)
        self.assertLess(interval.end, drop[1] + 6.0)

    def test_returns_an_interval_tree_for_both_index_types(self):
        # it raised NameError for every recording: the check of the index
        # type read self.raw.index in a module-level function
        for index in ("timedelta", "seconds"):
            with self.subTest(index=index):
                tree = fp.find_disconnects(_recording(index, drop=None))
                self.assertIsInstance(tree, IntervalTree)
                # nothing is disconnected in this recording
                self.assertEqual(len(tree), 0)

    def test_finds_the_interval_in_which_both_channels_drop(self):
        found = {}
        for index in ("timedelta", "seconds"):
            with self.subTest(index=index):
                tree = fp.find_disconnects(_recording(index))
                self.assert_covers(tree, DROP)
                (found[index],) = tree
        # times are seconds, whichever index the recording has
        self.assertEqual(
            (found["timedelta"].begin, found["timedelta"].end),
            (found["seconds"].begin, found["seconds"].end),
        )

    def test_times_are_on_the_clock_of_the_recording(self):
        for index in ("timedelta", "seconds"):
            with self.subTest(index=index):
                raw = _recording(index, drop=(700.0, 760.0), start=100.0)
                self.assert_covers(fp.find_disconnects(raw), (700.0, 760.0))

    def test_other_sampling_rate_and_a_single_channel(self):
        fs = 63.578
        self.assert_covers(fp.find_disconnects(_recording(fs=fs)), DROP, fs)
        single = _recording().data[["sig"]]
        self.assert_covers(fp.find_disconnects(single, fs=FS), DROP)

    def test_the_intervals_reject_the_drop(self):
        # what the dashboard does with them: save them, then preprocess
        # rejects these samples
        raw = _recording()
        rejected = fp.reject(raw, fp.find_disconnects(raw)).data
        seconds = rejected.index.total_seconds()
        inside = (seconds >= DROP[0]) & (seconds < DROP[1])
        self.assertTrue(rejected[inside].isna().all().all())
        self.assertGreater(rejected[~inside].notna().all(axis=1).mean(), 0.99)


def _label_slices(frame, intervals):
    """The mask as it was made before the containers: a label slice per
    interval on a sorted TimedeltaIndex, with a gap of less than 1 s to
    an end of the recording joined to the first and the last interval."""
    merged = intervals.copy()
    merged.merge_overlaps()
    pairs = [
        (pd.to_timedelta(i[0], unit="s"), pd.to_timedelta(i[1], unit="s"))
        for i in list(merged)
    ]
    mask = pd.Series(True, index=frame.index)
    if pairs:
        if pd.to_timedelta("0s") < pairs[0][0] - mask.index[0] < pd.to_timedelta("1s"):
            pairs[0] = (mask.index[0], pairs[0][1])
        if pd.to_timedelta("0s") < mask.index[-1] - pairs[-1][1] < pd.to_timedelta("1s"):
            pairs[-1] = (pairs[-1][0], mask.index[-1])
        for start, end in pairs:
            mask.loc[start:end] = False
    return mask


class MaskAndRejectTests(unittest.TestCase):
    """intervals_to_mask and reject for a Raw or a frame, and for both
    kinds of index."""

    # sample k of these recordings is at k / 16 s, so 100.0 and 103.5 are
    # the times of samples; both ends of an interval are rejected
    TREES = {
        "none": [],
        "one": [(100.0, 103.5)],
        "between samples": [(100.01, 103.49)],
        "overlapping": [(50.0, 60.0), (55.0, 70.0), (300.0, 301.0)],
        "near the start": [(0.5, 10.0)],
        "near the end": [(580.0, 599.2)],
        "the whole recording": [(-5.0, 700.0)],
        "outside the recording": [(700.0, 800.0)],
        "at the start": [(0.0, 0.0625)],
    }

    def test_the_mask_is_that_of_the_label_slices(self):
        for start in (0.0, 100.0):
            raw = _recording(drop=None, duration=600.0, start=start)
            for name, pairs in self.TREES.items():
                with self.subTest(start=start, intervals=name):
                    tree = IntervalTree.from_tuples(
                        [(a + start, b + start) for a, b in pairs]
                    ) if pairs else IntervalTree()
                    mask = fp.intervals_to_mask(raw, tree)
                    self.assertIsInstance(mask, pd.Series)
                    self.assertEqual(mask.dtype, bool)
                    pd.testing.assert_series_equal(mask, _label_slices(raw.data, tree))
                    # a frame gives the same mask
                    pd.testing.assert_series_equal(fp.intervals_to_mask(raw.data, tree), mask)

    def test_what_an_interval_covers(self):
        raw = _recording(drop=None, duration=600.0)
        seconds = np.arange(len(raw.data)) / FS

        def rejected(pairs):
            mask = fp.intervals_to_mask(raw, IntervalTree.from_tuples(pairs))
            return seconds[~mask.to_numpy()]

        # both ends are included
        got = rejected([(100.0, 103.5)])
        self.assertEqual((got[0], got[-1], len(got)), (100.0, 103.5, 57))
        got = rejected([(100.01, 103.49)])
        self.assertEqual((got[0], got[-1], len(got)), (100.0625, 103.4375, 55))
        # less than 1 s from an end of the recording: the gap goes too
        self.assertEqual(rejected([(0.5, 10.0)])[0], 0.0)
        self.assertEqual(rejected([(1.5, 10.0)])[0], 1.5)
        self.assertEqual(rejected([(580.0, 599.2)])[-1], seconds[-1])
        self.assertEqual(rejected([(580.0, 598.5)])[-1], 598.5)
        # nothing in the tree, nothing rejected
        self.assertTrue(fp.intervals_to_mask(raw, IntervalTree()).all())

    def test_an_index_in_seconds_gives_the_mask_of_the_timedelta_index(self):
        for start in (0.0, 100.0):
            by_index = {
                index: _recording(index, drop=None, duration=600.0, start=start)
                for index in ("timedelta", "seconds")
            }
            self.assertEqual(by_index["seconds"].data.index.dtype, np.float64)
            for name, pairs in self.TREES.items():
                with self.subTest(start=start, intervals=name):
                    tree = IntervalTree.from_tuples(
                        [(a + start, b + start) for a, b in pairs]
                    ) if pairs else IntervalTree()
                    masks = {
                        index: fp.intervals_to_mask(raw, tree)
                        for index, raw in by_index.items()
                    }
                    np.testing.assert_array_equal(
                        masks["seconds"].to_numpy(), masks["timedelta"].to_numpy()
                    )
                    # the mask has the index of the samples
                    self.assertTrue(
                        masks["seconds"].index.equals(by_index["seconds"].data.index)
                    )
                    for trim in (True, False):
                        rejected = {
                            index: fp.reject(raw, tree, trim=trim).data
                            for index, raw in by_index.items()
                        }
                        np.testing.assert_array_equal(
                            rejected["seconds"].to_numpy(), rejected["timedelta"].to_numpy()
                        )
                        np.testing.assert_array_equal(
                            rejected["seconds"].index.to_numpy(),
                            rejected["timedelta"].index.total_seconds().to_numpy(),
                        )

    def test_the_index_need_not_be_sorted(self):
        raw = _recording(drop=None, duration=600.0)
        tree = IntervalTree.from_tuples([(100.0, 103.5), (300.0, 310.0)])
        mask = fp.intervals_to_mask(raw, tree)
        order = np.random.default_rng(0).permutation(len(raw.data))
        shuffled = raw.data.iloc[order]
        pd.testing.assert_series_equal(
            fp.intervals_to_mask(shuffled, tree), mask.iloc[order]
        )

    def test_reject_returns_what_it_is_given(self):
        raw = _recording(drop=None, duration=600.0)
        tree = IntervalTree.from_tuples([(0.0, 20.0), (100.0, 103.5)])
        mask = fp.intervals_to_mask(raw, tree)
        for trim in (True, False):
            with self.subTest(trim=trim):
                rejected = fp.reject(raw, tree, trim=trim)
                # a Raw for a Raw, with the fields of the recording
                self.assertIsInstance(rejected, Raw)
                self.assertEqual(rejected.fs, raw.fs)
                self.assertEqual(rejected.types, raw.types)
                self.assertEqual(rejected.references, raw.references)
                # a frame for a frame, with the same samples
                frame = fp.reject(raw.data, tree, trim=trim)
                self.assertIsInstance(frame, pd.DataFrame)
                pd.testing.assert_frame_equal(frame, rejected.data)
                self.assertEqual(frame.attrs, {})
                # rejected samples are NaN in every channel, the others
                # are as they were
                expected = raw.data.where(mask)
                if trim:
                    # the leading rows of NaN are removed
                    expected = expected.iloc[int(20.0 * FS) + 1:]
                    self.assertEqual(frame.index[0].total_seconds(), 20.0625)
                pd.testing.assert_frame_equal(frame, expected)
                self.assertEqual(int(frame["sig"].isna().sum()), 57 + (0 if trim else 321))
        # the recording that was given is as it was
        self.assertFalse(raw.data.isna().any().any())
        self.assertEqual(len(raw.data), 9600)


class RejectStartTests(unittest.TestCase):
    """``reject`` with ``start_s``, and ``start_interval``."""

    def test_the_start_is_an_interval_from_the_first_sample(self):
        tree = IntervalTree.from_tuples([(130.0, 140.0), (400.0, 403.5)])
        for index in ("timedelta", "seconds"):
            for start in (0.0, 100.0):
                raw = _recording(index, drop=None, duration=600.0, start=start)
                shifted = IntervalTree.from_tuples(
                    [(i.begin + start, i.end + start) for i in tree]
                )
                for start_s in (0.5, 10.0, 10.03, 40.0):
                    with self.subTest(index=index, start=start, start_s=start_s):
                        interval = fp.rejection.start_interval(raw, start_s)
                        self.assertEqual((interval.begin, interval.end), (start, start + start_s))
                        self.assertIsInstance(interval.begin, float)
                        # a frame gives the same interval
                        self.assertEqual(fp.rejection.start_interval(raw.data, start_s), interval)
                        with_interval = shifted.copy()
                        with_interval.add(interval)
                        for trim in (True, False):
                            pd.testing.assert_frame_equal(
                                fp.reject(raw, shifted, trim=trim, start_s=start_s).data,
                                fp.reject(raw, with_interval, trim=trim).data,
                            )
                        # the samples up to start_s after the first, both
                        # ends included, are removed with trim
                        rejected = fp.reject(raw, shifted, start_s=start_s).data
                        first = fp.index_seconds(rejected.index)[0] - start
                        self.assertEqual(first, (np.floor(start_s * FS) + 1) / FS)
                        self.assertFalse(rejected.iloc[0].isna().any())
                        # the intervals that were given are as they were
                        self.assertEqual(len(shifted), 2)
        # an interval that overlaps the start merges with it
        raw = _recording(drop=None, duration=600.0)
        rejected = fp.reject(raw, IntervalTree.from_tuples([(5.0, 20.0)]), start_s=10.0).data
        self.assertEqual(fp.index_seconds(rejected.index)[0], 20.0625)
        # an interval that starts less than 1 s after the start does not
        # take the gap: the start ends where start_s says
        rejected = fp.reject(raw, IntervalTree.from_tuples([(10.5, 20.0)]), start_s=10.0).data
        self.assertEqual(fp.index_seconds(rejected.index)[0], 10.0625)
        self.assertTrue(rejected.loc[pd.to_timedelta(10.5, unit="s"):].iloc[0].isna().all())

    def test_no_start(self):
        raw = _recording(drop=None, duration=600.0)
        tree = IntervalTree.from_tuples([(100.0, 103.5)])
        self.assertIsNone(fp.rejection.start_interval(raw, 0))
        self.assertIsNone(fp.rejection.start_interval(raw.data.iloc[:0], 10.0))
        for trim in (True, False):
            pd.testing.assert_frame_equal(
                fp.reject(raw, tree, trim=trim, start_s=0).data, fp.reject(raw, tree, trim=trim).data
            )
        # a start longer than the recording rejects all of it
        rejected = fp.reject(raw, tree, start_s=1000.0).data
        self.assertTrue(rejected.isna().all().all())
        self.assertEqual(len(rejected), len(raw.data))

    def test_what_start_s_cannot_be(self):
        raw = _recording(drop=None, duration=60.0)
        for start_s in (-1.0, float("nan"), float("inf"), None, "10", True):
            with self.subTest(start_s=start_s):
                with self.assertRaisesRegex(ValueError, "start_s"):
                    fp.reject(raw, IntervalTree(), start_s=start_s)
                with self.assertRaisesRegex(ValueError, "start_s"):
                    fp.rejection.start_interval(raw, start_s)
        # it is given by its name
        with self.assertRaises(TypeError):
            fp.reject(raw, IntervalTree(), True, 10.0)


RECORDING = dict(subject="s1", session="a", task="t", run="1", label="L")
OTHER = dict(RECORDING, label="R")
REC = RecordingId(**RECORDING)
REC_OTHER = RecordingId(**OTHER)
HEADER = "start_time,end_time\n"


def _write_file(root, content, rec=REC):
    """A rejections file with the given text; returns its path."""
    fn = Dataset(root).rejections_path(rec)
    fn.parent.mkdir(parents=True, exist_ok=True)
    fn.write_text(content)
    return fn


class LoadRejectionsTests(unittest.TestCase):
    """None without a file, an IntervalTree with one."""

    def test_no_file_gives_none(self):
        with tempfile.TemporaryDirectory() as root:
            # nothing under the root at all
            dataset = Dataset(root)
            self.assertIsNone(dataset.load_rejections(REC))
            # the folder exists and holds the file of another recording
            _write_file(root, HEADER + "1.0,2.0\n", REC_OTHER)
            self.assertIsNone(dataset.load_rejections(REC))
            self.assertEqual(len(dataset.load_rejections(REC_OTHER)), 1)

    def test_a_file_without_intervals_gives_an_empty_tree(self):
        # the header without rows is what save_rejections writes for an
        # empty tree; a file without any content made pandas raise
        # EmptyDataError
        for name, content in (
            ("header only", HEADER),
            ("header without a newline", HEADER.strip()),
            ("no content", ""),
            ("an empty line", "\n"),
        ):
            with self.subTest(name), tempfile.TemporaryDirectory() as root:
                _write_file(root, content)
                tree = Dataset(root).load_rejections(REC)
                self.assertIsInstance(tree, IntervalTree)
                self.assertEqual(len(tree), 0)

    def test_the_intervals_of_a_file_are_read(self):
        with tempfile.TemporaryDirectory() as root:
            _write_file(root, HEADER + "100.0,103.5\n0.0,12.25\n")
            tree = Dataset(root).load_rejections(REC)
        self.assertIsInstance(tree, IntervalTree)
        self.assertEqual(
            sorted((i.begin, i.end) for i in tree), [(0.0, 12.25), (100.0, 103.5)]
        )

    def test_save_rejections_writes_a_file_that_loads(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            fn = dataset.rejections_path(REC)
            # overlapping intervals are merged
            dataset.save_rejections(
                REC, IntervalTree.from_tuples([(5.0, 9.0), (8.0, 20.0), (100.0, 103.0)])
            )
            self.assertEqual(
                sorted((i.begin, i.end) for i in dataset.load_rejections(REC)),
                [(5.0, 20.0), (100.0, 103.0)],
            )
            # the rows are sorted, so that the same intervals give the same
            # file however the tree was made
            starts = range(0, 60, 2)
            backwards = IntervalTree()
            for start in reversed(starts):
                backwards.add(Interval(float(start), start + 0.5))
            in_order = IntervalTree.from_tuples((float(s), s + 0.5) for s in starts)
            for tree in (backwards, in_order):
                dataset.save_rejections(REC, tree)
                self.assertEqual(
                    fn.read_text(),
                    HEADER + "".join(f"{float(s)},{s + 0.5}\n" for s in starts),
                )
            # an empty tree replaces it with a file that holds the header
            # only: the recording has a file, and nothing is rejected
            dataset.save_rejections(REC, IntervalTree())
            self.assertEqual(fn.read_text(), HEADER)
            tree = dataset.load_rejections(REC)
            self.assertIsInstance(tree, IntervalTree)
            self.assertEqual(len(tree), 0)


CONFIG = {"downsample_factor": 1, "normalisation": {"isosbestic": "sequential"}}


def _write_config(root):
    """A config that does not downsample and uses the sequential fit."""
    (Path(root) / "etc").mkdir()
    with open(Path(root) / "etc" / "preprocess.json", "w") as f:
        json.dump(CONFIG, f)


def _write_parquet(root, rec=REC, raw=None):
    """A raw recording (a signal and an isosbestic control) stored as one
    parquet file with a JSON file beside it. By default it is 600 s at
    16 Hz without a drop. No rejections file is written.

    Returns the recording as a ``Raw``.
    """
    if raw is None:
        raw = _recording(drop=None, duration=600.0)
    fn = Dataset(root).raw_path(rec)
    fn.parent.mkdir(parents=True, exist_ok=True)
    raw.data.to_parquet(fn)
    meta = {"fs": raw.fs, "types": raw.types, "references": raw.references}
    with open(fn.with_suffix(".json"), "w") as f:
        json.dump({**meta, **dataclasses.asdict(rec)}, f)
    return raw


def _write_channels(root, rec, raw):
    """A raw recording as tdt2bids writes it: an array and a JSON file
    per channel. The signal channel names its control as its reference."""
    dataset = Dataset(root)
    dataset.raw_path(rec, "sig").parent.mkdir(parents=True, exist_ok=True)
    for channel, meta in (
        ("sig", {"type": "signal", "reference": "ctl"}),
        ("ctl", {"type": "isosbestic"}),
    ):
        np.save(dataset.raw_path(rec, channel), raw.data[channel].to_numpy())
        with open(dataset.raw_path(rec, channel, "json"), "w") as f:
            json.dump({"fs": raw.fs, "start_time": 0.0, **meta}, f)


def _write_raw(root):
    """The recording of _write_parquet in a BIDS-like tree, with the
    config of _write_config. No rejections file is written.

    Returns the recording as a ``Raw``.
    """
    raw = _write_parquet(root)
    _write_config(root)
    return raw


def _files(root):
    """Every file under the root, with its content."""
    root = Path(root)
    return {
        fn.relative_to(root).as_posix(): fn.read_bytes()
        for fn in sorted(root.rglob("*"))
        if fn.is_file()
    }


class PreprocessRejectionsFileTests(unittest.TestCase):
    """preprocess needs the rejections file of a recording, not intervals
    in it."""

    def test_a_recording_without_a_file_is_not_processed(self):
        with tempfile.TemporaryDirectory() as root:
            _write_raw(root)
            before = _files(root)
            with self.assertLogs("behapy.dataset", level=logging.WARNING) as log:
                self.assertIs(
                    Dataset(root).preprocess(REC, "test"),
                    PreprocessStatus.NO_REJECTIONS_FILE,
                )
            # nothing is written: no derivative, and no rejections file
            self.assertEqual(_files(root), before)
            self.assertFalse((Path(root) / "derivatives").exists())
        (message,) = log.output
        self.assertTrue(message.startswith("WARNING:"), message)
        self.assertIn("has no rejections file", message)
        self.assertIn("subject s1, session a, task t, run 1 and label L", message)
        self.assertIn("save_rejections", message)

    def test_overwrite_does_not_process_it_either(self):
        with tempfile.TemporaryDirectory() as root:
            _write_raw(root)
            dataset = Dataset(root)
            fn = dataset.rejections_path(REC)
            dataset.save_rejections(REC, IntervalTree.from_tuples([(100.0, 103.0)]))
            self.assertIs(dataset.preprocess(REC, "test"), PreprocessStatus.WRITTEN)
            fn.unlink()
            stored = _files(root)
            self.assertEqual(
                sum(name.startswith("derivatives/test/sub-") for name in stored), 2
            )
            with self.assertLogs("behapy.dataset", level=logging.WARNING):
                self.assertIs(
                    dataset.preprocess(REC, "test", overwrite=True),
                    PreprocessStatus.NO_REJECTIONS_FILE,
                )
            # the stored result stays as it is
            self.assertEqual(_files(root), stored)

    def test_a_file_without_intervals_is_processed_with_nothing_rejected(self):
        stored = {}
        for name, content in (("header only", HEADER), ("no content", "")):
            with self.subTest(name), tempfile.TemporaryDirectory() as root:
                raw = _write_raw(root)
                _write_file(root, content)
                dataset = Dataset(root)
                with self.assertNoLogs("behapy.dataset", level=logging.WARNING):
                    self.assertIs(
                        dataset.preprocess(REC, "test"), PreprocessStatus.WRITTEN
                    )
                written = sorted(
                    fn.suffix for fn in (Path(root) / "derivatives/test").glob("sub-*/ses-*/fp/*")
                )
                self.assertEqual(written, [".json", ".parquet"])
                pre = dataset.load_preprocessed(REC, "test")
                expected = fp.normalise(
                    dataset.load_raw(REC), dataset.load_config()
                )
            # every sample of the recording is there, and none is NaN
            self.assertEqual(len(pre.data), len(raw.data))
            self.assertFalse(pre.data.isna().any().any())
            np.testing.assert_array_equal(
                pre["sig"]["raw"].to_numpy(), raw.data["sig"].to_numpy()
            )
            np.testing.assert_array_equal(
                pre["sig"]["control_raw"].to_numpy(), raw.data["ctl"].to_numpy()
            )
            # it is the recording normalised as it is
            self.assertEqual(list(pre.data.columns), list(expected.data.columns))
            np.testing.assert_array_equal(pre.data.to_numpy(), expected.data.to_numpy())
            self.assertEqual(pre.fits, expected.fits)
            stored[name] = pre.data
        # the two kinds of file without intervals give the same result
        pd.testing.assert_frame_equal(stored["header only"], stored["no content"])


class DashboardFirstOpeningTests(unittest.TestCase):
    """What the dashboard does with None: the first time a recording
    without a rejections file is opened, it detects disconnects and saves
    what it finds, so that the file exists from then on. The file is the
    one that preprocess reads, under derivatives/preprocess of the
    project root, for a raw recording stored per channel and for one
    stored as one parquet file."""

    def test_opening_a_recording_without_a_file_saves_one(self):
        try:
            from behapy import visuals
        except ImportError as e:  # the dashboard needs panel and holoviews
            self.skipTest(f"behapy.visuals not importable: {e}")
        from types import SimpleNamespace

        dropped = RecordingId(**dict(RECORDING, subject="s1"))
        whole = RecordingId(**dict(RECORDING, subject="s2"))
        writers = {"per channel": _write_channels, "one parquet file": _write_parquet}
        for stored, write in writers.items():
            with self.subTest(stored=stored), tempfile.TemporaryDirectory() as root:
                root = Path(root)
                write(root, dropped, _recording())
                write(root, whole, _recording(drop=None))
                _write_config(root)
                dataset = Dataset(root)
                logging.disable(logging.WARNING)
                try:
                    dashboard = visuals.PreprocessDashboard(root)
                    self.assertEqual(
                        [RecordingId(**row) for _, row in dashboard.raw_table.iterrows()],
                        [dropped, whole],
                    )
                    found = {}
                    files = set()
                    for row, rec in enumerate((dropped, whole)):
                        self.assertIsNone(dataset.load_rejections(rec))
                        self.assertIs(
                            dataset.preprocess(rec, "test"),
                            PreprocessStatus.NO_REJECTIONS_FILE,
                        )
                        # the callback of the table of recordings
                        dashboard.on_selection_change(SimpleNamespace(new=[row]))
                        # one file more under the root, and it is the file
                        # that preprocess reads
                        files.add(dataset.rejections_path(rec))
                        self.assertEqual(
                            set(root.rglob("*rejected-intervals*")), files
                        )
                        self.assertEqual(
                            dataset.rejections_path(rec),
                            root
                            / "derivatives/preprocess"
                            / f"sub-{rec.subject}/ses-a"
                            / f"sub-{rec.subject}_ses-a_task-t_run-1_label-L"
                            "_rejected-intervals.csv",
                        )
                        self.assertFalse((root / "rawdata/derivatives").exists())
                        found[rec] = dataset.load_rejections(rec)
                        # it holds the intervals that the dashboard holds
                        self.assertEqual(found[rec], dashboard.intervals)
                        # the recording has a file now, and is processed
                        self.assertIs(
                            dataset.preprocess(rec, "test"), PreprocessStatus.WRITTEN
                        )
                        # with the sequential fit that the config names
                        self.assertEqual(
                            dataset.load_preprocessed(rec, "test").fits["sig"]["method"],
                            "sequential",
                        )
                finally:
                    logging.disable(logging.NOTSET)
                self.assertEqual(dataset.rejections_path(whole).read_text(), HEADER)
                # nothing is disconnected in one recording, and the file says so
                self.assertIsInstance(found[whole], IntervalTree)
                self.assertEqual(len(found[whole]), 0)
                # the drop of the other is saved
                FindDisconnectsTests.assert_covers(self, found[dropped], DROP)

    def test_opening_a_recording_that_has_a_file_keeps_the_file(self):
        try:
            from behapy import visuals
        except ImportError as e:  # the dashboard needs panel and holoviews
            self.skipTest(f"behapy.visuals not importable: {e}")
        from types import SimpleNamespace

        # intervals marked by hand, none of them at the drop that
        # find_disconnects would find (600 to 660 s)
        by_hand = HEADER + "100.0,110.5\n900.25,905.0\n"
        marked = IntervalTree.from_tuples([(100.0, 110.5), (900.25, 905.0)])
        writers = {"per channel": _write_channels, "one parquet file": _write_parquet}
        for stored, write in writers.items():
            with self.subTest(stored=stored), tempfile.TemporaryDirectory() as root:
                root = Path(root)
                write(root, REC, _recording())
                _write_config(root)
                fn = _write_file(root, by_hand)
                dataset = Dataset(root)
                logging.disable(logging.WARNING)
                try:
                    dashboard = visuals.PreprocessDashboard(root)
                    dashboard.on_selection_change(SimpleNamespace(new=[0]))
                    # the dashboard holds the intervals of the file, and
                    # the file is as it was
                    self.assertEqual(dashboard.intervals, marked)
                    self.assertEqual(fn.read_text(), by_hand)
                    self.assertEqual(set(root.rglob("*rejected-intervals*")), {fn})
                    # the button replaces them by what find_disconnects
                    # finds, in the same file
                    dashboard.on_find_disconnects(None)
                    self.assertEqual(
                        dashboard.intervals, fp.find_disconnects(dashboard.raw_recording)
                    )
                    self.assertIsInstance(dashboard.raw_recording, Raw)
                    FindDisconnectsTests.assert_covers(self, dashboard.intervals, DROP)
                    self.assertEqual(dataset.load_rejections(REC), dashboard.intervals)
                    self.assertEqual(set(root.rglob("*rejected-intervals*")), {fn})
                finally:
                    logging.disable(logging.NOTSET)


if __name__ == "__main__":
    unittest.main()
