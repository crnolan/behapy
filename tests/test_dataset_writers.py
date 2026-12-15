"""The writers of raw recordings and events of ``Dataset`` and what they
record of their source: ``save_raw_channel``, ``save_raw``,
``save_events``, ``raw_sources``, ``events_source``, ``events_names``,
``raw_fingerprint`` and the ``"raw"`` change of ``preprocessed_is_stale``.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from intervaltree import IntervalTree

from behapy.config import PreprocessConfig
from behapy.containers import Raw
from behapy.dataset import Dataset, PreprocessStatus, RecordingId, name_problem

FS = 10.0
REC = RecordingId("s1", "a", "t", "1", "L")
SOURCE = {"format": "tdt", "path": "b1", "store": "A465"}


def _channels(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    return pd.DataFrame(
        {
            "sig": 60 * (1 + 0.4 * np.exp(-t / 300)) * (1 + 0.01 * rng.standard_normal(n)),
            "ctl": 80 * (1 + 0.2 * np.exp(-t / 400)) * (1 + 0.01 * rng.standard_normal(n)),
        },
        index=pd.Index(pd.to_timedelta(t + 2.0, unit="s"), name="time"),
    ).astype(np.float32)


def _raw(seed=0):
    return Raw(_channels(seed=seed), FS, {"sig": "signal", "ctl": "isosbestic"}, {"sig": "ctl"})


class NameTests(unittest.TestCase):
    def test_names_that_cannot_be_read_back(self):
        self.assertEqual(name_problem("Mag.02"), "")
        self.assertEqual(name_problem("a-b"), "")
        self.assertIn("'_'", name_problem("a_b", "subject"))
        self.assertIn("white space", name_problem("a b"))
        self.assertIn("empty", name_problem(""))
        self.assertIn("empty", name_problem(None))
        self.assertIn("':'", name_problem("a:b"))


class RawWriterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dataset = Dataset(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_raw_recording_is_written_as_load_raw_reads_it(self):
        raw = _raw()
        written = self.dataset.save_raw(REC, raw, sources={"sig": SOURCE})
        self.assertEqual(written, [self.dataset.raw_path(REC, "sig"), self.dataset.raw_path(REC, "ctl")])
        loaded = self.dataset.load_raw(REC)
        self.assertEqual(loaded.types, raw.types)
        self.assertEqual(loaded.references, {"sig": "ctl", "ctl": None})
        self.assertEqual(loaded.fs, FS)
        self.assertEqual(loaded.data.index[0], pd.Timedelta(2.0, unit="s"))
        np.testing.assert_array_equal(loaded.data["sig"].to_numpy(), raw.data["sig"].to_numpy())
        # the dtype of the samples is kept
        self.assertEqual(np.load(self.dataset.raw_path(REC, "sig")).dtype, np.float32)
        self.assertEqual(self.dataset.raw_sources(REC), {"ctl": None, "sig": SOURCE})
        meta = json.loads(self.dataset.raw_path(REC, "sig", "json").read_text())
        self.assertEqual(
            meta, {"fs": FS, "start_time": 2.0, "type": "signal", "reference": "ctl", "source": SOURCE}
        )
        # no temporary file stays
        self.assertEqual(
            sorted(p.name for p in self.dataset.raw_path(REC, "sig").parent.iterdir()),
            sorted(f"{REC.stem}_channel-{c}.{e}" for c in ("sig", "ctl") for e in ("npy", "json")),
        )

    def test_existing_files_are_replaced_only_with_overwrite(self):
        self.dataset.save_raw(REC, _raw())
        with self.assertRaises(FileExistsError):
            self.dataset.save_raw(REC, _raw(seed=1))
        with self.assertRaises(FileExistsError):
            self.dataset.save_raw_channel(REC, "sig", np.zeros(5), FS)
        self.dataset.save_raw(REC, _raw(seed=1), overwrite=True)
        np.testing.assert_array_equal(
            self.dataset.load_raw(REC).data["sig"].to_numpy(), _raw(seed=1).data["sig"].to_numpy()
        )

    def test_what_is_not_written(self):
        for rec, channel in (
            (RecordingId("s_1", "a", "t", "1", "L"), "sig"),
            (REC, "sig_2"),
            (REC, ""),
        ):
            with self.subTest(rec=rec, channel=channel), self.assertRaises(ValueError):
                self.dataset.save_raw_channel(rec, channel, np.zeros(5), FS)
        with self.assertRaisesRegex(ValueError, "one row"):
            self.dataset.save_raw_channel(REC, "sig", np.zeros((2, 5)), FS)
        with self.assertRaisesRegex(ValueError, "sampling rate"):
            self.dataset.save_raw_channel(REC, "sig", np.zeros(5), 0.0)
        self.assertEqual(self.dataset.recordings(), [])
        # a recording stored as one parquet file
        fn = self.dataset.raw_path(REC)
        fn.parent.mkdir(parents=True)
        fn.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "parquet"):
            self.dataset.save_raw_channel(REC, "sig", np.zeros(5), FS)

    def test_a_bad_name_writes_no_channel(self):
        raw = Raw(_channels().rename(columns={"ctl": "c_tl"}), FS,
                  {"sig": "signal", "c_tl": "isosbestic"}, {"sig": "c_tl"})
        with self.assertRaises(ValueError):
            self.dataset.save_raw(REC, raw)
        self.assertFalse(self.dataset.raw_path(REC, "sig").exists())


class EventsWriterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dataset = Dataset(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_events_are_written_as_load_events_reads_them(self):
        events = pd.DataFrame(
            {"onset": [3.0, 1.5], "duration": [0.0, 0.5], "event_id": ["mag", "lp"], "x": [1, 2]}
        )
        fn = self.dataset.save_events(REC, events, source=SOURCE)
        self.assertEqual(fn, self.dataset.events_path(REC))
        self.assertEqual(
            fn.read_bytes(), b"onset,duration,event_id,x\n1.5,0.5,lp,2\n3.0,0.0,mag,1\n"
        )
        loaded = self.dataset.load_events(REC)
        self.assertEqual(list(loaded.index.get_level_values("event_id")), ["lp", "mag"])
        self.assertEqual(self.dataset.events_source(REC), SOURCE)
        # what load_events returns can be written back as it is
        self.dataset.save_events(REC, loaded, overwrite=True)
        self.assertEqual(
            fn.read_bytes(), b"onset,duration,event_id,x\n1.5,0.5,lp,2\n3.0,0.0,mag,1\n"
        )
        # replaced without a source: the old record goes
        self.assertIsNone(self.dataset.events_source(REC))

    def test_named_events_files(self):
        index = pd.Index([1.0, 2.0], name="onset")
        self.dataset.save_events(REC, pd.DataFrame({"event_id": ["a", "b"]}, index=index))
        self.dataset.save_events(REC, pd.DataFrame({"event_id": ["frame"] * 2}, index=index),
                                 name="sync")
        self.assertEqual(self.dataset.events_names(REC), ["events", "sync"])
        sync = self.dataset.load_events(REC, name="sync")
        self.assertEqual(list(sync["duration"]), [0.0, 0.0])
        self.assertEqual(list(sync.index.get_level_values("event_id")), ["frame"] * 2)
        # all the runs, by name (a run needs a raw recording to be listed)
        self.dataset.save_raw(REC, _raw())
        self.assertEqual(len(self.dataset.load_events(name="sync")), 2)
        with self.assertRaises(FileExistsError):
            self.dataset.save_events(REC, pd.DataFrame({"event_id": ["a"]}, index=index[:1]))
        with self.assertRaises(ValueError):
            self.dataset.save_events(REC, pd.DataFrame({"x": [1]}), overwrite=True)
        with self.assertRaises(ValueError):
            self.dataset.save_events(REC, pd.DataFrame({"event_id": ["a"]}, index=index[:1]),
                                     name="a_b")


class RawChangeTests(unittest.TestCase):
    def test_a_recording_imported_again_makes_its_stored_result_stale(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            dataset.save_raw(REC, _raw())
            dataset.save_config(PreprocessConfig.from_dict(
                {"downsample_factor": 1, "normalisation": {"isosbestic": "sequential"}}
            ))
            dataset.save_rejections(REC, IntervalTree())
            fingerprint = dataset.raw_fingerprint(REC)
            self.assertEqual(len(fingerprint), 64)
            self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)
            self.assertEqual(dataset.preprocessed_is_stale(REC, "dff"), [])
            # the same data again: no change
            dataset.save_raw(REC, _raw(), overwrite=True)
            self.assertEqual(dataset.raw_fingerprint(REC), fingerprint)
            self.assertEqual(dataset.preprocessed_is_stale(REC, "dff"), [])
            dataset.save_raw(REC, _raw(seed=2), overwrite=True)
            self.assertNotEqual(dataset.raw_fingerprint(REC), fingerprint)
            self.assertEqual(dataset.preprocessed_is_stale(REC, "dff"), ["raw"])
            self.assertEqual(dataset.raw_fingerprint(RecordingId("x", "a", "t", "1", "L")), "")

    def test_the_ends_of_a_long_file_count(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            n = 100_000
            dataset.save_raw_channel(REC, "sig", np.zeros(n, np.float32), FS)
            first = dataset.raw_fingerprint(REC)
            samples = np.zeros(n, np.float32)
            samples[-1] = 1.0
            dataset.save_raw_channel(REC, "sig", samples, FS, overwrite=True)
            self.assertNotEqual(dataset.raw_fingerprint(REC), first)


if __name__ == "__main__":
    unittest.main()
