"""The containers of a recording, the version of the package, the one
conversion of an index to seconds, and the line ends of what is written.

``Raw`` and ``Preprocessed`` hold the sampling rate, the types and
references of the channels and the fit records as fields; nothing is kept
in ``DataFrame.attrs``. What ``Dataset`` loads and stores has its tests in
test_dataset.py, and ``Derivative`` with it.
"""
import ast
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from intervaltree import IntervalTree

import behapy
from behapy import containers, fp
from behapy.config import PreprocessConfig
from behapy.containers import QUANTITIES, OldFormatError, Preprocessed, Raw
from behapy.dataset import Dataset, PreprocessStatus, RecordingId

FS = 10.0
REC = RecordingId("s1", "a", "t", "1", "L")
SRC = Path(behapy.__file__).resolve().parents[1]


def _channels(n=2000, fs=FS, seed=0):
    """A signal, its isosbestic control and a channel that is neither."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    return pd.DataFrame(
        {
            "sig": 60 * (1 + 0.4 * np.exp(-t / 300)) * (1 + 0.01 * rng.standard_normal(n)),
            "ctl": 80 * (1 + 0.2 * np.exp(-t / 400)) * (1 + 0.01 * rng.standard_normal(n)),
            "aux": rng.standard_normal(n),
        },
        index=pd.Index(pd.to_timedelta(t, unit="s"), name="time"),
    )


TYPES = {"sig": "signal", "ctl": "isosbestic", "aux": "other"}


class RawTests(unittest.TestCase):
    def test_fields(self):
        data = _channels()
        raw = Raw(data, FS, TYPES, {"sig": "ctl"}, id=REC)
        self.assertIs(raw.data, data)
        self.assertEqual(raw.fs, FS)
        self.assertIs(type(raw.fs), float)
        self.assertEqual(raw.types, TYPES)
        # every channel has an entry in references
        self.assertEqual(raw.references, {"sig": "ctl", "ctl": None, "aux": None})
        self.assertEqual(raw.id, REC)
        self.assertEqual(raw.signals, ["sig"])
        self.assertIsNone(Raw(data, FS, TYPES, {}).id)
        self.assertEqual(
            repr(raw), f"Raw({REC}: 2000 samples at 10 Hz, channels ['sig', 'ctl', 'aux'])"
        )
        self.assertEqual(
            repr(Raw(data, FS, TYPES, {})),
            "Raw(2000 samples at 10 Hz, channels ['sig', 'ctl', 'aux'])",
        )
        # a whole number is a rate
        self.assertIs(type(Raw(data, 10, TYPES, {}).fs), float)
        self.assertEqual(Raw(data, np.float32(10.0), TYPES, {}).fs, 10.0)

    def test_the_dicts_are_its_own(self):
        types, references = dict(TYPES), {"sig": "ctl"}
        raw = Raw(_channels(), FS, types, references)
        types["sig"] = "other"
        references["sig"] = None
        self.assertEqual(raw.types["sig"], "signal")
        self.assertEqual(raw.references["sig"], "ctl")

    def test_signals_are_in_the_order_of_the_columns(self):
        data = _channels().rename(columns={"aux": "b", "sig": "c", "ctl": "a"})
        raw = Raw(data, FS, {"a": "signal", "b": "signal", "c": "signal"}, {})
        self.assertEqual(raw.signals, ["c", "a", "b"])
        self.assertEqual(Raw(data, FS, {"a": "x", "b": "y", "c": "z"}, {}).signals, [])

    def test_what_it_refuses(self):
        data = _channels()
        for fs in (0, -10.0, float("nan"), float("inf"), "10", None, True):
            with self.subTest(fs=fs), self.assertRaisesRegex(
                ValueError, "fs must be the sampling rate in Hz"
            ):
                Raw(data, fs, TYPES, {})
        with self.assertRaisesRegex(ValueError, r"types has no entry for the channel\(s\) \['aux'\]"):
            Raw(data, FS, {"sig": "signal", "ctl": "isosbestic"}, {})
        with self.assertRaisesRegex(ValueError, "The reference of channel 'sig' is 'iso'"):
            Raw(data, FS, TYPES, {"sig": "iso"})
        for other in (data["sig"], data.to_numpy(), None):
            with self.assertRaisesRegex(TypeError, "data must be a DataFrame"):
                Raw(other, FS, TYPES, {})

    def test_attrs_are_neither_read_nor_written(self):
        data = _channels()
        data.attrs = {"fs": 1000.0, "types": {"sig": "other"}, "note": "kept"}
        raw = Raw(data, FS, TYPES, {"sig": "ctl"})
        self.assertEqual((raw.fs, raw.types["sig"]), (FS, "signal"))
        self.assertEqual(data.attrs, {"fs": 1000.0, "types": {"sig": "other"}, "note": "kept"})


class PreprocessedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = _channels()
        data.iloc[500:530] = np.nan
        cls.raw = Raw(data, FS, TYPES, {"sig": "ctl"}, id=REC)
        cls.config = PreprocessConfig.from_dict({"normalisation": {"isosbestic": "sequential"}})
        cls.pre = fp.normalise(cls.raw, cls.config)

    def test_fields(self):
        pre, raw = self.pre, self.raw
        self.assertIsInstance(pre, Preprocessed)
        self.assertEqual(list(pre.data.columns.names), ["signal", "quantity"])
        self.assertEqual(
            list(pre.data.columns),
            [("sig", q) for q in ("dff", "raw", "baseline", "control_raw", "control_baseline")],
        )
        self.assertTrue(pre.data.index.equals(raw.data.index))
        self.assertEqual(pre.fs, FS)
        self.assertEqual(pre.types, raw.types)
        self.assertEqual(pre.references, raw.references)
        self.assertEqual(pre.id, REC)
        self.assertEqual(pre.config, self.config.to_dict())
        self.assertEqual(list(pre.fits), ["sig"])
        self.assertEqual(pre.signals, ["sig"])
        self.assertEqual(pre.data.attrs, {})
        self.assertEqual(raw.data.attrs, {})
        self.assertEqual(repr(pre), f"Preprocessed({REC}: 2000 samples at 10 Hz, signals ['sig'])")
        # the quantities of a signal are in the order of QUANTITIES
        order = [q for q in QUANTITIES if q in pre["sig"].columns]
        self.assertEqual(list(pre["sig"].columns), order)
        self.assertEqual(
            QUANTITIES,
            ("dff", "raw", "baseline", "control_raw", "control_baseline", "control_ratio",
             "highpass", "lowpass"),
        )
        self.assertNotIn("z", QUANTITIES)

    def test_the_columns_of_a_signal(self):
        pre = self.pre
        own = pre["sig"]
        self.assertEqual(list(own.columns), ["dff", "raw", "baseline", "control_raw", "control_baseline"])
        pd.testing.assert_series_equal(own["dff"], pre.data[("sig", "dff")], check_names=False)
        pd.testing.assert_series_equal(own.dff, own["dff"])
        np.testing.assert_array_equal(own["raw"].to_numpy(), self.raw.data["sig"].to_numpy())
        np.testing.assert_array_equal(own["control_raw"].to_numpy(), self.raw.data["ctl"].to_numpy())
        # a channel that is no signal is no key
        for name in ("ctl", "aux", "dff", "nothing", ("sig", "dff")):
            with self.subTest(name=name), self.assertRaisesRegex(
                KeyError, r"its signals are \['sig'\]"
            ):
                pre[name]

    def test_z(self):
        pre = self.pre
        z, dff = pre.z("sig"), pre["sig"]["dff"]
        self.assertEqual(z.name, "z")
        self.assertTrue(z.index.equals(dff.index))
        valid = dff.notna().to_numpy()
        self.assertEqual(int((~valid).sum()), 30)
        np.testing.assert_array_equal(z.isna().to_numpy(), ~valid)
        values = dff.to_numpy()[valid]
        np.testing.assert_allclose(
            z.to_numpy()[valid], (values - values.mean()) / values.std(ddof=1), rtol=1e-12
        )
        # z is computed, not stored
        self.assertNotIn(("sig", "z"), pre.data.columns)
        with self.assertRaisesRegex(KeyError, "its signals are"):
            pre.z("ctl")

    def test_two_signals(self):
        data = _channels().rename(columns={"aux": "red"})
        data["red"] = 50 + data["red"]
        raw = Raw(
            data, FS, {"sig": "signal", "ctl": "isosbestic", "red": "signal"}, {"sig": "ctl"}
        )
        config = PreprocessConfig.from_dict(
            {"normalisation": {"isosbestic": "sequential", "raw": "debleach"}}
        )
        pre = fp.normalise(raw, config)
        self.assertEqual(pre.signals, ["sig", "red"])
        self.assertEqual(list(pre.fits), ["sig", "red"])
        self.assertEqual(list(pre["red"].columns), ["dff", "raw", "baseline"])
        self.assertEqual(
            (pre.fits["sig"]["method"], pre.fits["red"]["method"]), ("sequential", "debleach")
        )

    def test_what_it_refuses(self):
        pre = self.pre
        for fs in (0, float("nan"), "10", None):
            with self.subTest(fs=fs), self.assertRaisesRegex(ValueError, "fs must be the sampling rate"):
                Preprocessed(pre.data, fs, pre.fits, pre.types, pre.references)
        three = pre.data.copy()
        three.columns = pd.MultiIndex.from_tuples(
            [("sig", "sig", q) for _, q in pre.data.columns]
        )
        for data in (three, self.raw.data, pre.data[("sig", "dff")], None):
            with self.assertRaisesRegex(ValueError, r"the two column levels \(signal, quantity\)"):
                Preprocessed(data, FS, pre.fits, pre.types, pre.references)

    def test_the_exported_names(self):
        self.assertEqual(
            containers.__all__,
            ["Raw", "Preprocessed", "Derivative", "Analysis", "OldFormatError", "QUANTITIES"],
        )
        self.assertTrue(issubclass(OldFormatError, ValueError))


class NormaliseArgumentTests(unittest.TestCase):
    def test_normalise_takes_a_raw_and_a_config(self):
        data = _channels()
        raw = Raw(data, FS, TYPES, {"sig": "ctl"})
        with_attrs = data.copy()
        with_attrs.attrs = {"fs": FS, "types": TYPES, "references": {"sig": "ctl"}}
        for other in (data, with_attrs, data["sig"], data.to_numpy(), None):
            with self.assertRaisesRegex(
                TypeError, r"normalise takes a behapy.containers.Raw, not \w+; Raw\(data, fs"
            ):
                fp.normalise(other, PreprocessConfig())
        with self.assertRaisesRegex(TypeError, "config must be a behapy.config.PreprocessConfig, not dict"):
            fp.normalise(raw, {"normalisation": {"isosbestic": "sequential"}})

    def test_the_recording_given_is_not_changed(self):
        data = _channels()
        before = data.copy()
        raw = Raw(data, FS, TYPES, {"sig": "ctl"})
        fp.normalise(raw, PreprocessConfig.from_dict({"normalisation": {"isosbestic": "debleach"}}))
        pd.testing.assert_frame_equal(raw.data, before)
        self.assertEqual((raw.fs, raw.types, raw.references),
                         (FS, TYPES, {"sig": "ctl", "ctl": None, "aux": None}))


class VersionTests(unittest.TestCase):
    """``behapy.__version__``: the version of the installed package, and
    ``"unknown"`` for a source tree without one."""

    def _installed(self):
        try:
            return importlib.metadata.version("behapy")
        except importlib.metadata.PackageNotFoundError:
            return "unknown"

    def test_it_is_that_of_the_installed_package_or_unknown(self):
        self.assertIsInstance(behapy.__version__, str)
        self.assertEqual(behapy.__version__, self._installed())
        # the names that the lookup needs are not left in the package
        for name in ("version", "PackageNotFoundError"):
            self.assertFalse(hasattr(behapy, name), name)

    def _run(self, code):
        env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"}
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip()

    def test_with_and_without_an_installed_package(self):
        head = "import importlib.metadata as m\n"
        tail = "import behapy\nprint(behapy.__version__)\n"
        missing = (
            "def version(name):\n"
            "    raise m.PackageNotFoundError(name)\n"
            "m.version = version\n"
        )
        self.assertEqual(self._run(head + missing + tail), "unknown")
        found = "m.version = lambda name: {'behapy': '9.8.7'}[name]\n"
        self.assertEqual(self._run(head + found + tail), "9.8.7")
        # importing the package loads none of the heavy modules
        loaded = self._run(
            "import sys\nimport behapy\n"
            "print([m for m in ('torch', 'panel', 'holoviews', 'tdt') if m in sys.modules])\n"
        )
        self.assertEqual(loaded, "[]")

    def test_a_stored_recording_names_the_version_that_wrote_it(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            data = _channels()[["sig", "ctl"]]
            fn = dataset.raw_path(REC)
            fn.parent.mkdir(parents=True)
            data.to_parquet(fn)
            fn.with_suffix(".json").write_text(json.dumps(
                {"fs": FS, "types": {"sig": "signal", "ctl": "isosbestic"},
                 "references": {"sig": "ctl"}}
            ))
            dataset.save_rejections(REC, IntervalTree())
            dataset.save_config(PreprocessConfig.from_dict(
                {"downsample_factor": 1, "normalisation": {"isosbestic": "sequential"}}
            ))
            self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)
            meta = json.loads(dataset.preprocessed_path(REC, "dff", "json").read_text())
            self.assertEqual(meta["behapy_version"], behapy.__version__)
            self.assertEqual(list(meta)[:2], ["format_version", "behapy_version"])
            recordings = dataset.derivative("dff").recordings
            self.assertEqual(list(recordings["behapy_version"]), [behapy.__version__])


class IndexSecondsTests(unittest.TestCase):
    """``fp.index_seconds``, the one conversion of an index to seconds."""

    def test_a_timedelta_index_to_the_last_bit(self):
        for fs in (10.0, 1017.2526245117188, 6103.515625):
            for start in (0.0, 12.5, 3600.123456789):
                with self.subTest(fs=fs, start=start):
                    t = start + np.arange(20000) / fs
                    index = pd.to_timedelta(t, unit="s")
                    self.assertEqual(str(index.dtype), "timedelta64[ns]")
                    seconds = fp.index_seconds(index)
                    self.assertEqual(seconds.dtype, np.float64)
                    # the three forms that the package had before; the
                    # third gives other last bits from pandas 3.1, and
                    # the package keeps the first two
                    np.testing.assert_array_equal(seconds, index.asi8 / 1e9)
                    np.testing.assert_array_equal(
                        seconds, index.to_numpy().view("int64") / 1e9
                    )
                    if tuple(int(v) for v in pd.__version__.split(".")[:2]) < (3, 1):
                        np.testing.assert_array_equal(seconds, index.total_seconds().to_numpy())

    def test_other_units(self):
        t = np.arange(5000) / 8.0
        for unit in ("s", "ms", "us", "ns"):
            with self.subTest(unit=unit):
                index = pd.to_timedelta(t, unit="s").as_unit(unit)
                expected = np.floor(t) if unit == "s" else t
                seconds = fp.index_seconds(index)
                np.testing.assert_array_equal(seconds, expected)
                self.assertEqual(seconds.dtype, np.float64)

    def test_nat_is_nan(self):
        index = pd.TimedeltaIndex([pd.Timedelta(1.5, "s"), pd.NaT, pd.Timedelta(3, "s")])
        np.testing.assert_array_equal(fp.index_seconds(index), [1.5, np.nan, 3.0])

    def test_an_index_of_seconds(self):
        t = 2.5 + np.arange(1000) / 1017.2526245117188
        seconds = fp.index_seconds(pd.Index(t, name="time"))
        np.testing.assert_array_equal(seconds, t)
        self.assertEqual(seconds.dtype, np.float64)
        whole = fp.index_seconds(pd.RangeIndex(5))
        np.testing.assert_array_equal(whole, [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual(whole.dtype, np.float64)
        np.testing.assert_array_equal(
            fp.index_seconds(pd.Index(t.astype(np.float32))), t.astype(np.float32).astype(np.float64)
        )


MEDPC_FILE = """File: C:\\MED-PC\\Data\\!2024-01-02_10h00m.Subject s1
Start Date: 01/02/24
End Date: 01/02/24
Subject: s1
Experiment: exp
Group: g
Box: 1
Start Time: 10:00:00
End Time: 11:00:00
MSN: program
T:
     0:        1.500        2.250       10.000       12.125       20.000
E:
     0:        1.000        2.000        1.000        2.000        1.000
"""


class LineEndTests(unittest.TestCase):
    """Every text file that behapy writes has LF line ends, on Windows
    as elsewhere."""

    def assertLF(self, fn, lines=None):
        content = Path(fn).read_bytes()
        self.assertNotIn(b"\r", content, fn)
        self.assertGreater(len(content), 0, fn)
        if lines is not None:
            self.assertEqual(content.count(b"\n"), lines, fn)

    def test_the_files_of_a_dataset(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            data = _channels()[["sig", "ctl"]]
            fn = dataset.raw_path(REC)
            fn.parent.mkdir(parents=True)
            data.to_parquet(fn)
            fn.with_suffix(".json").write_text(json.dumps(
                {"fs": FS, "types": {"sig": "signal", "ctl": "isosbestic"},
                 "references": {"sig": "ctl"}}
            ))
            dataset.save_config(PreprocessConfig.from_dict(
                {"downsample_factor": 1, "normalisation": {"isosbestic": "sequential"}}
            ))
            dataset.save_rejections(REC, IntervalTree.from_tuples([(50.0, 53.0), (90.0, 91.5)]))
            dataset.save_overrides(REC, {"joint": {"gap_step_kind": "keep"}})
            self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)
            self.assertLF(dataset.config_path())
            self.assertLF(dataset.rejections_path(REC), lines=3)
            self.assertLF(dataset.overrides_path(REC))
            self.assertLF(dataset.preprocessed_path(REC, "dff", "json"))
            self.assertGreater(dataset.config_path().read_bytes().count(b"\n"), 5)

    def test_the_events_of_a_medpc_file(self):
        from behapy import medpc

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            source = root / "session.txt"
            source.write_text(MEDPC_FILE)
            medpc.events_to_bids(
                root, source, "s1", "a", "t", "1", "T", "E", event_map={1: "lp", 2: "mag"}
            )
            fn = root / "rawdata/sub-s1/ses-a/sub-s1_ses-a_task-t_run-1_events.csv"
            self.assertLF(fn, lines=6)
            events = pd.read_csv(fn)
            self.assertEqual(list(events.columns), ["onset", "duration", "event_id"])
            self.assertEqual(list(events["event_id"]), ["lp", "mag", "lp", "mag", "lp"])
            # the onsets are kept, in seconds, as Dataset.load_events reads them
            loaded = Dataset(root).load_events(RecordingId("s1", "a", "t", "1", "x"))
            self.assertEqual(
                list(loaded.index.get_level_values("onset").total_seconds()),
                [1.5, 2.25, 10.0, 12.125, 20.0],
            )

    def test_every_writer_of_text_names_the_line_end(self):
        # by the syntax tree of the package: to_csv with lineterminator,
        # and open for writing text and write_text with newline. (It also
        # covers the two files of the medpc2csv command.)
        found = []
        for fn in sorted((SRC / "behapy").rglob("*.py")):
            tree = ast.parse(fn.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
                keywords = {
                    k.arg: k.value.value for k in node.keywords
                    if isinstance(k.value, ast.Constant)
                }
                where = f"{fn.relative_to(SRC).as_posix()}:{node.lineno}"
                if name == "to_csv":
                    found.append((where, keywords.get("lineterminator")))
                elif name == "write_text":
                    found.append((where, keywords.get("newline")))
                elif name == "open" and isinstance(func, ast.Name):
                    mode = keywords.get("mode")
                    if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                        mode = node.args[1].value
                    if mode and "b" not in mode and set(mode) & set("wxa"):
                        found.append((where, keywords.get("newline")))
        self.assertGreaterEqual(len(found), 12)
        self.assertEqual([where for where, end in found if end != "\n"], [])

    def test_the_files_of_a_tdt_block(self):
        try:
            from behapy import tdt
        except ImportError as e:  # needs the tdt package
            self.skipTest(f"behapy.tdt not importable: {e}")
        block = SimpleNamespace(
            streams={"x465": SimpleNamespace(fs=1017.25, start_time=0.0, data=np.arange(100.0))},
            epocs={
                "PtAB": SimpleNamespace(
                    onset=np.array([1.0, 2.0, 3.0, 4.0]), data=np.array([1.0, 0.0, 3.0, 0.0])
                ),
                "Cam1": SimpleNamespace(
                    onset=np.array([1.0, 5.0]), offset=np.array([2.0, 7.5]), data=np.array([1.0, 2.0])
                ),
            },
        )
        rows = pd.DataFrame(
            {
                "subject": "s1", "session": "a", "task": "t", "run": "1", "block": "b",
                "label": ["L", "ttl", "cam"],
                "channel": ["sig", None, None],
                "reference": ["ctl", None, None],
                "type": ["signal", "epoc", "bounded_epoc"],
                "tdt_id": ["x465", "PtAB", "Cam1"],
            }
        )
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            for _, row in rows.iterrows():
                tdt.convert_stream(row, block, root)
            self.assertLF(dataset.raw_path(REC, "sig", "json"), lines=6)
            for label, lines in (("ttl", 4), ("cam", 3)):
                rec = RecordingId("s1", "a", "t", "1", label)
                self.assertLF(dataset.events_path(rec, name=label), lines=lines)

    def test_the_report_of_the_converter(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "etc").mkdir()
            (root / "etc" / "preprocess.json").write_text("{}")
            (root / "scripts").mkdir()
            (root / "scripts" / "run.py").write_bytes(
                b"import behapy.fp as fp\r\nx = fp.normalise(frame)\r\n"
            )
            report = root / "report.txt"
            done = subprocess.run(
                [sys.executable, "-m", "behapy.convert", str(root), "--report", str(report)],
                capture_output=True, text=True,
                env={**os.environ, "PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"},
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertLF(report)
            self.assertGreater(report.read_bytes().count(b"\n"), 10)
            # the script is listed and not rewritten
            self.assertIn("fp.normalise", report.read_text(encoding="utf-8"))
            self.assertIn(b"\r\n", (root / "scripts" / "run.py").read_bytes())


if __name__ == "__main__":
    unittest.main()


class ConcatByKeyTests(unittest.TestCase):
    """The events of recordings put together, as pd.concat puts them."""

    def test_as_pd_concat(self):
        from behapy.containers import concat_by_key

        def events(onsets, types, **columns):
            index = pd.MultiIndex.from_arrays(
                [pd.to_timedelta(onsets, unit="s"), types], names=["onset", "event_id"]
            )
            return pd.DataFrame({"duration": 0.1, **columns}, index=index)

        frames = {
            ("s1", "a", "t", "1", "L"): events([1.0, 2.5, 2.5], ["pel", "mag", "pel"]),
            ("s1", "b", "t", "1", "L"): events([0.5], ["mag"], trial=[3]),
            ("s2", "a", "t", "1", "L"): events([], []),
            ("s2", "b", "t", "1", "L"): events([7.0, 3.0], ["lp", "lp"]),
        }
        names = ["subject", "session", "task", "run", "label"]
        expected = pd.concat(frames, names=names)
        got = concat_by_key(frames, names)
        pd.testing.assert_frame_equal(got, expected, check_exact=True)
        self.assertEqual([lv.dtype for lv in got.index.levels], [lv.dtype for lv in expected.index.levels])
        # one key per level of one name
        one = {"x": frames[("s1", "a", "t", "1", "L")], "y": frames[("s1", "b", "t", "1", "L")]}
        pd.testing.assert_frame_equal(concat_by_key(one, ["k"]), pd.concat(one, names=["k"]))
        with self.assertRaises(ValueError):
            concat_by_key({}, names)
