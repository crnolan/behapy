"""``behapy.importers``: profiles, plans, their checks and status, the
import of fake TDT blocks and of MedPC files, clock alignment, and the
commands ``behapy import`` and ``behapy tdt2bids``.

The TDT blocks are folders with an empty ``.tsq`` file and a
``Notes.txt``; their headers and samples come from ``FakeBlocks`` through
a patch of ``tdt.read_block``.
"""

import datetime
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from behapy import console
from behapy.config import PreprocessConfig
from behapy.dataset import Dataset, RecordingId

try:
    from behapy import importers
    from behapy.importers import tdt as tdt_importer
    from tdt import StructType
except ImportError as e:  # needs the tdt package
    raise unittest.SkipTest(f"behapy.importers not importable: {e}")
from behapy.importers import (
    EventStore,
    Profile,
    SourceInfo,
    StoreInfo,
    field_parts,
    fit_clock,
    map_boxes,
    plan_from_map,
    plan_to_map,
    profile_from_map,
    render,
    run_import,
    scan_sources,
    source_fields,
    source_names,
    split_parts,
    template_problem,
)

FS = 100.0
N = 50
START = datetime.datetime(2026, 1, 2, 10, 0, 0)

PROFILE = {
    "format": "tdt",
    "source_root": "src",
    "streams": [
        {"store": "A465", "box": "A", "type": "signal", "channel": "GCaMP",
         "reference": "iso", "label": "DLS"},
        {"store": "A405", "box": "A", "type": "isosbestic", "channel": "iso", "label": "DLS"},
        {"store": "B465", "box": "B", "type": "signal", "channel": "GCaMP",
         "reference": "iso", "label": "DLS"},
        {"store": "B405", "box": "B", "type": "isosbestic", "channel": "iso", "label": "DLS"},
    ],
    "events": [
        {"store": "PrtA", "box": "A", "names": {"0": "lp", "1": "mag"}},
        {"store": "PrtB", "box": "B", "names": {"0": "lp", "1": "mag"}},
        {"store": "Cam1", "events": "sync", "decode": "bounded", "names": {"1": "frame"}},
    ],
    "names": {
        "subject": {"A": "{Subject.1}", "B": "{Subject.2}"},
        "session": "{path.-1}",
        "task": "{path.-1.1}",
        "run": "01",
    },
    "short_ids": True,
}


def _port():
    # bit 0 on at 1 s, bit 1 on at 2 s, both off at 3 s
    return SimpleNamespace(onset=np.array([1.0, 2.0, 3.0]), data=np.array([1.0, 3.0, 0.0]))


def _camera():
    return SimpleNamespace(onset=np.array([0.5, 1.5]), offset=np.array([0.6, 1.6]),
                           data=np.array([1.0, 1.0]))


def _stream(value, fs=FS, start=0.0, channels=1):
    data = np.full(N, value, dtype=np.float32)
    if channels > 1:
        data = np.stack([data + c for c in range(channels)])
    return SimpleNamespace(fs=fs, start_time=start, data=data, channel=list(range(1, channels + 1)))


class FakeBlocks:
    """Blocks on disk, whose headers and samples are held here."""

    def __init__(self, root):
        self.root = Path(root)
        self.blocks = {}
        self.reads = []

    def add(self, path, subject="046139_40", streams=None, epocs=None, start=START):
        folder = self.root / path
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "block.tsq").write_bytes(b"")
        (folder / "Notes.txt").write_text(
            f"Experiment: exp\nSubject: {subject}\nUser: me\n\nNote 1: x\n"
        )
        if streams is None:
            streams = {"A465": _stream(1.0), "A405": _stream(2.0),
                       "B465": _stream(3.0), "B405": _stream(4.0)}
        if epocs is None:
            epocs = {"PrtA": _port(), "PrtB": _port(), "Cam1": _camera()}
        self.blocks[self._key(folder)] = SimpleNamespace(streams=streams, epocs=epocs, start=start)
        return folder

    @staticmethod
    def _key(path):
        return str(Path(path).resolve())

    def read_block(self, path, headers=0, store=None, evtype=None, **kwargs):
        block = self.blocks[self._key(path)]
        if headers == 1:
            stores = {}
            for name, s in block.streams.items():
                stores[name] = SimpleNamespace(name=name, type_str="streams", fs=s.fs,
                                               chan=np.array(s.channel))
            for name in block.epocs:
                stores[name] = SimpleNamespace(name=name, type_str="epocs")
            t0 = block.start.timestamp()
            # tdt gives its structures as StructType, a dict that keeps its
            # entries as attributes: `key in` it is always false
            return SimpleNamespace(stores=StructType(stores), start_time=np.array([t0]),
                                   stop_time=np.array([t0 + N / FS]))
        self.reads.append((Path(path).name, tuple(store)))
        return SimpleNamespace(
            streams=StructType({k: v for k, v in block.streams.items() if k in store}),
            epocs=StructType({k: v for k, v in block.epocs.items() if k in store}),
        )

    def patch(self):
        return mock.patch.object(tdt_importer, "_read_block", side_effect=self.read_block)


class _Project(unittest.TestCase):
    """A project with blocks under ``src/``."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dataset = Dataset.create(self.root / "project")
        self.blocks = FakeBlocks(self.root / "project" / "src")
        self.blocks.add("Rig1/Mag-01")
        self.blocks.add("Rig1/Mag-02", subject="046141_42")
        patcher = self.blocks.patch()
        patcher.start()
        self.addCleanup(patcher.stop)
        self.profile = Profile.from_dict(PROFILE)

    def tearDown(self):
        self.tmp.cleanup()

    def scan(self, profile=None):
        profile = profile or self.profile
        return scan_sources(importers.source_root(self.dataset, profile), profile.format,
                            profile.include)

    def plan(self, profile=None):
        profile = profile or self.profile
        return importers.plan_project(self.dataset, profile, self.scan(profile))


class ProfileTests(unittest.TestCase):
    def test_a_profile_is_its_dict(self):
        profile = Profile.from_dict(PROFILE)
        self.assertEqual(Profile.from_dict(profile.to_dict()), profile)
        self.assertEqual(profile.boxes(), ["A", "B"])
        self.assertEqual(profile.event("Cam1").decode, "bounded")
        self.assertEqual(profile.names["run"], "01")
        self.assertEqual(profile.names["subject"], {"A": "{Subject.1}", "B": "{Subject.2}"})
        self.assertTrue(profile.short_ids)
        # a name not given takes the default
        self.assertEqual(Profile.from_dict(dict(PROFILE, names={})).names["session"], "{path.-1}")
        # the rules of an earlier draft are refused, with what a name is now
        with self.assertRaisesRegex(ValueError, "a name is a template now"):
            Profile.from_dict(dict(PROFILE, names={"run": {"value": "01"}}))

    def test_what_a_profile_cannot_hold(self):
        for data in (
            dict(PROFILE, stores=[]),
            dict(PROFILE, streams=[{"type": "signal"}]),
            dict(PROFILE, names={"subject": {"from": "nowhere"}}),
            dict(PROFILE, names={"animal": "x"}),
            dict(PROFILE, names={"subject": 3}),
            dict(PROFILE, edits=[{"source": "a", "colour": "red"}]),
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                Profile.from_dict(data)

    def test_edits(self):
        profile = Profile.from_dict(PROFILE)
        edited = profile.with_edit("Rig1/Mag-01", "B", subject="S07")
        edited = edited.with_edit("Rig1/Mag-01", None, "A465", label="DMS")
        self.assertEqual(profile.edits, [])
        self.assertEqual([e.to_dict() for e in edited.edits], [
            {"source": "Rig1/Mag-01", "box": "B", "subject": "S07"},
            {"source": "Rig1/Mag-01", "store": "A465", "label": "DMS"},
        ])
        # an edit left with nothing goes
        self.assertEqual(len(edited.with_edit("Rig1/Mag-01", "B", subject="").edits), 1)
        self.assertEqual(Profile.from_dict(edited.to_dict()), edited)


class NameTests(unittest.TestCase):
    def info(self, **notes):
        return SourceInfo("Rig1/Mag-02", start=START, notes={"Subject": "046139_40", **notes})

    def test_names_of_a_source(self):
        names, problems = source_names(self.info(), Profile.from_dict(PROFILE))
        self.assertEqual(problems, {})
        self.assertEqual(names["subject"], {"A": "046139", "B": "046140"})
        self.assertEqual(names["session"], {"": "Mag.02"})
        self.assertEqual(names["task"], {"": "Mag"})
        self.assertEqual(names["run"], {"": "01"})
        # without short IDs, the part as it is
        profile = Profile.from_dict(dict(PROFILE, short_ids=False))
        self.assertEqual(source_names(self.info(), profile)[0]["subject"],
                         {"A": "046139", "B": "40"})

    def test_fields_and_templates(self):
        info = self.info(Experiment="pav_lp")
        fields = source_fields(info)
        self.assertEqual(list(fields), ["path", "path.1", "path.2", "Subject", "Experiment",
                                        "start"])
        for template, text in (
            ("{path}", "Rig1/Mag-02"),
            ("{path.1}", "Rig1"),
            ("{path.-1}", "Mag-02"),
            ("{path.2.1}", "Mag"),
            ("{path.-1.-1}", "02"),
            ("{Subject.2}", "40"),
            ("{start}", "20260102"),
            ("{start:%Y-%m-%d}", "2026-01-02"),
            ("x{path.2.1}.{ Subject.1 }", "xMag.046139"),
            ("plain", "plain"),
        ):
            with self.subTest(template=template):
                self.assertEqual(render(template, fields), text)
        self.assertEqual(field_parts("Subject", "046139_40"),
                         [("Subject", "046139_40"), ("Subject.1", "046139"), ("Subject.2", "40")])
        self.assertEqual(field_parts("Experiment", "Mag"), [("Experiment", "Mag")])
        self.assertEqual(field_parts("start", START)[0], ("start:%Y%m%d", "20260102"))
        self.assertEqual(split_parts("a_b-c.d e"), ["a", "b", "c", "d", "e"])
        profile = Profile.from_dict(dict(PROFILE, names={"task": "{Experiment}"}))
        self.assertEqual(source_names(info, profile)[0]["task"], {"": "pav.lp"})

    def test_names_that_are_not_found(self):
        fields = source_fields(self.info())
        for template, problem in (
            ("{Animal}", "the source has no Animal"),
            ("{path.3}", "the path has 2 folders, not 3"),
            ("{Subject.3}", "Subject (046139_40) has 2 parts, not 3"),
            ("{Subject.0}", "has 2 parts, not 0"),
            ("{Subject:%Y}", "only a time takes a format"),
            ("{start.1}", "start is a time"),
            ("{path.1", "do not pair"),
            ("{}", "names nothing"),
            ("", "gives nothing"),
        ):
            with self.subTest(template=template):
                self.assertIn(problem, template_problem(template, fields))
        profile = Profile.from_dict(dict(PROFILE, names={
            "subject": {"A": "{Subject.1}", "B": "{Subject.5}"}, "task": "",
        }))
        names, problems = source_names(self.info(), profile)
        self.assertEqual(names["subject"], {"A": "046139"})
        self.assertEqual(list(problems["subject"]), ["B"])
        self.assertIn("no subject for box B: Subject (046139_40) has 2 parts, not 5",
                      problems["subject"]["B"])
        self.assertEqual(problems["task"], {"": "no task: its template is empty"})


class PlanTests(_Project):
    def test_the_plan_of_two_blocks(self):
        plan, status = self.plan()
        self.assertEqual(len(plan), 16)
        self.assertEqual(set(status), {"new"})
        self.assertEqual(list(plan["problem"].unique()), [""])
        first = plan[plan["source"] == "Rig1/Mag-01"]
        self.assertEqual(list(first["kind"]), ["stream"] * 4 + ["events"] * 4)
        streams = first[first["kind"] == "stream"]
        self.assertEqual(list(streams["subject"]), ["046139", "046139", "046140", "046140"])
        self.assertEqual(set(streams["session"]), {"Mag.01"})
        self.assertEqual(set(streams["fs"]), {FS})
        events = first[first["kind"] == "events"]
        # the camera has no box: one events file for each box
        self.assertEqual(list(zip(events["store"], events["box"], events["events"])), [
            ("Cam1", "A", "sync"), ("PrtA", "A", "events"),
            ("Cam1", "B", "sync"), ("PrtB", "B", "events"),
        ])
        self.assertEqual(
            importers.output_path(self.dataset, streams.iloc[0]),
            self.dataset.raw_path(RecordingId("046139", "Mag.01", "Mag", "01", "DLS"), "iso"),
        )

    def test_edits_are_applied(self):
        profile = (self.profile
                   .with_edit("Rig1/Mag-01", "B", subject="S07")
                   .with_edit("Rig1/Mag-01", None, "A465", label="DMS")
                   .with_edit("Rig1/Mag-02", skip=True))
        plan, status = self.plan(profile)
        first = plan[plan["source"] == "Rig1/Mag-01"]
        self.assertEqual(set(first.loc[first["box"] == "B", "subject"]), {"S07"})
        a465 = first[first["store"] == "A465"].iloc[0]
        self.assertEqual((a465["label"], a465["edited"]), ("DMS", "label"))
        self.assertEqual(set(status[plan["source"] == "Rig1/Mag-02"]), {"skipped"})
        # the label of A465 alone moved it away from its reference
        self.assertIn("the recording has no signal", " ".join(plan["problem"]))

    def test_checks(self):
        profile = Profile.from_dict(dict(PROFILE, streams=[
            {"store": "A465", "box": "A", "type": "signal", "channel": "G_CaMP", "label": "DLS"},
            {"store": "A405", "box": "A", "type": "isosbestic", "channel": "iso",
             "reference": "red", "label": "DLS"},
            {"store": "B465", "box": "B", "type": "stream", "channel": "GCaMP", "label": "DLS"},
            {"store": "B405", "box": "B", "type": "isosbestic", "channel": "GCaMP",
             "label": "DLS"},
            {"store": "C465", "box": "C", "type": "signal", "channel": "GCaMP", "label": "DLS"},
        ]))
        plan, status = self.plan(profile)
        problems = dict(zip(plan["store"] + "@" + plan["source"], plan["problem"]))
        first = {k.split("@")[0]: v for k, v in problems.items() if k.endswith("Mag-01")}
        self.assertIn("'_'", first["A465"])
        self.assertIn("the reference 'red' is not a channel", first["A405"])
        self.assertIn("the type 'stream' is not one of", first["B465"])
        self.assertIn("2 rows write channel 'GCaMP'", first["B405"])
        # a store that no block has makes no row
        self.assertNotIn("C465", first)
        self.assertEqual(set(status[plan["problem"] != ""]), {"problem"})

    def test_rates_channels_and_stores(self):
        self.blocks.add("Rig2/Mag-01", subject="046150_51", streams={
            "A465": _stream(1.0, fs=FS), "A405": _stream(2.0, fs=2 * FS),
            "B465": _stream(1.0, channels=2), "B405": _stream(2.0),
        })
        plan, _ = self.plan()
        rows = plan[plan["source"] == "Rig2/Mag-01"].set_index("store")
        self.assertIn("differ in sampling rate (100, 200 Hz)", rows.loc["A465", "problem"])
        self.assertIn("the store B465 has 2 channels: choose one", rows.loc["B465", "problem"])
        # the map names a store the block does not have
        table = plan_to_map(plan[plan["source"] == "Rig2/Mag-01"])
        table.loc[0, "tdt_id"] = "X999"
        plan = importers.check_plan(plan_from_map(table), {
            s.path: s for s in self.scan()
        })
        self.assertIn("the source has no store X999", plan.loc[0, "problem"])

    def test_a_source_that_cannot_be_scanned(self):
        (self.root / "project/src/Rig1/Bad-01").mkdir()
        (self.root / "project/src/Rig1/Bad-01/b.tsq").write_bytes(b"")
        plan, status = self.plan()
        bad = plan[plan["source"] == "Rig1/Bad-01"]
        self.assertEqual(len(bad), 1)
        self.assertIn("cannot be scanned", bad["problem"].iloc[0])
        self.assertEqual(status[bad.index[0]], "problem")

    def test_include_patterns(self):
        self.blocks.add("Rig2/Mag-01")
        self.assertEqual([s.path for s in self.scan()],
                         ["Rig1/Mag-01", "Rig1/Mag-02", "Rig2/Mag-01"])
        profile = Profile.from_dict(dict(PROFILE, include=["Rig2/*"]))
        self.assertEqual([s.path for s in self.scan(profile)], ["Rig2/Mag-01"])

    def test_the_scan_of_a_block(self):
        info = self.scan()[0]
        self.assertEqual(info.path, "Rig1/Mag-01")
        self.assertEqual(info.start, START)
        self.assertEqual(info.duration, N / FS)
        self.assertEqual(info.notes["Subject"], "046139_40")
        self.assertEqual(info.notes["block"], "Mag-01")
        self.assertEqual(info.stores["A465"], StoreInfo("A465", "stream", FS, 1))
        self.assertEqual(info.stores["Cam1"].kind, "events")
        self.assertIn("Notes.txt:", info.fingerprint)


class ImportTests(_Project):
    def test_an_import_and_its_records(self):
        plan, status = self.plan()
        result = run_import(self.dataset, self.profile, plan, status, name="fp",
                            sources={s.path: s for s in self.scan()})
        self.assertEqual((result.written, result.failed), (16, 0))
        # each block is read once
        self.assertEqual(len(self.blocks.reads), 2)
        rec = RecordingId("046140", "Mag.01", "Mag", "01", "DLS")
        raw = self.dataset.load_raw(rec)
        self.assertEqual(raw.types, {"GCaMP": "signal", "iso": "isosbestic"})
        self.assertEqual(raw.references, {"GCaMP": "iso", "iso": None})
        self.assertEqual(float(raw.data["GCaMP"].iloc[0]), 3.0)
        source = self.dataset.raw_sources(rec)["GCaMP"]
        self.assertEqual(
            {k: source[k] for k in ("format", "profile", "path", "store", "channel", "acquired")},
            {"format": "tdt", "profile": "fp", "path": "Rig1/Mag-01", "store": "B465",
             "channel": None, "acquired": "2026-01-02T10:00:00"},
        )
        events = self.dataset.load_events(rec)
        self.assertEqual(list(events.index.get_level_values("event_id")), ["lp", "mag"])
        sync = self.dataset.load_events(rec, name="sync")
        self.assertEqual(list(sync["duration"].round(6)), [0.1, 0.1])
        self.assertEqual(self.dataset.events_source(rec, "sync")["decode"], "bounded")

        # again: nothing to do
        plan, status = self.plan()
        self.assertEqual(set(status), {"imported"})
        self.assertEqual(run_import(self.dataset, self.profile, plan, status).written, 0)

        # a block written again: its rows are "source changed", and are
        # imported again only when asked
        (self.root / "project/src/Rig1/Mag-02/Notes.txt").write_text(
            "Experiment: exp\nSubject: 046141_42\nUser: someone else\n"
        )
        plan, status = self.plan()
        changed = plan["source"] == "Rig1/Mag-02"
        self.assertEqual(set(status[changed]), {"source changed"})
        self.assertEqual(set(status[~changed]), {"imported"})
        self.assertEqual(run_import(self.dataset, self.profile, plan, status).written, 0)
        result = run_import(self.dataset, self.profile, plan, status, reimport_changed=True)
        self.assertEqual(result.written, 8)
        self.assertEqual(set(self.plan()[1]), {"imported"})

        # a file without a record is "exists", replaced only with overwrite
        self.dataset.save_raw_channel(rec, "GCaMP", np.zeros(N), FS, overwrite=True)
        plan, status = self.plan()
        self.assertEqual(int((status == "exists").sum()), 1)
        self.assertEqual(run_import(self.dataset, self.profile, plan, status,
                                    reimport_changed=True).written, 0)
        self.assertEqual(run_import(self.dataset, self.profile, plan, status,
                                    overwrite=True).written, 16)

    def test_a_store_that_fails_does_not_stop_the_others(self):
        self.blocks.add("Rig2/Mag-01", subject="046150_51", streams={
            "A465": _stream(1.0), "A405": _stream(2.0, start=0.5),
            "B465": _stream(1.0), "B405": _stream(2.0),
        }, epocs={"PrtA": _port(), "PrtB": SimpleNamespace(onset=np.array([]), data=np.array([])),
                  "Cam1": _camera()})
        plan, status = self.plan()
        result = run_import(self.dataset, self.profile, plan, status)
        rows = result.rows[result.rows["source"] == "Rig2/Mag-01"].set_index("store")
        self.assertIn("differ in sampling rate or start time", rows.loc["A465", "result"])
        self.assertEqual(rows.loc["B465", "result"], "written")
        # a port that never changed writes an events file without events
        self.assertEqual(rows.loc["PrtB", "result"], "written")
        self.assertEqual(result.failed, 2)

    def test_a_channel_of_a_store_of_several(self):
        self.blocks.add("Rig2/Mag-01", subject="046150_51", streams={
            "A465": _stream(1.0), "A405": _stream(2.0),
            "B465": _stream(10.0, channels=2), "B405": _stream(2.0),
        })
        data = dict(PROFILE, include=["Rig2/*"])
        data["streams"] = [dict(s) for s in PROFILE["streams"]]
        data["streams"][2]["store_channel"] = 2
        profile = Profile.from_dict(data)
        plan, status = self.plan(profile)
        self.assertEqual(plan["problem"].tolist(), [""] * 8)
        self.assertEqual(run_import(self.dataset, profile, plan, status).written, 8)
        rec = RecordingId("046151", "Mag.01", "Mag", "01", "DLS")
        self.assertEqual(float(self.dataset.load_raw(rec).data["GCaMP"].iloc[0]), 11.0)
        self.assertEqual(self.dataset.raw_sources(rec)["GCaMP"]["channel"], 2)
        # imported: the record names the channel
        self.assertEqual(set(self.plan(profile)[1]), {"imported"})
        # a channel that a store does not have
        data["streams"][0]["store_channel"] = 3
        plan, _ = self.plan(Profile.from_dict(data))
        self.assertIn("the store A465 has no channel 3",
                      plan.loc[plan["store"] == "A465", "problem"].iloc[0])

    def test_import_project_saves_its_record(self):
        self.dataset.save_import_profile("fp", self.profile.to_dict())
        self.assertEqual(self.dataset.import_profiles(), ["fp"])
        profile = Profile.from_dict(self.dataset.load_import_profile("fp"))
        result = importers.import_project(self.dataset, profile, name="fp")
        self.assertEqual(result.written, 16)
        (record,) = (self.root / "project/etc/import").glob("fp-*.csv")
        table = pd.read_csv(record, dtype=str)
        self.assertEqual(list(table.columns[:10]), list(importers.MAP_COLUMNS))
        self.assertEqual(set(table["result"]), {"written"})
        # the record is a session map: read back, it is the same plan
        again = plan_from_map(table)
        self.assertEqual(set(again["events"]) - {""}, {"events", "sync"})

    def test_copy_into_sourcedata(self):
        profile = Profile.from_dict(dict(PROFILE, copy_sources=True,
                                         source_root=str(self.root / "project/src")))
        # the copy is read: the fake blocks know it by its path
        for path in ("Rig1/Mag-01", "Rig1/Mag-02"):
            key = FakeBlocks._key(self.root / "project/src" / path)
            self.blocks.blocks[FakeBlocks._key(self.root / "project/sourcedata" / path)] = (
                self.blocks.blocks[key])
        result = importers.import_project(self.dataset, profile)
        self.assertEqual(result.written, 16)
        self.assertTrue((self.root / "project/sourcedata/Rig1/Mag-01/Notes.txt").exists())


class StorageTests(unittest.TestCase):
    def test_profiles_in_the_project(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset.create(Path(root) / "p")
            self.assertTrue((Path(root) / "p/rawdata").is_dir())
            description = json.loads((Path(root) / "p/dataset_description.json").read_text())
            self.assertEqual(description["Name"], "p")
            # the default config is written, so the project keeps it
            self.assertTrue(dataset.has_config())
            self.assertEqual(json.loads(dataset.config_path().read_text()),
                             PreprocessConfig().to_dict())
            self.assertEqual(dataset.import_profiles(), [])
            with self.assertRaises(FileNotFoundError):
                dataset.load_import_profile("fp")
            for bad in ("", "a_b", "-a", "a/b"):
                with self.subTest(name=bad), self.assertRaises(ValueError):
                    dataset.save_import_profile(bad, {})
            fn = dataset.save_import_profile("fp-2", {"format": "tdt"})
            self.assertEqual(fn.read_bytes(), b'{\n    "format": "tdt"\n}\n')
            when = datetime.datetime(2026, 12, 11, 9, 30)
            table = pd.DataFrame({"block": ["a"]})
            first = dataset.save_import_record("fp-2", table, when)
            second = dataset.save_import_record("fp-2", table, when)
            self.assertEqual((first.name, second.name),
                             ("fp-2-20261211-093000.csv", "fp-2-20261211-093000-2.csv"))
            self.assertEqual(dataset.import_profiles(), ["fp-2"])
            # a project is kept as it is
            dataset.save_config(PreprocessConfig.from_dict({"downsample_factor": 2}))
            config = dataset.config_path().read_bytes()
            Dataset.create(Path(root) / "p")
            self.assertEqual(dataset.import_profiles(), ["fp-2"])
            self.assertEqual(dataset.config_path().read_bytes(), config)
            # also one without a config: it keeps the defaults of behapy
            dataset.config_path().unlink()
            Dataset.create(Path(root) / "p")
            self.assertFalse(dataset.has_config())


class SessionMapTests(_Project):
    MAP = (
        "block,subject,session,task,run,type,tdt_id,channel,reference,label\n"
        "Rig1/Mag-01,S1,Mag.01,Mag,01,signal,A465,GCaMP,iso,DLS\n"
        "Rig1/Mag-01,S1,Mag.01,Mag,01,isosbestic,A405,iso,,DLS\n"
        "Rig1/Mag-01,S1,Mag.01,Mag,01,epoc,PrtA,events,,events\n"
        "Rig1/Mag-01,S1,Mag.01,Mag,01,bounded_epoc,Cam1,events,,sync\n"
        "Rig1/Mag-03,S1,Mag.03,Mag,01,signal,A465,GCaMP,iso,DLS\n"
    )

    def write(self):
        etc = self.root / "project/etc"
        (etc / "map.csv").write_text(self.MAP)
        (etc / "experiment.json").write_text(json.dumps(
            {"event_names": {"events": ["lp", "mag"], "sync": {"1": "frame"}}}
        ))
        return str(etc / "map.csv"), str(etc / "experiment.json")

    def test_a_profile_from_a_map(self):
        table = pd.read_csv(io.StringIO(self.MAP), dtype=str)
        profile = profile_from_map(table, {"event_names": {"events": ["lp", "mag"]},
                                           "invert_events": True})
        self.assertEqual([(s.store, s.type, s.channel, s.reference) for s in profile.streams],
                         [("A405", "isosbestic", "iso", ""), ("A465", "signal", "GCaMP", "iso")])
        self.assertEqual(profile.event("PrtA"), EventStore(
            "PrtA", "events", "bits", {"0": "lp", "1": "mag"}, invert=True))
        self.assertEqual(profile.event("Cam1").decode, "bounded")
        self.assertFalse(profile.event("Cam1").invert)
        # a map read as a plan is written back as it was
        pd.testing.assert_frame_equal(plan_to_map(plan_from_map(table)).fillna(""),
                                      table.fillna(""))

    def test_a_profile_that_keeps_the_names_of_the_map(self):
        table = pd.read_csv(io.StringIO(self.MAP), dtype=str)
        profile = profile_from_map(table, source_root="src", keep_names=True)
        self.assertEqual(profile.edits[0].values,
                         {"subject": "S1", "session": "Mag.01", "task": "Mag", "run": "01"})
        plan, status = self.plan(profile)
        self.assertEqual(set(status), {"new"})
        # the plan of a block of the map gives its rows
        ours = plan_to_map(plan[plan["source"] == "Rig1/Mag-01"])
        theirs = table[table["block"] == "Rig1/Mag-01"]
        pd.testing.assert_frame_equal(
            ours.sort_values("tdt_id").reset_index(drop=True).fillna(""),
            theirs.sort_values("tdt_id").reset_index(drop=True).fillna(""),
        )
        # a block that the map does not have is named by the rules
        other = plan[plan["source"] == "Rig1/Mag-02"]
        self.assertEqual(set(other["session"]), {"Mag.02"})
        self.assertEqual(set(other["edited"]), {""})
        # names that differ between the stores of a block are kept by store
        # when the stores are not boxes (they share a subject in a block)
        two = table.copy()
        two.loc[1, "subject"] = "S2"
        two.loc[2, "subject"] = "S2"
        two = pd.concat([two, table.iloc[:4].assign(block="Rig1/Mag-02", subject="S3")],
                        ignore_index=True)
        profile = profile_from_map(two, source_root="src", keep_names=True)
        self.assertEqual(map_boxes(plan_from_map(two)), {})
        plan, _ = self.plan(profile)
        ours = plan[plan["source"] == "Rig1/Mag-01"].set_index("store")
        self.assertEqual((ours.loc["A465", "subject"], ours.loc["A405", "subject"],
                          ours.loc["PrtA", "subject"]), ("S1", "S2", "S2"))

    # a rig of two boxes, with a camera of the rig under both subjects
    BOXES = (
        "block,subject,session,task,run,type,tdt_id,channel,reference,label\n"
        "Rig1/Mag-01,01,Mag.01,Mag,1,signal,A465,GCaMP,iso,DLS\n"
        "Rig1/Mag-01,01,Mag.01,Mag,1,isosbestic,A405,iso,,DLS\n"
        "Rig1/Mag-01,01,Mag.01,Mag,1,epoc,PrtA,events,,events\n"
        "Rig1/Mag-01,01,Mag.01,Mag,1,bounded_epoc,Cam1,events,,sync\n"
        "Rig1/Mag-01,02,Mag.01,Mag,1,signal,B465,GCaMP,iso,DMS\n"
        "Rig1/Mag-01,02,Mag.01,Mag,1,isosbestic,B405,iso,,DMS\n"
        "Rig1/Mag-01,02,Mag.01,Mag,1,epoc,PrtB,events,,events\n"
        "Rig1/Mag-01,02,Mag.01,Mag,1,bounded_epoc,Cam1,events,,sync\n"
    )

    def test_the_boxes_of_a_map(self):
        plan = plan_from_map(pd.read_csv(io.StringIO(self.BOXES), dtype=str))
        self.assertEqual(map_boxes(plan), {
            "A405": "A", "A465": "A", "PrtA": "A", "B405": "B", "B465": "B", "PrtB": "B"})
        # stores whose names do not end in their box are lettered in order
        renamed = plan.replace({"store": {"PrtA": "Port1", "PrtB": "Port2"}})
        self.assertEqual(map_boxes(renamed), {
            "A405": "A", "A465": "A", "Port1": "A", "B405": "B", "B465": "B", "Port2": "B"})
        # a rig of one box
        one = plan_from_map(pd.read_csv(io.StringIO(self.MAP), dtype=str))
        self.assertEqual(map_boxes(one), {})
        self.assertEqual(importers.plan._box_name(26), "AA")

    def test_a_profile_from_a_map_of_two_boxes(self):
        table = pd.read_csv(io.StringIO(self.BOXES), dtype=str)
        profile = profile_from_map(table, source_root="src", keep_names=True, only_map=True)
        self.assertEqual({r.store: r.box for r in profile.streams + profile.events}, {
            "A405": "A", "A465": "A", "PrtA": "A", "B405": "B", "B465": "B", "PrtB": "B",
            "Cam1": ""})
        self.assertEqual(profile.include, ["Rig1/Mag-01"])
        # the names of each box are an edit of the box, which the rows of
        # the camera in that box take too
        self.assertEqual([(e.box, e.store, e.values.get("subject")) for e in profile.edits],
                         [("A", None, "01"), ("B", None, "02")])
        # names that differ within a box are kept for its stores, the
        # camera's in that box
        mixed = table.copy()
        mixed.loc[mixed["tdt_id"].isin(["PrtA", "Cam1"]) & (mixed["subject"] == "01"),
                  "session"] = "Mag.09"
        edits = profile_from_map(mixed, keep_names=True).edits
        self.assertEqual([(e.box, e.store, e.values.get("session")) for e in edits], [
            ("B", None, "Mag.01"), (None, "A465", "Mag.01"), (None, "A405", "Mag.01"),
            (None, "PrtA", "Mag.09"), ("A", "Cam1", "Mag.09")])
        # only the block of the map is scanned, and its plan gives its rows
        plan, status = self.plan(profile)
        self.assertEqual(set(plan["source"]), {"Rig1/Mag-01"})
        self.assertEqual(set(status), {"new"})
        pd.testing.assert_frame_equal(
            plan_to_map(plan).sort_values(["tdt_id", "subject"]).reset_index(drop=True)
            .fillna(""),
            table.sort_values(["tdt_id", "subject"]).reset_index(drop=True).fillna(""),
        )
        # a block name that would be a pattern is taken as it is
        odd = table.replace({"block": {"Rig1/Mag-01": "Rig1/Mag[1]"}})
        self.assertEqual(profile_from_map(odd, only_map=True).include, ["Rig1/Mag[[]1]"])
        self.assertTrue(importers.base.matches("Rig1/Mag[1]", ["Rig1/Mag[[]1]"]))
        self.assertFalse(importers.base.matches("Rig1/Mag1", ["Rig1/Mag[[]1]"]))

    def test_tdt2bids_through_the_import(self):
        session_fn, experiment_fn = self.write()
        out, err = io.StringIO(), io.StringIO()
        args = ("tdt2bids", session_fn, experiment_fn, str(self.root / "project"),
                "--sourcedata-root", "../src")
        with redirect_stdout(out), redirect_stderr(err):
            status = console.main(list(args))
        self.assertEqual(status, 1, out.getvalue())
        self.assertIn("Row 6 of the map: failed: the source cannot be scanned: there is no "
                      "source at", out.getvalue())
        self.assertTrue(out.getvalue().endswith("4 written, 0 skipped, 1 failed.\n"))
        rec = RecordingId("S1", "Mag.01", "Mag", "01", "DLS")
        self.assertEqual(self.dataset.raw_sources(rec)["GCaMP"]["store"], "A465")
        self.assertEqual(list(self.dataset.load_events(rec).index.get_level_values("event_id")),
                         ["lp", "mag"])
        self.assertEqual(list(self.dataset.load_events(rec, name="sync")
                              .index.get_level_values("event_id")), ["frame", "frame"])
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            console.main(list(args) + ["--overwrite"])
        self.assertTrue(out.getvalue().endswith("4 written, 0 skipped, 1 failed.\n"))
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            console.main(list(args))
        self.assertIn("0 written, 4 skipped, 1 failed. (The skipped ones exist", out.getvalue())


class CommandTests(_Project):
    def run_command(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = console.main(["import", str(self.root / "project"), *args])
        return status, out.getvalue() + err.getvalue()

    def test_behapy_import(self):
        status, out = self.run_command()
        self.assertEqual(status, 1)
        self.assertIn("no import profile", out)
        self.dataset.save_import_profile("fp", self.profile.to_dict())
        status, out = self.run_command("--dry-run", "--plan", str(self.root / "plan.csv"))
        self.assertEqual(status, 0, out)
        self.assertIn("Profile 'fp': 16 rows from 2 sources: 16 new.", out)
        self.assertIn("16 files would be written.", out)
        self.assertEqual(len(pd.read_csv(self.root / "plan.csv")), 16)
        self.assertEqual(self.dataset.recordings(), [])
        status, out = self.run_command()
        self.assertEqual(status, 0, out)
        self.assertIn("16 written, 0 failed, 0 left as they are. The record is", out)
        status, out = self.run_command("--overwrite", "--dry-run")
        self.assertIn("Replaced:", out)
        self.assertIn("16 files would be written.", out)
        self.dataset.save_import_profile("sync", self.profile.to_dict())
        status, out = self.run_command()
        self.assertEqual(status, 1)

    def test_problems_give_status_1(self):
        data = self.profile.with_edit("Rig1/Mag-01", "A", subject="a_b").to_dict()
        self.dataset.save_import_profile("fp", data)
        status, out = self.run_command("--profile", "fp")
        self.assertEqual(status, 1)
        self.assertIn("Problems (not imported):", out)
        self.assertIn("the subject 'a_b' holds '_'", out)
        self.assertIn("12 written, 0 failed", out)


MEDPC = """\
File: x
Start Date: 01/02/26
End Date: 01/02/26
Subject: {subject}
Experiment: Mag
Group: 1
Box: 1
Start Time: 10:00:00
End Time: 10:30:00
MSN: example
Y:
     0:        6.000        1.000        6.000        2.000        8.000
     5:        6.000        0.000
Z:
     0:        1.000        2.000        11.000       12.000       12.500
     5:        21.000       0.000
"""


class MedpcTests(_Project):
    def setUp(self):
        super().setUp()
        medpc = self.root / "project/medpc/260102"
        medpc.mkdir(parents=True)
        (medpc / "!2026-01-02_10h00m.Subject 046139").write_text(MEDPC.format(subject="046139"))
        (medpc / "notes.txt").write_text("not a MedPC file")
        self.medpc = Profile.from_dict({
            "format": "medpc", "source_root": "medpc",
            "events": [{"store": "Y", "events": "medpc", "decode": "medpc",
                        "names": {"1": "lp", "2": "mag", "6": "ledon"},
                        "options": {"timestamps": "Z", "offsets": {"8": "mag"}},
                        "align": {"to": "events", "by": {"ledon": "lp"}}}],
            "names": {
                "subject": "{Subject}",
                "session": "Mag.01",
                "task": "{Experiment}",
                "run": "01",
            },
        })

    def test_a_medpc_file_aligned_to_the_recording(self):
        sources = self.scan(self.medpc)
        self.assertEqual([s.path for s in sources], ["260102/!2026-01-02_10h00m.Subject 046139"])
        self.assertEqual(sources[0].notes["Subject"], "046139")
        self.assertEqual(sources[0].duration, 1800.0)
        self.assertEqual(set(sources[0].stores), {"Y", "Z"})
        # the recording first: its events file holds lp at 1 s and 2 s
        # (the port of the fake block)
        importers.import_project(self.dataset, self.profile)
        plan, status = importers.plan_project(self.dataset, self.medpc, sources)
        self.assertEqual(list(status), ["new"])
        # the sync events (ledon) do not pair with lp: 3 against 1
        result = run_import(self.dataset, self.medpc, plan, status)
        self.assertIn("3 'ledon' events in this file, 1 'lp' events", result.rows["result"][0])
        # a fixed offset
        self.medpc.events[0].align = {"offset": -0.5}
        result = run_import(self.dataset, self.medpc, plan, status)
        self.assertEqual(result.written, 1)
        rec = RecordingId("046139", "Mag.01", "Mag", "01", "events")
        events = self.dataset.load_events(rec, name="medpc").reset_index()
        self.assertEqual(list(events["event_id"]), ["ledon", "lp", "ledon", "mag", "ledon"])
        self.assertEqual(list(events["onset"].dt.total_seconds()), [0.5, 1.5, 10.5, 11.5, 20.5])
        self.assertEqual(list(events["duration"]), [0.0, 0.0, 0.0, 0.5, 0.0])
        self.assertEqual(self.dataset.events_source(rec, "medpc")["align"]["offset"], -0.5)

    def test_alignment_by_sync_events(self):
        rec = RecordingId("046139", "Mag.01", "Mag", "01", "events")
        # the recording saw the LED at 3, 13 and 23 s, on a clock that runs
        # 1 % faster
        self.dataset.save_events(rec, pd.DataFrame({
            "onset": [3.0, 13.1, 23.2], "event_id": ["led"] * 3}))
        self.medpc.events[0].align = {"to": "events", "by": {"ledon": "led"}}
        plan, status = importers.plan_project(self.dataset, self.medpc, self.scan(self.medpc))
        result = run_import(self.dataset, self.medpc, plan, status)
        self.assertEqual(result.written, 1, result.rows["result"][0])
        events = self.dataset.load_events(rec, name="medpc").reset_index()
        onsets = events["onset"].dt.total_seconds().to_numpy()
        np.testing.assert_allclose(onsets, [3.0, 4.01, 13.1, 14.11, 23.2], atol=1e-9)
        fit = self.dataset.events_source(rec, "medpc")["align"]
        self.assertAlmostEqual(fit["slope"], 1.01)
        self.assertEqual(fit["pairs"], 3)

    def test_a_fit_that_misses(self):
        fit = fit_clock([1, 2, 3], [1, 2, 3.01])
        self.assertLess(fit["max_residual"], 0.05)
        with self.assertRaisesRegex(ValueError, "misses one by"):
            fit_clock([1, 2, 3], [1, 2, 4])
        with self.assertRaisesRegex(ValueError, "no sync events"):
            fit_clock([], [])
        self.assertEqual(fit_clock([1.0], [3.0])["offset"], 2.0)


if __name__ == "__main__":
    unittest.main()
