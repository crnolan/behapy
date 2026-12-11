"""``behapy.workbench.ImportSession``: a profile edited with undo, the
scan, the plan and the import, called as the jobs of the Import tab call
them. The TDT blocks are the fake blocks of test_importers, read in this
process; the jobs of a real ``JobPool`` import MedPC files."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from intervaltree import IntervalTree

from behapy.dataset import Dataset, RecordingId

try:
    from behapy.importers import NameRule, Profile
    from behapy.workbench import JobPool, JobState
    from behapy.workbench.imports import ImportSession, formats, read_preview
except ImportError as e:  # needs the tdt package
    raise unittest.SkipTest(f"behapy.importers not importable: {e}")

from test_importers import MEDPC, PROFILE, FakeBlocks  # noqa: E402

REC = RecordingId("046139", "Mag.01", "Mag", "01", "DLS")


def _call(call, progress=None):
    """Run what a job would run, in this process."""
    fn, args, kwargs = call
    kwargs = {k: (progress or (lambda *a: None)) if k == "progress" else v
              for k, v in kwargs.items()}
    return fn(*args, **kwargs)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "project"
        Dataset.create(self.root)
        self.blocks = FakeBlocks(self.root / "src")
        self.blocks.add("Rig1/Mag-01")
        self.blocks.add("Rig1/Mag-02", subject="046141_42")
        patcher = self.blocks.patch()
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def scanned(self, session):
        progress = []
        session.set_sources(_call(session.scan_call(), lambda *a: progress.append(a)))
        return progress

    def test_a_profile_made_in_the_session(self):
        session = ImportSession(self.root)
        self.assertEqual((session.name, session.profiles(), session.modified), ("fp", [], False))
        self.assertEqual(formats()["tdt"], "TDT Synapse blocks")
        with self.assertRaises(ValueError):
            session.new_profile("a_b")
        session.new_profile("fp")
        self.assertTrue(session.update(source_root="src"))
        self.assertFalse(session.update(source_root="src"))
        progress = self.scanned(session)
        self.assertEqual(progress[-1], (2, 2, "Rig1/Mag-02"))
        # the stores that the scan found, without roles yet
        stores = session.stores()
        self.assertEqual(list(stores["store"]),
                         ["A405", "A465", "B405", "B465", "Cam1", "PrtA", "PrtB"])
        self.assertEqual(set(stores["sources"]), {2})
        self.assertEqual(set(stores["role"]), {""})
        self.assertEqual(len(session.plan[0]), 0)
        # roles, and names
        for role in PROFILE["streams"]:
            session.assign_store(role["store"], "stream",
                                 **{k: v for k, v in role.items() if k != "store"})
        for role in PROFILE["events"]:
            session.assign_store(role["store"], "events",
                                 **{k: v for k, v in role.items() if k != "store"})
        for name, rule in PROFILE["names"].items():
            session.set_name_rule(name, rule)
        self.assertEqual(session.stores().set_index("store").loc["A465", "role"],
                         "signal GCaMP of DLS, box A")
        self.assertEqual(session.counts(), {"new": 16})
        self.assertEqual(session.profile, Profile.from_dict(dict(PROFILE, source_root="src")))
        # one step undone and done again
        session.set_name_rule("run", NameRule("value", value="02"))
        self.assertEqual(set(session.plan[0]["run"]), {"02"})
        session.undo()
        self.assertEqual(set(session.plan[0]["run"]), {"01"})
        session.redo()
        session.undo()
        self.assertTrue(session.modified)
        fn = session.save_profile()
        self.assertFalse(session.modified)
        self.assertEqual(Path(fn), self.root / "etc/import/fp.json")
        self.assertEqual(Profile.from_dict(Dataset(self.root).load_import_profile("fp")),
                         session.profile)
        # opened again: the profile of the project
        again = ImportSession(self.root)
        self.assertEqual((again.name, again.profile), ("fp", session.profile))

    def session(self):
        Dataset(self.root).save_import_profile("fp", dict(PROFILE, source_root="src"))
        session = ImportSession(self.root)
        self.scanned(session)
        return session

    def test_rows_edited_and_skipped(self):
        session = self.session()
        plan, _ = session.plan
        first_b = plan.index[(plan["source"] == "Rig1/Mag-01") & (plan["store"] == "B465")]
        session.edit_rows(first_b, subject="S07", label="DMS")
        plan, status = session.plan
        rows = plan[(plan["source"] == "Rig1/Mag-01") & (plan["box"] == "B")]
        self.assertEqual(set(rows["subject"]), {"S07"})
        self.assertEqual(rows.set_index("store").loc["B465", "label"], "DMS")
        self.assertEqual(rows.set_index("store").loc["B405", "label"], "DLS")
        self.assertEqual(rows.set_index("store").loc["B465", "edited"], "label,subject")
        # one step: both values go back together
        session.undo()
        self.assertEqual(session.profile.edits, [])
        session.skip_rows(plan.index[plan["store"] == "Cam1"])
        self.assertEqual(session.counts(), {"new": 12, "skipped": 4})
        session.skip_sources(["Rig1/Mag-02"])
        self.assertEqual(session.counts(), {"new": 6, "skipped": 10})
        self.assertEqual(list(session.sources_table()["skipped"]), [False, True])
        session.skip_sources(["Rig1/Mag-02"], skip=False)
        self.assertEqual(session.counts(), {"new": 12, "skipped": 4})
        with self.assertRaises(ValueError):
            session.edit_rows(plan.index[:1], colour="red")

    def test_an_import_and_what_it_replaces(self):
        session = self.session()
        result = _call(session.import_call())
        self.assertEqual(result.written, 16)
        record = session.finish_import(result)
        self.assertTrue(Path(record).name.startswith("fp-"))
        self.assertEqual(session.counts(), {"imported": 16})
        self.assertEqual(session.chosen().sum(), 0)
        self.assertEqual(len(session.replaced()), 0)
        # what overwrite replaces, and the rejected intervals made on it
        session.dataset.save_rejections(REC, IntervalTree())
        replaced = session.replaced(overwrite=True)
        self.assertEqual(len(replaced), 16)
        rows = replaced.set_index("file")
        file = f"rawdata/sub-046139/ses-Mag.01/fp/{REC.stem}_channel-GCaMP.npy"
        self.assertTrue(rows.loc[file, "rejections"])
        self.assertEqual(rows.loc[file, "status"], "imported")
        self.assertEqual(int(replaced["rejections"].sum()), 2)
        self.assertEqual(session.finish_import(_call(session.import_call())), None)

    def test_a_preview_of_a_recording(self):
        session = self.session()
        plan, _ = session.plan
        row = plan.index[(plan["source"] == "Rig1/Mag-01") & (plan["store"] == "A465")][0]
        self.assertEqual(list(session.recording_rows(row)["store"]), ["A405", "A465"])
        fn, args, kwargs = session.preview_call(row)
        self.assertIs(fn, read_preview)
        data = fn(*args, **kwargs)
        self.assertEqual(sorted(data), [("A405", None), ("A465", None)])
        self.assertEqual(float(data[("A465", None)].samples[0]), 1.0)
        self.assertEqual(data[("A465", None)].fs, 100.0)
        events = plan.index[plan["kind"] == "events"][0]
        with self.assertRaises(ValueError):
            session.preview_call(events)


class JobTests(unittest.TestCase):
    """The jobs in worker processes: what they take and return pickles."""

    def test_a_medpc_import_in_workers(self):
        with tempfile.TemporaryDirectory() as tmp, JobPool(1) as pool:
            root = Path(tmp) / "project"
            dataset = Dataset.create(root)
            medpc = root / "medpc"
            medpc.mkdir()
            for subject in ("S1", "S2"):
                (medpc / f"2026-01-02.Subject {subject}").write_text(MEDPC.format(subject=subject))
            dataset.save_import_profile("medpc", {
                "format": "medpc", "source_root": "medpc",
                "events": [{"store": "Y", "decode": "medpc",
                            "names": {"1": "lp", "2": "mag", "6": "ledon"}}],
                "names": {"subject": {"from": "notes", "field": "Subject"},
                          "session": {"from": "start", "format": "%Y%m%d"},
                          "task": {"from": "notes", "field": "Experiment"}},
            })
            session = ImportSession(root)
            fn, args, kwargs = session.scan_call()
            job = pool.wait(pool.submit(fn, *args, **kwargs), timeout=120)
            self.assertIs(job.state, JobState.DONE, job.error)
            self.assertEqual(job.progress, (2, 2, "2026-01-02.Subject S2"))
            session.set_sources(job.result)
            self.assertEqual(session.counts(), {"new": 2})
            fn, args, kwargs = session.import_call()
            job = pool.wait(pool.submit(fn, *args, **kwargs), timeout=120)
            self.assertIs(job.state, JobState.DONE, job.error)
            self.assertEqual(job.result.written, 2)
            session.finish_import(job.result)
            self.assertEqual(session.counts(), {"imported": 2})
            events = dataset.load_events(RecordingId("S2", "20260102", "Mag", "01", "events"))
            # (the code 8 has no name: it keeps its number)
            self.assertEqual(len(events), 6)
            # the times of a MedPC file are seconds
            self.assertEqual(events.index.get_level_values("onset")[1].total_seconds(), 2.0)
            np.testing.assert_array_equal(events["duration"], 0.0)


if __name__ == "__main__":
    unittest.main()
