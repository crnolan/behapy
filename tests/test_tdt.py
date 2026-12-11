"""``behapy.tdt``: the session map, the events of epoc stores, and the
conversion of blocks, on fake blocks (no TDT files are needed)."""

import datetime
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

try:
    from behapy import tdt
except ImportError as e:  # needs the tdt package
    raise unittest.SkipTest(f"behapy.tdt not importable: {e}")
from behapy.dataset import Dataset, RecordingId


def _block(subject="s1.s2"):
    return SimpleNamespace(
        streams={
            "A465": SimpleNamespace(fs=100.0, start_time=0.0, data=np.arange(50, dtype=np.float32)),
            "A405": SimpleNamespace(fs=100.0, start_time=0.0, data=np.ones(50, dtype=np.float32)),
        },
        epocs={
            # a port word: bit 0 on at 1 s, bit 1 on at 2 s, both off at 3 s
            "PrtA": SimpleNamespace(onset=np.array([1.0, 2.0, 3.0]), data=np.array([1.0, 3.0, 0.0])),
            "Cam1": SimpleNamespace(
                onset=np.array([1.0, 5.0]), offset=np.array([1.5, 5.5]), data=np.array([1.0, 2.0])
            ),
        },
        info=SimpleNamespace(subject=subject, start_date=datetime.datetime(2026, 1, 2, 10, 0, 0)),
    )


class EpocTests(unittest.TestCase):
    def test_the_bits_of_a_port(self):
        events = tdt.get_epoch_df(_block().epocs["PrtA"], event_names=["lp", "mag"])
        self.assertEqual(list(events["event_id"]), ["lp", "mag"])
        self.assertEqual(list(events.index), [1.0, 2.0])
        self.assertEqual(list(events["duration"]), [2.0, 1.0])

    def test_inverted_bits(self):
        epoc = SimpleNamespace(onset=np.array([1.0, 2.0]), data=np.array([0xFFFE, 0xFFFF]))
        events = tdt.get_epoch_df(epoc, event_names=["lp"], invert_events=True)
        lp = events[events["event_id"] == "lp"]
        self.assertEqual(list(lp.index), [1.0])
        self.assertEqual(list(lp["duration"]), [1.0])

    def test_named_values_of_a_store_with_offsets(self):
        events = tdt.get_bounded_epoch_df(_block().epocs["Cam1"], {"1": "frame"})
        self.assertEqual(list(events["event_id"]), ["frame", "2"])
        self.assertEqual(list(events["duration"]), [0.5, 0.5])
        events = tdt.get_bounded_epoch_df(_block().epocs["Cam1"], {1: "frame", 2: "other"})
        self.assertEqual(list(events["event_id"]), ["frame", "other"])

    def test_values_without_names_are_whole_numbers(self):
        events = tdt.get_bounded_epoch_df(_block().epocs["Cam1"])
        self.assertEqual(list(events["event_id"]), ["1", "2"])

    def test_a_list_of_names_does_not_name_values(self):
        with self.assertLogs("behapy.tdt", logging.WARNING) as logs:
            events = tdt.get_bounded_epoch_df(_block().epocs["Cam1"], ["frame"])
        self.assertEqual(list(events["event_id"]), ["1", "2"])
        self.assertIn("need a dict", logs.output[0])


class ConvertTests(unittest.TestCase):
    def _map(self, root):
        rows = pd.DataFrame(
            {
                "block": [root / "blocks" / "b1"] * 4,
                "subject": "s1", "session": "a", "task": "t", "run": "01",
                "type": ["signal", "isosbestic", "epoc", "signal"],
                "tdt_id": ["A465", "A405", "PrtA", "X999"],
                "channel": ["sig", "iso", "events", "missing"],
                "reference": ["iso", None, None, None],
                "label": ["L", "L", "events", "L"],
            }
        )
        return rows

    def test_a_store_that_fails_does_not_stop_the_block(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "blocks" / "b1").mkdir(parents=True)
            with mock.patch.object(tdt, "read_block", return_value=_block()), \
                    self.assertLogs("behapy.tdt", logging.ERROR):
                results = tdt.convert_block(self._map(root), root, ["lp", "mag"])
            self.assertEqual(list(results[:3]), ["written"] * 3)
            self.assertTrue(results[3].startswith("failed: KeyError"), results[3])
            dataset = Dataset(root)
            rec = RecordingId("s1", "a", "t", "01", "L")
            self.assertEqual(dataset.recordings(), [rec])
            self.assertEqual(list(dataset.load_events(rec)["duration"]), [2.0, 1.0])

    def test_a_missing_block_fails_its_rows(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            with mock.patch.object(tdt, "read_block") as read, \
                    self.assertLogs("behapy.tdt", logging.ERROR) as logs:
                results = tdt.convert_block(self._map(root), root, ["lp"])
            read.assert_not_called()
            self.assertTrue(all(r.startswith("failed: there is no block at") for r in results))
            self.assertIn("source data root", logs.output[0])

    def test_the_session_map_is_read_relative_to_the_source_root(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "etc").mkdir()
            fn = root / "etc" / "map.csv"
            self._map(Path("x")).assign(block="blocks/b1").to_csv(fn, index=False)
            self.assertEqual(
                tdt.load_session_tank_map(fn).block[0], (root / "etc").resolve() / "blocks" / "b1"
            )
            self.assertEqual(
                tdt.load_session_tank_map(fn, "../src").block[0],
                (root / "src" / "blocks" / "b1").resolve(),
            )
            # names stay strings: run "01" is not the number 1
            self.assertEqual(tdt.load_session_tank_map(fn).run[0], "01")


class GenerateMappingTests(unittest.TestCase):
    def test_a_label_from_the_file_name_is_not_the_name_of_an_events_file(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            folder = root / "synapse" / "s1L" / "day-01"
            folder.mkdir(parents=True)
            (folder / "x.tev").write_bytes(b"")
            with mock.patch.object(tdt, "read_block", return_value=_block("s1")):
                mapping = tdt.generate_mapping(
                    root,
                    filename_re=r"(?P<subject>s\d)(?P<label>[LR])[/\\](?P<session>[^/\\]+)",
                    default_task="t",
                    default_run="01",
                    stream_map={"A465": ("signal", "sig", "iso", "DMS")},
                    epoc_map={"PrtA": "events"},
                )
            self.assertEqual(
                mapping.set_index("tdt_id")["label"].to_dict(), {"A465": "L", "PrtA": "events"}
            )
            self.assertEqual(set(mapping["session"]), {"day.01"})


if __name__ == "__main__":
    unittest.main()
