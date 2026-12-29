import contextlib
import inspect
import io
import os
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("KMP_AFFINITY", "disabled")

import behapy  # noqa: E402
from behapy import events as E  # noqa: E402
from behapy import templates  # noqa: E402

FS = 10.0
LEVELS = ("subject", "session", "task", "run", "label")
REC = ("s1", "ses1", "task", "1", "lab")
WINDOW = (-1.0, 3.0)

# The dense regression functions that behapy.events had before 0.9.0
REMOVED = (
    "build_design_matrix",
    "build_design_matrices",
    "regress",
    "regress_levels",
    "build_event_design_matrix",
    "regress_events",
    "build_ert_matrix",
    "build_ert_matrices",
)


def _kernel(t, tp):
    x = np.clip(t, 0, None) / tp
    return np.where(t >= 0, x ** 3 * np.exp(3 * (1 - x)), 0.0)


def _events(onsets, ids, duration=0.1):
    """An events frame of one recording: events at ``onsets`` (in
    seconds) with the types ``ids``, indexed by onset and event_id."""
    index = pd.MultiIndex.from_arrays(
        [pd.to_timedelta(onsets, unit="s"), ids], names=["onset", "event_id"]
    )
    return pd.DataFrame({"duration": duration}, index=index)


def _of_type(events, *ids):
    """Rows of ``events`` whose type is one of ``ids``."""
    return np.isin(events.index.get_level_values("event_id"), ids)


def _synthetic(seed=0, duration=900.0):
    """Noiseless recording: two event types with known shapes and per-event amplitudes."""
    rng = np.random.default_rng(seed)
    onsets = np.sort(rng.uniform(2, duration - 5, 300))
    ids = np.where(rng.random(onsets.size) < 0.7, "a", "b")
    amp = rng.lognormal(0, 0.4, onsets.size)
    tp = {"a": 0.5, "b": 1.0}
    n = int(duration * FS)
    y = np.zeros(n)
    # Responses end inside the template window, so the FIR model is exact.
    k_t = np.arange(int(round(WINDOW[1] * FS))) / FS
    for on, eid, a in zip(onsets, ids, amp):
        i0 = int(round(on * FS))
        k = _kernel(k_t, tp[eid])
        m = min(k.size, n - i0)
        y[i0:i0 + m] += a * k[:m]
    t = pd.to_timedelta(np.arange(n) / FS, unit="s")
    data = pd.concat({REC: pd.DataFrame({"y": y}, index=pd.Index(t, name="time"))}, names=LEVELS)
    events = pd.concat({REC: _events(onsets, ids)}, names=LEVELS)
    scales = pd.Series(amp, index=events.index)
    return data, events, scales, tp


def _build(data, events, **kwargs):
    """The templates of all recordings together, as a Series."""
    kwargs.setdefault("pooling", "all")
    return templates.build_templates(data, events, WINDOW, fs=FS, min_events=10, **kwargs).templates


class TestEventScales(unittest.TestCase):
    """build_templates with a weight per event."""

    def test_unit_scales_match_unweighted(self):
        data, events, scales, _ = _synthetic()
        ones = pd.Series(1.0, index=events.index)
        pd.testing.assert_series_equal(_build(data, events), _build(data, events, weights=ones))

    def test_scaled_columns_are_counted_as_events(self):
        # Scales below 1 must not drop columns through the min_events filter.
        data, events, scales, _ = _synthetic()
        small = pd.Series(0.01, index=events.index)
        self.assertTrue(_build(data, events).index.equals(_build(data, events, weights=small).index))

    def test_true_scales_recover_kernels(self):
        data, events, scales, tp = _synthetic()
        tpl = _build(data, events, weights=scales)
        unweighted = _build(data, events)
        for eid in ("a", "b"):
            off = tpl.loc[eid].index.to_numpy()
            truth = _kernel(np.round(off * FS) / FS, tp[eid])
            np.testing.assert_allclose(tpl.loc[eid].to_numpy(), truth, atol=1e-8)
            # Without the scales the template is the mean amplitude times the kernel.
            self.assertGreater(np.abs(unweighted.loc[eid].to_numpy() - truth).max(), 1e-3)
        # A constant added to the data goes to the intercept of the
        # recording, which is fitted by default: the kernels
        # are recovered as before. Without the intercept, as the dense
        # functions fitted, the constant leaks into the templates.
        shifted = data + 2.0
        with_intercept = _build(shifted, events, weights=scales)
        np.testing.assert_allclose(with_intercept.to_numpy(), tpl.to_numpy(), atol=1e-8)
        without = _build(shifted, events, weights=scales, intercept=False)
        self.assertGreater(np.abs(without.to_numpy() - tpl.to_numpy()).max(), 0.1)

    def test_levels_pass_scales(self):
        data, events, scales, tp = _synthetic()
        tpl = _build(data, events, pooling=templates.Group(LEVELS), weights=scales)
        off = tpl.loc[REC + ("a",)].index.to_numpy()
        np.testing.assert_allclose(tpl.loc[REC + ("a",)].to_numpy(),
                                   _kernel(np.round(off * FS) / FS, tp["a"]), atol=1e-8)
        # A group of all recording levels is one recording.
        rec = _build(data, events, pooling="recording", weights=scales)
        pd.testing.assert_series_equal(tpl, rec)

    def test_events_outside_data_are_skipped(self):
        # Events with no matching sample must not change the templates.
        data, events, scales, tp = _synthetic()
        cut = pd.to_timedelta(600, unit="s")
        d = data[data.index.get_level_values("time") < cut]
        onset = events.index.get_level_values("onset")

        def build(ev, **kwargs):
            return _build(d, ev, weights=scales.loc[ev.index], **kwargs)

        with self.assertLogs("behapy.templates.solvers", level="WARNING") as logs:
            t_all = build(events)
        self.assertTrue(any("no data sample within half a sample" in m for m in logs.output))
        inside = events[onset < cut]
        self.assertLess(len(inside), len(events))
        pd.testing.assert_series_equal(t_all, build(inside))
        for eid in ("a", "b"):
            off = t_all.loc[eid].index.to_numpy()
            np.testing.assert_allclose(t_all.loc[eid].to_numpy(), _kernel(np.round(off * FS) / FS, tp[eid]), atol=1e-8)
        # An event that is left out although its response is in the data
        # is another matter (here one at 598.4 s). The dense functions
        # fitted only the samples inside the window of an event, so its
        # response did not count. With the intercept every
        # valid sample is fitted, and the response changes the templates.
        earlier = events[onset < cut - pd.to_timedelta(5, unit="s")]
        self.assertEqual(len(inside) - len(earlier), 1)
        self.assertGreater(np.abs(t_all - build(earlier)).max(), 1e-4)
        without = build(events, intercept=False)
        self.assertLess(np.abs(without - build(earlier, intercept=False)).max(), 1e-8)


class TestEventsModule(unittest.TestCase):
    def test_template_functions_are_in_behapy_templates_only(self):
        self.assertFalse(hasattr(E, "build_templates"))
        self.assertFalse(hasattr(E, "fit_templates"))
        self.assertFalse(hasattr(E, "templates"))

    def test_dense_functions_are_removed(self):
        for name in REMOVED:
            self.assertFalse(hasattr(E, name), name)

    def test_no_torch(self):
        # behapy.events and behapy.templates import on Python 3.11 and
        # without torch: no warnings.deprecated, no torch.
        # From 0.9.0 nothing under src names torch.
        source = Path(behapy.__file__).parent
        for module in [source / "events.py", *sorted((source / "templates").glob("*.py"))]:
            text = module.read_text()
            self.assertNotIn("torch", text, module.name)
            self.assertNotIn("deprecated", text, module.name)
        with_torch = sorted(
            p.relative_to(source).as_posix() for p in source.rglob("*.py") if "torch" in p.read_text()
        )
        self.assertEqual(with_torch, [])


class TestEventsFrame(unittest.TestCase):
    """The form of events: ``event_id`` is a level of the index."""

    def test_check_events(self):
        one = _events([1.0, 2.0], ["a", "b"])
        E.check_events(one)
        several = pd.concat({REC: one}, names=LEVELS)
        E.check_events(several)
        # the order of the levels is not checked, their names are
        E.check_events(one.swaplevel())
        as_column = one.reset_index("event_id")
        with self.assertRaisesRegex(ValueError, "event_id as an index level"):
            E.check_events(as_column)
        with self.assertRaisesRegex(ValueError, r"must have the levels \['onset', 'event_id'\]; it has \['onset'\]"):
            E.check_events(one.droplevel("event_id"))
        with self.assertRaisesRegex(ValueError, "must have the levels"):
            E.check_events(one.rename_axis(index={"onset": "time"}))
        with self.assertRaisesRegex(ValueError, "must have the levels"):
            E.check_events(one.reset_index(drop=True))
        # events without a type: only the onset is asked for
        E.check_events(one.droplevel("event_id"), event_id=False)
        E.check_events(as_column, event_id=False)
        with self.assertRaisesRegex(ValueError, r"must have the levels \['onset'\]"):
            E.check_events(one.reset_index(drop=True), event_id=False)

    def test_functions_refuse_event_id_as_a_column(self):
        data = _ramp()
        as_column = _events([10.0, 30.0], ["a", "b"]).reset_index("event_id")
        calls = {
            "find_events": lambda: E.find_events(as_column, reference="a", source="b"),
            "per_event_erts": lambda: E.per_event_erts(data, as_column, {"a": (-1.0, 2.0), "b": (-1.0, 2.0)}, fs=FS),
            "extract_erts": lambda: E.extract_erts(data, as_column, (-1.0, 2.0), fs=FS),
            "extract_erts, a window per type": lambda: E.extract_erts(data, as_column, {"a": (-1.0, 2.0)}, fs=FS),
        }
        for name, call in calls.items():
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "event_id as an index level"):
                call()
        # fixed_window_erts takes events without a type, and any other
        # level or column they have
        erts = E.fixed_window_erts(data, as_column, (-1.0, 2.0), fs=FS)
        self.assertEqual(list(erts.index.names), ["onset", "time", "offset"])


class TestFindEvents(unittest.TestCase):
    """find_events on events frames.

    Rewards (pel, suc) and magazine entries (mag): an entry that follows
    a reward with no other entry between them is a rewarded entry.
    """

    @classmethod
    def setUpClass(cls):
        cls.one = _events(
            [10.0, 12.0, 20.0, 30.0, 31.0, 40.0],
            ["pel", "mag", "mag", "suc", "mag", "mag"],
            duration=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        )
        cls.presses = _events([1.0, 2.0, 10.0, 11.0, 12.0], ["lp", "lp", "lp", "mag", "lp"])
        cls.both = pd.concat({("s1", "1"): cls.one, ("s2", "1"): cls.presses}, names=["subject", "session"])

    def _find(self, events, **kwargs):
        # A recording without a match gives a frame without rows that
        # has the dtypes of one with rows: concatenating it with the
        # others gives no FutureWarning (pandas 2) and leaves the
        # dtype of duration as it is (pandas 3)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            return E.find_events(events, **kwargs)

    def _rows(self, events):
        return [(onset.total_seconds(), eid) for onset, eid in events.index]

    def test_found_events_without_a_name(self):
        found = self._find(self.one, reference="mag", source=["pel", "suc"])
        # only the events found, without a type, with the duration of
        # the reference event
        self.assertEqual(list(found.index.names), ["onset"])
        self.assertEqual(list(found.columns), ["duration"])
        self.assertEqual([onset.total_seconds() for onset in found.index], [12.0, 31.0])
        self.assertEqual(list(found["duration"]), [0.2, 0.5])
        # the direction is that of the reference from the source
        back = self._find(self.one, reference="pel", source="mag", direction="backward")
        self.assertEqual([onset.total_seconds() for onset in back.index], [10.0])

    def test_concatenate_as_and_add_inverse_as(self):
        found = self._find(
            self.one, reference="mag", source=["pel", "suc"], concatenate_as="REWmag", add_inverse_as="NOREWmag"
        )
        # an events frame: the events given and the new ones, sorted
        E.check_events(found)
        self.assertEqual(list(found.index.names), ["onset", "event_id"])
        self.assertEqual(list(found.columns), ["duration"])
        self.assertEqual(
            self._rows(found),
            [
                (10.0, "pel"),
                (12.0, "REWmag"), (12.0, "mag"),
                (20.0, "NOREWmag"), (20.0, "mag"),
                (30.0, "suc"),
                (31.0, "REWmag"), (31.0, "mag"),
                (40.0, "NOREWmag"), (40.0, "mag"),
            ],
        )
        self.assertTrue(found.index.is_monotonic_increasing)
        self.assertTrue(found.index.is_unique)
        # a new event has the duration of its reference event
        self.assertEqual(list(found.loc[_of_type(found, "REWmag"), "duration"]), [0.2, 0.5])
        self.assertEqual(list(found.loc[_of_type(found, "NOREWmag"), "duration"]), [0.3, 0.6])
        # the events given are in the result as they were
        pd.testing.assert_frame_equal(found[_of_type(found, "pel", "suc", "mag")], self.one.sort_index())
        # without the inverse
        named = self._find(self.one, reference="mag", source=["pel", "suc"], concatenate_as="REWmag")
        pd.testing.assert_frame_equal(named, found[~_of_type(found, "NOREWmag")])
        # the events given are not changed
        self.assertEqual(list(self.one.index.names), ["onset", "event_id"])
        self.assertEqual(len(self.one), 6)

    def test_the_result_is_the_input_of_the_next_call(self):
        first = self._find(
            self.one, reference="mag", source=["pel", "suc"], concatenate_as="REWmag", add_inverse_as="NOREWmag"
        )
        second = self._find(first, reference="REWmag", source="pel", concatenate_as="PELmag")
        self.assertEqual([row for row in self._rows(second) if row[1] == "PELmag"], [(12.0, "PELmag")])
        self.assertEqual(len(second), len(first) + 1)

    def test_tolerance_and_exact_matches(self):
        # a press within 2 s after another press or a magazine entry
        # continues a chain; the others start one
        found = self._find(
            self.presses,
            reference="lp",
            source=["lp", "mag"],
            direction="forward",
            allow_exact_matches=False,
            tolerance=pd.to_timedelta("2s"),
            concatenate_as="chain",
            add_inverse_as="first",
        )
        new = [row for row in self._rows(found) if row[1] in ("chain", "first")]
        self.assertEqual(new, [(1.0, "first"), (2.0, "chain"), (10.0, "first"), (12.0, "chain")])
        # an exact match is a press that follows itself
        exact = self._find(self.presses, reference="lp", source="lp", tolerance=pd.to_timedelta("2s"))
        self.assertEqual([onset.total_seconds() for onset in exact.index], [1.0, 2.0, 10.0, 12.0])

    def test_reject(self):
        # an entry between the reward and the next entry: with mag as a
        # rejecting event, the source nearest to an entry can be another
        # entry, and that entry is then not found
        events = _events([10.0, 11.0, 12.0], ["pel", "mag", "mag"])
        plain = self._find(events, reference="mag", source="pel", allow_exact_matches=False)
        self.assertEqual([onset.total_seconds() for onset in plain.index], [11.0])
        rejected = self._find(events, reference="mag", source="pel", reject=["mag"], allow_exact_matches=False)
        self.assertEqual([onset.total_seconds() for onset in rejected.index], [11.0])

    def test_the_nearest_source_event(self):
        # each reference event is decided by the event nearest to it,
        # among several of one type that lead to it
        def found(events, **kwargs):
            out = self._find(_events([t for t, _ in events], [e for _, e in events]), reference="mag", **kwargs)
            return [onset.total_seconds() for onset in out.index]

        # the press between the pellet and the entry rejects the entry,
        # though an earlier press leads to the entry too
        self.assertEqual(found([(1.0, "lp"), (2.0, "pel"), (3.0, "lp"), (4.0, "mag")], source="pel", reject=["lp"]), [])
        # the second pellet follows the press: the entry is found
        self.assertEqual(
            found([(1.0, "pel"), (2.0, "lp"), (3.0, "pel"), (4.0, "mag")], source="pel", reject=["lp"]), [4.0]
        )
        # the latency is from the nearest pellet
        events = _events([1.0, 3.0, 4.0], ["pel", "pel", "mag"])
        binned = self._find(events, reference="mag", source="pel", bins=[0, 2, 5], labels=["fast", "slow"])
        self.assertEqual([row for row in self._rows(binned) if row[1] in ("fast", "slow")], [(4.0, "fast")])
        # backward: the nearest is the first after the reference event
        self.assertEqual(
            found([(1.0, "mag"), (2.0, "pel"), (3.0, "lp"), (4.0, "pel")], source="pel", reject=["lp"],
                  direction="backward"),
            [1.0],
        )
        self.assertEqual(
            found([(1.0, "mag"), (2.0, "lp"), (3.0, "pel"), (4.0, "lp")], source="pel", reject=["lp"],
                  direction="backward"),
            [],
        )
        # the same event twice gives one new event
        twice = _events([1.0, 1.0, 2.0], ["pel", "pel", "mag"])
        named = self._find(twice, reference="mag", source="pel", concatenate_as="REWmag")
        self.assertEqual([row for row in self._rows(named) if row[1] == "REWmag"], [(2.0, "REWmag")])

    def test_bins(self):
        found = self._find(
            self.one, reference="mag", source=["pel", "suc"], bins=[0, 1, 5], labels=["fast", "slow"]
        )
        E.check_events(found)
        self.assertEqual(
            [row for row in self._rows(found) if row[1] in ("fast", "slow")], [(12.0, "slow"), (31.0, "fast")]
        )
        self.assertEqual(len(found), len(self.one) + 2)

    def test_several_recordings(self):
        found = self._find(
            self.both, reference="mag", source=["pel", "suc"], concatenate_as="REWmag", add_inverse_as="NOREWmag"
        )
        E.check_events(found)
        self.assertEqual(list(found.index.names), ["subject", "session", "onset", "event_id"])
        self.assertTrue(found.index.is_monotonic_increasing)
        # each recording is as from a call on that recording alone
        alone = self._find(
            self.one, reference="mag", source=["pel", "suc"], concatenate_as="REWmag", add_inverse_as="NOREWmag"
        )
        pd.testing.assert_frame_equal(found.loc[("s1", "1")], alone)
        # the second recording has no reward: its one entry is not rewarded
        second = found.loc[("s2", "1")]
        self.assertEqual(
            [row for row in self._rows(second) if row[1] not in ("lp", "mag")], [(11.0, "NOREWmag")]
        )
        self.assertEqual(len(second), len(self.presses) + 1)
        # without a name: the events found, indexed by the recording and
        # the onset
        plain = self._find(self.both, reference="mag", source=["pel", "suc"])
        self.assertEqual(list(plain.index.names), ["subject", "session", "onset"])
        self.assertEqual(
            [(s, onset.total_seconds()) for s, _, onset in plain.index], [("s1", 12.0), ("s1", 31.0)]
        )

    def test_nothing_found(self):
        found = self._find(
            self.both, reference="mag", source=["nothing"], concatenate_as="REWmag", add_inverse_as="NOREWmag"
        )
        E.check_events(found)
        # every entry is one that follows no source
        self.assertEqual(_of_type(found, "REWmag").sum(), 0)
        self.assertEqual(_of_type(found, "NOREWmag").sum(), _of_type(self.both, "mag").sum())
        self.assertEqual(found["duration"].dtype, self.both["duration"].dtype)
        # without a name: no rows, with the index levels and the dtype
        # of a result with rows
        plain = self._find(self.both, reference="mag", source=["nothing"])
        self.assertEqual(len(plain), 0)
        self.assertEqual(list(plain.index.names), ["subject", "session", "onset"])
        self.assertEqual(plain["duration"].dtype, self.both["duration"].dtype)
        one = self._find(self.one, reference="mag", source=["nothing"])
        self.assertEqual(len(one), 0)
        self.assertEqual(list(one.index.names), ["onset"])
        self.assertEqual(one["duration"].dtype, self.one["duration"].dtype)

    def test_iterable_source_and_reject(self):
        # issue #25: tuples, sets, and generators work in any combination
        events = _events([1.0, 2.0, 5.0, 6.0], ["pel", "mag", "lp", "mag"])
        expected = self._find(events, reference="mag", source=["pel"], reject=["lp"], concatenate_as="REW")
        pd.testing.assert_frame_equal(
            self._find(events, reference="mag", source=("pel",), reject=("lp",), concatenate_as="REW"), expected
        )
        pd.testing.assert_frame_equal(
            self._find(events, reference="mag", source=["pel"], reject=("lp",), concatenate_as="REW"), expected
        )
        pd.testing.assert_frame_equal(
            self._find(events, reference="mag", source="pel", reject=("lp",), concatenate_as="REW"), expected
        )
        pd.testing.assert_frame_equal(
            self._find(events, reference="mag", source={"pel"}, reject=(x for x in ("lp",)), concatenate_as="REW"), expected
        )
        no_reject = self._find(events, reference="mag", source=["pel"], concatenate_as="REW")
        pd.testing.assert_frame_equal(
            self._find(events, reference="mag", source=("pel",), concatenate_as="REW"), no_reject
        )

    def test_tied_source_events_emit_one_row(self):
        # issue #24.1: two source types at the same onset give one new event
        one = _events([1.0, 1.0, 2.0], ["pel", "suc", "mag"])
        found = self._find(one, reference="mag", source=["pel", "suc"], concatenate_as="REW")
        self.assertEqual(
            self._rows(found),
            [(1.0, "pel"), (1.0, "suc"), (2.0, "REW"), (2.0, "mag")],
        )
        self.assertTrue(found.index.is_unique)
        # multi-recording path matches row for row
        both = pd.concat({("s1", "1"): one, ("s2", "1"): one}, names=["subject", "session"])
        found_both = self._find(both, reference="mag", source=["pel", "suc"], concatenate_as="REW")
        self.assertTrue(found_both.index.is_unique)
        pd.testing.assert_frame_equal(found_both.loc[("s1", "1")], found)

    def test_bins_default_labels_int_and_out_of_bin(self):
        # issue #24.2: default labels, integer bins, dropping out-of-bin latencies
        events = _events([1.0, 2.0, 10.0, 15.0, 20.0, 60.0], ["lp", "mag", "lp", "mag", "lp", "mag"])
        default_edges = self._find(events, reference="mag", source="lp", bins=[0, 2, 10])
        self.assertEqual(
            [row for row in self._rows(default_edges) if row[1] not in ("lp", "mag")],
            [(2.0, "0"), (15.0, "1")],
        )
        self.assertFalse(default_edges.index.get_level_values("event_id").isna().any())

        explicit = self._find(
            events, reference="mag", source="lp", bins=[0, 2, 10], labels=["fast", "slow"], add_inverse_as="other"
        )
        self.assertEqual(
            [row for row in self._rows(explicit) if row[1] in ("fast", "slow", "other")],
            [(2.0, "fast"), (15.0, "slow"), (60.0, "other")],
        )
        self.assertFalse(explicit.index.get_level_values("event_id").isna().any())

        int_bins = self._find(events, reference="mag", source="lp", bins=2)
        added = [row for row in self._rows(int_bins) if row[1] not in ("lp", "mag")]
        self.assertEqual(len(added), 3)
        self.assertEqual(sorted({eid for _, eid in added}), ["0", "1"])

        # empty match with integer bins does not crash
        empty = self._find(events, reference="mag", source="missing", bins=2)
        pd.testing.assert_frame_equal(empty, events.sort_index())

        # numeric event_id gets integer default labels so sorting does not mix int/str
        numeric = _events([1.0, 2.0, 10.0, 15.0], [10.0, 20.0, 10.0, 20.0])
        num_binned = self._find(numeric, reference=20.0, source=10.0, bins=2)
        num_added = [eid for _, eid in self._rows(num_binned) if eid not in (10.0, 20.0)]
        self.assertEqual(sorted(set(num_added)), [0, 1])

    def test_list_and_numeric_reference(self):
        # issue #24.3: list reference with add_inverse_as, and bare non-str event ids
        events = _events([1.0, 2.0, 5.0, 9.0], ["pel", "mag", "mag2", "mag"])
        single_list = self._find(events, reference=["mag"], source="pel", concatenate_as="REW", add_inverse_as="NOREW")
        bare = self._find(events, reference="mag", source="pel", concatenate_as="REW", add_inverse_as="NOREW")
        pd.testing.assert_frame_equal(single_list, bare)

        multi_ref = self._find(events, reference=["mag", "mag2"], source="pel", concatenate_as="REW", add_inverse_as="NOREW")
        self.assertEqual(
            [row for row in self._rows(multi_ref) if row[1] in ("REW", "NOREW")],
            [(2.0, "REW"), (5.0, "NOREW"), (9.0, "NOREW")],
        )

        # duplicate onset across two reference types yields one inverse row
        dup_ref = _events([2.0, 2.0], ["mag", "mag2"])
        dup_inv = self._find(dup_ref, reference=["mag", "mag2"], source="pel", concatenate_as="REW", add_inverse_as="NOREW")
        self.assertEqual(
            [row for row in self._rows(dup_inv) if row[1] == "NOREW"],
            [(2.0, "NOREW")],
        )

        numeric = _events([1.0, 2.0, 10.0, 15.0, 20.0], [1.0, 2.0, 1.0, 2.0, 1.0])
        num_out = self._find(numeric, reference=2.0, source=1.0, concatenate_as=3.0, add_inverse_as=4.0)
        self.assertEqual(
            [row for row in self._rows(num_out) if row[1] in (3.0, 4.0)],
            [(2.0, 3.0), (15.0, 3.0)],
        )
        num_list = self._find(numeric, reference=[2.0], source=[1.0], concatenate_as=3.0, add_inverse_as=4.0)
        pd.testing.assert_frame_equal(num_out, num_list)

        # multi-recording with bare numeric reference/source
        both = pd.concat({("s1", "1"): numeric, ("s2", "1"): numeric}, names=["subject", "session"])
        both_out = self._find(both, reference=2.0, source=1.0, concatenate_as=3.0, add_inverse_as=4.0)
        pd.testing.assert_frame_equal(both_out.loc[("s1", "1")], num_out)


class TestFixedWindowErts(unittest.TestCase):
    def _data(self):
        n = 600
        t = pd.to_timedelta(np.arange(n) / FS, unit="s")
        data = pd.DataFrame({"y": np.arange(n, dtype=float)}, index=pd.Index(t, name="time"))
        # samples from 20 s to 25 s are missing
        data = data[(np.arange(n) < 200) | (np.arange(n) >= 250)]
        return data

    def test_events_without_a_sample_are_skipped(self):
        # An event with no sample within half a sample of its
        # onset (in removed samples, or after the end of the data) gets
        # no trace. Before, its trace was taken at the last sample.
        data = self._data()
        onsets = pd.to_timedelta([10.0, 22.0, 30.0, 100.0], unit="s")
        events = pd.DataFrame({"duration": 0.1}, index=pd.Index(onsets, name="onset"))
        with self.assertLogs("behapy.events", level="WARNING") as logs:
            erts = E.fixed_window_erts(data, events, window=(-1.0, 2.0), fs=FS)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("2 of 4 events have no data sample", logs.output[0])
        kept = erts.index.get_level_values("onset").unique()
        self.assertEqual(list(kept), list(onsets[[0, 2]]))
        for onset, sample in ((onsets[0], 100), (onsets[2], 300)):
            ert = erts.loc[onset]
            offsets = ert.index.get_level_values("offset").to_numpy()
            np.testing.assert_array_equal(offsets, np.arange(-10, 21))
            # each trace is labelled with its own event
            np.testing.assert_array_equal(ert["y"].to_numpy(), sample + offsets)

    def test_all_events_matched_is_unchanged(self):
        data = self._data()
        onsets = pd.to_timedelta([10.0, 30.0, 40.02], unit="s")
        events = pd.DataFrame({"duration": 0.1}, index=pd.Index(onsets, name="onset"))
        erts = E.fixed_window_erts(data, events, window=(-1.0, 2.0), fs=FS)
        self.assertEqual(list(erts.index.get_level_values("onset").unique()), list(onsets))
        self.assertEqual(float(erts.loc[onsets[2]].xs(0, level="offset")["y"].iloc[0]), 400.0)

    def test_no_event_with_a_sample_gives_a_frame_without_rows(self):
        # One event in the removed samples and two after the end of the
        # data: no event has a data sample. The function raised
        # "No objects to concatenate"; it returns a frame without rows
        # that has the columns of the data and the index levels of a
        # result with rows, and one warning gives the number of events.
        data = self._data()
        data["count"] = 1
        window = (-1.0, 2.0)
        onsets = pd.to_timedelta([22.0, 100.0, 200.0], unit="s")
        events = pd.DataFrame({"duration": 0.1}, index=pd.Index(onsets, name="onset"))
        with self.assertLogs("behapy.events", level="WARNING") as logs:
            erts = E.fixed_window_erts(data, events, window=window, fs=FS)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("3 of 3 events have no data sample", logs.output[0])
        self.assertEqual(len(erts), 0)
        self.assertTrue(erts.columns.equals(data.columns))
        self.assertEqual(list(erts.dtypes), list(data.dtypes))
        inside = pd.DataFrame(
            {"duration": 0.1}, index=pd.Index(pd.to_timedelta([10.0, 30.0], unit="s"), name="onset")
        )
        full = E.fixed_window_erts(data, inside, window=window, fs=FS)
        self.assertEqual(list(erts.index.names), ["onset", "time", "offset"])
        self.assertEqual(list(erts.index.names), list(full.index.names))
        self.assertEqual([lv.dtype for lv in erts.index.levels], [lv.dtype for lv in full.index.levels])
        # with a baseline, too
        with self.assertLogs("behapy.events", level="WARNING"):
            scaled = E.fixed_window_erts(data, events, window=window, method="z", baseline_window=(-1.0, 0.0), fs=FS)
        self.assertEqual(len(scaled), 0)
        self.assertTrue(scaled.columns.equals(data.columns))
        # further index levels of the events are kept
        typed = events.assign(event_id="a").set_index("event_id", append=True)
        with self.assertLogs("behapy.events", level="WARNING"):
            erts_typed = E.fixed_window_erts(data, typed, window=window, fs=FS)
        self.assertEqual(len(erts_typed), 0)
        self.assertEqual(list(erts_typed.index.names), ["onset", "event_id", "time", "offset"])
        # no events at all: the same frame, and nothing to warn of
        with self.assertNoLogs("behapy.events", level="WARNING"):
            none = E.fixed_window_erts(data, events.iloc[:0], window=window, fs=FS)
        pd.testing.assert_frame_equal(none, erts)


def _ramp(first=0.0, n=600):
    """One recording at 10 Hz whose value is ``first`` plus the sample number."""
    t = pd.to_timedelta(np.arange(n) / FS, unit="s")
    data = pd.DataFrame({"y": first + np.arange(n, dtype=float)}, index=pd.Index(t, name="time"))
    return data


def _two_recordings(events_1, events_2):
    """Two recordings of 60 s, the second 1000 above the first, and their events."""
    names = ["subject", "session"]
    data = pd.concat({("s1", "1"): _ramp(), ("s2", "1"): _ramp(first=1000.0)}, names=names)
    events = pd.concat({("s1", "1"): events_1, ("s2", "1"): events_2}, names=names)
    return data, events


class TestErtsWithoutASample(unittest.TestCase):
    """per_event_erts and extract_erts when events have no data sample.

    The recordings last 60 s, so an event at 100 s or 200 s has no
    sample within half a sample of its onset.
    """

    WINDOW = (-1.0, 2.0)

    def test_per_event_erts_skips_a_type_without_a_sample(self):
        # Type b lies entirely outside the data. The call raised
        # "No objects to concatenate"; now the type is skipped with a
        # warning that names it, and the other types are as without it.
        data = _ramp()
        events = _events([10.0, 30.0, 40.0, 100.0, 200.0], ["a", "a", "c", "b", "b"])
        window = {"a": self.WINDOW, "b": self.WINDOW, "c": (-0.5, 1.0)}
        with self.assertLogs("behapy.events", level="WARNING") as logs:
            erts = E.per_event_erts(data, events, window, fs=FS)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("None of the 2 events of type b has a data sample", logs.output[0])
        with self.assertNoLogs("behapy.events", level="WARNING"):
            without = E.per_event_erts(data, events[~_of_type(events, "b")], window, fs=FS)
        pd.testing.assert_frame_equal(erts, without)
        # the index levels of the events, then time and offset: the
        # layout of fixed_window_erts
        self.assertEqual(list(erts.index.names), ["onset", "event_id", "time", "offset"])
        self.assertEqual(sorted(erts.index.get_level_values("event_id").unique()), ["a", "c"])
        first = erts.loc[(pd.to_timedelta(10.0, unit="s"), "a")]
        offsets = first.index.get_level_values("offset").to_numpy()
        np.testing.assert_array_equal(offsets, np.arange(-10, 21))
        np.testing.assert_array_equal(first["y"].to_numpy(), 100.0 + offsets)
        self.assertEqual(len(erts.xs("c", level="event_id")), 16)
        # the same with a baseline per type
        baseline = {eid: (-1.0, 0.0) for eid in window}
        with self.assertLogs("behapy.events", level="WARNING"):
            scaled = E.per_event_erts(data, events, window, method="z", baseline_window=baseline, fs=FS)
        pd.testing.assert_frame_equal(
            scaled,
            E.per_event_erts(data, events[~_of_type(events, "b")], window, method="z", baseline_window=baseline, fs=FS),
        )
        # no type has a sample: a frame without rows, the same columns and levels
        with self.assertLogs("behapy.events", level="WARNING") as logs:
            none = E.per_event_erts(data, events[_of_type(events, "b")], window, fs=FS)
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(len(none), 0)
        self.assertTrue(none.columns.equals(data.columns))
        self.assertEqual(list(none.index.names), list(erts.index.names))

    def test_extract_erts_keeps_the_other_recordings_and_types(self):
        # In the second recording type b lies entirely outside the data.
        # Both recordings, and both types of the first, come back as
        # from a call without the events of that type.
        data, events = _two_recordings(
            _events([10.0, 30.0, 40.0], ["a", "a", "b"]),
            _events([10.0, 30.0, 100.0, 200.0], ["a", "a", "b", "b"]),
        )
        with self.assertLogs("behapy.events", level="WARNING") as logs:
            erts = E.extract_erts(data, events, self.WINDOW, fs=FS)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("2 of 4 events have no data sample", logs.output[0])
        outside = (events.index.get_level_values("subject") == "s2") & _of_type(events, "b")
        self.assertEqual(outside.sum(), 2)
        with self.assertNoLogs("behapy.events", level="WARNING"):
            without = E.extract_erts(data, events[~outside], self.WINDOW, fs=FS)
        pd.testing.assert_frame_equal(erts, without)
        self.assertEqual(
            list(erts.index.names), ["subject", "session", "onset", "event_id", "time", "offset"]
        )
        kept = set(zip(erts.index.get_level_values("subject"), erts.index.get_level_values("event_id")))
        self.assertEqual(kept, {("s1", "a"), ("s1", "b"), ("s2", "a")})
        trace = erts.loc[("s2", "1", pd.to_timedelta(30.0, unit="s"), "a")]
        np.testing.assert_array_equal(
            trace["y"].to_numpy(), 1300.0 + trace.index.get_level_values("offset").to_numpy()
        )

    def test_extract_erts_when_a_recording_has_no_event_with_a_sample(self):
        # No event of the second recording has a data sample. The
        # recording was dropped with "Error occurred while processing
        # group"; now it has no rows, and the first recording is as from
        # a call on that recording alone.
        data, events = _two_recordings(
            _events([10.0, 30.0, 40.0], ["a", "a", "b"]),
            _events([100.0, 200.0], ["a", "b"]),
        )
        with self.assertLogs("behapy.events", level="WARNING") as logs:
            erts = E.extract_erts(data, events, self.WINDOW, fs=FS)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("2 of 2 events have no data sample", logs.output[0])
        first_data = data[data.index.get_level_values("subject") == "s1"]
        first_events = events[events.index.get_level_values("subject") == "s1"]
        pd.testing.assert_frame_equal(erts, E.extract_erts(first_data, first_events, self.WINDOW, fs=FS))
        # no recording has an event with a sample: no error, a frame
        # without rows that has the columns of the data and the same
        # index levels
        data, events = _two_recordings(
            _events([100.0], ["a"]), _events([100.0, 200.0], ["a", "b"])
        )
        with self.assertLogs("behapy.events", level="WARNING") as logs:
            none = E.extract_erts(data, events, self.WINDOW, fs=FS)
        self.assertEqual(len(logs.output), 2)
        self.assertFalse(any("Error occurred" in m for m in logs.output))
        self.assertEqual(len(none), 0)
        self.assertTrue(none.columns.equals(data.columns))
        self.assertEqual(list(none.index.names), list(erts.index.names))
        # and for one recording without recording levels
        with self.assertLogs("behapy.events", level="WARNING"):
            one = E.extract_erts(_ramp(), _events([100.0, 200.0], ["a", "b"]), self.WINDOW, fs=FS)
        self.assertEqual(len(one), 0)
        self.assertEqual(list(one.index.names), ["onset", "event_id", "time", "offset"])


class TestExtractErts(unittest.TestCase):
    """extract_erts with a window per event type, a recording that
    fails and a recording without events."""

    ONE = (-1.0, 2.0)
    PER_TYPE = {"a": (-1.0, 2.0), "b": (-0.5, 1.0)}

    @classmethod
    def setUpClass(cls):
        cls.events_1 = _events([10.0, 30.0, 40.0], ["a", "b", "a"])
        cls.events_2 = _events([5.0, 20.0, 20.0, 50.0], ["b", "a", "b", "a"])
        cls.data, cls.events = _two_recordings(cls.events_1, cls.events_2)

    def _check_per_type(self, erts, data, events):
        """Type by type, the traces are those of fixed_window_erts for
        the events of the type."""
        for eid, window in self.PER_TYPE.items():
            want = E.fixed_window_erts(data, events[_of_type(events, eid)], window, fs=FS)
            got = erts[erts.index.get_level_values("event_id") == eid]
            pd.testing.assert_frame_equal(got, want.sort_index())

    def test_a_window_per_type_for_one_recording(self):
        data = _ramp()
        erts = E.extract_erts(data, self.events_1, self.PER_TYPE, fs=FS)
        # the layout of a call with one window
        one_window = E.extract_erts(data, self.events_1, self.ONE, fs=FS)
        self.assertEqual(list(erts.index.names), ["onset", "event_id", "time", "offset"])
        self.assertEqual(list(erts.index.names), list(one_window.index.names))
        self.assertEqual([lv.dtype for lv in erts.index.levels], [lv.dtype for lv in one_window.index.levels])
        self.assertTrue(erts.columns.equals(one_window.columns))
        self._check_per_type(erts, data, self.events_1)
        # the window of each type: 31 samples for a, 16 for b
        sizes = erts.groupby(level=["onset", "event_id"]).size()
        self.assertEqual(
            {(onset.total_seconds(), eid): n for (onset, eid), n in sizes.items()},
            {(10.0, "a"): 31, (30.0, "b"): 16, (40.0, "a"): 31},
        )
        trace = erts.loc[(pd.to_timedelta(30.0, unit="s"), "b")]
        np.testing.assert_array_equal(trace.index.get_level_values("offset"), np.arange(-5, 11))
        np.testing.assert_array_equal(trace["y"].to_numpy(), 300.0 + np.arange(-5, 11))
        # with the same window for every type it is the call with one window
        same = E.extract_erts(data, self.events_1, {"a": self.ONE, "b": self.ONE}, fs=FS)
        pd.testing.assert_frame_equal(same, one_window.sort_index())
        # it is per_event_erts
        pd.testing.assert_frame_equal(erts, E.per_event_erts(data, self.events_1, self.PER_TYPE, fs=FS))

    def test_sorted_whatever_the_order_of_the_input(self):
        # recordings and events in the reverse order: the result is
        # sorted by its index, and is that of the sorted input
        names = ["subject", "session"]
        data = pd.concat({("s2", "1"): _ramp(first=1000.0), ("s1", "1"): _ramp()}, names=names)
        events = self.events.iloc[::-1]
        self.assertFalse(events.index.is_monotonic_increasing)
        for window in (self.ONE, self.PER_TYPE):
            with self.subTest(window=window):
                erts = E.extract_erts(data, events, window, fs=FS)
                self.assertTrue(erts.index.is_monotonic_increasing)
                pd.testing.assert_frame_equal(erts, E.extract_erts(self.data, self.events, window, fs=FS))

    def test_a_window_per_type_for_several_recordings(self):
        erts = E.extract_erts(self.data, self.events, self.PER_TYPE, fs=FS)
        one_window = E.extract_erts(self.data, self.events, self.ONE, fs=FS)
        self.assertEqual(
            list(erts.index.names), ["subject", "session", "onset", "event_id", "time", "offset"]
        )
        self.assertEqual(list(erts.index.names), list(one_window.index.names))
        self.assertTrue(erts.index.is_monotonic_increasing)
        self.assertTrue(one_window.index.is_monotonic_increasing)
        # each recording is as from a call on that recording alone
        for key, first, events in ((("s1", "1"), 0.0, self.events_1), (("s2", "1"), 1000.0, self.events_2)):
            alone = E.extract_erts(_ramp(first), events, self.PER_TYPE, fs=FS)
            pd.testing.assert_frame_equal(erts.loc[key], alone)
            self._check_per_type(erts.loc[key], _ramp(first), events)
        # two events of different types at one onset have a trace each
        at_20 = erts.loc[("s2", "1", pd.to_timedelta(20.0, unit="s"))]
        self.assertEqual(at_20.groupby(level="event_id").size().to_dict(), {"a": 31, "b": 16})
        # with a baseline per type
        baseline = {"a": (-1.0, 0.0), "b": (-0.5, 0.0)}
        scaled = E.extract_erts(self.data, self.events, self.PER_TYPE, method="baseline", baseline_window=baseline, fs=FS)
        self.assertTrue(scaled.index.equals(erts.index))
        trace = scaled.loc[("s2", "1", pd.to_timedelta(5.0, unit="s"), "b")]
        # the ramp less its mean over the six samples from -0.5 s to 0 s
        np.testing.assert_allclose(trace["y"].to_numpy(), np.arange(-5, 11) + 2.5)
        # a type without a window is skipped with a warning
        with self.assertLogs("behapy.events", level="WARNING") as logs:
            only_a = E.extract_erts(self.data, self.events, {"a": self.ONE}, fs=FS)
        self.assertTrue(all("Missing window for event b" in m for m in logs.output))
        self.assertEqual(list(only_a.index.get_level_values("event_id").unique()), ["a"])

    def test_one_baseline_window_with_a_window_per_type_and_the_other_way(self):
        baseline = {"a": (-1.0, 0.0), "b": (-0.5, 0.0)}
        for method in ("baseline", "z"):
            with self.subTest(method=method):
                # one baseline for every type, with a window per type
                erts = E.extract_erts(
                    self.data, self.events, self.PER_TYPE, method=method, baseline_window=(-0.5, 0.0), fs=FS
                )
                same = E.extract_erts(
                    self.data, self.events, self.PER_TYPE, method=method,
                    baseline_window={"a": (-0.5, 0.0), "b": (-0.5, 0.0)}, fs=FS,
                )
                pd.testing.assert_frame_equal(erts, same)
                # a baseline per type, with one window
                erts = E.extract_erts(
                    self.data, self.events, self.ONE, method=method, baseline_window=baseline, fs=FS
                )
                same = E.extract_erts(
                    self.data, self.events, {"a": self.ONE, "b": self.ONE}, method=method,
                    baseline_window=baseline, fs=FS,
                )
                pd.testing.assert_frame_equal(erts, same)
                # type by type, it is fixed_window_erts with the baseline of the type
                for key, first, events in ((("s1", "1"), 0.0, self.events_1), (("s2", "1"), 1000.0, self.events_2)):
                    for eid, window in baseline.items():
                        want = E.fixed_window_erts(
                            _ramp(first), events[_of_type(events, eid)], self.ONE, method=method,
                            baseline_window=window, fs=FS,
                        )
                        got = erts.loc[key]
                        got = got[got.index.get_level_values("event_id") == eid]
                        pd.testing.assert_frame_equal(got, want.sort_index())
        # a baseline per type needs one for every type with a window
        with self.assertRaisesRegex(RuntimeError, "Event b not found in baseline_window"):
            E.extract_erts(
                self.data, self.events, self.ONE, method="baseline", baseline_window={"a": (-1.0, 0.0)}, fs=FS
            )

    def test_the_data_are_not_changed(self):
        before = self.data.copy()
        E.extract_erts(self.data, self.events, self.PER_TYPE, fs=FS)
        pd.testing.assert_frame_equal(self.data, before)
        self.assertEqual(self.data.attrs, {})
        self.assertEqual(list(self.events.index.names), ["subject", "session", "onset", "event_id"])

    def test_a_series_is_a_frame_of_one_column(self):
        # as Derivative.dff gives the samples of one signal, and as
        # build_templates takes them
        self.assertEqual(list(self.data.columns), ["y"])
        series = self.data["y"]
        for window in (self.ONE, self.PER_TYPE):
            with self.subTest(window=window):
                erts = E.extract_erts(series, self.events, window, fs=FS)
                pd.testing.assert_frame_equal(
                    erts, E.extract_erts(self.data, self.events, window, fs=FS)
                )
        # one recording without recording levels, and the series is not changed
        one = _ramp()["y"]
        before = one.copy()
        pd.testing.assert_frame_equal(
            E.extract_erts(one, self.events_1, self.ONE, fs=FS),
            E.extract_erts(_ramp(), self.events_1, self.ONE, fs=FS),
        )
        pd.testing.assert_series_equal(one, before)

    def test_progress(self):
        calls = []

        def progress(done, total, recording):
            calls.append((done, total, recording))

        plain = E.extract_erts(self.data, self.events, self.ONE, fs=FS)
        # a call per recording, and no tqdm bar
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            erts = E.extract_erts(self.data, self.events, self.ONE, progress=progress, fs=FS)
        self.assertEqual(calls, [(1, 2, ("s1", "1")), (2, 2, ("s2", "1"))])
        self.assertEqual(stderr.getvalue(), "")
        pd.testing.assert_frame_equal(erts, plain)
        # without it, the bar
        with contextlib.redirect_stderr(stderr):
            E.extract_erts(self.data, self.events, self.ONE, fs=FS)
        self.assertIn("Extracting ERTs", stderr.getvalue())
        # one recording without recording levels
        calls.clear()
        E.extract_erts(_ramp(), self.events_1, self.ONE, progress=progress, fs=FS)
        self.assertEqual(calls, [(1, 1, ())])
        # an exception that it raises ends the call as it is
        class Stop(Exception):
            pass

        def stop(done, total, recording):
            raise Stop

        with self.assertRaises(Stop):
            E.extract_erts(self.data, self.events, self.PER_TYPE, progress=stop, fs=FS)
        with self.assertRaisesRegex(TypeError, "progress"):
            E.extract_erts(self.data, self.events, self.ONE, progress=True, fs=FS)

    def test_the_sampling_rate_is_an_argument_and_attrs_are_not_read(self):
        one = _ramp()
        typed = self.events_1
        untyped = typed.droplevel("event_id")
        calls = {
            "fixed_window_erts": lambda data, **kw: E.fixed_window_erts(data, untyped, self.ONE, **kw),
            "per_event_erts": lambda data, **kw: E.per_event_erts(data, typed, self.PER_TYPE, **kw),
            "extract_erts": lambda data, **kw: E.extract_erts(data, typed, self.ONE, **kw),
            "extract_erts, a window per type": (
                lambda data, **kw: E.extract_erts(data, typed, self.PER_TYPE, **kw)
            ),
        }
        for name, call in calls.items():
            with self.subTest(name=name):
                want = call(one, fs=FS)
                self.assertGreater(len(want), 0)
                # fs has no default, and is given by keyword
                with self.assertRaisesRegex(TypeError, "fs"):
                    call(one)
                # whatever attrs say: they are not read, and stay as they are
                other = one.copy()
                other.attrs = {"fs": 1000.0, "note": "kept"}
                with self.assertRaisesRegex(TypeError, "fs"):
                    call(other)
                pd.testing.assert_frame_equal(call(other, fs=FS), want)
                self.assertEqual(other.attrs, {"fs": 1000.0, "note": "kept"})
                # the result carries none
                self.assertEqual(want.attrs, {})
                # a rate that is no rate
                for fs in (0.0, -10.0, float("nan"), float("inf"), "10", None, True):
                    with self.assertRaisesRegex(ValueError, "fs must be the sampling rate"):
                        call(one, fs=fs)
        for function in (E.fixed_window_erts, E.per_event_erts, E.extract_erts):
            parameter = inspect.signature(function).parameters["fs"]
            self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertIs(parameter.default, inspect.Parameter.empty)
            self.assertEqual(list(inspect.signature(function).parameters)[-1], "fs")
        # another rate is another result: the offsets count samples, and
        # the window in seconds is that many samples at the rate given
        halved = one.iloc[::2]
        erts = E.fixed_window_erts(halved, untyped, self.ONE, fs=FS / 2)
        full = E.fixed_window_erts(one, untyped, self.ONE, fs=FS)
        self.assertEqual(list(full.index.get_level_values("offset").unique()), list(range(-10, 21)))
        self.assertEqual(list(erts.index.get_level_values("offset").unique()), list(range(-5, 11)))

    def test_a_recording_that_fails_raises(self):
        # The times of the second recording do not increase, so its
        # events cannot be matched to samples. The call logged "Error
        # occurred while processing group" and returned the other
        # recording; now it raises, names the recording and keeps the
        # original error as the cause.
        second = _ramp(first=1000.0)
        second = second.iloc[np.r_[300:600, 0:300]]
        data = pd.concat({("s1", "1"): _ramp(), ("s2", "1"): second}, names=["subject", "session"])
        for window in (self.ONE, self.PER_TYPE):
            with self.subTest(window=window):
                with self.assertRaises(RuntimeError) as raised:
                    E.extract_erts(data, self.events, window, fs=FS)
                message = str(raised.exception)
                self.assertIn("extract_erts failed for the recording subject='s2', session='1'", message)
                cause = raised.exception.__cause__
                self.assertIsInstance(cause, ValueError)
                self.assertIn("monotonic", str(cause))
                self.assertIn(f"{type(cause).__name__}: {cause}", message)
        # the recording alone raises its own error
        with self.assertRaisesRegex(ValueError, "monotonic"):
            E.extract_erts(second, self.events_2, self.ONE, fs=FS)
        # the first recording alone is fine
        E.extract_erts(_ramp(), self.events_1, self.ONE, fs=FS)

    def test_a_recording_without_events_gives_no_rows(self):
        # the events of the first recording only
        events = self.events[self.events.index.get_level_values("subject") == "s1"]
        first = self.data[self.data.index.get_level_values("subject") == "s1"]
        for window in (self.ONE, self.PER_TYPE):
            with self.subTest(window=window):
                with self.assertNoLogs("behapy.events", level="WARNING"):
                    erts = E.extract_erts(self.data, events, window, fs=FS)
                self.assertEqual(list(erts.index.get_level_values("subject").unique()), ["s1"])
                pd.testing.assert_frame_equal(erts, E.extract_erts(first, events, window, fs=FS))
        # no events at all: a frame without rows, with the columns of
        # the data and the index levels of a result with rows
        full = E.extract_erts(self.data, self.events, self.ONE, fs=FS)
        for window in (self.ONE, self.PER_TYPE):
            none = E.extract_erts(self.data, self.events.iloc[:0], window, fs=FS)
            self.assertEqual(len(none), 0)
            self.assertTrue(none.columns.equals(self.data.columns))
            self.assertEqual(list(none.index.names), list(full.index.names))
        # no data at all
        no_data = self.data.iloc[:0]
        none = E.extract_erts(no_data, self.events, self.ONE, fs=FS)
        self.assertEqual(len(none), 0)
        self.assertEqual(list(none.index.names), list(full.index.names))
        one = E.extract_erts(_ramp().iloc[:0], self.events_1, self.ONE, fs=FS)
        self.assertEqual(len(one), 0)
        self.assertEqual(list(one.index.names), ["onset", "event_id", "time", "offset"])

    def test_arguments(self):
        with self.assertRaisesRegex(ValueError, "'time'"):
            E.extract_erts(self.data.rename_axis(index={"time": "t"}), self.events, self.ONE, fs=FS)
        with self.assertRaisesRegex(ValueError, "same grouping columns"):
            E.extract_erts(self.data, self.events_1, self.ONE, fs=FS)
        with self.assertRaisesRegex(ValueError, "same grouping columns"):
            E.extract_erts(_ramp(), self.events, self.ONE, fs=FS)
        # a method needs a baseline window, whatever the events
        for events in (self.events, self.events.iloc[:0]):
            with self.assertRaisesRegex(ValueError, "baseline_window must also be set"):
                E.extract_erts(self.data, events, self.ONE, method="z", fs=FS)


if __name__ == "__main__":
    unittest.main()


class TestCombineEvents(unittest.TestCase):
    """combine_events: a new event type made of the events of several."""

    @classmethod
    def setUpClass(cls):
        cls.events_1 = _events([10.0, 30.0, 40.0, 45.0], ["pel", "suc", "mag", "pel"])
        cls.events_2 = _events([5.0, 20.0, 20.0], ["suc", "mag", "pel"])
        cls.events = _two_recordings(cls.events_1, cls.events_2)[1]

    def test_the_new_type_is_any_of_the_types(self):
        combined = E.combine_events(self.events, ["pel", "suc"], "rew")
        self.assertEqual(combined.index.names, self.events.index.names)
        self.assertTrue(combined.index.is_monotonic_increasing)
        self.assertEqual(list(combined.columns), list(self.events.columns))
        # the events as they were, and a rew at each pel and suc
        rew = combined[_of_type(combined, "rew")]
        pd.testing.assert_frame_equal(combined[~_of_type(combined, "rew")], self.events.sort_index())
        of_types = self.events[_of_type(self.events, "pel", "suc")]
        self.assertEqual(
            sorted(rew.index.droplevel("event_id")), sorted(of_types.index.droplevel("event_id"))
        )
        np.testing.assert_array_equal(rew["duration"].to_numpy(), 0.1)
        # one type, by its name; a type without events adds none
        one = E.combine_events(self.events, "suc", "reward")
        self.assertEqual(int(_of_type(one, "reward").sum()), 2)
        none = E.combine_events(self.events, ["pel", "nothing"], "rew")
        self.assertEqual(int(_of_type(none, "rew").sum()), 3)
        # into a type that the events hold
        more = E.combine_events(self.events, ["suc"], "mag")
        self.assertEqual(int(_of_type(more, "mag").sum()), 4)

    def test_without_keeping_the_types_it_renames_them(self):
        combined = E.combine_events(self.events, ["pel", "suc"], "rew", keep=False)
        ids = set(combined.index.get_level_values("event_id"))
        self.assertEqual(ids, {"mag", "rew"})
        self.assertEqual(len(combined), len(self.events))
        # one of the types may be the name then
        renamed = E.combine_events(self.events, ["pel", "suc"], "pel", keep=False)
        self.assertEqual(int(_of_type(renamed, "pel").sum()), 5)

    def test_one_recording(self):
        combined = E.combine_events(self.events_1, ["pel", "suc"], "rew")
        self.assertEqual(combined.index.names, ["onset", "event_id"])
        self.assertEqual(int(_of_type(combined, "rew").sum()), 3)

    def test_what_it_refuses(self):
        with self.assertRaisesRegex(ValueError, "would be repeated"):
            E.combine_events(self.events, ["pel", "suc"], "pel")
        with self.assertRaisesRegex(ValueError, "at least one"):
            E.combine_events(self.events, [], "rew")
        with self.assertRaisesRegex(ValueError, "event_id"):
            E.combine_events(self.events.reset_index("event_id"), ["pel"], "rew")


class TestMeanErts(unittest.TestCase):
    """mean_erts: the traces averaged within units, then across them, in
    each group."""

    @classmethod
    def setUpClass(cls):
        names = ["subject", "session"]
        # four recordings with different values and numbers of events
        recordings = {
            ("s1", "1"): (0.0, [10.0, 20.0, 30.0], ["a", "a", "b"]),
            ("s2", "1"): (1000.0, [15.0], ["a"]),
            ("s1", "2"): (2000.0, [5.0, 25.0], ["a", "b"]),
            ("s2", "2"): (3500.0, [12.0, 22.0, 32.0, 42.0], ["a", "a", "a", "b"]),
        }
        data = pd.concat({key: _ramp(first=first) for key, (first, _, _) in recordings.items()}, names=names)
        events = pd.concat(
            {key: _events(onsets, ids) for key, (_, onsets, ids) in recordings.items()}, names=names
        )
        cls.erts = E.extract_erts(data, events, (-0.5, 0.5), fs=FS)

    def _by_hand(self, erts, unit, by):
        """The summary from the rows, with loops."""
        values = erts["y"]
        index = values.index
        cells = {}
        for row, value in zip(index, values.to_numpy()):
            levels = dict(zip(index.names, row))
            key = (*(levels[n] for n in by), levels["event_id"], levels["offset"])
            who = tuple(levels[n] for n in unit) if unit is not None else len(cells.get(key, {}))
            cells.setdefault(key, {}).setdefault(who, []).append(value)
        rows = {}
        for key, units in sorted(cells.items()):
            means = np.array([np.nanmean(v) if np.isfinite(v).any() else np.nan for v in units.values()])
            means = means[np.isfinite(means)]
            sd = means.std(ddof=1) if len(means) > 1 else np.nan
            rows[key] = (means.mean() if len(means) else np.nan, sd, sd / np.sqrt(len(means)), len(means))
        return rows

    def _check(self, summary, rows, by):
        self.assertEqual(list(summary.index.names), [*by, "event_id", "offset"])
        self.assertEqual(list(summary.columns), ["mean", "sd", "sem", "n"])
        self.assertEqual(sorted(summary.index), sorted(rows))
        for key, (mean, sd, sem, n) in rows.items():
            got = summary.loc[key]
            self.assertEqual(got["n"], n, key)
            for name, value in (("mean", mean), ("sd", sd), ("sem", sem)):
                if np.isnan(value):
                    self.assertTrue(np.isnan(got[name]), (key, name))
                else:
                    self.assertAlmostEqual(got[name], value, delta=1e-9 * max(1.0, abs(value)), msg=(key, name))

    def test_subject_means_by_session(self):
        summary = E.mean_erts(self.erts, unit="subject", by="session")
        self._check(summary, self._by_hand(self.erts, ["subject"], ["session"]), ["session"])
        # session 1, type a, offset 0: the mean of s1's two events and
        # s2's one, each subject counted once
        s1 = np.mean([100.0, 200.0])
        s2 = 1000.0 + 150.0
        row = summary.loc[("1", "a", 0)]
        self.assertEqual(row["n"], 2)
        self.assertAlmostEqual(row["mean"], (s1 + s2) / 2)
        self.assertAlmostEqual(row["sd"], np.std([s1, s2], ddof=1))

    def test_other_units_and_groups(self):
        for unit, by in (
            (None, []),
            (None, ["session"]),
            (["subject"], []),
            (["subject", "session"], []),
            (["session"], ["subject"]),
        ):
            with self.subTest(unit=unit, by=by):
                summary = E.mean_erts(self.erts, unit=unit, by=by)
                self._check(summary, self._by_hand(self.erts, unit, by), by)
        # each event a unit: the mean over the events and its error
        values = self.erts["y"]
        grouped = values.groupby(level=["event_id", "offset"])
        summary = E.mean_erts(values, unit=None)
        np.testing.assert_allclose(summary["mean"], grouped.mean(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(summary["sem"], grouped.sem(), rtol=0, atol=1e-12)
        np.testing.assert_array_equal(summary["n"], grouped.count())

    def test_a_unit_without_a_value_is_not_counted(self):
        erts = self.erts.copy()
        levels = erts.index
        gone = (
            (levels.get_level_values("subject") == "s2")
            & (levels.get_level_values("session") == "1")
            & (levels.get_level_values("offset") == 0)
        )
        erts.loc[gone, "y"] = np.nan
        summary = E.mean_erts(erts, unit="subject", by="session")
        self._check(summary, self._by_hand(erts, ["subject"], ["session"]), ["session"])
        row = summary.loc[("1", "a", 0)]
        self.assertEqual(row["n"], 1)
        self.assertAlmostEqual(row["mean"], 150.0)
        self.assertTrue(np.isnan(row["sd"]) and np.isnan(row["sem"]))

    def test_what_it_refuses(self):
        two = self.erts.assign(z=1.0)
        with self.assertRaisesRegex(ValueError, "one column"):
            E.mean_erts(two)
        with self.assertRaisesRegex(ValueError, "recording levels"):
            E.mean_erts(self.erts, unit="animal")
        with self.assertRaisesRegex(ValueError, "recording levels"):
            E.mean_erts(self.erts, by="event_id")
        with self.assertRaisesRegex(ValueError, "both"):
            E.mean_erts(self.erts, unit="subject", by=["subject"])
        with self.assertRaisesRegex(ValueError, "offset"):
            E.mean_erts(self.erts.droplevel("offset"))


def _cs_sessions():
    """Events of two recordings: a CS of 20 s with a trial number, and
    presses, pellets and magazine entries."""
    rows = []
    for subject in ("s1", "s2"):
        for t, e, d, trial in [
            (10, "CS", 20, 1), (12, "lp", 0, np.nan), (13, "pel", 0, np.nan),
            (14, "mag", 0, np.nan), (40, "lp", 0, np.nan), (50, "CS", 20, 2),
            (55, "lp", 0, np.nan), (80, "mag", 0, np.nan),
        ]:
            rows.append((subject, *REC[1:], pd.to_timedelta(t, "s"), e, d, trial))
    frame = pd.DataFrame(rows, columns=[*LEVELS, "onset", "event_id", "duration", "trial"])
    return frame.set_index([*LEVELS, "onset", "event_id"]).sort_index()


def _found(events, subject="s1"):
    """(onset in s, type) of the events of one recording."""
    one = events.xs(subject, level="subject").reset_index()
    return list(zip(one["onset"].dt.total_seconds(), one["event_id"]))


class TestKeepEvents(unittest.TestCase):
    def setUp(self):
        self.events = _cs_sessions()

    def test_a_column_of_the_events_file_splits_a_type(self):
        events = E.keep_events(self.events, "CS", "trial <= 1", name="CS_early", others="CS_late")
        self.assertEqual(
            _found(events),
            [(10, "CS_early"), (12, "lp"), (13, "pel"), (14, "mag"), (40, "lp"),
             (50, "CS_late"), (55, "lp"), (80, "mag")],
        )
        # without others, those that do not meet it are left out
        events = E.keep_events(self.events, "CS", "trial <= 1")
        self.assertEqual([e for e in _found(events) if e[1] == "CS"], [(10, "CS")])
        # with keep, the types stay and the events found are added
        events = E.keep_events(self.events, "CS", "trial == 2", name="CS2", keep=True)
        self.assertEqual(
            [e for e in _found(events) if e[1].startswith("CS")],
            [(10, "CS"), (50, "CS"), (50, "CS2")],
        )

    def test_the_names_it_reads(self):
        values = E.event_values(self.events, "lp")
        self.assertEqual(list(values["number"]), [1, 2, 3, 1, 2, 3])
        self.assertEqual(list(values["count"]), [3] * 6)
        self.assertEqual(list(values["onset"]), [12.0, 40.0, 55.0] * 2)
        events = E.keep_events(
            self.events, "lp", 'subject in ("s2",) and number >= 2 and onset < 50'
        )
        self.assertEqual([e for e in _found(events, "s2") if e[1] == "lp"], [(40, "lp")])
        self.assertEqual([e for e in _found(events) if e[1] == "lp"], [])
        # ~, |, & and not
        same = E.keep_events(self.events, "lp", '~(subject == "s1") & (number >= 2) & (onset < 50)')
        pd.testing.assert_frame_equal(same, events)

    def test_the_delays_and_during(self):
        events = E.keep_events(self.events, "lp", 'after("pel") <= 3', name="lp_pel", others="lp_other")
        self.assertEqual(
            [e for e in _found(events) if e[1].startswith("lp")],
            [(12, "lp_pel"), (40, "lp_other"), (55, "lp_other")],
        )
        # NaN, where none follows, meets no comparison, and not turns it
        events = E.keep_events(self.events, "lp", 'not before("mag") < 30')
        self.assertEqual([e for e in _found(events) if e[1] == "lp"], [(12, "lp"), (55, "lp")])
        # an event of a type named does not find itself
        events = E.keep_events(self.events, "lp", 'after("lp", "pel") < 20')
        self.assertEqual([e for e in _found(events) if e[1] == "lp"], [(12, "lp"), (40, "lp")])
        events = E.keep_events(self.events, "lp", 'during("CS")', name="lp_cs", others="lp_iti")
        self.assertEqual(
            [e for e in _found(events) if e[1].startswith("lp")],
            [(12, "lp_cs"), (40, "lp_iti"), (55, "lp_cs")],
        )
        # the end of an event is not in it
        events = E.keep_events(self.events, "mag", 'during("CS")')
        self.assertEqual([e for e in _found(events) if e[1] == "mag"], [(14, "mag")])

    def test_one_recording_and_no_event_of_the_types(self):
        one = _events([1, 2, 5], ["a", "b", "a"])
        kept = E.keep_events(one, "a", 'after("b") < 2')
        self.assertEqual(list(kept.index.get_level_values("event_id")), ["a", "b"])
        pd.testing.assert_frame_equal(E.keep_events(one, "c", "onset > 1"), one)

    def test_what_it_refuses(self):
        for where in ("onset +", "colour > 1", "onset + 1", '__import__("os")', "onset.real > 1",
                      'after(1) < 2', "", 'lp < 2', "trial in 3", "subject > 1"):
            with self.subTest(where=where), self.assertRaises(ValueError):
                E.keep_events(self.events, "lp", where)
        with self.assertRaises(ValueError):
            E.keep_events(self.events, [], "onset > 1")
        with self.assertRaisesRegex(ValueError, "give name"):
            E.keep_events(self.events, "lp", "onset > 1", keep=True)
        with self.assertRaisesRegex(ValueError, "repeated"):
            E.keep_events(self.events, "lp", "onset > 1", name="lp", keep=True)
        self.assertEqual(E.condition_names('after("pel") < 2 and trial > 1'), (("trial",), ("pel",)))
        E.check_condition("onset > 1")
        with self.assertRaises(ValueError):
            E.check_condition("open('x')")


class TestEventEnds(unittest.TestCase):
    def test_the_end_of_each_event(self):
        events = _cs_sessions()
        ends = E.event_ends(events, "CS", "CS_off")
        found = [e for e in _found(ends) if e[1].startswith("CS")]
        self.assertEqual(found, [(10, "CS"), (30, "CS_off"), (50, "CS"), (70, "CS_off")])
        off = ends.xs("CS_off", level="event_id")
        self.assertEqual(list(off["duration"]), [0.0] * 4)
        self.assertEqual(list(off["trial"]), [1.0, 2.0] * 2)
        replaced = E.event_ends(events, "CS", "CS", keep=False)
        self.assertEqual([e for e in _found(replaced) if e[1] == "CS"], [(30, "CS"), (70, "CS")])
        # one recording; a duration NaN has no end
        one = _events([1, 2], ["a", "a"], duration=[np.nan, 1.5])
        with self.assertLogs("behapy.events", "WARNING"):
            ends = E.event_ends(one, "a", "a_end")
        self.assertEqual(list(ends.index.get_level_values("onset").total_seconds()), [1.0, 2.0, 3.5])
        with self.assertRaises(ValueError):
            E.event_ends(events, "CS", "CS")
        with self.assertRaises(ValueError):
            E.event_ends(events.drop(columns="duration"), "CS", "end")


class TestLeaveOut(unittest.TestCase):
    def test_events_picked_by_hand(self):
        events = _cs_sessions()
        s1 = ("s1", *REC[1:])
        out = E.leave_out_events(events, [(s1, "lp", [12.0, 40.0], "stuck"), (s1, "mag", 14.0)])
        self.assertEqual([e for e in _found(out) if e[1] in ("lp", "mag")], [(55, "lp"), (80, "mag")])
        self.assertEqual(len(out.xs("s2", level="subject")), 8)
        # within a microsecond, as an onset read back from a float
        out = E.leave_out_events(events, [(s1, "lp", [12.0000004])])
        self.assertEqual(len(out), len(events) - 1)
        with self.assertRaisesRegex(ValueError, "1 picked events are not in the events"):
            E.leave_out_events(events, [(s1, "lp", [12.5])])
        with self.assertLogs("behapy.events", "WARNING"):
            out = E.leave_out_events(events, [(s1, "lp", [12.5, 12.0])], missing="warn")
        self.assertEqual(len(out), len(events) - 1)
        pd.testing.assert_frame_equal(
            E.leave_out_events(events, [(s1, "x", [1.0])], missing="ignore"), events
        )
        with self.assertRaises(ValueError):
            E.leave_out_events(events, [(("s1",), "lp", [12.0])])
        with self.assertRaises(ValueError):
            E.leave_out_events(events, [("lp", 12.0)])
        # one recording without names
        one = _events([1, 2], ["a", "b"])
        self.assertEqual(len(E.leave_out_events(one, [((), "a", 1.0)])), 1)

    def test_stretches_of_events_and_of_data(self):
        events = _cs_sessions()
        s2 = ("s2", *REC[1:])
        out = E.leave_out_stretches(events, [(s2, 0, 45, "asleep")])
        self.assertEqual(_found(out, "s2"), [(50, "CS"), (55, "lp"), (80, "mag")])
        self.assertEqual(len(out.xs("s1", level="subject")), 8)
        out = E.leave_out_stretches(events, keep=(11, 60))
        self.assertEqual(_found(out), [(12, "lp"), (13, "pel"), (14, "mag"), (40, "lp"), (50, "CS"), (55, "lp")])
        out = E.leave_out_stretches(events, [(None, 12, 14)])
        self.assertEqual(len(out), len(events) - 4)
        index = pd.MultiIndex.from_tuples(
            [(*key, pd.to_timedelta(t, "s")) for key in (("s1", *REC[1:]), s2) for t in range(0, 100, 10)],
            names=[*LEVELS, "time"],
        )
        data = pd.Series(np.arange(20.0), index=index, name="dff")
        cut = E.leave_out_stretches(data, [(s2, 20, 50)], keep=(None, 85))
        self.assertEqual(
            np.flatnonzero(np.isnan(cut.to_numpy())).tolist(), [9, 12, 13, 14, 19]
        )
        frame = E.leave_out_stretches(data.to_frame(), [(s2, 20, 50)])
        self.assertEqual(int(frame["dff"].isna().sum()), 3)
        self.assertIs(E.leave_out_stretches(data, []), data)
        with self.assertRaises(ValueError):
            E.leave_out_stretches(data, [(s2, 20)])
        with self.assertRaises(ValueError):
            E.leave_out_stretches(data.reset_index("time", drop=True), [(s2, 20, 30)])


class TestFindEventsWithColumns(unittest.TestCase):
    def test_a_column_that_is_nan_for_some_types_loses_no_match(self):
        # an events file whose trial column is set for the CS only
        events = _events([1, 2, 3, 6, 7], ["CS", "pel", "mag", "pel", "mag"])
        events["trial"] = [1.0, np.nan, np.nan, np.nan, np.nan]
        found = E.find_events(events, "mag", "pel", concatenate_as="REWmag")
        self.assertEqual(
            list(found.xs("REWmag", level="event_id").index.total_seconds()), [3.0, 7.0]
        )
        without = E.find_events(events[["duration"]], "mag", "pel", concatenate_as="REWmag")
        pd.testing.assert_index_equal(found.index, without.index)


class TestConditionTable(unittest.TestCase):
    def test_what_a_condition_reads(self):
        events = _cs_sessions()
        table = E.condition_table(events, "pel", 'after("mag") <= 2 and onset > 5')
        pel = events.xs("pel", level="event_id", drop_level=False)
        self.assertEqual(len(table), len(pel))
        self.assertEqual(list(table.columns), ["onset", 'after("mag")', "meets"])
        kept = E.keep_events(events, "pel", 'after("mag") <= 2 and onset > 5', name="fast")
        self.assertEqual(int(table["meets"].sum()), (kept.index.get_level_values("event_id") == "fast").sum())
        self.assertTrue((table["onset"] > 0).all())
        with self.assertRaisesRegex(ValueError, "speed"):
            E.condition_table(events, "pel", "speed > 1")
