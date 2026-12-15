"""build_templates, fit_event_scales, two_level_fit and event_weights of
behapy.templates.

The solvers under them are tested in test_template_solvers.py and
test_pooling.py, and the whole path against the reference implementation in
test_port_templates.py. These tests cover what the functions of the
package add: the events frame with ``event_id`` in the index, ``fs`` and
``pooling`` by name, ``Group`` and ``Shrink`` with their grouping levels
and penalties, the arguments they pass on, the result ``TemplateFit``
and the table of fit_event_scales. One test runs the steps of
examples/analyse.py on a stored derivative.
"""
import ast
import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("KMP_AFFINITY", "disabled")

from behapy import templates  # noqa: E402
from behapy.templates import (  # noqa: E402
    Group,
    Shrink,
    TemplateFit,
    TwoLevelFit,
    build_templates,
    event_weights,
    fit_event_scales,
    two_level_fit,
)
from behapy.templates import pooling as PL  # noqa: E402
from behapy.templates import solvers as TS  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "analyse.py"

FS = 10.0
LEVELS = ("subject", "session", "task", "run", "label")
EVENT_LEVELS = [*LEVELS, "onset", "event_id"]
RECORDINGS = [
    ("s1", "ses1", "task", "1", "L"),
    ("s1", "ses2", "task", "1", "L"),
    ("s2", "ses1", "task", "1", "L"),
    ("s2", "ses1", "task", "1", "R"),
]
WINDOW = (-1.0, 3.0)
OFFSETS = np.arange(-10, 30)
TP = {"a": 0.5, "b": 1.0}
POOLING_ERROR = "must be 'all', 'recording', a Group or a Shrink"


def _kernel(offsets, eid, gain=1.0):
    t = np.asarray(offsets) / FS
    x = np.clip(t, 0, None) / TP[eid]
    return gain * np.where(t >= 0, x ** 3 * np.exp(3 * (1 - x)), 0.0)


def _synthetic(duration=600.0, gains=None, baselines=None, amp_sd=0.0, seed=0):
    """Noiseless recordings of two event types with known responses.

    The response of an event is its amplitude times the kernel of its
    type times the gain of its subject, on a constant per recording.
    Returns data (without ``attrs``), an events frame (``event_id`` in
    the index) and a Series of the amplitudes with the index of the
    events.
    """
    rng = np.random.default_rng(seed)
    gains = gains or {"s1": 1.0, "s2": 1.0}
    n = int(duration * FS)
    datas, evs, amps = {}, {}, []
    for r, rec in enumerate(RECORDINGS):
        onsets = np.sort(rng.uniform(2, duration - 5, 200))
        ids = np.where(rng.random(onsets.size) < 0.7, "a", "b")
        # at most one event of a type per sample: two would share one
        # regressor, and only the sum of their scales is determined
        first = ~pd.DataFrame({"sample": np.rint(onsets * FS), "id": ids}).duplicated().to_numpy()
        onsets, ids = onsets[first], ids[first]
        amp = np.exp(rng.normal(0, amp_sd, onsets.size))
        y = np.full(n, 0.0 if baselines is None else baselines[r])
        for on, eid, a in zip(onsets, ids, amp):
            idx = int(round(on * FS)) + OFFSETS
            m = (idx >= 0) & (idx < n)
            y[idx[m]] += a * _kernel(OFFSETS[m], eid, gains[rec[0]])
        t = pd.to_timedelta(np.arange(n) / FS, unit="s")
        datas[rec] = pd.DataFrame({"dff": y}, index=pd.Index(t, name="time"))
        evs[rec] = pd.DataFrame(
            {"duration": 0.1},
            index=pd.MultiIndex.from_arrays(
                [pd.to_timedelta(onsets, unit="s"), ids], names=["onset", "event_id"]
            ),
        )
        amps.append(amp)
    data = pd.concat(datas, names=LEVELS)
    events = pd.concat(evs, names=LEVELS)
    return data, events, pd.Series(np.concatenate(amps), index=events.index)


def _noisy(data, sd=0.5, seed=1):
    """``data`` with white noise of standard deviation ``sd`` added."""
    rng = np.random.default_rng(seed)
    return data + rng.normal(0, sd, size=data.shape)


def _renamed(data, events, names):
    """``data`` and ``events`` with recording levels renamed."""
    return data.rename_axis(index=names), events.rename_axis(index=names)


def _solver_form(data, events):
    """``data`` and ``events`` as the solver modules take them.

    The data carry ``attrs["fs"]`` and the events have ``event_id`` as
    a column.
    """
    data = data.copy(deep=False)
    data.attrs = {"fs": FS}
    return data, events.reset_index("event_id")


def _own_names(series):
    """Templates of the solvers under the names of the package."""
    return series.rename_axis(index={"event": "event_id"}).rename("template")


def _recording(index):
    """The recording of each row of an index of data or of events."""
    return index.droplevel([name for name in index.names if name not in LEVELS])


def _with_nan(data, mask):
    """``data`` with NaN in the rows where ``mask`` is True."""
    out = data.copy()
    out.loc[mask, "dff"] = np.nan
    return out


def _all(data, events, **kwargs):
    return build_templates(data, events, WINDOW, fs=FS, pooling="all", **kwargs)


def _rec(data, events, **kwargs):
    return build_templates(data, events, WINDOW, fs=FS, pooling="recording", **kwargs)


def _group(data, events, levels=None, **kwargs):
    return build_templates(data, events, WINDOW, fs=FS, pooling=Group(levels), **kwargs)


class BuildTemplatesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.events, _ = _synthetic(gains={"s1": 1.0, "s2": 2.0})

    def test_fs_and_pooling_have_no_default(self):
        with self.assertRaisesRegex(TypeError, "pooling"):
            build_templates(self.data, self.events, WINDOW, fs=FS)
        with self.assertRaisesRegex(TypeError, "fs"):
            build_templates(self.data, self.events, WINDOW, pooling="all")
        # both are given by name
        with self.assertRaises(TypeError):
            build_templates(self.data, self.events, WINDOW, "all", fs=FS)
        with self.assertRaises(TypeError):
            build_templates(self.data, self.events, WINDOW, FS, "all")

    def test_unknown_pooling_raises(self):
        self.assertEqual(templates.POOLING, ("all", "group", "recording", "shrink"))
        for pooling in ("Shrink", "subject", None, ("subject",), ["all"], Group, 3):
            with self.assertRaisesRegex(ValueError, POOLING_ERROR):
                build_templates(self.data, self.events, WINDOW, fs=FS, pooling=pooling)

    def test_fs_is_the_argument_and_attrs_are_not_read(self):
        every = _all(self.data, self.events)
        self.assertEqual(self.data.attrs, {})
        # whatever attrs say, and they are left as they were
        other = self.data.copy()
        other.attrs = {"fs": 1000.0, "note": "kept"}
        pd.testing.assert_series_equal(_all(other, self.events).templates, every.templates, check_exact=True)
        self.assertEqual(other.attrs, {"fs": 1000.0, "note": "kept"})
        # a whole number, and a numpy number
        for fs in (10, np.float64(10.0), np.int64(10)):
            got = build_templates(self.data, self.events, WINDOW, fs=fs, pooling="all")
            pd.testing.assert_series_equal(got.templates, every.templates, check_exact=True)
            self.assertEqual(got.fs, 10.0)
            self.assertIsInstance(got.fs, float)
        for fs in (0, -10.0, np.nan, np.inf, "10", True, None):
            with self.assertRaisesRegex(ValueError, "fs must be the sampling rate"):
                build_templates(self.data, self.events, WINDOW, fs=fs, pooling="all")
        # another rate is another grid of samples: half the rate puts
        # two samples on one place of the grid
        with self.assertRaisesRegex(ValueError, "not increasing on the sampling grid"):
            build_templates(self.data, self.events, WINDOW, fs=5.0, pooling="all")

    def test_events_are_an_events_frame(self):
        column = self.events.reset_index("event_id")
        with self.assertRaisesRegex(ValueError, "event_id as an index level"):
            _all(self.data, column)
        with self.assertRaisesRegex(ValueError, "must have the levels"):
            _all(self.data, self.events.droplevel("event_id"))
        with self.assertRaisesRegex(ValueError, "must have the levels"):
            _all(self.data, self.events.rename_axis(index={"onset": "time"}))
        # the events are not changed
        before = self.events.copy()
        _all(self.data, self.events)
        pd.testing.assert_frame_equal(self.events, before)
        self.assertEqual(list(self.events.index.names), EVENT_LEVELS)

    def test_each_pooling_is_solve_templates_with_its_grouping(self):
        stats = TS.template_statistics(*_solver_form(self.data, self.events), WINDOW)
        for pooling, by in (("all", None), (Group(("subject",)), ("subject",)), ("recording", "recording")):
            got = build_templates(self.data, self.events, WINDOW, fs=FS, pooling=pooling)
            want = TS.solve_templates(stats, by=by, min_events=10, intercept=True)
            self.assertIsInstance(got, TemplateFit)
            pd.testing.assert_series_equal(got.templates, _own_names(want.templates), check_exact=True)
            pd.testing.assert_series_equal(got.intercepts, want.intercepts, check_exact=True)
            self.assertEqual(got.rss, want.rss)
            self.assertEqual(got.n_obs, want.n_obs)

    def test_result(self):
        fit = _group(self.data, self.events, ("subject",))
        self.assertEqual(fit.templates.name, "template")
        self.assertEqual(fit.templates.attrs, {})
        self.assertEqual(fit.window, WINDOW)
        self.assertEqual(fit.fs, FS)
        self.assertEqual(fit.pooling, Group(levels=("subject",)))
        self.assertEqual(fit.event_types, ["a", "b"])
        self.assertIsNone(fit.penalties)
        self.assertIsNone(fit.cv_error)
        # the constants of the recordings: the data have none
        self.assertEqual(fit.intercepts.name, "intercept")
        self.assertEqual(list(fit.intercepts.index.names), list(LEVELS))
        self.assertEqual(list(fit.intercepts.index), RECORDINGS)
        np.testing.assert_allclose(fit.intercepts.to_numpy(), 0.0, atol=1e-8)
        # every event has a sample, so the events placed are the events
        counts = self.events.groupby(level=[*LEVELS, "event_id"]).size().unstack("event_id")
        self.assertEqual(fit.n_events.columns.name, "event_id")
        self.assertEqual(list(fit.n_events.columns), ["a", "b"])
        self.assertEqual(list(fit.n_events.index), RECORDINGS)
        np.testing.assert_array_equal(fit.n_events.to_numpy(), counts.loc[RECORDINGS, ["a", "b"]].to_numpy())
        self.assertEqual(fit.n_unmatched.name, "n_unmatched")
        self.assertEqual(list(fit.n_unmatched), [0, 0, 0, 0])
        # one residual sum of squares and one number of samples per group
        self.assertEqual(sorted(fit.rss), [("s1",), ("s2",)])
        self.assertEqual(fit.n_obs, {("s1",): 12000, ("s2",): 12000})
        self.assertTrue(all(value < 1e-10 for value in fit.rss.values()))
        self.assertEqual(list(_all(self.data, self.events).rss), [()])
        self.assertEqual(sorted(_rec(self.data, self.events).rss), RECORDINGS)
        # the pooling as it was used
        self.assertEqual(_all(self.data, self.events).pooling, "all")
        self.assertEqual(_rec(self.data, self.events).pooling, "recording")
        self.assertEqual(_group(self.data, self.events).pooling, Group(levels=("subject", "label")))
        self.assertEqual(_group(self.data, self.events, "subject").pooling, Group(levels=("subject",)))
        self.assertEqual(_group(self.data, self.events, ()).pooling, Group(levels=()))

    def test_events_without_a_sample_are_counted(self):
        key = RECORDINGS[1]
        late = pd.DataFrame(
            {"duration": 0.1},
            index=pd.MultiIndex.from_tuples(
                [key + (pd.to_timedelta(900.0, unit="s"), "a"), key + (pd.to_timedelta(950.0, unit="s"), "b")],
                names=EVENT_LEVELS,
            ),
        )
        events = pd.concat([self.events, late]).sort_index()
        with self.assertLogs("behapy.templates.solvers", level="WARNING") as logs:
            fit = _rec(self.data, events)
        self.assertTrue(any("2 events have no data sample" in m for m in logs.output))
        self.assertEqual(fit.n_unmatched.to_dict(), {rec: 2 if rec == key else 0 for rec in RECORDINGS})
        base = _rec(self.data, self.events)
        pd.testing.assert_frame_equal(fit.n_events, base.n_events)
        pd.testing.assert_series_equal(fit.templates, base.templates, check_exact=True)

    def test_index_and_values_of_each_pooling(self):
        # subject s2 responds twice as strongly as s1
        every = _all(self.data, self.events).templates
        self.assertEqual(list(every.index.names), ["event_id", "offset"])
        self.assertEqual(every.name, "template")
        np.testing.assert_allclose(every.loc["a"].index.to_numpy(), OFFSETS / FS)
        self.assertTrue(every.index.is_monotonic_increasing)
        group = _group(self.data, self.events, ("subject",)).templates
        self.assertEqual(list(group.index.names), ["subject", "event_id", "offset"])
        rec = _rec(self.data, self.events).templates
        self.assertEqual(list(rec.index.names), [*LEVELS, "event_id", "offset"])
        for eid in ("a", "b"):
            for subject, gain in (("s1", 1.0), ("s2", 2.0)):
                np.testing.assert_allclose(group.loc[(subject, eid)].to_numpy(), _kernel(OFFSETS, eid, gain), atol=1e-8)
            for key in RECORDINGS:
                gain = 1.0 if key[0] == "s1" else 2.0
                np.testing.assert_allclose(rec.loc[key + (eid,)].to_numpy(), _kernel(OFFSETS, eid, gain), atol=1e-8)
            # one template for all recordings lies between the two subjects
            peak = every.loc[eid].max()
            self.assertTrue(1.1 < peak < 1.9, peak)

    def test_levels_of_a_group(self):
        group = _group(self.data, self.events, ("subject",)).templates
        # one level can be given as a string, and the names as a list
        pd.testing.assert_series_equal(_group(self.data, self.events, "subject").templates, group)
        pd.testing.assert_series_equal(_group(self.data, self.events, ["subject"]).templates, group)
        site = _group(self.data, self.events, ("subject", "label")).templates
        self.assertEqual(list(site.index.names), ["subject", "label", "event_id", "offset"])
        self.assertEqual(len(site.index.droplevel(["event_id", "offset"]).unique()), 3)
        # the default, None, is the recording site (DefaultLevelsTests),
        # and the string "group" stands for Group()
        pd.testing.assert_series_equal(_group(self.data, self.events).templates, site)
        pd.testing.assert_series_equal(_group(self.data, self.events, None).templates, site)
        named = build_templates(self.data, self.events, WINDOW, fs=FS, pooling="group")
        pd.testing.assert_series_equal(named.templates, site)
        self.assertEqual(named.pooling, Group(levels=("subject", "label")))
        self.assertFalse(site.index.equals(group.index))
        # groups of all recording levels are the recordings
        rec = _rec(self.data, self.events).templates
        pd.testing.assert_series_equal(_group(self.data, self.events, LEVELS).templates, rec)
        with self.assertRaisesRegex(ValueError, r"levels \['animal'\] are not recording index levels"):
            _group(self.data, self.events, ("animal",))
        with self.assertRaisesRegex(ValueError, r"levels \['animal'\] are not recording index levels"):
            _group(self.data, self.events, ("subject", "animal", "animal"))
        # a group without a level is all recordings
        every = _all(self.data, self.events).templates
        pd.testing.assert_series_equal(_group(self.data, self.events, ()).templates, every)
        # a Group is one grouping level; nested levels are for Shrink
        with self.assertRaisesRegex(ValueError, "one grouping level"):
            _group(self.data, self.events, [("subject", "label"), ("subject",)])
        # Group and Shrink cannot be changed after they are made
        with self.assertRaises(AttributeError):
            Group(("subject",)).levels = ()
        with self.assertRaises(AttributeError):
            Shrink().penalty = 1.0

    def test_intercept_per_recording(self):
        # Each recording has its own constant. One template for all
        # recordings still recovers the kernels, because every recording
        # keeps its own intercept.
        baselines = [0.0, 1.0, -2.0, 5.0]
        data, events, _ = _synthetic(baselines=baselines)
        fit = _all(data, events)
        for eid in ("a", "b"):
            np.testing.assert_allclose(fit.templates.loc[eid].to_numpy(), _kernel(OFFSETS, eid), atol=1e-8)
        np.testing.assert_allclose(fit.intercepts.loc[RECORDINGS].to_numpy(), baselines, atol=1e-8)
        pd.testing.assert_series_equal(_all(data, events, intercept=True).templates, fit.templates)
        without = _all(data, events, intercept=False)
        self.assertGreater(np.abs(without.templates.loc["a"].to_numpy() - _kernel(OFFSETS, "a")).max(), 0.1)
        self.assertTrue(without.intercepts.isna().all())

    def test_a_rejected_sample_is_nan(self):
        mask = np.zeros(len(self.data), dtype=bool)
        mask[1000:1400] = True
        mask[7000:7100] = True
        with_nan = _with_nan(self.data, mask)
        every = _all(self.data, self.events)
        left_out = _all(with_nan, self.events)
        self.assertFalse(every.templates.equals(left_out.templates))
        self.assertEqual(left_out.n_obs[()], every.n_obs[()] - 500)
        # the argument valid of the old function is gone
        valid = pd.Series(~mask, index=self.data.index)
        for pooling in ("all", "recording", Group(), Shrink(penalty=1.0)):
            with self.assertRaises(TypeError):
                build_templates(self.data, self.events, WINDOW, fs=FS, pooling=pooling, valid=valid)

    def test_series_and_one_column_frame(self):
        every = _all(self.data, self.events).templates
        pd.testing.assert_series_equal(_all(self.data["dff"], self.events).templates, every)
        with self.assertRaisesRegex(ValueError, "one column"):
            _all(self.data.assign(other=1.0), self.events)

    def test_event_types_min_events_and_weights(self):
        data, events, amp = _synthetic(amp_sd=0.4)
        only_a = _all(data, events, event_types=["a"])
        self.assertEqual(list(only_a.templates.index.get_level_values("event_id").unique()), ["a"])
        self.assertEqual(only_a.event_types, ["a"])
        self.assertEqual(list(only_a.n_events.columns), ["a"])
        # the types in the order given; the rows are sorted
        swapped = _all(data, events, event_types=["b", "a"])
        self.assertEqual(swapped.event_types, ["b", "a"])
        self.assertEqual(list(swapped.n_events.columns), ["b", "a"])
        self.assertTrue(swapped.templates.index.is_monotonic_increasing)
        # no template value passes a threshold above the number of events
        none = _all(data, events, min_events=len(events))
        self.assertEqual(len(none.templates), 0)
        self.assertEqual(list(none.templates.index.names), ["event_id", "offset"])
        self.assertEqual(none.templates.name, "template")
        scaled = _all(data, events, weights=amp)
        for eid in ("a", "b"):
            np.testing.assert_allclose(scaled.templates.loc[eid].to_numpy(), _kernel(OFFSETS, eid), atol=1e-8)
        # weights have the index of the events
        for weights in (amp.iloc[::-1], amp.to_numpy(), amp.droplevel("event_id"), amp.iloc[:-1]):
            with self.assertRaisesRegex(ValueError, "weights must be a Series with the index of events"):
                _all(data, events, weights=weights)

    def test_basis(self):
        basis = templates.bspline_basis(OFFSETS, 12)
        got = _group(self.data, self.events, ("subject",), basis=basis)
        stats = TS.template_statistics(*_solver_form(self.data, self.events), WINDOW)
        want = TS.solve_templates(stats.project(basis), by=("subject",)).templates
        pd.testing.assert_series_equal(got.templates, _own_names(want), rtol=1e-8, atol=1e-10)
        self.assertEqual(len(got.templates.loc[("s1", "a")]), OFFSETS.size)
        self.assertEqual(templates.raised_cosine_basis(OFFSETS, 8).shape, (OFFSETS.size, 8))

    def test_arguments_of_the_old_function_are_gone(self):
        for name, value in (
            ("levels", ("subject",)),
            ("penalty", 1.0),
            ("valid", None),
            ("event_scales", None),
            ("cv_block_s", 100.0),
            ("cv_folds", 3),
            ("intercepts", None),
            ("data_fit", True),
        ):
            with self.subTest(name=name), self.assertRaises(TypeError):
                build_templates(self.data, self.events, WINDOW, fs=FS, pooling="shrink", **{name: value})
        with self.assertRaises(TypeError):
            build_templates(self.data, self.events, WINDOW, "group", ("subject",))
        self.assertFalse(hasattr(templates, "fit_templates"))

    def test_recording_without_levels(self):
        key = RECORDINGS[0]
        data = self.data.loc[key]
        events = self.events.loc[key]
        self.assertEqual(list(events.index.names), ["onset", "event_id"])
        every = _all(data, events)
        self.assertEqual(list(every.templates.index.names), ["event_id", "offset"])
        pd.testing.assert_series_equal(_rec(data, events).templates, every.templates)
        rec = _rec(self.data, self.events)
        np.testing.assert_allclose(every.templates.to_numpy(), rec.templates.loc[key].to_numpy(), atol=1e-12)
        self.assertEqual(len(every.intercepts), 1)
        self.assertEqual(every.n_events.to_numpy().tolist(), rec.n_events.loc[[key]].to_numpy().tolist())

    def test_data_without_rows(self):
        fit = _all(self.data.iloc[:0], self.events)
        self.assertEqual(len(fit.templates), 0)
        self.assertEqual(list(fit.templates.index.names), ["event_id", "offset"])
        self.assertEqual(len(fit.intercepts), 0)
        self.assertEqual(len(fit.n_events), 0)
        self.assertEqual(len(fit.n_unmatched), 0)


class FitEventScalesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.events, cls.amp = _synthetic(
            gains={"s1": 1.0, "s2": 2.0}, baselines=[0.0, 1.0, -2.0, 5.0], amp_sd=0.4
        )
        cls.group = _group(cls.data, cls.events, ("subject",), weights=cls.amp)

    def _scales(self, data, events, tpl):
        return fit_event_scales(data, events, tpl, fs=FS)

    def test_one_row_per_event(self):
        fit = self._scales(self.data, self.events, self.group)
        self.assertIsInstance(fit, pd.DataFrame)
        self.assertTrue(fit.index.equals(self.events.index))
        self.assertEqual(list(fit.index.names), EVENT_LEVELS)
        self.assertEqual(list(fit.columns), ["scale", "cluster", "cluster_intercept", "n_samples", "status"])
        self.assertTrue((fit["status"] == "ok").all())
        # the scales are the amplitudes, and the cluster intercepts the
        # constants of the recordings
        np.testing.assert_allclose(fit["scale"].to_numpy(), self.amp.to_numpy(), rtol=1e-6, atol=1e-6)
        for key, baseline in zip(RECORDINGS, [0.0, 1.0, -2.0, 5.0]):
            np.testing.assert_allclose(fit.loc[key, "cluster_intercept"].to_numpy(), baseline, atol=1e-6)
        self.assertTrue((fit["n_samples"] > 0).all())
        self.assertTrue((fit["cluster"] >= 0).all())
        # the event type is a level of the index
        self.assertEqual(sorted(fit.groupby("event_id")["scale"].count().index), ["a", "b"])

    def test_joins_to_the_events_in_the_order_of_their_levels(self):
        fit = self._scales(self.data, self.events, self.group)
        # a join on the index gives each event its row, and no other
        self.assertTrue(fit.index.is_unique)
        joined = self.events.join(fit)
        self.assertTrue(joined.index.equals(self.events.index))
        pd.testing.assert_frame_equal(joined[list(fit.columns)], fit)
        # the levels of the result are in the order of those of events
        swapped = self.events.swaplevel("onset", "event_id")
        other = self._scales(self.data, swapped, self.group)
        self.assertTrue(other.index.equals(swapped.index))
        pd.testing.assert_frame_equal(other.swaplevel("onset", "event_id"), fit)

    def test_is_the_solver(self):
        fit = self._scales(self.data, self.events, self.group)
        data, events = _solver_form(self.data, self.events)
        want = TS.fit_event_scales(data, events, self.group.templates.rename_axis(index={"event_id": "event"}))
        self.assertEqual(want.columns[0], "event_id")
        pd.testing.assert_frame_equal(fit, want.set_index("event_id", append=True), check_exact=True)

    def test_non_negative(self):
        # noise and amplitudes near zero, so that some scales fit below zero
        noisy = _noisy(self.data, sd=2.0)
        held = self._scales(noisy, self.events, self.group)
        free = fit_event_scales(noisy, self.events, self.group, fs=FS, non_negative=False)
        explicit = fit_event_scales(noisy, self.events, self.group, fs=FS, non_negative=True)
        pd.testing.assert_frame_equal(explicit, held, check_exact=True)
        self.assertGreater((free["scale"] < 0).sum(), 0)
        self.assertTrue((held["scale"] >= 0).all())
        # a scale held at zero is 0 (the count differs from that of the negative
        # scales, because holding one changes the others of its cluster)
        self.assertGreater((held["scale"] == 0).sum(), 0)
        # each is the solver with the same argument
        data, events = _solver_form(noisy, self.events)
        tpl = self.group.templates.rename_axis(index={"event_id": "event"})
        for result, non_negative in ((held, True), (free, False)):
            want = TS.fit_event_scales(data, events, tpl, non_negative=non_negative)
            pd.testing.assert_frame_equal(result, want.set_index("event_id", append=True), check_exact=True)
        # without negative scales the two are the same
        pd.testing.assert_frame_equal(
            fit_event_scales(self.data, self.events, self.group, fs=FS, non_negative=False),
            self._scales(self.data, self.events, self.group),
            check_exact=True,
        )
        for value in (None, 0, "false"):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "non_negative must be True or False"):
                fit_event_scales(self.data, self.events, self.group, fs=FS, non_negative=value)

    def test_templates_are_a_fit_or_its_series(self):
        fit = self._scales(self.data, self.events, self.group)
        pd.testing.assert_frame_equal(self._scales(self.data, self.events, self.group.templates), fit)
        # templates under the names of the solver modules are refused
        old = self.group.templates.rename_axis(index={"event_id": "event"}).rename("beta")
        with self.assertRaisesRegex(ValueError, "indexed by event_id and offset"):
            self._scales(self.data, self.events, old)
        with self.assertRaisesRegex(ValueError, "must be recording levels"):
            self._scales(self.data, self.events, self.group.templates.rename_axis(index={"subject": "animal"}))

    def test_fs_and_events(self):
        with self.assertRaisesRegex(TypeError, "fs"):
            fit_event_scales(self.data, self.events, self.group)
        with self.assertRaises(TypeError):
            fit_event_scales(self.data, self.events, self.group, FS)
        with self.assertRaises(TypeError):
            fit_event_scales(self.data, self.events, self.group, fs=FS, valid=None)
        with self.assertRaisesRegex(ValueError, "fs must be the sampling rate"):
            fit_event_scales(self.data, self.events, self.group, fs=0)
        with self.assertRaisesRegex(ValueError, "event_id as an index level"):
            self._scales(self.data, self.events.reset_index("event_id"), self.group)
        # attrs of the data are neither read nor changed
        other = self.data.copy()
        other.attrs = {"fs": 1000.0}
        fit = self._scales(other, self.events, self.group)
        self.assertEqual(other.attrs, {"fs": 1000.0})
        pd.testing.assert_frame_equal(fit, self._scales(self.data, self.events, self.group))

    def test_templates_of_each_pooling(self):
        # a recording takes the templates of its own group
        every = _all(self.data, self.events, weights=self.amp)
        rec = _rec(self.data, self.events, weights=self.amp)
        by_group = self._scales(self.data, self.events, self.group)
        by_rec = self._scales(self.data, self.events, rec)
        np.testing.assert_allclose(by_rec["scale"].to_numpy(), by_group["scale"].to_numpy(), rtol=1e-6, atol=1e-6)
        # with one template for both subjects, the scales of s2 are
        # about twice those of s1 for the same amplitude, as their
        # gains are (the pooled template is close to a multiple of the
        # kernel, not exactly one)
        by_all = self._scales(self.data, self.events, every)
        per_amplitude = by_all["scale"] / self.amp
        subject = by_all.index.get_level_values("subject")
        event_id = by_all.index.get_level_values("event_id")
        for eid in ("a", "b"):
            s1 = per_amplitude[(event_id == eid) & (subject == "s1")].median()
            s2 = per_amplitude[(event_id == eid) & (subject == "s2")].median()
            self.assertAlmostEqual(s2 / s1, 2.0, delta=0.02)

    def test_status(self):
        key = RECORDINGS[0]
        rejected = (pd.to_timedelta(100, unit="s"), pd.to_timedelta(140, unit="s"))
        extra = pd.DataFrame(
            {"duration": 0.1},
            index=pd.MultiIndex.from_tuples(
                [
                    key + (pd.to_timedelta(50.0, unit="s"), "mag"),   # a type without a template
                    key + (pd.to_timedelta(900.0, unit="s"), "a"),    # after the end of the data
                    key + (pd.to_timedelta(120.0, unit="s"), "b"),    # inside the rejected samples
                ],
                names=EVENT_LEVELS,
            ),
        )
        events = pd.concat([self.events, extra])
        time = self.data.index.get_level_values("time")
        in_rejected = (_recording(self.data.index) == key) & (time >= rejected[0]) & (time < rejected[1])
        with self.assertLogs("behapy.templates.solvers", level="WARNING"):
            # the first build warns of the event after the end
            _group(self.data, events, ("subject",))
        fit = self._scales(_with_nan(self.data, in_rejected), events, self.group)
        self.assertEqual(len(fit), len(events))
        # the rows are in the order of the recordings in the data, and
        # within a recording in the order of its events
        self.assertFalse(fit.index.equals(events.index))
        recording = _recording(events.index)
        in_data_order = pd.concat([events[recording == rec] for rec in RECORDINGS])
        self.assertTrue(fit.index.equals(in_data_order.index))
        new = fit.loc[extra.index]
        self.assertEqual(list(new["status"]), ["no_template", "unmatched", "no_valid_samples"])
        self.assertTrue(new["scale"].isna().all())
        self.assertEqual(list(new["n_samples"]), [0, 0, 0])
        # the other events keep their scales, apart from those whose
        # window reaches into the rejected samples
        old = fit.loc[self.events.index]
        base = self._scales(self.data, self.events, self.group)
        onset = old.index.get_level_values("onset")
        far = (_recording(old.index) != key) | (onset < rejected[0] - pd.to_timedelta(5, unit="s")) | (
            onset > rejected[1] + pd.to_timedelta(5, unit="s")
        )
        self.assertGreater((~far).sum(), 0)
        np.testing.assert_allclose(old["scale"].to_numpy()[far], base["scale"].to_numpy()[far], rtol=1e-9, atol=1e-12)

    def test_recording_without_templates(self):
        # templates of subject s1 only: every event of s2 has no template
        only_s1 = self.group.templates.loc[["s1"]]
        fit = self._scales(self.data, self.events, only_s1)
        self.assertEqual(len(fit), len(self.events))
        s2 = fit.index.get_level_values("subject") == "s2"
        self.assertTrue((fit.loc[s2, "status"] == "no_template").all())
        self.assertTrue((fit.loc[~s2, "status"] == "ok").all())

    def test_events_of_recordings_without_data_get_no_row(self):
        key = RECORDINGS[3]
        data = self.data[_recording(self.data.index) != key]
        with self.assertLogs("behapy.templates.solvers", level="WARNING") as logs:
            fit = self._scales(data, self.events, self.group)
        self.assertTrue(any("have events but no data" in m for m in logs.output))
        kept = self.events[_recording(self.events.index) != key]
        self.assertTrue(fit.index.equals(kept.index))

    def test_no_event_gives_a_frame_without_rows(self):
        # Without any event to fit, the solver returns a frame that has
        # two columns and no index names; fit_event_scales returns the
        # columns and the index levels of a result with rows.
        full = self._scales(self.data, self.events, self.group)
        data, events = _solver_form(self.data, self.events.iloc[:0])
        solver = TS.fit_event_scales(data, events, self.group.templates.rename_axis(index={"event_id": "event"}))
        self.assertEqual(list(solver.columns), ["event_id", "scale"])
        self.assertEqual(list(solver.index.names), [None])
        # an events frame without rows
        none = self._scales(self.data, self.events.iloc[:0], self.group)
        # events that all belong to recordings without data
        key = RECORDINGS[3]
        elsewhere = self.events[_recording(self.events.index) == key]
        data = self.data[_recording(self.data.index) != key]
        with self.assertLogs("behapy.templates.solvers", level="WARNING") as logs:
            lost = self._scales(data, elsewhere, self.group)
        self.assertTrue(any("have events but no data" in m for m in logs.output))
        for fit in (none, lost):
            self.assertIsInstance(fit, pd.DataFrame)
            self.assertEqual(len(fit), 0)
            self.assertEqual(list(fit.columns), ["scale", "cluster", "cluster_intercept", "n_samples", "status"])
            self.assertEqual(list(fit.index.names), EVENT_LEVELS)
            self.assertEqual(fit.dtypes.to_dict(), full.dtypes.to_dict())
            # it joins a result with rows without changing it
            pd.testing.assert_frame_equal(pd.concat([full, fit]), full)
        # two_level_fit returns the same table
        both = two_level_fit(self.data, self.events.iloc[:0], WINDOW, fs=FS, pooling="all")
        self.assertEqual(len(both.fit.templates), 0)
        self.assertEqual(both.fit.event_types, [])
        pd.testing.assert_frame_equal(both.scales, none)


class DefaultLevelsTests(unittest.TestCase):
    """levels=None is the recording site: those of ``subject`` and
    ``label`` that are recording levels of the data."""

    @classmethod
    def setUpClass(cls):
        cls.data, cls.events, _ = _synthetic(gains={"s1": 1.0, "s2": 2.0})

    def _shrink(self, data, events, levels=None, penalty="cv"):
        return build_templates(data, events, WINDOW, fs=FS, pooling=Shrink(levels, penalty))

    def test_subject_and_label(self):
        self.assertEqual(templates.DEFAULT_LEVELS, ("subject", "label"))
        data, events = self.data, self.events
        group = _group(data, events)
        self.assertEqual(list(group.templates.index.names), ["subject", "label", "event_id", "offset"])
        pd.testing.assert_series_equal(group.templates, _group(data, events, ("subject", "label")).templates)
        shrunk = self._shrink(data, events, penalty=(20.0, 5.0))
        self.assertEqual(shrunk.pooling.levels, [("subject", "label")])
        site = self._shrink(data, events, ("subject", "label"), (20.0, 5.0))
        pd.testing.assert_series_equal(shrunk.templates, site.templates, check_exact=True)
        self.assertEqual(shrunk.pooling, site.pooling)
        # the subject alone is another tree: its two fibres share a group
        subject = self._shrink(data, events, ("subject",), (20.0, 5.0))
        self.assertGreater(np.abs(shrunk.templates.to_numpy() - subject.templates.to_numpy()).max(), 1e-3)

    def test_one_of_the_two(self):
        for kept, names in (("subject", {"label": "fibre"}), ("label", {"subject": "animal"})):
            with self.subTest(kept=kept):
                data, events = _renamed(self.data, self.events, names)
                group = _group(data, events)
                self.assertEqual(list(group.templates.index.names), [kept, "event_id", "offset"])
                self.assertEqual(group.pooling, Group(levels=(kept,)))
                pd.testing.assert_series_equal(group.templates, _group(data, events, (kept,)).templates)
                shrunk = self._shrink(data, events, penalty=(20.0, 5.0))
                self.assertEqual(shrunk.pooling.levels, [(kept,)])
                given = self._shrink(data, events, (kept,), (20.0, 5.0))
                pd.testing.assert_series_equal(shrunk.templates, given.templates, check_exact=True)

    def test_neither(self):
        data, events = _renamed(self.data, self.events, {"subject": "animal", "label": "fibre"})
        with self.assertRaisesRegex(ValueError, "needs levels"):
            _group(data, events)
        with self.assertRaisesRegex(ValueError, "needs levels"):
            build_templates(data, events, WINDOW, fs=FS, pooling="group")
        # a Shrink then has no group between the recording and all
        # recordings, and its tree has one edge
        shrunk = self._shrink(data, events, penalty=20.0)
        self.assertEqual(shrunk.pooling.levels, [])
        self.assertEqual(shrunk.penalties, [[20.0, 20.0]])
        given = self._shrink(data, events, (), (20.0,))
        pd.testing.assert_series_equal(shrunk.templates, given.templates, check_exact=True)
        with self.assertRaisesRegex(ValueError, "one value per edge"):
            self._shrink(data, events, penalty=(20.0, 5.0))
        # "all" and "recording" have no levels
        self.assertEqual(list(_all(data, events).templates.index.names), ["event_id", "offset"])
        rec = _rec(data, events)
        self.assertEqual(list(rec.templates.index.names), [*data.index.names[:-1], "event_id", "offset"])


class ShrinkTests(unittest.TestCase):
    """Shrink: templates per recording, shrunk towards those of their
    group and of all recordings."""

    @classmethod
    def setUpClass(cls):
        clean, cls.events, cls.amp = _synthetic(
            gains={"s1": 1.0, "s2": 2.0}, baselines=[0.0, 1.0, -2.0, 5.0], amp_sd=0.4
        )
        cls.data = _noisy(clean)
        # the limits of shrinkage, with every offset fitted
        cls.every = _all(cls.data, cls.events, min_events=0).templates
        cls.subject = _group(cls.data, cls.events, ("subject",), min_events=0).templates
        cls.rec_fit = _rec(cls.data, cls.events, min_events=0)
        cls.rec = cls.rec_fit.templates
        cls.base_fit = build_templates(
            cls.data, cls.events, WINDOW, fs=FS, pooling=Shrink(("subject",), (30.0, 100.0))
        )
        cls.base = cls.base_fit.templates

    def _fit(self, levels, penalty="cv", block_s=300.0, folds=6, data=None, events=None, **kwargs):
        return build_templates(
            self.data if data is None else data,
            self.events if events is None else events,
            WINDOW,
            fs=FS,
            pooling=Shrink(levels, penalty, block_s, folds),
            **kwargs,
        )

    def _shrink(self, levels, penalty="cv", **kwargs):
        return self._fit(levels, penalty, **kwargs).templates

    def _distance(self, shrunk, other, levels):
        """Largest difference between the templates of each recording
        and those of ``other`` for the recording's values of ``levels``."""
        worst = 0.0
        for key in RECORDINGS:
            group = tuple(key[LEVELS.index(name)] for name in levels)
            for eid in ("a", "b"):
                diff = shrunk.loc[key + (eid,)].to_numpy() - other.loc[group + (eid,)].to_numpy()
                worst = max(worst, np.abs(diff).max())
        return worst

    def test_result(self):
        fit = self.base_fit
        got = fit.templates
        self.assertIsInstance(fit, TemplateFit)
        self.assertEqual(got.name, "template")
        self.assertEqual(got.attrs, {})
        self.assertEqual(list(got.index.names), [*LEVELS, "event_id", "offset"])
        # every offset of every event type for every recording, sorted
        # by the index: it is the index of "recording" when every
        # offset is fitted there too
        self.assertEqual(len(got), len(RECORDINGS) * 2 * OFFSETS.size)
        self.assertTrue(got.index.is_monotonic_increasing)
        self.assertTrue(got.index.identical(self.rec.index))
        self.assertEqual(list(dict.fromkeys(got.index.droplevel(["event_id", "offset"]))), RECORDINGS)
        for key in RECORDINGS:
            self.assertEqual(list(dict.fromkeys(got.loc[key].index.get_level_values("event_id"))), ["a", "b"])
            np.testing.assert_allclose(got.loc[key + ("b",)].index.to_numpy(), OFFSETS / FS)
        self.assertTrue(np.isfinite(got.to_numpy()).all())
        self.assertEqual(fit.penalties, [[30.0, 30.0], [100.0, 100.0]])
        self.assertIsNone(fit.cv_error)
        self.assertEqual(fit.event_types, ["a", "b"])
        # the pooling as it was used: the levels as a list of tuples
        self.assertEqual(fit.pooling, Shrink(levels=[("subject",)], penalty=(30.0, 100.0), block_s=300.0, folds=6))
        self.assertEqual(fit.window, WINDOW)
        self.assertEqual(fit.fs, FS)
        # no residuals of groups
        self.assertIsNone(fit.rss)
        self.assertIsNone(fit.n_obs)
        # the counts of the events are those of "recording"
        pd.testing.assert_frame_equal(fit.n_events, self.rec_fit.n_events)
        pd.testing.assert_series_equal(fit.n_unmatched, self.rec_fit.n_unmatched)

    def test_intercepts(self):
        fit = self.base_fit
        self.assertEqual(fit.intercepts.name, "intercept")
        self.assertEqual(list(fit.intercepts.index), RECORDINGS)
        # the constants of the recordings, within the noise
        np.testing.assert_allclose(fit.intercepts.to_numpy(), [0.0, 1.0, -2.0, 5.0], atol=0.1)
        # the mean of what the templates leave of each recording
        data, events = _solver_form(self.data, self.events)
        stats = TS.template_statistics(data, events, WINDOW)
        for r, key in enumerate(RECORDINGS):
            beta = np.concatenate([fit.templates.loc[key + (eid,)].to_numpy() for eid in ("a", "b")])
            n = stats.A[r, -1, -1]
            want = (stats.b[r, -1] - stats.A[r, -1, :-1] @ beta) / n
            self.assertAlmostEqual(fit.intercepts.loc[key], want, places=9)
        # without a penalty they are those of "recording"
        free = self._fit(("subject",), (0.0, 0.0))
        np.testing.assert_allclose(
            free.intercepts.to_numpy(), self.rec_fit.intercepts.to_numpy(), rtol=1e-7, atol=1e-9
        )

    def test_the_string_stands_for_the_default(self):
        # "shrink" is Shrink(): the recording site, "cv", blocks of
        # 300 s and 6 folds
        named = build_templates(self.data, self.events, WINDOW, fs=FS, pooling="shrink")
        default = build_templates(self.data, self.events, WINDOW, fs=FS, pooling=Shrink())
        given = self._fit(("subject", "label"), "cv", 300.0, 6)
        for fit in (named, default):
            pd.testing.assert_series_equal(fit.templates, given.templates, check_exact=True)
            self.assertEqual(fit.pooling, Shrink(levels=[("subject", "label")]))
            self.assertEqual(fit.penalties, given.penalties)
            self.assertEqual(fit.cv_error, given.cv_error)
        self.assertEqual(Shrink(), Shrink(None, "cv", 300.0, 6))

    def test_limits_are_the_other_poolings(self):
        scale = np.abs(self.rec.to_numpy()).max()
        # no penalty between the recording and its group: each recording
        # on its own, whatever the penalty above
        for penalty in ((0.0, 0.0), (0.0, 100.0), (0.0, np.inf)):
            free = self._shrink(("subject",), penalty)
            self.assertLess(self._distance(free, self.rec, LEVELS), 1e-7 * scale, penalty)
        # recordings tied to their subject, subjects free
        tied = self._shrink(("subject",), (np.inf, 0.0))
        self.assertLess(self._distance(tied, self.subject, ("subject",)), 1e-6 * scale)
        # everything tied: one template for all recordings
        for levels, penalty in (((), (np.inf,)), (("subject",), (np.inf, np.inf)), (("subject",), np.inf)):
            full = self._shrink(levels, penalty)
            self.assertLess(self._distance(full, self.every, ()), 1e-6 * scale, (levels, penalty))

    def test_a_larger_penalty_shrinks_further(self):
        # between the recording and its subject, with the subjects free
        to_subject = [
            self._distance(self._shrink(("subject",), (penalty, 0.0)), self.subject, ("subject",))
            for penalty in (1.0, 30.0, 1000.0, 1e5)
        ]
        self.assertEqual(to_subject, sorted(to_subject, reverse=True))
        self.assertLess(to_subject[-1], 0.02 * to_subject[0])
        unpooled = self._distance(self.rec, self.subject, ("subject",))
        self.assertLess(to_subject[0], unpooled)
        # the templates of the default tree lie off both limits
        self.assertGreater(self._distance(self.base, self.rec, LEVELS), 1e-3)
        self.assertGreater(self._distance(self.base, self.every, ()), 1e-3)

    def test_penalty_forms(self):
        base = self.base
        # one number per event type
        per_type = self._shrink(("subject",), ([30.0, 30.0], [100.0, 100.0]))
        pd.testing.assert_series_equal(per_type, base, check_exact=True)
        ragged = self._shrink(("subject",), [30.0, np.array([100.0, 100.0])])
        pd.testing.assert_series_equal(ragged, base, check_exact=True)
        # one number alone is used for every edge
        same = self._fit(("subject",), 30.0)
        self.assertEqual(same.penalties, [[30.0, 30.0], [30.0, 30.0]])
        pd.testing.assert_series_equal(same.templates, self._shrink(("subject",), (30.0, 30.0)), check_exact=True)
        # the penalties of one event type
        mixed = self._fit(("subject",), ([0.0, 30.0], [np.inf, 100.0]))
        self.assertEqual(mixed.penalties, [[0.0, 30.0], [np.inf, 100.0]])
        self.assertGreater(np.abs(mixed.templates.to_numpy() - base.to_numpy()).max(), 1e-3)
        with self.assertRaisesRegex(ValueError, "one value per edge.*has 2, got 1"):
            self._shrink(("subject",), (30.0,))
        with self.assertRaisesRegex(ValueError, "one value per edge.*has 1, got 2"):
            self._shrink((), (30.0, 100.0))
        with self.assertRaisesRegex(ValueError, r"edge 0 .*one number per event type \(2\)"):
            self._shrink(("subject",), ([1.0, 2.0, 3.0], 1.0))
        for bad in (-1.0, np.nan):
            with self.assertRaisesRegex(ValueError, "edge 1 must be 0 or larger"):
                self._shrink(("subject",), (1.0, bad))
        with self.assertRaisesRegex(ValueError, "'cv' or numbers"):
            self._shrink(("subject",), "auto")

    def test_cross_validation(self):
        fit = self._fit(("subject",), "cv", block_s=100.0, folds=3)
        got = fit.templates
        # the same steps with the functions of behapy.templates.pooling
        data, events = _solver_form(self.data, self.events)
        blocks = PL.block_statistics(data, events, WINDOW, block_s=100.0)
        self.assertEqual(blocks.n_blocks, 6)
        stats = blocks.total
        tree = PL.tree_from_levels(stats.keys, stats.id_names, [("subject",)])
        lam, error, _ = PL.choose_lambdas(PL.BlockCV(blocks, 3), tree)
        Ap, bp = PL.profile_intercept(stats.A, stats.b, stats.yy)[:2]
        col_type = np.repeat(np.arange(2), stats.n_coef)
        beta = PL.solve_hierarchy(Ap, bp, tree, lam, col_type).beta
        want = PL.templates_series(beta, stats.keys, stats.id_names, stats.event_types, stats.offsets / stats.fs)
        pd.testing.assert_series_equal(got, _own_names(want), check_exact=True)
        self.assertEqual(fit.cv_error, error)
        self.assertIsInstance(fit.cv_error, float)
        self.assertEqual(fit.penalties, [[float(v) for v in edge] for edge in lam])
        self.assertEqual(fit.pooling, Shrink(levels=[("subject",)], penalty="cv", block_s=100.0, folds=3))
        # each penalty is a value of the grid, or the start of the search
        allowed = set(PL.DEFAULT_GRID.tolist()) | {10.0}
        self.assertTrue(all(v in allowed for edge in fit.penalties for v in edge))
        # the held-out error is below the variance of the data: the
        # templates explain part of the held-out blocks
        self.assertLess(fit.cv_error, float(self.data["dff"].groupby(level=list(LEVELS)).var().mean()))
        # "cv" is the default, with blocks of 300 s and 6 folds
        default = build_templates(self.data, self.events, WINDOW, fs=FS, pooling=Shrink(("subject",)))
        given = self._fit(("subject",), "cv", block_s=300.0, folds=6)
        pd.testing.assert_series_equal(default.templates, given.templates, check_exact=True)
        self.assertEqual(default.cv_error, given.cv_error)
        self.assertNotEqual(default.cv_error, fit.cv_error)

    def test_cross_validation_arguments(self):
        for folds in (1, 0, 2.5, True):
            with self.assertRaisesRegex(ValueError, "folds must be a whole number"):
                self._shrink(("subject",), "cv", folds=folds)
        for block_s in (0, -100.0, np.nan):
            with self.assertRaisesRegex(ValueError, "block_s must be positive"):
                self._shrink(("subject",), "cv", block_s=block_s)
            with self.assertRaisesRegex(ValueError, "block_s must be positive"):
                self._shrink(("subject",), (30.0, 100.0), block_s=block_s)
        # blocks longer than every recording leave nothing to hold out
        with self.assertRaisesRegex(ValueError, "at least two time blocks"):
            self._shrink(("subject",), "cv", block_s=600.0)
        # with the penalties given, the blocks change the result by
        # rounding only
        one_block = self._shrink(("subject",), (30.0, 100.0), block_s=600.0)
        np.testing.assert_allclose(one_block.to_numpy(), self.base.to_numpy(), rtol=1e-9, atol=1e-12)

    def test_levels_of_the_tree(self):
        nested = [("subject", "label"), ("subject",)]
        fit = self._fit(nested, (10.0, 20.0, 30.0))
        self.assertEqual(fit.pooling.levels, nested)
        self.assertEqual(fit.penalties, [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
        self.assertTrue(fit.templates.index.equals(self.base.index))
        # one grouping level: a name, a tuple or a list of names, or a
        # list of one tuple
        for levels in ("subject", ["subject"], [("subject",)]):
            got = self._fit(levels, (30.0, 100.0))
            pd.testing.assert_series_equal(got.templates, self.base, check_exact=True)
            self.assertEqual(got.pooling.levels, [("subject",)])
        # session ses1 belongs to both subjects
        with self.assertRaisesRegex(ValueError, "not nested"):
            self._shrink([("session",), ("subject",)], 1.0)
        for levels in (("animal",), [("subject",), ("animal",)]):
            with self.assertRaisesRegex(ValueError, r"levels \['animal'\] are not recording index levels"):
                self._shrink(levels, 1.0)

    def test_needs_the_intercept(self):
        with self.assertRaises(NotImplementedError):
            self._shrink(("subject",), (30.0, 100.0), intercept=False)
        # a basis is taken (see tests/test_shrink_basis.py): a template
        # over every offset of the window
        smooth = self._shrink(("subject",), (30.0, 100.0), basis=templates.bspline_basis(OFFSETS, 12))
        self.assertTrue(smooth.index.equals(self.base.index))
        # min_events is not used: no offset is left out
        few = self._shrink(("subject",), (30.0, 100.0), min_events=len(self.events))
        pd.testing.assert_series_equal(few, self.base, check_exact=True)

    def test_event_types_and_weights(self):
        only_b = self._fit(("subject",), (30.0, 100.0), event_types=["b"])
        self.assertEqual(only_b.event_types, ["b"])
        self.assertEqual(only_b.penalties, [[30.0], [100.0]])
        self.assertEqual(list(only_b.templates.index.get_level_values("event_id").unique()), ["b"])
        # the result keeps the event types in the order given, and a
        # penalty per type follows that order; the rows are sorted by
        # the index
        swapped = self._fit(("subject",), ([1.0, 50.0], 100.0), event_types=["b", "a"])
        self.assertEqual(swapped.event_types, ["b", "a"])
        self.assertEqual(swapped.penalties, [[1.0, 50.0], [100.0, 100.0]])
        self.assertEqual(list(swapped.n_events.columns), ["b", "a"])
        self.assertEqual(list(dict.fromkeys(swapped.templates.index.get_level_values("event_id"))), ["a", "b"])
        self.assertTrue(swapped.templates.index.is_monotonic_increasing)
        # the same fit with the types in sorted order: 50 is the penalty
        # of "a" and 1 that of "b" in both
        sorted_types = self._fit(("subject",), ([50.0, 1.0], 100.0))
        self.assertEqual(sorted_types.event_types, ["a", "b"])
        self.assertEqual(sorted_types.penalties, [[50.0, 1.0], [100.0, 100.0]])
        self.assertTrue(swapped.templates.index.identical(sorted_types.templates.index))
        np.testing.assert_allclose(
            swapped.templates.to_numpy(), sorted_types.templates.to_numpy(), rtol=1e-9, atol=1e-12
        )
        # with the two penalties the other way round the templates differ
        other = self._shrink(("subject",), ([1.0, 50.0], 100.0))
        self.assertGreater(np.abs(swapped.templates.to_numpy() - other.to_numpy()).max(), 1e-3)
        # weights per event reach the statistics: without a penalty the
        # templates are those of "recording" with the same weights
        scaled = self._shrink(("subject",), (0.0, 0.0), weights=self.amp)
        rec = _rec(self.data, self.events, min_events=0, weights=self.amp).templates
        np.testing.assert_allclose(scaled.to_numpy(), rec.reindex(scaled.index).to_numpy(), rtol=1e-7, atol=1e-9)
        self.assertGreater(np.abs(scaled.to_numpy() - self._shrink(("subject",), (0.0, 0.0)).to_numpy()).max(), 1e-3)

    def test_sorted_by_the_index_whatever_the_order_of_the_input(self):
        # recordings that do not come in sorted order, and event types
        # given in an order that is not sorted
        order = [RECORDINGS[2], RECORDINGS[0], RECORDINGS[3], RECORDINGS[1]]
        recording = _recording(self.data.index)
        data = pd.concat([self.data[recording == key] for key in order])
        recording = _recording(self.events.index)
        events = pd.concat([self.events[recording == key] for key in order])
        types = ["b", "a"]
        # every recording has events of both types, so "recording" has a
        # template wherever a Shrink has one
        rec = _rec(data, events, min_events=0).templates
        self.assertTrue(rec.index.is_monotonic_increasing)
        s_data, s_events = _solver_form(data, events)
        for penalty in (([1.0, 50.0], 100.0), "cv"):
            with self.subTest(penalty=penalty):
                fit = self._fit(
                    ("subject",), penalty, block_s=100.0, folds=3, data=data, events=events, event_types=types
                )
                got = fit.templates
                # The same fit with the functions of
                # behapy.templates.pooling. Their Series has the
                # recordings in the order of the data and the event
                # types in the order given.
                blocks = PL.block_statistics(s_data, s_events, WINDOW, block_s=100.0, event_types=types)
                stats = blocks.total
                self.assertEqual(stats.keys, order)
                tree = PL.tree_from_levels(stats.keys, stats.id_names, [("subject",)])
                if isinstance(penalty, str):
                    lam, error, _ = PL.choose_lambdas(PL.BlockCV(blocks, 3, types=types), tree)
                else:
                    lam, error = [np.array([1.0, 50.0]), np.full(2, 100.0)], None
                Ap, bp = PL.profile_intercept(stats.A, stats.b, stats.yy)[:2]
                col_type = np.repeat(np.arange(2), stats.n_coef)
                beta = PL.solve_hierarchy(Ap, bp, tree, lam, col_type).beta
                unsorted = _own_names(
                    PL.templates_series(beta, stats.keys, stats.id_names, types, stats.offsets / stats.fs)
                )
                self.assertFalse(unsorted.index.is_monotonic_increasing)
                self.assertEqual(list(dict.fromkeys(unsorted.index.droplevel(["event_id", "offset"]))), order)
                # sorted by the index, which is that of "recording"
                self.assertTrue(got.index.is_monotonic_increasing)
                self.assertTrue(got.index.identical(rec.index))
                self.assertEqual(got.name, "template")
                # no value changes: each is that of the unsorted result
                # at the same key
                self.assertEqual(len(got), len(unsorted))
                self.assertTrue(np.array_equal(got.to_numpy(), unsorted.reindex(got.index).to_numpy()))
                # a lookup by recording and event type gives no
                # PerformanceWarning, and a slice over a recording level
                # works; pandas refuses both on an index that is not
                # sorted
                with warnings.catch_warnings():
                    warnings.simplefilter("error", pd.errors.PerformanceWarning)
                    one = got.loc[order[0] + ("b",)]
                self.assertEqual(len(one), OFFSETS.size)
                self.assertEqual(len(got.loc["s1":"s1"]), 2 * 2 * OFFSETS.size)
                # the event types and their penalties in the order
                # given; the intercepts and counts in the order of the
                # recordings in the data
                self.assertEqual(fit.penalties, [[float(v) for v in edge] for edge in lam])
                self.assertEqual(fit.cv_error, error)
                self.assertEqual(fit.event_types, types)
                self.assertEqual(fit.pooling.levels, [("subject",)])
                self.assertEqual(list(fit.intercepts.index), order)
                self.assertEqual(list(fit.n_events.index), order)
                self.assertEqual(list(fit.n_events.columns), types)
        self.assertIsInstance(fit.cv_error, float)

    def test_a_rejected_sample_is_nan(self):
        # on data with noise, where leaving samples out changes the fit
        mask = np.zeros(len(self.data), dtype=bool)
        mask[1000:1400] = True
        mask[7000:7100] = True
        with_nan = _with_nan(self.data, mask)
        fixed = self._shrink(("subject",), (30.0, 100.0), data=with_nan)
        self.assertGreater(np.abs(fixed.to_numpy() - self.base.to_numpy()).max(), 0.01)
        # the solver modules leave out a sample that is not valid as
        # they leave out NaN
        s_data, s_events = _solver_form(self.data, self.events)
        valid = pd.Series(~mask, index=self.data.index)
        stats = PL.block_statistics(s_data, s_events, WINDOW, block_s=300.0, valid=valid).total
        tree = PL.tree_from_levels(stats.keys, stats.id_names, [("subject",)])
        Ap, bp = PL.profile_intercept(stats.A, stats.b, stats.yy)[:2]
        beta = PL.solve_hierarchy(
            Ap, bp, tree, [np.full(2, 30.0), np.full(2, 100.0)], np.repeat(np.arange(2), stats.n_coef)
        ).beta
        want = PL.templates_series(beta, stats.keys, stats.id_names, ["a", "b"], stats.offsets / stats.fs)
        pd.testing.assert_series_equal(fixed, _own_names(want).sort_index(), check_exact=True)

    def test_a_recording_without_events_of_a_type_gets_its_group_template(self):
        key = RECORDINGS[0]
        drop = (_recording(self.events.index) == key) & (self.events.index.get_level_values("event_id") == "b")
        events = self.events[~drop]
        fit = self._fit(("subject",), (30.0, 100.0), events=events)
        got = fit.templates
        self.assertTrue(got.index.equals(self.base.index))
        self.assertEqual(fit.n_events.loc[key, "b"], 0)
        stats = TS.template_statistics(*_solver_form(self.data, events), WINDOW)
        Ap, bp = PL.profile_intercept(stats.A, stats.b, stats.yy)[:2]
        tree = PL.tree_from_levels(stats.keys, stats.id_names, [("subject",)])
        solution = PL.solve_hierarchy(
            Ap, bp, tree, [np.full(2, 30.0), np.full(2, 100.0)], np.repeat(np.arange(2), stats.n_coef)
        )
        node = solution.nodes[0][tree[0][stats.keys.index(key)]]
        own = got.loc[key + ("b",)].to_numpy()
        self.assertGreater(np.abs(own).max(), 0.1)
        np.testing.assert_allclose(own, node[OFFSETS.size:], rtol=1e-7, atol=1e-9)
        # "recording" has no template of that type for the recording
        rec = _rec(self.data, events).templates
        self.assertNotIn(key + ("b",), rec.index.droplevel("offset"))

    def test_a_type_without_a_placed_event_is_left_out(self):
        # A type that no event has, and a type whose events all lie
        # after the end of the data: neither has an event with a data
        # sample in any recording. Their templates would be zeros; they
        # are left out, with one warning that names them.
        key = RECORDINGS[1]
        late = pd.DataFrame(
            {"duration": 0.1},
            index=pd.MultiIndex.from_tuples(
                [key + (pd.to_timedelta(900.0 + i, unit="s"), "late") for i in range(3)], names=EVENT_LEVELS
            ),
        )
        events = pd.concat([self.events, late]).sort_index()
        for penalty, kept_penalty, block_s, folds in (
            (([1.0, 7.0, 50.0, 9.0], 100.0), ([1.0, 50.0], 100.0), 300.0, 6),
            ((30.0, 100.0), (30.0, 100.0), 300.0, 6),
            ("cv", "cv", 100.0, 3),
        ):
            with self.subTest(penalty=penalty):
                with self.assertLogs("behapy.templates", level="WARNING") as logs:
                    fit = self._fit(
                        ("subject",), penalty, block_s, folds, events=events,
                        event_types=["a", "late", "b", "none"],
                    )
                named = [m for m in logs.output if "left out of the shrunk templates" in m]
                self.assertEqual(len(named), 1)
                self.assertIn("['late', 'none']", named[0])
                # the result is that of the call without those types
                want = self._fit(("subject",), kept_penalty, block_s, folds, event_types=["a", "b"])
                pd.testing.assert_series_equal(fit.templates, want.templates, check_exact=True)
                pd.testing.assert_series_equal(fit.intercepts, want.intercepts, check_exact=True)
                pd.testing.assert_frame_equal(fit.n_events, want.n_events)
                self.assertEqual(fit.event_types, ["a", "b"])
                self.assertEqual(fit.penalties, want.penalties)
                self.assertEqual(fit.cv_error, want.cv_error)
                self.assertTrue(np.abs(fit.templates.to_numpy()).min() > 0)
                # an event of a type that was left out has no template
                scales = fit_event_scales(self.data, events, fit, fs=FS)
                status = scales["status"].groupby(level="event_id").unique().map(list).to_dict()
                self.assertEqual(status, {"a": ["ok"], "b": ["ok"], "late": ["no_template"]})
        # the types are found in the events when none are given
        with self.assertLogs("behapy.templates", level="WARNING") as logs:
            found = self._fit(("subject",), (30.0, 100.0), events=events)
        self.assertTrue(any("['late']" in m and "left out" in m for m in logs.output))
        pd.testing.assert_series_equal(found.templates, self.base, check_exact=True)
        # no warning when every type has a placed event
        with self.assertNoLogs("behapy.templates", level="WARNING"):
            self._fit(("subject",), (30.0, 100.0))
        # nothing is left: a result without rows
        with self.assertLogs("behapy.templates", level="WARNING"):
            nothing = self._fit(("subject",), (30.0, 100.0), events=events, event_types=["late", "none"])
        self.assertEqual(len(nothing.templates), 0)
        self.assertEqual(list(nothing.templates.index.names), ["event_id", "offset"])
        self.assertEqual(nothing.event_types, [])
        self.assertEqual(nothing.penalties, [[], []])
        # the other values of pooling have no template for such a type,
        # as before
        with self.assertLogs("behapy.templates.solvers", level="WARNING"):
            rec = _rec(self.data, events, min_events=0).templates
        self.assertEqual(sorted(rec.index.get_level_values("event_id").unique()), ["a", "b"])

    def test_recording_without_levels(self):
        key = RECORDINGS[0]
        data = self.data.loc[key]
        events = self.events.loc[key]
        fit = self._fit(None, 20.0, data=data, events=events)
        got = fit.templates
        self.assertEqual(list(got.index.names), ["event_id", "offset"])
        self.assertEqual(fit.pooling.levels, [])
        self.assertEqual(len(got), 2 * OFFSETS.size)
        self.assertEqual(len(fit.intercepts), 1)
        # one recording has nothing to shrink towards
        rec = _rec(data, events, min_events=0).templates
        self.assertTrue(got.index.identical(rec.index))
        np.testing.assert_allclose(got.to_numpy(), rec.to_numpy(), rtol=1e-6, atol=1e-8)
        # sorted by the index here too, whatever the order of the types
        swapped = self._fit(None, 20.0, data=data, events=events, event_types=["b", "a"])
        self.assertEqual(swapped.event_types, ["b", "a"])
        self.assertTrue(swapped.templates.index.is_monotonic_increasing)
        self.assertTrue(swapped.templates.index.identical(rec.index))
        np.testing.assert_allclose(swapped.templates.to_numpy(), got.to_numpy(), rtol=1e-9, atol=1e-12)

    def test_data_without_rows(self):
        data = self.data.iloc[:0]
        for penalty in ("cv", (30.0, 100.0)):
            fit = self._fit(("subject",), penalty, data=data)
            self.assertEqual(len(fit.templates), 0)
            self.assertEqual(fit.templates.name, "template")
            self.assertEqual(list(fit.templates.index.names), ["event_id", "offset"])
            self.assertIsNone(fit.cv_error)
            self.assertEqual(fit.event_types, ["a", "b"])
            # a group level and the root, without rows
            self.assertEqual(len(fit.group_templates), 2)
            for group in fit.group_templates:
                self.assertEqual(len(group), 0)
                self.assertEqual(group.name, "template")
        self.assertEqual(fit.penalties, [[30.0, 30.0], [100.0, 100.0]])

    def test_group_templates(self):
        scale = np.abs(self.rec.to_numpy()).max()
        fit = self.base_fit
        subject, root = fit.group_templates
        for group, names in ((subject, ["subject"]), (root, [])):
            self.assertEqual(group.name, "template")
            self.assertEqual(group.attrs, {})
            self.assertEqual(list(group.index.names), [*names, "event_id", "offset"])
            self.assertTrue(group.index.is_monotonic_increasing)
            self.assertTrue(np.isfinite(group.to_numpy()).all())
        self.assertEqual(list(dict.fromkeys(subject.index.get_level_values("subject"))), ["s1", "s2"])
        self.assertTrue(root.index.identical(self.every.index))
        # they lie between the recordings and the root
        self.assertGreater(np.abs(subject.to_numpy() - self.subject.to_numpy()).max(), 1e-3)
        self.assertGreater(np.abs(root.to_numpy() - self.every.to_numpy()).max(), 1e-3)
        # the limits: recordings tied to their subject, subjects free,
        # gives the templates of Group(subject); everything tied gives
        # those of "all" at the root
        tied = self._fit(("subject",), (np.inf, 0.0))
        self.assertTrue(tied.group_templates[0].index.identical(self.subject.index))
        np.testing.assert_allclose(
            tied.group_templates[0].to_numpy(), self.subject.to_numpy(), atol=1e-6 * scale
        )
        full = self._fit(("subject",), np.inf)
        for group in full.group_templates:
            for key, value in group.groupby(level=["event_id", "offset"]):
                self.assertLess(np.abs(value.to_numpy() - self.every.loc[key]).max(), 1e-6 * scale)
        # nested levels, from the recording upwards; the root alone
        # without levels
        nested = self._fit([("subject", "label"), ("subject",)], (30.0, 10.0, 100.0))
        self.assertEqual(
            [list(group.index.names) for group in nested.group_templates],
            [["subject", "label", "event_id", "offset"], ["subject", "event_id", "offset"],
             ["event_id", "offset"]],
        )
        site = nested.group_templates[0].index.droplevel(["event_id", "offset"]).unique()
        self.assertEqual(list(site), sorted({(key[0], key[4]) for key in RECORDINGS}))
        alone = self._fit((), (30.0,))
        self.assertEqual(len(alone.group_templates), 1)
        self.assertTrue(alone.group_templates[0].index.identical(self.every.index))
        # the other poolings have none
        self.assertIsNone(self.rec_fit.group_templates)
        self.assertIsNone(_all(self.data, self.events).group_templates)
        self.assertIsNone(_group(self.data, self.events, ("subject",)).group_templates)


# A window per event type: that of type a starts before the onset, that
# of type b after it; both hold the whole response of their type.
WINDOWS = {"a": (-0.5, 3.5), "b": (0.0, 3.0)}


def _dense_templates(data, events, windows):
    """Templates of all recordings pooled, by dense least squares.

    The design has a column per event type and offset of the window of
    that type, and a constant per recording.
    """
    recordings = list(dict.fromkeys(_recording(data.index)))
    columns = [
        (name, offset)
        for name in sorted(windows)
        for offset in range(*np.round(np.array(windows[name]) * FS).astype(int))
    ]
    blocks, ys = [], []
    for r, recording in enumerate(recordings):
        y = data.xs(recording, level=list(LEVELS)).iloc[:, 0].to_numpy()
        ev = events.xs(recording, level=list(LEVELS))
        samples = np.rint(ev.index.get_level_values("onset").total_seconds().to_numpy() * FS).astype(int)
        ids = ev.index.get_level_values("event_id")
        X = np.zeros((y.size, len(columns) + len(recordings)))
        for j, (name, offset) in enumerate(columns):
            at = samples[ids == name] + offset
            at = at[(at >= 0) & (at < y.size)]
            np.add.at(X[:, j], at, 1.0)
        X[:, len(columns) + r] = 1.0
        blocks.append(X)
        ys.append(y)
    beta = np.linalg.lstsq(np.vstack(blocks), np.concatenate(ys), rcond=None)[0]
    index = pd.MultiIndex.from_tuples(
        [(name, offset / FS) for name, offset in columns], names=("event_id", "offset")
    )
    return pd.Series(beta[: len(columns)], index=index, name="template").sort_index()


class WindowPerTypeTests(unittest.TestCase):
    """build_templates and two_level_fit with a window per event type."""

    @classmethod
    def setUpClass(cls):
        cls.data, cls.events, cls.amp = _synthetic(
            gains={"s1": 1.0, "s2": 2.0}, baselines=[0.0, 1.0, -2.0, 5.0], amp_sd=0.4
        )
        cls.noisy = _noisy(cls.data)

    def test_one_window_in_a_dict_is_that_window(self):
        same = {"a": WINDOW, "b": WINDOW}
        basis = templates.bspline_basis(OFFSETS, 8)
        cases = [
            ("all", {}),
            ("recording", {}),
            (Group(("subject",)), {"intercept": False}),
            ("all", {"basis": basis}),
            ("recording", {"basis": {"a": basis, "b": basis}}),
            (Shrink(penalty=30.0), {}),
            (Shrink(levels=(), penalty="cv", block_s=60.0, folds=3), {}),
        ]
        for pooling, kwargs in cases:
            with self.subTest(pooling=pooling, kwargs=sorted(kwargs)):
                one_basis = kwargs.get("basis")
                if isinstance(one_basis, dict):
                    one = dict(kwargs, basis=one_basis["a"])
                else:
                    one = kwargs
                want = build_templates(self.noisy, self.events, WINDOW, fs=FS, pooling=pooling, **one)
                got = build_templates(self.noisy, self.events, same, fs=FS, pooling=pooling, **kwargs)
                pd.testing.assert_series_equal(got.templates, want.templates, check_exact=True)
                pd.testing.assert_series_equal(got.intercepts, want.intercepts, check_exact=True)
                self.assertEqual(got.window, {"a": WINDOW, "b": WINDOW})
                self.assertEqual(got.windows, want.windows)
                for g, w in zip(got.group_templates or (), want.group_templates or ()):
                    pd.testing.assert_series_equal(g, w, check_exact=True)

    def test_is_the_dense_least_squares(self):
        fit = build_templates(self.noisy, self.events, WINDOWS, fs=FS, pooling="all", min_events=0)
        want = _dense_templates(self.noisy, self.events, WINDOWS)
        self.assertTrue(fit.templates.index.equals(want.index))
        np.testing.assert_allclose(fit.templates.to_numpy(), want.to_numpy(), rtol=1e-9, atol=1e-9)

    def test_the_offsets_of_each_type(self):
        fit = build_templates(self.data, self.events, WINDOWS, fs=FS, pooling="recording", weights=self.amp)
        self.assertEqual(fit.window, WINDOWS)
        self.assertEqual(fit.windows, WINDOWS)
        self.assertEqual(fit.event_types, ["a", "b"])
        for name, (start, end) in WINDOWS.items():
            of_type = fit.templates.xs(name, level="event_id")
            for recording in RECORDINGS:
                offsets = of_type.xs(recording, level=list(LEVELS)).index
                np.testing.assert_array_equal(offsets, np.arange(round(start * FS), round(end * FS)) / FS)
                # the data hold the kernel of the type times the gain of
                # the subject, at the offsets OFFSETS
                gain = 2.0 if recording[0] == "s2" else 1.0
                samples = np.rint(offsets.to_numpy() * FS)
                np.testing.assert_allclose(
                    of_type.xs(recording, level=list(LEVELS)).to_numpy(),
                    np.where(np.isin(samples, OFFSETS), _kernel(samples, name, gain), 0.0),
                    atol=1e-8,
                )
        # one window: every type the same
        fit = build_templates(self.data, self.events, WINDOW, fs=FS, pooling="all")
        self.assertEqual(fit.window, WINDOW)
        self.assertEqual(fit.windows, {"a": WINDOW, "b": WINDOW})

    def test_the_statistics_hold_the_columns_of_each_window(self):
        data, events = _solver_form(self.noisy, self.events)
        stats = TS.template_statistics(data, events, WINDOWS)
        np.testing.assert_array_equal(stats.offsets, np.arange(-5, 35))
        self.assertEqual(stats.in_window.shape, (2, 40))
        np.testing.assert_array_equal(stats.in_window.sum(axis=1), [40, 30])
        np.testing.assert_array_equal(stats.col_type, np.repeat([0, 1], [40, 30]))
        self.assertEqual(stats.A.shape[1:], (71, 71))
        # nothing is counted outside the window of a type
        self.assertTrue((stats.counts[:, 1, :5] == 0).all())
        self.assertTrue((stats.counts[:, 1, 5:] > 0).any())
        np.testing.assert_array_equal(stats.type_offsets(1), np.arange(0, 30))
        self.assertEqual(stats.transform().shape, (71, 71))
        with self.assertRaisesRegex(ValueError, "window per event type"):
            stats.project(templates.bspline_basis(stats.offsets, 6))
        # the statistics of one window, as before
        one = TS.template_statistics(data, events, {"a": WINDOW, "b": WINDOW})
        self.assertIsNone(one.in_window)
        np.testing.assert_array_equal(one.A, TS.template_statistics(data, events, WINDOW).A)

    def test_types_without_a_window(self):
        with self.assertLogs("behapy.templates", "WARNING") as logs:
            fit = build_templates(self.data, self.events, {"a": WINDOWS["a"]}, fs=FS, pooling="all")
        self.assertIn("['b']", "".join(logs.output))
        self.assertEqual(fit.event_types, ["a"])
        self.assertEqual(fit.window, {"a": WINDOWS["a"]})
        self.assertEqual(set(fit.templates.index.get_level_values("event_id")), {"a"})
        # as event_types=["a"] with the window of a
        want = build_templates(self.data, self.events, WINDOWS["a"], fs=FS, pooling="all", event_types=["a"])
        pd.testing.assert_series_equal(fit.templates, want.templates, check_exact=True)
        # a window for a type without events is not used
        with_c = dict(WINDOWS, c=(0.0, 1.0))
        fit = build_templates(self.data, self.events, with_c, fs=FS, pooling="all")
        self.assertEqual(fit.event_types, ["a", "b"])
        self.assertEqual(fit.window, WINDOWS)
        # a type to fit needs a window
        with self.assertRaisesRegex(ValueError, r"\['b'\].*no window"):
            build_templates(self.data, self.events, {"a": WINDOWS["a"]}, fs=FS, pooling="all", event_types=["a", "b"])
        # level 2 gives the events of a type without a template no scale
        both = two_level_fit(self.data, self.events, {"a": WINDOWS["a"]}, fs=FS, pooling="all")
        ids = both.scales.index.get_level_values("event_id")
        self.assertTrue((both.scales.loc[ids == "b", "status"] == "no_template").all())
        self.assertTrue((both.scales.loc[ids == "a", "status"] == "ok").all())

    def test_windows_that_do_not_fit(self):
        for window, message in (
            ({"a": (1.0, 0.0), "b": WINDOW}, "start < end"),
            ({"a": (0.0,), "b": WINDOW}, "start, end"),
            ({"a": "x", "b": WINDOW}, "start, end"),
            ({"a": (0.0, float("inf")), "b": WINDOW}, "start < end"),
            # less than half a sample: no offset at 10 Hz
            ({"a": (0.0, 0.04), "b": WINDOW}, "no sample offset"),
        ):
            with self.subTest(window=window), self.assertRaisesRegex(ValueError, message):
                build_templates(self.data, self.events, window, fs=FS, pooling="all")

    def test_a_basis_per_type(self):
        offsets = {name: np.arange(*np.round(np.array(w) * FS).astype(int)) for name, w in WINDOWS.items()}
        # the identity is the free fit
        identity = {name: np.eye(o.size) for name, o in offsets.items()}
        free = build_templates(self.noisy, self.events, WINDOWS, fs=FS, pooling="recording", min_events=0)
        fit = build_templates(self.noisy, self.events, WINDOWS, fs=FS, pooling="recording", min_events=0, basis=identity)
        self.assertTrue(fit.templates.index.equals(free.templates.index))
        np.testing.assert_allclose(fit.templates.to_numpy(), free.templates.to_numpy(), rtol=1e-8, atol=1e-10)
        # smooth bases: the noiseless kernels are near the span
        smooth = {name: templates.bspline_basis(o, 12) for name, o in offsets.items()}
        fit = build_templates(self.data, self.events, WINDOWS, fs=FS, pooling="all", basis=smooth)
        self.assertEqual(fit.templates.groupby("event_id").size().to_dict(), {"a": 40, "b": 30})
        # one array for every type does not fit a window per type
        with self.assertRaisesRegex(ValueError, "dict with one array per event type"):
            build_templates(self.data, self.events, WINDOWS, fs=FS, pooling="all", basis=smooth["a"])
        # the bases may differ in their number of functions
        fewer = dict(smooth, b=templates.bspline_basis(offsets["b"], 6))
        fit = build_templates(self.data, self.events, WINDOWS, fs=FS, pooling="all", basis=fewer)
        self.assertEqual(fit.templates.groupby("event_id").size().to_dict(), {"a": 40, "b": 30})
        np.testing.assert_allclose(
            fit.templates.xs("b", level="event_id").to_numpy(),
            fewer["b"] @ np.linalg.lstsq(fewer["b"], fit.templates.xs("b", level="event_id").to_numpy(), rcond=None)[0],
            atol=1e-10,
        )
        with self.assertRaisesRegex(ValueError, "for 30 offsets"):
            build_templates(self.data, self.events, WINDOWS, fs=FS, pooling="all", basis={"a": smooth["a"], "b": smooth["a"]})
        # a type missing from the dict has no basis (see BasisNoneTests)
        missing = build_templates(self.data, self.events, WINDOWS, fs=FS, pooling="all", basis={"a": smooth["a"]})
        given = build_templates(self.data, self.events, WINDOWS, fs=FS, pooling="all", basis={"a": smooth["a"], "b": np.eye(30)})
        pd.testing.assert_series_equal(missing.templates, given.templates, check_exact=True)

    def test_shrink(self):
        free = build_templates(self.noisy, self.events, WINDOWS, fs=FS, pooling="recording", min_events=0)
        pooled = build_templates(self.noisy, self.events, WINDOWS, fs=FS, pooling="all", min_events=0)
        loose = build_templates(self.noisy, self.events, WINDOWS, fs=FS, pooling=Shrink(levels=(), penalty=0.0))
        self.assertTrue(loose.templates.index.equals(free.templates.index))
        np.testing.assert_allclose(loose.templates.to_numpy(), free.templates.to_numpy(), atol=1e-8)
        tied = build_templates(self.noisy, self.events, WINDOWS, fs=FS, pooling=Shrink(levels=(), penalty=np.inf))
        root = tied.group_templates[-1]
        self.assertTrue(root.index.equals(pooled.templates.index))
        np.testing.assert_allclose(root.to_numpy(), pooled.templates.to_numpy(), atol=1e-6)
        # the penalties chosen by cross-validation; every level has the
        # offsets of each type's window
        cv = build_templates(
            self.noisy, self.events, WINDOWS, fs=FS, pooling=Shrink(penalty="cv", block_s=60.0, folds=3)
        )
        self.assertEqual(cv.window, WINDOWS)
        self.assertEqual(len(cv.penalties), 2)
        for series in (cv.templates, *cv.group_templates):
            offsets = series.index.to_frame(index=False).groupby("event_id")["offset"]
            self.assertEqual(offsets.nunique().to_dict(), {"a": 40, "b": 30})
            self.assertEqual(offsets.min().to_dict(), {"a": -0.5, "b": 0.0})

    def test_two_level_fit(self):
        both = two_level_fit(self.data, self.events, WINDOWS, fs=FS, pooling=Group(("subject",)), weights=self.amp)
        self.assertEqual(both.fit.window, WINDOWS)
        # the data hold the kernels times the amplitudes, within the windows
        np.testing.assert_allclose(both.scales["scale"].to_numpy(), self.amp.to_numpy(), rtol=1e-6, atol=1e-6)
        scales = fit_event_scales(self.data, self.events, both.fit, fs=FS)
        pd.testing.assert_frame_equal(both.scales, scales, check_exact=True)

    def test_events_without_any(self):
        no_events = self.events.iloc[:0]
        fit = build_templates(self.data, no_events, WINDOWS, fs=FS, pooling="all")
        self.assertEqual(len(fit.templates), 0)
        self.assertEqual(fit.event_types, [])
        self.assertEqual(fit.window, {})


class TwoLevelFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.events, cls.amp = _synthetic(
            gains={"s1": 1.0, "s2": 2.0}, baselines=[0.0, 1.0, -2.0, 5.0], amp_sd=0.4
        )
        cls.noisy = _noisy(cls.data)

    def test_fs_and_pooling_have_no_default(self):
        with self.assertRaisesRegex(TypeError, "fs"):
            two_level_fit(self.data, self.events, WINDOW, pooling="all")
        with self.assertRaisesRegex(TypeError, "pooling"):
            two_level_fit(self.data, self.events, WINDOW, fs=FS, per_event=False)
        with self.assertRaises(TypeError):
            two_level_fit(self.data, self.events, WINDOW, "all", fs=FS)
        with self.assertRaisesRegex(ValueError, POOLING_ERROR):
            two_level_fit(self.data, self.events, WINDOW, fs=FS, pooling="subject")

    def test_both_levels(self):
        group = Group(("subject",))
        both = two_level_fit(self.data, self.events, WINDOW, fs=FS, pooling=group, weights=self.amp)
        self.assertIsInstance(both, TwoLevelFit)
        self.assertIsInstance(both.fit, TemplateFit)
        fit = build_templates(self.data, self.events, WINDOW, fs=FS, pooling=group, weights=self.amp)
        pd.testing.assert_series_equal(both.fit.templates, fit.templates, check_exact=True)
        pd.testing.assert_series_equal(both.fit.intercepts, fit.intercepts, check_exact=True)
        self.assertEqual(both.fit.pooling, fit.pooling)
        scales = fit_event_scales(self.data, self.events, fit, fs=FS)
        pd.testing.assert_frame_equal(both.scales, scales, check_exact=True)
        self.assertIsNone(both.fit.penalties)
        self.assertIsNone(both.fit.cv_error)
        # the data hold the kernels times the amplitudes
        np.testing.assert_allclose(both.scales["scale"].to_numpy(), self.amp.to_numpy(), rtol=1e-6, atol=1e-6)
        # per_event=True is the default
        explicit = two_level_fit(
            self.data, self.events, WINDOW, fs=FS, pooling=group, per_event=True, weights=self.amp
        )
        pd.testing.assert_frame_equal(explicit.scales, both.scales, check_exact=True)
        # the result has three fields, and records that the scales were
        # held at zero or above
        self.assertEqual(sorted(vars(both)), ["fit", "non_negative", "scales"])
        self.assertIs(both.non_negative, True)

    def test_non_negative(self):
        noisy = _noisy(self.data, sd=2.0)
        free = two_level_fit(noisy, self.events, WINDOW, fs=FS, pooling="all", non_negative=False)
        self.assertIs(free.non_negative, False)
        pd.testing.assert_frame_equal(
            free.scales, fit_event_scales(noisy, self.events, free.fit, fs=FS, non_negative=False), check_exact=True
        )
        self.assertGreater((free.scales["scale"] < 0).sum(), 0)
        held = two_level_fit(noisy, self.events, WINDOW, fs=FS, pooling="all")
        self.assertIs(held.non_negative, True)
        pd.testing.assert_frame_equal(
            held.scales, fit_event_scales(noisy, self.events, held.fit, fs=FS), check_exact=True
        )
        self.assertTrue((held.scales["scale"] >= 0).all())
        # without level 2, nothing to record
        self.assertIsNone(two_level_fit(noisy, self.events, WINDOW, fs=FS, pooling="all", per_event=False).non_negative)
        with self.assertRaisesRegex(TypeError, "non_negative must be True or False"):
            two_level_fit(noisy, self.events, WINDOW, fs=FS, pooling="all", non_negative=None)

    def test_templates_only(self):
        both = two_level_fit(self.data, self.events, WINDOW, fs=FS, pooling="all", per_event=False)
        self.assertIsNone(both.scales)
        pd.testing.assert_series_equal(both.fit.templates, _all(self.data, self.events).templates, check_exact=True)

    def test_shrink(self):
        shrink = Shrink(("subject",), (30.0, 100.0))
        both = two_level_fit(self.noisy, self.events, WINDOW, fs=FS, pooling=shrink)
        fit = build_templates(self.noisy, self.events, WINDOW, fs=FS, pooling=shrink)
        pd.testing.assert_series_equal(both.fit.templates, fit.templates, check_exact=True)
        self.assertEqual(both.fit.penalties, [[30.0, 30.0], [100.0, 100.0]])
        self.assertIsNone(both.fit.cv_error)
        # every recording has templates of its own, so every event a scale
        self.assertTrue(both.scales.index.equals(self.events.index))
        self.assertTrue((both.scales["status"] == "ok").all())
        chosen = two_level_fit(
            self.noisy, self.events, WINDOW, fs=FS, pooling=Shrink(("subject",), "cv", 100.0, 3), per_event=False
        )
        self.assertIsNone(chosen.scales)
        self.assertEqual(len(chosen.fit.penalties), 2)
        self.assertIsInstance(chosen.fit.cv_error, float)

    def test_rejected_samples_at_both_levels(self):
        mask = np.zeros(len(self.data), dtype=bool)
        mask[1000:1400] = True
        with_nan = _with_nan(self.data, mask)
        both = two_level_fit(with_nan, self.events, WINDOW, fs=FS, pooling="all")
        fit = _all(with_nan, self.events)
        pd.testing.assert_series_equal(both.fit.templates, fit.templates, check_exact=True)
        pd.testing.assert_frame_equal(
            both.scales, fit_event_scales(with_nan, self.events, fit, fs=FS), check_exact=True
        )
        self.assertGreater((both.scales["status"] == "no_valid_samples").sum(), 0)

    def test_other_arguments(self):
        with self.assertRaisesRegex(TypeError, "per_event must be True or False"):
            two_level_fit(self.data, self.events, WINDOW, fs=FS, pooling="all", per_event=None)
        with self.assertRaisesRegex(TypeError, "per_event must be True or False"):
            two_level_fit(self.data, self.events, WINDOW, fs=FS, pooling="all", per_event=("subject",))
        # arguments that build_templates does not have, or no longer has
        for name in ("data_fit", "levels", "penalty", "valid", "event_scales", "cv_block_s", "cv_folds"):
            with self.subTest(name=name), self.assertRaises(TypeError):
                two_level_fit(self.data, self.events, WINDOW, fs=FS, pooling="all", **{name: None})
        # those it has are passed on
        both = two_level_fit(
            self.data, self.events, WINDOW, fs=FS, pooling="all", event_types=["a"], min_events=0, intercept=True
        )
        self.assertEqual(both.fit.event_types, ["a"])
        status = both.scales["status"]
        event_id = both.scales.index.get_level_values("event_id")
        self.assertTrue((status[event_id == "b"] == "no_template").all())
        self.assertTrue((status[event_id == "a"] == "ok").all())


class ProgressTests(unittest.TestCase):
    """The progress of build_templates, fit_event_scales and two_level_fit."""

    @classmethod
    def setUpClass(cls):
        cls.data, cls.events, _ = _synthetic()
        cls.keys = [tuple(rec) for rec in RECORDINGS]

    @staticmethod
    def _with_calls(call):
        """The result of ``call(progress)`` and the calls of progress."""
        calls = []
        result = call(lambda done, total, recording: calls.append((done, total, recording)))
        return result, calls

    def test_build_templates(self):
        for pooling in ("all", "recording", Group(("subject",))):
            with self.subTest(pooling=pooling):
                fit, calls = self._with_calls(
                    lambda progress: build_templates(
                        self.data, self.events, WINDOW, fs=FS, pooling=pooling,
                        progress=progress,
                    )
                )
                self.assertEqual(calls, [(i + 1, 4, key) for i, key in enumerate(self.keys)])
                plain = build_templates(self.data, self.events, WINDOW, fs=FS, pooling=pooling)
                pd.testing.assert_series_equal(fit.templates, plain.templates, check_exact=True)

    def test_shrink_counts_the_recordings_of_each_time_block(self):
        # 600 s in blocks of 300 s: two blocks
        pooling = Shrink(("subject",), (30.0, 100.0), block_s=300.0)
        fit, calls = self._with_calls(
            lambda progress: build_templates(
                self.data, self.events, WINDOW, fs=FS, pooling=pooling, progress=progress
            )
        )
        self.assertEqual(
            calls, [(i + 1, 8, key) for i, key in enumerate(self.keys + self.keys)]
        )
        plain = build_templates(self.data, self.events, WINDOW, fs=FS, pooling=pooling)
        pd.testing.assert_series_equal(fit.templates, plain.templates, check_exact=True)

    def test_shrink_counts_the_fits_of_the_penalty_search(self):
        pooling = Shrink(("subject",), penalty="cv", block_s=300.0, folds=2)
        fit, calls = self._with_calls(
            lambda progress: build_templates(
                self.data, self.events, WINDOW, fs=FS, pooling=pooling, progress=progress
            )
        )
        # the statistics of the recordings in each block, then the search
        self.assertEqual(
            calls[:8], [(i + 1, 8, key) for i, key in enumerate(self.keys + self.keys)]
        )
        search = calls[8:]
        edges, types = 2, len(fit.event_types)
        total = 1 + 2 * edges * types * len(PL.DEFAULT_GRID)
        self.assertEqual(search, [(i + 1, total, "penalty search") for i in range(len(search))])
        # one round at least, two at most
        self.assertGreaterEqual(len(search), 1 + edges * types * len(PL.DEFAULT_GRID))
        plain = build_templates(self.data, self.events, WINDOW, fs=FS, pooling=pooling)
        pd.testing.assert_series_equal(fit.templates, plain.templates, check_exact=True)
        self.assertEqual(fit.penalties, plain.penalties)

    def test_fit_event_scales_and_two_level_fit(self):
        fit = _rec(self.data, self.events)
        scales, calls = self._with_calls(
            lambda progress: fit_event_scales(
                self.data, self.events, fit, fs=FS, progress=progress
            )
        )
        once = [(i + 1, 4, key) for i, key in enumerate(self.keys)]
        self.assertEqual(calls, once)
        pd.testing.assert_frame_equal(
            scales, fit_event_scales(self.data, self.events, fit, fs=FS), check_exact=True
        )
        # both levels count the recordings, one after the other
        both, calls = self._with_calls(
            lambda progress: two_level_fit(
                self.data, self.events, WINDOW, fs=FS, pooling="recording", progress=progress
            )
        )
        self.assertEqual(calls, once + once)
        pd.testing.assert_frame_equal(both.scales, scales, check_exact=True)

    def test_an_exception_ends_the_call_and_a_value_that_cannot_be_called_raises(self):
        class Stop(Exception):
            pass

        def stop(done, total, recording):
            if done == 2:
                raise Stop

        calls = {
            "build_templates": lambda progress: _rec(self.data, self.events, progress=progress),
            "fit_event_scales": lambda progress: fit_event_scales(
                self.data, self.events, _all(self.data, self.events), fs=FS, progress=progress
            ),
            "two_level_fit": lambda progress: two_level_fit(
                self.data, self.events, WINDOW, fs=FS, pooling="all", progress=progress
            ),
        }
        for name, call in calls.items():
            with self.subTest(call=name):
                with self.assertRaises(Stop):
                    call(stop)
                with self.assertRaisesRegex(TypeError, "progress"):
                    call("bar")


class EventWeightsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.events, cls.amp = _synthetic(amp_sd=0.4)

    def test_copies_with_weights(self):
        event_id = self.events.index.get_level_values("event_id")
        x = pd.Series(np.where(event_id == "b", np.arange(len(self.events), dtype=float), np.nan), index=self.events.index)
        events, weights = event_weights(self.events, {"b_x": ("b", x), "a_again": ("a", None)})
        self.assertEqual(list(events.index.names), EVENT_LEVELS)
        self.assertEqual(list(events.columns), list(self.events.columns))
        self.assertTrue(weights.index.equals(events.index))
        new_id = events.index.get_level_values("event_id")
        self.assertEqual((new_id == "b_x").sum(), (event_id == "b").sum())
        self.assertEqual((new_id == "a_again").sum(), (event_id == "a").sum())
        self.assertEqual(len(events), 2 * len(self.events))
        # 1 for the events that were given and for a copy without weights
        self.assertTrue((weights[np.isin(new_id, ["a", "b", "a_again"])] == 1.0).all())
        np.testing.assert_array_equal(weights[new_id == "b_x"].to_numpy(), x[event_id == "b"].to_numpy())
        # ordered by the recording and the onset, a copy after its original
        self.assertEqual(list(dict.fromkeys(_recording(events.index))), RECORDINGS)
        one = events.loc[RECORDINGS[0]]
        self.assertTrue(one.index.get_level_values("onset").is_monotonic_increasing)
        self.assertIn(list(one.index.get_level_values("event_id")[:2]), (["a", "a_again"], ["b", "b_x"]))
        # the given events are not changed
        self.assertEqual(sorted(event_id.unique()), ["a", "b"])
        # it is the function of behapy.templates.pooling on the events
        # with event_id as a column
        want_events, want_weights = PL.event_weights(
            self.events.reset_index("event_id"), {"b_x": ("b", x), "a_again": ("a", None)}
        )
        pd.testing.assert_frame_equal(events, want_events.set_index("event_id", append=True))
        np.testing.assert_array_equal(weights.to_numpy(), want_weights.to_numpy())
        with self.assertRaisesRegex(ValueError, "event_id as an index level"):
            event_weights(self.events.reset_index("event_id"), {"b_x": ("b", x)})

    def test_the_new_type_gets_a_template(self):
        # The response to an event of type "b" is its amplitude times
        # the kernel: 1 times the kernel for the event itself, and
        # (amplitude - 1) times the kernel as the modulation.
        events, weights = event_weights(self.events, {"b_amp": ("b", self.amp - 1.0)})
        a_weights = pd.Series(
            np.where(events.index.get_level_values("event_id") == "a", self.amp.reindex(events.index), 1.0),
            index=events.index,
        )
        fit = _all(self.data, events, weights=weights * a_weights.fillna(1.0))
        self.assertEqual(fit.event_types, ["a", "b", "b_amp"])
        for eid in ("b", "b_amp"):
            np.testing.assert_allclose(fit.templates.loc[eid].to_numpy(), _kernel(OFFSETS, "b"), atol=1e-6)


class PortAdapterTests(unittest.TestCase):
    """The adapters of tests/port_api.py pass the calls of the port
    tests on to the package: ``valid`` as NaN in the data,
    ``event_scales`` as ``weights``, and the names of the solvers put
    back on the result."""

    @classmethod
    def setUpClass(cls):
        import port_api

        cls.api = port_api
        data, cls.new_events, cls.amp = _synthetic(gains={"s1": 1.0, "s2": 2.0}, amp_sd=0.4)
        cls.new_data = _noisy(data)
        cls.data, cls.events = _solver_form(cls.new_data, cls.new_events)
        mask = np.zeros(len(data), dtype=bool)
        mask[500:900] = True
        mask[7000:7050] = True
        cls.valid = pd.Series(~mask, index=data.index)
        cls.masked = _with_nan(cls.new_data, mask)

    def _solver_names(self, series):
        return series.rename_axis(index={"event_id": "event"}).rename("beta")

    def test_valid_is_nan_in_the_data(self):
        for pooling, args, own in (
            ("recording", (), "recording"),
            ("group", (("subject",),), Group(("subject",))),
            ("shrink", (("subject",), (30.0, 100.0)), Shrink(("subject",), (30.0, 100.0))),
        ):
            with self.subTest(pooling=pooling):
                got = self.api.build_templates(self.data, self.events, WINDOW, pooling, *args, valid=self.valid)
                want = build_templates(self.masked, self.new_events, WINDOW, fs=FS, pooling=own)
                pd.testing.assert_series_equal(
                    got, self._solver_names(want.templates), check_exact=True, check_names=True
                )
                plain = self.api.build_templates(self.data, self.events, WINDOW, pooling, *args)
                self.assertTrue(plain.index.equals(got.index))
                self.assertGreater(np.abs(plain.to_numpy() - got.to_numpy()).max(), 1e-6)
                if pooling == "shrink":
                    self.assertEqual(got.attrs["penalties"], want.penalties)
                    self.assertEqual(got.attrs["event_types"], want.event_types)
                    self.assertEqual(got.attrs["levels"], want.pooling.levels)
        # the caller's data are not changed
        self.assertFalse(self.data["dff"].isna().any())

    def test_valid_in_the_event_scales(self):
        tpl = self.api.build_templates(self.data, self.events, WINDOW, "group", ("subject",))
        got = self.api.fit_templates(self.data, self.events, tpl, valid=self.valid)
        fit = build_templates(self.new_data, self.new_events, WINDOW, fs=FS, pooling=Group(("subject",)))
        # the reference code does not constrain the scales
        want = fit_event_scales(self.masked, self.new_events, fit, fs=FS, non_negative=False)
        pd.testing.assert_frame_equal(got, want.reset_index("event_id"), check_exact=True)
        plain = self.api.fit_templates(self.data, self.events, tpl)
        self.assertFalse(plain["n_samples"].equals(got["n_samples"]))

    def test_event_scales_are_the_weights(self):
        scales = pd.Series(self.amp.to_numpy(), index=self.events.index)
        got = self.api.build_templates(self.data, self.events, WINDOW, "all", event_scales=scales)
        want = _all(self.new_data, self.new_events, weights=self.amp)
        pd.testing.assert_series_equal(got, self._solver_names(want.templates), check_exact=True)
        plain = self.api.build_templates(self.data, self.events, WINDOW, "all")
        self.assertGreater(np.abs(plain.to_numpy() - got.to_numpy()).max(), 1e-6)


class NamesTests(unittest.TestCase):
    def test_names_of_the_package(self):
        self.assertEqual(
            sorted(templates.__all__),
            sorted([
                "build_templates", "fit_event_scales", "two_level_fit", "event_weights",
                "TemplateFit", "TwoLevelFit", "Group", "Shrink",
                "bspline_basis", "raised_cosine_basis", "break_basis", "POOLING", "DEFAULT_LEVELS",
            ]),
        )
        for name in templates.__all__:
            self.assertTrue(hasattr(templates, name), name)
        # the solvers are reached under the names of their modules
        for name in (
            "BlockCV", "BlockStatistics", "TemplateSolution", "TemplateStatistics", "block_statistics",
            "choose_lambdas", "profile_intercept", "solve_hierarchy", "solve_templates",
            "template_statistics", "templates_series", "tree_from_levels", "fit_templates",
        ):
            self.assertFalse(hasattr(templates, name), name)
        self.assertIsNot(templates.fit_event_scales, TS.fit_event_scales)
        self.assertIsNot(templates.event_weights, PL.event_weights)
        self.assertIs(templates.bspline_basis, TS.bspline_basis)

    def test_behapy_events_has_no_template_function(self):
        from behapy import events

        self.assertFalse(hasattr(events, "build_templates"))
        self.assertFalse(hasattr(events, "fit_templates"))


class BasisNoneTests(unittest.TestCase):
    """None for an event type in a basis dict: one free value per offset."""

    @classmethod
    def setUpClass(cls):
        cls.data, cls.events, cls.amp = _synthetic(
            gains={"s1": 1.0, "s2": 2.0}, baselines=[0.0, 1.0, -2.0, 5.0], amp_sd=0.4
        )
        cls.noisy = _noisy(cls.data)
        cls.offsets = {
            name: np.arange(*np.round(np.array(w) * FS).astype(int)) for name, w in WINDOWS.items()
        }

    def _fit(self, window, pooling, basis, **kwargs):
        return build_templates(self.noisy, self.events, window, fs=FS, pooling=pooling, basis=basis, **kwargs)

    def test_none_is_the_identity(self):
        a = templates.break_basis(self.offsets["a"], 12, (0.0,))
        for pooling in ("all", "recording", Group(("subject",))):
            for min_events in (10, 0):
                with self.subTest(pooling=pooling, min_events=min_events):
                    want = self._fit(WINDOWS, pooling, {"a": a, "b": np.eye(30)}, min_events=min_events)
                    for basis in ({"a": a, "b": None}, {"a": a}):
                        got = self._fit(WINDOWS, pooling, basis, min_events=min_events)
                        self.assertTrue(got.templates.index.equals(want.templates.index))
                        np.testing.assert_allclose(
                            got.templates.to_numpy(), want.templates.to_numpy(), rtol=1e-10, atol=0
                        )
                        np.testing.assert_allclose(
                            got.intercepts.to_numpy(), want.intercepts.to_numpy(), rtol=1e-10, atol=0
                        )
        # with one window for every type
        a = templates.bspline_basis(OFFSETS, 12)
        want = self._fit(WINDOW, "all", {"a": a, "b": np.eye(OFFSETS.size)})
        for basis in ({"a": a, "b": None}, {"a": a}):
            got = self._fit(WINDOW, "all", basis)
            np.testing.assert_allclose(got.templates.to_numpy(), want.templates.to_numpy(), rtol=1e-10, atol=0)

    def test_a_dict_of_none_is_no_basis(self):
        cases = [
            (WINDOWS, "all", {}),
            (WINDOWS, "recording", {"min_events": 50}),
            (WINDOW, Group(("subject",)), {}),
            (WINDOWS, Shrink(levels=("subject",), penalty=(30.0, 100.0)), {}),
        ]
        for window, pooling, kwargs in cases:
            want = self._fit(window, pooling, None, **kwargs)
            for basis in ({"a": None, "b": None}, {"a": None}, {}):
                with self.subTest(window=window, pooling=pooling, basis=basis):
                    got = self._fit(window, pooling, basis, **kwargs)
                    pd.testing.assert_series_equal(got.templates, want.templates, check_exact=True)
                    pd.testing.assert_series_equal(got.intercepts, want.intercepts, check_exact=True)
        # with Shrink, None is the identity as well
        a = templates.bspline_basis(self.offsets["a"], 12)
        shrink = Shrink(levels=("subject",), penalty=(30.0, 100.0))
        want = self._fit(WINDOWS, shrink, {"a": a, "b": np.eye(30)})
        for basis in ({"a": a, "b": None}, {"a": a}):
            got = self._fit(WINDOWS, shrink, basis)
            self.assertTrue(got.templates.index.equals(want.templates.index))
            np.testing.assert_allclose(got.templates.to_numpy(), want.templates.to_numpy(), rtol=1e-8, atol=1e-12)

    def test_one_array_for_every_type_is_unchanged(self):
        basis = templates.bspline_basis(OFFSETS, 12)
        want = self._fit(WINDOW, "all", {"a": basis, "b": basis})
        got = self._fit(WINDOW, "all", basis)
        pd.testing.assert_series_equal(got.templates, want.templates, check_exact=True)

    def test_the_statistics(self):
        a = templates.break_basis(self.offsets["a"], 12, (0.0,))
        data = self.noisy.copy()
        data.attrs["fs"] = FS
        events = self.events.reset_index("event_id")
        stats = TS.template_statistics(data, events, WINDOWS, basis={"a": a, "b": None})
        self.assertEqual([B.shape for B in stats.basis], [(40, 12), (30, 30)])
        np.testing.assert_array_equal(stats.basis[1], np.eye(30))
        np.testing.assert_array_equal(stats.col_type, np.repeat([0, 1], [12, 30]))
        self.assertIsNone(TS.template_statistics(data, events, WINDOWS, basis={"a": None}).basis)
        with self.assertRaisesRegex(ValueError, "for 30 offsets"):
            TS.template_statistics(data, events, WINDOWS, basis={"a": None, "b": a})


def _example_code(root):
    """The statements of examples/analyse.py, to run on a dataset at ``root``.

    The statements that import or call seaborn are left out, and the
    root of the dataset is replaced. Returns the code and the number of
    statements that were left out.
    """
    tree = ast.parse(EXAMPLE.read_text(encoding="utf-8"))
    body, left_out = [], 0
    for node in tree.body:
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        seaborn = isinstance(node, ast.Import) and any(a.name == "seaborn" for a in node.names)
        if seaborn or "sns" in names:
            left_out += 1
            continue
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["BIDSROOT"]:
            node.value = ast.Constant(str(root))
        body.append(node)
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    return compile(module, str(EXAMPLE), "exec"), left_out


def _write_derivative(root, name, channel, response=0.05):
    """A derivative of two recordings as ``preprocess`` stores it.

    The recordings are those of one site of each of two subjects, RDMS
    and LDMS. Each has a signal channel named ``channel`` and an
    isosbestic control, 900 s at 10 Hz, and events of the types ``rlp``,
    ``llp``, ``mag``, ``pel`` and ``suc``. The signal answers each
    ``rlp`` with ``response`` times a kernel that peaks 0.5 s after the
    onset. The raw recording goes to ``rawdata/`` as ``tdt2bids``
    writes it, one file per channel, with a rejections file without
    intervals and its events file, and ``Dataset.preprocess`` normalises
    it with ``detrend`` into ``derivatives/<name>/``. Returns the number
    of ``rlp`` events per subject.
    """
    # imported here, so that the other tests of this file need only
    # behapy.templates
    from intervaltree import IntervalTree

    from behapy.dataset import Dataset, PreprocessStatus, RecordingId

    root = Path(root)
    dataset = Dataset(root)
    (root / "etc").mkdir()
    with open(root / "etc" / "preprocess.json", "w") as file:
        json.dump({"downsample_factor": 1, "normalisation": {"isosbestic": "detrend"}}, file)
    rng = np.random.default_rng(0)
    fs, duration = 10.0, 900.0
    n = int(duration * fs)
    t = np.arange(n) / fs
    k_t = np.arange(int(2 * fs)) / fs
    kernel = (k_t / 0.5) ** 3 * np.exp(3 * (1 - k_t / 0.5))
    counts = {}
    for subject, label in (("m1", "RDMS"), ("m2", "LDMS")):
        rec = f"sub-{subject}_ses-d1_task-RR5_run-1"
        onsets, ids = [], []
        for event_id, number in (("rlp", 150), ("llp", 120), ("mag", 100), ("pel", 40), ("suc", 40)):
            of_type = np.unique(np.round(rng.uniform(5, duration - 10, number) * fs)) / fs
            onsets.append(of_type)
            ids.append(np.full(of_type.size, event_id))
        onsets, ids = np.concatenate(onsets), np.concatenate(ids)
        order = np.argsort(onsets, kind="stable")
        onsets, ids = onsets[order], ids[order]
        counts[subject] = int((ids == "rlp").sum())
        change = np.zeros(n)
        for onset in onsets[ids == "rlp"]:
            i0 = int(round(onset * fs))
            change[i0:i0 + kernel.size] += response * kernel
        frame = pd.DataFrame(
            {
                channel: 100 * (1 + 0.3 * np.exp(-t / 300)) * (1 + change)
                * (1 + 0.002 * rng.standard_normal(n)),
                "iso": 80 * (1 + 0.2 * np.exp(-t / 400)) * (1 + 0.002 * rng.standard_normal(n)),
            },
            index=pd.Index(pd.to_timedelta(t, unit="s"), name="time"),
        )
        recording = RecordingId(subject, "d1", "RR5", "1", label)
        dataset.raw_path(recording, channel).parent.mkdir(parents=True)
        for name_, meta in (
            (channel, {"type": "signal", "reference": "iso"}),
            ("iso", {"type": "isosbestic"}),
        ):
            np.save(dataset.raw_path(recording, name_), frame[name_].to_numpy())
            with open(dataset.raw_path(recording, name_, "json"), "w") as file:
                json.dump({"fs": fs, "start_time": 0.0, **meta}, file)
        dataset.save_rejections(recording, IntervalTree())
        events = pd.DataFrame({"duration": 0.1, "event_id": ids}, index=pd.Index(onsets, name="onset"))
        events_fn = root / f"rawdata/sub-{subject}/ses-d1/{rec}_events.csv"
        events.to_csv(events_fn)
        assert dataset.preprocess(recording, name) is PreprocessStatus.WRITTEN
    return counts


class ExampleTests(unittest.TestCase):
    def test_the_example_on_a_stored_derivative(self):
        # The statements of examples/analyse.py, apart from those of
        # seaborn, are run on a derivative written by preprocess: from
        # the stored recordings and their events files to the templates
        # and the table of event scales.
        with tempfile.TemporaryDirectory() as root:
            code, left_out = _example_code(root)
            self.assertEqual(left_out, 3)
            namespace = {"__name__": "example"}
            counts = _write_derivative(root, "detrend", "dLight", response=0.05)
            exec(code, namespace)
        self.assertEqual(namespace["CHANNEL"], "dLight")
        self.assertEqual(namespace["FS"], 10.0)
        pre, signals = namespace["pre"], namespace["signals"]
        self.assertEqual(type(pre).__name__, "Derivative")
        self.assertEqual(len(pre.recordings), 2)
        self.assertEqual(list(pre.recordings["method"]), ["detrend", "detrend"])
        self.assertEqual(pre.signals, ["dLight"])
        # the dF/F of the signal in both recordings, as one Series
        self.assertIsInstance(signals, pd.Series)
        self.assertEqual(signals.name, "dff")
        self.assertEqual(list(signals.index.names), [*LEVELS, "time"])
        self.assertEqual(len(signals), 2 * 9000)
        self.assertEqual(signals.attrs, {})
        self.assertEqual(list(pre.events.index.names), EVENT_LEVELS)
        self.assertEqual(sorted(pre.events.index.get_level_values("event_id").unique()), ["llp", "mag", "pel", "rlp", "suc"])

        # the lever presses are named by the side of the site, and the
        # events found by what follows them have their own types
        events = namespace["events_of_interest"]
        self.assertEqual(list(events.index.names), EVENT_LEVELS)
        m1 = events.loc[("m1", "d1", "RR5", "1", "RDMS")].index.get_level_values("event_id").value_counts()
        m2 = events.loc[("m2", "d1", "RR5", "1", "LDMS")].index.get_level_values("event_id").value_counts()
        # the right lever is ipsilateral to RDMS and contralateral to LDMS
        self.assertEqual(m1["first_ipsilp"] + m1["chain_ipsilp"], counts["m1"])
        self.assertEqual(m2["first_contralp"] + m2["chain_contralp"], counts["m2"])
        self.assertEqual(
            sorted(events.index.get_level_values("event_id").unique()),
            sorted(sum(namespace["plot_meta"].values(), [])),
        )

        fit = namespace["fit"]
        self.assertIsInstance(fit, TemplateFit)
        self.assertEqual(fit.pooling, "recording")
        self.assertEqual(fit.fs, 10.0)
        self.assertEqual(fit.window, (-1.0, 2.0))
        self.assertEqual(
            list(fit.templates.index.names),
            ["subject", "session", "task", "run", "label", "event_id", "offset"],
        )
        self.assertTrue(np.isfinite(fit.templates.to_numpy()).all())
        # The response to a press of the right lever peaks 0.5 s after
        # the onset, at about 0.05; it is in the templates of the
        # presses that follow no other event and of those that do.
        for key, first in (
            (("m1", "d1", "RR5", "1", "RDMS"), "first_ipsilp"),
            (("m2", "d1", "RR5", "1", "LDMS"), "first_contralp"),
        ):
            one = fit.templates.loc[key + (first,)]
            self.assertEqual(len(one), 30)
            self.assertAlmostEqual(one.idxmax(), 0.5, places=9)
            self.assertAlmostEqual(one.max(), 0.05, delta=0.015)
        long = namespace["templates_long"]
        self.assertTrue({"event_id", "offset", "template", "event_type", "task"} <= set(long.columns))
        self.assertFalse(long["event_type"].isna().any())

        scales = namespace["scales"]
        self.assertTrue(scales.index.equals(events.index) or len(scales) == len(events))
        self.assertEqual(list(scales.index.names), EVENT_LEVELS)
        self.assertEqual(list(scales.columns), ["scale", "cluster", "cluster_intercept", "n_samples", "status"])
        ok = scales.loc[scales.status == "ok"]
        self.assertGreater(len(ok), 0.9 * len(scales))
        first = ok.loc[ok.index.get_level_values("event_id") == "first_ipsilp", "scale"]
        self.assertAlmostEqual(first.median(), 1.0, delta=0.3)


if __name__ == "__main__":
    unittest.main()
