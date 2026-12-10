"""The preprocessing dashboard and the viewer, without a browser.

The callbacks of the widgets are called as panel calls them, and what
they write is read back through ``Dataset``.
"""

import json
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from intervaltree import IntervalTree

from behapy import fp
from behapy.config import PreprocessConfig
from behapy.containers import Preprocessed, Raw
from behapy.dataset import Dataset, PreprocessStatus, RecordingId

try:
    import holoviews as hv
    import panel as pn

    from behapy import visuals
except ImportError:  # the dashboard needs panel and holoviews
    visuals = None

FS = 10.0
REC = RecordingId("s1", "a", "t", "1", "L")
JOINT = {
    "downsample_factor": 1,
    "normalisation": {"isosbestic": "joint"},
    "joint": {"n_starts": 1},
}


def _frame(seed=0, duration=400.0, fs=FS, step_at=None, drop=None):
    """A signal and an isosbestic control that bleach, with noise; with a
    step of both at ``step_at`` s, and both near zero in ``drop``."""
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    t = np.arange(n) / fs
    sig = 60 * (1 + 0.4 * np.exp(-t / 300)) * (1 + 0.01 * rng.standard_normal(n))
    ctl = 80 * (1 + 0.2 * np.exp(-t / 400)) * (1 + 0.01 * rng.standard_normal(n))
    if step_at is not None:
        sig[t >= step_at] *= 1.2
        ctl[t >= step_at] *= 1.2
    if drop is not None:
        dark = (t >= drop[0]) & (t < drop[1])
        sig[dark] *= 0.01
        ctl[dark] *= 0.01
    index = pd.Index(pd.to_timedelta(t, unit="s"), name="time")
    return pd.DataFrame({"sig": sig, "ctl": ctl}, index=index)


def _write_channels(root, rec, frame, start_time=0.0):
    """A raw recording stored per channel, as tdt2bids writes it."""
    dataset = Dataset(root)
    dataset.raw_path(rec, "sig").parent.mkdir(parents=True, exist_ok=True)
    for channel, meta in (
        ("sig", {"type": "signal", "reference": "ctl"}),
        ("ctl", {"type": "isosbestic"}),
    ):
        np.save(dataset.raw_path(rec, channel), frame[channel].to_numpy())
        with open(dataset.raw_path(rec, channel, "json"), "w") as f:
            json.dump({"fs": FS, "start_time": start_time, **meta}, f)


def _write_parquet(root, rec, frame, start_time=0.0):
    """A raw recording stored as one parquet file, its index in seconds."""
    fn = Dataset(root).raw_path(rec)
    fn.parent.mkdir(parents=True, exist_ok=True)
    stored = frame.copy()
    stored.index = pd.Index(fp.index_seconds(frame.index) + start_time, name="time")
    stored.to_parquet(fn)
    meta = {"fs": FS, "types": {"sig": "signal", "ctl": "isosbestic"},
            "references": {"sig": "ctl", "ctl": None}}
    with open(fn.with_suffix(".json"), "w") as f:
        json.dump(meta, f)


def _project(root, config=JOINT, rejections=((50.0, 53.0),), store=_write_channels, **frame):
    """A project of one recording; returns its Dataset."""
    dataset = Dataset(root)
    store(root, REC, _frame(**frame))
    if rejections is not None:
        dataset.save_rejections(REC, IntervalTree.from_tuples(rejections))
    (Path(root) / "etc").mkdir(exist_ok=True)
    (Path(root) / "etc" / "preprocess.json").write_text(json.dumps(config))
    return dataset


def _open(root):
    """A dashboard of the project with its first recording selected."""
    dashboard = visuals.PreprocessDashboard(root)
    dashboard.on_selection_change(SimpleNamespace(new=[0]))
    return dashboard


def _files(root):
    root = Path(root)
    return {
        fn.relative_to(root).as_posix(): fn.read_bytes()
        for fn in sorted(root.rglob("*"))
        if fn.is_file()
    }


def _elements(layout, kind):
    """The elements of one kind in the overlays of a layout, by panel."""
    return [
        [element for element in overlay if isinstance(element, kind)]
        for overlay in layout
    ]


def _panels(layout):
    """The dimension of the value axis of each panel of a layout."""
    return [overlay.get(0).vdims[0].name for overlay in layout]


def _plot_option(element, name):
    return hv.Store.lookup_options("bokeh", element, "plot").kwargs.get(name)


def _lengths(layout):
    """The number of samples of each curve of a layout."""
    return [len(curve) for panel in _elements(layout, hv.Curve) for curve in panel]


@unittest.skipIf(visuals is None, "the dashboard needs panel and holoviews")
class SelectionModeTests(unittest.TestCase):
    """A box selection and a double tap on the raw trace, in each mode."""

    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.root, True)
        self.dataset = _project(self.root)
        self.dashboard = _open(self.root)

    def test_the_three_modes(self):
        self.assertEqual(
            visuals.SELECTION_MODES, ("Reject", "Reference window", "Fixed step")
        )
        self.assertEqual(self.dashboard.selection_mode, "Reject")
        self.assertEqual(
            self.dashboard.param.selection_mode.objects, list(visuals.SELECTION_MODES)
        )

    def test_reject_adds_and_removes_an_interval(self):
        dashboard, dataset = self.dashboard, self.dataset
        # a box drawn from right to left is the same interval
        dashboard.on_box_select(130.0, 120.0)
        expected = IntervalTree.from_tuples([(50.0, 53.0), (120.0, 130.0)])
        self.assertEqual(dashboard.intervals, expected)
        self.assertEqual(dataset.load_rejections(REC), expected)
        # an overlapping box merges
        dashboard.on_box_select(125.0, 140.0)
        expected = IntervalTree.from_tuples([(50.0, 53.0), (120.0, 140.0)])
        self.assertEqual(dataset.load_rejections(REC), expected)
        # a double tap removes the interval under it, and no other
        dashboard.on_double_tap(131.0)
        self.assertEqual(dataset.load_rejections(REC), IntervalTree.from_tuples([(50.0, 53.0)]))
        dashboard.on_double_tap(300.0)
        self.assertEqual(dataset.load_rejections(REC), IntervalTree.from_tuples([(50.0, 53.0)]))
        # in this mode nothing goes to the settings of the recording
        self.assertFalse(dataset.overrides_path(REC).exists())
        # what the trace draws
        marks = dashboard.marks_overlay()
        rejected = [e for e in marks if e.group == "Rejected"][0]
        self.assertEqual([tuple(r) for r in rejected.array()], [(50.0, 53.0)])

    def test_the_intervals_are_those_that_the_file_gives_back(self):
        # pandas reads 131.20202079999999, as written, as 131.2020208; the
        # dashboard normalises with what preprocess will read
        dashboard, dataset = self.dashboard, self.dataset
        start = 131.20202079999999
        dashboard.on_box_select(start, start + 5.0)
        stored = dataset.load_rejections(REC)
        self.assertEqual(
            sorted((i.begin, i.end) for i in dashboard.intervals),
            sorted((i.begin, i.end) for i in stored),
        )
        self.assertEqual(len(stored), 2)

    def test_reference_window_sets_the_window_of_the_recording(self):
        dashboard, dataset = self.dashboard, self.dataset
        dashboard.selection_mode = "Reference window"
        dashboard.on_box_select(220.0, 100.0)
        self.assertEqual(
            dataset.load_overrides(REC), {"joint": {"reference_window": [100.0, 220.0]}}
        )
        # a second box replaces it
        dashboard.on_box_select(150.0, 250.0)
        self.assertEqual(
            dataset.load_overrides(REC), {"joint": {"reference_window": [150.0, 250.0]}}
        )
        self.assertEqual(dashboard.recording_settings.window, [150.0, 250.0])
        # a double tap does nothing in this mode, and the rejections stay
        dashboard.on_double_tap(52.0)
        self.assertEqual(dataset.load_rejections(REC), IntervalTree.from_tuples([(50.0, 53.0)]))
        window = [e for e in dashboard.marks_overlay() if e.group == "Window"][0]
        self.assertEqual([tuple(r) for r in window.array()], [(150.0, 250.0)])

    def test_fixed_step_adds_a_step_at_the_start_of_the_box(self):
        dashboard, dataset = self.dashboard, self.dataset
        dashboard.selection_mode = "Fixed step"
        dashboard.on_box_select(310.0, 300.0)
        dashboard.on_box_select(120.0, 121.0)
        self.assertEqual(dataset.load_overrides(REC), {"joint": {"fixed_steps": [120.0, 300.0]}})
        steps = [e for e in dashboard.marks_overlay() if e.group == "Steps"][0]
        self.assertEqual(list(steps.dimension_values(0)), [120.0, 300.0])
        # a double tap removes the step nearest to it
        dashboard.on_double_tap(290.0)
        self.assertEqual(dataset.load_overrides(REC), {"joint": {"fixed_steps": [120.0]}})
        # the last one removed, the recording has none ([]), not those of the project
        dashboard.on_double_tap(0.0)
        self.assertEqual(dataset.load_overrides(REC), {"joint": {"fixed_steps": []}})
        dashboard.on_double_tap(0.0)   # no step left: nothing happens
        self.assertEqual(dataset.load_overrides(REC), {"joint": {"fixed_steps": []}})
        # None takes those of the project again, and the file goes with the last setting
        dashboard.recording_settings.fixed_steps = None
        self.assertFalse(dataset.overrides_path(REC).exists())
        self.assertEqual(dataset.load_rejections(REC), IntervalTree.from_tuples([(50.0, 53.0)]))

    def test_no_recording_selected(self):
        dashboard = visuals.PreprocessDashboard(self.root)
        before = _files(self.root)
        for mode in visuals.SELECTION_MODES:
            dashboard.selection_mode = mode
            dashboard.on_box_select(10.0, 20.0)
            dashboard.on_double_tap(15.0)
            dashboard.on_reset_intervals()
            dashboard.on_find_disconnects()
            dashboard.on_add_event_bound_intervals()
        self.assertIsNone(dashboard.update_normalised())
        self.assertEqual(_files(self.root), before)


@unittest.skipIf(visuals is None, "the dashboard needs panel and holoviews")
class TraceTests(unittest.TestCase):
    """The selections as a drawn trace sends them, through its streams."""

    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.root, True)
        self.dataset = _project(self.root)
        self.dashboard = _open(self.root)
        trace = self.dashboard.plot_outliers()
        # a drawn plot follows the streams, as in the browser
        self.plot = hv.renderer("bokeh").get_plot(trace)
        self.marks = [i for i in trace.callback.inputs if isinstance(i, hv.DynamicMap)][0]

    def _drawn(self, group):
        element = [e for e in self.marks.last if e.group == group][0]
        if group == "Steps":
            return [float(x) for x in element.dimension_values(0)]
        return [tuple(float(x) for x in row) for row in element.array()]

    def test_each_selection_is_handled_once(self):
        # a setting saved from within the trace redrew the trace, which
        # handled the same selection again, without end
        dashboard, dataset = self.dashboard, self.dataset
        with (
            mock.patch.object(dashboard, "on_box_select", wraps=dashboard.on_box_select) as box,
            mock.patch.object(dashboard, "on_double_tap", wraps=dashboard.on_double_tap) as tap,
        ):
            dashboard.bounds_stream.event(bounds=(120.0, 0.0, 130.0, 1.0))
            dashboard.selection_mode = "Reference window"
            dashboard.bounds_stream.event(bounds=(150.0, 0.0, 250.0, 1.0))
            dashboard.selection_mode = "Fixed step"
            dashboard.bounds_stream.event(bounds=(300.0, 0.0, 301.0, 1.0))
            dashboard.bounds_stream.event(bounds=(320.0, 0.0, 330.0, 1.0))
            dashboard.tap_stream.event(x=325.0, y=0.0)
        self.assertEqual(box.call_count, 4)
        self.assertEqual(tap.call_count, 1)
        self.assertEqual(
            dataset.load_rejections(REC),
            IntervalTree.from_tuples([(50.0, 53.0), (120.0, 130.0)]),
        )
        self.assertEqual(
            dataset.load_overrides(REC),
            {"joint": {"reference_window": [150.0, 250.0], "fixed_steps": [300.0]}},
        )
        self.assertEqual(self._drawn("Rejected"), [(50.0, 53.0), (120.0, 130.0)])
        self.assertEqual(self._drawn("Window"), [(150.0, 250.0)])
        self.assertEqual(self._drawn("Steps"), [300.0])

    def test_a_change_elsewhere_redraws_the_marks(self):
        dashboard = self.dashboard
        dashboard.recording_settings.set_window(10.0, 20.0)
        self.assertEqual(self._drawn("Window"), [(10.0, 20.0)])
        dashboard.on_reset_intervals()
        self.assertEqual(self._drawn("Rejected"), [])

    def test_the_rejected_start_follows_the_project_and_the_recording(self):
        dashboard, dataset = self.dashboard, self.dataset
        self.assertEqual(self._drawn("Start"), [])
        # the setting of the project
        dashboard.preprocess_config.reject_start_s = 10.0
        self.assertEqual(self._drawn("Start"), [(0.0, 10.0)])
        # that of the recording wins, also when it is 0
        dashboard.recording_settings.reject_start_s = 25.0
        self.assertEqual(self._drawn("Start"), [(0.0, 25.0)])
        dashboard.recording_settings.reject_start_s = 0.0
        self.assertEqual(self._drawn("Start"), [])
        self.assertEqual(dataset.load_overrides(REC), {"reject_start_s": 0.0})
        # emptied, the recording takes the project's again
        dashboard.recording_settings.reject_start_s = None
        self.assertEqual(self._drawn("Start"), [(0.0, 10.0)])
        self.assertFalse(dataset.overrides_path(REC).exists())
        # the start is no rejected interval: the file and a double tap
        # leave it alone
        dashboard.on_double_tap(5.0)
        self.assertEqual(dataset.load_rejections(REC), IntervalTree.from_tuples([(50.0, 53.0)]))
        self.assertEqual(self._drawn("Start"), [(0.0, 10.0)])


@unittest.skipIf(visuals is None, "the dashboard needs panel and holoviews")
class RecordingSettingsTests(unittest.TestCase):
    """The reference window and the fixed steps of a recording."""

    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.root, True)
        self.dataset = _project(self.root)

    def test_written_read_back_and_merged(self):
        dataset = self.dataset
        # a file with settings of its own that the dashboard does not show
        other = {"normalisation": {"isosbestic": "sequential"}, "joint": {"n_starts": 2}}
        dataset.save_overrides(REC, other)
        dashboard = _open(self.root)
        settings = dashboard.recording_settings
        self.assertIsNone(settings.window)
        self.assertIsNone(settings.fixed_steps)
        # the widgets write as they change
        settings.reference_start = 100.0
        self.assertIn("Set both ends", settings.message)
        self.assertEqual(dataset.load_overrides(REC), other)
        settings.reference_end = 200.0
        self.assertEqual(settings.message, "")
        settings.fixed_steps = [300.0, 150.0]
        self.assertEqual(
            dataset.load_overrides(REC),
            {"normalisation": {"isosbestic": "sequential"},
             "joint": {"n_starts": 2, "reference_window": [100.0, 200.0],
                       "fixed_steps": [150.0, 300.0]}},
        )
        # a second dashboard reads them back
        again = _open(self.root).recording_settings
        self.assertEqual(again.window, [100.0, 200.0])
        self.assertEqual(again.fixed_steps, [150.0, 300.0])
        # [] is no fixed steps for this recording
        settings.fixed_steps = []
        self.assertEqual(dataset.load_overrides(REC)["joint"]["fixed_steps"], [])
        # emptied (None), each setting is removed, and the other keys stay
        settings.fixed_steps = None
        settings.param.update(reference_start=None, reference_end=None)
        self.assertEqual(dataset.load_overrides(REC), other)

    def test_the_steps_of_the_project_until_the_recording_has_its_own(self):
        config = {**JOINT, "joint": {**JOINT["joint"], "fixed_steps": [400.0]}}
        (Path(self.root) / "etc" / "preprocess.json").write_text(json.dumps(config))
        dashboard = _open(self.root)
        settings = dashboard.recording_settings
        self.assertIsNone(settings.fixed_steps)
        self.assertEqual(settings.steps, [400.0])
        steps = [e for e in dashboard.marks_overlay() if e.group == "Steps"][0]
        self.assertEqual(list(steps.dimension_values(0)), [400.0])
        # a step added starts from those of the project, which become the recording's own
        settings.add_step(120.0)
        self.assertEqual(self.dataset.load_overrides(REC), {"joint": {"fixed_steps": [120.0, 400.0]}})
        settings.add_step(120.0)   # a time it has already: nothing changes
        self.assertEqual(settings.fixed_steps, [120.0, 400.0])
        # with both removed the recording has none, not those of the project
        settings.remove_step_near(410.0)
        settings.remove_step_near(0.0)
        self.assertEqual(self.dataset.load_overrides(REC), {"joint": {"fixed_steps": []}})
        self.assertEqual(settings.steps, [])
        self.assertEqual(dashboard.recording_config().joint.fixed_steps, ())

    def test_the_start_rejected_in_one_recording(self):
        dataset = self.dataset
        other = {"downsample_factor": 1, "joint": {"n_starts": 2}}
        dataset.save_overrides(REC, other)
        settings = _open(self.root).recording_settings
        self.assertIsNone(settings.reject_start_s)
        settings.reject_start_s = 12.5
        self.assertEqual(dataset.load_overrides(REC), {**other, "reject_start_s": 12.5})
        self.assertEqual(_open(self.root).recording_settings.reject_start_s, 12.5)
        # a value that the config refuses is not written
        settings.reject_start_s = -1.0
        self.assertIn("'reject_start_s'", settings.message)
        self.assertIn("Nothing was written", settings.message)
        self.assertEqual(dataset.load_overrides(REC), {**other, "reject_start_s": 12.5})
        # emptied, it goes, and the other keys stay
        settings.reject_start_s = None
        self.assertEqual(settings.message, "")
        self.assertEqual(dataset.load_overrides(REC), other)

    def test_the_file_goes_when_nothing_is_left(self):
        dashboard = _open(self.root)
        settings = dashboard.recording_settings
        settings.set_window(10.0, 90.0)
        self.assertTrue(self.dataset.overrides_path(REC).exists())
        settings.param.update(reference_start=None, reference_end=None)
        self.assertFalse(self.dataset.overrides_path(REC).exists())

    def test_a_file_that_does_not_load_is_not_written(self):
        fn = self.dataset.overrides_path(REC)
        fn.parent.mkdir(parents=True, exist_ok=True)
        fn.write_text('{"joint": {"step": 20}}')
        before = fn.read_bytes()
        dashboard = _open(self.root)
        settings = dashboard.recording_settings
        self.assertIn(str(fn), settings.message)
        settings.set_window(10.0, 90.0)
        settings.add_step(40.0)
        self.assertIn("Nothing was written", settings.message)
        self.assertEqual(fn.read_bytes(), before)
        # and the dashboard does not normalise with the settings of the project
        with self.assertRaisesRegex(ValueError, "joint.step"):
            dashboard.update_normalised()

    def test_the_fit_names_its_reference_segment(self):
        dashboard = _open(self.root)
        settings = dashboard.recording_settings
        pre = dashboard.update_normalised()
        reference = pre.fits["sig"]["diagnostics"]["reference"]
        self.assertEqual(
            settings.automatic,
            f"sig: reference {reference['start']:.1f} to {reference['end']:.1f} s "
            "(chosen automatically)",
        )
        settings.set_window(200.0, 300.0)
        pre = dashboard.update_normalised()
        reference = pre.fits["sig"]["diagnostics"]["reference"]
        self.assertIn("(the window of this recording)", settings.automatic)
        self.assertGreaterEqual(reference["start"], 200.0)
        self.assertLessEqual(reference["end"], 300.0)


@unittest.skipIf(visuals is None, "the dashboard needs panel and holoviews")
class ButtonTests(unittest.TestCase):
    """The buttons under the table of recordings."""

    def setUp(self):
        logging.disable(logging.ERROR)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.root, True)

    def test_find_disconnects_that_raises(self):
        dataset = _project(self.root, rejections=None)
        logging.disable(logging.NOTSET)
        with mock.patch.object(visuals.fp, "find_disconnects", side_effect=RuntimeError("boom")):
            with self.assertLogs("behapy.visuals", level="WARNING") as logs:
                dashboard = _open(self.root)
            self.assertIn("boom", logs.output[0])
            self.assertIn("no rejections file is written", logs.output[0])
            # nothing is rejected and no file is written
            self.assertEqual(dashboard.intervals, IntervalTree())
            self.assertIsNone(dataset.load_rejections(REC))
            # the button keeps what is there
            dashboard.on_box_select(10.0, 20.0)
            with self.assertLogs("behapy.visuals", level="WARNING"):
                dashboard.on_find_disconnects()
        self.assertEqual(dataset.load_rejections(REC), IntervalTree.from_tuples([(10.0, 20.0)]))

    def test_reset_saves_an_empty_set(self):
        dataset = _project(self.root)
        dashboard = _open(self.root)
        dashboard.on_reset_intervals()
        self.assertEqual(dashboard.intervals, IntervalTree())
        # an empty file: the recording is processed with nothing rejected
        self.assertEqual(dataset.load_rejections(REC), IntervalTree())
        self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)

    def test_event_bound_rejects_are_in_seconds(self):
        for store in (_write_channels, _write_parquet):
            for start_time in (0.0, 5.0):
                with self.subTest(store=store.__name__, start_time=start_time), \
                        tempfile.TemporaryDirectory() as root:
                    dataset = _project(
                        root, rejections=((100.0, 110.0),), store=store,
                        duration=200.0,
                    ) if start_time == 0.0 else self._shifted(root, store, start_time)
                    fn = dataset.events_path(REC)
                    fn.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(
                        {"duration": 0.1, "event_id": "lp"},
                        index=pd.Index([31.0, 10.0, 20.5], name="onset"),
                    ).to_csv(fn)
                    dashboard = _open(root)
                    times = fp.index_seconds(dashboard.raw_recording.data.index)
                    self.assertEqual(times[0], start_time)
                    dashboard.on_add_event_bound_intervals()
                    expected = IntervalTree.from_tuples(
                        [(start_time - 1, 9.0), (100.0, 110.0), (32.0, times[-1] + 1)]
                    )
                    expected.merge_overlaps()
                    self.assertEqual(dashboard.intervals, expected)
                    self.assertEqual(dataset.load_rejections(REC), expected)
                    for interval in dashboard.intervals:
                        self.assertIsInstance(interval.begin, float)

    def _shifted(self, root, store, start_time):
        dataset = Dataset(root)
        store(root, REC, _frame(duration=200.0), start_time=start_time)
        dataset.save_rejections(REC, IntervalTree.from_tuples([(100.0, 110.0)]))
        (Path(root) / "etc").mkdir(exist_ok=True)
        (Path(root) / "etc" / "preprocess.json").write_text(json.dumps(JOINT))
        return dataset

    def test_event_bound_rejects_without_events(self):
        dataset = _project(self.root)
        dashboard = _open(self.root)
        before = _files(self.root)
        logging.disable(logging.NOTSET)
        with self.assertLogs("behapy.visuals", level="WARNING"):
            dashboard.on_add_event_bound_intervals()
        self.assertEqual(_files(self.root), before)
        self.assertEqual(dataset.load_rejections(REC), IntervalTree.from_tuples([(50.0, 53.0)]))


@unittest.skipIf(visuals is None, "the dashboard needs panel and holoviews")
class NormalisedTests(unittest.TestCase):
    """What the dashboard normalises is what preprocess stores."""

    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)

    def assert_same(self, drawn: Preprocessed, stored: Preprocessed):
        pd.testing.assert_frame_equal(drawn.data, stored.data, check_exact=True)
        self.assertEqual(drawn.fs, stored.fs)
        self.assertEqual(drawn.fits, stored.fits)
        self.assertEqual(drawn.config, stored.config)

    def test_the_dashboard_normalises_as_preprocess_stores(self):
        configs = {
            "joint": JOINT,
            "joint, downsampled": dict(JOINT, downsample_factor=2),
            "sequential": {"downsample_factor": 1, "normalisation": {"isosbestic": "sequential"}},
            "detrend": {"downsample_factor": 1, "normalisation": {"isosbestic": "detrend"}},
        }
        for name, config in configs.items():
            with self.subTest(config=name), tempfile.TemporaryDirectory() as root:
                dataset = _project(root, config=config, step_at=250.0)
                dashboard = _open(root)
                # without a settings file
                drawn = dashboard.update_normalised()
                self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)
                self.assert_same(drawn, dataset.load_preprocessed(REC, "dff"))
                self.assertEqual(len(drawn.data), 4000 // config["downsample_factor"])
                # with one: a window and a fixed step of the recording
                dashboard.recording_settings.set_window(100.0, 200.0)
                dashboard.recording_settings.add_step(250.0)
                with_settings = dashboard.update_normalised()
                self.assertIs(
                    dataset.preprocess(REC, "dff", overwrite=True), PreprocessStatus.WRITTEN
                )
                self.assert_same(with_settings, dataset.load_preprocessed(REC, "dff"))
                if config["normalisation"]["isosbestic"] == "joint":
                    self.assertEqual(
                        with_settings.config["joint"]["reference_window"], [100.0, 200.0]
                    )
                    self.assertFalse(
                        np.array_equal(with_settings["sig"]["dff"], drawn["sig"]["dff"])
                    )

    def test_the_rejected_start_is_normalised_as_preprocess_stores_it(self):
        for name, config, own in (
            ("project", dict(JOINT, reject_start_s=10.0), None),
            ("recording", JOINT, 20.0),
            ("downsampled", dict(JOINT, downsample_factor=4, reject_start_s=10.0), 5.0),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                dataset = _project(root, config=config)
                dashboard = _open(root)
                if own is not None:
                    dashboard.recording_settings.reject_start_s = own
                drawn = dashboard.update_normalised()
                self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)
                self.assert_same(drawn, dataset.load_preprocessed(REC, "dff"))
                start_s = config.get("reject_start_s", 0.0) if own is None else own
                times = fp.index_seconds(drawn.data.index)
                self.assertGreater(times[0], start_s)
                self.assertLess(times[0], start_s + 1.0)
                self.assertEqual(drawn.config["reject_start_s"], start_s)
                # the trace still draws the start
                trace = fp.index_seconds(dashboard.raw_recording.data.index)
                self.assertEqual(trace[0], 0.0)
                start = [e for e in dashboard.marks_overlay() if e.group == "Start"][0]
                self.assertEqual([tuple(r) for r in start.array()], [(0.0, start_s)])

    def test_a_downsample_factor_of_the_recording_redraws_the_trace(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            dashboard = _open(root)
            version = dashboard.trace_version
            dataset.save_overrides(REC, {"downsample_factor": 4})
            dashboard.update_normalised()
            self.assertEqual(dashboard.raw_recording.fs, FS / 4)
            self.assertEqual(dashboard.trace_version, version + 1)
            self.assertEqual(len(dashboard.normalised.data), 1000)


@unittest.skipIf(visuals is None, "the dashboard needs panel and holoviews")
class DrawingTests(unittest.TestCase):
    """The panels of a normalised recording and the marks of a joint fit."""

    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)

    def test_the_panels_draw_the_stored_quantities_for_each_method(self):
        raw = Raw(
            _frame(duration=400.0), FS,
            {"sig": "signal", "ctl": "isosbestic"}, {"sig": "ctl", "ctl": None},
        )
        expected = {
            "detrend": [["raw", "control_raw", "lowpass"], ["highpass"], ["dff"], ["z"]],
            "debleach": [["raw", "baseline", "control_raw"], ["dff"], ["z"]],
            "sequential": [["raw", "baseline", "control_raw", "control_baseline"],
                           ["dff"], ["z"]],
            "joint": [["raw", "baseline", "control_raw", "control_baseline"],
                      ["control_ratio"], ["dff"], ["z"]],
        }
        for method, panels in expected.items():
            with self.subTest(method=method):
                config = PreprocessConfig.from_dict(
                    {"normalisation": {"isosbestic": method}, "joint": {"n_starts": 1}}
                )
                pre = fp.normalise(raw, config)
                layout = visuals.normalised_layout(pre)
                curves = _elements(layout, hv.Curve)
                self.assertEqual(len(curves), len(panels))
                times = fp.index_seconds(pre.data.index)
                for drawn, quantities in zip(curves, panels):
                    self.assertEqual(len(drawn), len(quantities))
                    for curve, quantity in zip(drawn, quantities):
                        values = (
                            pre.z("sig") if quantity == "z" else pre["sig"][quantity]
                        ).to_numpy()
                        np.testing.assert_array_equal(curve.dimension_values(0), times)
                        np.testing.assert_array_equal(curve.dimension_values(1), values)
                    # the curves of the control are named by the control
                    for curve, quantity in zip(drawn, quantities):
                        channel = "ctl" if quantity in ("control_raw", "control_baseline") else "sig"
                        self.assertTrue(curve.label.startswith(channel + " "), curve.label)
                # only a joint fit has marks
                marks = _elements(layout, (hv.VSpans, hv.VLines))
                if method != "joint":
                    self.assertEqual(marks, [[]] * len(panels))
                    self.assertIsNone(visuals.joint_marks(pre.fits["sig"]))

    def test_the_marks_are_those_of_the_fit_record(self):
        # a disconnect of 20 s, long enough for a free step
        frame = _frame(duration=600.0, step_at=400.0, drop=(200.0, 220.0))
        raw = Raw(frame, FS, {"sig": "signal", "ctl": "isosbestic"}, {"sig": "ctl", "ctl": None})
        rejected = fp.reject(raw, IntervalTree.from_tuples([(199.0, 221.0)]))
        config = PreprocessConfig.from_dict(
            {"normalisation": {"isosbestic": "joint"},
             "joint": {"n_starts": 1, "fixed_steps": [400.0], "gap_step_s": 5.0}}
        )
        pre = fp.normalise(rejected, config)
        fit = pre.fits["sig"]
        marks = visuals.joint_marks(fit)
        diagnostics = fit["diagnostics"]
        steps = diagnostics["steps"]
        self.assertEqual(
            marks,
            {
                "reference": (diagnostics["reference"]["start"], diagnostics["reference"]["end"]),
                "transitions": [(t["start"], t["end"]) for t in steps["transitions"]],
                "gap_steps": [s["time"] for s in steps["gap_steps"]],
                "instrument_steps": [s["time"] for s in steps["instrument_steps"]],
            },
        )
        # the fit has a gap step and an instrument step to draw
        self.assertTrue(marks["gap_steps"])
        self.assertEqual(marks["instrument_steps"], [400.0])
        layout = visuals.normalised_layout(pre)
        names = [overlay.get(0).vdims[0].name for overlay in layout]
        self.assertEqual(names, ["F", "control_ratio", "dff", "z"])
        for overlay, name in zip(layout, names):
            spans = {e.group: e for e in overlay if isinstance(e, (hv.VSpans, hv.VLines))}
            if name not in ("F", "dff"):
                self.assertEqual(spans, {})
                continue
            self.assertEqual(
                [tuple(r) for r in spans["Reference"].array()], [marks["reference"]]
            )
            self.assertEqual(
                list(spans["Gap_steps"].dimension_values(0)), marks["gap_steps"]
            )
            self.assertEqual(
                list(spans["Instrument_steps"].dimension_values(0)), marks["instrument_steps"]
            )
            if marks["transitions"]:
                self.assertEqual(
                    [tuple(r) for r in spans["Transitions"].array()], marks["transitions"]
                )

    def test_an_empty_layout(self):
        # every panel, as for a method that the layout does not know
        for layout in (visuals.normalised_layout(None), visuals.empty_layout(["other"])):
            self.assertEqual(_panels(layout), ["F", "highpass", "control_ratio", "dff", "z"])
            self.assertEqual(_lengths(layout), [0] * 5)
            pn.pane.HoloViews(layout).get_root()

    def test_the_empty_panels_are_those_that_each_method_fills(self):
        raw = Raw(
            _frame(duration=400.0), FS,
            {"sig": "signal", "ctl": "isosbestic"}, {"sig": "ctl", "ctl": None},
        )
        self.assertEqual(set(visuals.METHOD_QUANTITIES), set(fp.METHODS))
        for method in fp.METHODS:
            with self.subTest(method=method):
                config = PreprocessConfig.from_dict(
                    {"normalisation": {"isosbestic": method}, "joint": {"n_starts": 1}}
                )
                pre = fp.normalise(raw, config)
                self.assertEqual(
                    set(visuals.METHOD_QUANTITIES[method]),
                    set(pre["sig"].columns) - {"raw", "control_raw", "dff"},
                )
                empty = visuals.empty_layout([method], xlim=(0.0, 399.9))
                drawn = visuals.normalised_layout(pre)
                self.assertEqual(_panels(empty), _panels(drawn))
                for layout in (empty, drawn):
                    # the time axis is drawn under the last panel only
                    axes = [_plot_option(overlay.get(0), "xaxis") for overlay in layout]
                    self.assertEqual(axes, [None] * (len(layout) - 1) + ["bottom"])
                self.assertEqual(
                    {_plot_option(overlay.get(0), "xlim") for overlay in empty}, {(0.0, 399.9)}
                )

    def test_each_mark_is_drawn_as_its_legend_shows_it(self):
        for group, style in visuals.MARK_STYLES.items():
            with self.subTest(group=group):
                element = visuals._mark(group, [5.0] if style["line"] else [(1.0, 2.0)])
                self.assertIsInstance(element, hv.VLines if style["line"] else hv.VSpans)
                self.assertEqual(element.group, group)
                drawn = hv.Store.lookup_options("bokeh", element, "style").kwargs
                self.assertEqual(drawn["color"], style["color"])
                if style["line"]:
                    self.assertEqual(drawn["line_dash"], style["dash"])
                else:
                    self.assertEqual(drawn["alpha"], style["alpha"])
        # each mark is in a legend, which names it
        self.assertEqual(
            set(visuals.TRACE_MARKS) | set(visuals.FIT_MARKS), set(visuals.MARK_STYLES)
        )
        trace = visuals.marks_legend(visuals.TRACE_MARKS, "On the trace:")
        for groups, legend in (
            (visuals.TRACE_MARKS, trace), (visuals.FIT_MARKS, visuals.fit_legend())
        ):
            for group in groups:
                self.assertIn(visuals.MARK_STYLES[group]["label"], legend)


@unittest.skipIf(visuals is None, "the dashboard needs panel and holoviews")
class PageTests(unittest.TestCase):
    """The page of the dashboard, and the axes of its plots."""

    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.root, True)
        self.dataset = _project(self.root)
        # a second recording, shorter
        self.other = RecordingId("s2", "a", "t", "1", "L")
        _write_channels(self.root, self.other, _frame(seed=1, duration=200.0))
        self.dataset.save_rejections(self.other, IntervalTree())
        self.dashboard = visuals.PreprocessDashboard(self.root)

    def _select(self, rec):
        rows = [RecordingId(**row) for _, row in self.dashboard.raw_table.iterrows()]
        self.dashboard.on_selection_change(SimpleNamespace(new=[rows.index(rec)]))

    def test_the_parts_of_the_page(self):
        dashboard = self.dashboard
        self._select(REC)
        page = dashboard.__panel__()
        left, right = page
        # the settings of the recording above the list of recordings
        parts = list(left)
        fields = [len(list(part.select(visuals._OptionalFloatInput))) for part in parts]
        tables = [isinstance(part, pn.widgets.Tabulator) for part in parts]
        # (the start, and the two ends of the reference window)
        self.assertEqual(sorted(fields), [0] * (len(parts) - 1) + [3])
        self.assertEqual(tables.count(True), 1)
        self.assertLess(fields.index(3), tables.index(True))
        # what the mode does, under its buttons
        self.assertEqual(set(visuals.MODE_HELP), set(visuals.SELECTION_MODES))
        helps = [
            pane for pane in right.select(pn.pane.Markdown)
            if pane.object in visuals.MODE_HELP.values()
        ]
        self.assertEqual(len(helps), 1)
        for mode in visuals.SELECTION_MODES:
            dashboard.selection_mode = mode
            self.assertEqual(helps[0].object, visuals.MODE_HELP[mode])
        # a legend above the trace and one above the plots of the fit
        legends = [pane.object for pane in right.select(pn.pane.HTML)]
        self.assertEqual(len(legends), 2)
        self.assertIn(visuals.MARK_STYLES["Rejected"]["label"], legends[0])
        self.assertEqual(legends[1], visuals.fit_legend())
        page.get_root()

    def test_the_plots_of_the_fit_are_drawn_for_each_click(self):
        dashboard = self.dashboard
        self._select(REC)
        self.assertEqual(dashboard.methods(), ["joint"])
        # before a click: the panels of the method, empty
        empty = dashboard.plot_normalised(0)
        self.assertEqual(_panels(empty), ["F", "control_ratio", "dff", "z"])
        self.assertEqual(set(_lengths(empty)), {0})
        self.assertIsNone(dashboard.normalised)
        drawn = dashboard.plot_normalised(1)
        self.assertEqual(_panels(drawn), _panels(empty))
        self.assertNotIn(0, _lengths(drawn))
        self.assertIsNotNone(dashboard.normalised)
        # another recording: empty until the next click
        self._select(self.other)
        self.assertEqual(set(_lengths(dashboard.plot_normalised(1))), {0})
        self.assertNotIn(0, _lengths(dashboard.plot_normalised(2)))
        # a settings file that does not load: the error, then the panels of
        # the method of the project
        self.dataset.overrides_path(REC).write_text('{"joint": {"step": 20}}')
        self._select(REC)
        alert = dashboard.plot_normalised(3)
        self.assertIsInstance(alert, pn.pane.Alert)
        self.assertIn("joint.step", alert.object)
        self.assertEqual(_panels(dashboard.plot_normalised(3)), _panels(empty))

    def test_the_trace(self):
        dashboard = self.dashboard
        self._select(REC)
        plot = hv.renderer("bokeh").get_plot(dashboard.plot_outliers()).state
        # its toolbar above it, as above the plots of the fit
        self.assertEqual(plot.toolbar_location, "above")
        self.assertEqual((plot.x_range.start, plot.x_range.end), dashboard.time_range())
        self.assertEqual(plot.xaxis[0].axis_label, "Time (s)")
        self.assertEqual(plot.yaxis[0].axis_label, "F")

    def test_each_recording_has_a_time_axis_of_its_own(self):
        # panel links the axes of the plots of a page that have the same
        # label, to the union of their ranges
        from bokeh.models import Plot

        dashboard = self.dashboard
        self._select(REC)
        time, span = dashboard.time_dimension(), dashboard.time_range()
        trace, plots = dashboard.plot_outliers(), dashboard.plot_normalised(0)
        self._select(self.other)
        self.assertNotEqual(dashboard.time_dimension().label, time.label)
        other_span = dashboard.time_range()
        self.assertLess(other_span[1], span[1])
        other_trace = dashboard.plot_outliers()
        self._select(REC)
        self.assertIs(dashboard.time_dimension(), time)

        def ranges(*objects):
            root = pn.Row(*[pn.pane.HoloViews(o) for o in objects]).get_root()
            figures = list(root.select({"type": Plot}))
            self.assertEqual(len(figures), 5)
            for figure in figures:
                self.assertEqual(figure.xaxis[0].axis_label, "Time (s)")
            # the value axis of the trace is not that of the fit
            self.assertEqual(len({id(figure.y_range) for figure in figures}), 5)
            x = {id(figure.x_range): figure.x_range for figure in figures}.values()
            return sorted((r.start, r.end) for r in x)

        # the trace and the fit of a recording zoom together
        self.assertEqual(ranges(trace, plots), [span])
        # as the page draws another recording, its trace before the plots
        # of the fit, the axes of each recording keep their ranges
        self.assertEqual(ranges(other_trace, plots), sorted([span, other_span]))

    def test_an_empty_reference_window_shows_an_empty_field(self):
        # FloatInput sends NaN to the browser for None, which shows "NaN"
        widget = visuals._OptionalFloatInput(value=10.0)
        model = widget.get_root()
        widget.value = None
        self.assertIsNone(model.value)
        widget.value = 12.5
        self.assertEqual(model.value, 12.5)


@unittest.skipIf(visuals is None, "the viewer needs panel and holoviews")
class ViewerTests(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)

    def test_the_viewer_draws_what_is_stored(self):
        recs = [RecordingId("s2", "a", "t", "1", "L"), REC]
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            for i, rec in enumerate(recs):
                _write_channels(root, rec, _frame(seed=i, duration=200.0))
                dataset.save_rejections(rec, IntervalTree())
                (Path(root) / "etc").mkdir(exist_ok=True)
                (Path(root) / "etc" / "preprocess.json").write_text(json.dumps(JOINT))
                dataset.preprocess(rec, "dff")
            first = visuals.PreprocessViewer(bidsroot=root, name="dff")
            second = visuals.PreprocessViewer(bidsroot=Path(root), name="dff")
            # a pane of its own for each viewer
            self.assertIsNot(first.plot_pane, second.plot_pane)
            self.assertEqual(
                [RecordingId(**row) for _, row in first.table.iterrows()], sorted(recs)
            )
            first.on_row_select(SimpleNamespace(new=[1]))
            stored = dataset.load_preprocessed(sorted(recs)[1], "dff")
            pd.testing.assert_frame_equal(first.normalised.data, stored.data, check_exact=True)
            drawn = _elements(first.plot_pane.object, hv.Curve)
            np.testing.assert_array_equal(
                drawn[-1][0].dimension_values(1), stored.z("sig").to_numpy()
            )
            # the other viewer draws nothing yet
            self.assertIsNone(second.normalised)
            # the table cannot be edited
            page = first.__panel__()
            tables = [o for o in page.select(pn.widgets.Tabulator)]
            self.assertEqual(len(tables), 1)
            self.assertTrue(tables[0].disabled)
            # the legend of the marks of a joint fit
            self.assertIn(visuals.fit_legend(), [p.object for p in page.select(pn.pane.HTML)])
            page.get_root()

    def test_the_dashboard_table_cannot_be_edited(self):
        with tempfile.TemporaryDirectory() as root:
            _project(root)
            dashboard = visuals.PreprocessDashboard(root)
            page = dashboard.__panel__()
            tables = list(page.select(pn.widgets.Tabulator))
            self.assertEqual(len(tables), 1)
            self.assertTrue(tables[0].disabled)
            page.get_root()


if __name__ == "__main__":
    unittest.main()
