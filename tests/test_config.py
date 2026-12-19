"""The preprocess config: PreprocessConfig, the config file of a project,
the settings file of a recording, and what uses them (``preprocess``,
the ``preprocess`` command, the dashboard).

The conversion of a config file of an earlier version has its tests in
test_convert.py, and the settings of each method in the test file of
that method.
"""
import dataclasses
import io
import json
import logging
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from intervaltree import Interval, IntervalTree

import behapy
from behapy import fp
from behapy.config import (
    CONFIG_FIELDS,
    REFERENCE_TYPES,
    ConfigField,
    DetrendSettings,
    JointSettings,
    PreprocessConfig,
    check_config_dict,
)
from behapy.containers import OldFormatError, Preprocessed
from behapy.dataset import Dataset, PreprocessStatus, RecordingId

SRC = Path(behapy.__file__).parent
FS = 10.0
REC = RecordingId("s1", "a", "t", "1", "L")
OTHER = RecordingId("s2", "a", "t", "1", "L")

# The dict form of the default config, written out: the defaults of the
# config before it was a class, with "downsample": {"factor": 64} as
# "downsample_factor" and without the empty sections "debleach" and
# "sequential".
DEFAULTS = {
    "default_derivative": None,
    "downsample_factor": 64,
    "reject_start_s": 0.0,
    "normalisation": {
        "raw": "detrend",
        "isosbestic": "joint",
        "control": "joint",
        "ratiometric": "joint",
    },
    "detrend": {
        "hp_numtaps": 1001,
        "hp_cutoff": 0.05,
        "lp_numtaps": 1001,
        "lp_cutoff": 1.0,
        "scale": True,
    },
    "joint": {
        "inverted_sensor": False,
        "control_ranges": [0.02, 0.23, 0.64, 1.8],
        "control_min_samples": 50,
        "control_max_coefficient": 3.0,
        "reference_window": None,
        "gap_step_s": 10.0,
        "gap_step_kind": "instrument",
        "min_step": 0.015,
        "n_starts": 32,
        "seed": 0,
    },
}
# A whole config in which every value differs from its default.
OTHER_VALUES = {
    "default_derivative": "dff",
    "downsample_factor": 16,
    "reject_start_s": 12.5,
    "normalisation": {
        "raw": "debleach",
        "isosbestic": "sequential",
        "control": "detrend",
        "ratiometric": "debleach",
    },
    "detrend": {
        "hp_numtaps": 301,
        "hp_cutoff": 1,
        "lp_numtaps": 201,
        "lp_cutoff": 2.5,
        "scale": False,
    },
    "joint": {
        "inverted_sensor": True,
        "control_ranges": [0.1, 1],
        "control_min_samples": 20.5,
        "control_max_coefficient": None,
        "reference_window": [300.0, 900.0],
        "gap_step_s": None,
        "gap_step_kind": "keep",
        "min_step": 0,
        "n_starts": 4,
        "seed": 7,
    },
}
# The config file of earlier versions, with one removed option.
OLD_FILE = {
    "downsample": {"factor": 1},
    "normalisation": {"isosbestic": "sequential"},
    "debleach": {},
    "sequential": {},
    "joint": {"window_length": 60},
}


def _typed(value):
    """A value with the type of everything in it, for an exact comparison."""
    if isinstance(value, dict):
        return {key: _typed(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_typed(item) for item in value]
    return (type(value).__name__, value)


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


def _write_channels(root, rec, frame, fs=FS):
    """A raw recording stored per channel, as tdt2bids writes it."""
    dataset = Dataset(root)
    dataset.raw_path(rec, "sig").parent.mkdir(parents=True, exist_ok=True)
    for channel, meta in (
        ("sig", {"type": "signal", "reference": "ctl"}),
        ("ctl", {"type": "isosbestic"}),
    ):
        np.save(dataset.raw_path(rec, channel), frame[channel].to_numpy())
        with open(dataset.raw_path(rec, channel, "json"), "w") as f:
            json.dump({"fs": fs, "start_time": 0.0, **meta}, f)


def _write_config(root, values):
    (Path(root) / "etc").mkdir(exist_ok=True)
    with open(Path(root) / "etc" / "preprocess.json", "w") as f:
        json.dump(values, f)


def _files(root):
    """Every file under the root, with its content."""
    root = Path(root)
    return {
        fn.relative_to(root).as_posix(): fn.read_bytes()
        for fn in sorted(root.rglob("*"))
        if fn.is_file()
    }


def _project(root, recordings=(REC,), config=None, duration=200.0):
    """A project of recordings stored per channel, each with a rejections
    file of one interval; by default with the sequential fit and no
    downsampling. Returns its Dataset."""
    dataset = Dataset(root)
    for i, rec in enumerate(recordings):
        _write_channels(root, rec, _frame(seed=i, duration=duration))
        dataset.save_rejections(rec, IntervalTree.from_tuples([(50.0, 53.0)]))
    if config is None:
        config = {"downsample_factor": 1, "normalisation": {"isosbestic": "sequential"}}
    _write_config(root, config)
    return dataset


def _record(dataset, rec, name="dff"):
    return dataset.load_preprocessed(rec, name).fits["sig"]


class PreprocessConfigTests(unittest.TestCase):
    def test_the_defaults_and_their_dict_form(self):
        config = PreprocessConfig()
        # value for value and type for type
        self.assertEqual(_typed(config.to_dict()), _typed(DEFAULTS))
        self.assertEqual(list(config.to_dict()), list(DEFAULTS))
        self.assertEqual(_typed(PreprocessConfig.from_dict().to_dict()), _typed(DEFAULTS))
        self.assertEqual(_typed(PreprocessConfig.from_dict({}).to_dict()), _typed(DEFAULTS))
        self.assertEqual(PreprocessConfig.from_dict({}), config)
        self.assertEqual(tuple(config.normalisation), REFERENCE_TYPES)
        # written by json and read back without a change
        self.assertEqual(
            _typed(json.loads(json.dumps(config.to_dict()))), _typed(config.to_dict())
        )
        # two configs share nothing
        other = PreprocessConfig()
        other.normalisation["raw"] = "debleach"
        other.joint.n_starts = 1
        self.assertEqual(_typed(config.to_dict()), _typed(DEFAULTS))
        # to_dict returns a new dict each time
        config.to_dict()["joint"]["n_starts"] = 1
        self.assertEqual(config.joint.n_starts, 32)

    def test_the_settings_classes(self):
        self.assertEqual(
            [f.name for f in dataclasses.fields(DetrendSettings)], list(DEFAULTS["detrend"])
        )
        self.assertEqual(
            [f.name for f in dataclasses.fields(JointSettings)], list(DEFAULTS["joint"])
        )
        self.assertEqual(DetrendSettings().to_dict(), DEFAULTS["detrend"])
        self.assertEqual(JointSettings().to_dict(), DEFAULTS["joint"])
        # the constants of the modules and the defaults of the classes are
        # one statement
        from behapy.fp import control, detrend, steps

        joint = JointSettings()
        self.assertEqual(joint.control_ranges, control.CONTROL_RANGES)
        self.assertEqual(joint.control_min_samples, control.CONTROL_MIN_SAMPLES)
        self.assertEqual(joint.control_max_coefficient, control.CONTROL_MAX_COEFFICIENT)
        self.assertEqual(joint.gap_step_s, steps.GAP_STEP_S)
        self.assertEqual(joint.min_step, steps.MIN_STEP)
        self.assertEqual(joint.n_starts, steps.N_STARTS)
        defaults = DetrendSettings()
        self.assertEqual(
            (detrend.HP_NUMTAPS, detrend.HP_CUTOFF, detrend.LP_NUMTAPS, detrend.LP_CUTOFF,
             detrend.SCALE),
            (defaults.hp_numtaps, defaults.hp_cutoff, defaults.lp_numtaps, defaults.lp_cutoff,
             defaults.scale),
        )
        # the settings of a method are those that its registry entry names
        self.assertIs(fp.METHODS["joint"].settings, JointSettings)
        self.assertIs(fp.METHODS["detrend"].settings, DetrendSettings)
        self.assertIsNone(fp.METHODS["sequential"].settings)
        self.assertIsNone(fp.METHODS["debleach"].settings)

    def test_from_dict_and_to_dict_return_the_values_given(self):
        config = PreprocessConfig.from_dict(OTHER_VALUES)
        self.assertEqual(config.to_dict(), OTHER_VALUES)
        # a number is kept as it is given: whole numbers stay whole
        stored = config.to_dict()
        self.assertIs(type(stored["detrend"]["hp_cutoff"]), int)
        self.assertIs(type(stored["joint"]["min_step"]), int)
        self.assertIs(type(stored["joint"]["control_ranges"][1]), int)
        self.assertIs(type(stored["joint"]["control_min_samples"]), float)
        # the fields hold tuples where the dict form has lists
        self.assertEqual(config.joint.control_ranges, (0.1, 1))
        self.assertEqual(config.joint.reference_window, (300.0, 900.0))
        # times are kept as floats
        times = PreprocessConfig.from_dict(
            {"joint": {"reference_window": [300, 900]}}
        ).to_dict()["joint"]
        self.assertEqual(_typed(times["reference_window"]), _typed([300.0, 900.0]))
        self.assertEqual(PreprocessConfig.from_dict(config.to_dict()), config)
        # a partial dict: every key that is absent has its default
        partial = PreprocessConfig.from_dict(
            {"normalisation": {"control": "detrend"}, "joint": {"seed": 3}}
        ).to_dict()
        expected = json.loads(json.dumps(DEFAULTS))
        expected["normalisation"]["control"] = "detrend"
        expected["joint"]["seed"] = 3
        self.assertEqual(_typed(partial), _typed(expected))
        # numpy numbers are kept as the Python numbers they equal
        from_numpy = PreprocessConfig.from_dict(
            {"downsample_factor": np.int64(8), "reject_start_s": np.float64(2.5),
             "detrend": {"hp_cutoff": np.float64(0.1)}}
        ).to_dict()
        self.assertEqual(
            _typed([from_numpy["downsample_factor"], from_numpy["reject_start_s"],
                    from_numpy["detrend"]["hp_cutoff"]]),
            _typed([8, 2.5, 0.1]),
        )
        # seconds given as a whole number stay whole
        self.assertEqual(
            _typed(PreprocessConfig.from_dict({"reject_start_s": 10}).to_dict()["reject_start_s"]),
            _typed(10),
        )

    def test_what_the_config_does_not_have_raises_and_is_named(self):
        cases = {
            # a misspelt key, a misspelt section, a key in a section that is gone
            "joint.n_start": {"joint": {"n_start": 4}},
            "detrend.cutoff": {"detrend": {"cutoff": 0.1}},
            "normalisation.isobestic": {"normalisation": {"isobestic": "joint"}},
            "'jiont'": {"jiont": {"n_starts": 4}},
            "'debleach'": {"debleach": {"fit_points": "min"}},
            "'sequential'": {"sequential": {}},
            "'downsample'": {"downsample": {"factor": 16}},
            "'smooth'": {"smooth": {"numtaps": 301}},
            "joint.window_length": {"joint": {"window_length": 60}},
        }
        for named, d in cases.items():
            with self.subTest(named=named):
                with self.assertRaisesRegex(ValueError, named) as caught:
                    PreprocessConfig.from_dict(d)
                self.assertIn("has the keys:", str(caught.exception))
        # the keys that the section does have
        with self.assertRaises(ValueError) as caught:
            PreprocessConfig.from_dict({"detrend": {"cutoff": 0.1}})
        for key in DEFAULTS["detrend"]:
            self.assertIn(key, str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            PreprocessConfig.from_dict({"jiont": {}})
        for key in DEFAULTS:
            self.assertIn(key, str(caught.exception))
        # what is not a dict
        for d in ([], "joint", 3):
            with self.assertRaises(ValueError):
                PreprocessConfig.from_dict(d)
        with self.assertRaisesRegex(ValueError, "'joint' must be a section"):
            PreprocessConfig.from_dict({"joint": 3})

    def test_method_names(self):
        self.assertEqual(list(fp.METHODS), ["joint", "sequential", "debleach", "detrend"])
        # a name that is not a method raises and names the valid ones:
        # nothing is replaced by another method
        for reference_type, name in (
            ("raw", "fit"), ("ratiometric", "ratio"), ("isosbestic", "jiont"),
            ("control", None), ("isosbestic", 3), ("control", "Joint"),
        ):
            with self.subTest(reference_type=reference_type, name=name):
                with self.assertRaisesRegex(
                    ValueError, f"normalisation.{reference_type}"
                ) as caught:
                    PreprocessConfig.from_dict({"normalisation": {reference_type: name}})
                self.assertIn("valid: joint, sequential, debleach, detrend", str(caught.exception))
        # a signal without a reference cannot take a method that needs a control
        for name in ("joint", "sequential"):
            with self.assertRaisesRegex(ValueError, "normalisation.raw") as caught:
                PreprocessConfig.from_dict({"normalisation": {"raw": name}})
            self.assertIn("needs a control channel", str(caught.exception))
            self.assertIn("debleach, detrend", str(caught.exception))
        # every method is valid for a signal with a reference
        for name in fp.METHODS:
            for reference_type in ("isosbestic", "control", "ratiometric"):
                PreprocessConfig.from_dict({"normalisation": {reference_type: name}})
        for name in ("debleach", "detrend"):
            PreprocessConfig.from_dict({"normalisation": {"raw": name}})

    def test_values_of_the_wrong_kind_raise(self):
        wrong = [
            ("default_derivative", 3),
            ("default_derivative", ["dff"]),
            ("downsample_factor", 16.0),
            ("downsample_factor", "16"),
            ("downsample_factor", True),
            ("downsample_factor", None),
            ("reject_start_s", -1),
            ("reject_start_s", -0.5),
            ("reject_start_s", "10"),
            ("reject_start_s", None),
            ("reject_start_s", True),
            ("reject_start_s", float("inf")),
            ("reject_start_s", float("nan")),
            ("reject_start_s", [10]),
            ("detrend.hp_numtaps", 1001.0),
            ("detrend.hp_numtaps", True),
            ("detrend.hp_cutoff", "0.05"),
            ("detrend.hp_cutoff", None),
            ("detrend.hp_cutoff", float("nan")),
            ("detrend.lp_numtaps", "1001"),
            ("detrend.lp_cutoff", False),
            ("detrend.lp_cutoff", float("inf")),
            ("detrend.scale", 1),
            ("detrend.scale", "true"),
            ("detrend.scale", None),
            ("joint.inverted_sensor", 0),
            ("joint.n_starts", 4.0),
            ("joint.seed", None),
            ("joint.control_ranges", 0.5),
            ("joint.control_ranges", [0.1, "1"]),
            ("joint.control_min_samples", None),
            ("joint.min_step", "none"),
            ("joint.gap_step_s", True),
            ("joint.reference_window", [900, 300]),
            ("joint.reference_window", [300]),
            ("joint.gap_step_kind", "tonic"),
            ("joint.gap_step_kind", None),
        ]
        for name, value in wrong:
            with self.subTest(name=name, value=value):
                section, _, key = name.rpartition(".")
                d = {section: {key: value}} if section else {key: value}
                with self.assertRaisesRegex(ValueError, f"'{name}' must be"):
                    PreprocessConfig.from_dict(d)
                with self.assertRaisesRegex(ValueError, f"'{name}' must be"):
                    PreprocessConfig().with_overrides(d)
        # ranges are not checked here: the array functions check them
        PreprocessConfig.from_dict({"joint": {"n_starts": 0, "min_step": -1}})
        PreprocessConfig.from_dict({"downsample_factor": 0})
        # no start, or more than a recording holds: the recording says
        PreprocessConfig.from_dict({"reject_start_s": 0})
        PreprocessConfig.from_dict({"reject_start_s": 1e9})

    def test_with_overrides(self):
        config = PreprocessConfig.from_dict({"joint": {"seed": 5, "gap_step_s": None}})
        before = json.dumps(config.to_dict())
        changed = config.with_overrides({"joint": {"n_starts": 4}})
        self.assertIsNot(changed, config)
        # that value changes, the nine others of the section stay
        self.assertEqual(changed.joint.n_starts, 4)
        expected = {**config.to_dict()["joint"], "n_starts": 4}
        self.assertEqual(_typed(changed.to_dict()["joint"]), _typed(expected))
        self.assertEqual(len(expected), 10)
        self.assertEqual((changed.joint.seed, changed.joint.gap_step_s), (5, None))
        for key in ("default_derivative", "downsample_factor", "reject_start_s",
                    "normalisation", "detrend"):
            self.assertEqual(changed.to_dict()[key], config.to_dict()[key])
        # the config it was called on is as it was
        self.assertEqual(json.dumps(config.to_dict()), before)
        self.assertEqual(config.joint.n_starts, 32)
        # every kind of key
        changed = config.with_overrides(
            {
                "downsample_factor": 16,
                "reject_start_s": 10,
                "default_derivative": "dff",
                "normalisation": {"isosbestic": "sequential"},
                "detrend": {"scale": False},
            }
        )
        self.assertEqual(changed.downsample_factor, 16)
        self.assertEqual(changed.reject_start_s, 10)
        # and back to none
        self.assertEqual(changed.with_overrides({"reject_start_s": 0}).reject_start_s, 0)
        self.assertEqual(changed.default_derivative, "dff")
        self.assertEqual(
            changed.normalisation,
            {**config.normalisation, "isosbestic": "sequential"},
        )
        self.assertEqual(
            changed.detrend, dataclasses.replace(config.detrend, scale=False)
        )
        self.assertEqual(changed.joint, config.joint)
        # nothing to replace: an equal config, and a new one
        same = config.with_overrides({})
        self.assertEqual(same, config)
        self.assertIsNot(same, config)
        # it is checked as from_dict checks
        for overrides in ({"joint": {"n_start": 4}}, {"normalisation": {"raw": "joint"}},
                          {"sequential": {}}, [("joint", {})]):
            with self.assertRaises(ValueError):
                config.with_overrides(overrides)
        self.assertEqual(json.dumps(config.to_dict()), before)

    def test_check_config_dict_returns_the_keys_given(self):
        checked = check_config_dict({"joint": {"reference_window": (300, 900)}})
        self.assertEqual(checked, {"joint": {"reference_window": [300.0, 900.0]}})
        self.assertEqual(check_config_dict({}), {})


class MethodSettingsTests(unittest.TestCase):
    """Every setting of a method reaches its array function."""

    class Reached(Exception):
        pass

    def _arguments(self, name, function, settings):
        """The keyword arguments with which the method calls its array function."""
        from unittest import mock

        from behapy.fp import methods

        seen = {}

        def spy(*args, **kwargs):
            seen.update(kwargs)
            raise self.Reached

        t = np.arange(4000) / FS
        F = 100 + np.sin(t)
        with mock.patch.object(methods, function, spy):
            with self.assertRaises(self.Reached):
                fp.METHODS[name].run(t, F, F + 1, FS, settings)
        return seen

    def test_joint(self):
        settings = JointSettings(
            inverted_sensor=True,
            control_ranges=(0.1, 1.0),
            control_min_samples=20,
            control_max_coefficient=None,
            reference_window=(100.0, 300.0),
            gap_step_s=None,
            gap_step_kind="keep",
            min_step=0.05,
            n_starts=3,
            seed=7,
        )
        # every value differs from its default
        defaults = JointSettings()
        for f in dataclasses.fields(JointSettings):
            self.assertNotEqual(getattr(settings, f.name), getattr(defaults, f.name), f.name)
        seen = self._arguments("joint", "joint_fit_arrays", settings)
        # with the marks of the rejected intervals, none here
        self.assertEqual(seen, {**dataclasses.asdict(settings), "interval_steps": ()})
        # from a config, lists arrive as the fit takes them
        from_config = PreprocessConfig.from_dict({"joint": settings.to_dict()}).joint
        self.assertEqual(self._arguments("joint", "joint_fit_arrays", from_config), seen)
        # without settings, the defaults
        self.assertEqual(
            self._arguments("joint", "joint_fit_arrays", None),
            {**dataclasses.asdict(defaults), "interval_steps": ()},
        )

    def test_detrend(self):
        settings = DetrendSettings(
            hp_numtaps=301, hp_cutoff=0.2, lp_numtaps=201, lp_cutoff=2.0, scale=False
        )
        defaults = DetrendSettings()
        for f in dataclasses.fields(DetrendSettings):
            self.assertNotEqual(getattr(settings, f.name), getattr(defaults, f.name), f.name)
        self.assertEqual(
            self._arguments("detrend", "detrend_arrays", settings), dataclasses.asdict(settings)
        )
        self.assertEqual(
            self._arguments("detrend", "detrend_arrays", None), dataclasses.asdict(defaults)
        )


class ImportTests(unittest.TestCase):
    def _run(self, code):
        return subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True,
            env={"PYTHONPATH": str(SRC.parent), "PATH": "", "PYTHONDONTWRITEBYTECODE": "1",
                 "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")},
        )

    def test_each_module_imports_alone(self):
        # the config needs the registry of the methods, and normalise the
        # config: whichever comes first, the import succeeds
        for module in ("behapy.config", "behapy.fp", "behapy.dataset", "behapy.convert",
                       "behapy.fp.methods", "behapy.fp.normalise", "behapy.fp.settings"):
            with self.subTest(module=module):
                done = self._run(f"import {module}")
                self.assertEqual(done.returncode, 0, done.stderr)

    def test_the_config_loads_no_dashboard_and_no_torch(self):
        done = self._run(
            "import sys, behapy.config; "
            "print([m for m in ('param', 'panel', 'holoviews', 'torch') if m in sys.modules])"
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "[]")
        source = (SRC / "config.py").read_text()
        self.assertNotIn("import param", source)
        self.assertNotIn("types", source)

    def test_what_is_gone(self):
        self.assertFalse((SRC / "types.py").exists())
        with self.assertRaises(ModuleNotFoundError):
            __import__("behapy.types")
        from behapy import config
        from behapy.fp import joint, normalise, sequential

        # none of the frame functions is a callable of behapy.fp;
        # behapy.fp.detrend is the module now
        for name in ("joint_fit", "sequential_fit", "debleach", "detrend", "smooth"):
            self.assertFalse(callable(getattr(fp, name, None)), name)
            self.assertNotIn(name, fp.__all__)
        self.assertIsInstance(fp.detrend, ModuleType)
        self.assertFalse(hasattr(joint, "joint_fit"))
        for name in ("debleach", "sequential_fit"):
            self.assertFalse(hasattr(sequential, name), name)
        for name in ("detrend", "smooth", "_settings"):
            self.assertFalse(hasattr(fp.detrend, name), name)
        for name in ("get_normalisation_method", "is_reference_type", "get_signal_channels"):
            self.assertFalse(hasattr(normalise, name), name)
            self.assertFalse(hasattr(fp, name), name)
        for name in (
            "default_preprocess_config", "update", "load_preprocess_config",
            "save_preprocess_config", "REMOVED_KEYS", "REMOVED_SECTIONS", "REMOVED_NOTES",
            "drop_removed_keys", "drop_removed_sections", "_warn_removed",
        ):
            self.assertFalse(hasattr(config, name), name)
        for name in ("load_joint_settings", "save_joint_settings", "joint_settings_path"):
            self.assertFalse(hasattr(Dataset, name), name)
        from behapy import dataset

        self.assertFalse(hasattr(dataset, "JOINT_SETTINGS_KEYS"))

    def test_the_names_of_behapy_fp(self):
        # __all__ names nothing that is not bound, and nothing twice
        for name in fp.__all__:
            self.assertTrue(hasattr(fp, name), name)
        self.assertEqual(len(set(fp.__all__)), len(fp.__all__))
        self.assertEqual(
            set(fp.__all__),
            {
                # the array functions and their results
                "joint_fit_arrays", "sequential_fit_arrays", "debleach_arrays",
                "detrend_arrays", "starting_point", "dblexp",
                "JointFit", "SequentialFit", "DebleachFit", "DetrendFit",
                # the registry and what goes through it
                "normalise", "METHODS", "Method", "MethodResult",
                # rejection and downsampling
                "reject", "intervals_to_mask", "find_disconnects", "downsample",
                # the time of the samples in seconds
                "index_seconds",
                # the control coefficients per frequency range
                "split_ranges", "merge_ranges", "fit_control_ranges",
            },
        )
        # what is no longer re-exported is where it was defined
        from behapy.fp import baseline, control, io, steps

        for module, names in (
            (io, ("Event", "downsample_factor", "map_events", "epoch_events")),
            (baseline, ("fit_dblexp",)),
            (control, ("CONTROL_RANGES", "CONTROL_MIN_SAMPLES", "CONTROL_MAX_COEFFICIENT",
                       "CONTROL_FILTER_ORDER", "CONTROL_FLAG_Z", "CONTROL_RATIO_FLOOR")),
            (steps, ("MIN_STEP", "N_STARTS")),
        ):
            for name in names:
                self.assertTrue(hasattr(module, name), name)
                self.assertFalse(hasattr(fp, name), name)
        for name in ("_check_positive", "_fill_gaps", "_check_control_edges"):
            self.assertFalse(hasattr(fp, name), name)


class ConfigFileTests(unittest.TestCase):
    def test_a_project_without_the_file_has_the_defaults(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertFalse(Dataset(root).has_config())
            self.assertEqual(Dataset(root).load_config(), PreprocessConfig())
            self.assertEqual(_files(root), {})

    def test_a_missing_file_is_logged_once(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            with self.assertLogs("behapy.dataset", level="INFO") as logs:
                dataset.load_config()
            self.assertEqual(len(logs.records), 1)
            self.assertIn("No preprocess config found", logs.output[0])
            # not again for the file, from this Dataset or another one
            with self.assertNoLogs("behapy.dataset", level="INFO"):
                dataset.load_config()
                Dataset(root).load_config()
                Dataset(root).effective_config(REC)
            # once it is written and gone again, it is logged again
            dataset.save_config(PreprocessConfig())
            self.assertTrue(dataset.has_config())
            dataset.config_path().unlink()
            with self.assertLogs("behapy.dataset", level="INFO") as logs:
                dataset.load_config()
            self.assertEqual(len(logs.records), 1)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            config = PreprocessConfig.from_dict(OTHER_VALUES)
            dataset.save_config(config)
            # the file holds the dict form, and nothing else is written
            self.assertEqual(list(_files(root)), ["etc/preprocess.json"])
            text = dataset.config_path().read_text()
            self.assertEqual(text, json.dumps(OTHER_VALUES, indent=4))
            self.assertEqual(dataset.load_config(), config)
            # a partial file: the keys it does not hold have their defaults
            _write_config(root, {"joint": {"seed": 3}})
            with self.assertNoLogs(level="WARNING"):
                loaded = dataset.load_config()
            self.assertEqual(loaded, PreprocessConfig.from_dict({"joint": {"seed": 3}}))

    def test_save_config_takes_a_config_and_checks_it(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            dataset.save_config(PreprocessConfig())
            before = _files(root)
            for value in (DEFAULTS, None, "config"):
                with self.assertRaises(TypeError):
                    dataset.save_config(value)
            # a config that holds what from_dict refuses is not written
            broken = PreprocessConfig()
            broken.joint.n_starts = "four"
            with self.assertRaisesRegex(ValueError, "joint.n_starts"):
                dataset.save_config(broken)
            broken = PreprocessConfig()
            broken.normalisation["raw"] = "joint"
            with self.assertRaisesRegex(ValueError, "normalisation.raw"):
                dataset.save_config(broken)
            self.assertEqual(_files(root), before)

    def test_a_file_that_is_no_config_raises_and_names_the_file_and_the_converter(self):
        cases = {
            "'downsample'": OLD_FILE,
            "joint.window_length": {"joint": {"window_length": 60}},
            "joint.n_start": {"joint": {"n_start": 4}},
            "'jiont'": {"jiont": {}},
            "normalisation.raw": {"normalisation": {"raw": "fit"}},
            "normalisation.ratiometric": {"normalisation": {"ratiometric": "ratio"}},
            "'debleach'": {"debleach": {"step": 20}},
            "joint.seed": {"joint": {"seed": "0"}},
        }
        # The converter is named only where it would change the file: it
        # leaves an unknown key, a method name that is not a method and a
        # value of the wrong kind as they are (decision 27, point 2).
        converted = {"'downsample'", "joint.window_length", "'debleach'"}
        for named, stored in cases.items():
            with self.subTest(named=named), tempfile.TemporaryDirectory() as root:
                dataset = Dataset(root)
                _write_config(root, stored)
                before = _files(root)
                with self.assertRaisesRegex(ValueError, named) as caught:
                    dataset.load_config()
                message = str(caught.exception)
                self.assertIn(str(dataset.config_path()), message)
                if named in converted:
                    self.assertIn(f"'behapy convert {root} --apply'", message)
                    self.assertTrue(
                        message.rstrip().endswith("would change)."), message
                    )
                else:
                    self.assertNotIn("convert", message)
                self.assertEqual(_files(root), before)
        # fixed steps, which are rejected intervals now: the converter
        # moves them, so it is named
        with tempfile.TemporaryDirectory() as root:
            _write_config(root, {"joint": {"fixed_steps": [100.0]}})
            with self.assertRaisesRegex(ValueError, "joint.fixed_steps") as caught:
                Dataset(root).load_config()
            self.assertIn(f"'behapy convert {root} --apply'", str(caught.exception))
        # a file that is not JSON raises a ValueError that names it
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            (Path(root) / "etc").mkdir()
            dataset.config_path().write_text("{not json")
            with self.assertRaisesRegex(ValueError, "not JSON") as caught:
                dataset.load_config()
            self.assertIn(str(dataset.config_path()), str(caught.exception))

    def test_a_derivative_that_is_named_needs_no_config(self):
        # the stored recordings of a project whose config is not converted
        # load by name; without a name the config is read, and raises
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            self.assertIs(dataset.preprocess(REC, "d1"), PreprocessStatus.WRITTEN)
            stored = dataset.load_preprocessed(REC, "d1")
            _write_config(root, OLD_FILE)
            self.assertEqual(dataset.preprocessed("d1"), [REC])
            again = dataset.load_preprocessed(REC, "d1")
            self.assertIsInstance(again, Preprocessed)
            pd.testing.assert_frame_equal(again.data, stored.data)
            self.assertEqual((again.fs, again.fits, again.config), (stored.fs, stored.fits, stored.config))
            self.assertEqual(Dataset(root, derivative="d1").preprocessed(), [REC])
            self.assertEqual(len(dataset.derivative("d1").recordings), 1)
            self.assertEqual(dataset.derivatives(), ["d1"])
            self.assertEqual(dataset.recordings(), [REC])
            for call in (dataset.preprocessed, dataset.derivative,
                         lambda: dataset.default_derivative,
                         lambda: dataset.load_preprocessed(REC)):
                with self.assertRaisesRegex(ValueError, "behapy.convert"):
                    call()
            # preprocess needs the config, whatever the name
            before = _files(root)
            for target in (dataset, Dataset(root, derivative="d2")):
                with self.assertRaisesRegex(ValueError, "behapy.convert"):
                    target.preprocess(REC, "d2", overwrite=True)
            self.assertEqual(_files(root), before)


class OverridesTests(unittest.TestCase):
    """The settings file of one recording, ``<stem>_preprocess.json``."""

    def test_the_file(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            fn = dataset.overrides_path(REC)
            self.assertEqual(
                fn,
                Path(root) / "derivatives/preprocess/sub-s1/ses-a"
                / "sub-s1_ses-a_task-t_run-1_label-L_preprocess.json",
            )
            self.assertEqual(dataset.load_overrides(REC), {})
            overrides = {
                "downsample_factor": 16,
                "reject_start_s": 10,
                "normalisation": {"isosbestic": "sequential"},
                "detrend": {"scale": False},
                "joint": {"reference_window": [300, 900], "gap_step_kind": "keep"},
            }
            dataset.save_overrides(REC, overrides)
            self.assertEqual(list(_files(root)), [fn.relative_to(root).as_posix()])
            stored = json.loads(fn.read_text())
            self.assertEqual(stored, overrides)
            self.assertEqual(dataset.load_overrides(REC), overrides)
            self.assertEqual(dataset.load_overrides(OTHER), {})
            # the dict that was given is not changed
            self.assertEqual(overrides["joint"]["reference_window"], [300, 900])
            # an empty dict removes the file, and so do sections that hold nothing
            dataset.save_overrides(REC, {})
            self.assertFalse(fn.exists())
            dataset.save_overrides(REC, {})
            dataset.save_overrides(REC, overrides)
            dataset.save_overrides(REC, {"joint": {}})
            self.assertFalse(fn.exists())

    def test_what_the_file_cannot_hold(self):
        refused = {
            "default_derivative": {"default_derivative": "dff"},
            "joint.n_start": {"joint": {"n_start": 4}},
            "'colour'": {"colour": "red"},
            "'sequential'": {"sequential": {}},
            "'downsample'": {"downsample": {"factor": 16}},
            "fixed_steps": {"fixed_steps": [100.0]},   # the layout of the old file
            "normalisation.isosbestic": {"normalisation": {"isosbestic": "fit"}},
            "normalisation.raw": {"normalisation": {"raw": "joint"}},
            "joint.reference_window": {"joint": {"reference_window": [900, 300]}},
            "joint.fixed_steps": {"joint": {"fixed_steps": [100.0]}},
            "joint.gap_step_kind": {"joint": {"gap_step_kind": "tonic"}},
            "downsample_factor": {"downsample_factor": 1.5},
            "reject_start_s": {"reject_start_s": -10},
        }
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            fn = dataset.overrides_path(REC)
            for named, overrides in refused.items():
                with self.subTest(named=named):
                    # from save_overrides, and nothing is written
                    with self.assertRaisesRegex(ValueError, named):
                        dataset.save_overrides(REC, overrides)
                    self.assertEqual(_files(root), {})
                    # and from load_overrides of a file written by hand,
                    # with the file named
                    fn.parent.mkdir(parents=True, exist_ok=True)
                    fn.write_text(json.dumps(overrides))
                    with self.assertRaisesRegex(ValueError, named) as caught:
                        dataset.load_overrides(REC)
                    self.assertIn(str(fn), str(caught.exception))
                    fn.unlink()
                    fn.parent.rmdir()
                    fn.parent.parent.rmdir()
                    fn.parent.parent.parent.rmdir()
                    fn.parent.parent.parent.parent.rmdir()
            for overrides in ([1], "x", None):
                with self.assertRaises(ValueError):
                    dataset.save_overrides(REC, overrides)
            fn.parent.mkdir(parents=True)
            fn.write_text("{not json")
            with self.assertRaisesRegex(ValueError, "not JSON"):
                dataset.load_overrides(REC)

    def test_the_method_of_one_recording(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, (REC, OTHER))
            for rec in (REC, OTHER):
                self.assertIs(dataset.preprocess(rec, "config"), PreprocessStatus.WRITTEN)
            dataset.save_overrides(REC, {"normalisation": {"isosbestic": "debleach"}})
            for rec in (REC, OTHER):
                self.assertIs(dataset.preprocess(rec, "settings"), PreprocessStatus.WRITTEN)
            # the method of that recording changes
            self.assertEqual(_record(dataset, REC, "config")["method"], "sequential")
            self.assertEqual(_record(dataset, REC, "settings")["method"], "debleach")
            self.assertEqual(
                _record(dataset, REC, "settings")["channels"],
                {"signal": "sig", "control": None, "control_type": None},
            )
            # debleach fits no control: the baseline and the ratio of the
            # control are not stored, and the raw control is
            stored = dataset.load_preprocessed(REC, "settings").data
            self.assertNotIn(("sig", "control_baseline"), stored.columns)
            self.assertNotIn(("sig", "control_ratio"), stored.columns)
            self.assertIn(("sig", "control_raw"), stored.columns)
            self.assertIn(
                ("sig", "control_baseline"), dataset.load_preprocessed(REC, "config").data.columns
            )
            # and the stored files of the other recording are the same, byte for byte
            for ext in ("parquet", "json"):
                self.assertEqual(
                    dataset.preprocessed_path(OTHER, "config", ext).read_bytes(),
                    dataset.preprocessed_path(OTHER, "settings", ext).read_bytes(),
                )
            # the config of the project is as it was
            self.assertEqual(dataset.load_config().normalisation["isosbestic"], "sequential")

    def test_the_downsampling_factor_of_one_recording(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, (REC, OTHER))
            dataset.save_overrides(REC, {"downsample_factor": 2})
            for rec in (REC, OTHER):
                self.assertIs(dataset.preprocess(rec, "dff"), PreprocessStatus.WRITTEN)
            own, other = (dataset.load_preprocessed(rec, "dff") for rec in (REC, OTHER))
            self.assertEqual((own.fs, other.fs), (FS / 2, FS))
            self.assertEqual((len(own.data), len(other.data)), (1000, 2000))
            self.assertEqual(
                (own.config["downsample_factor"], other.config["downsample_factor"]), (2, 1)
            )

    def test_the_start_rejected_for_the_project_and_for_one_recording(self):
        third = RecordingId("s3", "a", "t", "1", "L")
        recordings = (REC, OTHER, third)
        project = {"downsample_factor": 1, "reject_start_s": 10,
                   "normalisation": {"isosbestic": "sequential"}}
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, recordings, config=project)
            dataset.save_overrides(REC, {"reject_start_s": 30.5})
            dataset.save_overrides(third, {"reject_start_s": 0})
            rejections = {rec: dataset.load_rejections(rec) for rec in recordings}
            for rec in recordings:
                self.assertIs(dataset.preprocess(rec, "dff"), PreprocessStatus.WRITTEN)
            stored = {rec: dataset.load_preprocessed(rec, "dff") for rec in recordings}
            # the samples up to the end of the start, both ends included,
            # are trimmed; recording 3 sets none
            first = {rec: fp.index_seconds(pre.data.index)[0] for rec, pre in stored.items()}
            self.assertAlmostEqual(first[REC], 30.6)
            self.assertAlmostEqual(first[OTHER], 10.1)
            self.assertEqual(first[third], 0.0)
            self.assertEqual(
                [len(stored[rec].data) for rec in recordings], [2000 - 306, 2000 - 101, 2000]
            )
            # the value used is in the config of each stored recording
            self.assertEqual(
                [stored[rec].config["reject_start_s"] for rec in recordings], [30.5, 10, 0]
            )
            # the rejected interval of each recording is rejected as before,
            # and its rejections file is as it was
            for rec in recordings:
                dff = stored[rec].data["sig", "dff"]
                t = fp.index_seconds(dff.index)
                self.assertTrue(dff[(t >= 50.0) & (t <= 53.0)].isna().all())
                self.assertEqual(int(dff.isna().sum()), 31)
                self.assertEqual(dataset.load_rejections(rec), rejections[rec])

    def test_settings_of_the_joint_fit_keep_the_other_values_of_the_project(self):
        project = {
            "downsample_factor": 1,
            "joint": {"n_starts": 2, "seed": 3, "control_max_coefficient": 2.0,
                      "gap_step_s": 20.0, "inverted_sensor": True},
        }
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, (REC, OTHER), config=project, duration=400.0)
            # the 3 s rejected at 50 s is a step for this recording only
            dataset.save_overrides(REC, {"joint": {"gap_step_s": 2.0}})
            for rec in (REC, OTHER):
                self.assertIs(dataset.preprocess(rec, "dff"), PreprocessStatus.WRITTEN)
            of_project = PreprocessConfig.from_dict(project).to_dict()["joint"]
            own, other = _record(dataset, REC), _record(dataset, OTHER)
            self.assertEqual(other["settings"], of_project)
            self.assertEqual(own["settings"], {**of_project, "gap_step_s": 2.0})
            # the step is in the fit of that recording, and of no other
            (step,) = own["diagnostics"]["steps"]["instrument_steps"]
            self.assertAlmostEqual(step["time"], 51.5, delta=0.1)
            self.assertLess(step["start"], 50.0)
            self.assertGreater(step["end"], 53.0)
            self.assertEqual(other["diagnostics"]["steps"]["instrument_steps"], [])

    def test_a_settings_file_of_an_earlier_version_stops_the_recording(self):
        with tempfile.TemporaryDirectory() as root:
            config = {"downsample_factor": 1, "joint": {"n_starts": 2}}
            dataset = _project(root, (REC, OTHER), config=config)
            old = dataset.rejections_path(REC).with_name(
                f"{REC.stem}_joint-settings.json"
            )
            old.write_text('{"fixed_steps": [100.0]}')
            before = _files(root)
            with self.assertRaises(ValueError) as caught:
                dataset.preprocess(REC, "dff")
            message = str(caught.exception)
            self.assertIn(str(old), message)
            self.assertIn("behapy convert", message)
            self.assertIn(dataset.overrides_path(REC).name, message)
            # nothing is written, with overwrite either
            with self.assertRaises(ValueError):
                dataset.preprocess(REC, "dff", overwrite=True)
            self.assertEqual(_files(root), before)
            # the other recording is processed
            self.assertIs(dataset.preprocess(OTHER, "dff"), PreprocessStatus.WRITTEN)
            # after the conversion the recording is processed with its settings
            from behapy import convert

            convert.convert_project(root, apply=True)
            self.assertFalse(old.exists())
            self.assertEqual(dataset.load_overrides(REC), {})
            # its fixed step is a rejected interval marked "instrument"
            self.assertIn(Interval(99.0, 101.0, "instrument"), dataset.load_rejections(REC))
            self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)
            (step,) = _record(dataset, REC)["diagnostics"]["steps"]["instrument_steps"]
            self.assertAlmostEqual(step["time"], 100.0, delta=0.1)
            self.assertTrue(step["marked"])

    def test_settings_that_do_not_load_stop_the_recording_before_anything_is_written(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            fn = dataset.overrides_path(REC)
            fn.write_text('{"joint": {"n_start": 4}}')
            before = _files(root)
            with self.assertRaisesRegex(ValueError, "joint.n_start"):
                dataset.preprocess(REC, "dff")
            self.assertEqual(_files(root), before)


class PreprocessTests(unittest.TestCase):
    def test_the_name_given_wins_over_the_derivative_of_the_dataset(self):
        with tempfile.TemporaryDirectory() as root:
            _project(root)
            dataset = Dataset(root, derivative="default")
            self.assertIs(dataset.preprocess(REC, "named"), PreprocessStatus.WRITTEN)
            self.assertEqual(dataset.derivatives(), ["named"])
            self.assertTrue(dataset.preprocessed_path(REC, "named").exists())
            self.assertFalse((Path(root) / "derivatives" / "default").exists())
            # without a name, the derivative of the dataset
            self.assertIs(dataset.preprocess(REC), PreprocessStatus.WRITTEN)
            self.assertEqual(dataset.derivatives(), ["default", "named"])

    def test_a_json_file_without_its_parquet_file_counts_as_a_stored_result(self):
        # the JSON file is written first: a write that was interrupted
        # leaves it alone, and overwrite writes the recording again
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)
            whole = _files(root)
            dataset.preprocessed_path(REC, "dff", "parquet").unlink()
            before = _files(root)
            self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.EXISTS)
            self.assertEqual(_files(root), before)
            self.assertIs(
                dataset.preprocess(REC, "dff", overwrite=True), PreprocessStatus.WRITTEN
            )
            self.assertEqual(set(_files(root)), set(whole))
            self.assertEqual(len(dataset.load_preprocessed(REC, "dff").data), 2000)

    def test_a_parquet_file_without_its_json_file_is_the_old_format(self):
        # nothing says which version wrote it, so nothing is written into
        # its folder, with overwrite or without
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, (REC, OTHER))
            self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)
            dataset.preprocessed_path(REC, "dff", "json").unlink()
            before = _files(root)
            logging.disable(logging.WARNING)
            self.addCleanup(logging.disable, logging.NOTSET)
            for rec in (REC, OTHER):
                for overwrite in (False, True):
                    self.assertIs(
                        dataset.preprocess(rec, "dff", overwrite=overwrite),
                        PreprocessStatus.OLD_FORMAT,
                    )
            self.assertEqual(_files(root), before)
            with self.assertRaisesRegex(OldFormatError, "earlier version"):
                dataset.load_preprocessed(REC, "dff")

    def test_a_signal_without_a_reference_takes_the_method_for_raw(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            frame = _frame()
            for channel in ("sig", "ctl"):
                dataset.raw_path(REC, channel).parent.mkdir(parents=True, exist_ok=True)
                np.save(dataset.raw_path(REC, channel), frame[channel].to_numpy())
                with open(dataset.raw_path(REC, channel, "json"), "w") as f:
                    # two signals, neither with a reference
                    json.dump({"fs": FS, "start_time": 0.0, "type": "signal"}, f)
            dataset.save_rejections(REC, IntervalTree())
            _write_config(root, {"downsample_factor": 1, "normalisation": {"raw": "debleach"}})
            self.assertIs(dataset.preprocess(REC, "dff"), PreprocessStatus.WRITTEN)
            stored = dataset.load_preprocessed(REC, "dff")
            for channel in ("sig", "ctl"):
                record = stored.fits[channel]
                self.assertEqual(record["method"], "debleach")
                self.assertEqual(
                    record["channels"],
                    {"signal": channel, "control": None, "control_type": None},
                )

    def test_stored_recordings_of_earlier_records_are_the_old_format(self):
        # a JSON file that an earlier version wrote has no format_version,
        # whatever its record: the flat record of earlier 0.9.0 drafts, the oldest
        # form and none. Such a recording is not loaded, and its files stay
        # as they are
        records = {
            "flat": {"sig": {"sig": {"a1": 0.1, "a2": 0.2, "b1": 10.0, "b2": 100.0, "scale": 1.0},
                             "ctl": {"a1": 0.1, "a2": 0.2, "b1": 10.0, "b2": 100.0, "scale": 1.0},
                             "const": 0.0, "slope": 1.0, "method": "sequential",
                             "zero_level": "regression"}},
            "oldest": {"sig": {"sig": {"a1": 0.1, "a2": 0.2, "b1": 10.0, "b2": 100.0},
                               "ctl": {"a1": 0.1, "a2": 0.2, "b1": 10.0, "b2": 100.0}}},
            "empty": {},
        }
        try:
            from behapy import visuals
        except ImportError:  # the viewer needs panel and holoviews
            visuals = None
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root)
            for name, record in records.items():
                with self.subTest(record=name):
                    self.assertIs(dataset.preprocess(REC, name), PreprocessStatus.WRITTEN)
                    self.assertIsInstance(dataset.load_preprocessed(REC, name), Preprocessed)
                    fn = dataset.preprocessed_path(REC, name, "json")
                    fn.write_text(json.dumps({"fs": FS, "fit_params": record}))
                    before = _files(root)
                    for call in (
                        lambda: dataset.load_preprocessed(REC, name),
                        lambda: dataset.derivative(name),
                    ):
                        with self.assertRaisesRegex(OldFormatError, "earlier version"):
                            call()
                    # a Dataset does not read again the files that it wrote
                    # itself, so the check is that of a new one
                    self.assertIs(
                        Dataset(root).preprocess(REC, name, overwrite=True),
                        PreprocessStatus.OLD_FORMAT,
                    )
                    if visuals is not None:
                        viewer = visuals.PreprocessViewer(bidsroot=root, name=name)
                        with self.assertRaisesRegex(OldFormatError, "earlier version"):
                            viewer.on_row_select(SimpleNamespace(new=[0]))
                    self.assertEqual(_files(root), before)


class CommandTests(unittest.TestCase):
    """The ``preprocess`` command."""

    def setUp(self):
        from behapy import console

        self.console = console
        logging.disable(logging.ERROR)
        self.addCleanup(logging.disable, logging.NOTSET)

    def test_a_config_that_does_not_load_stops_the_command(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, (REC, OTHER))
            _write_config(root, OLD_FILE)
            before = _files(root)
            # once, before the first recording, and not once for each
            calls = []
            preprocess = Dataset.preprocess
            Dataset.preprocess = lambda *args, **kwargs: calls.append(args)
            try:
                with self.assertRaisesRegex(ValueError, "behapy.convert"):
                    self.console.preprocess(root, "dff")
            finally:
                Dataset.preprocess = preprocess
            self.assertEqual(calls, [])
            self.assertEqual(_files(root), before)
            self.assertEqual(dataset.derivatives(), [])
            # from the shell: one line with the message, and status 1
            err = io.StringIO()
            with redirect_stderr(err), redirect_stdout(io.StringIO()) as out:
                status = self.console.main(["preprocess", str(root), "dff"])
            self.assertEqual(status, 1)
            self.assertTrue(err.getvalue().startswith("ERROR: "), err.getvalue())
            self.assertIn("behapy convert", err.getvalue())
            self.assertIn(str(dataset.config_path()), err.getvalue())
            self.assertEqual(out.getvalue(), "")
            self.assertEqual(_files(root), before)

    def test_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, (REC, OTHER))
            counts = self.console.preprocess(root, "dff")
            self.assertEqual(counts, self.console.PreprocessCounts("dff", written=2))
            self.assertEqual(dataset.preprocessed("dff"), [REC, OTHER])
            first = _files(root)
            # a changed config reaches the stored files only with overwrite
            _write_config(root, {"downsample_factor": 1,
                                 "normalisation": {"isosbestic": "debleach"}})
            counts = self.console.preprocess(root, "dff")
            self.assertEqual(counts, self.console.PreprocessCounts("dff", exists=2))
            stored = {n: c for n, c in _files(root).items() if n.startswith("derivatives/dff")}
            self.assertEqual(stored, {n: c for n, c in first.items() if n in stored})
            counts = self.console.preprocess(root, "dff", overwrite=True)
            self.assertEqual(counts, self.console.PreprocessCounts("dff", written=2))
            for rec in (REC, OTHER):
                self.assertEqual(_record(dataset, rec)["method"], "debleach")

    def test_a_recording_that_raises_does_not_stop_the_ones_after_it(self):
        recs = [RecordingId("s0", "a", "t", "1", "L"), REC, OTHER]
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, recs)
            # the first recording in sorted order cannot be fitted
            np.save(dataset.raw_path(recs[0], "sig"), np.zeros(2000))
            self.assertEqual(dataset.recordings()[0], recs[0])
            counts = self.console.preprocess(root, "dff")
            self.assertEqual(
                counts, self.console.PreprocessCounts("dff", written=2, failed=1)
            )
            self.assertEqual(dataset.preprocessed("dff"), [REC, OTHER])
            # from the shell: the counts, and status 1 for the failure
            with redirect_stdout(io.StringIO()) as out:
                status = self.console.main(["preprocess", str(root), "dff"])
            self.assertEqual(status, 1)
            self.assertEqual(
                out.getvalue(),
                "Derivative 'dff': 0 written, 2 already stored, 0 without a "
                "rejections file, 1 failed.\n",
            )


class DashboardConfigTests(unittest.TestCase):
    """The config panel of the dashboard, through its callbacks."""

    PARTIAL = {
        "default_derivative": "dff",
        "downsample_factor": 1,
        "normalisation": {"isosbestic": "sequential"},
        "joint": {"reference_window": [50.0, 150.0], "gap_step_s": 5.0, "gap_step_kind": "keep",
                  "min_step": 0.02, "n_starts": 4, "seed": 9},
    }

    def setUp(self):
        try:
            from behapy import visuals
        except ImportError as e:  # the dashboard needs panel and holoviews
            self.skipTest(f"behapy.visuals not importable: {e}")
        self.visuals = visuals

    def test_moving_a_setting_changes_exactly_its_key(self):
        moves = [
            # one of each card: the widget, its new value, section and key
            ("downsample_factor", 4, None, "downsample_factor"),
            ("reject_start_s", 10.0, None, "reject_start_s"),
            ("control", "detrend", "normalisation", "control"),
            ("detrend_hp_cutoff", 0.2, "detrend", "hp_cutoff"),
            ("joint_control_max_coefficient", None, "joint", "control_max_coefficient"),
            ("joint_control_ranges", [0.05, 0.5], "joint", "control_ranges"),
            ("joint_reference_window", [10.0, 120.0], "joint", "reference_window"),
            # an empty window is null in the file
            ("joint_reference_window", [], "joint", "reference_window"),
            ("joint_gap_step_s", None, "joint", "gap_step_s"),
            ("joint_gap_step_kind", "instrument", "joint", "gap_step_kind"),
            ("joint_min_step", 0.05, "joint", "min_step"),
            ("joint_n_starts", 2, "joint", "n_starts"),
            ("joint_seed", 3, "joint", "seed"),
        ]
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, config=self.PARTIAL)
            first = _files(root)
            dashboard = self.visuals.PreprocessDashboard(root)
            panel = dashboard.preprocess_config
            # opening the project writes nothing
            self.assertEqual(_files(root), first)
            self.assertEqual(panel.config, dataset.load_config())
            expected = dataset.load_config().to_dict()
            for widget, value, section, key in moves:
                with self.subTest(widget=widget):
                    setattr(panel, widget, value)
                    if widget == "joint_reference_window" and not value:
                        value = None
                    if section is None:
                        expected[key] = value
                    else:
                        expected[section][key] = value
                    # exactly its key changed in the file
                    stored = json.loads(dataset.config_path().read_text())
                    self.assertEqual(stored, expected)
                    # the file holds no key that from_dict refuses, and loads
                    with self.assertNoLogs(level="WARNING"):
                        loaded = dataset.load_config()
                    self.assertEqual(loaded.to_dict(), expected)
                    self.assertEqual(panel.config, loaded)
                    # the key without a widget keeps the value of the file
                    self.assertEqual(stored["default_derivative"], "dff")
            self.assertIsNone(dataset.load_config().joint.control_max_coefficient)
            # nothing but the config was written
            self.assertEqual(
                {n for n, c in _files(root).items() if first.get(n) != c},
                {"etc/preprocess.json"},
            )
            # the fit that the dashboard draws takes the config of the panel
            normalise, fitted = fp.normalise, []

            def keep(raw, config, **kw):
                fitted.append(normalise(raw, config, **kw))
                return fitted[-1]

            with mock.patch("behapy.dataset.normalise", side_effect=keep):
                dashboard.on_selection_change(SimpleNamespace(new=[0]))
                dashboard.update_normalised()
            self.assertGreaterEqual(len(fitted), 1)
            self.assertEqual(fitted[-1].fits["sig"]["method"], "sequential")
            self.assertEqual(fitted[-1].config, panel.config.to_dict())
            self.assertIs(dashboard.normalised, fitted[-1])
            # downsampled by 4, and the first 10 s rejected
            times = fp.index_seconds(dashboard.raw_recording.data.index)
            self.assertEqual(len(times), 500)
            self.assertEqual(len(dashboard.normalised.data), int((times > times[0] + 10.0).sum()))
            self.assertGreater(fp.index_seconds(dashboard.normalised.data.index)[0], 10.0)

    def test_the_widgets_show_the_file(self):
        with tempfile.TemporaryDirectory() as root:
            _project(root, config=OTHER_VALUES)
            first = _files(root)
            panel = self.visuals.PreprocessDashboard(root).preprocess_config
            self.assertEqual(_files(root), first)
            shown = {
                "downsample_factor": 16, "reject_start_s": 12.5,
                "raw": "debleach", "isosbestic": "sequential",
                "control": "detrend", "ratiometric": "debleach",
                "detrend_hp_numtaps": 301, "detrend_hp_cutoff": 1, "detrend_scale": False,
                "detrend_lp_numtaps": 201, "detrend_lp_cutoff": 2.5,
                "joint_inverted_sensor": True, "joint_control_ranges": [0.1, 1],
                "joint_control_min_samples": 20.5, "joint_control_max_coefficient": None,
                "joint_reference_window": [300.0, 900.0],
                "joint_gap_step_s": None, "joint_gap_step_kind": "keep", "joint_min_step": 0, "joint_n_starts": 4,
                "joint_seed": 7,
            }
            self.assertEqual({name: getattr(panel, name) for name in shown}, shown)
            self.assertEqual(set(panel._SETTINGS), set(shown))

    def test_before_a_root_is_set_a_setting_changes_no_default(self):
        defaults = json.dumps(PreprocessConfig().to_dict())
        panel = self.visuals.PreprocessConfigPanel()
        panel.detrend_hp_cutoff = 0.5
        panel.joint_control_ranges = [0.5]
        panel.raw = "debleach"
        self.assertEqual(panel.config.detrend.hp_cutoff, 0.5)
        self.assertEqual(json.dumps(PreprocessConfig().to_dict()), defaults)
        self.assertEqual(
            json.dumps(self.visuals.PreprocessConfigPanel().config.to_dict()), defaults
        )

    def test_a_refused_value_puts_the_widget_back(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, config=self.PARTIAL)
            first = _files(root)
            panel = self.visuals.PreprocessDashboard(root).preprocess_config
            config = panel.config
            panel.joint_reference_window = [100.0, 50.0]
            self.assertIn("'joint.reference_window'", panel.error)
            self.assertEqual(panel.joint_reference_window, [50.0, 150.0])
            self.assertEqual(panel.config, config)
            self.assertEqual(_files(root), first)
            panel.reject_start_s = -5.0
            self.assertIn("'reject_start_s'", panel.error)
            self.assertEqual(panel.reject_start_s, 0.0)
            self.assertEqual(panel.config, config)
            self.assertEqual(_files(root), first)
            # the next value that loads is saved, and clears the message
            panel.joint_reference_window = [60.0, 150.0]
            self.assertEqual(panel.error, "")
            self.assertEqual(list(dataset.load_config().joint.reference_window), [60.0, 150.0])

    def test_after_a_root_that_does_not_load_nothing_is_written(self):
        with tempfile.TemporaryDirectory() as good, tempfile.TemporaryDirectory() as bad:
            _project(good, config=self.PARTIAL)
            _project(bad, config=OLD_FILE)
            panel = self.visuals.PreprocessConfigPanel()
            panel.bidsroot = good
            before = _files(good), _files(bad)
            with self.assertRaises(ValueError):
                panel.bidsroot = bad
            panel.joint_n_starts = 2
            self.assertEqual(panel.config.joint.n_starts, 2)
            self.assertEqual((_files(good), _files(bad)), before)

    def test_every_dashboard_has_a_panel_of_its_own(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            _project(a, config={"downsample_factor": 1})
            _project(b, config={"downsample_factor": 2})
            first, second = (self.visuals.PreprocessDashboard(root) for root in (a, b))
            self.assertIsNot(first.preprocess_config, second.preprocess_config)
            self.assertEqual(first.preprocess_config.downsample_factor, 1)
            self.assertEqual(second.preprocess_config.downsample_factor, 2)
            second.preprocess_config.downsample_factor = 8
            self.assertEqual(Dataset(a).load_config().downsample_factor, 1)
            self.assertEqual(Dataset(b).load_config().downsample_factor, 8)

    def test_a_config_that_does_not_load_ends_the_constructor(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(root, config=OLD_FILE)
            before = _files(root)
            # every time: a second dashboard does not open with the defaults
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "'downsample'") as caught:
                    self.visuals.PreprocessDashboard(root)
                self.assertIn("behapy convert", str(caught.exception))
                self.assertIn(str(dataset.config_path()), str(caught.exception))
                self.assertEqual(_files(root), before)
            # converted, it opens
            from behapy import convert

            convert.convert_project(root, apply=True)
            dashboard = self.visuals.PreprocessDashboard(root)
            self.assertEqual(dashboard.preprocess_config.downsample_factor, 1)
            self.assertEqual(dashboard.preprocess_config.isosbestic, "sequential")

    def test_no_removed_option_is_left(self):
        source = (SRC / "visuals.py").read_text()
        removed = (
            "debleach_fit_points", "debleach_dynamic_fit", "debleach_window_length",
            "debleach_step", "sequential_fit_signal_limit", "sequential_inverted_sensor",
            "sequential_dynamic_fit", "sequential_window_length", "sequential_step",
            "joint_window_length", "joint_step", "joint_method", "joint_maxiter",
            "exp_fit_points", "exp_fit_function",
        )
        for name in removed:
            self.assertNotIn(name, source)
            self.assertFalse(hasattr(self.visuals.PreprocessConfigPanel, name), name)
        # one class of that name in the package: that of behapy.config
        self.assertIs(self.visuals.PreprocessConfig, PreprocessConfig)
        self.assertEqual(len(self.visuals.PreprocessConfigPanel._SETTINGS), 21)
        # the four selectors take their choices from the registry
        panel = self.visuals.PreprocessConfigPanel()
        self.assertEqual(
            panel.param.raw.objects,
            [name for name, method in fp.METHODS.items() if not method.needs_control],
        )
        for name in ("isosbestic", "control", "ratiometric"):
            self.assertEqual(panel.param[name].objects, list(fp.METHODS))


class ConfigFieldsTests(unittest.TestCase):
    """The description of the keys of the config, for generated forms."""

    def test_every_key_but_the_default_derivative_in_the_order_of_the_dict_form(self):
        names = []
        for key, value in DEFAULTS.items():
            if key == "default_derivative":
                continue
            names += [f"{key}.{k}" for k in value] if isinstance(value, dict) else [key]
        self.assertEqual([f.name for f in CONFIG_FIELDS], names)
        self.assertEqual(len(CONFIG_FIELDS), 21)
        for f in CONFIG_FIELDS:
            with self.subTest(field=f.name):
                self.assertIsInstance(f, ConfigField)
                self.assertEqual(
                    f.name, f.key if f.section is None else f"{f.section}.{f.key}"
                )
                self.assertTrue(f.label and f.help)
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    f.default = 1

    def test_the_defaults_are_those_of_the_config(self):
        config = PreprocessConfig()
        for f in CONFIG_FIELDS:
            with self.subTest(field=f.name):
                if f.section is None:
                    expected = DEFAULTS[f.key]
                    self.assertEqual(f.default, getattr(config, f.key))
                else:
                    expected = DEFAULTS[f.section][f.key]
                # a tuple where the dict form has a list
                if isinstance(expected, list):
                    self.assertIsInstance(f.default, tuple)
                    self.assertEqual(list(f.default), expected)
                else:
                    self.assertEqual(_typed(f.default), _typed(expected))

    def test_the_kinds_are_what_the_config_checks(self):
        # a value of the kind loads, and one of another kind raises with
        # the name of the key
        good = {
            "method": "debleach", "bool": False, "whole": 3, "number": 0.5,
            "seconds": 10.0, "number or null": None, "numbers or null": [0.1, 1.0],
            "window": [10.0, 20.0], "choice": "keep",
        }
        bad = {
            "method": "fit", "bool": 1, "whole": 1.5, "number": "1",
            "seconds": -1.0, "number or null": "x", "numbers or null": 3.0,
            "window": [20.0, 10.0], "choice": "tonic",
        }
        self.assertEqual(
            {f.kind for f in CONFIG_FIELDS}, set(good)
        )
        for f in CONFIG_FIELDS:
            with self.subTest(field=f.name):
                def partial(value):
                    return {f.key: value} if f.section is None else {f.section: {f.key: value}}

                check_config_dict(partial(good[f.kind]))
                with self.assertRaisesRegex(ValueError, f.name.replace(".", r"\.")):
                    check_config_dict(partial(bad[f.kind]))

    def test_the_methods_and_whether_each_needs_a_control(self):
        methods = {f.key: f for f in CONFIG_FIELDS if f.kind == "method"}
        self.assertEqual(list(methods), list(REFERENCE_TYPES))
        self.assertEqual(methods["raw"].choices, ("debleach", "detrend"))
        self.assertEqual(
            methods["raw"].choices,
            tuple(m for m in fp.METHODS if not fp.METHODS[m].needs_control),
        )
        for key in ("isosbestic", "control", "ratiometric"):
            self.assertEqual(methods[key].choices, tuple(fp.METHODS))
        for f in CONFIG_FIELDS:
            self.assertEqual(f.choices is None, f.kind not in ("method", "choice"))
            if f.kind == "method":
                self.assertIn(f.default, f.choices)

    def test_the_dashboard_takes_its_widgets_from_the_fields(self):
        try:
            from behapy import visuals
        except ImportError as e:  # the dashboard needs panel and holoviews
            self.skipTest(f"behapy.visuals not importable: {e}")
        panel = visuals.PreprocessConfigPanel
        by_name = {f.name: f for f in CONFIG_FIELDS}
        self.assertEqual(len(panel._SETTINGS), len(CONFIG_FIELDS))
        for widget, (section, key, kind) in panel._SETTINGS.items():
            with self.subTest(widget=widget):
                f = by_name[key if section is None else f"{section}.{key}"]
                self.assertEqual(kind, f.kind)
                self.assertEqual(panel.param[widget].label, f.label)
                self.assertEqual(panel.param[widget].doc, f.help)


class UpdateOverridesTests(unittest.TestCase):
    """Changing some settings of a recording and keeping the others."""

    OTHER_KEYS = {"normalisation": {"isosbestic": "sequential"}, "joint": {"n_starts": 2}}

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.root, True)
        self.dataset = Dataset(self.root)
        self.fn = self.dataset.overrides_path(REC)

    def test_changes_are_merged_key_by_key(self):
        dataset = self.dataset
        dataset.save_overrides(REC, self.OTHER_KEYS)
        changes = {"joint": {"reference_window": [100, 200]}, "downsample_factor": 4}
        written = dataset.update_overrides(REC, changes)
        expected = {
            "normalisation": {"isosbestic": "sequential"},
            "joint": {"n_starts": 2, "reference_window": [100.0, 200.0]},
            "downsample_factor": 4,
        }
        self.assertEqual(written, expected)
        self.assertEqual(dataset.load_overrides(REC), expected)
        self.assertEqual(json.loads(self.fn.read_text()), expected)
        # the dict that was given is not changed
        self.assertEqual(changes["joint"], {"reference_window": [100, 200]})
        # a key that is changed again takes its new value, and the others stay
        dataset.update_overrides(REC, {"joint": {"n_starts": 3}})
        self.assertEqual(dataset.load_overrides(REC)["joint"],
                         {"n_starts": 3, "reference_window": [100.0, 200.0]})
        # the other recording has no file
        self.assertEqual(_files(self.root).keys(), {self.fn.relative_to(self.root).as_posix()})

    def test_removed_keys_take_the_value_of_the_project(self):
        dataset = self.dataset
        dataset.save_overrides(
            REC, {**self.OTHER_KEYS, "joint": {"n_starts": 2, "gap_step_kind": "keep"}}
        )
        # a key of a section, given as one string
        self.assertEqual(
            dataset.update_overrides(REC, remove="joint.gap_step_kind"), self.OTHER_KEYS
        )
        # a key that the file does not hold is passed over
        self.assertEqual(
            dataset.update_overrides(REC, remove=["joint.seed", "downsample_factor"]),
            self.OTHER_KEYS,
        )
        # a section left without keys goes, and so does a section removed whole
        self.assertEqual(
            dataset.update_overrides(REC, remove=["joint.n_starts"]),
            {"normalisation": {"isosbestic": "sequential"}},
        )
        dataset.save_overrides(REC, self.OTHER_KEYS)
        self.assertEqual(
            dataset.update_overrides(REC, {"downsample_factor": 2}, remove=["joint"]),
            {"normalisation": {"isosbestic": "sequential"}, "downsample_factor": 2},
        )
        # and the file goes when nothing is left
        self.assertEqual(
            dataset.update_overrides(REC, remove=["normalisation", "downsample_factor"]), {}
        )
        self.assertFalse(self.fn.exists())
        self.assertEqual(dataset.update_overrides(REC, remove="joint"), {})
        self.assertEqual(_files(self.root), {})

    def test_nothing_is_written_when_a_call_is_refused(self):
        dataset = self.dataset
        dataset.save_overrides(REC, self.OTHER_KEYS)
        before = _files(self.root)
        refused = {
            # the changes, checked as save_overrides checks them
            "default_derivative": ({"default_derivative": "dff"}, ()),
            "joint.n_start": ({"joint": {"n_start": 4}}, ()),
            "joint.reference_window": ({"joint": {"reference_window": [9, 3]}}, ()),
            # a name to remove that the config does not have
            "'joint.n_start'": (None, ["joint.n_start"]),
            "'default_derivative'": (None, ["default_derivative"]),
            "'sequential'": (None, "sequential"),
            # a key both changed and removed, also with its section
            "'joint.n_starts'": ({"joint": {"n_starts": 4}}, ["joint.n_starts"]),
            "'joint'": ({"joint": {"n_starts": 4}}, ["joint"]),
        }
        for named, (changes, remove) in refused.items():
            with self.subTest(named=named):
                with self.assertRaisesRegex(ValueError, named):
                    dataset.update_overrides(REC, changes, remove=remove)
                self.assertEqual(_files(self.root), before)

    def test_a_file_that_does_not_load_is_reported_and_not_written(self):
        self.fn.parent.mkdir(parents=True, exist_ok=True)
        self.fn.write_text('{"joint": {"step": 20}}')
        before = _files(self.root)
        for changes, remove in (({"joint": {"n_starts": 1}}, ()), (None, "joint.n_starts")):
            with self.assertRaisesRegex(ValueError, "joint.step") as caught:
                self.dataset.update_overrides(REC, changes, remove=remove)
            self.assertEqual(_files(self.root), before)
        self.assertIn(str(self.fn), str(caught.exception))


if __name__ == "__main__":
    unittest.main()
