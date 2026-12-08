"""detrend: ``detrend_arrays``, the filter settings it takes and their
defaults, the filter cache, rejected samples, what ``normalise`` and
the registry return for the method, its fit record, and the config keys
of earlier versions."""
import importlib
import inspect
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sig

from behapy import fp
from behapy.config import DetrendSettings, PreprocessConfig
from behapy.containers import Preprocessed, Raw
from behapy.dataset import Dataset, PreprocessStatus, RecordingId

DEFAULTS = {
    "hp_numtaps": 1001,
    "hp_cutoff": 0.05,
    "lp_numtaps": 1001,
    "lp_cutoff": 1.0,
}
# The keys of a fit record, in their order
RECORD_KEYS = ["method", "zero_level", "channels", "settings", "baselines", "diagnostics"]


FS = 10.0  # Hz, of every channel below


def _signal(seed=0, duration=600.0, fs=FS):
    """A bleaching channel with noise at all frequencies, as a Series."""
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    t = np.arange(n) / fs
    F = 60 * (1 + 0.4 * np.exp(-t / 60)) * (1 + 0.01 * rng.standard_normal(n))
    index = pd.to_timedelta(t, unit="s")
    index.name = "time"
    return pd.Series(F, index=index, name="sig")


def _detrend(signal, fs=FS, **settings):
    """detrend_arrays on the samples of a channel given as a Series."""
    return fp.detrend_arrays(signal.to_numpy(), fs, **settings)


def _filtered(signal, numtaps, cutoff, pass_zero, fs=FS):
    """The zero-phase FIR filter, straight from scipy."""
    b = sig.firwin(numtaps, cutoff=[cutoff], fs=fs, pass_zero=pass_zero)
    return sig.filtfilt(b, 1, signal.to_numpy())


def _channels(signal, fs=FS):
    """The channel as a recording of one signal without a reference."""
    name = signal.name
    return Raw(signal.to_frame(), fs, {name: "signal"}, {name: None})


def _config(method="detrend", **sections):
    """The default config with ``method`` for every type of reference
    channel, and for a signal without a reference when the method needs
    no control."""
    normalisation = {key: method for key in ("isosbestic", "control", "ratiometric")}
    if not fp.METHODS[method].needs_control:
        normalisation["raw"] = method
    return PreprocessConfig.from_dict({"normalisation": normalisation, **sections})


# Rejected samples of the recordings below: a stretch in the middle, and
# one at each end, where the interpolation repeats the nearest sample
REJECTED = (slice(0, 40), slice(1000, 1030), slice(2500, 3100), slice(5990, 6000))


def _rejected(signal, stretches=REJECTED):
    """The channel with NaN in the stretches, and the mask of those samples."""
    mask = np.zeros(len(signal), dtype=bool)
    for stretch in stretches:
        mask[stretch] = True
    return signal.mask(mask), mask


def _interpolated(signal):
    """The channel as the filters see it: NaN filled along the samples."""
    return signal.interpolate(method="linear", limit_direction="both")


class DetrendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.signal = _signal()
        cls.default = _detrend(cls.signal)

    def test_default_settings(self):
        signal, out = self.signal, self.default
        self.assertIsInstance(out, fp.DetrendFit)
        for values in (out.fhp, out.flp, out.dff):
            self.assertEqual(values.shape, (len(signal),))
            self.assertEqual(values.dtype, np.float64)
        fhp = _filtered(signal, 1001, 0.05, pass_zero=False)
        flp = _filtered(signal, 1001, 1.0, pass_zero=True)
        np.testing.assert_allclose(out.fhp, fhp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out.flp, flp, rtol=1e-12)
        # by default dF/F is relative to the low-pass level of each sample
        np.testing.assert_allclose(out.dff, fhp / flp, rtol=1e-12, atol=1e-14)
        # without ``scale`` it is relative to the mean low-pass level
        unscaled = _detrend(signal, scale=False)
        np.testing.assert_allclose(unscaled.fhp, fhp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            unscaled.dff, fhp / flp.mean(), rtol=1e-12, atol=1e-14
        )
        self.assertGreater(np.abs(unscaled.dff - out.dff).max(), 1e-3)
        # the channel that was passed is not changed, and a list is taken
        # as an array
        before = signal.to_numpy().copy()
        _detrend(signal)
        np.testing.assert_array_equal(signal.to_numpy(), before)
        np.testing.assert_array_equal(
            fp.detrend_arrays(list(before), FS).dff, out.dff
        )
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            fp.detrend_arrays(np.column_stack([before, before]), FS)

    def test_defaults_are_those_of_the_default_config(self):
        # one default for every setting, ``scale`` among them, stated in
        # DetrendSettings: a call without settings gives the output of a
        # call with the default config, to the last bit
        module = importlib.import_module("behapy.fp.detrend")

        section = PreprocessConfig().to_dict()["detrend"]
        self.assertEqual({k: section[k] for k in DEFAULTS}, DEFAULTS)
        self.assertIs(section["scale"], True)
        self.assertEqual(DetrendSettings().to_dict(), section)
        self.assertEqual(
            {
                "hp_numtaps": module.HP_NUMTAPS,
                "hp_cutoff": module.HP_CUTOFF,
                "lp_numtaps": module.LP_NUMTAPS,
                "lp_cutoff": module.LP_CUTOFF,
                "scale": module.SCALE,
            },
            section,
        )
        parameters = inspect.signature(fp.detrend_arrays).parameters
        self.assertEqual(list(parameters), ["F", "fs", *section])
        self.assertEqual({k: parameters[k].default for k in section}, section)
        for name in section:
            self.assertIs(parameters[name].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(fp.METHODS["detrend"].settings, DetrendSettings)
        rejected, _ = _rejected(self.signal)
        run = fp.METHODS["detrend"].run
        for signal in (self.signal, rejected):
            F, fs = signal.to_numpy(), FS
            with_config = _detrend(signal, **section)
            for out in (
                _detrend(signal),
                _detrend(signal, **DetrendSettings().to_dict()),
            ):
                for name in ("fhp", "flp", "dff"):
                    np.testing.assert_array_equal(
                        getattr(out, name), getattr(with_config, name)
                    )
            # the method without settings, and with the default ones
            for result in (run(None, F, None, fs, None), run(None, F, None, fs, DetrendSettings())):
                np.testing.assert_array_equal(result.columns["dff"], with_config.dff)
                self.assertEqual(result.record["settings"], section)
            # normalise without a config, and with the default one
            frame = _channels(signal)
            plain = fp.normalise(frame)
            self.assertIsInstance(plain, Preprocessed)
            default = fp.normalise(frame, PreprocessConfig())
            pd.testing.assert_frame_equal(plain.data, default.data, check_exact=True)
            self.assertEqual((plain.fits, plain.config), (default.fits, default.config))
            self.assertEqual(plain.config, PreprocessConfig().to_dict())
            np.testing.assert_array_equal(
                plain.data[("sig", "dff")].to_numpy(), with_config.dff
            )
            record = plain.fits["sig"]
            self.assertEqual(record["settings"], section)
            self.assertIs(record["settings"]["scale"], True)

    def test_changed_settings_change_the_output(self):
        signal = self.signal
        default = _detrend(signal, scale=True)
        # each key the config writes is read (before, numtaps and cutoff
        # were, which no config has)
        for key, value, column, pass_zero in (
            ("hp_cutoff", 0.5, "fhp", False),
            ("hp_numtaps", 301, "fhp", False),
            ("lp_cutoff", 0.2, "flp", True),
            ("lp_numtaps", 301, "flp", True),
        ):
            out = _detrend(signal, **{key: value, "scale": True})
            settings = {**DEFAULTS, key: value}
            prefix = "hp" if column == "fhp" else "lp"
            expected = _filtered(
                signal,
                settings[f"{prefix}_numtaps"],
                settings[f"{prefix}_cutoff"],
                pass_zero,
            )
            np.testing.assert_allclose(
                getattr(out, column), expected, rtol=1e-12, atol=1e-12, err_msg=key
            )
            difference = np.abs(getattr(out, column) - getattr(default, column)).max()
            self.assertGreater(difference, 0.01, key)
            self.assertGreater(np.abs(out.dff - default.dff).max(), 5e-6, key)
            other = "flp" if column == "fhp" else "fhp"
            np.testing.assert_array_equal(getattr(out, other), getattr(default, other))
        # and the default again afterwards: the filters follow the settings
        again = _detrend(signal, scale=True)
        for name in ("fhp", "flp", "dff"):
            np.testing.assert_array_equal(getattr(again, name), getattr(default, name))

    def test_flp_reads_the_low_pass_settings(self):
        # what ``smooth`` returned is ``flp`` of detrend_arrays
        signal = self.signal
        self.assertFalse(hasattr(fp, "smooth"))
        out = _detrend(signal, lp_cutoff=0.2, lp_numtaps=301)
        np.testing.assert_allclose(
            out.flp, _filtered(signal, 301, 0.2, pass_zero=True), rtol=1e-12
        )
        # the high-pass settings do not reach it
        np.testing.assert_array_equal(
            _detrend(signal, hp_cutoff=0.5, hp_numtaps=301).flp, self.default.flp
        )

    def test_old_keys_raise(self):
        # changed in 0.9.0: the keys of the oldest config format
        # (``detrend.numtaps``, ``detrend.cutoff``, a section ``smooth``)
        # were ignored with one warning each; now the function does not
        # take them and a config that holds them is refused
        signal = self.signal
        for old in ({"numtaps": 301}, {"cutoff": 0.5}):
            with self.assertRaises(TypeError):
                _detrend(signal, **old)
            (key,) = old
            with self.assertRaises(ValueError) as cm:
                PreprocessConfig.from_dict({"detrend": old})
            message = str(cm.exception)
            self.assertIn(f"'detrend.{key}'", message)
            # ... with the keys that the section does have
            for known in (*DEFAULTS, "scale"):
                self.assertIn(known, message)
        with self.assertRaises(ValueError) as cm:
            PreprocessConfig.from_dict({"smooth": {"numtaps": 301, "cutoff": 0.2}})
        self.assertIn("'smooth'", str(cm.exception))
        # the frame function and its config argument are gone:
        # behapy.fp.detrend is the module
        self.assertIs(fp.detrend, importlib.import_module("behapy.fp.detrend"))
        self.assertFalse(callable(fp.detrend))
        with self.assertRaises(TypeError):
            fp.normalise(_channels(signal), {"detrend": {"numtaps": 301}})
        with self.assertNoLogs("behapy", level="WARNING"):
            fp.normalise(_channels(signal), PreprocessConfig())

    def test_values_of_the_wrong_kind_raise(self):
        for key, value in (
            ("hp_numtaps", 301.5),
            ("hp_numtaps", "301"),
            ("lp_numtaps", True),
            ("hp_cutoff", "0.5"),
            ("lp_cutoff", None),
            ("lp_cutoff", float("nan")),
            ("scale", 1),
            ("scale", "yes"),
        ):
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError) as cm:
                    PreprocessConfig.from_dict({"detrend": {key: value}})
                self.assertIn(f"'detrend.{key}'", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            PreprocessConfig.from_dict({"detrend": 0.5})
        self.assertIn("'detrend'", str(cm.exception))
        # a number is kept as it is given
        config = PreprocessConfig.from_dict({"detrend": {"hp_cutoff": 1, "lp_cutoff": 2.5}})
        self.assertIs(type(config.detrend.hp_cutoff), int)
        self.assertEqual(config.to_dict()["detrend"]["lp_cutoff"], 2.5)

    def test_filters_follow_the_sampling_rate(self):
        # The filter was kept for the settings used last, without the
        # sampling rate: after a recording at 10 Hz, one at 20 Hz was
        # filtered with the coefficients for 10 Hz.
        signal = self.signal
        _detrend(signal, fs=10.0)
        out = _detrend(signal, fs=20.0)
        np.testing.assert_allclose(
            out.fhp,
            _filtered(signal, 1001, 0.05, pass_zero=False, fs=20.0),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            out.flp,
            _filtered(signal, 1001, 1.0, pass_zero=True, fs=20.0),
            rtol=1e-12,
        )
        self.assertGreater(np.abs(out.fhp - self.default.fhp).max(), 0.01)
        # and back
        again = _detrend(signal, fs=10.0)
        for name in ("fhp", "flp", "dff"):
            np.testing.assert_array_equal(getattr(again, name), getattr(self.default, name))

    def test_needs_more_than_three_times_as_many_samples_as_taps(self):
        # scipy's filtfilt pads each end by three times the filter length,
        # so with the default 1001 taps detrend needs more than 3003
        # samples; the errors of the other methods quote this limit
        signal = self.signal
        for n, taps in ((3003, {}), (903, {"hp_numtaps": 301, "lp_numtaps": 301})):
            short = signal.iloc[:n]
            with self.assertRaisesRegex(ValueError, f"padlen, which is {n}"):
                _detrend(short, **taps)
            longer = signal.iloc[: n + 1]
            self.assertEqual(_detrend(longer, **taps).dff.size, n + 1)
            # through normalise it is the same error
            with self.assertRaisesRegex(ValueError, f"padlen, which is {n}"):
                fp.normalise(_channels(short), _config(detrend=taps))
        # the limit is that of the longer filter
        with self.assertRaisesRegex(ValueError, "padlen, which is 3003"):
            fp.detrend_arrays(signal.to_numpy()[:1000], FS, lp_numtaps=301)
        # and a channel without a valid sample is not exempt from it
        with self.assertRaisesRegex(ValueError, "padlen, which is 3003"):
            fp.detrend_arrays(np.full(3003, np.nan), FS)

    def test_record(self):
        frame = _channels(self.signal)
        record = fp.normalise(frame, _config()).fits["sig"]
        self.assertEqual(list(record), RECORD_KEYS)
        self.assertEqual(
            record,
            {
                "method": "detrend",
                "zero_level": "highpass",
                "channels": {"signal": "sig", "control": None, "control_type": None},
                "settings": {**DEFAULTS, "scale": True},
                "baselines": {},
                "diagnostics": {},
            },
        )
        config = _config(
            detrend={"hp_cutoff": 0.5, "lp_numtaps": np.int64(301), "scale": False}
        )
        changed = fp.normalise(frame, config).fits["sig"]
        self.assertEqual(
            changed["settings"],
            {
                "hp_numtaps": 1001,
                "hp_cutoff": 0.5,
                "lp_numtaps": 301,
                "lp_cutoff": 1.0,
                "scale": False,
            },
        )
        # the settings are the section of the method in the config that
        # was applied
        self.assertEqual(changed["settings"], config.to_dict()["detrend"])
        self.assertEqual({**changed, "settings": None}, {**record, "settings": None})
        # plain numbers, also for settings given as numpy values, in the
        # record and in the config, which json has to write
        self.assertIs(type(changed["settings"]["lp_numtaps"]), int)
        self.assertEqual(json.loads(json.dumps(changed)), changed)
        self.assertIs(type(config.detrend.lp_numtaps), int)
        self.assertEqual(json.loads(json.dumps(config.to_dict())), config.to_dict())

    def test_the_method_of_the_registry(self):
        signal = self.signal
        method = fp.METHODS["detrend"]
        self.assertEqual(
            (method.name, method.needs_control, method.zero_level, method.settings),
            ("detrend", False, "highpass", DetrendSettings),
        )
        F, fs = signal.to_numpy(), FS
        settings = DetrendSettings(hp_cutoff=0.5, scale=False)
        direct = fp.detrend_arrays(F, fs, hp_cutoff=0.5, scale=False)
        # the method reads neither the times nor a control
        for t, F_control in ((None, None), (np.arange(F.size) / fs, F[::-1])):
            result = method.run(t, F, F_control, fs, settings, names=("one", "other"))
            self.assertIsInstance(result, fp.MethodResult)
            self.assertEqual(list(result.columns), ["highpass", "lowpass", "dff"])
            np.testing.assert_array_equal(result.columns["highpass"], direct.fhp)
            np.testing.assert_array_equal(result.columns["lowpass"], direct.flp)
            np.testing.assert_array_equal(result.columns["dff"], direct.dff)
            # the record without ``channels``, which normalise adds
            self.assertEqual(
                result.record,
                {
                    "method": "detrend",
                    "zero_level": "highpass",
                    "settings": settings.to_dict(),
                    "baselines": {},
                    "diagnostics": {},
                },
            )
        with self.assertRaisesRegex(ValueError, "sampling rate"):
            method.run(None, F, None, None, settings)


class RejectedSamplesTests(unittest.TestCase):
    """Rejected samples (NaN in the channel) are interpolated for the
    filters only: every output is NaN there."""

    @classmethod
    def setUpClass(cls):
        cls.complete = _signal()
        cls.signal, cls.mask = _rejected(cls.complete)
        filled = _interpolated(cls.signal)
        cls.fhp = _filtered(filled, 1001, 0.05, pass_zero=False)
        cls.flp = _filtered(filled, 1001, 1.0, pass_zero=True)

    def test_outputs_are_nan_at_exactly_the_rejected_samples(self):
        mask = self.mask
        self.assertEqual(int(mask.sum()), 680)
        before = self.signal.to_numpy().copy()
        for scale in (True, False):
            out = _detrend(self.signal, scale=scale)
            for name in ("fhp", "flp", "dff"):
                np.testing.assert_array_equal(
                    np.isnan(getattr(out, name)), mask, err_msg=f"{name} {scale}"
                )
        # the channel that was passed is not changed
        np.testing.assert_array_equal(self.signal.to_numpy(), before)
        np.testing.assert_array_equal(self.signal.isna().to_numpy(), mask)

    def test_valid_samples_are_the_filtered_interpolated_channel(self):
        # at the valid samples nothing changes: the filters run over the
        # channel with its rejected samples filled, as before
        valid = ~self.mask
        out = _detrend(self.signal, scale=True)
        np.testing.assert_array_equal(out.fhp[valid], self.fhp[valid])
        np.testing.assert_array_equal(out.flp[valid], self.flp[valid])
        np.testing.assert_array_equal(out.dff[valid], (self.fhp / self.flp)[valid])
        # and the filters did see the filled samples: the output differs
        # from that of the channel before its samples were rejected
        complete = _detrend(self.complete, scale=True)
        self.assertGreater(np.nanmax(np.abs(out.fhp - complete.fhp)), 0.01)

    def test_every_setting_and_every_kind_of_rejected_stretch(self):
        # detrend_arrays is scipy's filters over the channel with its
        # rejected samples filled along the samples: with the default
        # filters and with others, with ``scale`` true and false, without
        # rejected samples, with stretches, with rejected samples at both
        # ends and with a single one
        patterns = {
            "none": (),
            "stretches": (slice(1000, 1030), slice(2500, 3100)),
            "both ends": (slice(0, 40), slice(5990, 6000)),
            "one sample": (slice(2000, 2001),),
            "ends, stretches and single samples": (*REJECTED, slice(2000, 2001), slice(4000, 4001)),
        }
        filters = (
            dict(DEFAULTS),
            {"hp_numtaps": 301, "hp_cutoff": 0.2, "lp_numtaps": 201, "lp_cutoff": 2.0},
            {"hp_numtaps": 501, "hp_cutoff": 0.01, "lp_numtaps": 1001, "lp_cutoff": 0.5},
        )
        for label, stretches in patterns.items():
            signal, mask = _rejected(self.complete, stretches)
            self.assertEqual(int(mask.sum()), sum(s.stop - s.start for s in stretches))
            valid = ~mask
            filled = _interpolated(signal)
            for settings in filters:
                fhp = _filtered(filled, settings["hp_numtaps"], settings["hp_cutoff"], False)
                flp = _filtered(filled, settings["lp_numtaps"], settings["lp_cutoff"], True)
                for scale in (True, False):
                    with self.subTest(rejected=label, scale=scale, **settings):
                        out = _detrend(signal, scale=scale, **settings)
                        for name in ("fhp", "flp", "dff"):
                            np.testing.assert_array_equal(np.isnan(getattr(out, name)), mask)
                        np.testing.assert_array_equal(out.fhp[valid], fhp[valid])
                        np.testing.assert_array_equal(out.flp[valid], flp[valid])
                        if scale:
                            np.testing.assert_array_equal(
                                out.dff[valid], (fhp / flp)[valid]
                            )
                        else:
                            np.testing.assert_allclose(
                                out.dff[valid], fhp[valid] / flp[valid].mean(), rtol=1e-13
                            )

    def test_without_scale_the_mean_is_over_the_valid_samples(self):
        valid = ~self.mask
        out = _detrend(self.signal, scale=False)
        level = self.flp[valid].mean()
        np.testing.assert_allclose(out.dff[valid], self.fhp[valid] / level, rtol=1e-13)
        # against the mean over all samples, the interpolated ones among
        # them, dF/F at the valid samples differs by one constant factor
        before = self.fhp / self.flp.mean()
        self.assertGreater(abs(self.flp.mean() / level - 1), 1e-4)
        np.testing.assert_allclose(
            out.dff[valid] / before[valid], self.flp.mean() / level, rtol=1e-12
        )

    def test_a_recording_without_rejected_samples_has_no_nan(self):
        fhp = _filtered(self.complete, 1001, 0.05, pass_zero=False)
        flp = _filtered(self.complete, 1001, 1.0, pass_zero=True)
        for scale, dff in ((True, fhp / flp), (False, fhp / flp.mean())):
            out = _detrend(self.complete, scale=scale)
            for name in ("fhp", "flp", "dff"):
                self.assertFalse(np.isnan(getattr(out, name)).any())
            np.testing.assert_array_equal(out.fhp, fhp)
            np.testing.assert_array_equal(out.flp, flp)
            np.testing.assert_allclose(out.dff, dff, rtol=1e-13)

    def test_a_channel_without_a_valid_sample_is_all_nan(self):
        signal, mask = _rejected(self.complete, (slice(None),))
        self.assertTrue(mask.all())
        for scale in (True, False):
            out = _detrend(signal, scale=scale)
            for name in ("fhp", "flp", "dff"):
                self.assertTrue(np.isnan(getattr(out, name)).all())
            # and normalise returns it so, without an error
            frame = fp.normalise(_channels(signal), _config(detrend={"scale": scale}))
            self.assertTrue(frame.data.isna().all().all())


def _two_channels(seed=3, duration=900.0, fs=10.0, rejected=(slice(3000, 3900),)):
    """A signal and an isosbestic control that bleach, with one stretch
    of rejected samples in both, as ``fp.reject`` leaves them. Returns
    the recording for ``normalise`` and the mask of the rejected samples."""
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    t = np.arange(n) / fs
    shared = 0.01 * np.sin(2 * np.pi * t / 41.0)
    activity = 0.03 * np.sin(2 * np.pi * t / 13.0) ** 2
    frame = pd.DataFrame(
        {
            "sig": 60 * (0.7 + 0.3 * np.exp(-t / 300)) * (1 + shared + activity)
            * (1 + 0.005 * rng.standard_normal(n)),
            "iso": 80 * (0.8 + 0.2 * np.exp(-t / 200)) * (1 + shared)
            * (1 + 0.005 * rng.standard_normal(n)),
        },
        index=pd.Index(pd.to_timedelta(t, unit="s"), name="time"),
    )
    mask = np.zeros(n, dtype=bool)
    for stretch in rejected:
        mask[stretch] = True
    frame[mask] = np.nan
    return Raw(frame, fs, {"sig": "signal", "iso": "isosbestic"}, {"sig": "iso"}), mask


class NormaliseRejectedTests(unittest.TestCase):
    def test_every_method_gives_nan_at_exactly_the_rejected_samples(self):
        frame, mask = _two_channels()
        self.assertEqual(int(mask.sum()), 900)
        for method in ("detrend", "debleach", "sequential", "joint"):
            with self.subTest(method=method):
                out = fp.normalise(frame, _config(method))
                self.assertEqual(out.fits["sig"]["method"], method)
                for name, column in (("dff", out["sig"]["dff"]), ("z", out.z("sig"))):
                    np.testing.assert_array_equal(
                        column.isna().to_numpy(), mask, err_msg=f"{method} {name}"
                    )

    def test_z_of_detrend_is_taken_over_the_valid_samples(self):
        # normalise takes mean and standard deviation with pandas, which
        # leave NaN out: the interpolated stretch no longer enters them
        frame, mask = _two_channels()
        out = fp.normalise(frame, _config("detrend"))
        for quantity in ("highpass", "lowpass"):
            np.testing.assert_array_equal(
                out.data[("sig", quantity)].isna().to_numpy(), mask
            )
        dff = out.data[("sig", "dff")].to_numpy()[~mask]
        np.testing.assert_allclose(
            out.z("sig").to_numpy()[~mask],
            (dff - dff.mean()) / dff.std(ddof=1),
            rtol=1e-9,
            atol=1e-12,
        )


class TemplatesOnDetrendTests(unittest.TestCase):
    """build_templates leaves out NaN samples, so with the dF/F of
    detrend the rejected samples do not enter the regression."""

    def test_templates_are_the_same_with_and_without_the_rejected_rows(self):
        from behapy.templates import build_templates

        fs, n = 10.0, 9000
        rng = np.random.default_rng(4)
        t = np.arange(n) / fs
        # 150 events, 15 of them inside the rejected stretch (300 to 390 s)
        onsets = np.arange(150) * 6.0 + 1.5
        response = np.zeros(n)
        kernel_t = np.arange(0, 30) / fs
        kernel = 0.05 * (kernel_t / 0.5) ** 3 * np.exp(3 * (1 - kernel_t / 0.5))
        for onset in onsets:
            first = int(round(onset * fs))
            response[first:first + 30] += kernel[: n - first]
        F = 60 * (0.7 + 0.3 * np.exp(-t / 300)) * (1 + response)
        F *= 1 + 0.005 * rng.standard_normal(n)
        signal = pd.Series(
            F, index=pd.Index(pd.to_timedelta(t, unit="s"), name="time"), name="sig"
        )
        signal, mask = _rejected(signal, (slice(3000, 3900),))
        inside = (onsets >= 300) & (onsets < 390)
        self.assertEqual(int(inside.sum()), 15)

        recording = ("s1", "a", "t", "1", "L")
        levels = ["subject", "session", "task", "run", "label"]
        dff = pd.Series(_detrend(signal).dff, index=signal.index)
        np.testing.assert_array_equal(dff.isna().to_numpy(), mask)
        data = pd.concat({recording: dff.to_frame("dff")}, names=levels)
        events = pd.concat(
            {
                recording: pd.DataFrame(
                    {"duration": 0.1},
                    index=pd.MultiIndex.from_arrays(
                        [pd.to_timedelta(onsets, unit="s"), ["a"] * onsets.size],
                        names=["onset", "event_id"],
                    ),
                )
            },
            names=levels,
        )
        plain = build_templates(data, events, (-1, 2), fs=fs, pooling="recording")
        dropped = build_templates(data[~mask], events, (-1, 2), fs=fs, pooling="recording")
        pd.testing.assert_series_equal(plain.templates, dropped.templates, check_exact=True)
        # an event in the rejected stretch has a sample (NaN) in the first form and none in the second
        self.assertEqual(plain.n_events.to_numpy().tolist(), [[150]])
        self.assertEqual(dropped.n_events.to_numpy().tolist(), [[135]])
        self.assertEqual(dropped.n_unmatched.to_numpy().tolist(), [15])
        self.assertTrue(np.isfinite(plain.templates.to_numpy()).all())
        # the response is recovered: its peak is 0.05, 0.5 s after the onset
        template = plain.templates.droplevel(levels + ["event_id"])
        self.assertAlmostEqual(template.idxmax(), 0.5)
        self.assertAlmostEqual(template.max(), 0.05, delta=0.005)


class NormaliseDetrendTests(unittest.TestCase):
    def test_columns_z_and_record(self):
        signal = _signal(seed=1)
        out = fp.normalise(_channels(signal), _config("detrend"))
        self.assertIsInstance(out, Preprocessed)
        self.assertEqual(
            list(out.data.columns),
            [("sig", "dff"), ("sig", "raw"), ("sig", "highpass"), ("sig", "lowpass")],
        )
        self.assertEqual(list(out.data.columns.names), ["signal", "quantity"])
        self.assertEqual(list(out["sig"].columns), ["dff", "raw", "highpass", "lowpass"])
        self.assertTrue(out.data.index.equals(signal.index))
        # the fields of the recording
        self.assertEqual(out.fs, FS)
        self.assertEqual(out.types, {"sig": "signal"})
        self.assertEqual(out.references, {"sig": None})
        self.assertEqual(out.signals, ["sig"])
        self.assertIsNone(out.id)
        self.assertEqual(out.config, _config("detrend").to_dict())
        self.assertEqual(out.data.attrs, {})
        np.testing.assert_array_equal(out["sig"]["raw"].to_numpy(), signal.to_numpy())
        dff = out.data[("sig", "dff")]
        np.testing.assert_allclose(
            out.z("sig"), (dff - dff.mean()) / dff.std()
        )
        # the columns are those of detrend_arrays
        direct = _detrend(signal)
        for quantity, label in (("highpass", "fhp"), ("lowpass", "flp"), ("dff", "dff")):
            np.testing.assert_array_equal(
                out.data[("sig", quantity)].to_numpy(), getattr(direct, label)
            )
        # the method, its zero level and the settings used are recorded,
        # as for the other methods
        self.assertEqual(
            out.fits,
            {
                "sig": {
                    "method": "detrend",
                    "zero_level": "highpass",
                    "channels": {"signal": "sig", "control": None, "control_type": None},
                    "settings": {**DEFAULTS, "scale": True},
                    "baselines": {},
                    "diagnostics": {},
                }
            },
        )
        json.dumps(out.fits)

    def test_changed_hp_cutoff_changes_the_output(self):
        signal = _signal(seed=1)
        default = fp.normalise(_channels(signal), _config("detrend"))
        config = _config("detrend", detrend={"hp_cutoff": 0.5})
        out = fp.normalise(_channels(signal), config)
        difference = out.data[("sig", "dff")] - default.data[("sig", "dff")]
        self.assertGreater(difference.abs().max(), 1e-4)
        np.testing.assert_allclose(
            out.data[("sig", "highpass")],
            _filtered(signal, 1001, 0.5, pass_zero=False),
            rtol=1e-12,
            atol=1e-12,
        )
        self.assertEqual(out.fits["sig"]["settings"]["hp_cutoff"], 0.5)
        self.assertEqual(default.fits["sig"]["settings"]["hp_cutoff"], 0.05)

    def test_detrend_of_a_signal_with_a_reference(self):
        # the method uses no control: the record names none, also for a
        # signal that has a reference channel
        frame, mask = _two_channels()
        out = fp.normalise(frame, _config("detrend"))
        # the raw reference channel is kept, as control_raw
        self.assertEqual(
            list(out.data.columns),
            [
                ("sig", "dff"),
                ("sig", "raw"),
                ("sig", "control_raw"),
                ("sig", "highpass"),
                ("sig", "lowpass"),
            ],
        )
        np.testing.assert_array_equal(
            out["sig"]["control_raw"].to_numpy(), frame.data["iso"].to_numpy()
        )
        self.assertEqual(out.types, {"sig": "signal", "iso": "isosbestic"})
        self.assertEqual(out.references, {"sig": "iso", "iso": None})
        record = out.fits["sig"]
        self.assertEqual(list(record), RECORD_KEYS)
        self.assertEqual(
            record["channels"], {"signal": "sig", "control": None, "control_type": None}
        )
        self.assertEqual(record["baselines"], {})
        self.assertEqual(record["diagnostics"], {})
        self.assertEqual(record["settings"], _config("detrend").to_dict()["detrend"])
        self.assertEqual(json.loads(json.dumps(record)), record)
        np.testing.assert_array_equal(
            out.data[("sig", "dff")].to_numpy(),
            fp.detrend_arrays(frame.data["sig"].to_numpy(), frame.fs).dff,
        )

    def test_a_channel_named_like_a_key_of_the_old_record(self):
        # the name of a channel is a value of the record and never a key:
        # the record is that of the same data under an ordinary name,
        # with the name exchanged
        signal = _signal(seed=1)
        plain = fp.normalise(_channels(signal), _config("detrend"))
        expected = plain.fits["sig"]
        for name in ("method", "zero_level", "scale", "hp_cutoff", "settings"):
            with self.subTest(name=name):
                out = fp.normalise(_channels(signal.rename(name)), _config("detrend"))
                np.testing.assert_array_equal(out.data.to_numpy(), plain.data.to_numpy())
                self.assertEqual(
                    list(out.data.columns),
                    [(name, quantity) for _, quantity in plain.data.columns],
                )
                self.assertEqual(out.signals, [name])
                record = out.fits[name]
                self.assertEqual(
                    record,
                    {**expected, "channels": {**expected["channels"], "signal": name}},
                )
                self.assertEqual(record["method"], "detrend")
                self.assertEqual(record["settings"]["scale"], True)


class OldConfigTests(unittest.TestCase):
    def test_config_of_the_oldest_format_does_not_load(self):
        # changed in 0.9.0: this file loaded with one warning for
        # each removed key and section, and its method names 'fit' and
        # 'ratio' were kept. Now it is refused, and the message names the
        # file, a key and the converter.
        # the format of an early etc/preprocess.json
        old = {
            "normalisation": {
                "raw": "fit",
                "isosbestic": "detrend",
                "control": "detrend",
                "ratiometric": "ratio",
            },
            "exp_fit": {"fit_points": "cummin", "function": "double"},
            "detrend": {"numtaps": 501, "cutoff": 0.1, "scale": True},
            "smooth": {"numtaps": 501, "cutoff": 2.0},
        }
        with tempfile.TemporaryDirectory() as root:
            fn = Path(root) / "etc" / "preprocess.json"
            fn.parent.mkdir()
            with open(fn, "w") as f:
                json.dump(old, f)
            stored = fn.read_bytes()
            with self.assertNoLogs("behapy", level="WARNING"):
                with self.assertRaises(ValueError) as cm:
                    Dataset(root).load_config()
            self.assertEqual(fn.read_bytes(), stored)
        message = str(cm.exception)
        self.assertIn(str(fn), message)
        self.assertIn("behapy convert", message)
        # the first thing of the file that is not a config: the name 'fit'
        self.assertIn("'normalisation.raw'", message)
        self.assertIn("'fit'", message)
        for method in fp.METHODS:
            self.assertIn(method, message)
        # each of the other things is refused as well, with its name
        for content, names in (
            (
                {"normalisation": {"ratiometric": "ratio"}},
                ("'normalisation.ratiometric'", "'ratio'", *fp.METHODS),
            ),
            ({"exp_fit": old["exp_fit"]}, ("'exp_fit'",)),
            ({"detrend": {"numtaps": 501, "scale": True}}, ("'detrend.numtaps'",)),
            ({"detrend": {"cutoff": 0.1}}, ("'detrend.cutoff'",)),
            ({"smooth": old["smooth"]}, ("'smooth'",)),
        ):
            with self.subTest(names=names):
                with self.assertRaises(ValueError) as cm:
                    PreprocessConfig.from_dict(content)
                for name in names:
                    self.assertIn(name, str(cm.exception))
        # what is left of it once those are out is a config: the current
        # keys with the defaults, the old values not carried over
        config = PreprocessConfig.from_dict(
            {
                "normalisation": {"isosbestic": "detrend", "control": "detrend"},
                "detrend": {"scale": True},
            }
        )
        self.assertEqual(config.to_dict()["detrend"], {**DEFAULTS, "scale": True})
        self.assertEqual(
            config.normalisation,
            {
                "raw": "detrend",
                "isosbestic": "detrend",
                "control": "detrend",
                "ratiometric": "joint",
            },
        )

    def test_preprocess_with_detrend_writes_files_that_load(self):
        from intervaltree import IntervalTree

        recording = dict(subject="s1", session="a", task="t", run="1", label="L")
        frame = _signal(seed=2).to_frame()
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            raw = root / "rawdata/sub-s1/ses-a/fp/sub-s1_ses-a_task-t_run-1_label-L.parquet"
            raw.parent.mkdir(parents=True)
            pd.DataFrame(
                frame.to_numpy(), index=frame.index, columns=frame.columns
            ).to_parquet(raw)
            with open(raw.with_suffix(".json"), "w") as f:
                json.dump(
                    {
                        "fs": FS,
                        "types": {"sig": "signal"},
                        "references": {"sig": None},
                        **recording,
                    },
                    f,
                )
            (root / "etc").mkdir()
            with open(root / "etc" / "preprocess.json", "w") as f:
                json.dump(
                    {
                        "downsample_factor": 1,
                        "detrend": {"hp_cutoff": 0.2, "scale": False},
                    },
                    f,
                )
            dataset, rec = Dataset(root), RecordingId(**recording)
            dataset.save_rejections(rec, IntervalTree.from_tuples([(100.0, 103.0)]))
            self.assertIs(dataset.preprocess(rec, "test"), PreprocessStatus.WRITTEN)
            data = dataset.load_preprocessed(rec, "test")
        # the stored derivative is NaN at the rejected samples, in every
        # column of detrend and in z
        self.assertIsInstance(data, Preprocessed)
        seconds = data.data.index.total_seconds().to_numpy()
        rejected = (seconds >= 100.0) & (seconds <= 103.0)
        self.assertEqual(int(rejected.sum()), 31)
        self.assertEqual(list(data["sig"].columns), ["dff", "raw", "highpass", "lowpass"])
        for name, column in (*data["sig"].items(), ("z", data.z("sig"))):
            np.testing.assert_array_equal(column.isna().to_numpy(), rejected, err_msg=name)
        self.assertEqual(
            data.fits,
            {
                "sig": {
                    "method": "detrend",
                    "zero_level": "highpass",
                    "channels": {"signal": "sig", "control": None, "control_type": None},
                    "settings": {**DEFAULTS, "hp_cutoff": 0.2, "scale": False},
                    "baselines": {},
                    "diagnostics": {},
                }
            },
        )
        self.assertIn(("sig", "dff"), data.data.columns)


if __name__ == "__main__":
    unittest.main()
