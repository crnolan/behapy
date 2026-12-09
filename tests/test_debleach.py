"""The single-channel fit (debleach) and the sequential fit.

Both fit a double exponential through all valid samples of a channel,
with time counted from the first valid sample. The comparison with the
reference implementation is in test_port_sequential.py; these tests
cover what it cannot: recordings that start with rejected samples, what
``normalise`` and the registry of methods return for the two methods,
the fit record, the config and ``preprocess``.
"""
import inspect
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sig
import statsmodels.api as sm

from behapy import fp
from behapy.config import PreprocessConfig
from behapy.containers import Preprocessed, Raw
from behapy.dataset import Dataset, PreprocessStatus, RecordingId
from behapy.fp.baseline import fit_dblexp
from behapy.fp.detrend import HP_NUMTAPS, LP_NUMTAPS

# Options of the two methods that earlier versions had; a config that
# holds them is not a config any more
OLD_DEBLEACH = {
    "fit_points": "min",
    "dynamic_fit": True,
    "window_length": 200.0,
    "step": 20,
}
OLD_SEQUENTIAL = {
    "fit_signal_limit": True,
    "inverted_sensor": False,
    "dynamic_fit": True,
    "window_length": 200.0,
    "step": 20,
}
# The keys of a fit record, in their order
RECORD_KEYS = ["method", "zero_level", "channels", "settings", "baselines", "diagnostics"]
BASELINE_KEYS = {"a1", "a2", "b1", "b2", "scale"}


def _recording(seed=0, duration=900.0, fs=10.0):
    """Signal and control with two bleaching baselines, a shared
    multiplicative artefact between 0.05 and 1 Hz (gain 1 in both
    channels) and sensor transients in the signal."""
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    t = np.arange(n) / fs
    Pa = 60 * (1 + 0.4 * np.exp(-t / 60) + 0.3 * np.exp(-t / 960))
    Pb = 80 * (1 + 0.2 * np.exp(-t / 80) + 0.3 * np.exp(-t / 1280))
    sos = sig.butter(2, [0.05, 1.0], btype="bandpass", fs=fs, output="sos")
    shared = sig.sosfiltfilt(sos, rng.standard_normal(n))
    shared *= 0.01 / shared.std()
    events = (rng.random(n) < 0.05 / fs) * rng.uniform(0.5, 1.5, n)
    kernel = np.exp(-np.arange(int(12 * fs)) / (1.5 * fs))
    g = 0.08 * np.convolve(events, kernel)[:n]
    Fa = Pa * (1 + g) * (1 + shared) * (1 + 0.002 * rng.standard_normal(n))
    Fb = Pb * (1 + shared) * (1 + 0.0005 * rng.standard_normal(n))
    return {"t": t, "Fa": Fa, "Fb": Fb, "Pa": Pa, "Pb": Pb, "g": g, "fs": fs}


def _frame(d, control_type="isosbestic"):
    """The signal and its control, as a recording."""
    index = pd.to_timedelta(d["t"], unit="s")
    index.name = "time"
    df = pd.DataFrame({"sig": d["Fa"], "ctl": d["Fb"]}, index=index)
    return Raw(
        df, d["fs"], {"sig": "signal", "ctl": control_type}, {"sig": "ctl", "ctl": None}
    )


def _single(d):
    """The signal channel alone, as a recording without a reference."""
    return Raw(_frame(d).data[["sig"]], d["fs"], {"sig": "signal"}, {"sig": None})


def _config(method, **sections):
    """The default config with ``method`` for every type of reference
    channel, and for a signal without a reference when the method needs
    no control."""
    normalisation = {key: method for key in ("isosbestic", "control", "ratiometric")}
    if not fp.METHODS[method].needs_control:
        normalisation["raw"] = method
    return PreprocessConfig.from_dict({"normalisation": normalisation, **sections})


def _baseline_from_params(u, p):
    """The baseline that the record describes, ``u`` s after the first
    valid sample."""
    return p["scale"] * (
        1 + p["a1"] * np.exp(-u / p["b1"]) + p["a2"] * np.exp(-u / (p["b1"] + p["b2"]))
    )


def _baseline_record(params, scale):
    """The baseline parameters of one channel as the record holds them."""
    return {**dict(zip(("a1", "a2", "b1", "b2"), map(float, params))), "scale": float(scale)}


class StaticFitTests(unittest.TestCase):
    """fit_dblexp: one fit, through all samples."""

    def test_removed_names_and_options_are_gone(self):
        for name in (
            "solve_dblexp_rolling",
            "solve_dblexp",
            "err_dblexp",
            "FitPointsLiteral",
            # the frame functions, which normalise and the array
            # functions replace
            "debleach",
            "sequential_fit",
        ):
            self.assertFalse(hasattr(fp, name), name)
            self.assertNotIn(name, fp.__all__)
        self.assertEqual(
            list(inspect.signature(fit_dblexp).parameters), ["t", "F", "name"]
        )
        # no option chooses the samples or a window: the array functions
        # take the times and the channels, and the methods have no settings
        self.assertEqual(
            list(inspect.signature(fp.debleach_arrays).parameters), ["t", "F"]
        )
        self.assertEqual(
            list(inspect.signature(fp.sequential_fit_arrays).parameters),
            ["t", "Fa", "Fb"],
        )
        self.assertIsNone(fp.METHODS["debleach"].settings)
        self.assertIsNone(fp.METHODS["sequential"].settings)

    def test_fit_follows_the_baseline(self):
        d = _recording(seed=1)
        params = fit_dblexp(d["t"], d["Fb"])
        self.assertEqual(params.shape, (4,))
        shape = fp.dblexp(d["t"], *params)
        ratio = d["Pb"] / shape
        # the shape is proportional to the true baseline (the control has
        # no transients): parameters are not identified, the curve is
        np.testing.assert_allclose(ratio / ratio.mean(), 1.0, atol=2e-3)

    def test_constant_or_short_channel_raises_a_clear_error(self):
        d = _recording(seed=1, duration=120.0)
        with self.assertRaisesRegex(ValueError, "constant"):
            fit_dblexp(d["t"], np.full_like(d["t"], 3.0))
        with self.assertRaisesRegex(ValueError, "beyond 50 s") as cm:
            fit_dblexp(d["t"][:400], d["Fa"][:400])
        # the message does not send the user to detrend, which needs the
        # longest recording of all methods: it gives detrend's limit
        self.assertNotIn("very short", str(cm.exception))
        self.assertIn(
            f"more than {3 * max(HP_NUMTAPS, LP_NUMTAPS)} with the default "
            f"{HP_NUMTAPS} taps",
            str(cm.exception),
        )
        self.assertEqual((HP_NUMTAPS, LP_NUMTAPS), (1001, 1001))
        # 52 s of data are enough
        self.assertEqual(fit_dblexp(d["t"][:520], d["Fa"][:520]).shape, (4,))


class DebleachArraysTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = _recording(seed=2)
        d = cls.d
        cls.rejected = (d["t"] >= 200.0) & (d["t"] < 230.0)
        cls.F = np.where(cls.rejected, np.nan, d["Fa"])
        cls.fit = fp.debleach_arrays(d["t"], cls.F)

    def test_definition(self):
        d, F, fit, rejected = self.d, self.F, self.fit, self.rejected
        self.assertIsInstance(fit, fp.DebleachFit)
        self.assertEqual(fit.dff.shape, F.shape)
        self.assertEqual(fit.P.shape, F.shape)
        self.assertEqual(np.asarray(fit.params).shape, (4,))
        # rejected samples stay rejected, in the baseline as well
        np.testing.assert_array_equal(np.isnan(fit.dff), rejected)
        np.testing.assert_array_equal(np.isnan(fit.P), rejected)
        # the baseline is scaled so that mean(F / P) = 1 on the valid samples
        self.assertAlmostEqual(np.nanmean(F / fit.P), 1.0, places=12)
        # dF/F is F / P - 1 (it was F / P) and averages 0
        np.testing.assert_allclose(
            fit.dff[~rejected], (F / fit.P - 1.0)[~rejected], rtol=0, atol=1e-12
        )
        self.assertLess(abs(np.nanmean(fit.dff)), 1e-12)
        # scale and params give the baseline, time from the first valid sample
        shape = fp.dblexp(d["t"][~rejected] - d["t"][~rejected][0], *fit.params)
        np.testing.assert_allclose(fit.P[~rejected], fit.scale * shape, rtol=1e-12)

    def test_baseline_goes_through_all_samples(self):
        d, fit, rejected = self.d, self.fit, self.rejected
        ratio = (fit.P / d["Pa"])[~rejected]
        # proportional to the true baseline to better than 1%; a fit to
        # the running minimum would lie below it at the transients
        np.testing.assert_allclose(ratio / ratio.mean(), 1.0, atol=1e-2)
        # ... and the transients are in dF/F
        self.assertGreater(
            np.corrcoef(fit.dff[~rejected], d["g"][~rejected])[0, 1], 0.7
        )

    def test_input_errors(self):
        d = self.d
        t, F = d["t"], d["Fa"]
        with self.assertRaisesRegex(ValueError, "same length"):
            fp.debleach_arrays(t[:-1], F)
        with self.assertRaisesRegex(ValueError, "No valid samples"):
            fp.debleach_arrays(t, np.full_like(F, np.nan))
        bad = F.copy()
        bad[1000:1003] = -0.2
        with self.assertRaises(ValueError) as cm:
            fp.debleach_arrays(t + 500.0, bad)
        # the time is that of the sample on the caller's clock
        self.assertIn("t = 600.00 s", str(cm.exception))
        self.assertIn("positive", str(cm.exception))
        with self.assertRaisesRegex(ValueError, "constant"):
            fp.debleach_arrays(t, np.full_like(F, 3.0))
        # valid samples over 40 s only, although the recording is longer
        with self.assertRaisesRegex(ValueError, "span 39.9 s") as cm:
            fp.debleach_arrays(t, np.where(t < 860.0, np.nan, F))
        self.assertIn("more than 50 s", str(cm.exception))
        self.assertIn("more than 3003 with the default 1001 taps", str(cm.exception))
        # exactly 50 s is not enough, a little more is
        fifty = t <= 50.0
        with self.assertRaisesRegex(ValueError, "span 50 s"):
            fp.debleach_arrays(t[fifty], F[fifty])
        self.assertEqual(fp.debleach_arrays(t[t <= 50.2], F[t <= 50.2]).dff.size, 503)


class LeadingRejectionTests(unittest.TestCase):
    """Time is counted from the first valid sample: a recording whose
    first 300 s are rejected gives, on the valid samples, the result of
    the same recording cut at the first valid sample. (The port fixtures
    all start with a valid sample.)"""

    @classmethod
    def setUpClass(cls):
        cls.d = _recording(seed=3)
        d = cls.d
        cls.lead = d["t"] < 300.0
        cls.Fa = np.where(cls.lead, np.nan, d["Fa"])
        cls.Fb = np.where(cls.lead, np.nan, d["Fb"])

    def test_debleach_arrays(self):
        d, lead = self.d, self.lead
        whole = fp.debleach_arrays(d["t"], self.Fa)
        cut = fp.debleach_arrays(d["t"][~lead], d["Fa"][~lead])
        self.assertTrue(np.isnan(whole.dff[lead]).all())
        self.assertTrue(np.isnan(whole.P[lead]).all())
        np.testing.assert_array_equal(whole.dff[~lead], cut.dff)
        np.testing.assert_array_equal(whole.P[~lead], cut.P)
        np.testing.assert_array_equal(whole.params, cut.params)
        # it is not the fit that counts time from the start of the
        # recording: that one has other bounds and another result
        from_start = fp.dblexp(d["t"], *fit_dblexp(d["t"], self.Fa))[~lead]
        from_start = from_start * np.mean(d["Fa"][~lead] / from_start)
        self.assertGreater(np.abs(from_start / cut.P - 1).max(), 1e-6)

    def test_sequential_fit_arrays(self):
        d, lead = self.d, self.lead
        whole = fp.sequential_fit_arrays(d["t"], self.Fa, self.Fb)
        cut = fp.sequential_fit_arrays(d["t"][~lead], d["Fa"][~lead], d["Fb"][~lead])
        self.assertTrue(np.isnan(whole.dff[lead]).all())
        np.testing.assert_array_equal(whole.dff[~lead], cut.dff)
        np.testing.assert_array_equal(whole.Pa[~lead], cut.Pa)
        np.testing.assert_array_equal(whole.Pb[~lead], cut.Pb)
        self.assertEqual((whole.const, whole.slope), (cut.const, cut.slope))

    def test_normalise(self):
        d, lead = self.d, self.lead
        rejected = {**d, "Fa": self.Fa, "Fb": self.Fb}
        cut = {k: (v[~lead] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
        for method, recording in (("debleach", _single), ("sequential", _frame)):
            with self.subTest(method=method):
                whole = fp.normalise(recording(rejected), _config(method))
                short = fp.normalise(recording(cut), _config(method))
                self.assertTrue(whole.data.index.equals(_frame(d).data.index))
                self.assertTrue(whole.data[lead].isna().all().all())
                # the raw channels, dF/F and the baselines, to the last bit
                self.assertEqual(
                    list(whole["sig"].columns),
                    {
                        "debleach": ["dff", "raw", "baseline"],
                        "sequential": [
                            "dff", "raw", "baseline", "control_raw", "control_baseline"
                        ],
                    }[method],
                )
                pd.testing.assert_frame_equal(
                    whole.data[~lead], short.data, check_exact=True
                )
                # z divides by a mean and a standard deviation that pandas
                # takes over arrays of two lengths: equal to rounding
                np.testing.assert_allclose(
                    whole.z("sig")[~lead], short.z("sig"), rtol=1e-9, atol=1e-12
                )
                self.assertEqual(whole.fits, short.fits)


class SequentialArraysTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = _recording(seed=4)
        d = cls.d
        cls.fit = fp.sequential_fit_arrays(d["t"], d["Fa"], d["Fb"])

    def test_definition(self):
        d, fit = self.d, self.fit
        self.assertIsInstance(fit, fp.SequentialFit)
        for P, F in ((fit.Pa, d["Fa"]), (fit.Pb, d["Fb"])):
            self.assertAlmostEqual(np.mean(F / P), 1.0, places=12)
        ra, rb = d["Fa"] / fit.Pa, d["Fb"] / fit.Pb
        np.testing.assert_allclose(
            fit.dff, ra - (fit.const + fit.slope * rb), rtol=0, atol=1e-12
        )
        # the regression: statsmodels RLM with its default norm, of
        # Fa / Pa on a constant and Fb / Pb (const is the
        # intercept and slope the coefficient of the control)
        const, slope = sm.RLM(ra, sm.add_constant(rb)).fit().params
        self.assertEqual((fit.const, fit.slope), (const, slope))
        self.assertIsInstance(fit.const, float)
        self.assertIsInstance(fit.slope, float)
        # each baseline is that of the single-channel fit
        np.testing.assert_array_equal(fit.Pa, fp.debleach_arrays(d["t"], d["Fa"]).P)
        np.testing.assert_array_equal(fit.Pb, fp.debleach_arrays(d["t"], d["Fb"]).P)

    def test_removes_the_shared_artefact(self):
        d, fit = self.d, self.fit
        # the artefact has the same size in both channels
        self.assertAlmostEqual(fit.slope, 1.0, delta=0.1)
        # dF/F is a regression residual: its mean is near 0, not 0
        self.assertLess(abs(fit.dff.mean()), 0.02)
        single = fp.debleach_arrays(d["t"], d["Fa"]).dff
        self.assertLess(
            np.var(fit.dff - d["g"]), 0.2 * np.var(single - d["g"])
        )
        self.assertGreater(np.corrcoef(fit.dff, d["g"])[0, 1], 0.95)

    def test_channels_rejected_in_different_places(self):
        d = self.d
        t = d["t"]
        only_a = (t >= 100.0) & (t < 120.0)
        only_b = (t >= 300.0) & (t < 330.0)
        Fa = np.where(only_a, np.nan, d["Fa"])
        Fb = np.where(only_b, np.nan, d["Fb"])
        fit = fp.sequential_fit_arrays(t, Fa, Fb)
        # each baseline is fitted on, and given for, its own valid samples
        np.testing.assert_array_equal(np.isnan(fit.Pa), only_a)
        np.testing.assert_array_equal(np.isnan(fit.Pb), only_b)
        np.testing.assert_array_equal(fit.Pa, fp.debleach_arrays(t, Fa).P)
        np.testing.assert_array_equal(fit.Pb, fp.debleach_arrays(t, Fb).P)
        # the regression runs over the samples valid in both channels
        both = ~(only_a | only_b)
        np.testing.assert_array_equal(np.isnan(fit.dff), ~both)
        ra, rb = Fa / fit.Pa, Fb / fit.Pb
        const, slope = sm.RLM(ra[both], sm.add_constant(rb[both])).fit().params
        self.assertEqual((fit.const, fit.slope), (const, slope))

    def test_input_errors(self):
        d = self.d
        t, Fa, Fb = d["t"], d["Fa"], d["Fb"]
        with self.assertRaisesRegex(ValueError, "same length"):
            fp.sequential_fit_arrays(t, Fa, Fb[:-1])
        with self.assertRaisesRegex(ValueError, "No valid samples in the control"):
            fp.sequential_fit_arrays(t, Fa, np.full_like(Fb, np.nan))
        bad = Fa.copy()
        bad[1000] = 0.0
        with self.assertRaisesRegex(ValueError, "sensor channel are zero or negative"):
            fp.sequential_fit_arrays(t, bad, Fb)
        # valid in each channel, but never in both
        first = t < 450.0
        with self.assertRaisesRegex(ValueError, "valid in both"):
            fp.sequential_fit_arrays(
                t, np.where(first, Fa, np.nan), np.where(first, np.nan, Fb)
            )


class FrameTests(unittest.TestCase):
    """What normalise and the methods of the registry return for
    debleach and for the sequential fit: the columns and the record."""

    @classmethod
    def setUpClass(cls):
        cls.d = _recording(seed=5)
        d = cls.d
        cls.rejected = (d["t"] >= 200.0) & (d["t"] < 230.0)
        d["Fa"] = np.where(cls.rejected, np.nan, d["Fa"])
        d["Fb"] = np.where(cls.rejected, np.nan, d["Fb"])
        cls.frame = _frame(d)
        cls.single = fp.normalise(_single(d), _config("debleach"))
        cls.sequential = fp.normalise(cls.frame, _config("sequential"))

    def test_debleach_output(self):
        out, d, rejected = self.single, self.d, self.rejected
        self.assertIsInstance(out, Preprocessed)
        self.assertEqual(
            list(out.data.columns), [("sig", "dff"), ("sig", "raw"), ("sig", "baseline")]
        )
        self.assertEqual(list(out.data.columns.names), ["signal", "quantity"])
        self.assertTrue(out.data.index.equals(self.frame.data.index))
        self.assertEqual(out.data.attrs, {})
        self.assertEqual(out.fs, d["fs"])
        self.assertEqual(out.types, {"sig": "signal"})
        self.assertEqual(out.references, {"sig": None})
        self.assertEqual(out.config, _config("debleach").to_dict())
        np.testing.assert_array_equal(out["sig"]["raw"].to_numpy(), d["Fa"])
        arrays = fp.debleach_arrays(d["t"], d["Fa"])
        np.testing.assert_array_equal(out.data[("sig", "dff")].to_numpy(), arrays.dff)
        np.testing.assert_array_equal(
            out.data[("sig", "baseline")].to_numpy(), arrays.P
        )
        np.testing.assert_array_equal(
            out.data[("sig", "dff")].isna().to_numpy(), rejected
        )
        # the method of the registry returns the same arrays, by role
        result = fp.METHODS["debleach"].run(d["t"], d["Fa"], None, d["fs"], None)
        self.assertIsInstance(result, fp.MethodResult)
        self.assertEqual(list(result.columns), ["dff", "baseline"])
        np.testing.assert_array_equal(result.columns["dff"], arrays.dff)
        np.testing.assert_array_equal(result.columns["baseline"], arrays.P)

    def test_debleach_record(self):
        out, d, rejected = self.single, self.d, self.rejected
        self.assertEqual(list(out.fits), ["sig"])
        record = out.fits["sig"]
        self.assertEqual(list(record), RECORD_KEYS)
        self.assertEqual(record["method"], "debleach")
        self.assertEqual(record["zero_level"], "mean")
        self.assertEqual(
            record["channels"], {"signal": "sig", "control": None, "control_type": None}
        )
        # the method has no settings and reports nothing beyond its baseline
        self.assertEqual(record["settings"], {})
        self.assertEqual(record["diagnostics"], {})
        self.assertEqual(list(record["baselines"]), ["signal"])
        params = record["baselines"]["signal"]
        self.assertEqual(set(params), BASELINE_KEYS)
        for value in params.values():
            self.assertIs(type(value), float)
        # plain numbers, strings and None: the JSON round trip changes nothing
        self.assertEqual(json.loads(json.dumps(record)), record)
        # the parameters give the baseline, with the scale that makes
        # mean(F / P) = 1
        np.testing.assert_allclose(
            _baseline_from_params(d["t"][~rejected], params),
            out.data[("sig", "baseline")].to_numpy()[~rejected],
            rtol=1e-12,
        )
        self.assertAlmostEqual(
            np.nanmean(d["Fa"] / out.data[("sig", "baseline")].to_numpy()),
            1.0,
            places=12,
        )

    def test_sequential_output(self):
        out, d, rejected = self.sequential, self.d, self.rejected
        self.assertIsInstance(out, Preprocessed)
        self.assertEqual(
            list(out.data.columns),
            [
                ("sig", "dff"),
                ("sig", "raw"),
                ("sig", "baseline"),
                ("sig", "control_raw"),
                ("sig", "control_baseline"),
            ],
        )
        self.assertEqual(list(out.data.columns.names), ["signal", "quantity"])
        self.assertTrue(out.data.index.equals(self.frame.data.index))
        self.assertEqual(out.data.attrs, {})
        self.assertEqual(out.fs, d["fs"])
        self.assertEqual(out.types, {"sig": "signal", "ctl": "isosbestic"})
        self.assertEqual(out.references, {"sig": "ctl", "ctl": None})
        self.assertEqual(out.config, _config("sequential").to_dict())
        np.testing.assert_array_equal(out["sig"]["raw"].to_numpy(), d["Fa"])
        np.testing.assert_array_equal(out["sig"]["control_raw"].to_numpy(), d["Fb"])
        arrays = fp.sequential_fit_arrays(d["t"], d["Fa"], d["Fb"])
        np.testing.assert_array_equal(out.data[("sig", "dff")].to_numpy(), arrays.dff)
        np.testing.assert_array_equal(
            out.data[("sig", "baseline")].to_numpy(), arrays.Pa
        )
        np.testing.assert_array_equal(
            out.data[("sig", "control_baseline")].to_numpy(), arrays.Pb
        )
        np.testing.assert_array_equal(
            out.data[("sig", "dff")].isna().to_numpy(), rejected
        )
        # the method of the registry returns the same arrays, by role
        result = fp.METHODS["sequential"].run(d["t"], d["Fa"], d["Fb"], d["fs"], None)
        self.assertEqual(list(result.columns), ["dff", "baseline", "control_baseline"])
        np.testing.assert_array_equal(result.columns["dff"], arrays.dff)
        np.testing.assert_array_equal(result.columns["baseline"], arrays.Pa)
        np.testing.assert_array_equal(result.columns["control_baseline"], arrays.Pb)

    def test_sequential_record(self):
        out, d, rejected = self.sequential, self.d, self.rejected
        record = out.fits["sig"]
        self.assertEqual(list(record), RECORD_KEYS)
        self.assertEqual(record["method"], "sequential")
        self.assertEqual(record["zero_level"], "regression")
        self.assertEqual(
            record["channels"],
            {"signal": "sig", "control": "ctl", "control_type": "isosbestic"},
        )
        self.assertEqual(record["settings"], {})
        # const and slope, not beta and fit_c
        self.assertEqual(list(record["diagnostics"]), ["const", "slope"])
        const, slope = record["diagnostics"]["const"], record["diagnostics"]["slope"]
        self.assertIs(type(const), float)
        self.assertIs(type(slope), float)
        self.assertEqual(json.loads(json.dumps(record)), record)
        # the baselines are kept by role, not under the names of the channels
        self.assertEqual(list(record["baselines"]), ["signal", "control"])
        u = d["t"][~rejected] - d["t"][~rejected][0]
        for role, quantity, F in (
            ("signal", "baseline", d["Fa"]),
            ("control", "control_baseline", d["Fb"]),
        ):
            params = record["baselines"][role]
            self.assertEqual(set(params), BASELINE_KEYS)
            P = out.data[("sig", quantity)].to_numpy()
            np.testing.assert_allclose(
                _baseline_from_params(u, params), P[~rejected], rtol=1e-12
            )
            self.assertAlmostEqual(np.nanmean(F / P), 1.0, places=12)
        # dF/F from what is saved
        ra = d["Fa"] / out.data[("sig", "baseline")].to_numpy()
        rb = d["Fb"] / out.data[("sig", "control_baseline")].to_numpy()
        np.testing.assert_allclose(
            out.data[("sig", "dff")].to_numpy()[~rejected],
            (ra - (const + slope * rb))[~rejected],
            rtol=0,
            atol=1e-12,
        )

    def test_the_method_returns_the_record_without_channels(self):
        # a method works on arrays and does not know the names of its
        # channels: normalise adds them
        d = self.d
        for method, Fb, out in (
            ("debleach", None, self.single),
            ("sequential", d["Fb"], self.sequential),
        ):
            with self.subTest(method=method):
                record = fp.METHODS[method].run(d["t"], d["Fa"], Fb, d["fs"], None).record
                self.assertEqual(
                    list(record), [key for key in RECORD_KEYS if key != "channels"]
                )
                stored = dict(out.fits["sig"])
                stored.pop("channels")
                self.assertEqual(record, stored)
                self.assertEqual(record["method"], fp.METHODS[method].name)
                self.assertEqual(record["zero_level"], fp.METHODS[method].zero_level)

    def test_time_is_the_elapsed_seconds_of_the_index(self):
        d = self.d
        raw = self.frame

        def at(index):
            return Raw(raw.data.set_axis(index), raw.fs, raw.types, raw.references)

        later = at(raw.data.index + pd.Timedelta(seconds=2))
        seconds = at(pd.Index(d["t"] + 2.0, name="time"))
        a = fp.normalise(later, _config("debleach"))
        b = fp.normalise(seconds, _config("debleach"))
        np.testing.assert_array_equal(a.data.to_numpy(), b.data.to_numpy())
        self.assertTrue(a.data.index.equals(later.data.index))
        self.assertTrue(b.data.index.equals(seconds.data.index))

    def test_errors_name_the_channel(self):
        d = _recording(seed=6, duration=300.0)
        d["Fb"][1000:1003] = -0.2
        with self.assertRaises(ValueError) as cm:
            fp.normalise(_frame(d), _config("sequential"))
        self.assertIn("channel 'ctl'", str(cm.exception))
        self.assertIn("t = 100.00 s", str(cm.exception))
        alone = Raw(_frame(d).data[["ctl"]], d["fs"], {"ctl": "signal"}, {"ctl": None})
        with self.assertRaises(ValueError) as cm:
            fp.normalise(alone, _config("debleach"))
        self.assertIn("channel 'ctl'", str(cm.exception))
        # a method names the channels as it is told to, and by their role
        # when it is told nothing
        sequential, debleach = fp.METHODS["sequential"].run, fp.METHODS["debleach"].run
        with self.assertRaises(ValueError) as cm:
            sequential(d["t"], d["Fa"], d["Fb"], d["fs"], None, names=("one", "the other"))
        self.assertIn("of the other are zero or negative", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            sequential(d["t"], d["Fa"], d["Fb"], d["fs"], None)
        self.assertIn("the control channel", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            debleach(d["t"], d["Fb"], None, d["fs"], None, names=("one", None))
        self.assertIn("of one are zero or negative", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            debleach(d["t"], d["Fb"], None, d["fs"], None)
        self.assertIn("the channel", str(cm.exception))

    def test_removed_options_are_not_arguments(self):
        d = self.d
        with self.assertRaises(TypeError):
            fp.debleach_arrays(d["t"], d["Fa"], fit_points="min")
        with self.assertRaises(TypeError):
            fp.debleach_arrays(d["t"], d["Fa"], dynamic_fit=True, window_length=200.0)
        with self.assertRaises(TypeError):
            fp.sequential_fit_arrays(d["t"], d["Fa"], d["Fb"], fit_signal_limit=True)
        # and normalise no longer takes a method or a dict of settings
        with self.assertRaises(TypeError):
            fp.normalise(self.frame, methods="sequential")
        with self.assertRaises(TypeError):
            fp.normalise(self.frame, params={"sequential": {}})


class NormaliseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = _recording(seed=7, duration=600.0)

    def test_debleach_columns_and_z(self):
        d = self.d
        out = fp.normalise(_single(d), _config("debleach"))
        self.assertEqual(list(out["sig"].columns), ["dff", "raw", "baseline"])
        dff = out.data[("sig", "dff")]
        self.assertEqual(out.z("sig").name, "z")
        np.testing.assert_allclose(
            out.z("sig"), (dff - dff.mean()) / dff.std()
        )
        direct = fp.debleach_arrays(d["t"], d["Fa"])
        np.testing.assert_array_equal(dff.to_numpy(), direct.dff)
        self.assertEqual(
            out.fits,
            {
                "sig": {
                    "method": "debleach",
                    "zero_level": "mean",
                    "channels": {"signal": "sig", "control": None, "control_type": None},
                    "settings": {},
                    "baselines": {"signal": _baseline_record(direct.params, direct.scale)},
                    "diagnostics": {},
                }
            },
        )
        json.dumps(out.fits)

    def test_debleach_of_a_signal_with_a_reference(self):
        # the method of the reference type can be debleach: the signal is
        # then fitted alone
        d = self.d
        config = PreprocessConfig.from_dict({"normalisation": {"isosbestic": "debleach"}})
        out = fp.normalise(_frame(d), config)
        # the raw reference channel is kept, and no baseline of it
        self.assertEqual(
            list(out["sig"].columns), ["dff", "raw", "baseline", "control_raw"]
        )
        np.testing.assert_array_equal(out["sig"]["control_raw"].to_numpy(), d["Fb"])
        record = out.fits["sig"]
        self.assertEqual(record["method"], "debleach")
        # the record names the control that the method used: none
        self.assertEqual(
            record["channels"], {"signal": "sig", "control": None, "control_type": None}
        )
        self.assertEqual(list(record["baselines"]), ["signal"])
        np.testing.assert_array_equal(
            out.data[("sig", "dff")].to_numpy(),
            fp.debleach_arrays(d["t"], d["Fa"]).dff,
        )

    def test_sequential_columns_and_z(self):
        d = self.d
        out = fp.normalise(_frame(d), _config("sequential"))
        # g_est, dff_fit, control_fit and df_diff are no longer written
        self.assertEqual(
            list(out["sig"].columns),
            ["dff", "raw", "baseline", "control_raw", "control_baseline"],
        )
        dff = out.data[("sig", "dff")]
        np.testing.assert_allclose(
            out.z("sig"), (dff - dff.mean()) / dff.std()
        )
        direct = fp.sequential_fit_arrays(d["t"], d["Fa"], d["Fb"])
        np.testing.assert_array_equal(dff.to_numpy(), direct.dff)
        self.assertEqual(
            out.fits,
            {
                "sig": {
                    "method": "sequential",
                    "zero_level": "regression",
                    "channels": {
                        "signal": "sig",
                        "control": "ctl",
                        "control_type": "isosbestic",
                    },
                    "settings": {},
                    "baselines": {
                        "signal": _baseline_record(direct.params_a, direct.scale_a),
                        "control": _baseline_record(direct.params_b, direct.scale_b),
                    },
                    "diagnostics": {"const": direct.const, "slope": direct.slope},
                }
            },
        )
        json.dumps(out.fits)

    def test_the_type_of_the_control_is_recorded(self):
        d = self.d
        for control_type in ("isosbestic", "control", "ratiometric"):
            with self.subTest(control_type=control_type):
                out = fp.normalise(_frame(d, control_type), _config("sequential"))
                self.assertEqual(
                    out.fits["sig"]["channels"],
                    {"signal": "sig", "control": "ctl", "control_type": control_type},
                )

    def test_default_config_runs_both_methods(self):
        # the two methods have no settings: the config has no section for
        # either, and the registry names no settings class
        defaults = PreprocessConfig().to_dict()
        for method in ("debleach", "sequential"):
            self.assertNotIn(method, defaults)
            self.assertIsNone(fp.METHODS[method].settings)
        with self.assertNoLogs("behapy", level="WARNING"):
            fp.normalise(_single(self.d), _config("debleach"))
            fp.normalise(_frame(self.d), _config("sequential"))

    def test_removed_keys_raise(self):
        # changed in 0.9.0: the options of earlier versions were
        # dropped with one warning each; now a config that holds them, or
        # the section they were in, is refused
        for section, old in (("debleach", OLD_DEBLEACH), ("sequential", OLD_SEQUENTIAL)):
            for values in (dict(old), {}):
                with self.subTest(section=section, values=values):
                    with self.assertRaises(ValueError) as cm:
                        PreprocessConfig.from_dict({section: values})
                    message = str(cm.exception)
                    self.assertIn(f"'{section}'", message)
                    # ... with the keys that a config does have
                    for key in PreprocessConfig().to_dict():
                        self.assertIn(key, message)
        # and normalise takes a config, not a dict of settings
        with self.assertRaises(TypeError) as cm:
            fp.normalise(_single(self.d), {"debleach": dict(OLD_DEBLEACH)})
        self.assertIn("PreprocessConfig", str(cm.exception))

    def test_the_name_fit_is_not_a_method(self):
        # changed in 0.9.0: 'fit', the former name of debleach, gave
        # detrend with a warning; now it is refused as any other name
        # that is not a method, and so is 'ratio'
        for key, name in (("raw", "fit"), ("ratiometric", "ratio"), ("isosbestic", "fit")):
            with self.subTest(key=key, name=name):
                with self.assertRaises(ValueError) as cm:
                    PreprocessConfig.from_dict({"normalisation": {key: name}})
                message = str(cm.exception)
                self.assertIn(f"'normalisation.{key}'", message)
                self.assertIn(repr(name), message)
                for method in fp.METHODS:
                    self.assertIn(method, message)
        # a config that was not made by from_dict is checked by normalise,
        # which no longer turns one method into another
        config = PreprocessConfig()
        config.normalisation["raw"] = "fit"
        with self.assertNoLogs("behapy", level="WARNING"):
            with self.assertRaises(ValueError) as cm:
                fp.normalise(_single(self.d), config)
        self.assertIn("'fit'", str(cm.exception))
        for method in fp.METHODS:
            self.assertIn(method, str(cm.exception))

    def test_a_method_that_needs_a_control_is_refused_without_one(self):
        # before 0.9.0 a signal without a reference whose method was
        # sequential was normalised with detrend, with a warning
        without = [name for name, method in fp.METHODS.items() if not method.needs_control]
        self.assertEqual(sorted(without), ["debleach", "detrend"])
        self.assertTrue(fp.METHODS["sequential"].needs_control)
        with self.assertRaises(ValueError) as cm:
            PreprocessConfig.from_dict({"normalisation": {"raw": "sequential"}})
        self.assertIn("'normalisation.raw'", str(cm.exception))
        self.assertIn(", ".join(without), str(cm.exception))
        config = PreprocessConfig()
        config.normalisation["raw"] = "sequential"
        with self.assertRaises(ValueError) as cm:
            fp.normalise(_single(self.d), config)
        self.assertIn("'sig'", str(cm.exception))
        self.assertIn(", ".join(without), str(cm.exception))
        d = self.d
        with self.assertRaisesRegex(ValueError, "needs a control"):
            fp.METHODS["sequential"].run(d["t"], d["Fa"], None, d["fs"], None)


class RecordNamesTests(unittest.TestCase):
    """The name of a channel is a value of the record and never a key:
    a channel named like a key gives the record of the same data under
    ordinary names, with the names exchanged. (In the flat record of
    earlier versions such a channel lost its baseline parameters.)"""

    @classmethod
    def setUpClass(cls):
        cls.d = _recording(seed=9, duration=600.0)

    def _renamed(self, raw, names):
        return Raw(
            raw.data.rename(columns=names),
            raw.fs,
            {names[k]: v for k, v in raw.types.items()},
            {names[k]: (None if v is None else names[v]) for k, v in raw.references.items()},
        )

    def test_debleach(self):
        frame = _single(self.d)
        plain = fp.normalise(frame, _config("debleach"))
        expected = plain.fits["sig"]
        for name in ("method", "zero_level", "scale", "baselines"):
            with self.subTest(name=name):
                out = fp.normalise(self._renamed(frame, {"sig": name}), _config("debleach"))
                np.testing.assert_array_equal(out.data.to_numpy(), plain.data.to_numpy())
                self.assertEqual(
                    list(out.data.columns),
                    [(name, quantity) for _, quantity in plain.data.columns],
                )
                self.assertEqual(out.types, {name: "signal"})
                record = out.fits[name]
                self.assertEqual(
                    record,
                    {**expected, "channels": {**expected["channels"], "signal": name}},
                )
                self.assertEqual(record["method"], "debleach")
                self.assertEqual(set(record["baselines"]["signal"]), BASELINE_KEYS)

    def test_sequential(self):
        frame = _frame(self.d)
        plain = fp.normalise(frame, _config("sequential"))
        expected = plain.fits["sig"]
        for signal, control in (
            ("method", "const"),
            ("slope", "ctl"),
            ("sig", "scale"),
            ("sig", "method"),
            ("zero_level", "sig"),
        ):
            with self.subTest(signal=signal, control=control):
                names = {"sig": signal, "ctl": control}
                out = fp.normalise(self._renamed(frame, names), _config("sequential"))
                np.testing.assert_array_equal(out.data.to_numpy(), plain.data.to_numpy())
                # the columns are named by the signal and the quantity,
                # whatever the control is called
                self.assertEqual(
                    list(out.data.columns),
                    [(signal, quantity) for _, quantity in plain.data.columns],
                )
                self.assertEqual(out.signals, [signal])
                self.assertEqual(out.references, {signal: control, control: None})
                record = out.fits[signal]
                self.assertEqual(
                    record,
                    {
                        **expected,
                        "channels": {
                            "signal": signal,
                            "control": control,
                            "control_type": "isosbestic",
                        },
                    },
                )
                # the control keeps its five baseline parameters, and the
                # method its name
                self.assertEqual(record["method"], "sequential")
                self.assertEqual(set(record["baselines"]["control"]), BASELINE_KEYS)
                self.assertEqual(json.loads(json.dumps(record)), record)


def _old_layout(**sections):
    """A config file as earlier versions wrote it: the downsampling
    factor in a section, and a section for every method."""
    new = PreprocessConfig().to_dict()
    return {
        "default_derivative": None,
        "downsample": {"factor": new["downsample_factor"]},
        "normalisation": new["normalisation"],
        "detrend": new["detrend"],
        "debleach": {},
        "sequential": {},
        "joint": new["joint"],
        **sections,
    }


def _write_config(root, content):
    fn = Path(root) / "etc" / "preprocess.json"
    fn.parent.mkdir(parents=True, exist_ok=True)
    with open(fn, "w") as f:
        json.dump(content, f)
    return fn


class ConfigTests(unittest.TestCase):
    def test_methods_have_no_section(self):
        # debleach and sequential have no options, and since 0.9.0 the
        # config has no section for them
        defaults = PreprocessConfig().to_dict()
        self.assertEqual(
            list(defaults),
            ["default_derivative", "downsample_factor", "reject_start_s", "normalisation",
             "detrend", "joint"],
        )
        self.assertIsNone(fp.METHODS["debleach"].settings)
        self.assertIsNone(fp.METHODS["sequential"].settings)

    def test_old_config_does_not_load(self):
        # changed in 0.9.0: a config of an earlier version loaded
        # with one warning per removed key; now it is refused, the
        # message names the file, a key and the converter, and the file
        # is left as it is
        before = PreprocessConfig().to_dict()
        for name, content, key in (
            (
                "the layout of earlier versions",
                _old_layout(debleach=dict(OLD_DEBLEACH), sequential=dict(OLD_SEQUENTIAL)),
                "'downsample'",
            ),
            ("options of debleach", {"debleach": dict(OLD_DEBLEACH)}, "'debleach'"),
            ("options of sequential", {"sequential": dict(OLD_SEQUENTIAL)}, "'sequential'"),
            ("an empty section", {"sequential": {}}, "'sequential'"),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                fn = _write_config(root, content)
                stored = fn.read_bytes()
                with self.assertNoLogs("behapy", level="WARNING"):
                    with self.assertRaises(ValueError) as cm:
                        Dataset(root).load_config()
                message = str(cm.exception)
                self.assertIn(str(fn), message)
                self.assertIn(key, message)
                self.assertIn("behapy convert", message)
                self.assertEqual(fn.read_bytes(), stored)
                self.assertEqual(sorted(Path(root).rglob("*")), [fn.parent, fn])
        # a config that does not load must not change the defaults
        self.assertEqual(PreprocessConfig().to_dict(), before)

    def test_unknown_keys_raise(self):
        # changed in 0.9.0: an unknown key was ignored with a warning
        with self.assertRaises(ValueError) as cm:
            PreprocessConfig.from_dict({"joint": {"no_such_option": 1}})
        message = str(cm.exception)
        self.assertIn("'joint.no_such_option'", message)
        # ... with the keys that the section does have
        for key in PreprocessConfig().to_dict()["joint"]:
            self.assertIn(key, message)
        with self.assertRaises(ValueError) as cm:
            PreprocessConfig.from_dict({"no_such_section": {}})
        self.assertIn("'no_such_section'", str(cm.exception))
        with tempfile.TemporaryDirectory() as root:
            fn = _write_config(root, {"sequential": {"no_such_option": 1}})
            with self.assertRaises(ValueError) as cm:
                Dataset(root).load_config()
            self.assertIn("'sequential'", str(cm.exception))
            self.assertIn(str(fn), str(cm.exception))


RECORDING = dict(subject="s1", session="a", task="t", run="1", label="L")
REC = RecordingId(**RECORDING)


def _write_recording(root, recording, config_values):
    """A raw recording in a BIDS-like tree, with one rejected interval
    (100 to 103 s) and a preprocess config that does not downsample."""
    root = Path(root)
    stem = (
        "sub-{subject}/ses-{session}/fp/"
        "sub-{subject}_ses-{session}_task-{task}_run-{run}_label-{label}"
    ).format(**RECORDING)
    raw = root / "rawdata" / (stem + ".parquet")
    raw.parent.mkdir(parents=True)
    recording.data.to_parquet(raw)
    with open(raw.with_suffix(".json"), "w") as f:
        json.dump(
            {
                "fs": recording.fs,
                "types": recording.types,
                "references": recording.references,
                **RECORDING,
            },
            f,
        )
    _write_config(root, {"downsample_factor": 1, **config_values})
    from intervaltree import IntervalTree

    Dataset(root).save_rejections(REC, IntervalTree.from_tuples([(100.0, 103.0)]))


class PreprocessTests(unittest.TestCase):
    """preprocess writes a parquet and a JSON file that load again."""

    def _preprocess(self, frame, config_values):
        with tempfile.TemporaryDirectory() as root:
            _write_recording(root, frame, config_values)
            dataset = Dataset(root)
            self.assertIs(dataset.preprocess(REC, "test"), PreprocessStatus.WRITTEN)
            data = dataset.load_preprocessed(REC, "test")
            meta_fn = next((Path(root) / "derivatives" / "test").rglob("*.json"))
            with open(meta_fn) as f:
                meta = json.load(f)
        self.assertIsInstance(data, Preprocessed)
        self.assertEqual(data.id, REC)
        self.assertTrue(pd.api.types.is_timedelta64_dtype(data.data.index))
        seconds = data.data.index.total_seconds()
        rejected = (seconds >= 100.0) & (seconds <= 103.0)
        dff = data.data[("sig", "dff")]
        self.assertTrue(dff[rejected].isna().all())
        self.assertTrue(dff[~rejected].notna().all())
        self.assertEqual(data.fits, meta["fits"])
        self.assertEqual(meta["format_version"], 2)
        self.assertNotIn("fit_params", meta)
        return data, rejected

    def test_debleach(self):
        d = _recording(seed=8, duration=600.0)
        data, rejected = self._preprocess(
            _single(d), {"normalisation": {"raw": "debleach"}}
        )
        self.assertEqual(
            list(data.data.columns), [("sig", "dff"), ("sig", "raw"), ("sig", "baseline")]
        )
        record = data.fits["sig"]
        self.assertEqual(list(record), RECORD_KEYS)
        self.assertEqual(record["method"], "debleach")
        self.assertEqual(record["zero_level"], "mean")
        self.assertEqual(
            record["channels"], {"signal": "sig", "control": None, "control_type": None}
        )
        self.assertEqual(record["settings"], {})
        self.assertEqual(record["diagnostics"], {})
        self.assertEqual(list(record["baselines"]), ["signal"])
        self.assertEqual(set(record["baselines"]["signal"]), BASELINE_KEYS)
        raw = data.data[("sig", "raw")].to_numpy()
        P = data.data[("sig", "baseline")].to_numpy()
        np.testing.assert_allclose(
            data.data[("sig", "dff")].to_numpy()[~rejected],
            (raw / P - 1)[~rejected],
            rtol=0,
            atol=1e-12,
        )
        self.assertAlmostEqual(np.nanmean(raw / P), 1.0, places=12)

    def test_sequential(self):
        d = _recording(seed=8, duration=600.0)
        data, rejected = self._preprocess(
            _frame(d), {"normalisation": {"isosbestic": "sequential"}}
        )
        self.assertEqual(
            list(data["sig"].columns),
            ["dff", "raw", "baseline", "control_raw", "control_baseline"],
        )
        record = data.fits["sig"]
        self.assertEqual(list(record), RECORD_KEYS)
        self.assertEqual(record["method"], "sequential")
        self.assertEqual(record["zero_level"], "regression")
        self.assertEqual(
            record["channels"],
            {"signal": "sig", "control": "ctl", "control_type": "isosbestic"},
        )
        self.assertEqual(record["settings"], {})
        self.assertEqual(list(record["diagnostics"]), ["const", "slope"])
        self.assertEqual(list(record["baselines"]), ["signal", "control"])
        for role in ("signal", "control"):
            self.assertEqual(set(record["baselines"][role]), BASELINE_KEYS)
        ra = (
            data.data[("sig", "raw")].to_numpy()
            / data.data[("sig", "baseline")].to_numpy()
        )
        rb = (
            data.data[("sig", "control_raw")].to_numpy()
            / data.data[("sig", "control_baseline")].to_numpy()
        )
        const, slope = record["diagnostics"]["const"], record["diagnostics"]["slope"]
        np.testing.assert_allclose(
            data.data[("sig", "dff")].to_numpy()[~rejected],
            (ra - (const + slope * rb))[~rejected],
            rtol=0,
            atol=1e-12,
        )

    def test_a_config_with_options_of_earlier_versions_is_not_processed(self):
        # before 0.9.0 the options that the project files hold were
        # dropped with a warning and the recording was processed
        d = _recording(seed=8, duration=600.0)
        with tempfile.TemporaryDirectory() as root:
            _write_recording(
                root,
                _frame(d),
                {
                    "normalisation": {"isosbestic": "sequential"},
                    "sequential": dict(OLD_SEQUENTIAL),
                },
            )
            before = sorted(p for p in Path(root).rglob("*"))
            with self.assertRaises(ValueError) as cm:
                Dataset(root).preprocess(REC, "test")
            self.assertIn("'sequential'", str(cm.exception))
            self.assertIn("behapy convert", str(cm.exception))
            self.assertEqual(sorted(p for p in Path(root).rglob("*")), before)


if __name__ == "__main__":
    unittest.main()
