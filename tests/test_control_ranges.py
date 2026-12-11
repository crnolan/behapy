import copy
import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy.signal as sig
from intervaltree import Interval, IntervalTree
from scipy.optimize import least_squares

from behapy import fp
from behapy.config import JointSettings, PreprocessConfig
from behapy.containers import Preprocessed, Raw
from behapy.dataset import Dataset, PreprocessStatus, RecordingId
from behapy.fp import control as fp_control
from behapy.fp import steps as fp_steps

FS = 16.0
EDGES = (0.02, 0.23, 0.64, 1.8)
# Nyquist frequency of the recordings the default edges were selected on
# (1017.25 Hz downsampled by 64)
EVAL_FS = 1017.2526245117188 / 64


def _dblexp(t, a1, a2, tau1, tau_offset):
    return a1 * np.exp(-t / tau1) + a2 * np.exp(-t / (tau1 + tau_offset)) + 1


# Bands of the synthetic shared artefact: one well below the first edge and
# one inside each default range, away from its edges, so that the gain of
# each range is well defined.
ARTEFACT_BANDS = ((0.002, 0.008), (0.05, 0.12), (0.32, 0.45), (0.9, 1.3), (2.8, 4.5))


def _band_noise(rng, n, fs, sds):
    """Noise with a chosen SD in each of ARTEFACT_BANDS."""
    comps = []
    for (lo, hi), sd in zip(ARTEFACT_BANDS, sds):
        sos = sig.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
        c = sig.sosfiltfilt(sos, rng.standard_normal(n))
        comps.append(c / c.std() * sd)
    return comps


def _transients(rng, n, fs, rate=0.05, amplitude=0.08, decay=1.5):
    """Sparse positive sensor transients with an exponential decay."""
    events = (rng.random(n) < rate / fs) * rng.uniform(0.5, 1.5, n)
    kernel = np.exp(-np.arange(int(8 * decay * fs)) / (decay * fs))
    return amplitude * np.convolve(events, kernel)[:n]


def _synthetic(
    seed=0,
    duration=1800.0,
    fs=FS,
    gains=(1.0, 1.7, 2.0, 0.5),
    shared_sd=(0.01, 0.01, 0.006, 0.003, 0.003),
    control_noise=0.0003,
    signal_noise=0.002,
    leak=0.0,
):
    """Signal and control with two bleaching baselines, a shared
    multiplicative artefact with a known gain per frequency range, a white
    control noise floor and sensor transients in the signal.

    ``leak`` adds that fraction of the sensor signal to the control
    (negative for a control that carries inverted sensor signal).
    """
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    t = np.arange(n) / fs
    Pa = 60 * _dblexp(t, 0.4, 0.3, 60.0, 900.0)
    Pb = 80 * _dblexp(t, 0.2, 0.3, 80.0, 1200.0)
    slow, *bands = _band_noise(rng, n, fs, shared_sd)
    g = _transients(rng, n, fs)
    shared_a = slow + sum(k * m for k, m in zip(gains, bands))
    shared_b = slow + sum(bands)
    Fa = Pa * (1 + g) * (1 + shared_a) * (1 + signal_noise * rng.standard_normal(n))
    Fb = (
        Pb
        * (1 + leak * g)
        * (1 + shared_b)
        * (1 + control_noise * rng.standard_normal(n))
    )
    return {"t": t, "Fa": Fa, "Fb": Fb, "Pa": Pa, "Pb": Pb, "g": g, "fs": fs}


def _a_n(d):
    """Signal and control ratio relative to the true baselines."""
    ratio = d["Fb"] / d["Pb"]
    return d["Fa"] / d["Pa"] - 1, ratio / np.nanmean(ratio) - 1


def _band_var(x, fs, lo, hi):
    sos = sig.butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return np.var(sig.sosfiltfilt(sos, x))


def _error_var(y, d):
    """Variance above the first edge of the difference between an estimate
    and the true sensor signal."""
    err = y - d["g"]
    return np.var(err - fp.split_ranges(err, d["fs"], EDGES[:1])[0])


def _frame(d, control_type="isosbestic"):
    """The signal and its control, as a recording."""
    index = pd.to_timedelta(d["t"], unit="s")
    index.name = "time"
    df = pd.DataFrame({"sig": d["Fa"], "ctl": d["Fb"]}, index=index)
    return Raw(
        df, d["fs"], {"sig": "signal", "ctl": control_type}, {"sig": "ctl", "ctl": None}
    )


def _reference_effective_edges(edges, duration, fs, n_min):
    """The rule of the reference implementation (effective_edges), written for
    edges in Hz; edges[0] is the fixed first edge."""
    e = [*edges, fs / 2]
    keep = list(edges[1:])
    i = 0
    while i < len(e) - 2:
        if 2 * (e[i + 1] - e[i]) * duration < n_min:
            del e[i + 1], keep[i]
        else:
            i += 1
    while len(e) > 2 and 2 * (e[-1] - e[-2]) * duration < n_min:
        del e[-2], keep[-1]
    return [edges[0], *keep]


class SplitRangesTests(unittest.TestCase):
    def test_parts_sum_to_input(self):
        rng = np.random.default_rng(1)
        x = np.cumsum(rng.standard_normal(20000)) * 0.01 + rng.standard_normal(20000)
        low, parts = fp.split_ranges(x, FS, EDGES)
        self.assertEqual(parts.shape, (x.size, len(EDGES)))
        np.testing.assert_allclose(low + parts.sum(axis=1), x, rtol=0, atol=1e-10)

    def test_weight_is_half_at_each_edge(self):
        n = int(4000 * FS)
        t = np.arange(n) / FS
        mid = slice(n // 4, 3 * n // 4)

        def weight(part, f):
            # amplitude of the part at frequency f, relative to the input
            ref = np.exp(-2j * np.pi * f * t[mid])
            return 2 * np.abs(np.mean(part[mid] * ref))

        for j, f in enumerate(EDGES):
            low, parts = fp.split_ranges(np.sin(2 * np.pi * f * t), FS, EDGES)
            below = low if j == 0 else parts[:, j - 1]
            self.assertAlmostEqual(weight(below, f), 0.5, delta=0.01)
            self.assertAlmostEqual(weight(parts[:, j], f), 0.5, delta=0.01)


class MergeRangesTests(unittest.TestCase):
    def test_duration_table(self):
        # derivatives/control-range-selection/default/default_ranges_by_duration.tsv
        table = {
            25: [(1.0, [0.02]), (7.1, [0.02, 1.8]), (20.2, [0.02, 0.64, 1.8]),
                 (59.6, [0.02, 0.23, 0.64, 1.8])],
            50: [(1.0, [0.02]), (14.1, [0.02, 1.8]), (40.4, [0.02, 0.64, 1.8]),
                 (119.1, [0.02, 0.23, 0.64, 1.8])],
            100: [(1.0, [0.02]), (28.1, [0.02, 1.8]), (80.7, [0.02, 0.64, 1.8]),
                  (238.1, [0.02, 0.23, 0.64, 1.8])],
            200: [(1.0, [0.02]), (56.2, [0.02, 1.8]), (161.3, [0.02, 0.64, 1.8]),
                  (476.2, [0.02, 0.23, 0.64, 1.8])],
        }
        for n_min, expected in table.items():
            found, previous = [], None
            for duration in np.arange(1.0, 1200.0, 0.1):
                edges, _ = fp.merge_ranges(EDGES, duration, EVAL_FS, n_min)
                if edges != previous:
                    found.append((round(float(duration), 1), edges))
                    previous = edges
            self.assertEqual(found, expected, msg=f"n_min {n_min}")

    def test_default_rule_does_not_act_from_five_minutes(self):
        edges, n_ind = fp.merge_ranges(EDGES, 300.0, EVAL_FS, 50)
        self.assertEqual(edges, list(EDGES))
        np.testing.assert_allclose(n_ind[:3], [126, 246, 696])

    def test_matches_reference_rule(self):
        rng = np.random.default_rng(2)
        grid = [0.02 * 2 ** (k / 2) for k in range(17)]
        for _ in range(2000):
            k = rng.integers(0, 6)
            edges = [grid[0], *sorted(rng.choice(grid[1:], size=k, replace=False))]
            duration = float(np.exp(rng.uniform(np.log(2), np.log(4000))))
            fs = float(rng.choice([12.0, EVAL_FS, 20.0]))
            n_min = float(rng.choice([25, 50, 100, 200]))
            used, n_ind = fp.merge_ranges(edges, duration, fs, n_min)
            self.assertEqual(used, _reference_effective_edges(edges, duration, fs, n_min))
            self.assertEqual(len(n_ind), len(used))
            if len(used) > 1:
                self.assertGreaterEqual(min(n_ind), n_min)

    def test_no_minimum_keeps_all_edges(self):
        self.assertEqual(fp.merge_ranges(EDGES, 5.0, FS, 0)[0], list(EDGES))

    def test_edges_at_or_above_nyquist_are_dropped(self):
        # only the arrays and the sampling rate matter here
        a, n = _a_n(_synthetic(duration=120.0))
        with self.assertLogs("behapy.fp", level="WARNING") as log:
            _, info = fp.fit_control_ranges(a, n, 3.0, EDGES)
        self.assertEqual(info["edges_requested"], [0.02, 0.23, 0.64])
        self.assertTrue(any("Nyquist" in m for m in log.output))
        with self.assertRaises(ValueError):
            fp.fit_control_ranges(a, n, 3.0, [0.64, 0.23])
        with self.assertRaises(ValueError):
            fp.fit_control_ranges(a, n, 3.0, [0.0, 0.23])


class FitControlRangesTests(unittest.TestCase):
    def test_recovers_known_gains(self):
        gains = (1.0, 1.7, 2.0, 0.5)
        d = _synthetic(seed=3, gains=gains)
        a, n = _a_n(d)
        ratio, info = fp.fit_control_ranges(a, n, d["fs"], EDGES)
        self.assertEqual(info["edges"], list(EDGES))
        np.testing.assert_allclose(info["coefficients"], gains, rtol=0.12)
        self.assertEqual(info["coefficients"], info["coefficients_fitted"])
        self.assertFalse(info["negative_coupling"])
        self.assertEqual(info["clipped_ranges"], [])
        self.assertTrue(all(c > 0.1 for c in info["coherence"]))
        np.testing.assert_allclose(
            info["n_independent"],
            2 * np.diff([*EDGES, d["fs"] / 2]) * info["duration"],
        )
        self.assertAlmostEqual(info["duration"], 1800.0 - 2 * 25.0, delta=0.2)
        # the corrected signal is closer to the true transients than the
        # plain ratio, and than no correction
        fitted = (1 + a) / ratio - 1
        plain = (1 + a) / (1 + n) - 1
        self.assertLess(_error_var(fitted, d), _error_var(plain, d))
        self.assertLess(_error_var(fitted, d), _error_var(a, d))

    def test_regression_leaves_out_the_ends(self):
        d = _synthetic(seed=3, duration=600.0)
        a, n = _a_n(d)
        info = fp.fit_control_ranges(a, n, d["fs"], EDGES)[1]
        self.assertEqual(info["guard"], 25.0)
        self.assertAlmostEqual(info["duration"], 600.0 - 2 * 25.0, delta=0.2)
        # a shared deflection with a gain of 5 in the first seconds only
        a, n = a.copy(), n.copy()
        bump = 0.1 * np.exp(-np.arange(a.size) / d["fs"])
        a += 5 * bump
        n += bump
        logging.disable(logging.WARNING)
        try:
            guarded = fp.fit_control_ranges(a, n, d["fs"], EDGES)[1]
            unguarded = fp.fit_control_ranges(a, n, d["fs"], EDGES, guard=0)[1]
        finally:
            logging.disable(logging.NOTSET)
        self.assertAlmostEqual(unguarded["duration"], 600.0, delta=0.1)
        np.testing.assert_allclose(
            guarded["coefficients_fitted"], info["coefficients_fitted"], rtol=0.15
        )
        self.assertGreater(
            unguarded["coefficients_fitted"][0], 1.5 * info["coefficients_fitted"][0]
        )

    def test_coefficient_one_below_first_edge(self):
        d = _synthetic(seed=4)
        a, n = _a_n(d)
        ratio, _ = fp.fit_control_ranges(a, n, d["fs"], EDGES)
        low_ratio, _ = fp.split_ranges(ratio - 1, d["fs"], EDGES[:1])
        low_n, _ = fp.split_ranges(n, d["fs"], EDGES[:1])
        # compare away from the ends, where the filters of the two splits differ
        mid = slice(len(n) // 10, -len(n) // 10)
        self.assertLess(np.std((low_ratio - low_n)[mid]), 0.02 * np.std(low_n[mid]))

    def test_dim_control_adds_no_variance_at_1_to_7_hz(self):
        # artefact concentrated at low frequencies, control noise 2% per sample
        d = _synthetic(
            seed=5, shared_sd=(0.01, 0.006, 0.004, 0.001, 0.0005), control_noise=0.02
        )
        a, n = _a_n(d)
        ratio, info = fp.fit_control_ranges(a, n, d["fs"], EDGES)
        # coefficients above 0.64 Hz go to about 0
        self.assertLess(max(abs(c) for c in info["coefficients_fitted"][2:]), 0.1)
        self.assertFalse(info["negative_coupling"])
        fitted = (1 + a) / ratio - 1
        plain = (1 + a) / (1 + n) - 1
        var_a = _band_var(a, d["fs"], 1.0, 7.0)
        self.assertLess(_band_var(fitted, d["fs"], 1.0, 7.0), 1.01 * var_a)
        # a coefficient of 1 at all frequencies adds the control noise
        self.assertGreater(_band_var(plain, d["fs"], 1.0, 7.0), 5 * var_a)
        # and the fitted ranges still remove shared low-frequency artefact
        self.assertGreater(min(info["coefficients"][:2]), 0.5)
        self.assertLess(_error_var(fitted, d), 0.6 * _error_var(a, d))
        self.assertLess(_error_var(fitted, d), 0.6 * _error_var(plain, d))

    def test_short_recording_fits_fewer_ranges(self):
        d = _synthetic(seed=6, duration=100.0)
        a, n = _a_n(d)
        _, info = fp.fit_control_ranges(a, n, d["fs"], EDGES)
        self.assertEqual(info["edges_requested"], list(EDGES))
        self.assertEqual(info["edges"], [0.02, 0.64, 1.8])
        self.assertEqual(len(info["coefficients"]), 3)
        self.assertEqual(len(info["n_independent"]), 3)
        self.assertGreaterEqual(min(info["n_independent"]), 50)
        # 25 s at each end are left out of the regression
        self.assertEqual(info["guard"], 25.0)
        self.assertAlmostEqual(info["duration"], 50.0, delta=0.2)
        # shorter still: the guard is halved until half of the data is left
        logging.disable(logging.WARNING)
        try:
            _, info = fp.fit_control_ranges(a[:960], n[:960], d["fs"], EDGES)  # 60 s
            self.assertEqual(info["guard"], 12.5)
            self.assertAlmostEqual(info["duration"], 35.0, delta=0.2)
            self.assertEqual(info["edges"], [0.02, 1.8])
            _, info = fp.fit_control_ranges(a[:160], n[:160], d["fs"], EDGES)  # 10 s
            self.assertEqual(info["edges"], [0.02])
            self.assertEqual(len(info["coefficients"]), 1)
        finally:
            logging.disable(logging.NOTSET)

    def test_rejected_samples(self):
        d = _synthetic(seed=7)
        a, n = _a_n(d)
        full = fp.fit_control_ranges(a, n, d["fs"], EDGES)[1]
        a, n = a.copy(), n.copy()
        gaps = [(3000, 3400), (9000, 9050), (20000, 21000)]
        for lo, hi in gaps:
            a[lo:hi] = np.nan
            n[lo:hi] = np.nan
        n[15000:15100] = np.nan  # rejected in the control only
        ratio, info = fp.fit_control_ranges(a, n, d["fs"], EDGES)
        # rejected samples stay NaN and do not count towards the duration,
        # nor do the samples within half a period of the first edge (25 s)
        # of the four gaps and of the two ends
        self.assertTrue(np.array_equal(np.isnan(ratio), np.isnan(n)))
        valid = np.isfinite(a) & np.isfinite(n)
        self.assertEqual(info["guard"], 25.0)
        self.assertAlmostEqual(
            info["duration"], valid.sum() / d["fs"] - 5 * 2 * 25.0, delta=0.5
        )
        np.testing.assert_allclose(
            info["coefficients"], full["coefficients"], rtol=0.1
        )
        unguarded = fp.fit_control_ranges(a, n, d["fs"], EDGES, guard=0)[1]
        self.assertAlmostEqual(unguarded["duration"], valid.sum() / d["fs"])
        guarded = fp.fit_control_ranges(a, n, d["fs"], EDGES, guard=10.0)[1]
        self.assertAlmostEqual(
            guarded["duration"], unguarded["duration"] - 5 * 2 * 10.0, delta=0.5
        )

    def test_guard_keeps_artefact_flanks_out_of_the_regression(self):
        # a rejected artefact whose flanks were left in: a large shared
        # deflection with a gain of 5 next to the rejected interval
        d = _synthetic(seed=7)
        a, n = _a_n(d)
        clean = fp.fit_control_ranges(a, n, d["fs"], EDGES)[1]
        a, n = a.copy(), n.copy()
        centre = 12000
        bump = 0.5 * np.exp(-0.5 * ((np.arange(a.size) - centre) / d["fs"]) ** 2)
        a += 5 * bump
        n += bump
        a[centre - 16:centre + 16] = np.nan  # 2 s rejected, flanks remain
        n[centre - 16:centre + 16] = np.nan
        logging.disable(logging.WARNING)
        try:
            guarded = fp.fit_control_ranges(a, n, d["fs"], EDGES)[1]
            unguarded = fp.fit_control_ranges(a, n, d["fs"], EDGES, guard=0)[1]
        finally:
            logging.disable(logging.NOTSET)
        np.testing.assert_allclose(
            guarded["coefficients_fitted"], clean["coefficients_fitted"], rtol=0.1
        )
        self.assertGreater(
            unguarded["coefficients_fitted"][0], 1.5 * clean["coefficients_fitted"][0]
        )

    def test_negative_coupling_is_clipped_and_flagged(self):
        # the control carries an inverted copy of the sensor signal
        d = _synthetic(
            seed=8, leak=-0.17, shared_sd=(0.01, 0.0, 0.0, 0.0, 0.0), control_noise=0.002
        )
        a, n = _a_n(d)
        with self.assertLogs("behapy.fp", level="WARNING") as log:
            ratio, info = fp.fit_control_ranges(a, n, d["fs"], EDGES)
        self.assertTrue(all(c < 0 for c in info["coefficients_fitted"][:3]))
        self.assertTrue(all(c == 0 for c in info["coefficients"][:3]))
        self.assertTrue(info["negative_coupling"])
        self.assertTrue(set(info["flagged_ranges"]) >= {0, 1, 2})
        self.assertTrue(set(info["flagged_ranges"]) <= set(info["clipped_ranges"]))
        self.assertTrue(any("inverted sensor signal" in m for m in log.output))
        self.assertFalse(any("ratiometric" in m for m in log.output))
        # the flagged ranges are left uncorrected: only the part of the
        # control below the first edge is applied
        low, _ = fp.split_ranges(n, d["fs"], EDGES[:1])
        if set(info["clipped_ranges"]) == {0, 1, 2, 3}:
            np.testing.assert_allclose(ratio, 1 + low, atol=1e-12)

    def test_dim_clean_control_is_clipped_but_not_flagged(self):
        # no shared variation above the first edge and a noisy control:
        # coefficients scatter around 0, and some come out negative
        n_clipped = 0
        for seed in range(20):
            d = _synthetic(
                seed=100 + seed,
                duration=600.0,
                shared_sd=(0.01, 0.0, 0.0, 0.0, 0.0),
                control_noise=0.02,
            )
            a, n = _a_n(d)
            logging.disable(logging.WARNING)
            try:
                _, info = fp.fit_control_ranges(a, n, d["fs"], EDGES)
            finally:
                logging.disable(logging.NOTSET)
            self.assertFalse(info["negative_coupling"], msg=f"seed {seed}: {info}")
            self.assertEqual(info["flagged_ranges"], [])
            for j in info["clipped_ranges"]:
                self.assertLess(info["coefficients_fitted"][j], 0)
                self.assertEqual(info["coefficients"][j], 0.0)
            n_clipped += bool(info["clipped_ranges"])
        self.assertGreater(n_clipped, 10)

    def test_control_ratio_stays_positive(self):
        # A rejected artefact whose flank was left in: the control is still
        # at a fifth of its level for 2 s after the rejected interval. Those
        # samples are outside the regression (guard), so the coefficients
        # stay above 1 and amplify the dip.
        d = _synthetic(seed=3)
        a, n = _a_n(d)
        clean_ratio, clean = fp.fit_control_ranges(a, n, d["fs"], EDGES)
        self.assertEqual(clean["n_floored"], 0)
        self.assertGreater(clean_ratio.min(), 0.5)
        a, n = a.copy(), n.copy()
        a[10000:10100] = np.nan
        n[10000:10100] = np.nan
        n[10100:10132] -= 0.8
        with self.assertLogs("behapy.fp", level="WARNING") as log:
            ratio, info = fp.fit_control_ranges(a, n, d["fs"], EDGES)
        self.assertGreater(max(info["coefficients"]), 1.5)
        self.assertGreater(info["n_floored"], 0)
        self.assertEqual(np.nanmin(ratio), 0.05)
        self.assertTrue(any("unrejected artefact" in m for m in log.output))
        valid = np.isfinite(a) & np.isfinite(n)
        self.assertTrue(np.isfinite(((1 + a) / ratio)[valid]).all())
        self.assertTrue((((1 + a) / ratio)[valid] > 0).all())

    def test_max_coefficient(self):
        # a gain of 6 in one range is limited to 3 by default
        d = _synthetic(seed=3, gains=(1.0, 1.7, 6.0, 0.5))
        a, n = _a_n(d)
        with self.assertLogs("behapy.fp", level="WARNING") as log:
            _, info = fp.fit_control_ranges(a, n, d["fs"], EDGES)
        self.assertEqual(info["max_coefficient"], 3.0)
        self.assertEqual(info["limited_ranges"], [2])
        self.assertGreater(info["coefficients_fitted"][2], 5.0)
        self.assertEqual(info["coefficients"][2], 3.0)
        # only that range is changed
        self.assertEqual(
            np.delete(info["coefficients"], 2).tolist(),
            np.delete(info["coefficients_fitted"], 2).tolist(),
        )
        self.assertAlmostEqual(info["coefficients"][0], 1.0, delta=0.12)
        self.assertTrue(any("limit" in m for m in log.output))
        # no limit
        _, info = fp.fit_control_ranges(a, n, d["fs"], EDGES, max_coefficient=None)
        self.assertIsNone(info["max_coefficient"])
        self.assertEqual(info["limited_ranges"], [])
        self.assertEqual(info["coefficients"], info["coefficients_fitted"])
        # another limit
        _, info = fp.fit_control_ranges(a, n, d["fs"], EDGES, max_coefficient=1.5)
        self.assertLessEqual(max(info["coefficients"]), 1.5)
        self.assertEqual(
            info["limited_ranges"],
            [j for j, c in enumerate(info["coefficients_fitted"]) if c > 1.5],
        )
        self.assertIn(2, info["limited_ranges"])
        with self.assertRaises(ValueError):
            fp.fit_control_ranges(a, n, d["fs"], EDGES, max_coefficient=0)

    def test_no_edges_gives_the_plain_ratio(self):
        a, n = _a_n(_synthetic(seed=3, duration=300.0))
        for edges in (None, []):
            ratio, info = fp.fit_control_ranges(a, n, FS, edges)
            np.testing.assert_allclose(ratio, 1 + n)
            self.assertEqual(info["edges"], [])
            self.assertEqual(info["coefficients"], [])


RECORD_KEYS = ["method", "zero_level", "channels", "settings", "baselines", "diagnostics"]


def _joint_config(**joint):
    """The default config with these settings of the joint fit."""
    return PreprocessConfig.from_dict({"joint": joint})


def _columns(out, signal="sig"):
    """The fitted columns of one signal of a normalised recording, by a
    short name."""
    return {
        "dff": out.data[(signal, "dff")].to_numpy(),
        "raw_fit": out.data[(signal, "baseline")].to_numpy(),
        "control_raw_fit": out.data[(signal, "control_baseline")].to_numpy(),
        "control_ratio": out.data[(signal, "control_ratio")].to_numpy(),
    }


# The columns of a signal that the joint fit normalised, in their order
JOINT_COLUMNS = [
    ("sig", "dff"),
    ("sig", "raw"),
    ("sig", "baseline"),
    ("sig", "control_raw"),
    ("sig", "control_baseline"),
    ("sig", "control_ratio"),
]


class JointFitTests(unittest.TestCase):
    """Output of ``normalise`` with the step-aware joint fit, and its record."""

    @classmethod
    def setUpClass(cls):
        cls.d = _synthetic(seed=9, duration=900.0, fs=10.0)
        cls.config = PreprocessConfig()
        cls.out = fp.normalise(_frame(cls.d), cls.config)
        cls.record = cls.out.fits["sig"]

    def test_default_config(self):
        joint = PreprocessConfig().to_dict()["joint"]
        self.assertEqual(
            joint,
            {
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
        )
        self.assertEqual(joint["min_step"], fp_steps.MIN_STEP)
        self.assertEqual(joint["n_starts"], fp_steps.N_STARTS)

    def test_defaults_are_the_constants_of_the_fit(self):
        # the defaults are stated once, in fp/steps.py and fp/control.py
        settings = JointSettings()
        self.assertEqual(settings.min_step, fp_steps.MIN_STEP)
        self.assertEqual(settings.n_starts, fp_steps.N_STARTS)
        self.assertEqual(settings.gap_step_s, fp_steps.GAP_STEP_S)
        self.assertEqual(settings.control_ranges, fp_control.CONTROL_RANGES)
        self.assertEqual(settings.control_min_samples, fp_control.CONTROL_MIN_SAMPLES)
        self.assertEqual(
            settings.control_max_coefficient, fp_control.CONTROL_MAX_COEFFICIENT
        )
        self.assertIs(type(settings.control_min_samples), int)
        self.assertEqual(PreprocessConfig().joint, settings)
        self.assertIs(fp.METHODS["joint"].settings, JointSettings)

    def test_output_columns(self):
        out, d = self.out, self.d
        self.assertIsInstance(out, Preprocessed)
        self.assertEqual(list(out.data.columns), JOINT_COLUMNS)
        self.assertEqual(list(out.data.columns.names), ["signal", "quantity"])
        self.assertTrue(out.data.index.equals(_frame(d).data.index))
        self.assertEqual(out.data.attrs, {})
        self.assertEqual(out.fs, d["fs"])
        self.assertEqual(out.types, {"sig": "signal", "ctl": "isosbestic"})
        self.assertEqual(out.references, {"sig": "ctl", "ctl": None})
        self.assertEqual(out.config, self.config.to_dict())
        np.testing.assert_array_equal(out["sig"]["raw"].to_numpy(), d["Fa"])
        np.testing.assert_array_equal(out["sig"]["control_raw"].to_numpy(), d["Fb"])
        cols = _columns(out)
        dff = cols["dff"]
        self.assertTrue(np.isfinite(dff).all())
        # 1 + dF/F is the signal over its baseline and the control ratio
        np.testing.assert_allclose(
            (1 + dff) * cols["control_ratio"], d["Fa"] / cols["raw_fit"], rtol=1e-12
        )
        # the control baseline is scaled so that the control averages 1 over it
        self.assertAlmostEqual(
            np.mean(d["Fb"] / cols["control_raw_fit"]), 1.0, places=12
        )

    def test_fit_params(self):
        record = self.record
        self.assertEqual(list(record), RECORD_KEYS)
        self.assertEqual(record["method"], "joint")
        self.assertEqual(record["zero_level"], "reference")
        self.assertEqual(
            record["channels"],
            {"signal": "sig", "control": "ctl", "control_type": "isosbestic"},
        )
        # every setting of the method, as used
        self.assertEqual(record["settings"], self.config.to_dict()["joint"])
        self.assertEqual(
            (
                record["settings"]["min_step"],
                record["settings"]["n_starts"],
                record["settings"]["seed"],
            ),
            (0.015, 32, 0),
        )
        self.assertEqual(list(record["baselines"]), ["signal", "control"])
        for role in ("signal", "control"):
            self.assertEqual(set(record["baselines"][role]), {"a1", "a2", "b1", "b2"})
        diagnostics = record["diagnostics"]
        self.assertEqual(
            list(diagnostics), ["steps", "reference", "control_ranges", "optimiser"]
        )
        self.assertEqual(
            set(diagnostics["steps"]),
            {
                "transitions", "gap_steps", "instrument_steps", "large_steps",
                "pruned", "n_detected", "n_edge",
            },
        )
        self.assertEqual(diagnostics["steps"]["gap_steps"], [])
        self.assertEqual(diagnostics["steps"]["instrument_steps"], [])
        self.assertEqual(diagnostics["steps"]["large_steps"], [])
        for key in ("rule", "start", "end", "kept_s", "short", "fallback", "c_ref"):
            self.assertIn(key, diagnostics["reference"])
        self.assertEqual(diagnostics["reference"]["rule"], "first")
        self.assertFalse(diagnostics["reference"]["short"])
        ranges = diagnostics["control_ranges"]
        for key in (
            "edges_requested", "min_samples", "edges", "guard", "duration",
            "n_independent",
            "coefficients_fitted", "coefficients", "correlation", "coherence", "z",
            "max_coefficient", "clipped_ranges", "limited_ranges", "flagged_ranges",
            "negative_coupling", "n_floored",
        ):
            self.assertIn(key, ranges)
        self.assertEqual(ranges["edges"], [0.02, 0.23, 0.64, 1.8])
        for key in ("n_independent", "coefficients", "coherence"):
            self.assertEqual(len(ranges[key]), 4)
        self.assertEqual(
            set(diagnostics["optimiser"]), {"status", "cost", "nfev", "stage1_cost"}
        )
        self.assertGreater(diagnostics["optimiser"]["status"], 0)
        # the record is written to the metadata file as JSON
        self.assertEqual(json.loads(json.dumps(record)), record)
        self.assertEqual(
            json.loads(json.dumps(self.out.fits)),
            self.out.fits,
        )
        self.assertEqual(list(self.out.fits), ["sig"])

    def test_coefficients_and_zero_level(self):
        out, d = self.out, self.d
        cols = _columns(out)
        dff = cols["dff"]
        ranges = self.record["diagnostics"]["control_ranges"]
        self.assertFalse(ranges["negative_coupling"])
        np.testing.assert_allclose(
            ranges["coefficients"], (1.0, 1.7, 2.0, 0.5), rtol=0.25
        )
        # closer to the true transients than the plain ratio
        plain = d["Fa"] / cols["raw_fit"] / (d["Fb"] / cols["control_raw_fit"]) - 1
        self.assertLess(_error_var(dff, d), _error_var(plain, d))
        # dF/F averages about 0 over the reference
        reference = self.record["diagnostics"]["reference"]
        inside = (d["t"] >= reference["start"]) & (d["t"] <= reference["end"])
        self.assertLess(abs(dff[inside].mean()), 2e-3)

    def test_reference_window_and_an_instrument_step(self):
        d = _synthetic(seed=16, duration=1800.0, fs=10.0)
        after = d["t"] > 900.0
        d["Fa"] = d["Fa"] * np.where(after, 0.8, 1.0)
        d["Fb"] = d["Fb"] * np.where(after, 0.7, 1.0)
        cfg = _joint_config(reference_window=[1050.0, 1250.0], n_starts=4)
        # an instrument step where nothing is rejected: a marked interval
        # of no length
        out = fp.normalise(_frame(d), cfg, interval_steps=[(900.0, 900.0, "instrument")])
        record = out.fits["sig"]
        diagnostics = record["diagnostics"]
        self.assertEqual(diagnostics["reference"]["rule"], "window")
        self.assertEqual(
            (diagnostics["reference"]["start"], diagnostics["reference"]["end"]),
            (1050.0, 1250.0),
        )
        (step,) = diagnostics["steps"]["instrument_steps"]
        self.assertEqual(step["time"], 900.0)
        self.assertAlmostEqual(step["step"], -0.2, delta=0.01)
        self.assertAlmostEqual(step["control_step"], -0.3, delta=0.01)
        self.assertEqual(diagnostics["steps"]["transitions"], [])
        # the window is recorded as it was asked for, and the step as marked
        self.assertEqual(record["settings"]["reference_window"], [1050.0, 1250.0])
        self.assertEqual(record["settings"], cfg.to_dict()["joint"])
        self.assertTrue(step["marked"])
        # dF/F averages about 0 over the window
        cols = _columns(out)
        dff = cols["dff"]
        inside = (d["t"] >= 1050.0) & (d["t"] <= 1250.0)
        self.assertLess(abs(dff[inside].mean()), 2e-3)
        # both steps are in the baselines, not in dF/F
        before = (d["t"] > 700.0) & (d["t"] < 880.0)
        self.assertLess(abs(dff[before].mean() - dff[inside].mean()), 0.01)
        at = np.searchsorted(d["t"], 900.0, side="right")
        for name, factor in (("raw_fit", 0.8), ("control_raw_fit", 0.7)):
            fit = cols[name]
            self.assertAlmostEqual(fit[at] / fit[at - 1], factor, delta=0.01)
        self.assertEqual(json.loads(json.dumps(record)), record)

    def test_rejected_interval_gets_a_step(self):
        d = _synthetic(seed=17, duration=900.0, fs=10.0)
        gap = (d["t"] >= 400.0) & (d["t"] < 430.0)
        shared = np.where(d["t"] >= 430.0, 0.9, 1.0)
        Fa = np.where(gap, np.nan, d["Fa"] * shared)
        Fb = np.where(gap, np.nan, d["Fb"] * shared)
        frame = _frame({**d, "Fa": Fa, "Fb": Fb})
        # by default an instrument step: into both baselines
        record = fp.normalise(frame, _joint_config(n_starts=4)).fits["sig"]
        steps = record["diagnostics"]["steps"]
        self.assertEqual(steps["gap_steps"], [])
        (step,) = steps["instrument_steps"]
        self.assertAlmostEqual(step["time"], 415.0, delta=0.2)
        self.assertFalse(step["marked"])
        self.assertAlmostEqual(step["control_step"], -0.1, delta=0.02)
        # with "keep", a kept step
        out = fp.normalise(frame, _joint_config(n_starts=4, gap_step_kind="keep"))
        record = out.fits["sig"]
        self.assertEqual(record["diagnostics"]["steps"]["instrument_steps"], [])
        (step,) = record["diagnostics"]["steps"]["gap_steps"]
        self.assertAlmostEqual(step["time"], 415.0, delta=0.2)
        self.assertAlmostEqual(step["control_step"], -0.1, delta=0.02)
        dff = out.data[("sig", "dff")]
        # rejected samples stay NaN, and a shift shared by both channels
        # is divided out of dF/F
        np.testing.assert_array_equal(dff.isna().to_numpy(), gap)
        np.testing.assert_array_equal(out.z("sig").isna().to_numpy(), gap)
        # the baselines are defined at rejected samples as well
        cols = _columns(out)
        for name in ("raw_fit", "control_raw_fit"):
            self.assertTrue(np.isfinite(cols[name]).all())
        before = dff[(d["t"] > 200.0) & (d["t"] < 400.0)].mean()
        after = dff[(d["t"] > 430.0) & (d["t"] < 630.0)].mean()
        self.assertLess(abs(after - before), 0.01)
        self.assertEqual(json.loads(json.dumps(record)), record)

    def test_inverted_sensor_changes_the_sign(self):
        cfg = _joint_config(inverted_sensor=True)
        inverted = fp.normalise(_frame(self.d), cfg)
        np.testing.assert_allclose(
            inverted.data[("sig", "dff")].to_numpy(),
            -self.out.data[("sig", "dff")].to_numpy(),
            atol=1e-12,
        )
        # The setting is in the record, and it is all that tells the two
        # records apart: the flat record of earlier versions did not
        # hold it, so the two had the same metadata.
        record = inverted.fits["sig"]
        self.assertIs(record["settings"]["inverted_sensor"], True)
        self.assertIs(self.record["settings"]["inverted_sensor"], False)
        self.assertEqual(record["settings"], cfg.to_dict()["joint"])
        expected = copy.deepcopy(self.record)
        expected["settings"]["inverted_sensor"] = True
        self.assertEqual(record, expected)
        self.assertNotEqual(record, self.record)

    def test_fit_is_repeatable_and_seeded(self):
        d = _synthetic(seed=18, duration=600.0, fs=10.0)
        a = fp.normalise(_frame(d), _joint_config(n_starts=4, seed=3))
        b = fp.normalise(_frame(d), _joint_config(n_starts=4, seed=3))
        pd.testing.assert_frame_equal(a.data, b.data)
        self.assertEqual(a.fits, b.fits)
        self.assertEqual(a.fits["sig"]["settings"]["n_starts"], 4)
        self.assertEqual(a.fits["sig"]["settings"]["seed"], 3)

    def test_short_recording_reports_fewer_ranges_and_a_short_reference(self):
        d = _synthetic(seed=10, duration=100.0)
        with self.assertLogs("behapy.fp.joint", level="WARNING") as log:
            out = fp.normalise(_frame(d), PreprocessConfig())
        diagnostics = out.fits["sig"]["diagnostics"]
        ranges = diagnostics["control_ranges"]
        self.assertEqual(ranges["edges_requested"], [0.02, 0.23, 0.64, 1.8])
        self.assertEqual(ranges["edges"], [0.02, 0.64, 1.8])
        self.assertEqual(len(ranges["coefficients"]), 3)
        self.assertEqual(len(ranges["n_independent"]), 3)
        self.assertTrue(diagnostics["reference"]["short"])
        self.assertTrue(any("reference" in m for m in log.output))

    def test_negative_coupling_flag(self):
        d = _synthetic(
            seed=11, duration=600.0, fs=10.0, leak=-0.17,
            shared_sd=(0.01, 0.0, 0.0, 0.0, 0.0), control_noise=0.002,
        )
        with self.assertLogs("behapy.fp", level="WARNING"):
            out = fp.normalise(_frame(d), PreprocessConfig())
        ranges = out.fits["sig"]["diagnostics"]["control_ranges"]
        self.assertTrue(ranges["negative_coupling"])
        self.assertTrue(all(c >= 0 for c in ranges["coefficients"]))

    def test_ratiometric_control_is_fitted_as_isosbestic(self):
        d = _synthetic(seed=12, duration=600.0, fs=10.0, leak=-0.3)
        cfg = _joint_config(n_starts=4)
        with self.assertLogs("behapy.fp.normalise", level="WARNING") as log:
            ratio = fp.normalise(_frame(d, "ratiometric"), cfg)
        warnings = [m for m in log.output if "typed 'ratiometric'" in m]
        self.assertEqual(len(warnings), 1)
        self.assertIn("'ctl'", warnings[0])
        self.assertIn("fitted as an isosbestic control", warnings[0])
        # the warning is for the type: an isosbestic control gives none
        with self.assertNoLogs("behapy.fp.normalise", level="WARNING"):
            iso = fp.normalise(_frame(d, "isosbestic"), cfg)
        # the same numbers in every column
        pd.testing.assert_frame_equal(ratio.data, iso.data)
        self.assertEqual(ratio.types, {"sig": "signal", "ctl": "ratiometric"})
        # and the same record, apart from the type of the control
        record = ratio.fits["sig"]
        self.assertEqual(record["channels"]["control_type"], "ratiometric")
        self.assertEqual(
            iso.fits["sig"]["channels"]["control_type"], "isosbestic"
        )
        expected = copy.deepcopy(iso.fits["sig"])
        expected["channels"]["control_type"] = "ratiometric"
        self.assertEqual(record, expected)
        self.assertEqual(list(record), RECORD_KEYS)
        self.assertNotIn("lambda", json.dumps(record))
        self.assertIn("control_ranges", record["diagnostics"])
        self.assertTrue(np.isfinite(ratio.data[("sig", "dff")].to_numpy()).all())

    def test_a_control_typed_control_is_recorded_as_such(self):
        d = _synthetic(seed=12, duration=300.0, fs=10.0)
        cfg = _joint_config(n_starts=2)
        with self.assertNoLogs("behapy.fp.normalise", level="WARNING"):
            out = fp.normalise(_frame(d, "control"), cfg)
        self.assertEqual(
            out.fits["sig"]["channels"],
            {"signal": "sig", "control": "ctl", "control_type": "control"},
        )


def _named_frame(d, signal, control, control_type="isosbestic"):
    """The recording of ``_frame`` with other names for its two channels."""
    return Raw(
        _frame(d).data.rename(columns={"sig": signal, "ctl": control}),
        d["fs"],
        {signal: "signal", control: control_type},
        {signal: control, control: None},
    )


class RecordTests(unittest.TestCase):
    """The fit record names its channels as values, never as keys."""

    METHODS = ("joint", "sequential", "debleach", "detrend")

    @classmethod
    def setUpClass(cls):
        # more than three filter lengths of detrend (3003 samples)
        cls.d = _synthetic(seed=21, duration=400.0, fs=10.0)

    def _config(self, method):
        return PreprocessConfig.from_dict(
            {"normalisation": {"isosbestic": method}, "joint": {"n_starts": 2}}
        )

    def test_a_channel_named_like_a_key_keeps_its_record(self):
        # In the flat record of earlier versions the name of a channel
        # was a key beside "method", "steps" and the others: a control
        # named "method" lost its baseline parameters to the name of the
        # method, and one named "steps" to the steps of the fit.
        for method in self.METHODS:
            cfg = self._config(method)
            plain = fp.normalise(_frame(self.d), cfg)
            for signal, control in (
                ("sig", "method"), ("sig", "steps"), ("method", "ctl"),
                ("zero_level", "settings"), ("GCaMP", "GCaMP.N"),
            ):
                with self.subTest(method=method, signal=signal, control=control):
                    named = fp.normalise(_named_frame(self.d, signal, control), cfg)
                    # the same numbers, column by column: a column is
                    # named by the signal and the quantity, whatever the
                    # control is called
                    self.assertEqual(
                        list(named.data.columns),
                        [(signal, quantity) for _, quantity in plain.data.columns],
                    )
                    np.testing.assert_array_equal(
                        named.data.to_numpy(), plain.data.to_numpy()
                    )
                    self.assertEqual(named.references, {signal: control, control: None})
                    # and the record of the same data under ordinary
                    # names, with the names exchanged
                    self.assertEqual(list(named.fits), [signal])
                    record = named.fits[signal]
                    expected = copy.deepcopy(plain.fits["sig"])
                    expected["channels"]["signal"] = signal
                    if expected["channels"]["control"] is not None:
                        expected["channels"]["control"] = control
                    self.assertEqual(record, expected)
                    self.assertEqual(list(record), RECORD_KEYS)
                    self.assertEqual(record["method"], method)
                    self.assertEqual(json.loads(json.dumps(record)), record)

    def test_baselines_of_a_control_named_method(self):
        named = fp.normalise(
            _named_frame(self.d, "sig", "method"), self._config("joint")
        )
        record = named.fits["sig"]
        self.assertEqual(record["method"], "joint")
        self.assertEqual(
            record["channels"],
            {"signal": "sig", "control": "method", "control_type": "isosbestic"},
        )
        self.assertEqual(set(record["baselines"]["control"]), {"a1", "a2", "b1", "b2"})
        self.assertTrue(
            all(isinstance(v, float) for v in record["baselines"]["control"].values())
        )
        self.assertNotEqual(record["baselines"]["control"], record["baselines"]["signal"])
        self.assertIn("transitions", record["diagnostics"]["steps"])

    def test_the_method_runs_on_arrays_and_gives_the_columns_of_normalise(self):
        d = self.d
        method = fp.METHODS["joint"]
        self.assertEqual(
            (method.name, method.needs_control, method.zero_level, method.settings),
            ("joint", True, "reference", JointSettings),
        )
        settings = JointSettings(n_starts=2)
        result = method.run(d["t"], d["Fa"], d["Fb"], d["fs"], settings)
        self.assertIsInstance(result, fp.MethodResult)
        self.assertEqual(
            list(result.columns),
            ["dff", "baseline", "control_baseline", "control_ratio"],
        )
        out = fp.normalise(_frame(d), self._config("joint"))
        cols = _columns(out)
        for role, name in (
            ("dff", "dff"), ("baseline", "raw_fit"),
            ("control_baseline", "control_raw_fit"), ("control_ratio", "control_ratio"),
        ):
            np.testing.assert_array_equal(result.columns[role], cols[name])
        # what the method knows of the record; normalise adds the channels
        self.assertEqual(
            list(result.record),
            ["method", "zero_level", "settings", "baselines", "diagnostics"],
        )
        record = out.fits["sig"]
        self.assertEqual(result.record, {k: record[k] for k in result.record})
        # the direct call is that of the array function with the settings
        fit = fp.joint_fit_arrays(d["t"], d["Fa"], d["Fb"], d["fs"], n_starts=2)
        np.testing.assert_array_equal(result.columns["dff"], fit.dff)
        with self.assertRaisesRegex(ValueError, "needs a control"):
            method.run(d["t"], d["Fa"], None, d["fs"], settings)

    def test_the_names_are_used_in_messages_only(self):
        d = _synthetic(seed=14, duration=300.0, fs=10.0)
        d["Fb"][2000] = 0.0
        run = fp.METHODS["joint"].run
        with self.assertRaisesRegex(ValueError, "the control channel"):
            run(d["t"], d["Fa"], d["Fb"], d["fs"], JointSettings(n_starts=1))
        with self.assertRaisesRegex(ValueError, "channel 'iso'"):
            run(
                d["t"], d["Fa"], d["Fb"], d["fs"], JointSettings(n_starts=1),
                names=("channel 'dLight'", "channel 'iso'"),
            )


class NormaliseJointTests(unittest.TestCase):
    def test_normalise_writes_dff_and_z(self):
        d = _synthetic(seed=15, duration=300.0, fs=10.0)
        out = fp.normalise(_frame(d), _joint_config(n_starts=4))
        self.assertEqual(list(out.data.columns), JOINT_COLUMNS)
        dff = out.data[("sig", "dff")]
        np.testing.assert_allclose(
            out.z("sig"), (dff - dff.mean()) / dff.std()
        )
        record = out.fits["sig"]
        self.assertEqual(record["method"], "joint")
        self.assertEqual(record["zero_level"], "reference")
        self.assertEqual(record["settings"]["n_starts"], 4)
        json.dumps(out.fits)

    def test_ratiometric_channels_use_the_joint_fit(self):
        self.assertEqual(PreprocessConfig().normalisation["ratiometric"], "joint")
        d = _synthetic(seed=15, duration=300.0, fs=10.0)
        with self.assertLogs("behapy.fp.normalise", level="WARNING") as log:
            out = fp.normalise(_frame(d, "ratiometric"), _joint_config(n_starts=2))
        self.assertTrue(any("typed 'ratiometric'" in m for m in log.output))
        self.assertIn(("sig", "dff"), out.data.columns)
        self.assertEqual(out.fits["sig"]["method"], "joint")
        # "ratio" is no method: the config that names it does not load
        with self.assertRaises(ValueError) as cm:
            PreprocessConfig.from_dict({"normalisation": {"ratiometric": "ratio"}})
        message = str(cm.exception)
        self.assertIn("'normalisation.ratiometric'", message)
        self.assertIn("'ratio'", message)
        for name in fp.METHODS:
            self.assertIn(name, message)

    def test_normalise_takes_a_config_and_not_a_dict(self):
        d = _synthetic(seed=15, duration=300.0, fs=10.0)
        with self.assertRaisesRegex(TypeError, "PreprocessConfig"):
            fp.normalise(_frame(d), {"joint": {"n_starts": 2}})
        with self.assertRaises(TypeError):
            fp.normalise(_frame(d), methods="joint")
        with self.assertRaises(TypeError):
            fp.normalise(_frame(d), params={"joint": {"n_starts": 2}})

    def test_a_signal_without_a_reference_cannot_take_the_joint_fit(self):
        # Earlier versions normalised such a signal with detrend, with a
        # warning. Now the config that asks for it does not load,
        d = _synthetic(seed=15, duration=300.0, fs=10.0)
        for method in ("joint", "sequential"):
            with self.subTest(method=method):
                with self.assertRaises(ValueError) as cm:
                    PreprocessConfig.from_dict({"normalisation": {"raw": method}})
                message = str(cm.exception)
                self.assertIn("'normalisation.raw'", message)
                self.assertIn("needs a control", message)
                self.assertIn("debleach, detrend", message)
                # and normalise raises for a config that was made without
                # that check.
                cfg = PreprocessConfig()
                cfg.normalisation["raw"] = method
                frame = Raw(_frame(d).data[["sig"]], d["fs"], {"sig": "signal"}, {"sig": None})
                with self.assertRaises(ValueError) as cm:
                    fp.normalise(frame, cfg)
                message = str(cm.exception)
                self.assertIn(f"'{method}'", message)
                self.assertIn("'sig'", message)
                self.assertIn("debleach, detrend", message)

    def test_a_name_that_is_no_method_raises_in_normalise_too(self):
        d = _synthetic(seed=15, duration=300.0, fs=10.0)
        cfg = PreprocessConfig()
        cfg.normalisation["isosbestic"] = "fit"
        with self.assertRaises(ValueError) as cm:
            fp.normalise(_frame(d), cfg)
        message = str(cm.exception)
        self.assertIn("'fit'", message)
        for name in fp.METHODS:
            self.assertIn(name, message)


class JointFitInputTests(unittest.TestCase):
    def test_starting_point_outside_bounds_is_clipped(self):
        # a pre-fit amplitude on its bound, off by rounding
        d = _synthetic(seed=13, duration=300.0, fs=10.0)
        x0, bounds = fp.starting_point(d["t"], d["Fa"], d["Fb"])
        self.assertEqual((x0.shape, bounds.shape), ((8,), (8, 2)))
        self.assertTrue(np.all((x0 >= bounds[:, 0]) & (x0 <= bounds[:, 1])))
        x0 = x0.copy()
        x0[0] = bounds[0, 1] * (1 + 1e-7)
        x0[5] = bounds[5, 1] * (1 + 1e-7)
        fit = fp.joint_fit_arrays(
            d["t"], d["Fa"], d["Fb"], d["fs"], x0=x0, bounds=bounds, n_starts=1
        )
        self.assertTrue(
            np.all((fit.params >= bounds[:, 0]) & (fit.params <= bounds[:, 1]))
        )

    def test_dblexp_measures_time_from_the_first_sample(self):
        t = np.arange(5.0, 105.0, 0.5)
        expected = (
            1 + 0.4 * np.exp(-(t - 5.0) / 20.0) + 0.3 * np.exp(-(t - 5.0) / 320.0)
        )
        np.testing.assert_allclose(
            fp.dblexp(t, 0.4, 0.3, 20.0, 300.0), expected, rtol=1e-14
        )

    def test_pre_fit_is_the_specified_fit(self):
        # The fit that gives the joint fit its start ends at slightly
        # different parameters on different machines, so the port tests
        # compare its result to 1e-3 only. That cannot tell a change of
        # its settings, which are therefore checked here: a double
        # exponential through all samples, residual
        # (F / P - mean(F / P)) * P with 0 at rejected samples, soft-L1
        # loss, x_scale [1, 1, 10, 100], 3-point Jacobian, time
        # constants bounded by the largest time value.
        d = _synthetic(seed=13, duration=300.0, fs=10.0)
        t = d["t"] + 5.0
        Fa = d["Fa"].copy()
        Fa[200:260] = np.nan
        with patch(
            "behapy.fp.baseline.least_squares", wraps=least_squares
        ) as fit:
            x0, bounds = fp.starting_point(t, Fa, d["Fb"])
        self.assertEqual(fit.call_count, 2)
        for call, F in zip(fit.call_args_list, (Fa, d["Fb"])):
            kwargs = call.kwargs
            self.assertEqual(list(kwargs["x_scale"]), [1, 1, 10, 100])
            self.assertEqual(kwargs["jac"], "3-point")
            self.assertEqual(kwargs["loss"], "soft_l1")
            self.assertEqual(kwargs["max_nfev"], 10000)
            self.assertNotIn("ftol", kwargs)
            lower, upper = kwargs["bounds"]
            amplitude = 10 * (np.nanmax(F) / np.nanmin(F) - 1)
            self.assertEqual(list(lower), [0, 0, 10, 100])
            np.testing.assert_allclose(
                upper, [amplitude, amplitude, t.max(), 2 * t.max()], rtol=1e-14
            )
            params = (0.3, 0.2, 40.0, 500.0)
            P = fp.dblexp(t, *params)
            expected = (F / P - np.nanmean(F / P)) * P
            expected[np.isnan(F)] = 0.0
            residuals = call.args[0](params, *kwargs["args"])
            np.testing.assert_allclose(residuals, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(bounds[[2, 6], 1], t.max())
        np.testing.assert_array_equal(bounds[[3, 7], 1], 2 * t.max())

    def test_non_positive_samples_raise_a_clear_error(self):
        # an unrejected dropout
        d = _synthetic(seed=14, duration=300.0, fs=10.0)
        d["Fa"][1000:1003] = -0.2
        cfg = PreprocessConfig()
        with self.assertRaises(ValueError) as cm:
            fp.normalise(_frame(d), cfg)
        message = str(cm.exception)
        # the message names the channel, as normalise knows it
        self.assertIn("channel 'sig'", message)
        self.assertIn("3 sample(s)", message)
        self.assertIn("reject", message)
        self.assertIn("t = 100.00 s", message)
        debleach = PreprocessConfig.from_dict({"normalisation": {"isosbestic": "debleach"}})
        with self.assertRaises(ValueError) as cm:
            fp.normalise(_frame(d), debleach)
        self.assertIn("channel 'sig'", str(cm.exception))
        d["Fa"][1000:1003] = np.nan  # rejected: the fit runs
        d["Fb"][2000] = 0.0
        with self.assertRaises(ValueError) as cm:
            fp.normalise(_frame(d), cfg)
        self.assertIn("channel 'ctl'", str(cm.exception))
        self.assertNotIn("the control channel", str(cm.exception))

    def test_unusable_input_raises_a_clear_error(self):
        d = _synthetic(seed=14, duration=300.0, fs=10.0)
        t, Fa, Fb, fs = d["t"], d["Fa"], d["Fb"], d["fs"]
        short = t < 45.0
        with self.assertRaisesRegex(ValueError, "sequential and debleach"):
            fp.joint_fit_arrays(t[short], Fa[short], Fb[short], fs)
        with self.assertRaisesRegex(ValueError, "No valid samples in the control"):
            fp.joint_fit_arrays(t, Fa, np.full_like(Fb, np.nan), fs)
        with self.assertRaisesRegex(ValueError, "same length"):
            fp.joint_fit_arrays(t, Fa[:-1], Fb, fs)
        for n_starts in (0, 2.5, -1):
            with self.assertRaisesRegex(ValueError, "n_starts"):
                fp.joint_fit_arrays(t, Fa, Fb, fs, n_starts=n_starts)
        with self.assertRaisesRegex(ValueError, "min_step"):
            fp.joint_fit_arrays(t, Fa, Fb, fs, min_step=-0.01)
        with self.assertRaisesRegex(ValueError, "reference window"):
            fp.joint_fit_arrays(
                t, Fa, Fb, fs, reference_window=(1000.0, 1100.0), n_starts=1
            )

    def test_no_torch_in_the_fp_package(self):
        source = Path(fp.__file__).parent
        for module in sorted(source.glob("*.py")):
            self.assertNotIn("torch", module.read_text(), module.name)


REMOVED_JOINT_KEYS = {
    "window_length": 150.0,
    "step": 20,
    "method": "least_squares",
    "maxiter": 1000,
    "weights": {"Fa": 1.0, "Fb": 1.0},
    "autoweight": True,
    "fit_noise_scale": True,
}

# The widgets of options that no longer exist, which the dashboard had
# before 0.9.0.
REMOVED_UI_PARAMETERS = (
    "debleach_fit_points", "debleach_dynamic_fit", "debleach_window_length",
    "debleach_step",
    "sequential_fit_signal_limit", "sequential_inverted_sensor",
    "sequential_dynamic_fit", "sequential_window_length", "sequential_step",
    "joint_window_length", "joint_step", "joint_method", "joint_maxiter",
    "exp_fit_points", "exp_fit_function",
)
UI_SETTINGS = (
    "downsample_factor", "reject_start_s", "raw", "isosbestic", "control", "ratiometric",
    "detrend_hp_numtaps", "detrend_hp_cutoff", "detrend_scale",
    "detrend_lp_numtaps", "detrend_lp_cutoff",
    "joint_inverted_sensor", "joint_control_ranges", "joint_control_min_samples",
    "joint_control_max_coefficient", "joint_reference_window",
    "joint_gap_step_s", "joint_gap_step_kind", "joint_min_step", "joint_n_starts", "joint_seed",
)


def _write_config(root, stored):
    """Write ``etc/preprocess.json`` of a project and return its path."""
    fn = Path(root) / "etc" / "preprocess.json"
    fn.parent.mkdir(parents=True, exist_ok=True)
    with open(fn, "w") as f:
        json.dump(stored, f)
    return fn


class ConfigTests(unittest.TestCase):
    def test_a_config_with_a_removed_key_does_not_load(self):
        # Earlier versions dropped each removed key with a warning. Now
        # the file does not load until behapy.convert has rewritten it.
        for key, value in REMOVED_JOINT_KEYS.items():
            with self.subTest(key=key), tempfile.TemporaryDirectory() as root:
                fn = _write_config(root, {"joint": {"inverted_sensor": True, key: value}})
                before = fn.read_bytes()
                with self.assertRaises(ValueError) as cm:
                    Dataset(root).load_config()
                message = str(cm.exception)
                # the key, the file and the converter
                self.assertIn(f"'joint.{key}'", message)
                self.assertIn(str(fn), message)
                self.assertIn("behapy convert", message)
                # and the keys that the section does have
                for known in PreprocessConfig().to_dict()["joint"]:
                    self.assertIn(known, message)
                self.assertEqual(fn.read_bytes(), before)
                with self.assertRaisesRegex(ValueError, f"'joint.{key}'"):
                    PreprocessConfig.from_dict({"joint": {key: value}})

    def test_a_config_in_the_layout_of_earlier_versions_does_not_load(self):
        old = {
            "downsample": {"factor": 16},
            "normalisation": {"isosbestic": "joint"},
            "debleach": {},
            "sequential": {},
            "joint": {"inverted_sensor": True},
        }
        with tempfile.TemporaryDirectory() as root:
            fn = _write_config(root, old)
            with self.assertRaises(ValueError) as cm:
                Dataset(root).load_config()
            message = str(cm.exception)
            self.assertIn("'downsample'", message)
            self.assertIn("downsample_factor", message)
            self.assertIn(str(fn), message)
            self.assertIn("behapy convert", message)
        for section in ("downsample", "debleach", "sequential", "smooth", "exp_fit"):
            with self.assertRaisesRegex(ValueError, f"'{section}'"):
                PreprocessConfig.from_dict({section: {}})
        # loading a project config must not change the defaults
        self.assertFalse(PreprocessConfig().joint.inverted_sensor)

    def test_settings_missing_from_a_file_take_the_defaults(self):
        defaults = PreprocessConfig().to_dict()
        with tempfile.TemporaryDirectory() as root:
            _write_config(root, {"joint": {"inverted_sensor": True}})
            with self.assertNoLogs("behapy", level="WARNING"):
                loaded = Dataset(root).load_config().to_dict()
        self.assertTrue(loaded["joint"]["inverted_sensor"])
        for key in (
            "control_ranges", "control_min_samples", "control_max_coefficient",
            "reference_window", "gap_step_s", "gap_step_kind", "min_step",
            "n_starts", "seed",
        ):
            self.assertEqual(loaded["joint"][key], defaults["joint"][key])
        self.assertEqual(set(loaded["joint"]), set(defaults["joint"]))
        self.assertEqual(
            {k: v for k, v in loaded.items() if k != "joint"},
            {k: v for k, v in defaults.items() if k != "joint"},
        )
        # loading a project config must not change the defaults
        self.assertFalse(PreprocessConfig().joint.inverted_sensor)
        self.assertEqual(PreprocessConfig().to_dict(), defaults)

    def test_config_values_of_the_joint_fit_load(self):
        with tempfile.TemporaryDirectory() as root:
            user = {
                "joint": {
                    "reference_window": [10.0, 200.0],
                    "gap_step_kind": "keep",
                    "min_step": None,
                    "n_starts": 8,
                    "seed": 5,
                }
            }
            _write_config(root, user)
            with self.assertNoLogs("behapy", level="WARNING"):
                loaded = Dataset(root).load_config()
        stored = loaded.to_dict()
        for key, value in user["joint"].items():
            self.assertEqual(stored["joint"][key], value)
        self.assertEqual(loaded.joint.reference_window, (10.0, 200.0))
        self.assertEqual(loaded.joint.gap_step_kind, "keep")
        self.assertIsNone(loaded.joint.min_step)
        self.assertIsNone(PreprocessConfig().joint.reference_window)
        self.assertEqual(PreprocessConfig().joint.gap_step_kind, "instrument")

    def test_values_of_the_wrong_kind_raise(self):
        for key, value in (
            ("inverted_sensor", 1),
            ("control_ranges", "0.02, 0.23"),
            ("control_ranges", [0.02, "x"]),
            ("control_min_samples", "50"),
            ("control_min_samples", True),
            ("control_max_coefficient", [3.0]),
            ("reference_window", [5.0]),
            ("reference_window", [50.0, 10.0]),
            ("reference_window", "10, 50"),
            ("fixed_steps", [300.0]),
            ("gap_step_kind", "tonic"),
            ("gap_step_kind", None),
            ("gap_step_kind", 1),
            ("gap_step_s", "10"),
            ("min_step", False),
            ("n_starts", 2.5),
            ("n_starts", True),
            ("n_starts", None),
            ("seed", 0.5),
        ):
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(ValueError, f"'joint.{key}'"):
                    PreprocessConfig.from_dict({"joint": {key: value}})
        # what a file may hold in their place
        cfg = PreprocessConfig.from_dict(
            {
                "joint": {
                    "control_ranges": None, "control_max_coefficient": None,
                    "gap_step_s": None, "min_step": 0, "control_min_samples": 50,
                    "reference_window": [300, 900], "gap_step_kind": "keep",
                }
            }
        )
        stored = cfg.to_dict()["joint"]
        self.assertIsNone(stored["control_ranges"])
        self.assertIsNone(stored["control_max_coefficient"])
        self.assertIsNone(stored["gap_step_s"])
        # a number is kept as it is given
        self.assertIs(type(stored["min_step"]), int)
        self.assertIs(type(stored["control_min_samples"]), int)
        # times are floats
        self.assertEqual(stored["reference_window"], [300.0, 900.0])
        self.assertEqual(stored["gap_step_kind"], "keep")

    def test_a_removed_key_cannot_reach_normalise(self):
        # Earlier versions of normalise took a dict and dropped the
        # removed keys with a warning. A PreprocessConfig cannot hold
        # one, and a dict is refused.
        d = _synthetic(seed=15, duration=300.0, fs=10.0)
        params = {"joint": dict(REMOVED_JOINT_KEYS, n_starts=2)}
        with self.assertRaises(ValueError) as cm:
            PreprocessConfig.from_dict(params)
        self.assertIn("'joint.window_length'", str(cm.exception))
        with self.assertRaises(TypeError):
            fp.normalise(_frame(d), params)
        with self.assertRaises(TypeError):
            JointSettings(window_length=150.0)
        # the caller's dictionary is left as it was
        self.assertIn("window_length", params["joint"])
        # without the removed keys the config loads, and the fit runs
        out = fp.normalise(_frame(d), PreprocessConfig.from_dict({"joint": {"n_starts": 2}}))
        self.assertIn("control_ranges", out.fits["sig"]["diagnostics"])
        self.assertIn(("sig", "dff"), out.data.columns)

    def test_with_overrides_replaces_keys_of_the_joint_section(self):
        cfg = PreprocessConfig.from_dict({"joint": {"seed": 5, "min_step": None}})
        before = cfg.to_dict()
        new = cfg.with_overrides({"joint": {"n_starts": 4}})
        self.assertEqual(new.joint.n_starts, 4)
        expected = copy.deepcopy(before)
        expected["joint"]["n_starts"] = 4
        self.assertEqual(new.to_dict(), expected)
        # the config it was called on is not changed
        self.assertEqual(cfg.to_dict(), before)
        self.assertIsNot(new.joint, cfg.joint)
        with self.assertRaisesRegex(ValueError, "'joint.step'"):
            cfg.with_overrides({"joint": {"step": 20}})

    def test_preprocess_ui_parameters(self):
        try:
            from behapy import visuals
        except ImportError as e:  # the UI needs panel and holoviews
            self.skipTest(f"behapy.visuals not importable: {e}")
        # one PreprocessConfig in the package: the class of the widgets
        # has a name of its own
        self.assertIs(visuals.PreprocessConfig, PreprocessConfig)
        panel = visuals.PreprocessConfigPanel
        self.assertFalse(hasattr(panel, "joint_fit_noise_scale"))
        # twenty-one settings, and none of an option that no longer exists
        self.assertEqual(
            sorted(name for name in panel.param if name not in ("name", "bidsroot", "error")),
            sorted(UI_SETTINGS),
        )
        source = Path(visuals.__file__).read_text()
        for name in REMOVED_UI_PARAMETERS:
            self.assertFalse(hasattr(panel, name), name)
            self.assertNotIn(name, source)
        # the selectors take their choices from the registry
        without_control = [m for m in fp.METHODS if not fp.METHODS[m].needs_control]
        self.assertEqual(without_control, ["debleach", "detrend"])
        self.assertEqual(list(panel.param.raw.objects), without_control)
        for name in ("isosbestic", "control", "ratiometric"):
            self.assertEqual(list(panel.param[name].objects), list(fp.METHODS))
        # and the widgets their defaults from the config
        defaults = PreprocessConfig().to_dict()
        ui = panel()
        self.assertEqual(ui.downsample_factor, defaults["downsample_factor"])
        self.assertEqual(ui.joint_control_ranges, defaults["joint"]["control_ranges"])
        for name in ("raw", "isosbestic", "control", "ratiometric"):
            self.assertEqual(getattr(ui, name), defaults["normalisation"][name])
        with tempfile.TemporaryDirectory() as root:
            stored = {
                "default_derivative": "d1",
                "joint": {
                    "control_ranges": [0.02, 0.5],
                    "reference_window": [10.0, 200.0],
                    "gap_step_kind": "keep",
                    "gap_step_s": None,
                    "min_step": 0.03,
                    "n_starts": 8,
                    "seed": 5,
                },
            }
            fn = _write_config(root, stored)
            before = fn.read_bytes()
            with self.assertNoLogs("behapy", level="WARNING"):
                ui = panel()
                ui.bidsroot = root
            # opening a project writes nothing
            self.assertEqual(fn.read_bytes(), before)
            self.assertEqual(ui.config.to_dict(), Dataset(root).load_config().to_dict())
            self.assertEqual(ui.joint_control_ranges, [0.02, 0.5])
            self.assertEqual(ui.joint_control_min_samples, 50)
            self.assertEqual(ui.joint_control_max_coefficient, 3.0)
            ui.joint_control_min_samples = 100
            ui.joint_control_max_coefficient = None
            with open(fn) as f:
                saved = json.load(f)
            # the file loads, and holds what the dashboard holds
            loaded = Dataset(root).load_config()
            self.assertEqual(loaded.to_dict(), saved)
            self.assertEqual(ui.config.to_dict(), saved)
        self.assertEqual(saved["joint"]["control_min_samples"], 100)
        self.assertIsNone(saved["joint"]["control_max_coefficient"])
        self.assertEqual(saved["joint"]["control_ranges"], [0.02, 0.5])
        self.assertNotIn("fit_noise_scale", saved["joint"])
        # exactly the two keys changed, and the keys whose widget was not
        # moved keep the values of the file
        expected = PreprocessConfig.from_dict(stored).to_dict()
        expected["joint"]["control_min_samples"] = 100
        expected["joint"]["control_max_coefficient"] = None
        self.assertEqual(saved, expected)
        self.assertEqual(saved["default_derivative"], "d1")
        for key in (
            "reference_window", "gap_step_kind", "gap_step_s", "min_step",
            "n_starts", "seed",
        ):
            self.assertEqual(saved["joint"][key], stored["joint"][key])
        ui.view()  # the widgets build

    def test_preprocess_ui_keeps_a_config_that_does_not_load(self):
        try:
            from behapy import visuals
        except ImportError as e:  # the UI needs panel and holoviews
            self.skipTest(f"behapy.visuals not importable: {e}")
        defaults = PreprocessConfig().to_dict()
        # before a root is set, moving a setting changes no default and
        # writes nothing
        ui = visuals.PreprocessConfigPanel()
        ui.joint_control_min_samples = 100
        ui.detrend_hp_cutoff = 0.2
        self.assertEqual(ui.config.joint.control_min_samples, 100)
        self.assertEqual(PreprocessConfig().to_dict(), defaults)
        self.assertEqual(visuals.PreprocessConfigPanel().config.to_dict(), defaults)
        with tempfile.TemporaryDirectory() as root:
            # a config of an earlier version: the panel raises and the
            # file keeps its bytes, also when a setting is moved after
            fn = _write_config(
                root, {"downsample": {"factor": 16}, "joint": {"step": 20}}
            )
            before = fn.read_bytes()
            ui = visuals.PreprocessConfigPanel()
            with self.assertRaises(ValueError) as cm:
                ui.bidsroot = root
            self.assertIn("behapy convert", str(cm.exception))
            self.assertIn(str(fn), str(cm.exception))
            self.assertEqual(fn.read_bytes(), before)
            # a second panel for the same root loads again, and raises again
            with self.assertRaises(ValueError):
                other = visuals.PreprocessConfigPanel()
                other.bidsroot = root
            self.assertEqual(fn.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in Path(root).rglob("*")), ["etc", "preprocess.json"])


RECORDING = dict(subject="s1", session="a", task="t", run="1", label="L")
REC = RecordingId(**RECORDING)


def _write_recording(root, d, control_type="isosbestic", config_values=None):
    """A raw recording in a BIDS-like tree, with rejected intervals and a
    preprocess config that does not downsample."""
    root = Path(root)
    stem = (
        "sub-{subject}/ses-{session}/fp/"
        "sub-{subject}_ses-{session}_task-{task}_run-{run}_label-{label}"
    ).format(**RECORDING)
    raw = root / "rawdata" / (stem + ".parquet")
    raw.parent.mkdir(parents=True)
    recording = _frame(d, control_type)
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
    (root / "etc").mkdir()
    with open(root / "etc" / "preprocess.json", "w") as f:
        json.dump(
            {"downsample_factor": 1, "joint": {"n_starts": 2, **(config_values or {})}},
            f,
        )
    Dataset(root).save_rejections(REC, IntervalTree.from_tuples([(100.0, 103.0)]))


class PreprocessTests(unittest.TestCase):
    def test_preprocess_writes_files_that_load(self):
        d = _synthetic(seed=19, duration=600.0, fs=10.0)
        with tempfile.TemporaryDirectory() as root:
            _write_recording(root, d)
            dataset = Dataset(root)
            self.assertIs(dataset.preprocess(REC, "test"), PreprocessStatus.WRITTEN)
            data = dataset.load_preprocessed(REC, "test")
            meta_fn = dataset.preprocessed_path(REC, "test", "json")
            with open(meta_fn) as f:
                meta = json.load(f)
            applied = dataset.load_config().to_dict()["joint"]
        self.assertIsInstance(data, Preprocessed)
        self.assertEqual(list(data.data.columns), JOINT_COLUMNS)
        self.assertTrue(pd.api.types.is_timedelta64_dtype(data.data.index))
        dff = data.data[("sig", "dff")]
        seconds = data.data.index.total_seconds()
        rejected = (seconds >= 100.0) & (seconds <= 103.0)
        self.assertTrue(dff[rejected].isna().all())
        self.assertTrue(dff[~rejected].notna().all())
        record = data.fits["sig"]
        self.assertEqual(record, meta["fits"]["sig"])
        self.assertEqual(list(meta["fits"]["sig"]), RECORD_KEYS)
        self.assertEqual(record["method"], "joint")
        self.assertEqual(record["diagnostics"]["reference"]["rule"], "first")
        self.assertEqual(record["diagnostics"]["steps"]["instrument_steps"], [])
        self.assertEqual(record["settings"]["n_starts"], 2)
        # the settings of the stored record are those of the config
        self.assertEqual(record["settings"], applied)

    def test_recording_settings_replace_the_config(self):
        d = _synthetic(seed=19, duration=600.0, fs=10.0)
        after = d["t"] > 300.0
        d["Fa"] = d["Fa"] * np.where(after, 0.8, 1.0)
        d["Fb"] = d["Fb"] * np.where(after, 0.7, 1.0)
        with tempfile.TemporaryDirectory() as root:
            # a project whose config has other values than the defaults
            _write_recording(
                root,
                d,
                config_values={
                    "reference_window": [20.0, 90.0],
                    "control_max_coefficient": 2.5,
                    "seed": 7,
                },
            )
            dataset = Dataset(root)
            project = dataset.load_config().to_dict()["joint"]
            self.assertEqual(dataset.load_overrides(REC), {})
            dataset.preprocess(REC, "config")
            from_config = dataset.load_preprocessed(REC, "config")
            settings = {
                "joint": {"reference_window": (400.0, 550.0), "gap_step_kind": "keep"}
            }
            dataset.save_overrides(REC, settings)
            # the step of the light, rejected and marked "instrument", which
            # wins over the "keep" of the settings
            dataset.save_rejections(
                REC, IntervalTree([Interval(100.0, 103.0), Interval(299.5, 300.5, "instrument")])
            )
            sidecar = (
                Path(root)
                / "derivatives/preprocess/sub-s1/ses-a"
                / "sub-s1_ses-a_task-t_run-1_label-L_preprocess.json"
            )
            self.assertEqual(dataset.overrides_path(REC), sidecar)
            self.assertTrue(sidecar.exists())
            self.assertTrue(
                sidecar.with_name(
                    "sub-s1_ses-a_task-t_run-1_label-L_rejected-intervals.csv"
                ).exists()
            )
            with open(sidecar) as f:
                self.assertEqual(
                    json.load(f),
                    {"joint": {"reference_window": [400.0, 550.0], "gap_step_kind": "keep"}},
                )
            self.assertEqual(
                dataset.load_overrides(REC),
                {"joint": {"reference_window": [400.0, 550.0], "gap_step_kind": "keep"}},
            )
            dataset.preprocess(REC, "sidecar")
            from_sidecar = dataset.load_preprocessed(REC, "sidecar")
            # the config of the project is left as it is
            self.assertEqual(dataset.load_config().to_dict()["joint"], project)
            # an empty dictionary removes the file
            dataset.save_overrides(REC, {})
            self.assertFalse(sidecar.exists())
            self.assertEqual(dataset.load_overrides(REC), {})
        record = from_config.fits["sig"]
        reference = record["diagnostics"]["reference"]
        self.assertEqual(
            (reference["rule"], reference["start"], reference["end"]),
            ("window", 20.0, 90.0),
        )
        self.assertEqual(record["diagnostics"]["steps"]["instrument_steps"], [])
        self.assertEqual(record["settings"], project)
        record = from_sidecar.fits["sig"]
        reference = record["diagnostics"]["reference"]
        self.assertEqual((reference["start"], reference["end"]), (400.0, 550.0))
        (step,) = record["diagnostics"]["steps"]["instrument_steps"]
        self.assertAlmostEqual(step["time"], 300.0, delta=0.1)
        self.assertTrue(step["marked"])
        self.assertAlmostEqual(step["control_step"], -0.3, delta=0.03)
        # The settings of the recording replace their keys of the
        # section and keep its other keys, those that the project set
        # among them.
        self.assertEqual(
            record["settings"],
            {**project, "reference_window": [400.0, 550.0], "gap_step_kind": "keep"},
        )
        self.assertEqual(record["settings"]["control_max_coefficient"], 2.5)
        self.assertEqual(record["settings"]["seed"], 7)
        self.assertEqual(record["settings"]["n_starts"], 2)

    def test_malformed_recording_settings_raise(self):
        with tempfile.TemporaryDirectory() as root:
            dataset = Dataset(root)
            for settings in (
                {"reference_window": [5.0]},
                {"reference_window": [50.0, 10.0]},
                {"reference_window": "10, 50"},
                {"fixed_steps": [300.0]},
                {"gap_step_kind": "tonic"},
                {"gap_step_kind": None},
            ):
                with self.assertRaises(ValueError, msg=settings):
                    dataset.save_overrides(REC, {"joint": settings})
                # the layout of the settings file of earlier versions,
                # whose two keys were not in a section
                with self.assertRaises(ValueError, msg=settings):
                    dataset.save_overrides(REC, settings)
            # an unknown key raises; earlier versions ignored it with a
            # warning
            for settings, named in (
                ({"joint": {"min_step": 0.1, "step": 20}}, "'joint.step'"),
                ({"fixed_steps": [2.0, 1.0]}, "'fixed_steps'"),
                ({"default_derivative": "d1"}, "'default_derivative'"),
            ):
                with self.assertRaises(ValueError, msg=settings) as cm:
                    dataset.save_overrides(REC, settings)
                self.assertIn(named, str(cm.exception))
            # nothing was written for any of them
            self.assertEqual(list(Path(root).rglob("*")), [])
            self.assertEqual(dataset.load_overrides(REC), {})
            # any other key of the config can be set, a key of the joint
            # fit that the old file could not hold among them
            dataset.save_overrides(
                REC, {"joint": {"gap_step_kind": "keep", "min_step": 0.1}}
            )
            self.assertEqual(
                dataset.load_overrides(REC),
                {"joint": {"gap_step_kind": "keep", "min_step": 0.1}},
            )
            # a file written by hand is checked as well, and named
            fn = dataset.overrides_path(REC)
            for text, named in (
                ('{"joint": {"reference_window": [50.0, 10.0]}}', "'joint.reference_window'"),
                ('{"joint": {"step": 20}}', "'joint.step'"),
                ('{"default_derivative": "d1"}', "'default_derivative'"),
                ('{"joint": ', "JSON"),
            ):
                fn.write_text(text)
                with self.assertRaises(ValueError, msg=text) as cm:
                    dataset.load_overrides(REC)
                self.assertIn(named, str(cm.exception))
                self.assertIn(str(fn), str(cm.exception))

    def test_a_settings_file_of_an_earlier_version_is_not_left_out(self):
        d = _synthetic(seed=19, duration=600.0, fs=10.0)
        with tempfile.TemporaryDirectory() as root:
            _write_recording(root, d)
            dataset = Dataset(root)
            old = dataset.rejections_path(REC).with_name(
                REC.stem + "_joint-settings.json"
            )
            old.write_text('{"fixed_steps": [300.0]}')
            before = sorted(str(p) for p in Path(root).rglob("*"))
            with self.assertRaises(ValueError) as cm:
                dataset.preprocess(REC, "test")
            message = str(cm.exception)
            self.assertIn(str(old), message)
            self.assertIn("behapy convert", message)
            self.assertIn(REC.stem + "_preprocess.json", message)
            # nothing is written
            self.assertEqual(sorted(str(p) for p in Path(root).rglob("*")), before)
            self.assertEqual(dataset.load_overrides(REC), {})


if __name__ == "__main__":
    unittest.main()
