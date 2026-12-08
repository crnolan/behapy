"""find_disconnects as the loss-of-light rule.

The port test (test_port_disconnects.py) compares the function with the
intervals of the reference on stored recordings. The tests here need no
stored file: they state the rule on synthetic recordings with noise, in
which the samples that have lost their light are known, and the
signature of the function: it takes a ``Raw``, or the channels as a
DataFrame with their sampling rate.
"""
import inspect
import unittest

import numpy as np
import pandas as pd
from intervaltree import IntervalTree

from behapy import fp
from behapy.containers import Raw
from behapy.fp import rejection

FS = 1017.2526245117188 / 64  # 15.89 Hz, a recording as the dashboard shows it
CHANNELS = ("sig", "ctl")


def _recording(losses=(), channels=CHANNELS, index="timedelta", start=0.0, fs=FS,
               duration=1200.0):
    """Channels that bleach, with 1% noise, and stretches of lost light.

    Args:
        losses: Tuples ``(names, begin, end, fraction)``: the channels in
            ``names`` (all channels for None) are multiplied by
            ``fraction`` at the samples from ``begin`` to before ``end``,
            in s on the clock of the recording.
        channels: Names of the channels. Channel j is at 60 + 20 j raw
            units at the end of its bleaching.
        index: ``"timedelta"`` for a TimedeltaIndex, ``"seconds"`` for an
            index of seconds as floats.
        start: Time of the first sample in s.
        fs: Sampling rate in Hz.
        duration: Length of the recording in s.

    Returns:
        The recording as a ``Raw``, with every channel typed
        ``"signal"``; the time of each sample in s; and the mask of the
        samples at which a loss was applied.
    """
    rng = np.random.default_rng(0)
    n = int(round(duration * fs))
    t = start + np.arange(n) / fs
    data = {}
    for j, name in enumerate(channels):
        level = (60 + 20 * j) * (1 + 0.3 * np.exp(-(t - start) / 400))
        data[name] = level * (1 + 0.01 * rng.standard_normal(n))
    lost = np.zeros(n, bool)
    for names, begin, end, fraction in losses:
        inside = (t >= begin) & (t < end)
        lost |= inside
        for name in channels if names is None else names:
            data[name][inside] *= fraction
    time = pd.to_timedelta(t, unit="s") if index == "timedelta" else pd.Index(t)
    time.name = "time"
    types = {name: "signal" for name in channels}
    return Raw(pd.DataFrame(data, index=time), fs, types, {}), t, lost


def _pairs(tree):
    """The intervals of a tree as sorted (begin, end) pairs."""
    return sorted((interval.begin, interval.end) for interval in tree)


class SignatureTests(unittest.TestCase):
    def test_arguments(self):
        parameters = inspect.signature(fp.find_disconnects).parameters
        self.assertEqual(list(parameters), ["signal", "pad", "fs"])
        self.assertEqual(parameters["pad"].default, 2.0)
        # the sampling rate of a frame, by keyword
        self.assertIs(parameters["fs"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIsNone(parameters["fs"].default)

    def test_a_raw_or_a_frame_with_its_sampling_rate(self):
        losses = [(("ctl",), 400.0, 410.0, 0.2), (None, 600.0, 660.0, 0.01)]
        for index in ("timedelta", "seconds"):
            with self.subTest(index=index):
                rec, _, _ = _recording(losses, index=index)
                found = fp.find_disconnects(rec)
                self.assertEqual(len(found), 2)
                self.assertEqual(fp.find_disconnects(rec.data, fs=rec.fs), found)
                # a frame comes with its sampling rate
                with self.assertRaisesRegex(TypeError, "find_disconnects needs the sampling rate"):
                    fp.find_disconnects(rec.data)
                # attrs are not read, whatever they hold, and not changed
                frame = rec.data.copy()
                frame.attrs = {"fs": 4 * rec.fs}
                with self.assertRaisesRegex(TypeError, "attrs is not read"):
                    fp.find_disconnects(frame)
                self.assertEqual(fp.find_disconnects(frame, fs=rec.fs), found)
                self.assertEqual(frame.attrs, {"fs": 4 * rec.fs})
                rec.data.attrs = {"fs": 4 * rec.fs}
                self.assertEqual(fp.find_disconnects(rec), found)
                # a Raw has its own
                with self.assertRaisesRegex(TypeError, "fs is given together with a Raw"):
                    fp.find_disconnects(rec, fs=rec.fs)
        for other in (rec.data.to_numpy(), rec.data["sig"], None):
            with self.assertRaisesRegex(TypeError, "takes a behapy.containers.Raw or a DataFrame"):
                fp.find_disconnects(other, fs=FS)

    def test_arguments_of_the_old_rule_raise(self):
        rec, _, _ = _recording()
        for name in ("zero_nstd_thresh", "mean_window", "std_window", "nstd_thresh"):
            with self.subTest(argument=name), self.assertRaises(TypeError):
                fp.find_disconnects(rec, **{name: 3})

    def test_find_discontinuities_is_gone(self):
        self.assertFalse(hasattr(fp, "find_discontinuities"))
        self.assertFalse(hasattr(rejection, "find_discontinuities"))
        self.assertNotIn("find_discontinuities", fp.__all__)
        self.assertIn("find_disconnects", fp.__all__)
        self.assertIs(fp.find_disconnects, rejection.find_disconnects)
        # the module needs numpy only for the rule
        self.assertFalse(hasattr(rejection, "bn"))
        self.assertNotIn("bottleneck", inspect.getsource(rejection))

    def test_thresholds_are_module_constants(self):
        constants = dict(
            DARK_FRAC=0.25, JOINT_FRAC=0.20, EXIT_FRAC=0.50, UNLIT_FRAC=0.05,
            BIN_S=10.0, LEVEL_HALF_S=30.0, MERGE_S=2.0, NO_LIGHT_SNR=4.0,
        )
        for name, value in constants.items():
            with self.subTest(constant=name):
                self.assertEqual(getattr(rejection, name), value)

    def test_pad_that_is_no_length_raises(self):
        rec, _, _ = _recording()
        for pad in (-1.0, -1e-9, float("nan"), float("inf")):
            with self.subTest(pad=pad), self.assertRaises(ValueError):
                fp.find_disconnects(rec, pad=pad)


class LossOfLightTests(unittest.TestCase):
    def assert_intervals(self, tree, expected):
        self.assertIsInstance(tree, IntervalTree)
        got = _pairs(tree)
        self.assertEqual(len(got), len(expected), f"{got} against {expected}")
        for (b0, e0), (b1, e1) in zip(got, expected):
            self.assertAlmostEqual(b0, b1, delta=1e-6)
            self.assertAlmostEqual(e0, e1, delta=1e-6)

    def test_nothing_lost_gives_no_interval(self):
        for index in ("timedelta", "seconds"):
            with self.subTest(index=index):
                rec, _, _ = _recording(index=index)
                tree = fp.find_disconnects(rec)
                self.assertIsInstance(tree, IntervalTree)
                self.assertEqual(len(tree), 0)

    def test_one_channel_alone(self):
        # each channel in turn at 20% of its level for 10 s, the other lit
        for name in CHANNELS:
            with self.subTest(channel=name):
                rec, t, lost = _recording([((name,), 400.0, 410.0, 0.2)])
                first, last = t[lost][0], t[lost][-1]
                self.assert_intervals(
                    fp.find_disconnects(rec), [(first - 2.0, last + 2.0)]
                )
                self.assert_intervals(
                    fp.find_disconnects(rec, pad=0.0), [(first, last)]
                )
                self.assert_intervals(
                    fp.find_disconnects(rec, pad=0.75), [(first - 0.75, last + 0.75)]
                )

    def test_the_default_padding_is_two_seconds(self):
        rec, _, _ = _recording([(("ctl",), 400.0, 410.0, 0.2), (None, 700.0, 760.0, 0.01)])
        self.assertEqual(fp.find_disconnects(rec), fp.find_disconnects(rec, pad=2.0))
        self.assertEqual(len(fp.find_disconnects(rec)), 2)

    def test_a_short_loss(self):
        rec, t, lost = _recording([(("sig",), 300.0, 300.5, 0.05)])
        self.assertEqual(lost.sum(), 8)
        self.assert_intervals(
            fp.find_disconnects(rec), [(t[lost][0] - 2.0, t[lost][-1] + 2.0)]
        )

    def test_the_threshold_of_one_channel(self):
        # a quarter of the local level: 27% is not dark, 23% is
        rec, _, _ = _recording([(("ctl",), 400.0, 410.0, 0.27)])
        self.assertEqual(len(fp.find_disconnects(rec)), 0)
        rec, t, lost = _recording([(("ctl",), 400.0, 410.0, 0.23)])
        self.assert_intervals(
            fp.find_disconnects(rec, pad=0.0), [(t[lost][0], t[lost][-1])]
        )

    def test_a_partial_loss_is_not_rejected(self):
        # every channel at 40% of its level: between a quarter and a half
        rec, _, _ = _recording([(None, 500.0, 530.0, 0.4)])
        self.assertEqual(len(fp.find_disconnects(rec)), 0)

    def test_the_whole_fibre(self):
        # at 1% of the level, and at 18%, where light is left (as with the
        # autofluorescence of the patch cord)
        for fraction in (0.01, 0.18):
            with self.subTest(fraction=fraction):
                rec, t, lost = _recording([(None, 600.0, 660.0, fraction)])
                self.assert_intervals(
                    fp.find_disconnects(rec), [(t[lost][0] - 2.0, t[lost][-1] + 2.0)]
                )

    def test_a_long_loss_does_not_become_the_local_level(self):
        # 300 s is ten times the 30 s of the local level. The whole fibre
        # at 18% is found against the 90th percentiles first, and a
        # channel at 3% is unlit, so neither enters the local level.
        cases = {
            "whole fibre at 18%": (None, 0.18),
            "control at 3%": (("ctl",), 0.03),
        }
        for case, (names, fraction) in cases.items():
            with self.subTest(case=case):
                rec, t, lost = _recording([(names, 400.0, 700.0, fraction)])
                self.assert_intervals(
                    fp.find_disconnects(rec, pad=0.0), [(t[lost][0], t[lost][-1])]
                )

    def test_a_channel_that_is_unlit_at_the_start(self):
        # its LED is off for the first 300 s while the signal is lit
        rec, t, lost = _recording([(("ctl",), 0.0, 300.0, 0.02)])
        self.assert_intervals(fp.find_disconnects(rec), [(t[0], t[lost][-1] + 2.0)])

    def test_an_unlit_run_lasts_while_the_channel_is_below_a_tenth(self):
        # the control is at 3% of its level for 300 s and then at 7% for
        # 300 s. Below 5% of its 90th percentile it is unlit, and the run
        # lasts while it is below 10%: so the stretch at 7% is part of
        # it, although the local level would follow a stretch that long.
        rec, t, lost = _recording(
            [(("ctl",), 300.0, 600.0, 0.03), (("ctl",), 600.0, 900.0, 0.07)]
        )
        self.assert_intervals(
            fp.find_disconnects(rec, pad=0.0), [(t[lost][0], t[lost][-1])]
        )

    def test_every_channel_is_read(self):
        # a third channel, which no fit may use, is dark alone (at 2% of
        # its level, so it is unlit, however long that lasts)
        channels = ("sig", "other", "ctl")
        rec, t, lost = _recording([(("other",), 700.0, 800.0, 0.02)], channels=channels)
        self.assert_intervals(
            fp.find_disconnects(rec), [(t[lost][0] - 2.0, t[lost][-1] + 2.0)]
        )
        self.assertEqual(len(fp.find_disconnects(rec.data[["sig", "ctl"]], fs=rec.fs)), 0)
        # one channel is a recording too
        self.assert_intervals(
            fp.find_disconnects(rec.data[["other"]], fs=rec.fs),
            [(t[lost][0] - 2.0, t[lost][-1] + 2.0)],
        )

    def test_no_usable_light_is_one_interval(self):
        # the level of the signal is 3 times its noise: below the 4 that
        # count as light. The control is lit.
        rec, t, _ = _recording()
        rng = np.random.default_rng(1)
        rec.data["sig"] = 3.0 + rng.standard_normal(len(rec.data))
        for pad in (0.0, 2.0):
            with self.subTest(pad=pad):
                self.assert_intervals(fp.find_disconnects(rec, pad=pad), [(t[0], t[-1])])
        # at 6 times its noise it is light, and nothing is dark
        rec.data["sig"] = 6.0 + rng.standard_normal(len(rec.data))
        self.assertEqual(len(fp.find_disconnects(rec)), 0)

    def test_a_recording_dark_for_most_of_its_length_has_usable_light(self):
        # the whole fibre at 1% for 700 s of 1200 s, at the start or at
        # the end: the level of the test for usable light is that of the
        # samples that are not dark, so the lit 500 s are light and only
        # the dark stretch is rejected. Over all samples the level would
        # be that of the dark stretch, and the recording one interval.
        for begin, end in ((0.0, 700.0), (500.0, 1200.0)):
            with self.subTest(dark=(begin, end)):
                rec, t, lost = _recording([(None, begin, end, 0.01)])
                self.assertGreater(lost.mean(), 0.5)
                self.assert_intervals(
                    fp.find_disconnects(rec, pad=0.0), [(t[lost][0], t[lost][-1])]
                )
                self.assert_intervals(
                    fp.find_disconnects(rec),
                    [(max(t[0], t[lost][0] - 2.0), min(t[-1], t[lost][-1] + 2.0))],
                )

    def test_intervals_closer_than_two_seconds_are_merged(self):
        # two dropouts of 0.3 s, 1.2 s apart: one interval without padding
        rec, t, lost = _recording([(None, 500.0, 500.3, 0.01), (None, 501.5, 501.8, 0.01)])
        self.assert_intervals(
            fp.find_disconnects(rec, pad=0.0), [(t[lost][0], t[lost][-1])]
        )
        # 5 s apart: two intervals, until the padding brings them within 2 s
        rec, t, lost = _recording([(None, 500.0, 500.3, 0.01), (None, 505.3, 505.6, 0.01)])
        a, b = t[lost & (t < 503)], t[lost & (t > 503)]
        self.assert_intervals(
            fp.find_disconnects(rec, pad=0.0), [(a[0], a[-1]), (b[0], b[-1])]
        )
        self.assert_intervals(
            fp.find_disconnects(rec, pad=1.0),
            [(a[0] - 1.0, a[-1] + 1.0), (b[0] - 1.0, b[-1] + 1.0)],
        )
        self.assert_intervals(fp.find_disconnects(rec), [(a[0] - 2.0, b[-1] + 2.0)])

    def test_intervals_do_not_overlap(self):
        losses = [
            (None, 0.0, 30.0, 0.01),
            (("sig",), 33.0, 33.5, 0.05),
            (("ctl",), 400.0, 410.0, 0.2),
            (None, 413.0, 420.0, 0.01),
            (None, 900.0, 960.0, 0.15),
            (("ctl",), 1195.0, 1200.0, 0.1),
        ]
        rec, t, _ = _recording(losses)
        for pad in (0.0, 0.5, 2.0, 5.0):
            with self.subTest(pad=pad):
                got = _pairs(fp.find_disconnects(rec, pad=pad))
                self.assertGreater(len(got), 1)
                for begin, end in got:
                    self.assertIs(type(begin), float)
                    self.assertIs(type(end), float)
                    self.assertLess(begin, end)
                    # a TimedeltaIndex keeps times to the nanosecond
                    self.assertGreaterEqual(begin, t[0] - 1e-6)
                    self.assertLessEqual(end, t[-1] + 1e-6)
                for (_, end), (begin, _) in zip(got[:-1], got[1:]):
                    self.assertGreaterEqual(begin - end, rejection.MERGE_S)

    def test_one_dark_sample_without_padding(self):
        # an IntervalTree has no interval of length zero: the interval
        # ends half a sample later, and holds that sample only
        for i in (4000, 4001, 9999, 12345):
            with self.subTest(sample=i):
                rec, t, _ = _recording()
                rec.data.iloc[i, 0] *= 0.1
                tree = fp.find_disconnects(rec, pad=0.0)
                self.assert_intervals(tree, [(t[i], t[i] + 0.5 / FS)])
                # the half sample is that of fs, whatever attrs hold
                frame = rec.data.copy()
                frame.attrs = {"fs": 4 * FS}
                self.assert_intervals(
                    fp.find_disconnects(frame, pad=0.0, fs=FS), [(t[i], t[i] + 0.5 / FS)]
                )
                rejected = fp.reject(rec, tree, trim=False).data
                self.assertEqual(
                    np.flatnonzero(rejected.isna().all(axis=1).to_numpy()).tolist(), [i]
                )
                self.assert_intervals(
                    fp.find_disconnects(rec), [(t[i] - 2.0, t[i] + 2.0)]
                )

    def test_times_are_on_the_clock_of_the_recording_and_inside_it(self):
        # the recording starts at 100 s; light is lost in its first 30 s
        # and in its last 20 s, and the padding does not reach outside
        for index in ("timedelta", "seconds"):
            with self.subTest(index=index):
                rec, t, lost = _recording(
                    [(None, 100.0, 130.0, 0.01), (None, 700.0, 760.0, 0.01),
                     (None, 1280.0, 1300.0, 0.01)],
                    index=index, start=100.0,
                )
                self.assertEqual(t[0], 100.0)
                middle = t[lost & (t > 500) & (t < 1000)]
                self.assert_intervals(
                    fp.find_disconnects(rec),
                    [
                        (t[0], t[lost & (t < 500)][-1] + 2.0),
                        (middle[0] - 2.0, middle[-1] + 2.0),
                        (t[lost & (t > 1000)][0] - 2.0, t[-1]),
                    ],
                )

    def test_both_kinds_of_index_and_another_sampling_rate(self):
        for fs in (FS, 4 * FS):
            with self.subTest(fs=fs):
                found = {}
                for index in ("timedelta", "seconds"):
                    rec, t, lost = _recording(
                        [(("ctl",), 400.0, 410.0, 0.2), (None, 600.0, 660.0, 0.01)],
                        index=index, fs=fs,
                    )
                    found[index] = fp.find_disconnects(rec)
                    control, fibre = t[lost & (t < 500)], t[lost & (t > 500)]
                    self.assert_intervals(
                        found[index],
                        [(control[0] - 2.0, control[-1] + 2.0),
                         (fibre[0] - 2.0, fibre[-1] + 2.0)],
                    )
                self.assert_intervals(found["timedelta"], _pairs(found["seconds"]))

    def test_reject_removes_the_samples_of_the_intervals(self):
        # what the dashboard saves, preprocess rejects
        rec, t, lost = _recording([(("ctl",), 400.0, 410.0, 0.2), (None, 600.0, 660.0, 0.01)])
        tree = fp.find_disconnects(rec)
        inside = np.zeros(len(t), bool)
        for begin, end in _pairs(tree):
            inside |= (t >= begin - 1e-6) & (t <= end + 1e-6)
        rejected = fp.reject(rec, tree, trim=False).data
        np.testing.assert_array_equal(rejected.isna().all(axis=1).to_numpy(), inside)
        np.testing.assert_array_equal(rejected.isna().any(axis=1).to_numpy(), inside)
        self.assertTrue(inside[lost].all())
        # 2 s of padding on both sides of each of the two losses
        self.assertEqual(inside.sum() - lost.sum(), 2 * 2 * int(2.0 * FS))


class LocalLevelTests(unittest.TestCase):
    """The level of a channel around each sample, at 1 Hz: bins of 10
    samples, and a median over three bins to either side."""

    def test_a_bin_needs_half_its_samples(self):
        x = np.ones(200)
        x[:10] = 9.0
        for kept, level in ((4, 1.0), (5, 5.0)):
            with self.subTest(kept=kept):
                # of the first bin only some samples count, of the second
                # all, of the others none
                keep = np.zeros(200, bool)
                keep[:kept] = True
                keep[10:20] = True
                got = rejection._local_level(x, 1.0, keep)
                self.assertEqual(got.shape, (200,))
                # with 4 of 10 the first bin has no median of its own
                np.testing.assert_array_equal(got[:40], level)
                # beyond three bins from the first only the second counts,
                # and bins without a level take that of the nearest
                np.testing.assert_array_equal(got[40:50], 1.0)
                np.testing.assert_array_equal(got[50:], 1.0)

    def test_a_bin_without_a_level_takes_the_nearest_and_the_later_on_a_tie(self):
        # nine bins; only the first (at 1) and the last (at 5) hold kept
        # samples, so the bins within three of them have their level and
        # the fifth has none: it is as far from the fourth as from the
        # sixth
        x = np.r_[np.full(10, 1.0), np.full(70, 3.0), np.full(10, 5.0)]
        keep = np.r_[np.ones(10, bool), np.zeros(70, bool), np.ones(10, bool)]
        got = rejection._local_level(x, 1.0, keep)
        np.testing.assert_array_equal(got[:40], 1.0)
        np.testing.assert_array_equal(got[40:50], 5.0)
        np.testing.assert_array_equal(got[50:], 5.0)

    def test_no_kept_sample_gives_no_level(self):
        got = rejection._local_level(np.ones(95), 1.0, np.zeros(95, bool))
        self.assertEqual(got.shape, (95,))
        self.assertTrue(np.isnan(got).all())


if __name__ == "__main__":
    unittest.main()
