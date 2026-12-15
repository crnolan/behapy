"""fp.downsample: the ends of a recording are extended by a line, not by
zeros, and it takes a ``Raw`` or a frame of channels.

Away from its ends the output is that of scipy.signal.decimate with its
FIR filter, to the last bit. Within 10 output samples of an end,
decimate takes in the zeros beyond the recording; downsample extends the
recording by the line through its first and last sample.
"""
import unittest

import numpy as np
import pandas as pd
import scipy.signal as sig

from behapy import fp
from behapy.containers import Raw
from behapy.fp.io import downsample_factor

FS = 1017.2526245117188  # Hz, a recording as it is stored
EDGE = 10  # output samples within half a filter length of an end
FACTORS = (16, 64)
TYPES = {"sig": "signal", "ctl": "isosbestic"}
REFERENCES = {"sig": "ctl", "ctl": None}


def _lengths(factor):
    """Lengths that are and are not multiples of the factor."""
    return (factor * 600, factor * 600 + 1, factor * 600 + factor - 1, factor * 421 + 7)


def _frame(values, index="timedelta", start=0.0):
    """The channels of a recording sampled at ``FS``, as a frame.

    Args:
        values: Samples by channels.
        index: ``"timedelta"`` for a TimedeltaIndex, ``"seconds"`` for an
            index of seconds as floats.
        start: Time of the first sample in s.
    """
    t = start + np.arange(len(values)) / FS
    time = pd.to_timedelta(t, unit="s") if index == "timedelta" else pd.Index(t)
    time.name = "time"
    return pd.DataFrame(values, index=time, columns=["sig", "ctl"])


def _raw(values, fs=FS, **kwargs):
    """The same recording as a ``Raw``."""
    return Raw(_frame(values, **kwargs), fs, TYPES, REFERENCES, id="a recording")


def _random(n, dtype=np.float64, seed=0):
    """Two channels that wander around 100 and 60 raw units, with noise."""
    rng = np.random.default_rng(seed)
    walk = 0.02 * rng.standard_normal((n, 2)).cumsum(axis=0)
    return ((np.array([100.0, 60.0]) + walk) * (1 + 0.01 * rng.standard_normal((n, 2)))).astype(dtype)


def _decimate(values, factor):
    """What downsample computed before: zeros beyond the ends."""
    return sig.decimate(values, factor, ftype="fir", zero_phase=True, axis=0)


class DownsampleTests(unittest.TestCase):
    def cases(self):
        for factor in FACTORS:
            for n in _lengths(factor):
                yield factor, n

    def test_length_index_and_columns_of_a_frame(self):
        for factor, n in self.cases():
            for index in ("timedelta", "seconds"):
                with self.subTest(factor=factor, n=n, index=index):
                    frame = _frame(_random(n), index=index, start=12.5)
                    out = fp.downsample(frame, factor)
                    before = _decimate(frame.to_numpy(), factor)
                    self.assertIsInstance(out, pd.DataFrame)
                    self.assertEqual(out.shape, before.shape)
                    self.assertEqual(len(out), -(-n // factor))
                    self.assertTrue(out.index.equals(frame.index[::factor]))
                    self.assertEqual(out.index.name, "time")
                    self.assertEqual(list(out.columns), ["sig", "ctl"])
                    # nothing is kept in attrs
                    self.assertEqual(out.attrs, {})
                    self.assertEqual(frame.attrs, {})

    def test_a_raw_gives_a_raw_with_the_new_sampling_rate(self):
        for factor, n in self.cases():
            for index in ("timedelta", "seconds"):
                with self.subTest(factor=factor, n=n, index=index):
                    raw = _raw(_random(n), index=index, start=12.5)
                    out = fp.downsample(raw, factor)
                    self.assertIsInstance(out, Raw)
                    self.assertEqual(out.fs, FS / factor)
                    # the other fields are those of the recording
                    self.assertEqual(out.types, TYPES)
                    self.assertEqual(out.references, REFERENCES)
                    self.assertEqual(out.id, "a recording")
                    # the samples are those of the frame
                    pd.testing.assert_frame_equal(out.data, fp.downsample(raw.data, factor))
                    # the recording that was passed is as it was
                    self.assertEqual(raw.fs, FS)
                    self.assertEqual(len(raw.data), n)

    def test_away_from_the_ends_it_is_decimate_to_the_last_bit(self):
        for factor, n in self.cases():
            with self.subTest(factor=factor, n=n):
                values = _random(n)
                out = fp.downsample(_frame(values), factor).to_numpy()
                before = _decimate(values, factor)
                np.testing.assert_array_equal(out[EDGE:-EDGE], before[EDGE:-EDGE])
                # and the ends are not: the first sample of decimate is at
                # about half the level, that of downsample at the level
                level = values[: 5 * factor].mean(axis=0)
                self.assertTrue((before[0] / level < 0.6).all())
                np.testing.assert_allclose(out[0] / level, 1.0, atol=0.03)
                np.testing.assert_allclose(out[1] / level, 1.0, atol=0.03)
                self.assertTrue((np.abs(before[1] / level - 1.0) > 0.05).all())
                end = values[-5 * factor:].mean(axis=0)
                np.testing.assert_allclose(out[-EDGE:] / end, 1.0, atol=0.03)
                self.assertGreater(np.abs(before[-EDGE:] / end - 1.0).max(), 0.05)

    def test_a_constant_stays_that_constant(self):
        for factor, n in self.cases():
            with self.subTest(factor=factor, n=n):
                level = np.array([100.0, 0.375])
                out = fp.downsample(_frame(np.tile(level, (n, 1))), factor).to_numpy()
                np.testing.assert_allclose(out / level, 1.0, rtol=0, atol=1e-12)

    def test_a_line_stays_that_line(self):
        for factor, n in self.cases():
            with self.subTest(factor=factor, n=n):
                i = np.arange(n)
                line = np.column_stack([50.0 + 0.01 * i, 2000.0 - 0.003 * i])
                out = fp.downsample(_frame(line), factor).to_numpy()
                # output sample k lies at input sample k * factor
                np.testing.assert_allclose(out / line[::factor], 1.0, rtol=0, atol=1e-12)

    def test_a_factor_of_one_returns_the_recording(self):
        frame = _frame(_random(1000))
        raw = _raw(_random(1000))
        self.assertIs(fp.downsample(frame, 1), frame)
        self.assertIs(fp.downsample(raw, 1), raw)
        # at or below max_fs nothing is to be done either
        slow = _raw(_random(1000), fs=15.9)
        self.assertIs(fp.downsample(slow), slow)
        self.assertEqual(slow.fs, 15.9)
        self.assertIs(fp.downsample(frame, fs=15.9), frame)

    def test_without_a_factor_it_follows_max_fs(self):
        raw = _raw(_random(51 * 300 + 5))
        self.assertEqual(downsample_factor(FS), 51)
        out = fp.downsample(raw)
        pd.testing.assert_frame_equal(out.data, fp.downsample(raw, 51).data)
        self.assertEqual(out.fs, FS / 51)
        pd.testing.assert_frame_equal(
            fp.downsample(raw, max_fs=100.0).data, fp.downsample(raw, 11).data
        )
        # a frame comes with its sampling rate
        pd.testing.assert_frame_equal(fp.downsample(raw.data, fs=FS), out.data)
        pd.testing.assert_frame_equal(
            fp.downsample(raw.data, max_fs=100.0, fs=FS), fp.downsample(raw.data, 11)
        )

    def test_the_sampling_rate_of_a_frame_is_an_argument_and_attrs_are_not_read(self):
        frame = _frame(_random(51 * 300 + 5))
        # without a factor, a frame needs fs
        with self.assertRaisesRegex(TypeError, "downsample needs the sampling rate.*fs="):
            fp.downsample(frame)
        # whatever attrs say: they are not read, and not written
        frame.attrs["fs"] = 40.0
        with self.assertRaisesRegex(TypeError, "attrs is not read"):
            fp.downsample(frame)
        pd.testing.assert_frame_equal(
            fp.downsample(frame, fs=FS), fp.downsample(_frame(_random(51 * 300 + 5)), 51)
        )
        self.assertEqual(fp.downsample(frame, 16).attrs, {})
        self.assertEqual(frame.attrs, {"fs": 40.0})
        # a Raw has its own rate
        with self.assertRaisesRegex(TypeError, "fs is given together with a Raw"):
            fp.downsample(_raw(_random(1000)), 16, fs=FS)
        with self.assertRaisesRegex(TypeError, "fs is given together with a Raw"):
            fp.downsample(_raw(_random(1000)), fs=FS)
        # and anything else is refused
        for other in (_random(1000), frame["sig"], None):
            with self.assertRaisesRegex(TypeError, "takes a behapy.containers.Raw or a DataFrame"):
                fp.downsample(other, 16)

    def test_the_dtype_is_that_of_decimate(self):
        # float32 stays float32, integers become float64; away from the
        # ends the samples are those of decimate for each
        for dtype, expected in ((np.float32, np.float32), (np.int16, np.float64)):
            with self.subTest(dtype=np.dtype(dtype).name):
                values = _random(16 * 600 + 3, dtype=dtype)
                out = fp.downsample(_frame(values), 16).to_numpy()
                before = _decimate(values, 16)
                self.assertEqual(out.dtype, expected)
                self.assertEqual(before.dtype, expected)
                np.testing.assert_array_equal(out[EDGE:-EDGE], before[EDGE:-EDGE])
                level = values[:80].mean(axis=0)
                np.testing.assert_allclose(out[0] / level, 1.0, atol=0.03)


if __name__ == "__main__":
    unittest.main()
