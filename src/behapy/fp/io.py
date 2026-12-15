"""Downsampling and epoching of fibre photometry recordings.

Recordings are loaded, preprocessed and stored through
``behapy.dataset.Dataset``.
"""
from dataclasses import replace
from typing import Tuple, Iterable
import logging
import numpy as np
import scipy.signal as sig
from collections import namedtuple
import pandas as pd

from ..containers import Raw


logger = logging.getLogger(__name__)
Event = namedtuple("Event", ["name", "fields", "codes", "onset", "offset"])


def index_seconds(index: pd.Index) -> np.ndarray:
    """The times of an index in seconds, as float64.

    This is the one conversion from an index to seconds in the package.

    Args:
        index: A TimedeltaIndex, in any unit, or an index of seconds.
    """
    if isinstance(index, pd.TimedeltaIndex):
        # The integer times divided by the ticks of a second, as
        # total_seconds() does before pandas 3.1; from 3.1 it moves some
        # results by one bit, and the stored numbers would change with
        # the version of pandas. NaT gives NaN.
        return np.asarray(index.to_numpy() / np.timedelta64(1, "s"), dtype=np.float64)
    return index.to_numpy(dtype=np.float64)


def channels_and_fs(signal, fs, function: str, need_fs: bool = True):
    """The frame and the sampling rate of what a signal function was given.

    Args:
        signal: A ``Raw``, or a frame of channels.
        fs: The argument ``fs`` of the function: the sampling rate of a
            frame in Hz; None with a ``Raw``, which has its own.
        function: The name of the function, for the messages.
        need_fs: Whether a frame must come with ``fs``.

    Returns:
        ``(frame, fs)``; ``fs`` is None for a frame that came without it
        where ``need_fs`` is false.

    Raises:
        TypeError: If ``signal`` is neither; if ``fs`` is given with a
            ``Raw``; or if it is missing for a frame that needs it.
    """
    if isinstance(signal, Raw):
        if fs is not None:
            raise TypeError(
                f"{function}: fs is given together with a Raw, which holds its "
                "own sampling rate (raw.fs)."
            )
        return signal.data, signal.fs
    if not isinstance(signal, pd.DataFrame):
        raise TypeError(
            f"{function} takes a behapy.containers.Raw or a DataFrame of "
            f"channels, not {type(signal).__name__}."
        )
    if fs is None and need_fs:
        raise TypeError(
            f"{function} needs the sampling rate of a DataFrame: give fs=<Hz>, "
            "or give a behapy.containers.Raw. DataFrame.attrs is not read."
        )
    return signal, None if fs is None else float(fs)


def downsample_factor(fs, max_fs=20.0):
    return int(np.ceil(fs / max_fs))


def downsample(signal, factor=None, max_fs=20.0, *, fs=None):
    """Low-pass filter a recording and keep every ``factor``-th sample.

    The filter is the one that ``scipy.signal.decimate`` designs for
    ``ftype="fir"``: a Hamming-window FIR filter of ``20 * factor + 1``
    taps with its cutoff at the new Nyquist frequency, applied without a
    phase shift. Beyond its two ends each channel is extended by the
    line through its first and last sample, so a constant channel and a
    linear one come out unchanged. (``decimate`` extends by zeros, which
    pulls the first and last 10 output samples towards zero; every other
    sample is that of ``decimate``.)

    Args:
        signal: A ``behapy.containers.Raw``, or the channels of a
            recording as the columns of a frame.
        factor: Whole number of input samples per output sample. None
            for the smallest factor that brings the sampling rate to
            ``max_fs`` or below.
        max_fs: Highest sampling rate of the output in Hz; read only when
            ``factor`` is None.
        fs: The sampling rate of a frame in Hz. It is needed only for a
            frame without ``factor``, and must not be given with a
            ``Raw``.

    Returns:
        For a ``Raw``, a ``Raw`` with every ``factor``-th row, starting
        with the first, its sampling rate divided by ``factor`` and its
        other fields unchanged. For a frame, a frame with those rows and
        the same columns; its sampling rate is that of the input divided
        by ``factor``. With a factor of 1, ``signal`` itself.

    Raises:
        TypeError: If ``signal`` is neither a ``Raw`` nor a frame, if
            ``fs`` is given with a ``Raw``, or if a frame comes without
            ``factor`` and without ``fs``.
    """
    frame, fs = channels_and_fs(signal, fs, "downsample", need_fs=factor is None)
    if factor is None:
        factor = downsample_factor(fs, max_fs=max_fs)
    if factor == 1:
        return signal
    data = frame.to_numpy()
    # the filter has the dtype of the data, as in decimate (float64 for
    # integers and float16), so that the output keeps that dtype
    dtype = data.dtype
    if not np.issubdtype(dtype, np.inexact) or dtype.type == np.float16:
        dtype = np.float64
    taps = sig.firwin(20 * factor + 1, 1.0 / factor, window="hamming").astype(dtype)
    ds = sig.resample_poly(data, 1, factor, axis=0, window=taps, padtype="line")
    df = pd.DataFrame(ds, index=frame.index[::factor], columns=frame.columns)
    if isinstance(signal, Raw):
        return replace(signal, data=df, fs=signal.fs / factor)
    return df


def map_events(events: Iterable[Event]):
    """Create a dict mapping event codes to the respective events."""
    return {key: event for event in events.values() for key in event.fields}


def epoch_events(
    data: Iterable[float],
    events: Iterable[float],
    window: Tuple[float, float],
    baseline_window: Tuple[float, float],
    fs: float,
    tstart: float = 0.0,
    method: str = "z",
) -> Tuple[np.ndarray, np.ndarray]:
    """Epoch data at supplied event times and optionally baseline.

    Args:
        data: An array of samples.
        events: An array containing event times in seconds (must be sorted).
        window: Start and end time of epoch in seconds, e.g. (-1.0, 1.0).
        baseline_window: Start and end time of baseline period for each
            epoch in seconds, if required, e.g. (-2.0, -1.0).
        fs: Sampling frequency of data,
        tstart: Time in seconds of the first sample of data,
        method: Baselining method, either z-scored ('z', default),
            baseline mean subtracted ('base') or unbaselined signal ('nobase').

    Returns:
        Array of (baselined) epoch values with a correponding timestamp array.
    """
    n = data.shape[0]
    ts = np.arange(n) / fs + tstart
    ixs = np.searchsorted(ts, events)
    window_ix = np.ceil(np.array(window) * fs).astype(int)
    window_len = int(window_ix[1] - window_ix[0])
    baseline_ix = np.array([0, 0], dtype=int)
    baseline_len = 0
    if method in ("z", "base"):
        baseline_ix = np.ceil(np.array(baseline_window) * fs).astype(int)
        baseline_len = int(baseline_ix[1] - baseline_ix[0])

    def padded_slice(center_ix, rel_ix, length):
        start = int(center_ix + rel_ix[0])
        stop = int(center_ix + rel_ix[1])
        out = np.full(length, np.nan, dtype=float)
        src_start = max(start, 0)
        src_stop = min(stop, n)
        if src_stop > src_start:
            dst_start = src_start - start
            dst_stop = dst_start + (src_stop - src_start)
            out[dst_start:dst_stop] = data[src_start:src_stop]
        return out

    if method == "z":
        def z(d, b):
            mu = np.nanmean(b)
            sigma = np.nanstd(b)
            return (d - mu) / sigma if sigma > 0 else np.full_like(d, np.nan)

        epochs = np.array([
            z(
                padded_slice(ix, window_ix, window_len),
                padded_slice(ix, baseline_ix, baseline_len),
            )
            for ix in ixs
        ])
    elif method == "base":
        def base(d, b):
            return d - np.nanmean(b)

        epochs = np.array([
            base(
                padded_slice(ix, window_ix, window_len),
                padded_slice(ix, baseline_ix, baseline_len),
            )
            for ix in ixs
        ])
    elif method == "nobase":
        epochs = np.array([padded_slice(ix, window_ix, window_len) for ix in ixs])
    else:
        raise ValueError("Invalid epoching method {}".format(method))

    return epochs, np.arange(*window_ix) / fs
