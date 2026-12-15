"""Rejected intervals: detection of lost light and masking.

``find_disconnects`` marks the stretches of a recording in which the
fibre, or one of its channels, has lost its light. ``intervals_to_mask``
and ``reject`` apply rejected intervals to a recording, and
``start_interval`` gives the interval of its first seconds, which
``reject`` can reject with them.

A rejected interval may carry the kind of the step that the joint fit
gives it, as the ``data`` of its ``Interval``: ``"instrument"`` or
``"keep"`` (``behapy.fp.steps.GAP_STEP_KINDS``), or None for the kind
that the config gives. ``merge_kinds`` is the kind of two intervals
that are merged, ``add_rejection`` and ``mark_rejection`` are the edits
of the dashboard and the desktop app, and ``interval_steps`` lists the
marked intervals as ``behapy.fp.normalise`` takes them.

The rejections file of a recording is read and written through
``behapy.dataset.Dataset``.
"""
import logging
import numbers
from dataclasses import replace

import numpy as np
import pandas as pd
from intervaltree import IntervalTree, Interval

from ..containers import Raw
from .io import channels_and_fs, index_seconds
from .steps import GAP_STEP_KINDS


logger = logging.getLogger(__name__)

# The loss-of-light rule of find_disconnects. Levels are fractions of the
# local level of a channel, or of its 90th percentile where that is said.
DARK_FRAC = 0.25  # one channel is dark below this fraction of its local level
JOINT_FRAC = 0.20  # all channels: the geometric mean of their fractions is below this
EXIT_FRAC = 0.50  # a dark run lasts while its channels stay below this fraction
UNLIT_FRAC = 0.05  # a channel is unlit below this fraction of its 90th percentile
BIN_S = 10.0  # length of the bins of the local level, in s
LEVEL_HALF_S = 30.0  # the local level is a median over this many s to either side
MERGE_S = 2.0  # intervals closer than this, in s, are merged
NO_LIGHT_SNR = 4.0  # no usable light: level below this many noise scales


def _runs(mask):
    """Starts and ends of the runs of True in a boolean array.

    Args:
        mask: One-dimensional boolean array.

    Returns:
        Two arrays of sample positions: the first sample of each run, and
        the position after its last sample.
    """
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _grow(cand, seed):
    """The runs of ``cand`` that hold at least one sample of ``seed``.

    Args:
        cand: Boolean array, the samples a run may extend over.
        seed: Boolean array of the same length, the samples that start a
            run. Only those that are also in ``cand`` count.

    Returns:
        Boolean array that is True over every whole run of ``cand`` with
        a seed sample in it.
    """
    seed = seed & cand
    out = np.zeros_like(cand)
    for a, b in zip(*_runs(cand)):
        if seed[a:b].any():
            out[a:b] = True
    return out


def _local_level(x, fs, keep):
    """Level of a channel around each sample, from the samples in ``keep``.

    The median of each bin of ``BIN_S`` seconds is taken over its kept
    samples; a bin needs at least half its samples kept. The level of a
    bin is the median of these bin medians within ``LEVEL_HALF_S`` seconds
    to either side. A bin without a level takes that of the nearest bin
    with one, the later one on a tie.

    Args:
        x: The samples of one channel, in raw units.
        fs: Sampling rate in Hz.
        keep: Boolean array, the samples that count towards the level.

    Returns:
        Array as long as ``x`` with the level at each sample, in raw
        units; NaN everywhere when no bin has a level.
    """
    n = len(x)
    nb = max(1, int(round(BIN_S * fs)))
    nbins = int(np.ceil(n / nb))
    med = np.full(nbins, np.nan)
    for b in range(nbins):
        sl = slice(b * nb, min(n, (b + 1) * nb))
        k = keep[sl]
        if k.sum() >= 0.5 * (sl.stop - sl.start):
            med[b] = np.median(x[sl][k])
    h = int(round(LEVEL_HALF_S / BIN_S))
    lvl = np.full(nbins, np.nan)
    for b in range(nbins):
        w = med[max(0, b - h): b + h + 1]
        if np.isfinite(w).any():
            lvl[b] = np.nanmedian(w)
    ok = np.flatnonzero(np.isfinite(lvl))
    if ok.size == 0:
        return np.full(n, np.nan)
    idx = np.arange(nbins)
    nxt = ok[np.clip(np.searchsorted(ok, idx), 0, ok.size - 1)]
    prv = ok[np.clip(np.searchsorted(ok, idx) - 1, 0, ok.size - 1)]
    pick = np.where(np.abs(prv - idx) < np.abs(nxt - idx), prv, nxt)
    return np.repeat(lvl[pick], nb)[:n]


def _joint_ratio(data, ref):
    """Geometric mean over the channels of ``data / ref``.

    Args:
        data: Samples by channels, in raw units.
        ref: The level of each channel, one per channel or one per sample
            and channel, in raw units.

    Returns:
        One value per sample. Each ratio is clipped to 0.001 to 10 before
        the mean is taken.
    """
    return np.exp(np.mean(np.log(np.clip(data / ref, 1e-3, 10.0)), axis=1))


def _dark_mask(data, fs):
    """Samples at which some channel, or the whole fibre, has lost its light.

    A sample is dark when one of three tests holds: a channel is unlit
    (below ``UNLIT_FRAC`` of its 90th percentile, extended to the run in
    which it is below twice that); every channel is below ``EXIT_FRAC`` of
    its local level and the geometric mean of the channels' fractions of
    their levels is below ``JOINT_FRAC``; or one channel is below
    ``DARK_FRAC`` of its local level. The last two are extended to the run
    in which their channels stay below ``EXIT_FRAC``. The local level
    (``_local_level``) is taken over the samples that are not unlit and
    not dark in a first pass, which is the second test with the 90th
    percentile in place of the local level.

    Args:
        data: Samples by channels, in raw units, as float64.
        fs: Sampling rate in Hz.

    Returns:
        The boolean mask of dark samples, and the local level of each
        channel at each sample (samples by channels, raw units).
    """
    q90 = np.percentile(data, 90, axis=0)
    c = data.shape[1]
    unlit = np.column_stack([_grow(data[:, j] < 2 * UNLIT_FRAC * q90[j], data[:, j] < UNLIT_FRAC * q90[j])
                             for j in range(c)])
    g90 = _joint_ratio(data, q90)
    prov = _grow((data < EXIT_FRAC * q90).all(axis=1), g90 < JOINT_FRAC)
    L = np.column_stack([_local_level(data[:, j], fs, ~prov & ~unlit[:, j]) for j in range(c)])
    g = _joint_ratio(data, L)
    joint = _grow((data < EXIT_FRAC * L).all(axis=1), g < JOINT_FRAC)
    single = np.column_stack([_grow(data[:, j] < EXIT_FRAC * L[:, j], data[:, j] < DARK_FRAC * L[:, j])
                              for j in range(c)])
    return joint | single.any(axis=1) | unlit.any(axis=1), L


def _no_light(data, fs, dark, window=30.0):
    """Whether some channel has no usable light in the whole recording.

    The level of a channel is the median of its samples that are not
    dark. Its noise is the median of its moving standard deviation over
    the windows that hold no dark sample (over all windows when every
    window holds one). A channel has no usable light when its level is
    below ``NO_LIGHT_SNR`` times its noise.

    Args:
        data: Samples by channels, in raw units, as float64.
        fs: Sampling rate in Hz.
        dark: Boolean mask of the dark samples (``_dark_mask``).
        window: Length of the moving window in s.

    Returns:
        True when at least one channel has no usable light.
    """
    w = max(2, int(fs * window))
    ok = ~dark
    for j in range(data.shape[1]):
        x = data[:, j]
        lvl = np.median(x[ok]) if ok.any() else np.median(x)
        # moving standard deviation over windows without dark samples
        cs, cs2, ck = (np.r_[0, np.cumsum(v)] for v in (x, x * x, ok.astype(float)))
        s1, s2, k = cs[w:] - cs[:-w], cs2[w:] - cs2[:-w], ck[w:] - ck[:-w]
        sd = np.sqrt(np.maximum(s2 / w - (s1 / w) ** 2, 0))
        sd = sd[k == w] if (k == w).any() else sd
        noise = np.median(sd)
        if noise > 0 and lvl / noise < NO_LIGHT_SNR:
            return True
    return False


def _mask_to_intervals(mask, t, pad_before=0.0, pad_after=0.0, merge_s=MERGE_S):
    """The runs of True in a mask as padded and merged intervals.

    Args:
        mask: Boolean array, one value per sample.
        t: Time of each sample in s.
        pad_before: Seconds added before the first sample of each run.
        pad_after: Seconds added after the last sample of each run.
        merge_s: An interval that starts less than this many s after the
            end of the one before it is merged with it.

    Returns:
        List of ``(start, end)`` in s, in order of time. Each run goes
        from the time of its first sample to that of its last, with the
        padding, and is clipped to the first and last sample times.
    """
    out = []
    for a, b in zip(*_runs(mask)):
        s, e = t[a] - pad_before, t[b - 1] + pad_after
        s, e = max(s, t[0]), min(e, t[-1])
        if out and s - out[-1][1] < merge_s:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(x) for x in out]


def _loss_of_light(data, fs, t, pad_before=0.0, pad_after=0.0):
    """Intervals in which light is lost; the whole recording without usable light.

    Args:
        data: Samples by channels, in raw units.
        fs: Sampling rate in Hz.
        t: Time of each sample in s.
        pad_before: Seconds added before each run of dark samples.
        pad_after: Seconds added after each run of dark samples.

    Returns:
        List of ``(start, end)`` in s (``_mask_to_intervals``). When a
        channel has no usable light (``_no_light``) it holds one interval,
        from the first to the last sample time.
    """
    dark, _ = _dark_mask(np.asarray(data, float), fs)
    if _no_light(np.asarray(data, float), fs, dark):
        return [(float(t[0]), float(t[-1]))]
    return _mask_to_intervals(dark, t, pad_before, pad_after)


def find_disconnects(signal, pad: float = 2.0, *, fs=None) -> IntervalTree:
    """Find the intervals in which a recording has lost its light.

    Every channel of the recording is read, also a channel that no fit
    uses. A sample is dark when

    - a channel is unlit: below 5% of its 90th percentile, extended to
      the run in which it is below 10% of it (for example its LED is
      off); or
    - one channel is below a quarter of its local level; or
    - every channel is below half its local level and the geometric mean
      of the channels, each as a fraction of its local level, is below
      0.2.

    The last two are extended to the run in which their channels stay
    below half their local level. The local level of a channel is the
    median of its 10 s bins within 30 s to either side, over the samples
    that are neither unlit nor dark in a first pass against the 90th
    percentiles. Each run of dark samples gives one interval, from its
    first to its last sample with ``pad`` seconds on both sides, clipped
    to the recording. An interval that starts less than 2 s after the end
    of the one before it is merged with it.

    When the level of a channel over its samples that are not dark is
    below 4 times the median of its 30 s moving standard deviation, the
    recording has no usable light and is returned as one interval.

    Only a loss of light is found: a partial loss, in which every channel
    stays above a quarter of its level, is not. A channel that stays
    between 5% of its 90th percentile and 25% of its level is rejected
    whole for up to about 30 s. For longer than about 35 s its local
    level follows it: it is rejected for at most about 5 s at an edge,
    and can be left whole.

    The thresholds are the constants of this module. They were evaluated
    on recordings as the dashboard shows them, downsampled to 15.9 and to
    63.6 Hz.

    Args:
        signal: A ``behapy.containers.Raw``, or all channels of one
            recording as the columns of a frame, in raw units. The index
            is a TimedeltaIndex or an index of seconds.
        pad: Seconds added on both sides of each run of dark samples; not
            negative.
        fs: The sampling rate of a frame in Hz. A frame needs it; with a
            ``Raw`` it must not be given.

    Returns:
        The intervals as ``(begin, end)`` in seconds on the clock of the
        recording, none of them overlapping. Without padding, a run of
        one dark sample at time ``t`` is ``(t, t + 0.5 / fs)``, which
        holds that sample only: an IntervalTree has no interval of length
        zero.

    Raises:
        ValueError: If ``pad`` is negative or not a finite number.
        TypeError: If ``signal`` is neither a ``Raw`` nor a frame, if a
            frame comes without ``fs``, or a ``Raw`` with it.
    """
    if not (np.isfinite(pad) and pad >= 0):
        raise ValueError(f"pad must be a finite number of seconds that is not negative, not {pad!r}")
    frame, fs = channels_and_fs(signal, fs, "find_disconnects")
    t = index_seconds(frame.index)
    data = frame.to_numpy(dtype=float)
    intervals = IntervalTree()
    for begin, end in _loss_of_light(data, fs, t, pad, pad):
        if end <= begin:
            end = begin + 0.5 / fs
        intervals.add(Interval(float(begin), float(end)))
    return intervals


def merge_kinds(a, b):
    """The kind of the step of two rejected intervals that are merged.

    ``"instrument"`` if either is, else ``"keep"`` if either is, else
    None: a known change of the instrument wins. Use it as the
    ``data_reducer`` of ``IntervalTree.merge_overlaps``, which drops the
    kinds without one.
    """
    return next((kind for kind in GAP_STEP_KINDS if kind in (a, b)), None)


def add_rejection(intervals: IntervalTree, start: float, end: float, step=None) -> None:
    """Reject ``start`` to ``end`` s, in ``intervals`` itself.

    The new interval is merged with the intervals it overlaps. The
    merged interval keeps their marks, as ``merge_kinds`` says; with
    ``step``, it takes that mark.

    Args:
        intervals: The rejected intervals, each with its mark as its
            ``data``.
        start, end: The stretch to reject, in seconds; start < end.
        step: ``"instrument"``, ``"keep"`` or None.

    Raises:
        ValueError: If ``step`` is not a kind of step or None.
    """
    if step is not None and step not in GAP_STEP_KINDS:
        raise ValueError(f"step must be one of {GAP_STEP_KINDS} or None, not {step!r}.")
    start, end = float(start), float(end)
    intervals.addi(start, end, step)
    intervals.merge_overlaps(data_reducer=merge_kinds)
    if step is not None:
        for i in list(intervals.overlap(start, end)):
            if i.begin <= start and end <= i.end and i.data != step:
                intervals.remove(i)
                intervals.addi(i.begin, i.end, step)


def mark_rejection(intervals: IntervalTree, time: float, step) -> bool:
    """Mark the rejected interval that holds ``time`` s, in ``intervals``
    itself.

    Args:
        intervals: The rejected intervals, each with its mark as its
            ``data``.
        time: A time in seconds.
        step: ``"instrument"``, ``"keep"``, or None to take the mark off.

    Returns:
        Whether a mark changed; False when no interval holds the time.

    Raises:
        ValueError: If ``step`` is not a kind of step or None.
    """
    if step is not None and step not in GAP_STEP_KINDS:
        raise ValueError(f"step must be one of {GAP_STEP_KINDS} or None, not {step!r}.")
    changed = False
    for i in list(intervals.at(float(time))) + [i for i in intervals if i.end == float(time)]:
        if i.data != step and i in intervals:
            intervals.remove(i)
            intervals.addi(i.begin, i.end, step)
            changed = True
    return changed


def interval_steps(intervals: IntervalTree) -> list:
    """The rejected intervals that carry the kind of their step.

    Args:
        intervals: Rejected intervals, the kind of each in its ``data``
            (None: the kind that the config gives).

    Returns:
        ``(start, end, kind)`` for each interval with a kind, sorted; what
        ``behapy.fp.normalise`` takes as ``interval_steps``.

    Raises:
        ValueError: If an interval carries anything but a kind or None.
    """
    out = []
    for i in sorted(intervals):
        if i.data is None:
            continue
        if i.data not in GAP_STEP_KINDS:
            raise ValueError(
                f"The rejected interval from {i.begin:g} to {i.end:g} s is marked {i.data!r}; the "
                f"step of a rejected interval is {' or '.join(map(repr, GAP_STEP_KINDS))}, or not marked."
            )
        out.append((float(i.begin), float(i.end), i.data))
    return out


def intervals_to_mask(signal, intervals: IntervalTree) -> pd.Series:
    """Convert rejected intervals to a boolean mask over a recording.

    An interval covers the samples whose time lies within it, both ends
    included. If there is a gap of less than 1 s between the beginning
    of the recording and the first interval of the list, or between the
    last interval of the list and the end of the recording, the gap is
    part of that interval.

    Args:
        signal: A ``behapy.containers.Raw``, or a frame (or Series) of
            samples. The index is a TimedeltaIndex or an index of
            seconds; it need not be sorted.
        intervals: The intervals, in seconds on the clock of the
            recording.

    Returns:
        A boolean Series with the index of the samples: True for valid
        samples and False for rejected ones.
    """
    if isinstance(signal, Raw):
        signal = signal.data
    _intervals = intervals.copy()
    _intervals.merge_overlaps()
    interval_list = [(pd.to_timedelta(i[0], unit='s'),
                      pd.to_timedelta(i[1], unit='s'))
                     for i in list(_intervals)]
    index = signal.index
    if isinstance(index, pd.TimedeltaIndex):
        times = index
    else:
        times = pd.to_timedelta(index_seconds(index), unit='s')
    mask = np.ones(len(index), dtype=bool)
    if len(interval_list) > 0 and len(times) > 0:
        if pd.to_timedelta('0s') < interval_list[0][0] - times[0] < pd.to_timedelta('1s'):
            interval_list[0] = (times[0], interval_list[0][1])
        if pd.to_timedelta('0s') < times[-1] - interval_list[-1][1] < pd.to_timedelta('1s'):
            interval_list[-1] = (interval_list[-1][0], times[-1])
        for start, end in interval_list:
            mask &= ~np.asarray((times >= start) & (times <= end))
    return pd.Series(mask, index=index)


def start_interval(signal, start_s: float):
    """The interval of the first ``start_s`` seconds of a recording.

    Args:
        signal: A ``behapy.containers.Raw``, or a frame (or Series) of
            samples. The index is a TimedeltaIndex or an index of
            seconds.
        start_s: Seconds from the first sample; finite and not
            negative.

    Returns:
        ``Interval(t0, t0 + start_s)`` in seconds on the clock of the
        recording, where ``t0`` is the time of its first sample; None
        when ``start_s`` is 0 or the recording has no samples.

    Raises:
        ValueError: If ``start_s`` is negative or not a finite number.
    """
    if not (
        isinstance(start_s, numbers.Real)
        and not isinstance(start_s, bool)
        and np.isfinite(start_s)
        and start_s >= 0
    ):
        raise ValueError(
            f"start_s must be a finite number of seconds that is not negative, not {start_s!r}"
        )
    frame = signal.data if isinstance(signal, Raw) else signal
    if start_s == 0 or len(frame.index) == 0:
        return None
    t0 = float(np.min(index_seconds(frame.index)))
    return Interval(t0, t0 + float(start_s))


def reject(signal, intervals: IntervalTree, trim: bool = True, *, start_s: float = 0.0):
    """Replace the samples in the rejected intervals with NaN.

    The first ``start_s`` seconds of the recording are rejected with
    the intervals (``start_interval``): the samples from the first one
    to ``start_s`` seconds after it, both included. ``intervals`` is
    not changed.

    If ``trim`` is true, the rows before the first and after the last
    row that holds a value are removed.

    NOTE: A gap of less than 1 s between the beginning or the end of the
    recording and a rejected interval is rejected with it (see
    ``intervals_to_mask``).

    Args:
        signal: A ``behapy.containers.Raw``, or a frame of samples. The
            index is a TimedeltaIndex or an index of seconds.
        intervals: The intervals to reject, in seconds on the clock of
            the recording.
        trim: Whether to remove leading and trailing rows of NaN.
        start_s: Seconds at the start of the recording to reject; 0
            rejects none.

    Returns:
        A copy of ``signal`` with the samples of the intervals replaced
        with NaN: a ``Raw`` for a ``Raw``, a frame for a frame.

    Raises:
        ValueError: If ``start_s`` is negative or not a finite number.
    """
    frame = signal.data if isinstance(signal, Raw) else signal
    start = start_interval(frame, start_s)
    if start is not None:
        intervals = intervals.copy()
        intervals.add(start)
    mask = intervals_to_mask(frame, intervals)
    rejected = frame.where(mask, np.nan)
    # Trim NaNs from the start and end of the recording
    if trim:
        first_valid = rejected.first_valid_index()
        last_valid = rejected.last_valid_index()
        if first_valid is not None and last_valid is not None:
            rejected = rejected.loc[first_valid:last_valid]
    if isinstance(signal, Raw):
        return replace(signal, data=rejected)
    return rejected
