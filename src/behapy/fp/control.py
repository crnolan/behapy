"""Control coefficient fitted per frequency range."""
from typing import Optional, Tuple, Iterable
import logging
import numpy as np
import scipy.signal as sig


logger = logging.getLogger(__name__)
# Defaults of the control coefficient fitted per frequency range in the
# joint fit (see fit_control_ranges). The config keys
# joint.control_ranges, joint.control_min_samples and
# joint.control_max_coefficient override the first three.
CONTROL_RANGES = (0.02, 0.23, 0.64, 1.8)
CONTROL_MIN_SAMPLES = 50
CONTROL_MAX_COEFFICIENT = 3.0
CONTROL_FILTER_ORDER = 3
# A negative coefficient is flagged as negative coupling when the
# correlation in its range is more than this many standard errors below
# zero (z = correlation * sqrt(N), i.e. coherence * N > CONTROL_FLAG_Z ** 2).
CONTROL_FLAG_Z = 5.0
# Lower limit of the control ratio that divides the signal. Coefficients
# above 1 amplify deflections of the control, and a deep unrejected dip
# could otherwise take the ratio to zero or below.
CONTROL_RATIO_FLOOR = 0.05


def _fill_gaps(x: np.ndarray) -> np.ndarray:
    """Linearly interpolate non-finite samples; end values are held."""
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    if finite.all():
        return x.copy()
    if finite.sum() < 2:
        raise ValueError("Fewer than two finite samples.")
    idx = np.arange(x.size)
    return np.interp(idx, idx[finite], x[finite])


def split_ranges(
    x: np.ndarray,
    fs: float,
    edges: Iterable[float],
    order: int = CONTROL_FILTER_ORDER,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split x into frequency ranges that sum back to x exactly.

    Uses complementary zero-phase Butterworth low-pass filters
    (``sosfiltfilt``) at the edges: the part below the first edge is the
    low-pass at that edge, each range is the difference of the low-passes
    at its two edges and the top part is x minus the low-pass at the last
    edge. There is no phase shift, and the weight of every part is 0.5 at
    its edges, so a coefficient applied per part changes smoothly with
    frequency (from about 0.7 to 1.4 times the edge frequency for the
    default third-order filters).

    Args:
        x: Samples without NaN (see fit_control_ranges for gap handling).
        fs: Sampling rate in Hz.
        edges: Increasing edge frequencies in Hz, all below fs / 2.
        order: Order of the Butterworth filters.

    Returns:
        The part below the first edge, and an array with one column per
        range above it (edges[0]-edges[1], ..., above edges[-1]).
    """
    x = np.asarray(x, dtype=np.float64)
    lp = [
        sig.sosfiltfilt(
            sig.butter(order, fc, btype="lowpass", fs=fs, output="sos"), x
        )
        for fc in edges
    ]
    parts = [lp[i + 1] - lp[i] for i in range(len(lp) - 1)] + [x - lp[-1]]
    return lp[0], np.column_stack(parts)


def merge_ranges(
    edges: Iterable[float],
    duration: float,
    fs: float,
    min_samples: float = CONTROL_MIN_SAMPLES,
) -> Tuple[list[float], list[float]]:
    """Merge frequency ranges that hold too little data for a coefficient.

    A range of bandwidth B fitted on ``duration`` seconds of data holds
    N = 2 * B * duration independent samples; the top range ends at the
    Nyquist frequency. Ranges are checked from the lowest up and a range
    with N < min_samples is merged with the range above it (its upper
    edge is dropped). A top range that is still too small is merged
    downwards. The first edge is never dropped: the coefficient stays 1
    below it and at least one range is fitted above it.

    With the default edges 0.02 / 0.23 / 0.64 / 1.8 Hz and
    min_samples = 50 all four ranges are kept from 119 s of data, the
    0.23 Hz edge is dropped below that, the 0.64 Hz edge below 40 s and
    the 1.8 Hz edge below 14 s.

    Args:
        edges: Increasing edge frequencies in Hz, all below fs / 2.
        duration: Duration in seconds of the samples used to fit the
            coefficients, after rejections.
        fs: Sampling rate in Hz.
        min_samples: Minimum number of independent samples per range;
            0 or None keeps all ranges.

    Returns:
        The edges that are left, and N for each range above the first
        edge.
    """
    e = [float(v) for v in edges] + [fs / 2]
    if min_samples:
        i = 0
        while i < len(e) - 2:
            if 2 * (e[i + 1] - e[i]) * duration < min_samples:
                del e[i + 1]
            else:
                i += 1
        while len(e) > 2 and 2 * (e[-1] - e[-2]) * duration < min_samples:
            del e[-2]
    n_ind = [2 * (hi - lo) * duration for lo, hi in zip(e[:-1], e[1:])]
    return e[:-1], n_ind


def _check_control_edges(edges, fs: float) -> list[float]:
    """Validate the requested edges and drop those not below Nyquist."""
    if edges is None:
        return []
    edges = [float(v) for v in edges]
    if any(not np.isfinite(v) or v <= 0 for v in edges):
        raise ValueError(
            f"Control range edges must be positive frequencies, got {edges}."
        )
    if any(hi <= lo for lo, hi in zip(edges[:-1], edges[1:])):
        raise ValueError(
            f"Control range edges must be strictly increasing, got {edges}."
        )
    nyquist = fs / 2
    kept = [v for v in edges if v < nyquist]
    if len(kept) < len(edges):
        logger.warning(
            f"Dropping control range edges at or above the Nyquist "
            f"frequency ({nyquist:g} Hz): {edges[len(kept):]}"
        )
    return kept


def fit_control_ranges(
    a: np.ndarray,
    n: np.ndarray,
    fs: float,
    edges: Optional[Iterable[float]] = CONTROL_RANGES,
    min_samples: float = CONTROL_MIN_SAMPLES,
    max_coefficient: Optional[float] = CONTROL_MAX_COEFFICIENT,
    guard: Optional[float] = None,
    order: int = CONTROL_FILTER_ORDER,
    flag_z: float = CONTROL_FLAG_Z,
) -> Tuple[np.ndarray, dict]:
    """Fit a control coefficient per frequency range.

    The plain joint fit divides the signal by the control ratio N with a
    coefficient of 1 at all frequencies, ``1 + g = (1 + a) / N``. That
    adds control noise to the signal wherever the control is noisier
    than the variation it shares with the signal, which is the case at
    higher frequencies for dim controls. Here the coefficient is 1 only
    below the first edge (slow drift and coupling steps) and is
    estimated from the data in each range above it:

    - ``n = N - 1`` is split with complementary zero-phase low-pass
      filters at the edges (split_ranges).
    - The coefficients are the least-squares coefficients, with an
      intercept and at zero lag, of ``a`` high-passed at the first edge
      on all parts above the first edge together.
    - Negative coefficients are set to 0 (no correction in that range)
      and coefficients above ``max_coefficient`` are set to that limit.
    - The control ratio returned is
      ``1 + n_below_first_edge + parts @ coefficients``.

    The upper limit guards against a control that follows the sensor
    signal. Where noise is shared, the coefficient is its gain in the
    signal relative to the control, 1 to 2 in the recordings the
    defaults come from. Much larger values (up to 11) occurred above
    0.64 Hz in recordings with a bright control and large sensor
    transients that the control followed by a few percent; applied in
    full they shrank the transients by 20 to 30%, which the limit of 3
    roughly halves, at no cost to the noise removed in the other
    recordings.

    Small negative coefficients are normal where a clean control is
    dim: the range then holds mostly control noise and its coefficient
    scatters around 0. A control that carries inverted sensor signal
    (for example a 405 nm channel away from the isosbestic point) gives
    negative coefficients that cannot be chance: a change ``s`` of the
    sensor appears as ``r s`` in the control, with ``r < 0``. A
    negative coefficient is therefore flagged only when the correlation
    in its range is more than ``flag_z`` standard errors below zero,
    ``correlation * sqrt(N) < -flag_z``. The coefficients of the flagged
    ranges are still set to 0, so those ranges are left uncorrected, and
    slow levels are scaled by ``1 - r``. A flagged control should be
    checked; see the documentation.

    Rejected samples (NaN in ``a`` or ``n``) are linearly interpolated
    for filtering only. The regression uses the samples that are valid
    in both series, less ``guard`` seconds on each side of every
    rejected sample and at both ends of the series. The flanks of a
    rejected artefact, the interpolation across the gap and the end
    effects of the filters and of the baseline fit reach those samples,
    and a few of them can dominate a coefficient. By default the guard
    is half a period of the first edge (25 s for 0.02 Hz); it is halved
    until at least half of the valid samples remain. The number of
    ranges follows the duration of the regression samples
    (merge_ranges).

    Limits of the defaults:

    - The edges were selected on two dLight datasets in dorsomedial
      striatum with a 405 nm control (21 subjects, about 5 to 60
      minutes of data per fit, sampled at about 16 Hz). There is no second
      preparation with a clean control. The structure should transfer
      to other preparations (a fitted coefficient per range, few
      ranges, none below about 0.2 Hz, the minimum-data rule); the
      edge values may not, so ``edges``, ``min_samples`` and
      ``max_coefficient`` are configurable. The coefficients, N and
      coherence of every range are returned so that a recording that
      behaves differently can be found.
    - Misplaced edges cost resolution, not noise, because every
      coefficient is fitted: the worst case seen (edges chosen on one
      dataset applied to the other) lost 0.9 points of variance
      reduction and was still better than a coefficient of 1 in every
      subject.
    - Everything was validated as a correction applied after the
      baseline fit, on its baselines.
    - ``min_samples`` = 50 rests on the break-even of one edge
      (0.23 Hz) in the two datasets.
    - Below about 3.5 minutes of data the gain over a coefficient of 1
      was no longer consistent across subjects; 5 minutes is the
      shortest recording the defaults were tested on.

    Args:
        a: Signal relative to its fitted baseline, ``Fa / Pa - 1``; NaN
            where rejected.
        n: Control ratio minus 1, ``Fb / Pb / mean(Fb / Pb) - 1``; NaN
            where rejected.
        fs: Sampling rate in Hz.
        edges: Increasing edge frequencies in Hz. The coefficient is 1
            below the first edge; one coefficient is fitted for each
            range above it. Edges at or above fs / 2 are dropped. None
            or an empty list gives a coefficient of 1 at all
            frequencies.
        min_samples: Minimum number of independent samples per range
            (N_min of merge_ranges).
        max_coefficient: Upper limit for the coefficients; None for no
            limit.
        guard: Seconds excluded from the regression on each side of
            every rejected sample and at both ends of the series; None
            for half a period of the first edge, 0 for no guard.
        order: Order of the Butterworth filters.
        flag_z: Number of standard errors below zero at which a
            negative coefficient is flagged.

    Returns:
        The control ratio (NaN where ``n`` is NaN) and a dict with

        - ``edges_requested``, ``min_samples``: the settings.
        - ``edges``: the edges used after merging (Hz).
        - ``guard``: seconds excluded on each side of rejected samples
          and at both ends.
        - ``duration``: seconds of data in the regression.
        - ``n_independent``: N per fitted range.
        - ``coefficients_fitted``: least-squares coefficient per range.
        - ``coefficients``: coefficient applied per range.
        - ``correlation``: zero-lag correlation between the parts of
          ``a`` and ``n`` in each range.
        - ``coherence``: its square, the fraction of the variance of
          ``a`` in the range that is in phase with the control.
        - ``z``: ``correlation * sqrt(N)``, approximately standard
          normal when signal and control are unrelated in the range.
        - ``max_coefficient``: the upper limit (None if there is none).
        - ``clipped_ranges``: indices of the ranges whose negative
          coefficient was set to 0.
        - ``limited_ranges``: indices of the ranges whose coefficient
          was set to ``max_coefficient``.
        - ``flagged_ranges``: indices of the ranges with negative
          coupling beyond chance.
        - ``negative_coupling``: True if any range is flagged.
        - ``n_floored``: number of valid samples at which the control
          ratio fell below 0.05 and was set to 0.05. Coefficients above
          1 amplify deflections of the control, so a deep unrejected
          dip in the control could otherwise take the ratio to zero or
          below; a warning asks for the artefact to be rejected.

        N assumes that the data fill each range up to its upper edge
        (the Nyquist frequency for the top range). Data low-pass
        filtered well below the Nyquist frequency overstate N, and with
        it z, in the top range.
    """
    a = np.asarray(a, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    if a.shape != n.shape or a.ndim != 1:
        raise ValueError("a and n must be 1D arrays of the same length.")
    edges_requested = _check_control_edges(edges, fs)
    info = {
        "edges_requested": edges_requested,
        "min_samples": float(min_samples) if min_samples else 0.0,
        "edges": [],
        "guard": 0.0,
        "duration": 0.0,
        "n_independent": [],
        "coefficients_fitted": [],
        "coefficients": [],
        "correlation": [],
        "coherence": [],
        "z": [],
        "max_coefficient": (
            None if max_coefficient is None else float(max_coefficient)
        ),
        "clipped_ranges": [],
        "limited_ranges": [],
        "flagged_ranges": [],
        "negative_coupling": False,
        "n_floored": 0,
    }
    if max_coefficient is not None and max_coefficient <= 0:
        raise ValueError("max_coefficient must be positive or None.")
    if not edges_requested:
        return 1.0 + n, info

    valid = np.isfinite(a) & np.isfinite(n)
    if guard is None:
        guard = 0.5 / edges_requested[0]
    # Distance in samples of every sample to the nearest rejected sample
    # or to the nearer end of the series.
    idx = np.arange(valid.size)
    distance = np.minimum(idx + 1, valid.size - idx)
    gaps = idx[~valid]
    if gaps.size:
        pos = np.searchsorted(gaps, idx)
        before = np.where(pos > 0, idx - gaps[np.clip(pos - 1, 0, gaps.size - 1)], valid.size)
        after = np.where(
            pos < gaps.size, gaps[np.clip(pos, 0, gaps.size - 1)] - idx, valid.size
        )
        distance = np.minimum(distance, np.minimum(before, after))
    # The guard must leave at least half of the valid samples; halve it
    # until it does (short recordings, or many rejected intervals).
    guard_requested = guard
    use = valid.copy()
    while guard > 0:
        use = valid & (distance > int(np.ceil(guard * fs)))
        if use.sum() >= 0.5 * valid.sum():
            break
        guard = guard / 2 if guard * fs > 2 else 0.0
        use = valid.copy()
    if guard < guard_requested:
        logger.warning(
            f"Guard around rejected samples and the ends of the recording "
            f"shortened from {guard_requested:g} s to {guard:g} s to keep half "
            f"of the {valid.sum() / fs:.0f} s of valid data."
        )
    info["guard"] = float(guard)
    duration = float(use.sum() / fs)
    edges_used, n_ind = merge_ranges(edges_requested, duration, fs, min_samples)
    info["duration"] = duration
    if use.sum() < max(30, 3 * (len(edges_used) + 1)):
        logger.warning(
            f"Only {int(use.sum())} samples are available to fit the control "
            f"coefficients; using a coefficient of 1 at all frequencies."
        )
        return 1.0 + n, info

    a_filled = _fill_gaps(np.where(valid, a, np.nan))
    n_filled = _fill_gaps(np.where(valid, n, np.nan))
    n_below, n_parts = split_ranges(n_filled, fs, edges_used, order)
    a_below, a_parts = split_ranges(a_filled, fs, edges_used, order)
    a_hp = a_filled - a_below

    X = n_parts[use] - n_parts[use].mean(axis=0)
    y = a_hp[use] - a_hp[use].mean()
    fitted = np.linalg.lstsq(X, y, rcond=None)[0]
    applied = np.clip(fitted, 0.0, max_coefficient)

    A = a_parts[use] - a_parts[use].mean(axis=0)
    denom = np.sqrt((A ** 2).sum(axis=0) * (X ** 2).sum(axis=0))
    corr = np.divide(
        (A * X).sum(axis=0), denom, out=np.zeros_like(denom), where=denom > 0
    )

    z = corr * np.sqrt(n_ind)
    names = [
        f"{lo:g}-{hi:g} Hz" for lo, hi in zip(edges_used[:-1], edges_used[1:])
    ] + [f"above {edges_used[-1]:g} Hz"]
    clipped = [j for j in range(len(fitted)) if fitted[j] < 0]
    flagged = [j for j in clipped if z[j] < -flag_z]
    limited = [
        j
        for j in range(len(fitted))
        if max_coefficient is not None and fitted[j] > max_coefficient
    ]
    if limited:
        logger.warning(
            f"Control coefficients above the limit set to {max_coefficient:g}: "
            + ", ".join(f"{names[j]}: {fitted[j]:.3g}" for j in limited)
            + ". Coefficients this large can mean that the control follows "
            "the sensor signal; see fit_control_ranges."
        )
    if clipped:
        logger.warning(
            "Negative control coefficients set to 0 (no correction in "
            "these ranges): "
            + ", ".join(f"{names[j]}: {fitted[j]:.3g}" for j in clipped)
        )
    if flagged:
        logger.warning(
            "The signal is negatively coupled to the control beyond chance "
            "in "
            + ", ".join(
                f"{names[j]} (correlation {corr[j]:.2f}, N {n_ind[j]:.0f}, "
                f"z {z[j]:.1f})" for j in flagged
            )
            + ". The control may carry inverted sensor signal (for example a "
            "405 nm channel away from the isosbestic point): a change s of the "
            "sensor appears as r s in the control, with r < 0. The flagged "
            "ranges are left uncorrected, and slow levels are scaled by 1 - r. "
            "See the documentation."
        )

    ratio = 1.0 + n_below + n_parts @ applied
    low = ratio < CONTROL_RATIO_FLOOR
    if low[valid].any():
        first = int(np.flatnonzero(low & valid)[0])
        logger.warning(
            f"The control ratio fell below {CONTROL_RATIO_FLOOR:g} at "
            f"{int(low[valid].sum())} sample(s), first at {first / fs:.2f} s from "
            f"the start, and was set to {CONTROL_RATIO_FLOOR:g} there. This is "
            f"probably an unrejected artefact in the control; reject it and "
            f"fit again."
        )
    ratio[low] = CONTROL_RATIO_FLOOR
    ratio[~np.isfinite(n)] = np.nan
    info.update(
        edges=[float(v) for v in edges_used],
        n_independent=[float(v) for v in n_ind],
        coefficients_fitted=[float(v) for v in fitted],
        coefficients=[float(v) for v in applied],
        correlation=[float(v) for v in corr],
        coherence=[float(v) for v in corr ** 2],
        z=[float(v) for v in z],
        clipped_ranges=clipped,
        limited_ranges=limited,
        flagged_ranges=flagged,
        negative_coupling=bool(flagged),
        n_floored=int(low[valid].sum()),
    )
    return ratio, info
