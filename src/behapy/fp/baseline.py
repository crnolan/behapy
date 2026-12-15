"""Double-exponential bleaching baseline of one channel (numpy)."""
from typing import Optional, Tuple
import logging
import numpy as np
from scipy.optimize import least_squares


logger = logging.getLogger(__name__)


def _check_positive(
    F: np.ndarray, name: str = "the channel", t: Optional[np.ndarray] = None
) -> None:
    """Raise a ValueError that names the problem if F is not positive.

    The exponential and joint fits model fluorescence as a positive
    baseline times positive factors and derive their amplitude bounds
    from ``max(F) / min(F)``; a sample at or below zero (usually an
    unrejected dropout) invalidates both.

    Args:
        F: Fluorescence samples; NaN marks a rejected sample.
        name: How the channel is called in the message.
        t: Time of each sample in seconds, used to say where the first
            bad sample is; the sample number is given when None.
    """
    F = np.asarray(F)
    valid = ~np.isnan(F)
    if not valid.any():
        raise ValueError(f"No valid samples in {name}.")
    bad = valid & (F <= 0)
    n_bad = int(bad.sum())
    if n_bad:
        first = int(np.flatnonzero(bad)[0])
        where = (
            f"t = {float(np.asarray(t)[first]):.2f} s"
            if t is not None
            else f"sample {first}"
        )
        raise ValueError(
            f"{n_bad} sample(s) of {name} are zero or negative (minimum "
            f"{float(F[valid].min()):.4g}, first at {where}). The fit needs "
            f"positive fluorescence; reject the interval(s) that contain "
            f"them, for example a signal dropout, and fit again."
        )


def dblexp(
    t: np.ndarray,
    a1: float,
    a2: float,
    tau_base: float,
    tau_offset: float,
    c: float = 1,
) -> np.ndarray:
    """Double exponential ``c + a1 exp(-(t - t[0]) / tau_base) + a2 exp(-(t - t[0]) / (tau_base + tau_offset))``.

    Args:
        t: Time of each sample in seconds. Time is measured from the
            first element, ``t[0]``.
        a1: Amplitude of the fast component, relative to ``c``.
        a2: Amplitude of the slow component, relative to ``c``.
        tau_base: Time constant of the fast component in seconds.
        tau_offset: Seconds by which the time constant of the slow
            component exceeds ``tau_base``.
        c: Level the curve decays to.

    Returns:
        The curve at each sample of ``t``, as a float64 array.
    """
    t = np.asarray(t, dtype=np.float64)
    return (
        a1 * np.exp(-(t - t[0]) / tau_base)
        + a2 * np.exp(-(t - t[0]) / (tau_base + tau_offset))
        + c
    )


def _residuals(
    params: Tuple[float, float, float, float], t: np.ndarray, F: np.ndarray
) -> np.ndarray:
    """Residuals of a double exponential through the samples of F.

    Args:
        params: ``(a1, a2, tau_base, tau_offset)`` of dblexp.
        t: Time of each sample in seconds.
        F: Fluorescence samples; NaN marks a rejected sample.

    Returns:
        ``(F / P - mean(F / P)) * P`` for each sample, with ``P`` the
        curve of dblexp: the deviation of ``F / P`` from its mean over
        the valid samples, in raw units. 0 at rejected samples.
    """
    P = dblexp(t, *params)
    FF = F / P
    residuals = (FF - np.nanmean(FF)) * P
    residuals[np.isnan(FF)] = 0.0
    return residuals


def fit_dblexp(
    t: np.ndarray, F: np.ndarray, name: str = "the channel"
) -> np.ndarray:
    """Fit the shape of a double-exponential baseline to one channel.

    The curve goes through all samples: the residual is
    ``(F / P - mean(F / P)) * P`` with 0 at rejected samples, and the
    loss is soft-L1. This is the baseline of ``debleach`` and of the
    sequential fit, and it gives the joint fit its starting point.

    Bounds: both amplitudes in ``[0, 10 (max(F) / min(F) - 1)]``,
    ``tau_base`` in ``[10, max(t)]`` and ``tau_offset`` in
    ``[100, 2 max(t)]`` seconds, where ``max(t)`` is the largest time
    value as given, not the duration.

    The fit stops at the default tolerances of
    ``scipy.optimize.least_squares``, and rounding decides whether it
    takes one more iteration, so the curve is reproducible across
    machines only to about 1e-4 of its value.

    Args:
        t: Time of each sample in seconds; dblexp measures it from
            ``t[0]``.
        F: Fluorescence samples, all valid ones positive; NaN marks a
            rejected sample.
        name: How the channel is called in error messages.

    Returns:
        ``(a1, a2, tau_base, tau_offset)`` as an array. They give the
        shape of the baseline, ``dblexp(t, a1, a2, tau_base,
        tau_offset)``; the fit leaves its scale open (``debleach`` takes
        the scale that makes ``mean(F / P) = 1``).

    Raises:
        ValueError: If no sample is valid, a valid sample is zero or
            negative, the channel is constant, or no time value exceeds
            50 s (the bounds then leave no room for a fit).
    """
    t = np.asarray(t, dtype=np.float64)
    F = np.asarray(F)
    _check_positive(F, name, t)
    v = F[~np.isnan(F)]
    M = v.max()
    m = v.min()
    alpha_max = 10 * (M / m - 1)
    t_max = t.max()
    lower = [0, 0, 10, 100]
    upper = [alpha_max, alpha_max, t_max, t_max * 2]
    # least_squares needs each lower bound below its upper bound, and
    # says only that when it is not.
    if not alpha_max > 0:
        raise ValueError(
            f"The double-exponential baseline cannot be fitted to {name}: "
            f"it is constant (all {v.size} valid sample(s) equal "
            f"{float(m):.6g})."
        )
    if not t_max * 2 > 100:
        raise ValueError(
            f"The double-exponential baseline of {name} needs time values "
            f"beyond 50 s; the largest is {float(t_max):.4g} s. The detrend "
            "method needs more than three times as many samples as its "
            "filters have taps ('detrend.hp_numtaps', 'detrend.lp_numtaps'): "
            "more than 3003 with the default 1001 taps."
        )
    # Keep the starting point inside the bounds: for recordings shorter
    # than 100 s the default time constants are below their lower limit.
    x0 = np.clip(
        [(M - m) / (m * 2), (M - m) / (m * 2), min(t_max, 60), min(t_max, 1800)],
        lower,
        upper,
    )
    logger.info(f"Initial guess: {tuple(x0)}")
    logger.info(
        f"Bounds: a1 and a2 in [0, {alpha_max}], tau_base in [10, {t_max}], "
        f"tau_offset in [100, {t_max * 2}]"
    )
    results = least_squares(
        _residuals,
        x0=x0,
        args=(t, F),
        bounds=(lower, upper),
        x_scale=[1, 1, 10, 100],
        jac="3-point",
        loss="soft_l1",
        max_nfev=10000,
    )
    return results.x
