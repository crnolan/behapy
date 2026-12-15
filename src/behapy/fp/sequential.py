"""Single-channel debleaching and the sequential fit of sensor on control.

Both fit a double exponential through all valid samples of a channel
(``behapy.fp.baseline.fit_dblexp``). Rejected samples are dropped before
the fit and time is counted from the first valid sample of the channel,
so a recording that starts with a rejected interval gives the same
result as the same recording cut at its first valid sample. The baseline
``P`` is scaled so that ``mean(F / P) = 1`` over the valid samples.

Single channel (``debleach``)::

    dff = F / P - 1

so dF/F averages 0 over the valid samples.

Sequential fit: with ``Pa`` and ``Pb`` the baselines of sensor and
control, a robust regression (``statsmodels`` ``RLM``, Huber norm) of
``Fa / Pa`` on a constant and ``Fb / Pb`` over the samples valid in both
channels gives ``const`` and ``slope``, and ::

    dff = Fa / Pa - (const + slope * Fb / Pb)

dF/F is the residual of that regression, so its mean is close to 0 but
not exactly 0.

The baseline is reproducible across machines only to about 1e-4 of its
value (see ``fit_dblexp``), and dF/F follows it.
"""
from dataclasses import dataclass
from typing import Tuple
import logging
import numpy as np
import statsmodels.api as sm
from .baseline import _check_positive, dblexp, fit_dblexp


logger = logging.getLogger(__name__)

# Values of "method" and of "zero_level" in the fit record
DEBLEACH_METHOD = "debleach"
DEBLEACH_ZERO_LEVEL = "mean"
SEQUENTIAL_METHOD = "sequential"
SEQUENTIAL_ZERO_LEVEL = "regression"


@dataclass
class DebleachFit:
    """Result of debleach_arrays.

    Attributes:
        dff: dF/F, ``F / P - 1``, one value per sample; NaN at rejected
            samples. It averages 0 over the valid samples.
        P: Baseline in raw units, scaled so that ``mean(F / P) = 1``;
            NaN at rejected samples.
        params: ``(a1, a2, tau_base, tau_offset)`` of the baseline
            shape: two amplitudes, the fast time constant and the excess
            of the slow one, in seconds.
        scale: Factor between shape and baseline:
            ``P = scale * dblexp(t - t0, *params)``, with ``t0`` the
            time of the first valid sample.
    """

    dff: np.ndarray
    P: np.ndarray
    params: np.ndarray
    scale: float


@dataclass
class SequentialFit:
    """Result of sequential_fit_arrays.

    Attributes:
        dff: dF/F of the sensor,
            ``Fa / Pa - (const + slope * Fb / Pb)``, one value per
            sample; NaN where either channel is rejected.
        Pa: Sensor baseline in raw units, scaled so that
            ``mean(Fa / Pa) = 1``; NaN at rejected sensor samples.
        Pb: Control baseline in raw units, scaled so that
            ``mean(Fb / Pb) = 1``; NaN at rejected control samples.
        const: Constant of the robust regression of ``Fa / Pa`` on
            ``Fb / Pb``.
        slope: Coefficient of ``Fb / Pb`` in that regression.
        params_a: ``(a1, a2, tau_base, tau_offset)`` of the sensor
            baseline shape (see DebleachFit).
        params_b: The same of the control baseline shape.
        scale_a: Factor between shape and baseline of the sensor.
        scale_b: Factor between shape and baseline of the control.
    """

    dff: np.ndarray
    Pa: np.ndarray
    Pb: np.ndarray
    const: float
    slope: float
    params_a: np.ndarray
    params_b: np.ndarray
    scale_a: float
    scale_b: float


def _fit_channel(t: np.ndarray, F: np.ndarray, name: str) -> DebleachFit:
    """debleach_arrays for float64 arrays, with the channel named in errors."""
    if not (t.ndim == F.ndim == 1 and t.shape == F.shape):
        raise ValueError(
            f"t and {name} must be one-dimensional and of the same length "
            f"(their shapes are {t.shape} and {F.shape})."
        )
    _check_positive(F, name, t)
    ok = ~np.isnan(F)
    tv = t[ok] - t[ok][0]
    if not tv.max() > 50:
        raise ValueError(
            f"The valid samples of {name} span {float(tv.max()):.4g} s; the "
            "double-exponential baseline needs more than 50 s. The detrend "
            "method needs more than three times as many samples as its "
            "filters have taps ('detrend.hp_numtaps', 'detrend.lp_numtaps'): "
            "more than 3003 with the default 1001 taps."
        )
    params = fit_dblexp(tv, F[ok], name)
    shape = dblexp(tv, *params)
    scale = float(np.mean(F[ok] / shape))
    P = np.full(F.shape, np.nan)
    P[ok] = shape * scale
    return DebleachFit(dff=F / P - 1.0, P=P, params=params, scale=scale)


def debleach_arrays(t: np.ndarray, F: np.ndarray) -> DebleachFit:
    """Double-exponential baseline through all valid samples of one channel.

    Rejected samples are dropped before the fit, and time is counted
    from the first valid sample. The baseline is scaled so that
    ``mean(F / P) = 1`` over the valid samples, and ``dff = F / P - 1``.

    Args:
        t: Time of each sample in seconds.
        F: Fluorescence samples, positive; NaN marks a rejected sample.

    Returns:
        A DebleachFit.

    Raises:
        ValueError: If the arrays differ in shape, no sample is valid, a
            valid sample is zero or negative, the channel is constant,
            or the valid samples span 50 s or less.
    """
    t = np.asarray(t, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    return _fit_channel(t, F, "the channel")


def _sequential(
    t: np.ndarray, Fa: np.ndarray, Fb: np.ndarray, names: Tuple[str, str]
) -> SequentialFit:
    """sequential_fit_arrays, with the channels named in errors."""
    t, Fa, Fb = (np.asarray(v, dtype=np.float64) for v in (t, Fa, Fb))
    a = _fit_channel(t, Fa, names[0])
    b = _fit_channel(t, Fb, names[1])
    ra = Fa / a.P
    rb = Fb / b.P
    ok = np.isfinite(ra) & np.isfinite(rb)
    if not ok.any():
        raise ValueError(
            f"No sample is valid in both {names[0]} and {names[1]}; the "
            "sequential fit regresses one on the other."
        )
    design = np.column_stack([np.ones(int(ok.sum())), rb[ok]])
    fit = sm.RLM(ra[ok], design).fit()
    const = float(fit.params[0])
    slope = float(fit.params[1])
    return SequentialFit(
        dff=ra - (const + slope * rb),
        Pa=a.P,
        Pb=b.P,
        const=const,
        slope=slope,
        params_a=a.params,
        params_b=b.params,
        scale_a=a.scale,
        scale_b=b.scale,
    )


def sequential_fit_arrays(
    t: np.ndarray, Fa: np.ndarray, Fb: np.ndarray
) -> SequentialFit:
    """Baseline per channel, then a robust regression of sensor on control.

    Each channel gets the baseline of debleach_arrays, fitted on its own
    valid samples. ``Fa / Pa`` is then regressed on a constant and
    ``Fb / Pb`` over the samples valid in both channels, with
    ``statsmodels`` ``RLM`` and its default (Huber) norm, and
    ``dff = Fa / Pa - (const + slope * Fb / Pb)``.

    Args:
        t: Time of each sample in seconds.
        Fa: Sensor samples, positive; NaN marks a rejected sample.
        Fb: Control samples, positive; NaN marks a rejected sample.

    Returns:
        A SequentialFit.

    Raises:
        ValueError: If the arrays differ in shape, a channel has no
            valid sample, a zero or negative one, is constant or has
            valid samples spanning 50 s or less, or no sample is valid
            in both channels.
    """
    return _sequential(t, Fa, Fb, ("the sensor channel", "the control channel"))


def _baseline_params(params: np.ndarray, scale: float) -> dict:
    """Baseline parameters of one channel as plain floats, for fit_params."""
    out = dict(zip(("a1", "a2", "b1", "b2"), (float(p) for p in params)))
    out["scale"] = float(scale)
    return out
