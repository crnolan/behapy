"""Joint fit of the sensor and control channels: step-aware baselines,
zero level, control coefficient per frequency range and dF/F."""
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple
import logging
import math
import numpy as np
from . import steps
from .control import (
    CONTROL_RANGES,
    CONTROL_MIN_SAMPLES,
    CONTROL_MAX_COEFFICIENT,
    fit_control_ranges,
)
from .steps import GAP_STEP_KINDS, MIN_STEP, N_STARTS


logger = logging.getLogger(__name__)

# 30 s bins the changes fit needs: two changes between adjacent bins
MIN_CHANGE_BINS = 3
# Value of "method" and of "zero_level" in the fit record
JOINT_METHOD = "joint"
JOINT_ZERO_LEVEL = "reference"


@dataclass
class JointFit:
    """Result of joint_fit_arrays.

    Attributes:
        dff: dF/F of the sensor, one value per sample; NaN where either
            channel is rejected. It averages about 0 over the reference.
        Pa: Sensor baseline at the zero level, in raw units:
            ``1 + dff = Fa / (Pa * control_ratio)``.
        Pb: Control baseline in raw units, scaled so that
            ``mean(Fb / Pb) = 1``.
        control_ratio: The control ratio the sensor was divided by (1 on
            average), with the coefficient fitted per frequency range.
        params: The 8 baseline parameters, ``(a1, a2, tau_base,
            tau_offset)`` of the sensor then of the control.
        transitions: Detected transitions after the edge rule and
            pruning, ``(start, end)`` in seconds.
        pruned: Pruned transitions, ``(start, end, step)``: times in
            seconds, the step as a fraction of the level.
        n_detected: Number of transitions detected.
        n_edge: Number of those dropped or merged by the edge rule.
        gap_steps: Times in seconds of the steps given to rejected
            intervals that stay in dF/F (of the kind ``"keep"``).
        instrument_steps: Times in seconds of the instrument steps: the
            steps given to rejected intervals of the kind
            ``"instrument"``, and to marked intervals where nothing is
            rejected. Both baselines step there.
        large_steps: The instrument steps that take more than
            ``behapy.fp.steps.LARGE_STEP`` of the level out of dF/F,
            ``(time, step)``: time in s, the step of the sensor relative
            to the control as a fraction.
        reference: The zero level: ``rule``, ``start``, ``end``,
            ``kept_s``, ``short``, ``fallback``, ``c_ref`` and others
            (see ``behapy.fp.steps.reference_level``).
        control_ranges: The dict fit_control_ranges returns.
        diagnostics: The diagnostics of ``behapy.fp.steps.fit_baselines``
            (step sizes ``h`` and ``hb``, cost, optimiser status,
            segments).
    """

    dff: np.ndarray
    Pa: np.ndarray
    Pb: np.ndarray
    control_ratio: np.ndarray
    params: np.ndarray
    transitions: list
    pruned: list
    n_detected: int
    n_edge: int
    gap_steps: list
    instrument_steps: list
    large_steps: list
    reference: dict
    control_ranges: dict
    diagnostics: dict


def _validate(
    t: np.ndarray,
    Fa: np.ndarray,
    Fb: np.ndarray,
    names: Tuple[str, str] = ("the sensor channel", "the control channel"),
) -> None:
    """Raise a ValueError that says what to do if the input cannot be fitted.

    Args:
        t: Time of each sample in seconds.
        Fa: Sensor samples; NaN marks a rejected sample.
        Fb: Control samples; NaN marks a rejected sample.
        names: How the two channels are called in the messages.
    """
    if not (t.ndim == Fa.ndim == Fb.ndim == 1 and t.shape == Fa.shape == Fb.shape):
        raise ValueError(
            "t, Fa and Fb must be one-dimensional and of the same length "
            f"(their shapes are {t.shape}, {Fa.shape} and {Fb.shape})."
        )
    for name, F in zip(names, (Fa, Fb)):
        ok = np.isfinite(F)
        if not ok.any():
            raise ValueError(
                f"No valid samples in {name}. Check the channel and the "
                "rejected intervals."
            )
        bad = F[ok] <= 0
        if bad.any():
            first = t[ok][bad][0]
            raise ValueError(
                f"{int(bad.sum())} sample(s) of {name} are zero or negative "
                f"(minimum {F[ok].min():.4g}, first at t = {first:.2f} s). The "
                "fit needs positive fluorescence; reject the interval(s) that "
                "contain them, for example a signal dropout, and fit again."
            )
    n_bins = steps.bin_channels(t, Fa, Fb, steps.DERIV_BIN_S)["t"].size
    if n_bins < MIN_CHANGE_BINS:
        raise ValueError(
            f"The recording has {n_bins} usable {steps.DERIV_BIN_S:.0f} s "
            f"bin(s); the joint fit needs at least {MIN_CHANGE_BINS}. The "
            "sequential and debleach methods fit recordings whose valid "
            "samples span more than 50 s."
        )


def joint_fit_arrays(
    t: np.ndarray,
    Fa: np.ndarray,
    Fb: np.ndarray,
    fs: float,
    *,
    interval_steps: Iterable[Tuple[float, float, str]] = (),
    reference_window: Optional[Tuple[float, float]] = None,
    inverted_sensor: bool = False,
    x0: Optional[np.ndarray] = None,
    bounds: Optional[np.ndarray] = None,
    min_step: Optional[float] = MIN_STEP,
    n_starts: int = N_STARTS,
    seed: int = 0,
    control_ranges: Optional[Iterable[float]] = CONTROL_RANGES,
    control_min_samples: float = CONTROL_MIN_SAMPLES,
    control_max_coefficient: Optional[float] = CONTROL_MAX_COEFFICIENT,
    gap_step_s: Optional[float] = steps.GAP_STEP_S,
    gap_step_kind: str = GAP_STEP_KINDS[0],
) -> JointFit:
    """Step-aware joint fit of a sensor and a control channel.

    The baselines come from ``behapy.fp.steps.fit_baselines`` (see that
    module for the method). With ``Pa`` and ``Pb`` the baselines on the
    samples and ``c_ref`` the fitted log-ratio level of the reference::

        N      = (Fb / Pb) / mean(Fb / Pb)             control ratio
        Pa_abs = Pa * exp(c_ref) * mean(Fb / Pb)       Fa / (Pa_abs N) = 1 at the reference level
        a      = (Fa / Pa_abs) / mean(Fa / Pa_abs) - 1
        N_r    = fit_control_ranges(a, N - 1)          coefficient per frequency range
        dff    = Fa / (Pa_abs N_r) - 1                 (1 - Fa / (Pa_abs N_r) for inverted sensors)

    so dF/F averages about 0 over the reference. ``a`` is normalised by
    its own mean so that the control coefficients do not depend on the
    zero level.

    Args:
        t: Time of each sample in seconds.
        Fa: Sensor samples, positive; NaN marks a rejected sample.
        Fb: Control samples, positive; NaN marks a rejected sample.
        fs: Sampling rate in Hz.
        interval_steps: Rejected intervals whose step is of a kind of
            their own, ``(start, end, kind)``: times in seconds, and
            ``"instrument"`` or ``"keep"``. One marked ``"instrument"``
            gets an instrument step at any length; one that holds no
            rejected sample is an instrument step at its midpoint (a
            known change of the instrument where nothing is rejected).
        reference_window: ``(start, end)`` in seconds of the period that
            defines the zero of dF/F. None: the first segment between
            steps with at least 120 s of kept data.
        inverted_sensor: Whether fluorescence falls with the measured
            quantity; dF/F then changes sign.
        x0: Starting values of the 8 baseline parameters,
            ``(a1, a2, tau_base, tau_offset)`` of the sensor then of the
            control. With ``bounds`` it replaces
            ``behapy.fp.steps.starting_point``.
        bounds: Bounds of the 8 parameters, shape ``(8, 2)``.
        min_step: Detected steps smaller than this fraction of the level
            are pruned and the levels fitted again. None or 0: none are.
        n_starts: Both stages of the fit run from the usual start and
            from ``n_starts - 1`` random starts; the solution of lowest
            cost is kept. 1: the usual start only.
        seed: Seed of the ``numpy.random.default_rng`` that draws the
            random starts.
        control_ranges: Edge frequencies in Hz of the ranges in which
            the control coefficient is fitted. None or empty: a
            coefficient of 1 at all frequencies.
        control_min_samples: Minimum number of independent samples per
            range (2 x bandwidth x duration).
        control_max_coefficient: Upper limit of the fitted coefficients;
            None for no limit.
        gap_step_s: Rejected intervals of at least this many seconds get
            a free step. None or 0: none do but those marked
            ``"instrument"``.
        gap_step_kind: What the step of a rejected interval that is not
            marked is: ``"instrument"`` (both baselines step, so dF/F
            does not) or ``"keep"`` (the step of the sensor relative to
            the control stays in dF/F, as a real change of level would).

    Returns:
        A JointFit.

    Raises:
        ValueError: If the arrays differ in shape, a channel has no
            valid sample or a zero or negative one, fewer than three
            30 s bins are usable, ``n_starts`` is not a whole number of
            at least 1, ``min_step`` is negative, no kept data lie in
            ``reference_window``, or a marked interval or
            ``gap_step_kind`` is not valid.
    """
    t, Fa, Fb = (np.asarray(v, float) for v in (t, Fa, Fb))
    _validate(t, Fa, Fb)
    if isinstance(n_starts, bool) or int(n_starts) != n_starts or n_starts < 1:
        raise ValueError(
            f"n_starts must be a whole number of at least 1, not {n_starts!r}."
        )
    if min_step is not None and min_step < 0:
        raise ValueError(f"min_step must be None or at least 0, not {min_step!r}.")
    interval_steps = steps.check_interval_steps(interval_steps)
    if x0 is None or bounds is None:
        x0_, bounds_ = steps.starting_point(t, Fa, Fb)
        x0 = x0_ if x0 is None else x0
        bounds = bounds_ if bounds is None else bounds
    x, transitions, diag = steps.fit_baselines(
        t,
        Fa,
        Fb,
        fs,
        interval_steps=interval_steps,
        x0=np.asarray(x0, float),
        bounds=np.asarray(bounds, float),
        gap_step_s=gap_step_s,
        gap_step_kind=gap_step_kind,
        reference_window=reference_window,
        min_step=min_step,
        n_starts=int(n_starts),
        seed=seed,
    )
    reference = diag["reference"]
    if reference["short"]:
        logger.warning(
            f"The reference of the zero level ({reference['start']:.1f} to "
            f"{reference['end']:.1f} s) holds {reference['kept_s']:.0f} s of "
            f"data, less than {steps.MIN_REF_S:.0f} s. dF/F is still set to "
            "average 0 there, but its zero then follows the slow activity of "
            "that period more closely."
        )
    large = steps.large_steps(diag)
    spans = {g["time"]: (g["start"], g["end"]) for g in diag["interval_steps"]}
    for s, v in large:
        start, end = spans[s]
        where = (
            f"at {s:.1f} s" if start == end else
            f"at {s:.1f} s (across the rejected interval from {start:.1f} to {end:.1f} s)"
        )
        logger.warning(
            f"The instrument step {where} takes a step of {v:+.1%} of the sensor, relative to "
            "the control, out of dF/F. If the level really changed there, as after an injection, "
            "mark that rejected interval 'keep'."
        )
    Pa, Pb = steps.baselines(x, t, diag)
    FbF = Fb / Pb
    m = float(np.nanmean(FbF))
    N = FbF / m
    Pa_abs = Pa * np.exp(reference["c_ref"]) * m
    a = Fa / Pa_abs
    a = a / np.nanmean(a) - 1.0
    Nr, info = fit_control_ranges(
        a,
        N - 1.0,
        fs,
        edges=control_ranges,
        min_samples=control_min_samples,
        max_coefficient=control_max_coefficient,
    )
    FF = Fa / (Pa_abs * Nr)
    dff = 1.0 - FF if inverted_sensor else FF - 1.0
    dff[~(np.isfinite(Fa) & np.isfinite(Fb))] = np.nan
    return JointFit(
        dff=dff,
        Pa=Pa_abs,
        Pb=Pb * m,
        control_ratio=np.asarray(Nr, float),
        params=np.asarray(x, float),
        transitions=[(float(a_), float(b_)) for a_, b_ in transitions],
        pruned=[(float(a_), float(b_), float(s_)) for a_, b_, s_ in diag["pruned"]],
        n_detected=int(diag["n_detected"]),
        n_edge=int(diag["n_edge"]),
        gap_steps=[float(s) for s in diag["gap_steps"]],
        instrument_steps=[float(s) for s in diag["instrument_steps"]],
        large_steps=[(float(s), float(v)) for s, v in large],
        reference=reference,
        control_ranges=info,
        diagnostics=diag,
    )


def _fraction(h) -> Optional[float]:
    """Step of ``h`` log units as a fraction of the level; None if not fitted."""
    return float(np.expm1(h)) if h is not None and np.isfinite(h) else None


def _json_safe(value):
    """Copy of ``value`` that ``json.dump`` writes and reads back unchanged:
    numpy scalars and arrays become Python numbers and lists, tuples lists,
    and NaN or infinite numbers None."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def _steps_summary(fit: JointFit) -> dict:
    """The steps of a joint fit, for ``fit_params["steps"]``."""
    diag = fit.diagnostics
    in_baselines = steps._in_baselines(diag)
    fitted = list(zip(diag["transitions_with_fixed"], diag["h"], in_baselines))
    own_step = {round(a, 9): h for (a, b), h, _ in fitted if a == b}
    # by time; a time given twice has the sum of its steps (one of them 0)
    control_step = {}
    for s, v in zip(diag["fixed_steps"], diag["hb"]):
        control_step[s] = control_step.get(s, 0.0) + v
    # the sensor step that the baselines take at each fixed step in them;
    # None in a transition whose step is not fitted
    unfitted = [(a, b) for (a, b), h, holds in fitted if holds and not np.isfinite(h)]
    sensor_step = {}
    for s, va, _ in steps.baseline_steps(diag):
        if any(a - 1e-9 <= s <= b + 1e-9 for a, b in unfitted):
            sensor_step[s] = None
        elif sensor_step.get(s, 0.0) is not None:
            sensor_step[s] = sensor_step.get(s, 0.0) + va
    relative = steps.relative_steps(diag)
    info = {g["time"]: g for g in diag["interval_steps"]}

    def control_in(a, b):
        # the control steps of the fixed steps in a transition: what stays
        # in dF/F is its step relative to them
        return sum(v for s, v in control_step.items() if a - 1e-9 <= s <= b + 1e-9)

    def fixed(times, instrument):
        out = []
        for s in times:
            step = sensor_step[s] if s in sensor_step else own_step.get(round(s, 9))
            hb = control_step.get(s)
            if instrument:
                rel = relative.get(s)
            else:
                rel = _fraction(step - hb) if step is not None and hb is not None else None
            g = info.get(s, {})
            out.append({
                "time": s,
                "start": g.get("start", s),
                "end": g.get("end", s),
                "marked": bool(g.get("marked", False)),
                "step": _fraction(step),
                "control_step": _fraction(hb),
                "relative_step": rel,
            })
        return out

    return {
        "transitions": [
            {"start": a, "end": b, "step": _fraction(h - control_in(a, b))}
            for (a, b), h, holds in fitted
            if a < b and not holds
        ],
        "gap_steps": fixed(diag["gap_steps"], False),
        "instrument_steps": fixed(diag["instrument_steps"], True),
        "large_steps": [s for s, _ in fit.large_steps],
        "pruned": [{"start": a, "end": b, "step": s} for a, b, s in fit.pruned],
        "n_detected": fit.n_detected,
        "n_edge": fit.n_edge,
    }
