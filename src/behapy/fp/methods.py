"""The normalisation methods behind one registry.

``METHODS`` maps the name of each method (``"joint"``,
``"sequential"``, ``"debleach"``, ``"detrend"``) to a ``Method``, which
says whether the method needs a control channel, which rule sets the
zero of its dF/F, which settings it takes, and how to run it on arrays.
``behapy.fp.normalise`` looks the method of a signal channel up here.

Every ``run`` has the same signature and returns a ``MethodResult``:
the columns by role, and what the method knows of the fit record. The
fit record of a signal channel has the same six keys for every method::

    {
      "method": "joint",                      the key in METHODS
      "zero_level": "reference",              the rule that sets the zero of dF/F
      "channels": {"signal": ..., "control": ..., "control_type": ...},
      "settings": {...},                      every setting of the method, as used
      "baselines": {"signal": {...}, "control": {...}},
      "diagnostics": {...}
    }

``run`` fills in all but ``channels``, which ``normalise`` adds: a
method works on arrays and does not know the names of its channels.
Everything in a record is written by ``json`` and read back without a
change.

=============  ==========  ==============  ==========================================  =========================
method         settings    baselines       diagnostics                                 zero of dF/F
=============  ==========  ==============  ==========================================  =========================
``joint``      the ten of  signal and      ``steps``, ``reference``,                   ``reference``: dF/F
               Joint-      control: a1,    ``control_ranges``, ``optimiser``           averages 0 over the
               Settings    a2, b1, b2                                                  reference
``sequential`` none        signal and      ``const``, ``slope``                        ``regression``: dF/F is
                           control: a1,                                                the residual of the
                           a2, b1, b2,                                                 robust regression
                           scale
``debleach``   none        signal: a1,     none                                        ``mean``: dF/F averages 0
                           a2, b1, b2,                                                 over the valid samples
                           scale
``detrend``    the five    none            none                                        ``highpass``: the local
               of Detrend-                                                             mean on the time scale of
               Settings                                                                the high-pass filter
=============  ==========  ==============  ==========================================  =========================

The baseline parameters are two amplitudes (``a1``, ``a2``), the fast
time constant (``b1``) and the excess of the slow one (``b2``), in s.
For ``sequential`` and ``debleach`` the baseline of a channel is
``scale * (1 + a1 exp(-u / b1) + a2 exp(-u / (b1 + b2)))`` with ``u``
the seconds since the first valid sample of that channel; the
parameters of the joint fit count time from the first sample of the
recording.

``steps`` of the joint fit holds ``transitions`` (the free steps of the
levels fit at detected transitions: ``start``, ``end`` in s and
``step``, the fitted step of the sensor level relative to the control
as a fraction), ``gap_steps`` (the steps at rejected intervals that stay
in dF/F, of the kind ``"keep"``) and ``instrument_steps`` (the steps
that go into both baselines): each with ``time`` (s), ``start`` and
``end`` (the last valid sample before the rejected interval and the
first after it, s; both ``time`` where nothing is rejected),
``marked`` (whether the rejections file gave its kind), ``step`` and
``control_step`` (fractions: the steps of the sensor and the control
level; for an instrument step, and a kept step merged with one, the
steps the baselines take there; ``step`` is None for a kept step
inside a detected transition) and ``relative_step`` (the step of the
sensor relative to the control: what a kept step leaves in dF/F, and
what an instrument step takes out of it). ``large_steps`` lists the
times of the instrument steps whose ``relative_step`` is more than
``behapy.fp.steps.LARGE_STEP``, which a warning names. Then ``pruned``
(``start``, ``end``, ``step``), ``n_detected`` and ``n_edge``
(transitions detected, and dropped or merged by the edge rule). ``reference`` is the zero level (``rule``,
``start``, ``end``, ``kept_s``, ``short``, ``fallback``, ``c_ref``,
...), ``control_ranges`` the output of fit_control_ranges, and
``optimiser`` holds ``status``, ``cost`` and ``nfev`` (number of
evaluations) of the levels fit and ``stage1_cost`` of the changes fit.
``const`` and ``slope`` of the sequential fit are those of its
regression: ``dff = signal / baseline - (const + slope * control /
baseline)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from .detrend import DETREND_METHOD, DETREND_ZERO_LEVEL, detrend_arrays
from .joint import (
    JOINT_METHOD,
    JOINT_ZERO_LEVEL,
    _json_safe,
    _steps_summary,
    _validate,
    joint_fit_arrays,
)
from .sequential import (
    DEBLEACH_METHOD,
    DEBLEACH_ZERO_LEVEL,
    SEQUENTIAL_METHOD,
    SEQUENTIAL_ZERO_LEVEL,
    _baseline_params,
    _fit_channel,
    _sequential,
)
from .settings import DetrendSettings, JointSettings

Names = Optional[Tuple[str, str]]


@dataclass
class MethodResult:
    """What a method returns for one signal channel.

    Attributes:
        columns: The columns of the method by role, each a float64 array
            as long as the channel, in the order in which ``normalise``
            writes them. The roles: ``dff`` (dF/F as a fraction),
            ``baseline`` and ``control_baseline`` (the fitted baselines
            of the signal and of the control, in raw units),
            ``control_ratio`` (the control ratio that the joint fit
            divided the signal by), ``highpass`` and ``lowpass`` (the
            filtered channel of ``detrend``, in raw units).
        record: The fit record without ``channels``: ``method``,
            ``zero_level``, ``settings``, ``baselines`` and
            ``diagnostics`` (see the module docstring).
    """

    columns: dict[str, np.ndarray]
    record: dict


@dataclass(frozen=True)
class Method:
    """One normalisation method.

    Attributes:
        name: The key in ``METHODS`` and the value of ``method`` in the
            fit record.
        needs_control: Whether the method needs a control channel. A
            method that does cannot normalise a signal without a
            reference.
        zero_level: The rule that sets the zero of dF/F, the value of
            ``zero_level`` in the fit record.
        settings: The class of the settings of the method
            (``JointSettings``, ``DetrendSettings``), or None for a
            method without settings.
        run: ``run(t, F, F_control, fs, settings, *, names=None,
            interval_steps=())`` returns a MethodResult. ``t`` is the time of each sample in
            seconds, ``F`` and ``F_control`` the samples of the signal
            and of the control (NaN marks a rejected sample;
            ``F_control`` is None for a method without a control), all
            one-dimensional float64 arrays of one length; ``fs`` is the
            sampling rate in Hz; ``settings`` is an instance of
            ``settings``, or None for its defaults; ``names`` is a pair
            of texts for the signal and the control that is used in
            error messages only (None: "the sensor channel" and so on);
            ``interval_steps`` are the rejected intervals with the kind
            of their step, ``(start, end, kind)``, which only ``joint``
            uses.
    """

    name: str
    needs_control: bool
    zero_level: str
    settings: type | None
    run: Callable[..., MethodResult]


def _arrays(*arrays):
    return tuple(None if a is None else np.asarray(a, dtype=np.float64) for a in arrays)


def _need_control(method: str, F_control) -> None:
    if F_control is None:
        raise ValueError(f"The method '{method}' needs a control channel.")


def _run_joint(t, F, F_control, fs, settings=None, *, names: Names = None, interval_steps=()) -> MethodResult:
    """The step-aware joint fit (joint_fit_arrays) as a method."""
    _need_control(JOINT_METHOD, F_control)
    if fs is None:
        raise ValueError("The method 'joint' needs the sampling rate fs.")
    settings = JointSettings() if settings is None else settings
    t, F, F_control = _arrays(t, F, F_control)
    if names is not None:
        # checked here as well so that the messages name the channels
        _validate(t, F, F_control, tuple(names))
    window = settings.reference_window
    fit = joint_fit_arrays(
        t,
        F,
        F_control,
        fs,
        interval_steps=tuple(interval_steps),
        reference_window=None if window is None else tuple(window),
        inverted_sensor=settings.inverted_sensor,
        min_step=settings.min_step,
        n_starts=settings.n_starts,
        seed=settings.seed,
        control_ranges=settings.control_ranges,
        control_min_samples=settings.control_min_samples,
        control_max_coefficient=settings.control_max_coefficient,
        gap_step_s=settings.gap_step_s,
        gap_step_kind=settings.gap_step_kind,
    )
    diag = fit.diagnostics
    parameters = ("a1", "a2", "b1", "b2")
    record = _json_safe(
        {
            "method": JOINT_METHOD,
            "zero_level": JOINT_ZERO_LEVEL,
            "settings": settings.to_dict(),
            "baselines": {
                "signal": dict(zip(parameters, fit.params[:4])),
                "control": dict(zip(parameters, fit.params[4:8])),
            },
            "diagnostics": {
                "steps": _steps_summary(fit),
                "reference": fit.reference,
                "control_ranges": fit.control_ranges,
                "optimiser": {
                    "status": diag["status"],
                    "cost": diag["cost"],
                    "nfev": diag["nfev"],
                    "stage1_cost": diag["stage1_cost"],
                },
            },
        }
    )
    columns = {
        "dff": fit.dff,
        "baseline": fit.Pa,
        "control_baseline": fit.Pb,
        "control_ratio": fit.control_ratio,
    }
    return MethodResult(columns=columns, record=record)


def _run_sequential(t, F, F_control, fs=None, settings=None, *, names: Names = None,
                    interval_steps=()) -> MethodResult:
    """The sequential fit (sequential_fit_arrays) as a method; it has no settings."""
    _need_control(SEQUENTIAL_METHOD, F_control)
    t, F, F_control = _arrays(t, F, F_control)
    if names is None:
        names = ("the sensor channel", "the control channel")
    fit = _sequential(t, F, F_control, tuple(names))
    record = {
        "method": SEQUENTIAL_METHOD,
        "zero_level": SEQUENTIAL_ZERO_LEVEL,
        "settings": {},
        "baselines": {
            "signal": _baseline_params(fit.params_a, fit.scale_a),
            "control": _baseline_params(fit.params_b, fit.scale_b),
        },
        "diagnostics": {"const": fit.const, "slope": fit.slope},
    }
    columns = {"dff": fit.dff, "baseline": fit.Pa, "control_baseline": fit.Pb}
    return MethodResult(columns=columns, record=record)


def _run_debleach(t, F, F_control=None, fs=None, settings=None, *, names: Names = None,
                  interval_steps=()) -> MethodResult:
    """The single-channel fit (debleach_arrays) as a method; it has no settings
    and does not use a control."""
    t, F = _arrays(t, F)
    fit = _fit_channel(t, F, "the channel" if names is None else names[0])
    record = {
        "method": DEBLEACH_METHOD,
        "zero_level": DEBLEACH_ZERO_LEVEL,
        "settings": {},
        "baselines": {"signal": _baseline_params(fit.params, fit.scale)},
        "diagnostics": {},
    }
    return MethodResult(columns={"dff": fit.dff, "baseline": fit.P}, record=record)


def _run_detrend(t, F, F_control=None, fs=None, settings=None, *, names: Names = None,
                  interval_steps=()) -> MethodResult:
    """The high-pass filter (detrend_arrays) as a method; it uses neither the
    times nor a control."""
    settings = DetrendSettings() if settings is None else settings
    if fs is None:
        raise ValueError("The method 'detrend' needs the sampling rate fs.")
    (F,) = _arrays(F)
    fit = detrend_arrays(F, fs, **settings.to_dict())
    record = _json_safe(
        {
            "method": DETREND_METHOD,
            "zero_level": DETREND_ZERO_LEVEL,
            "settings": settings.to_dict(),
            "baselines": {},
            "diagnostics": {},
        }
    )
    columns = {"highpass": fit.fhp, "lowpass": fit.flp, "dff": fit.dff}
    return MethodResult(columns=columns, record=record)


METHODS: dict[str, Method] = {
    m.name: m
    for m in (
        Method(JOINT_METHOD, True, JOINT_ZERO_LEVEL, JointSettings, _run_joint),
        Method(SEQUENTIAL_METHOD, True, SEQUENTIAL_ZERO_LEVEL, None, _run_sequential),
        Method(DEBLEACH_METHOD, False, DEBLEACH_ZERO_LEVEL, None, _run_debleach),
        Method(DETREND_METHOD, False, DETREND_ZERO_LEVEL, DetrendSettings, _run_detrend),
    )
}
