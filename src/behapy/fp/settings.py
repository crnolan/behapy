"""The settings of the normalisation methods that have any.

``detrend`` and ``joint`` have settings; ``debleach`` and ``sequential``
have none. Each class states the defaults of its method once: the
constants of ``behapy.fp.detrend`` are taken from DetrendSettings, and
the defaults of JointSettings are the constants of ``behapy.fp.steps``
and ``behapy.fp.control``. ``behapy.config.PreprocessConfig`` holds one
instance of each, and ``behapy.config`` re-exports both classes.

An instance is not checked when it is made. The values that a config
file or a dict gives are checked by ``PreprocessConfig.from_dict``, and
their ranges by the array functions that use them.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

from .control import CONTROL_MAX_COEFFICIENT, CONTROL_MIN_SAMPLES, CONTROL_RANGES
from .steps import GAP_STEP_KINDS, GAP_STEP_S, MIN_STEP, N_STARTS


def _as_dict(settings) -> dict:
    """The fields of a settings object by name, with a list for every tuple."""
    out = {}
    for f in fields(settings):
        value = getattr(settings, f.name)
        out[f.name] = list(value) if isinstance(value, (tuple, list)) else value
    return out


@dataclass
class DetrendSettings:
    """Settings of the method ``detrend`` (``behapy.fp.detrend_arrays``).

    Attributes:
        hp_numtaps: Length of the high-pass filter in samples (odd).
        hp_cutoff: Cutoff frequency of the high-pass filter in Hz.
        lp_numtaps: Length of the low-pass filter in samples.
        lp_cutoff: Cutoff frequency of the low-pass filter in Hz.
        scale: True: dF/F is the high-pass filtered channel divided by
            the low-pass filtered channel sample by sample. False: it is
            divided by the mean of the low-pass filtered channel over
            the valid samples.
    """

    hp_numtaps: int = 1001
    hp_cutoff: float = 0.05
    lp_numtaps: int = 1001
    lp_cutoff: float = 1.0
    scale: bool = True

    def to_dict(self) -> dict:
        """The settings by name, as a config file holds them."""
        return _as_dict(self)


@dataclass
class JointSettings:
    """Settings of the method ``joint`` (``behapy.fp.joint_fit_arrays``).

    Times are in seconds on the clock of the recording, as the rejected
    intervals are.

    Attributes:
        inverted_sensor: Whether fluorescence falls with the measured
            quantity.
        control_ranges: Edge frequencies in Hz of the ranges in which
            the control coefficient is fitted; the coefficient is 1
            below the first. None or empty: a coefficient of 1 at all
            frequencies.
        control_min_samples: Minimum number of independent samples
            (2 x bandwidth x duration) for a range to get its own
            coefficient.
        control_max_coefficient: Upper limit for the fitted
            coefficients; None: no limit.
        reference_window: ``(start, end)`` in s of the period that
            defines the zero of dF/F; None: the first segment with at
            least 120 s of kept data.
        gap_step_s: Rejected intervals of at least this many seconds get
            a free step; None: none do but those marked ``"instrument"``
            in the rejections file.
        gap_step_kind: What the step of a rejected interval that the
            rejections file does not mark is: ``"instrument"`` (a change
            of the instrument: both baselines step, so dF/F does not) or
            ``"keep"`` (the step of the sensor relative to the control
            stays in dF/F, as a real change of level would).
        min_step: Detected steps smaller than this fraction of the level
            are pruned; None or 0: none are.
        n_starts: Starts of each stage of the fit; 1: the usual start
            only.
        seed: Seed of the generator that draws the random starts.
    """

    inverted_sensor: bool = False
    control_ranges: tuple[float, ...] | None = CONTROL_RANGES
    control_min_samples: float = CONTROL_MIN_SAMPLES
    control_max_coefficient: float | None = CONTROL_MAX_COEFFICIENT
    reference_window: tuple[float, float] | None = None
    gap_step_s: float | None = GAP_STEP_S
    gap_step_kind: str = GAP_STEP_KINDS[0]
    min_step: float | None = MIN_STEP
    n_starts: int = N_STARTS
    seed: int = 0

    def to_dict(self) -> dict:
        """The settings by name, as a config file holds them (lists for tuples)."""
        return _as_dict(self)
