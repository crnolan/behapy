"""What a preview of a normalised recording draws, without drawing it.

The dashboard (``behapy.visuals``) and the desktop app draw a
``Preprocessed`` as the same panels, top to bottom: the raw signal and
its baseline with the raw control and its baseline (and the low-pass
filter of ``detrend``), the high-pass filtered signal, the control
ratio, dF/F and z. A panel without a curve is left out. For a signal
fitted with ``joint``, the panels of the raw signal and of dF/F also
draw what the fit found (``joint_marks``): the reference segment, the
transitions, the steps it gave the rejected intervals, and those of
them that take a large step out of dF/F.

Both front ends take the panels, the curves, the marks and the words of
their legends from here, so that they cannot draw a recording
differently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from behapy import fp
from behapy.containers import Preprocessed

__all__ = [
    "Curve",
    "DASHED",
    "FIT_MARKS",
    "MARKED_PANELS",
    "MARK_STYLES",
    "METHOD_QUANTITIES",
    "PANELS",
    "Panel",
    "QUANTITY_LABELS",
    "TRACE_MARKS",
    "joint_marks",
    "panel_curves",
    "panels_for",
    "quantity_curve",
]


@dataclass(frozen=True)
class Panel:
    """One panel of a normalised recording.

    Attributes:
        name: Its name; also the name of its value axis in the dashboard.
        label: The label of its value axis.
        quantities: The quantities that it draws, in order.
    """

    name: str
    label: str
    quantities: tuple


PANELS = (
    Panel("F", "F", ("raw", "baseline", "control_raw", "control_baseline", "lowpass")),
    Panel("highpass", "High-pass F", ("highpass",)),
    Panel("control_ratio", "Control ratio", ("control_ratio",)),
    Panel("dff", "dF/F", ("dff",)),
    Panel("z", "z", ("z",)),
)
# The panels that show what a joint fit found
MARKED_PANELS = ("F", "dff")

# How a quantity is named in a legend
QUANTITY_LABELS = {
    "raw": "raw",
    "baseline": "baseline",
    "control_raw": "raw",
    "control_baseline": "baseline",
    "lowpass": "low-pass",
    "highpass": "high-pass",
    "control_ratio": "control ratio",
    "dff": "dF/F",
    "z": "z",
}
# The quantities drawn dashed
DASHED = ("baseline", "control_baseline", "lowpass")

# The quantities that each method stores besides raw, control_raw and dff
# (behapy.fp.normalise); a test checks them against what it stores.
METHOD_QUANTITIES = {
    "joint": ("baseline", "control_baseline", "control_ratio"),
    "sequential": ("baseline", "control_baseline"),
    "debleach": ("baseline",),
    "detrend": ("highpass", "lowpass"),
}


@dataclass(frozen=True, eq=False)
class Curve:
    """One curve of a panel.

    Attributes:
        signal: The signal.
        quantity: The quantity (a name of ``QUANTITY_LABELS``).
        channel: The channel whose colour it takes: the control channel
            for ``control_raw`` and ``control_baseline``, the signal
            otherwise.
        label: What a legend calls it.
        dashed: Whether it is drawn dashed.
        time: The time of each sample in seconds.
        values: Its values, NaN at rejected samples.
    """

    signal: str
    quantity: str
    channel: str
    label: str
    dashed: bool
    time: np.ndarray
    values: np.ndarray


def quantity_curve(pre: Preprocessed, signal: str, quantity: str) -> Curve | None:
    """The curve of one quantity of one signal; None if the signal has none.

    ``z`` is ``Preprocessed.z``; every other quantity is a stored column.
    The quantities of the control (``control_raw``, ``control_baseline``)
    are named and coloured by the control channel.
    """
    if quantity == "z":
        series = pre.z(signal)
    else:
        frame = pre[signal]
        if quantity not in frame:
            return None
        series = frame[quantity]
    channel = signal
    label = f"{signal} {QUANTITY_LABELS[quantity]}"
    if quantity.startswith("control_") and quantity != "control_ratio":
        channel = pre.references.get(signal) or signal
        label = f"{channel} {QUANTITY_LABELS[quantity]} (control of {signal})"
    return Curve(
        signal=signal,
        quantity=quantity,
        channel=channel,
        label=label,
        dashed=quantity in DASHED,
        time=fp.index_seconds(series.index),
        values=np.asarray(series.to_numpy(), dtype=np.float64),
    )


def panel_curves(pre: Preprocessed) -> list:
    """The panels of a normalised recording and their curves.

    Returns:
        ``(panel, curves)`` for each panel of ``PANELS`` that has a
        curve, top to bottom; the curves signal by signal, each in the
        order of the panel's quantities.
    """
    panels = []
    for panel in PANELS:
        curves = [
            curve
            for signal in pre.signals
            for quantity in panel.quantities
            if (curve := quantity_curve(pre, signal, quantity)) is not None
        ]
        if curves:
            panels.append((panel, curves))
    return panels


def panels_for(methods=None) -> tuple:
    """The panels that a recording normalised with ``methods`` fills.

    Args:
        methods: Names of methods; None, or a name that is not in
            ``METHOD_QUANTITIES``: every panel.
    """
    if methods is None or any(m not in METHOD_QUANTITIES for m in methods):
        return PANELS
    quantities = {"raw", "dff", "z"}.union(*(METHOD_QUANTITIES[m] for m in methods))
    return tuple(p for p in PANELS if quantities.intersection(p.quantities))


def joint_marks(fit: dict) -> dict | None:
    """What a preview draws of the fit record of a signal.

    Args:
        fit: The fit record of one signal (``Preprocessed.fits[signal]``).

    Returns:
        None when the method is not ``joint``. Otherwise a dict:
        ``reference``, ``(start, end)`` in s of the reference segment of
        the fit (``diagnostics.reference``), or None; ``transitions``,
        the ``(start, end)`` of each detected transition; ``gap_steps``
        (kept steps) and ``instrument_steps``, the time of each step;
        ``large_steps``, the times of the instrument steps that take
        more than ``fp.steps.LARGE_STEP`` of the sensor, relative to the
        control, out of dF/F (``diagnostics.steps``).
    """
    if fit.get("method") != "joint":
        return None
    diagnostics = fit.get("diagnostics") or {}
    steps = diagnostics.get("steps") or {}
    reference = diagnostics.get("reference") or {}
    start, end = reference.get("start"), reference.get("end")
    return {
        "reference": (start, end) if start is not None and end is not None else None,
        "transitions": [(t["start"], t["end"]) for t in steps.get("transitions", [])],
        "gap_steps": [s["time"] for s in steps.get("gap_steps", [])],
        "instrument_steps": [s["time"] for s in steps.get("instrument_steps", [])],
        "large_steps": list(steps.get("large_steps", [])),
    }


# How each kind of mark is drawn, by its group, and what the legends call
# it: a band (``line`` False) with its opacity, or a vertical line with
# its dash. The colours are CSS names. The trace draws TRACE_MARKS; the
# panels of a joint fit draw FIT_MARKS.
MARK_STYLES = {
    "Rejected": {"line": False, "color": "pink", "alpha": 0.6,
                 "label": "rejected interval"},
    "Instrument": {"line": False, "color": "red", "alpha": 0.45,
                   "label": "rejected interval marked 'instrument': its step is taken "
                            "out of dF/F"},
    "Keep": {"line": False, "color": "royalblue", "alpha": 0.35,
             "label": "rejected interval marked 'keep': its step stays in dF/F"},
    "Start": {"line": False, "color": "gray", "alpha": 0.35,
              "label": "start rejected by the setting 'Reject at the start'"},
    "Window": {"line": False, "color": "green", "alpha": 0.15,
               "label": "reference window set for this recording"},
    "Reference": {"line": False, "color": "green", "alpha": 0.15,
                  "label": "reference segment: its level is dF/F = 0"},
    "Transitions": {"line": False, "color": "orange", "alpha": 0.3,
                    "label": "transition: a change of the sensor level that the fit found"},
    "Instrument_steps": {"line": True, "color": "red", "dash": "dotted",
                         "label": "instrument step at a rejected interval: out of dF/F"},
    "Gap_steps": {"line": True, "color": "royalblue", "dash": "dotted",
                  "label": "kept step at a rejected interval: in dF/F"},
    "Large_steps": {"line": True, "color": "red", "dash": "dashed",
                    "label": f"instrument step that takes more than {fp.steps.LARGE_STEP:.0%} "
                             "out of dF/F: if the level really changed there, mark it 'keep'"},
}
TRACE_MARKS = ("Rejected", "Instrument", "Keep", "Start", "Window")
FIT_MARKS = ("Reference", "Transitions", "Instrument_steps", "Gap_steps", "Large_steps")

