"""The preprocessing dashboard and the viewer of a derivative.

``behapy dashboard <root>`` serves ``PreprocessDashboard`` and ``behapy
view <root> [<derivative>]`` serves ``PreprocessViewer``. Both need the
extra "dashboard": ``pip install "behapy[dashboard]"``.

The dashboard sets what preprocessing takes from a person:

- the rejected intervals of each recording, which it saves with
  ``Dataset.save_rejections`` as they change. A recording without a
  rejections file gets one with what ``fp.find_disconnects`` finds when
  it is first opened; when that raises, the recording gets no file until
  intervals are saved by hand.
- the settings of the project (``etc/preprocess.json``), one widget for
  every key of ``behapy.config.PreprocessConfig`` but
  ``default_derivative``.
- the settings of a recording (``Dataset.save_overrides``): the
  seconds rejected at its start, its reference window and its fixed
  steps.

What it normalises for a recording is what ``Dataset.preprocess`` would
store: the raw recording downsampled, rejected (its rejected intervals
and the first ``reject_start_s`` seconds) and normalised with the
config of the project with the settings of the recording in it. For a
signal fitted with ``joint`` it also draws, from the fit record, the
reference segment of the fit, the detected transitions and the gap and
instrument steps.
"""

from __future__ import annotations

import logging
import math
from dataclasses import astuple

import holoviews as hv
import holoviews.streams as streams
import pandas as pd
import panel as pn
import param
from holoviews import opts
from intervaltree import Interval, IntervalTree

from . import config as _config
from . import fp
from .config import PreprocessConfig
from .containers import Preprocessed, Raw
from .dataset import Dataset, RecordingId

hv.extension("bokeh")
pn.extension("tabulator", loading_spinner="dots")

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Drawing

_CHANNEL_COLORS: dict[str, str] = {}
_CHANNEL_COLOR_CYCLE = iter(list(hv.Cycle("Colorblind").values))


def channel_color(channel: str) -> str:
    """One colour for each channel name, the same in every plot."""
    if channel not in _CHANNEL_COLORS:
        try:
            _CHANNEL_COLORS[channel] = next(_CHANNEL_COLOR_CYCLE)
        except StopIteration:
            _CHANNEL_COLORS[channel] = "black"
    return _CHANNEL_COLORS[channel]


TIME = hv.Dimension("time", label="Time (s)")
# Panel links the axes of the plots of a page that have the same label
# and unit (holoviews keeps them as the tags of a range), and sets them
# to the union of their ranges. The dashboard gives each recording a time
# dimension with a label of its own (PreprocessDashboard.time_dimension),
# so that the trace and the plots of the fit of one recording zoom
# together and those of the last recording do not widen the axes of the
# next, and the value axis of the trace a label of its own, as that of
# the fit has other curves. The plots show the labels below.
TRACE_F = hv.Dimension("trace_F", label="trace F")
_AXIS_LABELS = {"xlabel": TIME.label, "ylabel": "F"}

# The panels of a normalised recording, top to bottom: the dimension of
# its axis, and the quantities that it draws. A panel without a curve is
# left out.
PANELS = (
    (hv.Dimension("F", label="F"),
     ("raw", "baseline", "control_raw", "control_baseline", "lowpass")),
    (hv.Dimension("highpass", label="High-pass F"), ("highpass",)),
    (hv.Dimension("control_ratio", label="Control ratio"), ("control_ratio",)),
    (hv.Dimension("dff", label="dF/F"), ("dff",)),
    (hv.Dimension("z", label="z"), ("z",)),
)
# The panels that show what a joint fit found: that of the raw signal and
# that of dF/F.
_MARKED_PANELS = ("F", "dff")

# How a quantity is named in a legend, and the quantities drawn dashed.
_QUANTITY_LABELS = {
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
_DASHED = ("baseline", "control_baseline", "lowpass")


def raw_curve(raw: Raw, channel: str, time: hv.Dimension = TIME) -> hv.Curve:
    """The curve of one channel of a raw recording."""
    return hv.Curve(
        (fp.index_seconds(raw.data.index), raw.data[channel].to_numpy()),
        kdims=[time],
        vdims=[TRACE_F],
        label=f"{channel} ({raw.types.get(channel)})",
    ).opts(color=channel_color(channel))


def quantity_curve(
    pre: Preprocessed, signal: str, quantity: str, vdim: hv.Dimension,
    time: hv.Dimension = TIME,
) -> hv.Curve | None:
    """The curve of one quantity of one signal; None if the signal has none.

    ``z`` is ``Preprocessed.z``; every other quantity is a stored column.
    The quantities of the control (``control_raw``,
    ``control_baseline``) are named and coloured by the control channel.
    """
    if quantity == "z":
        series = pre.z(signal)
    else:
        frame = pre[signal]
        if quantity not in frame:
            return None
        series = frame[quantity]
    channel = signal
    label = f"{signal} {_QUANTITY_LABELS[quantity]}"
    if quantity.startswith("control_") and quantity != "control_ratio":
        channel = pre.references.get(signal) or signal
        label = f"{channel} {_QUANTITY_LABELS[quantity]} (control of {signal})"
    return hv.Curve(
        (fp.index_seconds(series.index), series.to_numpy()),
        kdims=[time],
        vdims=[vdim],
        label=label,
    ).opts(
        color=channel_color(channel),
        line_dash="dashed" if quantity in _DASHED else "solid",
    )


def joint_marks(fit: dict) -> dict | None:
    """What the dashboard draws of the fit record of a signal.

    Args:
        fit: The fit record of one signal (``Preprocessed.fits[signal]``).

    Returns:
        None when the method is not ``joint``. Otherwise a dict:
        ``reference``, ``(start, end)`` in s of the reference segment of
        the fit (``diagnostics.reference``), or None; ``transitions``,
        the ``(start, end)`` of each detected transition; ``gap_steps``
        and ``instrument_steps``, the time of each step
        (``diagnostics.steps``).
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
    }


# How each kind of mark is drawn, by the group of its element, and what
# the legends call it. The trace draws the first four; the plots of a
# joint fit draw the other four.
MARK_STYLES = {
    "Rejected": {"line": False, "color": "pink", "alpha": 0.6,
                 "label": "rejected interval"},
    "Start": {"line": False, "color": "gray", "alpha": 0.35,
              "label": "start rejected by the setting 'Reject at the start'"},
    "Window": {"line": False, "color": "green", "alpha": 0.15,
               "label": "reference window set for this recording"},
    "Steps": {"line": True, "color": "red", "dash": "dashed",
              "label": "fixed step set for this recording"},
    "Reference": {"line": False, "color": "green", "alpha": 0.15,
                  "label": "reference segment: its level is dF/F = 0"},
    "Transitions": {"line": False, "color": "orange", "alpha": 0.3,
                    "label": "transition: a change of the sensor level that the fit found"},
    "Instrument_steps": {"line": True, "color": "red", "dash": "dotted",
                         "label": "fixed step that the fit used"},
    "Gap_steps": {"line": True, "color": "gray", "dash": "dotted",
                  "label": "free step that the fit gave a rejected gap"},
}
TRACE_MARKS = ("Rejected", "Start", "Window", "Steps")
FIT_MARKS = ("Reference", "Transitions", "Instrument_steps", "Gap_steps")

_DASH_ARRAYS = {"dashed": "4,2", "dotted": "1.5,2"}


def _mark(group: str, data) -> hv.Element:
    """The element of one kind of mark, in its style."""
    style = MARK_STYLES[group]
    if style["line"]:
        return hv.VLines(data, group=group).opts(
            color=style["color"], line_dash=style["dash"]
        )
    return hv.VSpans(data, kdims=["x0", "x1"], group=group).opts(
        color=style["color"], alpha=style["alpha"]
    )


def marks_legend(groups, title: str, note: str = "") -> str:
    """HTML that names the marks of ``groups``, each beside its swatch."""
    items = []
    for group in groups:
        style = MARK_STYLES[group]
        if style["line"]:
            swatch = (
                '<svg width="14" height="14" style="vertical-align:middle">'
                f'<line x1="7" y1="0" x2="7" y2="14" stroke="{style["color"]}" '
                f'stroke-width="2" stroke-dasharray="{_DASH_ARRAYS[style["dash"]]}"/></svg>'
            )
        else:
            swatch = (
                '<span style="display:inline-block;width:18px;height:12px;'
                f'vertical-align:middle;background:{style["color"]};'
                f'opacity:{max(style["alpha"], 0.3)};border:1px solid #aaa"></span>'
            )
        items.append(
            f'<span style="white-space:nowrap;margin-right:14px">{swatch} {style["label"]}</span>'
        )
    note = f'<span style="color:#666">{note}</span>' if note else ""
    return (
        f'<div style="font-size:12px;line-height:1.8"><b>{title}</b> '
        + "".join(items) + note + "</div>"
    )


def fit_legend() -> str:
    """The legend of the plots of a normalised recording."""
    return marks_legend(
        FIT_MARKS,
        "On the plots of a joint fit:",
        "Rejected samples are gaps in the curves; dashed curves are the fitted "
        "baselines and the low-pass filter.",
    )


def _marks_elements(marks: dict) -> list:
    """The elements that draw ``joint_marks``."""
    elements = []
    if marks["reference"] is not None:
        elements.append(_mark("Reference", [marks["reference"]]))
    if marks["transitions"]:
        elements.append(_mark("Transitions", marks["transitions"]))
    if marks["gap_steps"]:
        elements.append(_mark("Gap_steps", marks["gap_steps"]))
    if marks["instrument_steps"]:
        elements.append(_mark("Instrument_steps", marks["instrument_steps"]))
    return elements


# The width of the axis on the left of every plot, so that the plots of
# the dashboard line up whatever the labels of their ticks
_LEFT_BORDER = {"plot.min_border_left": 70}

_CURVE_OPTS = opts.Curve(
    alpha=0.8,
    responsive=True,
    min_width=400,
    min_height=150,
    tools=["xwheel_zoom"],
    xaxis=None,
    xlabel=TIME.label,
    backend_opts=_LEFT_BORDER,
)

# The quantities that each method stores besides raw, control_raw and dff
# (behapy.fp.normalise); a test checks them against what it stores.
METHOD_QUANTITIES = {
    "joint": ("baseline", "control_baseline", "control_ratio"),
    "sequential": ("baseline", "control_baseline"),
    "debleach": ("baseline",),
    "detrend": ("highpass", "lowpass"),
}


def empty_layout(methods=None, xlim=None, time: hv.Dimension = TIME) -> hv.Layout:
    """The panels that a recording normalised with ``methods`` fills, empty.

    Args:
        methods: Names of methods; None, or a name that is not in
            ``METHOD_QUANTITIES``: every panel.
        xlim: The time axis, ``(start, end)`` in s; None: unset.
        time: The dimension of the time axis.
    """
    if methods is None or any(m not in METHOD_QUANTITIES for m in methods):
        quantities = {q for _, panel in PANELS for q in panel}
    else:
        quantities = {"raw", "dff", "z"}.union(*(METHOD_QUANTITIES[m] for m in methods))
    plots = [
        hv.Overlay([hv.Curve([], time, vdim)]).opts(_CURVE_OPTS)
        for vdim, panel in PANELS
        if quantities.intersection(panel)
    ]
    if xlim is not None:
        plots = [plot.opts(opts.Curve(xlim=xlim)) for plot in plots]
    plots[-1] = plots[-1].opts(opts.Curve(xaxis="bottom"))
    return hv.Layout(plots).cols(1)


def normalised_layout(pre: Preprocessed | None, time: hv.Dimension = TIME) -> hv.Layout:
    """The panels of a normalised recording, top to bottom (``PANELS``).

    For a signal fitted with ``joint`` the panels of the raw signal and
    of dF/F also draw its ``joint_marks``. None: every panel, empty.
    """
    if pre is None:
        return empty_layout(time=time)
    plots = []
    for vdim, quantities in PANELS:
        elements = []
        for signal in pre.signals:
            for quantity in quantities:
                curve = quantity_curve(pre, signal, quantity, vdim, time)
                if curve is not None:
                    elements.append(curve)
        if not elements:
            continue
        if vdim.name in _MARKED_PANELS:
            for signal in pre.signals:
                marks = joint_marks(pre.fits.get(signal, {}))
                if marks is not None:
                    elements.extend(_marks_elements(marks))
        plots.append(hv.Overlay(elements).opts(_CURVE_OPTS))
    if not plots:
        return empty_layout(time=time)
    plots[-1] = plots[-1].opts(opts.Curve(xaxis="bottom"))
    return hv.Layout(plots).cols(1)


# ----------------------------------------------------------------------
# The settings of the project

# The widget of each key of the config: its name, and for each the
# section of the config (None for a key of the config itself), the key
# and the kind of its value. The defaults are those of PreprocessConfig,
# and the kinds those that behapy.config checks.
_METHODS_WITHOUT_CONTROL = [
    name for name, method in fp.METHODS.items() if not method.needs_control
]


def _setting_kinds() -> dict:
    kinds = {
        "downsample_factor": (None, "downsample_factor", "whole"),
        "reject_start_s": (None, "reject_start_s", "seconds"),
    }
    for key in PreprocessConfig().normalisation:
        kinds[key] = ("normalisation", key, "method")
    for section, section_kinds in _config._KINDS.items():
        for key, kind in section_kinds.items():
            kinds[f"{section}_{key}"] = (section, key, kind)
    return kinds


# What a widget is called and what its tooltip says. A key without an
# entry is shown by its name.
_LABELS = {
    (None, "downsample_factor"): (
        "Downsample factor",
        "The raw recording is downsampled by this whole factor first.",
    ),
    (None, "reject_start_s"): (
        "Reject at the start (s)",
        "Seconds from the first sample of each recording that are rejected "
        "with its rejected intervals, for a fall at light-on that is faster "
        "than the bleaching fit; 0: none. A recording can have a value of "
        "its own (the card of the recording).",
    ),
    ("normalisation", "raw"): ("Raw method", "Method for a signal without a reference channel."),
    ("normalisation", "isosbestic"): ("Isosbestic method", "Method for a signal with an isosbestic control."),
    ("normalisation", "control"): ("Control method", "Method for a signal with a control channel."),
    ("normalisation", "ratiometric"): ("Ratiometric method", "Method for a signal with a ratiometric channel."),
    ("detrend", "hp_numtaps"): ("High-pass filter taps (n)", "Length of the high-pass filter in samples (odd)."),
    ("detrend", "hp_cutoff"): ("High-pass cutoff (Hz)", "Cutoff frequency of the high-pass filter."),
    ("detrend", "lp_numtaps"): ("Low-pass filter taps (n)", "Length of the low-pass filter in samples."),
    ("detrend", "lp_cutoff"): ("Low-pass cutoff (Hz)", "Cutoff frequency of the low-pass filter."),
    ("detrend", "scale"): (
        "Scale by the low-pass filtered channel",
        "On: dF/F is the high-pass filtered channel divided by the low-pass "
        "filtered channel sample by sample. Off: by its mean.",
    ),
    ("joint", "inverted_sensor"): ("Inverted sensor", "Whether fluorescence falls with the measured quantity."),
    ("joint", "control_ranges"): (
        "Control coefficient range edges (Hz)",
        "Edge frequencies of the ranges in which the control coefficient is "
        "fitted. The coefficient is 1 below the first edge and is fitted in "
        "each range above it. The defaults come from dLight recordings with "
        "a 405 nm control; check the saved coefficients for other preparations.",
    ),
    ("joint", "control_min_samples"): (
        "Minimum independent samples per range",
        "A range with fewer independent samples (2 x bandwidth x valid "
        "duration) is merged with the range above it, so short recordings "
        "get fewer coefficients.",
    ),
    ("joint", "control_max_coefficient"): (
        "Maximum control coefficient",
        "Upper limit for the fitted control coefficients; empty for no limit. "
        "Larger coefficients can mean that the control follows the sensor signal.",
    ),
    ("joint", "reference_window"): (
        "Reference window (s)",
        "[start, end] of the period that sets the zero of dF/F, for every "
        "recording; empty: chosen for each recording. A recording can have "
        "a window of its own (the card of the recording).",
    ),
    ("joint", "fixed_steps"): (
        "Fixed steps (s)",
        "Times of known instrument changes, for every recording. A recording "
        "can have steps of its own (the card of the recording).",
    ),
    ("joint", "gap_step_s"): (
        "Free step at rejected intervals of at least (s)",
        "Rejected intervals at least this long get a free step; empty: none do.",
    ),
    ("joint", "min_step"): (
        "Minimum step (fraction of the level)",
        "Detected steps smaller than this fraction of the level are pruned; "
        "empty or 0: none are.",
    ),
    ("joint", "n_starts"): ("Starts of each stage", "1: the usual start only."),
    ("joint", "seed"): ("Seed", "Seed of the generator that draws the random starts."),
}

# The kinds whose value is a list in the config and in the widget; an
# empty widget is null in the config for a window.
_LIST_KINDS = ("numbers or null", "window", "times")


def _to_widget(kind: str, value):
    if kind in _LIST_KINDS:
        return [] if value is None else list(value)
    return value


def _to_config(kind: str, value):
    if kind == "window" and not value:
        return None
    if kind in _LIST_KINDS and value is not None:
        return list(value)
    return value


def _setting_parameter(section, key, kind, default):
    label, doc = _LABELS.get((section, key), (key, None))
    if kind == "method":
        objects = _METHODS_WITHOUT_CONTROL if key == "raw" else list(fp.METHODS)
        return param.Selector(default=default, objects=objects, label=label, doc=doc)
    if kind == "bool":
        return param.Boolean(default=default, label=label, doc=doc)
    if kind == "whole":
        return param.Integer(default=default, label=label, doc=doc)
    if kind in ("number", "number or null", "seconds"):
        return param.Number(
            default=default, allow_None=kind == "number or null", label=label, doc=doc
        )
    if kind in _LIST_KINDS:
        return param.List(
            default=_to_widget(kind, default), item_type=(int, float), label=label, doc=doc
        )
    raise AssertionError(kind)  # pragma: no cover


_WIDGETS = {
    "method": pn.widgets.Select,
    "bool": pn.widgets.Checkbox,
    "whole": pn.widgets.IntInput,
    "number": pn.widgets.FloatInput,
    "number or null": pn.widgets.FloatInput,
    "seconds": pn.widgets.FloatInput,
    "numbers or null": pn.widgets.LiteralInput,
    "window": pn.widgets.LiteralInput,
    "times": pn.widgets.LiteralInput,
}
_CARDS = (
    (None, "Downsample and start", False),
    ("normalisation", "Normalisation", False),
    ("detrend", "Detrend", True),
    ("joint", "Joint fit", True),
)


class PreprocessConfigPanel(param.Parameterized):
    """The widgets for the preprocess config of a project.

    There is one widget for every key of ``PreprocessConfig`` but
    ``default_derivative``, which keeps the value of the file. The panel
    holds a ``PreprocessConfig`` of its own (``config``). Setting
    ``bidsroot`` loads the config of that project into it and into the
    widgets; a config that does not load raises, and nothing is written.
    A widget that is moved replaces its value in ``config``, and the
    config is saved to the project. A value that the config refuses is
    not saved: the widget goes back to the value of the config, and
    ``error`` says why. After a root whose config does not load, a moved
    widget changes ``config`` and writes nothing.
    """

    bidsroot = param.Foldername(default=None, allow_None=True, doc="Root folder of the project")
    error = param.String(default="", doc="Why the last change was not saved")

    # widget name -> (section, key, kind); the parameters are added below
    _SETTINGS = _setting_kinds()

    def __init__(self, **params):
        super().__init__(**params)
        self.config = PreprocessConfig()
        # the root whose config was loaded, to which changes are saved
        self._root = None
        # True while the widgets are set from the config, which is no
        # change of a setting and writes nothing
        self._loading = False
        self.param.watch(self._on_param_change, list(self._SETTINGS))

    def _on_param_change(self, *events):
        if self._loading:
            return
        for event in events:
            if not self._apply(event):
                return

    def _apply(self, event) -> bool:
        """Put the value of one widget into the config and save it."""
        section, key, kind = self._SETTINGS[event.name]
        value = _to_config(kind, event.new)
        overrides = {key: value} if section is None else {section: {key: value}}
        try:
            config = self.config.with_overrides(overrides)
        except ValueError as e:
            self.error = str(e)
            self._set_widgets({event.name: event.old})
            return False
        logger.info(f"Setting {event.name} changed to {event.new}")
        self.error = ""
        self.config = config
        self.save_config()
        return True

    def _set_widgets(self, values: dict):
        self._loading = True
        try:
            self.param.update(**values)
        finally:
            self._loading = False

    def _update_params_from_config(self):
        """Set the widgets from the config."""
        stored = self.config.to_dict()
        self._set_widgets(
            {
                name: _to_widget(kind, stored[key] if section is None else stored[section][key])
                for name, (section, key, kind) in self._SETTINGS.items()
            }
        )

    @param.depends("bidsroot", watch=True)
    def load_config(self):
        """Load the config of the project; a config that does not load raises."""
        self._root = None
        if self.bidsroot is None:
            self.config = PreprocessConfig()
        else:
            self.config = Dataset(self.bidsroot).load_config()
            self._root = self.bidsroot
        self.error = ""
        self._update_params_from_config()

    def save_config(self):
        """Save the config to the project whose config was loaded, if any."""
        if self._root is not None:
            Dataset(self._root).save_config(self.config)

    def view(self):
        cards = []
        for section, title, collapsed in _CARDS:
            names = [n for n, (s, _, _) in self._SETTINGS.items() if s == section]
            group = pn.Param(
                self,
                parameters=names,
                widgets={n: _WIDGETS[self._SETTINGS[n][2]] for n in names},
                show_name=False,
            )
            cards.append(
                pn.Card(group, title=title, collapsed=collapsed, sizing_mode="stretch_width")
            )
        error = pn.pane.Alert(
            self.param.error, alert_type="danger", visible=self.param.error.rx.bool()
        )
        return pn.Column("# Configuration", error, *cards)


def _add_setting_parameters():
    defaults = PreprocessConfig().to_dict()
    for name, (section, key, kind) in PreprocessConfigPanel._SETTINGS.items():
        default = defaults[key] if section is None else defaults[section][key]
        PreprocessConfigPanel.param.add_parameter(
            name, _setting_parameter(section, key, kind, default)
        )


_add_setting_parameters()


# ----------------------------------------------------------------------
# The settings of a recording

class _OptionalFloatInput(pn.widgets.FloatInput):
    """A FloatInput whose field is empty for None.

    FloatInput sends NaN to the browser for None, which shows "NaN" once
    the field has held a number.
    """

    def _process_param_change(self, params):
        params = super()._process_param_change(params)
        for key in ("value", "value_throttled"):
            if isinstance(params.get(key), float) and math.isnan(params[key]):
                params[key] = None
        return params


class RecordingSettings(param.Parameterized):
    """The start rejection, reference window and fixed steps of one recording.

    They are settings of the recording file (``Dataset.load_overrides``):
    ``reject_start_s`` under its own key, the window and the steps under
    the key ``joint``. They apply to the recording in place of those of
    the project, the window and the steps to its joint fit. A change is
    written with ``Dataset.save_overrides``, merged into what the file
    holds, so that its other keys stay; a setting that is emptied is
    removed from the file, and the file goes when nothing is left. A file
    that does not load is shown in ``message``, and nothing is written to
    it.
    """

    reject_start_s = param.Number(
        default=None, allow_None=True, label="Reject at the start (s)",
        doc="Seconds from the first sample of this recording that are rejected; empty: the setting of the project.",
    )
    reference_start = param.Number(
        default=None, allow_None=True, label="Reference window start (s)",
        doc="Empty, with the end: the setting of the project (chosen automatically unless the project sets one).",
    )
    reference_end = param.Number(
        default=None, allow_None=True, label="Reference window end (s)",
    )
    fixed_steps = param.List(
        default=[], item_type=(int, float), label="Fixed steps (s)",
        doc="Times of known instrument changes in this recording; empty: those of the project.",
    )
    automatic = param.String(default="", doc="The reference segment that the last fit used")
    message = param.String(default="", doc="Why the settings were not written")

    def __init__(self, on_saved=None, **params):
        super().__init__(**params)
        self._dataset = None
        self._rec = None
        self._on_saved = on_saved
        self._loading = False
        self.param.watch(
            self._on_change, ["reject_start_s", "reference_start", "reference_end", "fixed_steps"]
        )

    @property
    def window(self) -> list | None:
        """The reference window of the recording, or None."""
        if self.reference_start is None or self.reference_end is None:
            return None
        return [self.reference_start, self.reference_end]

    def load(self, dataset: Dataset | None, rec: RecordingId | None) -> None:
        """Show the settings of a recording; None for no recording."""
        self._dataset, self._rec = dataset, rec
        overrides = {}
        message = ""
        if rec is not None:
            try:
                overrides = dataset.load_overrides(rec)
            except ValueError as e:
                message = str(e)
        joint = overrides.get("joint", {})
        window = joint.get("reference_window")
        self._set(
            reject_start_s=overrides.get("reject_start_s"),
            reference_start=None if window is None else window[0],
            reference_end=None if window is None else window[1],
            fixed_steps=list(joint.get("fixed_steps", [])),
            automatic="",
            message=message,
        )

    def _set(self, **values):
        self._loading = True
        try:
            self.param.update(**values)
        finally:
            self._loading = False

    def set_window(self, start: float, end: float) -> None:
        self._set(reference_start=float(start), reference_end=float(end))
        self.save()

    def add_step(self, time: float) -> None:
        self._set(fixed_steps=sorted([*self.fixed_steps, float(time)]))
        self.save()

    def remove_step_near(self, time: float) -> None:
        if not self.fixed_steps:
            return
        nearest = min(self.fixed_steps, key=lambda s: abs(s - time))
        steps = list(self.fixed_steps)
        steps.remove(nearest)
        self._set(fixed_steps=steps)
        self.save()

    def _on_change(self, *events):
        if not self._loading:
            self.save()

    def save(self) -> bool:
        """Write the three settings into the file of the recording.

        Returns:
            Whether the file was written (or removed). Not when no
            recording is shown, when one end of the window is missing,
            when the file does not load, or when the config refuses a
            value; ``message`` says which.
        """
        if self._rec is None:
            return False
        if (self.reference_start is None) != (self.reference_end is None):
            self.message = "Set both ends of the reference window, or neither."
            return False
        try:
            current = self._dataset.load_overrides(self._rec)
        except ValueError as e:
            self.message = f"{e} Nothing was written."
            return False
        joint = {
            key: value
            for key, value in current.get("joint", {}).items()
            if key not in ("reference_window", "fixed_steps")
        }
        if self.window is not None:
            joint["reference_window"] = self.window
        if self.fixed_steps:
            joint["fixed_steps"] = sorted(self.fixed_steps)
        new = {
            key: value
            for key, value in current.items()
            if key not in ("reject_start_s", "joint")
        }
        if self.reject_start_s is not None:
            new["reject_start_s"] = self.reject_start_s
        if joint:
            new["joint"] = joint
        try:
            self._dataset.save_overrides(self._rec, new)
        except ValueError as e:
            self.message = f"{e} Nothing was written."
            return False
        self.message = ""
        if self._on_saved is not None:
            self._on_saved()
        return True

    def show_fit(self, pre: Preprocessed | None) -> None:
        """Name the reference segment of each joint fit of ``pre``."""
        lines = []
        if pre is not None:
            own = self.window is not None
            for signal in pre.signals:
                marks = joint_marks(pre.fits.get(signal, {}))
                if marks is None or marks["reference"] is None:
                    continue
                start, end = marks["reference"]
                how = "the window of this recording" if own else "chosen automatically"
                lines.append(f"{signal}: reference {start:.1f} to {end:.1f} s ({how})")
        self.automatic = "\n".join(lines)

    def view(self):
        widgets = pn.Param(
            self,
            parameters=["reject_start_s", "reference_start", "reference_end", "fixed_steps"],
            widgets={
                "reject_start_s": _OptionalFloatInput,
                "reference_start": _OptionalFloatInput,
                "reference_end": _OptionalFloatInput,
                "fixed_steps": pn.widgets.LiteralInput,
            },
            show_name=False,
        )
        return pn.Card(
            widgets,
            pn.pane.Str(self.param.automatic),
            pn.pane.Alert(
                self.param.message, alert_type="danger", visible=self.param.message.rx.bool()
            ),
            title="Settings of the recording",
            collapsed=False,
            sizing_mode="stretch_width",
        )


# ----------------------------------------------------------------------
# The dashboard

REJECT = "Reject"
REFERENCE_WINDOW = "Reference window"
FIXED_STEP = "Fixed step"
SELECTION_MODES = (REJECT, REFERENCE_WINDOW, FIXED_STEP)
# What each mode does, shown under the buttons
MODE_HELP = {
    REJECT: (
        "Drag a box across the trace with the box select tool to reject that "
        "stretch. Double-click inside a pink interval to keep it again."
    ),
    REFERENCE_WINDOW: (
        "Drag a box across the trace with the box select tool to make that "
        "stretch the reference window: the joint fit takes its level as "
        "dF/F = 0. Empty it under Settings of the recording to let the fit "
        "choose."
    ),
    FIXED_STEP: (
        "Drag a box across the trace with the box select tool to add a fixed "
        "step at its left edge, for a known change of the instrument. "
        "Double-click near a step to remove it."
    ),
}


class PreprocessDashboard(pn.viewable.Viewer):
    """The preprocessing dashboard of a project.

    A box selection on the raw trace does what ``selection_mode`` says:
    ``"Reject"`` adds a rejected interval (and a double tap removes the
    interval under it), ``"Reference window"`` sets the reference window
    of the recording, and ``"Fixed step"`` adds a fixed step at the start
    of the box (and a double tap removes the step nearest to it).
    """

    selected_index = param.Integer(default=None, allow_None=True)
    raw_table = param.DataFrame(pd.DataFrame(columns=list(RecordingId.LEVELS)))
    selection_mode = param.Selector(
        default=REJECT, objects=list(SELECTION_MODES), label="A box selection on the trace"
    )
    # changed whenever the raw trace is to be drawn again
    trace_version = param.Integer(default=0)

    def __init__(self, bidsroot, **params):
        super().__init__(**params)
        # A panel of its own for every dashboard. Setting its root loads
        # the config of the project, and a config that does not load
        # raises here: it is not replaced by the defaults.
        self.preprocess_config = PreprocessConfigPanel()
        self.preprocess_config.bidsroot = str(bidsroot)
        self.dataset = Dataset(bidsroot)
        # The recording of the selected row of the table
        self.recording = None
        # Its raw recording as loaded, and downsampled
        self._loaded_raw = None
        self.raw_recording = None
        self.intervals = None
        # The recording as the last update normalised it
        self.normalised = None
        self.recording_settings = RecordingSettings(on_saved=self._redraw_marks)
        # the start that the trace marks follows the setting of the project
        self.preprocess_config.param.watch(lambda event: self._redraw_marks(), ["reject_start_s"])
        # Pushes the marks on the raw trace when they change elsewhere
        self.marks_stream = streams.Pipe(data=None)
        # True while a selection on the trace is handled: the trace then
        # draws the marks itself, and a push would handle it again
        self._on_trace = False
        # The streams of the selections on the trace (plot_outliers)
        self.bounds_stream = None
        self.tap_stream = None
        # The clicks of the update button that have been drawn
        self._clicks = 0
        # The time dimension of each recording (time_dimension)
        self._time_dims = {}
        self.load_raw_sessions()

    # -- the config of the selected recording

    def recording_config(self) -> PreprocessConfig:
        """The config that ``Dataset.preprocess`` would use for the recording.

        It is the config of the project (the panel) with the settings of
        the recording in it. Raises ValueError when the settings file of
        the recording does not load.
        """
        config = self.preprocess_config.config
        overrides = self.dataset.load_overrides(self.recording)
        return config.with_overrides(overrides) if overrides else config

    def _downsample_factor(self) -> int:
        try:
            return self.recording_config().downsample_factor
        except ValueError:
            return self.preprocess_config.config.downsample_factor

    def time_dimension(self) -> hv.Dimension:
        """The time dimension of the selected recording (see ``TIME``).

        Its label is that of no other recording; the plots show
        ``TIME.label``.
        """
        if self.recording is None:
            return TIME
        if self.recording not in self._time_dims:
            n = len(self._time_dims)
            self._time_dims[self.recording] = hv.Dimension(
                f"time_{n}", label=f"time of recording {n}"
            )
        return self._time_dims[self.recording]

    def time_range(self) -> tuple | None:
        """The first and last time of the selected recording in s, or None."""
        if self.raw_recording is None or len(self.raw_recording.data) == 0:
            return None
        t = fp.index_seconds(self.raw_recording.data.index)
        return (float(t[0]), float(t[-1]))

    def methods(self) -> list:
        """The method of each signal of the selected recording.

        As ``fp.normalise`` chooses it from the type of the reference
        channel; a type that the config has no method for gives None.
        Without a recording: the method for an isosbestic control.
        """
        config = self.preprocess_config.config
        if self.recording is not None:
            try:
                config = self.recording_config()
            except ValueError:
                pass
        raw = self.raw_recording
        if raw is None:
            return [config.normalisation.get("isosbestic")]
        return [
            config.normalisation.get(
                "raw" if raw.references.get(ch) is None else raw.types.get(raw.references[ch])
            )
            for ch in raw.signals
        ]

    # -- selecting a recording

    def on_selection_change(self, event):
        if not event.new:
            self.selected_index = None
            return
        selected_index = event.new[0]
        recording = RecordingId(**self.raw_table.iloc[selected_index])
        self.recording = recording
        self.normalised = None
        self.recording_settings.load(self.dataset, recording)
        self._loaded_raw = self.dataset.load_raw(recording)
        self.raw_recording = fp.downsample(self._loaded_raw, self._downsample_factor())
        self.intervals = self.dataset.load_rejections(recording)
        if self.intervals is None:
            # The first opening: what find_disconnects finds is saved. If
            # it raises, nothing is saved, and the recording gets a file
            # once intervals are saved by hand.
            found = self._find_disconnects()
            self.intervals = IntervalTree() if found is None else found
            if found is not None:
                self.save_intervals()
        self.selected_index = selected_index
        self.trace_version += 1

    def _find_disconnects(self) -> IntervalTree | None:
        try:
            return fp.find_disconnects(self.raw_recording)
        except Exception as e:
            logger.warning(
                f"find_disconnects failed for {self.recording}: {e}. No interval "
                "is found and no rejections file is written; save the rejected "
                "intervals by hand."
            )
            return None

    def save_intervals(self):
        """Write the intervals, and keep them as the file gives them back.

        The reader of the file can return a bound one bit away from the
        number written (``131.20202079999999`` is read as ``131.2020208``),
        and the dashboard normalises with what ``preprocess`` will read.
        """
        if self.recording is not None:
            self.dataset.save_rejections(self.recording, self.intervals)
            self.intervals = self.dataset.load_rejections(self.recording)

    def _redraw_marks(self):
        if not self._on_trace:
            self.marks_stream.send(None)

    # -- the buttons

    def on_reset_intervals(self, event=None):
        if self.recording is None:
            return
        self.intervals = IntervalTree()
        self.save_intervals()
        self._redraw_marks()

    def on_find_disconnects(self, event=None):
        if self.recording is None:
            return
        found = self._find_disconnects()
        if found is None:
            return
        self.intervals = found
        self.save_intervals()
        self._redraw_marks()

    def on_add_event_bound_intervals(self, event=None):
        """Reject the recording before its first event and after its last.

        The intervals end and start 1 s from the events: from 1 s before
        the start of the recording to 1 s before the first onset, and
        from 1 s after the last onset to 1 s after the end.
        """
        if self.recording is None:
            return
        try:
            events = self.dataset.load_events(self.recording)
        except FileNotFoundError:
            logger.warning("No events file found, cannot add event-based intervals.")
            return
        if events is None or events.shape[0] == 0:
            return
        onsets = fp.index_seconds(events.index.get_level_values("onset"))
        times = fp.index_seconds(self.raw_recording.data.index)
        for begin, end in (
            (times[0] - 1, onsets.min() - 1),
            (onsets.max() + 1, times[-1] + 1),
        ):
            if begin < end:
                self.intervals.add(Interval(float(begin), float(end)))
        self.intervals.merge_overlaps()
        logger.debug(f"Intervals now {self.intervals}.")
        self.save_intervals()
        self._redraw_marks()

    # -- selections on the raw trace

    def on_box_select(self, start: float, end: float) -> None:
        """A box selection from ``start`` to ``end`` s, as ``selection_mode`` says."""
        if self.recording is None or start is None or end is None:
            return
        start, end = sorted((float(start), float(end)))
        if self.selection_mode == REJECT:
            if start < end:
                self.intervals.add(Interval(start, end))
                self.intervals.merge_overlaps()
                self.save_intervals()
        elif self.selection_mode == REFERENCE_WINDOW:
            self.recording_settings.set_window(start, end)
        elif self.selection_mode == FIXED_STEP:
            self.recording_settings.add_step(start)

    def on_double_tap(self, x: float) -> None:
        """A double tap at ``x`` s: removes the interval under it, or the
        nearest fixed step."""
        if self.recording is None or x is None:
            return
        if self.selection_mode == REJECT:
            if self.intervals.overlaps(x):
                self.intervals.remove_overlap(x)
                self.save_intervals()
        elif self.selection_mode == FIXED_STEP:
            self.recording_settings.remove_step_near(float(x))

    def _trace_marks(self, bounds=None, x=None, y=None, data=None):
        self._on_trace = True
        try:
            if x is not None:
                self.on_double_tap(x)
            if bounds is not None and None not in (bounds[0], bounds[2]):
                self.on_box_select(bounds[0], bounds[2])
        finally:
            self._on_trace = False
        return self.marks_overlay()

    def start_interval(self) -> Interval | None:
        """The start of the selected recording that ``reject_start_s`` rejects.

        As ``fp.reject`` takes it from the config of the recording; when
        the settings file of the recording does not load, from that of
        the project. None without a recording or a start to reject.
        """
        if self.recording is None or self.raw_recording is None:
            return None
        try:
            start_s = self.recording_config().reject_start_s
        except ValueError:
            start_s = self.preprocess_config.config.reject_start_s
        return fp.rejection.start_interval(self.raw_recording, start_s)

    def marks_overlay(self) -> hv.Overlay:
        """The rejected intervals, the rejected start, the reference window
        and the fixed steps."""
        rejected = [(i.begin, i.end) for i in sorted(self.intervals or [])]
        start = self.start_interval()
        window = self.recording_settings.window
        return hv.Overlay(
            [
                _mark("Rejected", rejected),
                _mark("Start", [] if start is None else [(start.begin, start.end)]),
                _mark("Window", [tuple(window)] if window else []),
                _mark("Steps", list(self.recording_settings.fixed_steps)),
            ]
        )

    @param.depends("trace_version")
    def plot_outliers(self):
        # the toolbar above the trace, as above the plots of the fit, so
        # that both are as wide as the column; the time axis that of the
        # recording (see TIME)
        trace_opts = opts.Curve(
            responsive=True, min_width=400, min_height=200,
            tools=["xbox_select", "xwheel_zoom"], toolbar="above",
            backend_opts=_LEFT_BORDER, xlim=self.time_range() or (None, None),
            **_AXIS_LABELS,
        )
        if self.raw_recording is None:
            return hv.Overlay([hv.Curve([], TIME, TRACE_F)]).opts(trace_opts)
        time = self.time_dimension()
        raw = self.raw_recording
        curves = [raw_curve(raw, ch, time) for ch in raw.data.columns]
        self.bounds_stream = streams.BoundsXY(source=curves[0], transient=True)
        self.tap_stream = streams.DoubleTap(source=curves[0], x=None, y=None, transient=True)
        marks = hv.DynamicMap(
            self._trace_marks, streams=[self.bounds_stream, self.tap_stream, self.marks_stream]
        )
        return (hv.Overlay(curves) * marks).opts(trace_opts)

    # -- normalising

    def update_normalised(self) -> Preprocessed | None:
        """Normalise the selected recording as ``Dataset.preprocess`` would.

        Returns:
            The ``Preprocessed``, also kept as ``normalised``; None when
            no recording is selected.

        Raises:
            ValueError: When the settings file of the recording does not
                load, or the method raises.
        """
        if self.recording is None:
            return None
        config = self.recording_config()
        raw = fp.downsample(self._loaded_raw, config.downsample_factor)
        if raw.fs != self.raw_recording.fs:
            self.raw_recording = raw
            self.trace_version += 1
        self.normalised = fp.normalise(
            fp.reject(raw, self.intervals, start_s=config.reject_start_s), config
        )
        self.recording_settings.show_fit(self.normalised)
        return self.normalised

    def plot_normalised(self, clicks: int = 0, selected_index=None):
        """The plots under the trace.

        When the update button was pressed since the last call
        (``clicks`` went up), the selected recording is normalised and
        drawn. Otherwise, as when another recording is selected, the
        panels that its methods fill are drawn empty.
        """
        if clicks <= self._clicks:
            return empty_layout(self.methods(), self.time_range(), self.time_dimension())
        self._clicks = clicks
        try:
            pre = self.update_normalised()
        except ValueError as e:
            return pn.pane.Alert(str(e), alert_type="danger")
        if pre is None:
            return empty_layout(self.methods(), self.time_range(), self.time_dimension())
        return normalised_layout(pre, self.time_dimension())

    # -- the page

    def load_raw_sessions(self):
        self.raw_table = pd.DataFrame(
            [astuple(rec) for rec in self.dataset.recordings()],
            columns=list(RecordingId.LEVELS),
        )

    def create_raw_table(self):
        # a fixed height: the column scrolls, and the table scrolls its rows
        table = pn.widgets.Tabulator(
            self.raw_table, selectable=1, disabled=True, sizing_mode="stretch_width", height=250
        )
        table.param.watch(self.on_selection_change, "selection")
        return table

    def _button(self, name, callback):
        button = pn.widgets.Button(name=name, button_type="primary")
        button.on_click(callback)
        return button

    def __panel__(self):
        update = pn.widgets.Button(
            name="Update normalised data", button_type="primary", sizing_mode="stretch_width"
        )
        return pn.Row(
            pn.Column(
                self.preprocess_config.view(),
                self.recording_settings.view(),
                self.create_raw_table(),
                pn.Row(
                    self._button("Reset rejects", self.on_reset_intervals),
                    self._button("Find disconnects", self.on_find_disconnects),
                    self._button("Add event-bound rejects", self.on_add_event_bound_intervals),
                ),
                sizing_mode="stretch_both",
                min_height=600,
                max_width=500,
                scroll=True,
            ),
            pn.Column(
                "# Rejected intervals and settings",
                pn.widgets.RadioButtonGroup.from_param(self.param.selection_mode),
                pn.pane.Markdown(
                    pn.bind(MODE_HELP.get, self.param.selection_mode),
                    sizing_mode="stretch_width",
                    margin=(0, 10),
                ),
                pn.pane.HTML(
                    marks_legend(
                        TRACE_MARKS, "On the trace:", "Where bands overlap, their colours mix."
                    ),
                    margin=(0, 10),
                ),
                # not in a Row of its own: its margins would make the trace
                # narrower than the plots under it
                pn.panel(
                    self.plot_outliers, height=320, sizing_mode="stretch_width", margin=(5, 0)
                ),
                update,
                pn.pane.HTML(fit_legend(), margin=(0, 10)),
                pn.param.ParamFunction(
                    pn.bind(self.plot_normalised, update.param.clicks, self.param.selected_index),
                    loading_indicator=True,
                    sizing_mode="stretch_both",
                ),
                sizing_mode="stretch_both",
            ),
            sizing_mode="stretch_both",
        )


# ----------------------------------------------------------------------
# The viewer

class PreprocessViewer(pn.viewable.Viewer):
    """The recordings of a derivative, each drawn as the dashboard draws it."""

    table = param.DataFrame(doc="The recordings of the derivative")
    bidsroot = param.Parameter(doc="Root folder of the project")
    name = param.String(doc="Name of the derivative")

    def __init__(self, **params):
        super().__init__(**params)
        # the drawing of this viewer, and the recording drawn
        self.plot_pane = pn.pane.HoloViews(empty_layout(), sizing_mode="stretch_both")
        self.normalised = None
        self.update_table()

    @param.depends("bidsroot", "name", watch=True)
    def update_table(self):
        """List the recordings of the derivative."""
        if self.bidsroot and self.name:
            self.dataset = Dataset(self.bidsroot)
            recordings = self.dataset.preprocessed(self.name)
        else:
            self.dataset = None
            recordings = []
        self.table = pd.DataFrame(
            [astuple(rec) for rec in recordings], columns=list(RecordingId.LEVELS)
        )

    def on_row_select(self, event):
        """Draw the recording of the selected row."""
        if not event.new:
            return
        rec = RecordingId(**self.table.iloc[event.new[0]])
        self.normalised = self.dataset.load_preprocessed(rec, self.name)
        self.plot_pane.object = normalised_layout(self.normalised)

    def __panel__(self):
        table = pn.widgets.Tabulator(
            self.table, selectable=1, disabled=True, sizing_mode="stretch_both"
        )
        table.param.watch(self.on_row_select, "selection")
        return pn.Row(
            pn.Column(
                str(self.bidsroot),
                f"# {self.name}",
                table,
                sizing_mode="stretch_height",
                min_height=600,
                max_width=500,
            ),
            pn.Column(
                "# Preprocessed data",
                pn.pane.HTML(fit_legend(), margin=(0, 10)),
                self.plot_pane,
                sizing_mode="stretch_both",
            ),
            sizing_mode="stretch_both",
        )
