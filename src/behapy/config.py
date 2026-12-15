"""The preprocess config of a project.

``PreprocessConfig`` holds what ``Dataset.preprocess`` needs to know:
the downsampling factor, the seconds rejected at the start of each
recording, the normalisation method for each type of reference
channel, and the settings of the methods that have any
(``DetrendSettings``, ``JointSettings``).

**The dict form** is what ``etc/preprocess.json`` of a project holds,
what ``to_dict`` returns and what ``from_dict`` reads::

    {
        "default_derivative": null,
        "downsample_factor": 64,
        "reject_start_s": 0.0,
        "normalisation": {"raw": "detrend", "isosbestic": "joint",
                          "control": "joint", "ratiometric": "joint"},
        "detrend": {"hp_numtaps": 1001, "hp_cutoff": 0.05,
                    "lp_numtaps": 1001, "lp_cutoff": 1.0, "scale": true},
        "joint": {"inverted_sensor": false,
                  "control_ranges": [0.02, 0.23, 0.64, 1.8],
                  "control_min_samples": 50,
                  "control_max_coefficient": 3.0,
                  "reference_window": null, "gap_step_s": 10.0,
                  "gap_step_kind": "instrument", "min_step": 0.015,
                  "n_starts": 32, "seed": 0}
    }

A dict may hold any part of it: a key that is absent has its default.
A key that the dict form does not have, a method name that is not a
method, and a value of the wrong kind raise ValueError; nothing is
dropped or replaced with a warning. A config file written for an
earlier version of behapy is rewritten by ``behapy convert <project
root> --apply``, which also turns the ``joint.fixed_steps`` of earlier
versions into rejected intervals marked ``"instrument"``.

The settings of one recording are a partial config in the same form
(``Dataset.load_overrides``), applied with ``with_overrides``.

``CONFIG_FIELDS`` describes every key of the dict form but
``default_derivative``, for a form or a table of the settings: its
section, kind, default, a label and a line of help.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field, fields
from pathlib import Path

from .fp.methods import METHODS
from .fp.settings import DetrendSettings, JointSettings
from .fp.steps import GAP_STEP_KINDS

__all__ = [
    "CONFIG_FIELDS",
    "REFERENCE_TYPES",
    "ConfigField",
    "DetrendSettings",
    "JointSettings",
    "PreprocessConfig",
    "check_config_dict",
    "preprocess_config_path",
]

# The keys of the section ``normalisation``: the type of the reference
# channel of a signal, ``raw`` for a signal without one.
REFERENCE_TYPES = ("raw", "isosbestic", "control", "ratiometric")


@dataclass(frozen=True)
class ConfigField:
    """One key of the preprocess config, as a form or a table shows it.

    Attributes:
        section: The section that holds the key (``"normalisation"``,
            ``"detrend"`` or ``"joint"``), or None for
            ``downsample_factor`` and ``reject_start_s``, which are in
            none.
        key: The name of the key in its section.
        kind: What a value must be, as ``check_config_dict`` checks it:
            ``"method"`` (one of ``choices``), ``"bool"``, ``"whole"`` (a
            whole number), ``"number"`` (a finite number),
            ``"seconds"`` (a finite number that is not negative),
            ``"number or null"``, ``"numbers or null"`` (a list of
            numbers, or null),
            ``"window"`` (null, or ``[start, end]`` in seconds with start
            before end) or ``"choice"`` (one of ``choices``).
        default: The value of ``PreprocessConfig()``: a tuple where the
            dict form has a list.
        label: A short name for the key, with its unit.
        help: What the value does, in a sentence or two.
        choices: For a method, the names it can take, in the order of
            ``behapy.fp.METHODS``: for ``normalisation.raw`` only the
            methods that need no control channel
            (``METHODS[name].needs_control``). For a choice, the values
            it can take. None for other kinds.
    """

    section: str | None
    key: str
    kind: str
    default: object
    label: str
    help: str
    choices: tuple[str, ...] | None = None

    @property
    def name(self) -> str:
        """``section.key``, or the key alone outside a section: the name in messages."""
        return self.key if self.section is None else f"{self.section}.{self.key}"


# What each key is: (section, key, kind, label, help). The defaults and
# the method names are added below; the kinds are what _value checks.
_FIELDS = (
    (None, "downsample_factor", "whole", "Downsample factor",
     "The raw recording is downsampled by this whole factor first."),
    (None, "reject_start_s", "seconds", "Reject at the start (s)",
     "Seconds from the first sample of each recording that are rejected "
     "with its rejected intervals, for a fall at light-on that is faster "
     "than the bleaching fit; 0: none. A recording can have a value of "
     "its own."),
    ("normalisation", "raw", "method", "Raw method",
     "Method for a signal without a reference channel."),
    ("normalisation", "isosbestic", "method", "Isosbestic method",
     "Method for a signal with an isosbestic control."),
    ("normalisation", "control", "method", "Control method",
     "Method for a signal with a control channel."),
    ("normalisation", "ratiometric", "method", "Ratiometric method",
     "Method for a signal with a ratiometric channel."),
    ("detrend", "hp_numtaps", "whole", "High-pass filter taps (n)",
     "Length of the high-pass filter in samples (odd)."),
    ("detrend", "hp_cutoff", "number", "High-pass cutoff (Hz)",
     "Cutoff frequency of the high-pass filter."),
    ("detrend", "lp_numtaps", "whole", "Low-pass filter taps (n)",
     "Length of the low-pass filter in samples."),
    ("detrend", "lp_cutoff", "number", "Low-pass cutoff (Hz)",
     "Cutoff frequency of the low-pass filter."),
    ("detrend", "scale", "bool", "Scale by the low-pass filtered channel",
     "On: dF/F is the high-pass filtered channel divided by the low-pass "
     "filtered channel sample by sample. Off: by its mean."),
    ("joint", "inverted_sensor", "bool", "Inverted sensor",
     "Whether fluorescence falls with the measured quantity."),
    ("joint", "control_ranges", "numbers or null",
     "Control coefficient range edges (Hz)",
     "Edge frequencies of the ranges in which the control coefficient is "
     "fitted. The coefficient is 1 below the first edge and is fitted in "
     "each range above it. The defaults come from dLight recordings with "
     "a 405 nm control; check the saved coefficients for other preparations."),
    ("joint", "control_min_samples", "number",
     "Minimum independent samples per range",
     "A range with fewer independent samples (2 x bandwidth x valid "
     "duration) is merged with the range above it, so short recordings "
     "get fewer coefficients."),
    ("joint", "control_max_coefficient", "number or null",
     "Maximum control coefficient",
     "Upper limit for the fitted control coefficients; empty for no limit. "
     "Larger coefficients can mean that the control follows the sensor signal."),
    ("joint", "reference_window", "window", "Reference window (s)",
     "[start, end] of the period that sets the zero of dF/F, for every "
     "recording; empty: chosen for each recording. A recording can have "
     "a window of its own (the settings of the recording)."),
    ("joint", "gap_step_s", "number or null",
     "Free step at rejected intervals of at least (s)",
     "Rejected intervals at least this long get a free step; empty: none do "
     "but those marked 'instrument'."),
    ("joint", "gap_step_kind", "choice", "Step at a rejected interval",
     "What the step across a rejected interval is, unless the interval is "
     "marked otherwise. instrument: a change of the instrument, such as "
     "fibre movement or a change of power; both baselines step, so dF/F "
     "does not. keep: a change that may be real, such as a response to an "
     "injection; the step of the sensor relative to the control stays in "
     "dF/F."),
    ("joint", "min_step", "number or null", "Minimum step (fraction of the level)",
     "Detected steps smaller than this fraction of the level are pruned; "
     "empty or 0: none are."),
    ("joint", "n_starts", "whole", "Starts of each stage", "1: the usual start only."),
    ("joint", "seed", "whole", "Seed",
     "Seed of the generator that draws the random starts."),
)

# What a value of each key of the sections of settings has to be (see
# _value).
_KINDS = {
    section: {key: kind for s, key, kind, _, _ in _FIELDS if s == section}
    for section in ("detrend", "joint")
}
_SETTINGS = {"detrend": DetrendSettings, "joint": JointSettings}
# The values that a key of the kind "choice" can take, by its name.
_CHOICES = {"joint.gap_step_kind": GAP_STEP_KINDS}
# Keys of earlier versions that this one does not have, by their name,
# and what took their place.
_REMOVED = {
    "joint.fixed_steps": (
        "'joint.fixed_steps' is no longer a setting: a known change of the "
        "instrument is a rejected interval marked 'instrument' (the column "
        "'step' of the rejections file; the dashboard and the desktop app "
        "mark it). `behapy convert <project root> --apply` turns fixed steps "
        "into such intervals."
    ),
}
assert all(
    tuple(_KINDS[name]) == tuple(f.name for f in fields(cls))
    for name, cls in _SETTINGS.items()
)


def preprocess_config_path(root):
    """Path of the preprocess config of the project folder ``root``."""
    return Path(root) / "etc/preprocess.json"


def _is_whole(value) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _plain(value):
    """A numpy number as the Python number it equals; anything else as it is."""
    return value.item() if hasattr(value, "item") else value


def _value(name: str, kind: str, value):
    """``value`` as the config keeps it; ValueError if it is not of ``kind``.

    Args:
        name: The key as ``section.key``, for the message.
        kind: ``"bool"``, ``"whole"`` (a whole number), ``"number"`` (a
            finite number), ``"seconds"`` (a finite number that is not
            negative), ``"number or null"``, ``"numbers or null"``
            (a list of numbers), ``"window"`` (null, or two times with
            the first before the second) or ``"choice"`` (one of
            ``_CHOICES[name]``). A boolean is not a number.
        value: The value given.

    Returns:
        The value: a number as it is given, a list of numbers as a list,
        the times of a window as floats.
    """
    if kind == "bool":
        if isinstance(value, bool):
            return value
        expected = "true or false"
    elif kind == "whole":
        if _is_whole(value):
            return _plain(value)
        expected = "a whole number"
    elif kind == "number":
        if _is_number(value):
            return _plain(value)
        expected = "a number"
    elif kind == "seconds":
        if _is_number(value) and value >= 0:
            return _plain(value)
        expected = "a number of seconds that is not negative"
    elif kind == "number or null":
        if value is None or _is_number(value):
            return _plain(value)
        expected = "a number or null"
    elif kind == "numbers or null":
        if value is None:
            return None
        if isinstance(value, (list, tuple)) and all(_is_number(v) for v in value):
            return [_plain(v) for v in value]
        expected = "a list of numbers or null"
    elif kind == "window":
        if value is None:
            return None
        if (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and all(_is_number(v) for v in value)
            and value[0] < value[1]
        ):
            return [float(value[0]), float(value[1])]
        expected = "null or [start, end] in seconds with start < end"
    elif kind == "choice":
        choices = _CHOICES[name]
        if isinstance(value, str) and value in choices:
            return value
        expected = f"one of {', '.join(map(repr, choices))}"
    else:  # pragma: no cover
        raise AssertionError(kind)
    raise ValueError(f"'{name}' must be {expected}, not {value!r}.")


def _unknown(name: str, where: str, known) -> ValueError:
    return ValueError(
        f"Unknown key '{name}' ({where} has the keys: {', '.join(known)})."
    )


def _section(name: str, values, known) -> dict:
    """The dict of one section; ValueError for anything else or an unknown key."""
    if not isinstance(values, dict):
        raise ValueError(
            f"'{name}' must be a section (a JSON object with the keys: "
            f"{', '.join(known)}), not {values!r}."
        )
    for key in values:
        if f"{name}.{key}" in _REMOVED:
            raise ValueError(_REMOVED[f"{name}.{key}"])
        if key not in known:
            raise _unknown(f"{name}.{key}", f"the section '{name}'", known)
    return values


def _method(reference_type: str, method) -> str:
    """A method name of the section ``normalisation``, checked."""
    name = f"normalisation.{reference_type}"
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(
            f"'{name}' is {method!r}, which is not a normalisation method "
            f"(valid: {', '.join(METHODS)})."
        )
    if reference_type == "raw" and METHODS[method].needs_control:
        free = [m for m in METHODS if not METHODS[m].needs_control]
        raise ValueError(
            f"'{name}' is {method!r}, which needs a control channel. A signal "
            f"without a reference channel takes one of: {', '.join(free)}."
        )
    return method


def check_config_dict(d) -> dict:
    """Checked copy of a whole or partial config in the dict form.

    Args:
        d: A dict with any of the keys of the dict form (see the module
            docstring).

    Returns:
        A dict with the keys that ``d`` holds and their values as the
        config keeps them.

    Raises:
        ValueError: If ``d`` is not a dict, holds a section or key that
            the dict form does not have (named as ``section.key``, with
            the keys that the section does have), a method name that is
            not a method, a method that needs a control under ``raw``,
            or a value of the wrong kind.
    """
    top = [f.name for f in fields(PreprocessConfig)]
    if not isinstance(d, dict):
        raise ValueError(
            f"A preprocess config must be a JSON object (a dict), not {d!r}."
        )
    out = {}
    for key, value in d.items():
        if key == "default_derivative":
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"'default_derivative' must be the name of a derivative or "
                    f"null, not {value!r}."
                )
            out[key] = value
        elif key == "downsample_factor":
            out[key] = _value(key, "whole", value)
        elif key == "reject_start_s":
            out[key] = _value(key, "seconds", value)
        elif key == "normalisation":
            out[key] = {
                k: _method(k, v)
                for k, v in _section(key, value, REFERENCE_TYPES).items()
            }
        elif key in _KINDS:
            kinds = _KINDS[key]
            out[key] = {
                k: _value(f"{key}.{k}", kinds[k], v)
                for k, v in _section(key, value, tuple(kinds)).items()
            }
        else:
            raise _unknown(str(key), "a preprocess config", top)
    return out


def _default_normalisation() -> dict:
    return {
        "raw": "detrend",
        "isosbestic": "joint",
        "control": "joint",
        "ratiometric": "joint",
    }


@dataclass
class PreprocessConfig:
    """The preprocess config: downsampling, start rejection, methods and settings.

    Attributes:
        default_derivative: Name of the derivative that ``Dataset`` uses
            where a call names none; None: a call has to name it.
        downsample_factor: The raw recording is downsampled by this
            whole factor before anything else (1: not at all).
        reject_start_s: Seconds at the start of each recording, from
            its first sample, that are rejected along with its rejected
            intervals (``behapy.fp.reject``), for example where the
            signal falls faster at light-on than the bleaching fit can
            follow. 0: none. The rejections file is not changed.
        normalisation: The method (a key of ``behapy.fp.METHODS``) for a
            signal channel, by the type of its reference channel:
            ``raw`` (a signal without a reference; its method must not
            need a control), ``isosbestic``, ``control``,
            ``ratiometric``.
        detrend: The settings of the method ``detrend``.
        joint: The settings of the method ``joint``. ``debleach`` and
            ``sequential`` have no settings.

    An instance made directly is not checked; ``from_dict`` checks, and
    so does ``Dataset.save_config`` before it writes.
    """

    default_derivative: str | None = None
    downsample_factor: int = 64
    reject_start_s: float = 0.0
    normalisation: dict[str, str] = field(default_factory=_default_normalisation)
    detrend: DetrendSettings = field(default_factory=DetrendSettings)
    joint: JointSettings = field(default_factory=JointSettings)

    @classmethod
    def from_dict(cls, d: dict | None = None) -> PreprocessConfig:
        """The config that a whole or partial dict in the dict form gives.

        Args:
            d: A dict with any of the keys of the dict form; a key that
                is absent has its default. None: the defaults.

        Returns:
            The config. A number is kept as it is given (the integer 50
            stays an integer), so ``from_dict(d).to_dict()`` returns the
            values of a whole ``d``; the times of ``reference_window``
            are kept as floats.

        Raises:
            ValueError: As check_config_dict.
        """
        checked = check_config_dict({} if d is None else d)
        config = cls()
        if "default_derivative" in checked:
            config.default_derivative = checked["default_derivative"]
        if "downsample_factor" in checked:
            config.downsample_factor = checked["downsample_factor"]
        if "reject_start_s" in checked:
            config.reject_start_s = checked["reject_start_s"]
        config.normalisation.update(checked.get("normalisation", {}))
        for name, settings_class in _SETTINGS.items():
            values = {
                k: tuple(v) if isinstance(v, list) else v
                for k, v in checked.get(name, {}).items()
            }
            setattr(config, name, settings_class(**values))
        return config

    def to_dict(self) -> dict:
        """The dict form of the config: what a config file holds.

        Returns:
            A new dict with the six keys of the dict form, in their
            order, with a list where a setting holds a tuple. It is
            written by ``json`` and read back without a change.
        """
        return {
            "default_derivative": self.default_derivative,
            "downsample_factor": self.downsample_factor,
            "reject_start_s": self.reject_start_s,
            "normalisation": dict(self.normalisation),
            "detrend": self.detrend.to_dict(),
            "joint": self.joint.to_dict(),
        }

    def with_overrides(self, overrides: dict) -> PreprocessConfig:
        """A new config in which the keys of ``overrides`` replace those of this one.

        Args:
            overrides: A partial config in the dict form, for example
                ``{"joint": {"n_starts": 4}}``. It is checked as
                ``from_dict`` checks.

        Returns:
            A new config. A key that ``overrides`` holds has its value;
            the other keys, those of the same section among them, have
            the values of this config, which is not changed.

        Raises:
            ValueError: As check_config_dict.
        """
        merged = self.to_dict()
        for key, value in check_config_dict(overrides).items():
            if isinstance(value, dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
        return type(self).from_dict(merged)


def _config_fields() -> tuple[ConfigField, ...]:
    defaults = PreprocessConfig()
    without_control = tuple(m for m in METHODS if not METHODS[m].needs_control)
    out = []
    for section, key, kind, label, help_ in _FIELDS:
        if section is None:
            default = getattr(defaults, key)
        elif section == "normalisation":
            default = defaults.normalisation[key]
        else:
            default = getattr(getattr(defaults, section), key)
        choices = None
        if kind == "method":
            choices = without_control if key == "raw" else tuple(METHODS)
        elif kind == "choice":
            choices = _CHOICES[f"{section}.{key}"]
        out.append(ConfigField(section, key, kind, default, label, help_, choices))
    return tuple(out)


# Every key of the dict form but default_derivative, which names a
# derivative and is no setting of preprocessing, in the order of the
# dict form.
CONFIG_FIELDS = _config_fields()
