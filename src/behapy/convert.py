"""Move a project to behapy 0.9.0 from an earlier version.

Run as::

    behapy convert <project root> [--apply] [--scripts PATH ...] [--report FILE]

or as ``python -m behapy.convert`` with the same arguments.

Without ``--apply`` nothing is written: the converter prints what it
would change, and a report on the analysis scripts of the project. With
``--apply`` it writes three kinds of file and nothing else:

- ``etc/preprocess.json``. The options and sections that no longer
  exist are dropped, ``downsample.factor`` becomes ``downsample_factor``
  and the sections ``debleach`` and ``sequential``, which have no
  settings, go. Everything else stays, in the order of the file. The
  file is first copied beside itself as ``preprocess.json.before-convert``,
  and such a copy is never overwritten. What the converter cannot map
  is left as it is and reported, and the file does not load until it is
  set by hand: a method name that is not a method (the converter guesses
  none) and a key that is neither current nor removed.
- The settings of a recording. For each
  ``<stem>_joint-settings.json`` under ``derivatives/preprocess/`` it
  writes ``<stem>_preprocess.json`` beside it, with the
  ``reference_window`` of the old file under the key ``joint``, and
  then renames the old file to
  ``<stem>_joint-settings.json.before-convert``. Where
  ``<stem>_preprocess.json`` exists already, nothing is written or
  renamed for that recording. A ``<stem>_preprocess.json`` that has
  ``joint.fixed_steps`` is rewritten without it, after a copy as for
  the config.
- The rejections files ``<stem>_rejected-intervals.csv``, for the
  fixed steps of the joint fit. They are no longer a setting: a step
  of the light is now a rejected interval marked ``instrument``
  (``behapy.fp.steps``). Each fixed time becomes a rejected interval of
  2 s around it, marked so, or marks the rejected interval that holds
  it already. A recording takes its own fixed steps
  (``fixed_steps`` of its settings file), or else those of the project
  (``joint.fixed_steps`` of the config), which the config and the
  settings files then lose. A rejections file is rewritten after a
  copy, as the config is, and before the config and the settings, so
  that a run that stops halfway loses no time. A recording without a
  rejections file gets none: its times are in the report.

A second run changes nothing. The converter never writes a script,
anything under ``rawdata/`` or a preprocessed file, and ``--report
FILE`` refuses a file that exists.

The report also has the data of the project, which is read and never
written (``check_data``): the number of raw recordings and how many of
them have no rejections file, which ``preprocess`` leaves out; every
derivative with its number of recordings and its format; and the
recordings that have preprocessed data and no rejections file. A
derivative that an earlier version of behapy wrote is of the old
format: it is left as it is, this version does not read it, and
``preprocess`` writes nothing into its folder, so a new derivative
needs another name.

The report on scripts lists, for every ``.py`` file under
``<project root>/scripts`` (or what ``--scripts`` names), every import
of ``behapy`` and every use of a name that changed, with its line, the
new form and one sentence on what changed. Uses are found through the
imports of the file, also under an alias (``from behapy.fp import
load_raw as lr``) and a module alias (``import behapy.fp as fp``). A
name that is passed on under another name or reached with ``getattr``
is not followed, and a local variable that has the name of an import is
taken for it. A file that does not parse as Python is searched as text
and listed as such.

In a script that imports ``behapy`` the report also lists every
expression that reads or sets ``event_id`` as a column of a frame
(``events.event_id``, ``events["event_id"]``, ``events[["duration",
"event_id"]]``, ``events.loc[rows, "event_id"]``): in an events frame
``event_id`` is a level of the index. These are found by their form,
not through the imports, so some may be frames that hold no events. In
the same way it lists every use of ``.attrs``, where behapy keeps
nothing any more, and every subscript that holds the name of a stored
column of an earlier version (``"raw_fit"``, ``"fhp"``, ``"flp"``,
``"z"``, ``"g_est"``, ``"noise"``, ``"raw_error_fit"``, ``"df_diff"``,
``"dff_fit"``, ``"control_fit"``); some of these may not concern
behapy.

``TABLE`` holds the names that changed, and ``CONFIG_KEYS`` the keys of
the preprocess config. This module needs the standard library only, so
it does not import ``behapy.config``.
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import math
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "BACKUP_SUFFIX",
    "CONFIG_KEYS",
    "METHOD_NAMES",
    "METHODS_WITHOUT_CONTROL",
    "REMOVED_KEYS",
    "REMOVED_SECTIONS",
    "REMOVED_NOTES",
    "CHANGES",
    "Rule",
    "TABLE",
    "EVENT_ID_COLUMN",
    "ATTRS_USE",
    "OLD_COLUMNS",
    "CURRENT_FORMAT",
    "Finding",
    "ScriptReport",
    "scan_source",
    "scan_script",
    "find_scripts",
    "rewrite_file",
    "convert_config",
    "FileChange",
    "DerivativeCheck",
    "DataCheck",
    "check_data",
    "Conversion",
    "convert_project",
    "format_report",
    "DESCRIPTION",
    "add_arguments",
    "run",
    "main",
]

# What is put after the name of a file for the copy made before it is
# rewritten.
BACKUP_SUFFIX = ".before-convert"

# A fixed step of an earlier version becomes a rejected interval of
# this length around its time, marked "instrument".
FIXED_STEP_REJECTION_S = 2.0

# The dict form of behapy.config.PreprocessConfig, which is what
# etc/preprocess.json holds: its keys, and for a section the keys of the
# section. A unit test compares this with PreprocessConfig().to_dict().
CONFIG_KEYS = {
    "default_derivative": None,
    "downsample_factor": None,
    "reject_start_s": None,
    "normalisation": ("raw", "isosbestic", "control", "ratiometric"),
    "detrend": ("hp_numtaps", "hp_cutoff", "lp_numtaps", "lp_cutoff", "scale"),
    "joint": (
        "inverted_sensor",
        "control_ranges",
        "control_min_samples",
        "control_max_coefficient",
        "reference_window",
        "gap_step_s",
        "gap_step_kind",
        "min_step",
        "n_starts",
        "seed",
    ),
}
# The keys of behapy.fp.METHODS, and those of them that need no control
# channel (the methods that "normalisation.raw" can name).
METHOD_NAMES = ("joint", "sequential", "debleach", "detrend")
METHODS_WITHOUT_CONTROL = ("debleach", "detrend")

# Options of earlier versions that no longer exist, per config section.
REMOVED_KEYS = {
    "joint": (
        "window_length",
        "step",
        "method",
        "maxiter",
        "weights",
        "autoweight",
        "fit_noise_scale",
    ),
    "debleach": (
        "fit_points",
        "dynamic_fit",
        "window_length",
        "step",
    ),
    "sequential": (
        "fit_signal_limit",
        "inverted_sensor",
        "dynamic_fit",
        "window_length",
        "step",
    ),
    # Names from before the high-pass and low-pass settings were
    # called hp_* and lp_*.
    "detrend": (
        "numtaps",
        "cutoff",
    ),
}

# Whole sections of earlier versions that no longer exist.
REMOVED_SECTIONS = ("exp_fit", "smooth")

# What the report adds for a removed option (as "section.key") or
# section: what the fit does now, or the option that replaced it.
REMOVED_NOTES = {
    "debleach.fit_points": "the fit now uses all samples",
    "sequential.fit_signal_limit": "the fit now uses all samples",
    "detrend.numtaps": "the high-pass filter is set by 'detrend.hp_numtaps'",
    "detrend.cutoff": "the high-pass filter is set by 'detrend.hp_cutoff'",
    "smooth": (
        "the low-pass filter is set by 'detrend.lp_numtaps' and "
        "'detrend.lp_cutoff'"
    ),
    "exp_fit": (
        "the single-channel fit is the method 'debleach', which uses all "
        "samples and has no options"
    ),
}

# The settings file of a recording: that of earlier versions, which held
# two settings of the joint fit, and the partial config that replaces it.
OLD_SETTINGS_SUFFIX = "_joint-settings.json"
SETTINGS_SUFFIX = "_preprocess.json"
OLD_SETTINGS_KEYS = ("reference_window", "fixed_steps")
# The rejections file of a recording, and its columns.
REJECTIONS_SUFFIX = "_rejected-intervals.csv"

# What can happen to a name.
CHANGES = ("moved", "renamed", "new arguments", "new result", "removed")


@dataclass(frozen=True)
class Rule:
    """One public name that changed.

    Args:
        module: The module that held the name, for example ``"behapy.fp"``.
        name: The name in that module.
        change: What happened to it, one of ``CHANGES``.
        new: The new form, as it is written in a script; empty when there
            is none.
        note: One sentence for the report.
        released: False for a name that no earlier release of behapy
            had. The report on scripts names it as any other, and
            CHANGELOG.md lists only the names of releases.
    """

    module: str
    name: str
    change: str
    new: str
    note: str
    released: bool = True


_ROLLING = (
    "The rolling-window fits are gone; behapy.fp.joint_fit_arrays is the "
    "step-aware joint fit."
)
_EVENTS = (
    "Events are an events frame: event_id is a level of the index, after the "
    "recording levels and onset, and no longer a column "
    "(events.set_index('event_id', append=True) gives that form); a frame with "
    "the column raises ValueError."
)
_BUILD = "behapy.templates.build_templates(data, events, window, fs=fs, pooling=pooling)"
_SCALES = "behapy.templates.fit_event_scales(data, events, templates, fs=fs)"
_LEVEL1 = (
    "build_templates takes the sampling rate fs and pooling by name, and neither "
    "has a default: pooling is 'all', 'recording', behapy.templates.Group(levels) "
    "or behapy.templates.Shrink(levels, penalty, block_s, folds), which hold what "
    "were the arguments levels, penalty, cv_block_s and cv_folds. event_scales is "
    "now weights, and valid is gone: a rejected sample is NaN in the data. It "
    "returns a behapy.templates.TemplateFit whose field templates is the Series, "
    "named 'template' with the level event_id (it was 'beta' with the level "
    "event); penalties and cv_error are fields of the result, not attrs. "
)
_LEVEL2 = (
    "fit_event_scales takes the sampling rate fs by name and a TemplateFit or "
    "its Series of templates; valid is gone: a rejected sample is NaN in the "
    "data. It returns one table with a row per event (scale, cluster, "
    "cluster_intercept, n_samples, status), indexed as the events are: event_id "
    "is a level of its index, not a column. The scales are zero or above; "
    "non_negative=False gives the unconstrained scales of earlier versions. "
)
# The same for the functions of behapy.events, whose arguments were
# levels, event_scales, intercepts and data_fit.
_EVENTS_LEVEL1 = (
    "build_templates takes the sampling rate fs and pooling by name, and neither "
    "has a default: pooling is 'all' for what levels=None did, "
    "behapy.templates.Group(levels) for a grouping by levels, 'recording' for a "
    "template per recording, or behapy.templates.Shrink(levels, penalty, "
    "block_s, folds) for partial pooling. event_scales is now weights; "
    "intercepts and data_fit are gone, and an intercept per recording is fitted "
    "unless intercept=False. It returns a behapy.templates.TemplateFit whose "
    "field templates is the Series, named 'template' with the level event_id "
    "(it was 'beta' with the level event). "
)
_EVENTS_LEVEL2 = (
    "fit_event_scales takes the sampling rate fs by name and a TemplateFit or "
    "its Series of templates, and data_fit is gone. It returns one table with a "
    "row per event (scale, cluster, cluster_intercept, n_samples, status), "
    "indexed as the events are: event_id is a level of its index, not a column. "
    "The scales are zero or above; non_negative=False gives the unconstrained "
    "scales of earlier versions. "
)
_DENSE_LEVEL1 = (
    "The dense regression is gone: build_templates fits the templates without a "
    "design matrix. " + _EVENTS_LEVEL1 + _EVENTS
)
_DENSE_LEVEL2 = (
    "The dense regression is gone: fit_event_scales fits the scale of every "
    "event without a design matrix. " + _EVENTS_LEVEL2 + _EVENTS
)
_SOLVER = (
    "behapy.templates no longer re-exports the name; it is in the module of the "
    "solvers, which keep their own conventions (data.attrs['fs'], an event_id "
    "column, templates named 'beta' with a level event)."
)
_ERT = (
    "The deprecated matrix of event-related transients is gone; extract_erts returns "
    "the traces as a frame."
)
_DS = "behapy.dataset.Dataset(root)"
_OVERRIDES = (
    "The settings of a recording are a partial preprocess config in "
    "<stem>_preprocess.json: the two settings of the joint fit are under its "
    "key 'joint', and the file can set any key of the config but "
    "default_derivative."
)
_FRAME = (
    "The frame functions are gone. A recording is normalised with "
    "behapy.fp.normalise(raw, config), where raw is a behapy.containers.Raw "
    "(Dataset.load_raw returns one, and Raw(frame, fs, types, references) makes "
    "one from a frame) and config is a behapy.config.PreprocessConfig that "
    "names the method for each type of reference channel"
)
_CONFIG = (
    "The preprocess config is a behapy.config.PreprocessConfig. A key that it "
    "does not have and a method name that is not a method raise ValueError; "
    "behapy convert rewrites a config file of an earlier version."
)
_SUBMODULE = "behapy.fp no longer re-exports the name; it is where it was defined."
_REC = (
    "The recording is a behapy.dataset.RecordingId(subject, session, task, run, "
    "label) in place of the five names."
)
_RAW = (
    "It returns a behapy.containers.Raw: the frame of the channels is raw.data, "
    "and raw.fs, raw.types and raw.references are what the attrs of the frame "
    "held."
)
_PRE = (
    "a behapy.containers.Preprocessed: pre[signal] has the columns of one "
    "signal under the names dff (was g_est of the joint fit and debleach), raw, "
    "baseline (was raw_fit), control_raw, control_baseline (was raw_fit of the "
    "control), control_ratio (was noise of the joint fit), highpass (was fhp) "
    "and lowpass (was flp); pre.z(signal) is the z-score, which is no longer a "
    "column; and pre.fs and pre.fits (was attrs['fit_params']) are fields."
)
_OLD_DATA = (
    "A derivative that an earlier version of behapy wrote raises "
    "behapy.containers.OldFormatError: that version reads it, and "
    "preprocess writes the new format under another derivative name."
)
_SIGNAL = (
    "signal is a behapy.containers.Raw or a frame of channels, and attrs are "
    "not read."
)
_DISCONNECTS = "behapy.fp.find_disconnects(signal, pad=2.0, fs=None)"
_DISCONNECTS_NOTE = (
    "find_disconnects no longer looks for shifts of a running mean: it marks "
    "the samples at which a channel, or the whole fibre, has lost its light, "
    "and returns them as intervals. Its thresholds are constants of "
    "behapy.fp.rejection, and it has no other arguments than pad and fs. "
    "signal is a behapy.containers.Raw, or a frame of channels with its "
    "sampling rate as fs=; attrs are not read."
)
_FS = (
    "The sampling rate of the data is the keyword argument fs, which has no "
    "default; data.attrs is not read. "
)

TABLE = (
    # Removed: the rolling fits and the dense regression.
    Rule("behapy.fp", "FitPointsLiteral", "removed", "",
         "The option fit_points is gone: debleach and sequential fit a double "
         "exponential through all samples."),
    Rule("behapy.fp", "JOINT_PARAM_NAMES", "removed", "",
         "The parameters of the joint fit are under 'baselines' in the fit record, "
         "fits[signal] of the behapy.containers.Preprocessed that behapy.fp.normalise "
         "returns."),
    Rule("behapy.fp", "err_dblexp", "removed", "behapy.fp.baseline.fit_dblexp(t, F)",
         "The residual of the double exponential is private; fit_dblexp fits it."),
    Rule("behapy.fp", "err_joint_rolling", "removed", "", _ROLLING),
    Rule("behapy.fp", "guess_x0", "removed", "behapy.fp.starting_point(t, Fa, Fb)",
         "starting_point returns the start and the bounds of the joint fit, (x0, bounds)."),
    Rule("behapy.fp", "joint_bounds", "removed", "behapy.fp.starting_point(t, Fa, Fb)",
         "starting_point returns the start and the bounds of the joint fit, (x0, bounds)."),
    Rule("behapy.fp", "joint_fit_run", "removed", "behapy.fp.joint_fit_arrays(t, Fa, Fb, fs)",
         _ROLLING),
    Rule("behapy.fp", "rolling_err_weights", "removed", "", _ROLLING),
    Rule("behapy.fp", "solve_dblexp", "removed", "behapy.fp.baseline.fit_dblexp(t, F)",
         "fit_dblexp fits the double exponential through all samples and returns "
         "its four shape parameters."),
    Rule("behapy.fp", "solve_dblexp_rolling", "removed",
         "behapy.fp.baseline.fit_dblexp(t, F)",
         "The rolling-window fit is gone; fit_dblexp fits through all samples."),
    Rule("behapy.fp", "solve_joint_rolling_err", "removed",
         "behapy.fp.joint_fit_arrays(t, Fa, Fb, fs)", _ROLLING),
    Rule("behapy.events", "build_design_matrix", "removed",
         _BUILD, _DENSE_LEVEL1),
    Rule("behapy.events", "build_design_matrices", "removed",
         _BUILD, _DENSE_LEVEL1),
    Rule("behapy.events", "regress", "removed",
         _BUILD, _DENSE_LEVEL1),
    Rule("behapy.events", "regress_levels", "removed",
         _BUILD, _DENSE_LEVEL1),
    Rule("behapy.events", "build_event_design_matrix", "removed",
         _SCALES, _DENSE_LEVEL2),
    Rule("behapy.events", "regress_events", "removed",
         _SCALES, _DENSE_LEVEL2),
    Rule("behapy.events", "build_ert_matrix", "removed",
         "behapy.events.extract_erts(data, events, window)", _ERT),
    Rule("behapy.events", "build_ert_matrices", "removed",
         "behapy.events.extract_erts(data, events, window)", _ERT),
    # Recordings are loaded, stored and listed through Dataset.
    Rule("behapy.fp", "load_raw", "moved", f"{_DS}.load_raw(rec)",
         _REC + " " + _RAW + " The channels are sorted by name, and channels of "
         "different lengths are cut to the shortest with a warning. A recording "
         "without raw data raises FileNotFoundError."),
    Rule("behapy.fp", "load_raw_parquet", "removed", f"{_DS}.load_raw(rec)",
         "load_raw reads a recording stored as one parquet file and one stored "
         "per channel. " + _RAW + " " + _REC),
    Rule("behapy.fp", "load_channel", "removed", f"{_DS}.load_raw(rec)",
         "load_raw reads all channels of a recording; raw_path(rec, channel) is "
         "the file of one. " + _RAW + " " + _REC),
    Rule("behapy.fp", "preprocess", "moved",
         f"{_DS}.preprocess(rec, name=None, overwrite=False)",
         _REC + " It returns a behapy.dataset.PreprocessStatus (WRITTEN, EXISTS, "
         "NO_REJECTIONS_FILE, OLD_FORMAT) in place of True or False; only WRITTEN "
         "is true in a condition. It stores the columns of a recording as "
         "(signal, quantity) and writes nothing into a derivative that an "
         "earlier version of behapy wrote (OLD_FORMAT): such a derivative stays "
         "as it is, and the new one needs another name."),
    Rule("behapy.fp", "load_preprocessed_fibre", "moved",
         f"{_DS}.load_preprocessed(rec, name=None)",
         _REC + " The derivative comes after it. It returns " + _PRE + " A "
         "recording that is not in the derivative raises FileNotFoundError, where "
         "None was returned. " + _OLD_DATA),
    Rule("behapy.fp", "load_rejections", "moved", f"{_DS}.load_rejections(rec)",
         _REC + " It returns None for a recording without a rejections file."),
    Rule("behapy.fp", "save_rejections", "moved",
         f"{_DS}.save_rejections(rec, intervals)",
         _REC + " The intervals come after it."),
    Rule("behapy.fp", "load_joint_settings", "moved",
         f"{_DS}.load_overrides(rec)", _OVERRIDES + " " + _REC, released=False),
    Rule("behapy.fp", "save_joint_settings", "moved",
         f"{_DS}.save_overrides(rec, {{'joint': settings}})",
         _OVERRIDES + " " + _REC + " The settings come after it.", released=False),
    Rule("behapy.events", "load_events", "moved",
         f"{_DS}.load_events(rec) or {_DS}.load_events(**filters)",
         "With a RecordingId it returns the events of its run, indexed by onset "
         "and event_id; with filters (subject=..., session=..., ...) those of "
         "every raw recording selected, indexed by the five names, onset and "
         "event_id. event_id is a level of the index and no longer a column, and "
         "the rows are sorted by the index. The form with the name of a "
         f"derivative is gone: {_DS}.derivative(name).events holds the events of "
         "its recordings. No raw recording raises FileNotFoundError."),
    Rule("behapy.pathutils", "get_session_root", "moved",
         f"{_DS}.session_path(rec, name=None)",
         "The folder of the session under rawdata, or under derivatives/<name>; "
         "the base folder is no longer an argument. " + _REC),
    Rule("behapy.pathutils", "get_events_path", "moved",
         f"{_DS}.events_path(rec, name='events')",
         "The events file belongs to the run: give any recording of that run. "
         + _REC),
    Rule("behapy.pathutils", "get_raw_fibre_path", "moved",
         f"{_DS}.raw_path(rec, channel=None, ext=None)", _REC),
    Rule("behapy.pathutils", "get_rejected_intervals_path", "moved",
         f"{_DS}.rejections_path(rec)", _REC),
    Rule("behapy.pathutils", "get_joint_settings_path", "moved",
         f"{_DS}.overrides_path(rec)", _OVERRIDES + " " + _REC, released=False),
    Rule("behapy.pathutils", "get_preprocessed_fibre_path", "removed",
         f"{_DS}.preprocessed_path(rec, name=None, ext='parquet')",
         "The old function pointed into derivatives/preprocess whatever the "
         "derivative; preprocessed_path gives the file of a recording in the "
         "derivative that is named. " + _REC),
    Rule("behapy.pathutils", "get_session_meta_path", "removed", "",
         "It had no caller and has no replacement; the path was "
         "<root>/session-meta.csv."),
    Rule("behapy.pathutils", "list_recordings", "moved", f"{_DS}.recordings(**filters)",
         "It returns each raw recording once, sorted, as a RecordingId, where it "
         "returned one named tuple with file_path per file. The Dataset takes the "
         "project root, not its rawdata folder."),
    Rule("behapy.pathutils", "list_channels", "removed", f"{_DS}.load_raw(rec)",
         "load_raw reads all channels of a recording, and the columns of its "
         "raw.data are their names; raw_path(rec, channel) is the file of one. "
         + _REC),
    Rule("behapy.pathutils", "list_preprocessed", "moved",
         f"{_DS}.preprocessed(name=None, **filters)",
         "It returns each recording of the derivative once, sorted, as a "
         "RecordingId, where it returned named tuples with file_path; "
         "preprocessed_path(rec, name) is the file."),
    Rule("behapy.pathutils", "preprocess_config_path", "moved", f"{_DS}.config_path()",
         "Also behapy.config.preprocess_config_path(root)."),
    Rule("behapy.utils", "load_preprocessed_experiment", "moved",
         f"{_DS}.derivative(name=None, **filters)",
         "It returns a behapy.containers.Derivative in place of the named tuple "
         "(recordings, dff, events): der.dff(signal) and der.z(signal) are one "
         "Series for all recordings, indexed by the five names and time, and "
         "raise ValueError when the recordings were normalised with different "
         "methods (mixed_methods='allow' returns them); der.recordings has one "
         "row per recording and signal, with its method and sampling rate; "
         "der.fs(signal) is the sampling rate; der.events are the events; and "
         "der.load(rec) is one recording. A derivative without any recording "
         "raises FileNotFoundError, where a tuple of None was returned. "
         + _OLD_DATA),
    # find_disconnects is the loss-of-light rule.
    Rule("behapy.fp", "find_discontinuities", "removed", _DISCONNECTS,
         _DISCONNECTS_NOTE),
    # The methods behind one registry, and the config as a class.
    Rule("behapy.fp", "joint_fit", "removed",
         "behapy.fp.normalise(raw, config) or "
         "behapy.fp.joint_fit_arrays(t, Fa, Fb, fs, ...)",
         _FRAME + " ('joint') and holds its settings in config.joint; "
         "joint_fit_arrays is the fit on arrays."),
    Rule("behapy.fp", "sequential_fit", "removed",
         "behapy.fp.normalise(raw, config) or "
         "behapy.fp.sequential_fit_arrays(t, Fa, Fb)",
         _FRAME + " ('sequential'); sequential_fit_arrays is the fit on arrays."),
    Rule("behapy.fp", "debleach", "removed",
         "behapy.fp.normalise(raw, config) or behapy.fp.debleach_arrays(t, F)",
         _FRAME + " ('debleach'); debleach_arrays is the fit on arrays."),
    Rule("behapy.fp", "detrend", "removed",
         "behapy.fp.normalise(raw, config) or behapy.fp.detrend_arrays(F, fs, ...)",
         _FRAME + " ('detrend') and holds its settings in config.detrend; "
         "detrend_arrays is the filter on arrays. behapy.fp.detrend is now the "
         "module that holds it."),
    Rule("behapy.fp", "smooth", "removed", "behapy.fp.detrend_arrays(F, fs, ...).flp",
         "The low-pass filtered channel is flp of the result of detrend_arrays."),
    Rule("behapy.fp", "get_normalisation_method", "removed",
         "behapy.config.PreprocessConfig().normalisation[reference_type]",
         "The method of a signal is the entry of config.normalisation for the "
         "type of its reference channel ('raw' without one); behapy.fp.METHODS "
         "holds the methods. An invalid name raises; it is not replaced."),
    Rule("behapy.fp", "is_reference_type", "removed",
         "channel_type in ('isosbestic', 'control', 'ratiometric')",
         "The types of a reference channel are the keys of config.normalisation "
         "other than 'raw'."),
    Rule("behapy.fp", "get_signal_channels", "removed",
         "[ch for ch, kind in raw.types.items() if kind == 'signal']",
         "The signal channels are those typed 'signal' in the field types of a "
         "behapy.containers.Raw."),
    Rule("behapy.fp", "Event", "moved", "behapy.fp.io.Event", _SUBMODULE),
    Rule("behapy.fp", "series_like", "removed", "",
         "Nothing called it. It made pd.Series(default, index=frame.index, "
         "name=name) and copied the attrs of the frame, where behapy keeps "
         "nothing any more."),
    Rule("behapy.fp", "downsample_factor", "moved", "behapy.fp.io.downsample_factor",
         _SUBMODULE),
    Rule("behapy.fp", "map_events", "moved", "behapy.fp.io.map_events", _SUBMODULE),
    Rule("behapy.fp", "epoch_events", "moved", "behapy.fp.io.epoch_events", _SUBMODULE),
    Rule("behapy.fp", "fit_dblexp", "moved", "behapy.fp.baseline.fit_dblexp",
         _SUBMODULE),
    Rule("behapy.fp", "CONTROL_RANGES", "moved", "behapy.fp.control.CONTROL_RANGES",
         _SUBMODULE),
    Rule("behapy.fp", "CONTROL_MIN_SAMPLES", "moved",
         "behapy.fp.control.CONTROL_MIN_SAMPLES", _SUBMODULE),
    Rule("behapy.fp", "CONTROL_MAX_COEFFICIENT", "moved",
         "behapy.fp.control.CONTROL_MAX_COEFFICIENT", _SUBMODULE),
    Rule("behapy.fp", "CONTROL_FILTER_ORDER", "moved",
         "behapy.fp.control.CONTROL_FILTER_ORDER", _SUBMODULE),
    Rule("behapy.fp", "CONTROL_FLAG_Z", "moved", "behapy.fp.control.CONTROL_FLAG_Z",
         _SUBMODULE),
    Rule("behapy.fp", "CONTROL_RATIO_FLOOR", "moved",
         "behapy.fp.control.CONTROL_RATIO_FLOOR", _SUBMODULE),
    Rule("behapy.fp", "MIN_STEP", "moved", "behapy.fp.steps.MIN_STEP", _SUBMODULE, released=False),
    Rule("behapy.fp", "N_STARTS", "moved", "behapy.fp.steps.N_STARTS", _SUBMODULE, released=False),
    Rule("behapy.config", "default_preprocess_config", "removed",
         "behapy.config.PreprocessConfig().to_dict()",
         _CONFIG + " PreprocessConfig() holds the defaults, and to_dict() is the "
         "form of a config file: 'downsample_factor' in place of "
         "'downsample': {'factor': ...}, and no sections 'debleach' and "
         "'sequential'."),
    Rule("behapy.config", "load_preprocess_config", "removed", f"{_DS}.load_config()",
         _CONFIG + " load_config returns a PreprocessConfig, not a dict."),
    Rule("behapy.config", "save_preprocess_config", "removed",
         f"{_DS}.save_config(config)",
         _CONFIG + " save_config takes a PreprocessConfig only."),
    Rule("behapy.config", "update", "removed",
         "behapy.config.PreprocessConfig.with_overrides(overrides)",
         "with_overrides returns a new config in which the keys of a partial "
         "config replace those of the config; an unknown key raises."),
    Rule("behapy.config", "drop_removed_keys", "removed", "", _CONFIG, released=False),
    Rule("behapy.config", "drop_removed_sections", "removed", "", _CONFIG, released=False),
    Rule("behapy.config", "REMOVED_KEYS", "moved", "behapy.convert.REMOVED_KEYS",
         _CONFIG, released=False),
    Rule("behapy.config", "REMOVED_SECTIONS", "moved", "behapy.convert.REMOVED_SECTIONS",
         _CONFIG, released=False),
    Rule("behapy.config", "REMOVED_NOTES", "moved", "behapy.convert.REMOVED_NOTES",
         _CONFIG, released=False),
    Rule("behapy.types", "FP_REFERENCE_TYPES", "removed",
         "('isosbestic', 'control', 'ratiometric')",
         "The types of a reference channel are the keys of config.normalisation "
         "other than 'raw'."),
    Rule("behapy.types", "FP_RAW_METHODS", "removed",
         "[m for m in behapy.fp.METHODS if not behapy.fp.METHODS[m].needs_control]",
         "A signal without a reference takes a method that needs no control."),
    Rule("behapy.types", "FP_CONTROL_METHODS", "removed", "list(behapy.fp.METHODS)",
         "Every method of behapy.fp.METHODS can normalise a signal with a control."),
    Rule("behapy.types", "FP_RATIOMETRIC_METHODS", "removed", "list(behapy.fp.METHODS)",
         "Every method of behapy.fp.METHODS can normalise a signal with a control; "
         "a control typed 'ratiometric' is fitted as an isosbestic one."),
    # Events with event_id in the index, and the template API.
    Rule("behapy.events", "find_events", "new arguments",
         "behapy.events.find_events(events, reference, source, ...)",
         _EVENTS + " With concatenate_as or bins the result is an events frame "
         "too, sorted by its index; without them it is the events found, indexed "
         "by the recording levels and onset, as before."),
    Rule("behapy.events", "extract_erts", "new arguments",
         "behapy.events.extract_erts(data, events, window, fs=fs, ...)",
         _FS + _EVENTS + " A window per event type (a dict) now works, and gives the "
         "index of a call with one window: the recording levels, onset, event_id, "
         "time and offset. A recording whose traces cannot be cut raises "
         "RuntimeError that names it, where a warning was logged and the "
         "recording left out; a recording without events has no rows; and a "
         "result without rows has the columns of the data and those index levels."),
    Rule("behapy.events", "fixed_window_erts", "new arguments",
         "behapy.events.fixed_window_erts(data, events, window, fs=fs, ...)",
         _FS + "The traces are indexed by the index levels of the events, then time "
         "and offset: with the events of load_events or find_events these are "
         "onset and event_id, where onset alone came before. The function still "
         "takes events without a type."),
    Rule("behapy.events", "per_event_erts", "new arguments",
         "behapy.events.per_event_erts(data, events, window, fs=fs, ...)",
         _FS + _EVENTS + " The traces are indexed by onset, event_id, time and offset, "
         "the index of fixed_window_erts, and sorted by it; event_id came first."),
    Rule("behapy.events", "build_templates", "moved", _BUILD, _EVENTS_LEVEL1 + _EVENTS),
    Rule("behapy.events", "fit_templates", "moved", _SCALES,
         _EVENTS_LEVEL2 + "fit_templates returned the scales and the intercepts "
         "as two Series. " + _EVENTS),
    Rule("behapy.templates", "build_templates", "new arguments", _BUILD,
         _LEVEL1 + _EVENTS, released=False),
    Rule("behapy.templates", "fit_templates", "renamed", _SCALES, _LEVEL2 + _EVENTS,
         released=False),
    Rule("behapy.templates", "two_level_fit", "new arguments",
         "behapy.templates.two_level_fit(data, events, window, fs=fs, pooling=pooling)",
         "two_level_fit takes fs and pooling by name, as build_templates does, "
         "and per_event by name. It returns a TwoLevelFit with the fields fit (a "
         "behapy.templates.TemplateFit) and scales. " + _EVENTS, released=False),
    Rule("behapy.templates", "TwoLevelFit", "new result", "behapy.templates.TwoLevelFit",
         "Its fields are fit, the TemplateFit of build_templates, and scales: the "
         "templates are fit.templates, and penalties and cv_error are fit.penalties "
         "and fit.cv_error.", released=False),
    Rule("behapy.templates", "fit_event_scales", "new arguments", _SCALES,
         "Under behapy.templates this is now the function of the package; the "
         "solver that had the name is behapy.templates.solvers.fit_event_scales. "
         + _LEVEL2 + _EVENTS, released=False),
    Rule("behapy.templates", "event_weights", "new arguments",
         "behapy.templates.event_weights(events, spec)",
         "Under behapy.templates this is now the function of the package, which "
         "takes and returns events frames; the function that had the name is "
         "behapy.templates.pooling.event_weights. Its second result is passed on "
         "as weights of build_templates. " + _EVENTS, released=False),
    Rule("behapy.templates", "template_statistics", "moved",
         "behapy.templates.solvers.template_statistics", _SOLVER, released=False),
    Rule("behapy.templates", "solve_templates", "moved",
         "behapy.templates.solvers.solve_templates", _SOLVER, released=False),
    Rule("behapy.templates", "TemplateStatistics", "moved",
         "behapy.templates.solvers.TemplateStatistics", _SOLVER, released=False),
    Rule("behapy.templates", "TemplateSolution", "moved",
         "behapy.templates.solvers.TemplateSolution", _SOLVER, released=False),
    Rule("behapy.templates", "block_statistics", "moved",
         "behapy.templates.pooling.block_statistics", _SOLVER, released=False),
    Rule("behapy.templates", "BlockStatistics", "moved",
         "behapy.templates.pooling.BlockStatistics", _SOLVER, released=False),
    Rule("behapy.templates", "BlockCV", "moved", "behapy.templates.pooling.BlockCV",
         _SOLVER, released=False),
    Rule("behapy.templates", "choose_lambdas", "moved",
         "behapy.templates.pooling.choose_lambdas", _SOLVER, released=False),
    Rule("behapy.templates", "profile_intercept", "moved",
         "behapy.templates.pooling.profile_intercept", _SOLVER, released=False),
    Rule("behapy.templates", "solve_hierarchy", "moved",
         "behapy.templates.pooling.solve_hierarchy", _SOLVER, released=False),
    Rule("behapy.templates", "templates_series", "moved",
         "behapy.templates.pooling.templates_series", _SOLVER, released=False),
    Rule("behapy.templates", "tree_from_levels", "moved",
         "behapy.templates.pooling.tree_from_levels", _SOLVER, released=False),
    # Containers in place of frames with attrs.
    Rule("behapy.fp", "normalise", "new arguments",
         "behapy.fp.normalise(raw, config=None)",
         "normalise takes a behapy.containers.Raw, where it took a frame with "
         "attrs (Raw(frame, fs, types, references) makes one from a frame), and a "
         "behapy.config.PreprocessConfig, where it took methods and params; "
         "include_raw is gone. It returns " + _PRE),
    Rule("behapy.fp", "downsample", "new arguments",
         "behapy.fp.downsample(signal, factor=None, max_fs=20.0, fs=None)",
         _SIGNAL + " The result is of the kind that was given: a Raw with its new "
         "sampling rate, or a frame. A frame needs fs= when factor is None. Beyond "
         "its two ends a channel is now extended by the line through its first "
         "and last sample, where zeros pulled the first and last ten samples "
         "towards zero."),
    Rule("behapy.fp", "find_disconnects", "new arguments", _DISCONNECTS,
         _DISCONNECTS_NOTE),
    Rule("behapy.fp", "intervals_to_mask", "new arguments",
         "behapy.fp.intervals_to_mask(signal, intervals)",
         _SIGNAL + " The index may be in seconds as well as a TimedeltaIndex."),
    Rule("behapy.fp", "reject", "new arguments",
         "behapy.fp.reject(signal, intervals, trim=True)",
         _SIGNAL + " The result is of the kind that was given, a Raw or a frame, "
         "and the index may be in seconds as well as a TimedeltaIndex."),
)

# What the report says of an expression that has event_id as a column.
EVENT_ID_COLUMN = "event_id as a column"
_EVENT_ID_NOTE = (
    "In an events frame event_id is a level of the index: "
    "events.index.get_level_values('event_id') reads it."
)
_EVENT_ID_FOOT = (
    "  Lines marked 'event_id' read or set event_id as a column of a frame. In "
    "the events that behapy returns and takes it is a level of the index: "
    "events.index.get_level_values('event_id') reads it, "
    "events.rename(index={...}, level='event_id') renames types, and "
    "events.reset_index('event_id') gives a frame with the column. "
    "events.query(\"event_id == ...\") and events.groupby('event_id') keep "
    "working. These lines are found by their form, so some may be frames that "
    "hold no events."
)

# What the report says of a use of ``.attrs``.
ATTRS_USE = "attrs of a frame"
_ATTRS_NOTE = (
    "behapy keeps nothing in attrs: the sampling rate, the types and references "
    "of the channels and the fit records are the fields fs, types, references "
    "and fits of behapy.containers.Raw and Preprocessed."
)
_ATTRS_FOOT = (
    "  Lines marked 'attrs' read or set the attrs of a frame. behapy keeps "
    "nothing there any more: Dataset.load_raw returns a behapy.containers.Raw "
    "and Dataset.load_preprocessed a Preprocessed, with the fields fs, types "
    "and references, and fits for what was attrs['fit_params']; "
    "Derivative.fs(signal) is the sampling rate of a derivative; and the trace "
    "and template functions take fs=. These lines are found by their form, so "
    "some may not concern behapy."
)

_SEQUENTIAL_FIT = (
    "nothing: the fitted control of the sequential fit is not stored; its "
    "constant and slope are in fits[signal]['diagnostics']"
)
# The names of the stored columns of an earlier version that are gone,
# each with what holds its data now.
OLD_COLUMNS = {
    "raw_fit": "'baseline' for the signal and 'control_baseline' for the control",
    "fhp": "'highpass'",
    "flp": "'lowpass'",
    "z": "pre.z(signal) or der.z(signal): z is not stored",
    "g_est": "'dff', the dF/F of every method",
    "noise": "'control_ratio' of the joint fit",
    "raw_error_fit": "nothing: the rolling-window fits are gone",
    "df_diff": (
        "'dff' of the sequential fit, which is a fraction of 'baseline' where "
        "df_diff was in the units of the signal"
    ),
    "dff_fit": _SEQUENTIAL_FIT,
    "control_fit": _SEQUENTIAL_FIT,
}
_COLUMN_FOOT = (
    "  Lines marked 'column' have the name of a stored column of an earlier "
    "version in a subscript. The columns of a preprocessed recording are now "
    "(signal, quantity), and pre[signal] has those of one signal: 'raw_fit' is "
    "'baseline' for the signal and 'control_baseline' for the control, the raw "
    "control is 'control_raw', 'fhp' is 'highpass', 'flp' is 'lowpass', 'g_est' "
    "is 'dff', 'noise' is 'control_ratio', and 'z' is not stored "
    "(pre.z(signal), der.z(signal)); 'raw_error_fit', 'df_diff', 'dff_fit' and "
    "'control_fit' are gone. These lines are found by their form, so some may "
    "not concern behapy."
)


def _old_column(name: str) -> str:
    """What the report calls a subscript with the old column ``name``."""
    return f"the stored column '{name}'"


# Modules that no longer exist.
REMOVED_MODULES = {
    "behapy.pathutils": "The module is gone; its paths and listings are methods of "
    "behapy.dataset.Dataset.",
    "behapy.utils": "The module is gone; load_preprocessed_experiment is "
    "behapy.dataset.Dataset(root).derivative(name).",
    "behapy.types": "The module is gone; the methods are the keys of "
    "behapy.fp.METHODS.",
}

# Names of behapy.fp that were functions and are now the submodules that
# hold their replacement: ``fp.detrend.detrend_arrays`` is no use of the
# removed function.
_NOW_SUBMODULES = {("behapy.fp", "detrend")}

_RULES = {(rule.module, rule.name): rule for rule in TABLE}
_MODULES = sorted({rule.module for rule in TABLE}, key=len, reverse=True)


@dataclass(frozen=True)
class Finding:
    """One place of a script that the report lists.

    Args:
        line: The line, counted from 1.
        kind: ``"import"``, ``"call"`` or ``"use"`` (a use that is not a
            call), ``"event_id"`` for an expression that has ``event_id``
            as a column, ``"attrs"`` for a use of ``.attrs``,
            ``"column"`` for a subscript with the name of a stored column
            of an earlier version, or ``"text"`` for a match in a file
            searched as text.
        old: The old form, for example ``"behapy.fp.load_raw"``;
            ``EVENT_ID_COLUMN`` for the kind ``"event_id"``, ``ATTRS_USE``
            for ``"attrs"``, and the old column for ``"column"``.
        text: The source line, without the white space around it.
        rule: The row of the table, or None for an import that needs no
            change.
        note: What the report says when there is no rule.
    """

    line: int
    kind: str
    old: str
    text: str
    rule: Rule | None = None
    note: str = ""


@dataclass
class ScriptReport:
    """What was found in one script.

    Args:
        path: The file.
        parsed: Whether the file parsed as Python. If not, it was
            searched as text.
        findings: The places found, in the order of the lines.
        error: Why the file did not parse, or could not be read.
    """

    path: Path
    parsed: bool = True
    findings: list = field(default_factory=list)
    error: str = ""

    @property
    def changes(self) -> list:
        """The findings that need a change."""
        return [f for f in self.findings if f.rule is not None or f.note]


def _lookup(module: str, name: str) -> Rule | None:
    """The rule for ``name`` of ``module``; a submodule of ``behapy.fp`` counts as it."""
    rule = _RULES.get((module, name))
    if rule is None and module.startswith("behapy.fp."):
        rule = _RULES.get(("behapy.fp", name))
        if rule is not None and rule.new == f"{module}.{name}":
            # the name is no longer re-exported by behapy.fp, and this is
            # the submodule that holds it
            rule = None
    return rule


def _dotted(node) -> str | None:
    """``a.b.c`` for an attribute chain that starts at a name, else None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _is_behapy(module: str | None) -> bool:
    return module is not None and (module == "behapy" or module.startswith("behapy."))


def scan_source(source: str, path="<script>") -> ScriptReport:
    """Find the imports of ``behapy`` and the uses of changed names in Python source.

    Args:
        source: The text of a script.
        path: Its name, for the report.

    Returns:
        A ScriptReport. A name that is imported more than once (from
        ``behapy.events`` and later from ``behapy.templates``) is taken
        for the import that precedes the use. If the source imports
        ``behapy``, the expressions that have ``event_id`` as a column
        are listed with the kind ``"event_id"``, the uses of ``.attrs``
        with the kind ``"attrs"`` and the subscripts that hold a name of
        ``OLD_COLUMNS`` with the kind ``"column"``. When the source does
        not parse, it is searched as text: every line that names
        ``behapy`` in an import, holds a name of the table as a word or
        has one of those three forms is listed with the kind ``"text"``,
        if the file imports ``behapy`` at all.
    """
    report = ScriptReport(Path(path))
    lines = source.splitlines()

    def text(lineno):
        return lines[lineno - 1].strip() if 0 < lineno <= len(lines) else ""

    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as e:
        report.parsed = False
        report.error = f"{type(e).__name__}: {e}"
        report.findings = _scan_text(lines)
        return report

    # Local name -> behapy module, and local name -> the imports that
    # bind it, each as (line, (module, name)).
    modules = {}
    names = {}
    findings = []
    stars = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_behapy(alias.name):
                    continue
                if alias.asname:
                    modules[alias.asname] = alias.name
                else:
                    # ``import behapy.fp`` binds ``behapy``
                    modules["behapy"] = "behapy"
                findings.append(
                    Finding(node.lineno, "import", alias.name, text(node.lineno),
                            note=REMOVED_MODULES.get(alias.name, ""))
                )
        elif isinstance(node, ast.ImportFrom):
            if node.level or not _is_behapy(node.module):
                continue
            for alias in node.names:
                local = alias.asname or alias.name
                full = f"{node.module}.{alias.name}"
                if alias.name == "*":
                    stars.append(node.module)
                    findings.append(
                        Finding(node.lineno, "import", full, text(node.lineno),
                                note=REMOVED_MODULES.get(node.module, ""))
                    )
                    continue
                rule = _lookup(node.module, alias.name)
                if rule is not None:
                    names.setdefault(local, []).append(
                        (node.lineno, (node.module, alias.name))
                    )
                    note = ""
                elif full in REMOVED_MODULES:
                    # ``from behapy import pathutils``
                    modules[local] = full
                    note = REMOVED_MODULES[full]
                elif node.module in REMOVED_MODULES:
                    note = REMOVED_MODULES[node.module]
                else:
                    # a submodule, or a name that did not change
                    modules[local] = full
                    note = ""
                findings.append(
                    Finding(node.lineno, "import", full, text(node.lineno), rule, note)
                )
    for module in stars:
        for rule in TABLE:
            if rule.module == module:
                names.setdefault(rule.name, [(0, (rule.module, rule.name))])

    def imported(name, lineno):
        """The import of ``name`` that precedes the line, else its first."""
        bindings = sorted(names[name])
        before = [key for line, key in bindings if line <= lineno]
        return before[-1] if before else bindings[0][1]

    calls = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    prefixes = {
        id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            # ``fp.load_raw`` or ``behapy.fp.load_raw``, through a module
            dotted = _dotted(node)
            if dotted is None:
                continue
            head, _, rest = dotted.partition(".")
            if head not in modules:
                continue
            full = f"{modules[head]}.{rest}"
            module, _, name = full.rpartition(".")
            if (module, name) in _NOW_SUBMODULES and id(node) in prefixes:
                # ``fp.detrend.detrend_arrays``: the submodule
                continue
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            # ``load_raw`` or its alias, imported by name
            if node.id not in names:
                continue
            module, name = imported(node.id, node.lineno)
        else:
            continue
        rule = _lookup(module, name)
        if rule is None:
            continue
        kind = "call" if id(node) in calls else "use"
        findings.append(
            Finding(node.lineno, kind, f"{module}.{name}", text(node.lineno), rule)
        )
    if findings:
        # the file imports behapy
        for node in ast.walk(tree):
            if _event_id_column(node):
                findings.append(
                    Finding(node.lineno, "event_id", EVENT_ID_COLUMN, text(node.lineno),
                            note=_EVENT_ID_NOTE)
                )
            if isinstance(node, ast.Attribute) and node.attr == "attrs":
                findings.append(
                    Finding(node.lineno, "attrs", ATTRS_USE, text(node.lineno),
                            note=_ATTRS_NOTE)
                )
            for name in _old_columns(node):
                findings.append(
                    Finding(node.lineno, "column", _old_column(name), text(node.lineno),
                            note=f"Now {OLD_COLUMNS[name]}.")
                )
    order = {"import": 0, "call": 1, "use": 1, "event_id": 2, "attrs": 3, "column": 4}
    report.findings = sorted(findings, key=lambda f: (f.line, order[f.kind], f.old))
    return report


def _event_id_column(node) -> bool:
    """Whether ``node`` has ``event_id`` as a column of a frame.

    That is an attribute ``.event_id``, or a subscript whose key is the
    text ``"event_id"``, a list that holds it, or a tuple with either,
    as in ``events.loc[rows, ["duration", "event_id"]]``.
    """
    def is_name(key):
        return isinstance(key, ast.Constant) and key.value == "event_id"

    def names_it(key):
        return is_name(key) or (
            isinstance(key, ast.List) and any(is_name(item) for item in key.elts)
        )

    if isinstance(node, ast.Attribute):
        return node.attr == "event_id"
    if isinstance(node, ast.Subscript):
        key = node.slice
        if isinstance(key, ast.Tuple):
            return any(names_it(item) for item in key.elts)
        return names_it(key)
    return False


def _old_columns(node) -> list:
    """The names of ``OLD_COLUMNS`` in the key of a subscript, in their order.

    The key is searched whole, so ``data[signal, control, "raw_fit"]``,
    ``data.loc[:, [(a, b, "z")]]`` and ``data[kinds == "fhp"]`` are
    found. A subscript within the key is not searched: it is a subscript
    of its own.
    """
    if not isinstance(node, ast.Subscript):
        return []
    found = set()
    todo = [node.slice]
    while todo:
        item = todo.pop()
        if isinstance(item, ast.Subscript):
            continue
        if isinstance(item, ast.Constant) and isinstance(item.value, str):
            if item.value in OLD_COLUMNS:
                found.add(item.value)
        todo.extend(ast.iter_child_nodes(item))
    return [name for name in OLD_COLUMNS if name in found]


# The same forms in a file that is searched as text.
_EVENT_ID_TEXT = re.compile(r"""\.event_id\b|\[[^\]\n]*["']event_id["']""")
_ATTRS_TEXT = re.compile(r"\.attrs\b")
_OLD_COLUMN_TEXT = re.compile(
    r"""\[[^\]\n]*["'](""" + "|".join(OLD_COLUMNS) + r""")["']"""
)


def _scan_text(lines) -> list:
    """Findings of a file that does not parse: imports of behapy and names of the table.

    A file without an import of behapy has none: the names of the table
    are common words (``preprocess``, ``update``) and are searched only
    where behapy is imported, and only the names of the modules that
    the file imports (every name, where it imports ``behapy`` itself).
    """
    imports = re.compile(r"^\s*(?:from\s+behapy\b|import\s+behapy\b)")
    imported = {
        re.search(r"behapy(?:\.\w+)*", line).group(0)
        for line in lines
        if imports.match(line)
    }
    findings = []
    if not imported:
        return findings
    words = {}
    for rule in TABLE:
        if "behapy" in imported or any(
            module == rule.module or module.startswith(rule.module + ".")
            for module in imported
        ):
            words.setdefault(rule.name, []).append(rule)
    if not words:
        pattern = re.compile(r"(?!)")
    else:
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, sorted(words))) + r")\b")
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if imports.match(line):
            module = re.search(r"behapy(?:\.\w+)*", line).group(0)
            findings.append(
                Finding(number, "text", module, stripped,
                        note=REMOVED_MODULES.get(module, ""))
            )
        for name in dict.fromkeys(pattern.findall(line)):
            for rule in words[name]:
                findings.append(
                    Finding(number, "text", f"{rule.module}.{rule.name}", stripped, rule)
                )
        if imports.match(line):
            continue
        if _EVENT_ID_TEXT.search(line):
            findings.append(
                Finding(number, "text", EVENT_ID_COLUMN, stripped, note=_EVENT_ID_NOTE)
            )
        if _ATTRS_TEXT.search(line):
            findings.append(Finding(number, "text", ATTRS_USE, stripped, note=_ATTRS_NOTE))
        for name in dict.fromkeys(_OLD_COLUMN_TEXT.findall(line)):
            findings.append(
                Finding(number, "text", _old_column(name), stripped,
                        note=f"Now {OLD_COLUMNS[name]}.")
            )
    return findings


def scan_script(path) -> ScriptReport:
    """Read one script and scan it (see scan_source). The file is opened for reading only."""
    path = Path(path)
    try:
        # utf-8-sig: a byte order mark at the start is not part of the source
        source = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as e:
        return ScriptReport(path, parsed=False, error=f"{type(e).__name__}: {e}")
    return scan_source(source, path)


def find_scripts(root, scripts=None) -> list:
    """The scripts that the report covers.

    Args:
        root: The root folder of the project.
        scripts: Files or folders; None for ``<root>/scripts``.

    Returns:
        A sorted list of paths: every ``.py`` file under a folder, and
        every file that is named itself.
    """
    sources = [Path(root) / "scripts"] if scripts is None else [Path(s) for s in scripts]
    found = set()
    for source in sources:
        if source.is_dir():
            found.update(p for p in source.rglob("*.py") if p.is_file())
        elif source.is_file():
            found.add(source)
    return sorted(found)


def rewrite_file(path, text: str) -> bool:
    """Replace the content of a file, after a copy of it beside it.

    The copy is ``<name>.before-convert``. It is made the first time the
    file is rewritten and is never overwritten, so it keeps the first
    state of the file. A file that already holds ``text`` is not touched,
    and no copy is made for it.

    Args:
        path: The file to rewrite; it must exist.
        text: Its new content.

    Returns:
        Whether the file was changed.
    """
    path = Path(path)
    if path.read_text(encoding="utf-8") == text:
        return False
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(text, encoding="utf-8", newline="\n")
    return True


def _held(value) -> str:
    """A value of a config file as the report shows it."""
    return json.dumps(value)


def _drop_removed(section: str, values: dict, notes: list) -> dict:
    """``values`` without the removed options of ``section``; one note for each."""
    kept = {}
    for key, value in values.items():
        if key in REMOVED_KEYS.get(section, ()):
            note = REMOVED_NOTES.get(f"{section}.{key}")
            notes.append(
                f"dropped: '{section}.{key}', which held {_held(value)}"
                + (f" ({note})" if note else "")
            )
        else:
            kept[key] = value
    return kept


def _fixed_times(value) -> list | None:
    """The times of a ``fixed_steps`` of an earlier version, sorted and
    without repeats; ``[]`` for null; None for what is not a list of
    finite numbers."""
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        return None
    times = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return None
        times.append(float(v))
    return sorted(set(times))


def _time_text(x: float) -> str:
    """A time in seconds as a rejections file and the report hold it."""
    return repr(round(float(x), 6))


def _spans(times) -> str:
    """The rejected intervals that stand for fixed steps at ``times``, as text."""
    half = FIXED_STEP_REJECTION_S / 2
    return ", ".join(
        f"{_time_text(max(0.0, t - half))} to {_time_text(t + half)} s" for t in times
    )


def _fixed_steps_note(key: str, value, times, where: str) -> str:
    """The note on fixed steps that are moved (or, for none, dropped)."""
    if not times:
        return (
            f"dropped: '{key}', which held {_held(value)} (no fixed steps; the "
            "option no longer exists)"
        )
    return (
        f"moved: '{key}' held {_held(value)}. The option no longer exists: a step of "
        "the light is a rejected interval marked 'instrument', and each time becomes "
        f"one of {FIXED_STEP_REJECTION_S:g} s around it in the rejections file {where}"
    )


def _bad_fixed_steps(key: str, value) -> str:
    """The problem of fixed steps that are not a list of times."""
    return (
        f"'{key}' holds {_held(value)}, which is not a list of times. The option no "
        "longer exists: reject a short interval around each step of the light, mark "
        f"it 'instrument', and remove '{key}'"
    )


def convert_config(stored):
    """The preprocess config of an earlier version in the form of this one.

    Args:
        stored: What ``etc/preprocess.json`` holds, as ``json`` loads it.

    Returns:
        ``(config, notes, problems)``. ``config`` is the dict to write:
        ``stored`` without the removed options and sections, with
        ``downsample.factor`` as ``downsample_factor``, without the
        sections ``debleach`` and ``sequential`` and without
        ``joint.fixed_steps`` (``convert_project`` puts its times into
        the rejections files); everything else as it is, in the order
        of the file. ``notes`` has one line for each
        key or section that was dropped, renamed or changed, with the
        value it held. ``problems`` has one line for everything that the
        converter cannot map and leaves as it is: a method name that is
        not a method (it guesses none), a key that is neither current
        nor removed, a section that is not a JSON object, fixed steps
        that are not a list of times. A config with
        a problem does not load until it is set by hand. No value is
        checked for its kind; loading does that.
    """
    notes, problems = [], []
    if not isinstance(stored, dict):
        return stored, notes, ["the file does not hold a JSON object"]
    config = {}
    for key, value in stored.items():
        if key in REMOVED_SECTIONS:
            note = REMOVED_NOTES.get(key)
            notes.append(
                f"dropped: the section '{key}', which held {_held(value)}"
                + (f" ({note})" if note else "")
            )
        elif key == "downsample":
            rest = value
            if (
                isinstance(value, dict)
                and "factor" in value
                and "downsample_factor" not in stored
            ):
                config["downsample_factor"] = value["factor"]
                notes.append(
                    "renamed: 'downsample.factor' is now 'downsample_factor' "
                    f"({_held(value['factor'])})"
                )
                rest = {k: v for k, v in value.items() if k != "factor"}
            if rest != {}:
                config[key] = rest
                problems.append(
                    f"the section 'downsample' holds {_held(rest)}, which the "
                    "config does not have (its one setting is the key "
                    "'downsample_factor')"
                )
        elif key in ("debleach", "sequential"):
            rest = _drop_removed(key, value, notes) if isinstance(value, dict) else value
            if rest == {}:
                notes.append(
                    f"dropped: the section '{key}' (the method has no settings)"
                )
            else:
                config[key] = rest
                problems.append(
                    f"the section '{key}' holds {_held(rest)}, which is neither "
                    "a current nor a removed option (the method has no settings)"
                )
        elif key in CONFIG_KEYS and CONFIG_KEYS[key] is not None:
            if not isinstance(value, dict):
                config[key] = value
                problems.append(
                    f"'{key}' holds {_held(value)}, where the config has a "
                    f"section with the keys: {', '.join(CONFIG_KEYS[key])}"
                )
                continue
            rest = _drop_removed(key, value, notes)
            if key == "joint" and "fixed_steps" in rest:
                times = _fixed_times(rest["fixed_steps"])
                if times is not None:
                    notes.append(_fixed_steps_note(
                        "joint.fixed_steps", rest.pop("fixed_steps"), times,
                        "of every recording that has no fixed steps of its own",
                    ))
                else:
                    problems.append(_bad_fixed_steps("joint.fixed_steps", rest["fixed_steps"]))
            config[key] = rest
            for k, v in rest.items():
                if (key, k) == ("joint", "fixed_steps"):
                    continue
                if k not in CONFIG_KEYS[key]:
                    problems.append(
                        f"'{key}.{k}' ({_held(v)}) is neither a current nor a "
                        f"removed option (the section '{key}' has the keys: "
                        f"{', '.join(CONFIG_KEYS[key])})"
                    )
                elif key == "normalisation" and v not in METHOD_NAMES:
                    problems.append(
                        f"'{key}.{k}' is {_held(v)}, which is not a normalisation "
                        f"method (valid: {', '.join(METHOD_NAMES)}); the "
                        "converter guesses none"
                    )
                elif (
                    key == "normalisation"
                    and k == "raw"
                    and v not in METHODS_WITHOUT_CONTROL
                ):
                    problems.append(
                        f"'{key}.{k}' is {_held(v)}, which needs a control "
                        "channel; a signal without a reference takes one of: "
                        f"{', '.join(METHODS_WITHOUT_CONTROL)}"
                    )
        elif key in CONFIG_KEYS:
            config[key] = value
        else:
            config[key] = value
            problems.append(
                f"'{key}' ({_held(value)}) is neither a current nor a removed "
                f"key (the config has the keys: {', '.join(CONFIG_KEYS)})"
            )
    return config, notes, problems


@dataclass
class FileChange:
    """What the converter does, or would do, about one file of a project.

    Args:
        path: The file that is written: ``etc/preprocess.json``, the
            settings file ``<stem>_preprocess.json`` of a recording, or
            its rejections file ``<stem>_rejected-intervals.csv``.
        kind: ``"config"``, ``"settings"`` or ``"rejections"``.
        text: The content to write; None when the file is not written
            (it needs no change, or cannot be converted).
        source: For settings of an earlier version, the file that the
            content comes from, ``<stem>_joint-settings.json``; None for
            a file that is rewritten in place.
        backup: The copy that keeps the first state: the copy that
            ``rewrite_file`` makes, or for settings of an earlier
            version, the name that ``source`` is renamed to once
            ``path`` is written.
        notes: One line for each key that is dropped, renamed or changed.
        problems: One line for each thing that is left as it is. For a
            config: it does not load until this is set by hand.
    """

    path: Path
    kind: str
    text: str | None = None
    source: Path | None = None
    backup: Path | None = None
    notes: list = field(default_factory=list)
    problems: list = field(default_factory=list)


def _config_change(root: Path):
    """The change of ``etc/preprocess.json`` and the fixed steps of the
    project that move to the rejections files: ``(change, times)``, with
    None for a project without the file."""
    path = root / "etc" / "preprocess.json"
    if not path.is_file():
        return None, []
    change = FileChange(
        path, "config", backup=path.with_name(path.name + BACKUP_SUFFIX)
    )
    try:
        stored = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        change.problems.append(f"the file cannot be read as JSON ({e})")
        return change, []
    config, change.notes, change.problems = convert_config(stored)
    if config != stored:
        change.text = json.dumps(config, indent=4)
    joint = stored.get("joint") if isinstance(stored, dict) else None
    times = []
    if isinstance(joint, dict) and "fixed_steps" in joint:
        times = _fixed_times(joint["fixed_steps"]) or []
    return change, times


def _current_settings_changes(root: Path, own: dict) -> list:
    """One change for each settings file ``<stem>_preprocess.json`` that
    has ``joint.fixed_steps``; ``own`` gets the times of each, by stem."""
    changes = []
    base = root / "derivatives" / "preprocess"
    for path in sorted(base.rglob("*" + SETTINGS_SUFFIX)):
        try:
            stored = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue  # loading the recording says what is wrong
        joint = stored.get("joint") if isinstance(stored, dict) else None
        if not isinstance(joint, dict) or "fixed_steps" not in joint:
            continue
        change = FileChange(
            path, "settings", backup=path.with_name(path.name + BACKUP_SUFFIX)
        )
        changes.append(change)
        times = _fixed_times(joint["fixed_steps"])
        if times is None:
            change.problems.append(_bad_fixed_steps("joint.fixed_steps", joint["fixed_steps"]))
            continue
        change.notes.append(_fixed_steps_note(
            "joint.fixed_steps", joint["fixed_steps"], times, "of the recording"
        ))
        joint = {k: v for k, v in joint.items() if k != "fixed_steps"}
        new = {k: v for k, v in stored.items() if k != "joint"}
        if joint:
            new = {**stored, "joint": joint}
        change.text = json.dumps(new, indent=4)
        own[path.name[: -len(SETTINGS_SUFFIX)]] = (times, change)
    return changes


def _settings_changes(root: Path) -> tuple:
    """One change for each settings file of an earlier version under
    ``derivatives/preprocess/``, and for each settings file of this
    version that has ``joint.fixed_steps``: ``(changes, own)``, where
    ``own`` maps the stem of every recording that has fixed steps of its
    own to ``(times, change)``."""
    changes, own = [], {}
    base = root / "derivatives" / "preprocess"
    for source in sorted(base.rglob("*" + OLD_SETTINGS_SUFFIX)):
        if not source.is_file():
            continue
        path = source.with_name(
            source.name[: -len(OLD_SETTINGS_SUFFIX)] + SETTINGS_SUFFIX
        )
        backup = source.with_name(source.name + BACKUP_SUFFIX)
        change = FileChange(path, "settings", source=source, backup=backup)
        changes.append(change)
        if path.exists():
            change.problems.append(
                f"{path.name} exists already: nothing is written or renamed for "
                f"this recording. Put the 'reference_window' of {source.name} under "
                f"the key 'joint' of {path.name} by hand, and its 'fixed_steps' as "
                "rejected intervals marked 'instrument', if they are not there, and "
                f"remove {source.name}; preprocess does not process the recording "
                "while that file is there"
            )
            continue
        if backup.exists():
            change.problems.append(
                f"{backup.name} exists already and is not overwritten: nothing "
                "is written or renamed for this recording"
            )
            continue
        try:
            stored = json.loads(source.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as e:
            change.problems.append(f"{source.name} cannot be read as JSON ({e})")
            continue
        if not isinstance(stored, dict):
            change.problems.append(f"{source.name} does not hold a JSON object")
            continue
        joint, times = {}, None
        for key, value in stored.items():
            if key == "fixed_steps":
                times = _fixed_times(value)
                if times is None:
                    change.problems.append(_bad_fixed_steps(key, value))
                    break
                change.notes.append(_fixed_steps_note(key, value, times, "of the recording"))
            elif key in OLD_SETTINGS_KEYS:
                joint[key] = value
            else:
                change.notes.append(
                    f"dropped: '{key}', which held {_held(value)} (the file "
                    f"had the keys {' and '.join(OLD_SETTINGS_KEYS)}; any other "
                    "was ignored)"
                )
        if change.problems:
            continue
        change.text = json.dumps({"joint": joint} if joint else {}, indent=4)
        if times is not None:
            own[source.name[: -len(OLD_SETTINGS_SUFFIX)]] = (times, change)
    changes.extend(_current_settings_changes(root, own))
    return changes, own


def _rejections_change(path: Path, times, whose: str) -> FileChange:
    """The change of one rejections file for the fixed steps at ``times``.

    A time inside a rejected interval marks that interval
    ``instrument``; any other time adds an interval of
    ``FIXED_STEP_REJECTION_S`` around it, so marked. The rows are
    sorted by their start, and every other cell is kept as it is.
    """
    change = FileChange(
        path, "rejections", backup=path.with_name(path.name + BACKUP_SUFFIX)
    )
    unmoved = (
        f"the fixed steps {whose} are not moved: reject {_spans(times)} and mark "
        "each interval 'instrument' by hand"
    )
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as e:
        change.problems.append(f"the file cannot be read ({e}); {unmoved}")
        return change
    rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    header = [c.strip() for c in rows[0]] if rows else ["start_time", "end_time"]
    if "start_time" not in header or "end_time" not in header:
        change.problems.append(f"the file has no columns start_time and end_time; {unmoved}")
        return change
    if "step" not in header:
        header.append("step")
    i0, i1, ik = (header.index(c) for c in ("start_time", "end_time", "step"))
    parsed = []
    for row in rows[1:]:
        row = row + [""] * (len(header) - len(row))
        try:
            parsed.append((float(row[i0]), float(row[i1]), row))
        except ValueError:
            change.problems.append(
                f"the row {','.join(row)!r} holds no start and end time; {unmoved}"
            )
            return change
    half = FIXED_STEP_REJECTION_S / 2
    for t in times:
        holding = [r for a, b, r in parsed if a <= t <= b]
        for row in holding:
            was = row[ik].strip()
            if was != "instrument":
                row[ik] = "instrument"
                change.notes.append(
                    f"marked: the rejected interval {row[i0]} to {row[i1]} s holds the "
                    f"fixed step at {_time_text(t)} s {whose}, and its step is now "
                    "'instrument'" + (f" (it was {was!r})" if was else "")
                )
        if not holding:
            a, b = max(0.0, t - half), t + half
            row = [""] * len(header)
            row[i0], row[i1], row[ik] = _time_text(a), _time_text(b), "instrument"
            parsed.append((a, b, row))
            change.notes.append(
                f"added: {_time_text(a)} to {_time_text(b)} s, marked 'instrument', for "
                f"the fixed step at {_time_text(t)} s {whose}"
            )
    if change.notes:
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(row for _, _, row in sorted(parsed, key=lambda p: (p[0], p[1])))
        change.text = out.getvalue()
    return change


def _rejections_changes(root: Path, config: FileChange | None, times, own: dict) -> list:
    """One change for each rejections file that takes fixed steps: those
    of the recording, or else those of the project (``times``). A
    recording that has fixed steps and no rejections file gets a note,
    on its settings or on the config."""
    base = root / "derivatives" / "preprocess"
    files = {
        fn.name[: -len(REJECTIONS_SUFFIX)]: fn
        for fn in sorted(base.glob("sub-*/ses-*/*" + REJECTIONS_SUFFIX))
        if fn.is_file()
    }
    changes = []
    for stem, fn in files.items():
        mine, whose = (own[stem][0], "of the recording") if stem in own else (times, "of the project")
        if mine:
            changes.append(_rejections_change(fn, mine, whose))
    for stem, (mine, settings) in own.items():
        if mine and stem not in files:
            settings.notes.append(
                "the recording has no rejections file, so its fixed steps are not "
                f"moved: when you review it, reject {_spans(mine)} and mark each "
                "interval 'instrument'"
            )
    if times and config is not None:
        raw = _recording_files(root / "rawdata", _RAW_FILE)
        left = sorted(stem for stem in raw if stem not in files and stem not in own)
        if left:
            config.notes.append(
                f"{len(left)} raw recording(s) have no rejections file, so the fixed "
                f"steps of the project are not moved for them: when you review one, "
                f"reject {_spans(times)} and mark each interval 'instrument'"
            )
    return changes


# The names of the files of a recording, as behapy.dataset has them:
# the stem, and what follows it for a raw and for a preprocessed file.
_STEM = r"(sub-([^_]+)_ses-([^_]+)_task-[^_]+_run-[^_]+_label-[^_]+)"
_RAW_FILE = re.compile(_STEM + r"(?:\.parquet|_channel-[^_]+\.npy)")
_STORED_FILE = re.compile(_STEM + r"\.(parquet|json)")
# The folder of derivatives/ that holds the rejections files and the
# settings of the recordings, and the format that this version stores.
_INPUTS = "preprocess"
CURRENT_FORMAT = 2


@dataclass
class DerivativeCheck:
    """What a folder of ``derivatives/`` with preprocessed data holds.

    Args:
        name: The name of the derivative.
        recordings: The number of recordings with a parquet file.
        old: How many of its recordings are of the old format: the JSON
            file beside the parquet file is missing or has no
            ``format_version``. A JSON file without a parquet file
            counts as well.
        current: How many are of the format that this version stores.
        later: How many have another ``format_version``; a later version
            of behapy wrote them.
        without_rejections: The stems of its recordings that have no
            rejections file, sorted.
    """

    name: str
    recordings: int = 0
    old: int = 0
    current: int = 0
    later: int = 0
    without_rejections: list = field(default_factory=list)

    @property
    def format(self) -> str:
        """``"old"`` if any recording is of the old format, as the folder
        then counts for ``Dataset``; else ``"later"`` if any is of a
        later format; else ``"current"``."""
        if self.old:
            return "old"
        return "later" if self.later else "current"


@dataclass
class DataCheck:
    """The data of a project, as ``check_data`` found it.

    Args:
        raw: The number of raw recordings.
        raw_without_rejections: How many of them have no rejections
            file.
        derivatives: One DerivativeCheck for each folder of
            ``derivatives/`` that holds preprocessed data, sorted by
            name.
    """

    raw: int = 0
    raw_without_rejections: int = 0
    derivatives: list = field(default_factory=list)

    @property
    def preprocessed_without_rejections(self) -> dict:
        """Stem to the names of the derivatives that hold the recording,
        for every preprocessed recording without a rejections file."""
        found = {}
        for derivative in self.derivatives:
            for stem in derivative.without_rejections:
                found.setdefault(stem, []).append(derivative.name)
        return dict(sorted(found.items()))


def _recording_files(base: Path, pattern) -> dict:
    """Stem to the names of the files of each recording under ``base``.

    The files are those of ``sub-*/ses-*/fp/`` whose name matches
    ``pattern`` and gives the subject and session of its folder, as the
    listings of ``behapy.dataset.Dataset`` have it.
    """
    found = {}
    for fn in base.glob("sub-*/ses-*/fp/*"):
        match = pattern.fullmatch(fn.name)
        if match is None:
            continue
        session = fn.parent.parent
        if (session.parent.name, session.name) != (
            f"sub-{match[2]}", f"ses-{match[3]}"
        ):
            continue
        found.setdefault(match[1], []).append(fn)
    return found


def _has_rejections(root: Path, stem: str) -> bool:
    """Whether the recording with this stem has a rejections file."""
    match = re.fullmatch(_STEM, stem)
    return (
        root / "derivatives" / _INPUTS / f"sub-{match[2]}" / f"ses-{match[3]}"
        / f"{stem}_rejected-intervals.csv"
    ).is_file()


def _stored_format(meta_fn: Path):
    """``format_version`` of the JSON file of a preprocessed recording;
    None for a file that is missing, is no JSON object or has no such key."""
    try:
        meta = json.loads(meta_fn.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return meta.get("format_version") if isinstance(meta, dict) else None


def check_data(root) -> DataCheck:
    """Count the recordings of a project and say what format its derivatives have.

    Nothing is written, and no file of samples is opened: the raw
    recordings and the rejections files are found by their names, and
    of a derivative only the JSON files are read.

    Args:
        root: The root folder of the project.

    Returns:
        A DataCheck. A raw recording is one that has a file under
        ``rawdata/sub-*/ses-*/fp/``; a derivative is a folder of
        ``derivatives/`` other than ``preprocess`` that holds a parquet
        file under ``sub-*/ses-*/fp/``.
    """
    root = Path(root)
    check = DataCheck()
    raw = _recording_files(root / "rawdata", _RAW_FILE)
    check.raw = len(raw)
    check.raw_without_rejections = sum(not _has_rejections(root, stem) for stem in raw)
    base = root / "derivatives"
    folders = sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
    for folder in folders:
        if folder.name == _INPUTS or not any(folder.glob("sub-*/ses-*/fp/*.parquet")):
            continue
        derivative = DerivativeCheck(folder.name)
        stored = _recording_files(folder, _STORED_FILE)
        for stem, files in sorted(stored.items()):
            by_ext = {fn.suffix: fn for fn in files}
            if ".parquet" in by_ext:
                derivative.recordings += 1
                if not _has_rejections(root, stem):
                    derivative.without_rejections.append(stem)
            version = _stored_format(by_ext[".json"]) if ".json" in by_ext else None
            if version is None:
                derivative.old += 1
            elif version == CURRENT_FORMAT:
                derivative.current += 1
            else:
                derivative.later += 1
        check.derivatives.append(derivative)
    return check


@dataclass
class Conversion:
    """The result of convert_project.

    Args:
        root: The project root.
        apply: Whether files were to be written.
        changes: One FileChange for ``etc/preprocess.json``, if the
            project has it, one for each settings file of an earlier
            version or with fixed steps, and one for each rejections
            file that takes fixed steps.
        rewritten: The files that were written.
        scripts: One ScriptReport per script.
        data: The DataCheck of the project.
    """

    root: Path
    apply: bool
    changes: list
    rewritten: list
    scripts: list
    data: DataCheck = field(default_factory=DataCheck)

    @property
    def rewrites(self) -> dict:
        """The files that need writing, path to new content."""
        return {c.path: c.text for c in self.changes if c.text is not None}

    @property
    def problems(self) -> list:
        """The changes that hold something the converter could not map."""
        return [c for c in self.changes if c.problems]


def convert_project(root, apply: bool = False, scripts=None) -> Conversion:
    """Convert one project, or say what a conversion would do.

    Args:
        root: The root folder of the project.
        apply: Whether to write the files that need it:
            ``etc/preprocess.json``, the settings files of the
            recordings and their rejections files, and nothing else.
            Without it nothing is written.
        scripts: Files or folders of analysis scripts to report on; None
            for ``<root>/scripts``. They are read, never written.
    """
    root = Path(root)
    changes = []
    config, times = _config_change(root)
    if config is not None:
        changes.append(config)
    settings, own = _settings_changes(root)
    changes.extend(settings)
    changes.extend(_rejections_changes(root, config, times, own))
    rewritten = []
    if apply:
        # the rejections files first, then the config, then the settings:
        # a run that stops halfway leaves the fixed steps where a second
        # run finds them again, and finds them inside the intervals it
        # added; and the project's never reach a recording whose own
        # are moved already
        order = {"rejections": 0, "config": 1, "settings": 2}
        for change in sorted(changes, key=lambda c: order[c.kind]):
            if change.text is None:
                continue
            if change.source is None:
                if rewrite_file(change.path, change.text):
                    rewritten.append(change.path)
            else:
                # the new file first, then the old one out of the way
                change.path.write_text(change.text, encoding="utf-8", newline="\n")
                change.source.rename(change.backup)
                rewritten.append(change.path)
    reports = [scan_script(path) for path in find_scripts(root, scripts)]
    return Conversion(root, apply, changes, rewritten, reports, check_data(root))


def format_report(conversion: Conversion) -> str:
    """The report of a conversion as text."""
    apply = conversion.apply
    out = [f"behapy convert: {conversion.root}", ""]
    out.append("Files of the project")
    if not any(c.kind == "config" for c in conversion.changes):
        out.append(
            "  etc/preprocess.json: not found; the project uses the default config."
        )
    if not any(c.kind == "settings" and c.source is not None for c in conversion.changes):
        out.append(
            f"  No settings file of an earlier version (*{OLD_SETTINGS_SUFFIX}) "
            "under derivatives/preprocess."
        )
    tags_note = False
    for change in conversion.changes:
        if change.source is None:
            if change.text is None:
                state = "needs no change" if not change.problems else "is not rewritten"
            elif apply:
                state = f"rewritten; the old file is {change.backup.name}"
            else:
                state = f"would be rewritten, after a copy {change.backup.name}"
            out.append(f"  {change.path}: {state}")
            tags_note = tags_note or (
                change.kind == "config"
                and any(n.startswith(("dropped:", "renamed:")) for n in change.notes)
            )
        else:
            if change.text is None:
                state = "not written"
            elif apply:
                state = (
                    f"written from {change.source.name}, which is now "
                    f"{change.backup.name}"
                )
            else:
                state = (
                    f"would be written from {change.source.name}, which would "
                    f"then be renamed to {change.backup.name}"
                )
            out.append(f"  {change.path}: {state}")
        out.extend(f"    {note}" for note in change.notes)
        for problem in change.problems:
            out.append(f"    NOT CONVERTED: {problem}")
        if change.kind == "config" and change.problems:
            out.append(
                "    The config does not load until this is set by hand in "
                f"{change.path.name}."
            )
        elif change.kind == "settings" and change.source is None and change.problems:
            out.append(
                "    The settings of the recording do not load until this is set by "
                f"hand in {change.path.name}."
            )
    if tags_note:
        out.append(
            "  Earlier versions of behapy read the dropped options and "
            "'downsample.factor'. When one reads a converted file it uses its "
            "own defaults for them (64 for the factor), without a sign; the "
            f"copy *{BACKUP_SUFFIX} holds them."
        )
    if not apply and conversion.rewrites:
        out.append("  Dry run: no file was written. Run with --apply to write.")
    out.append("")
    out.extend(_format_data(conversion.data))
    out.append("")
    out.append(
        "Analysis scripts (read only; direct uses through the imports of each file)"
    )
    if not conversion.scripts:
        out.append("  No script found.")
    for report in conversion.scripts:
        if not report.findings and not report.error:
            continue
        changes = report.changes
        head = f"  {report.path}: {len(changes)} place(s) to change"
        if not report.parsed:
            head += f"; searched as text, it does not parse as Python ({report.error})"
        out.append(head)
        for f in report.findings:
            if f.rule is not None:
                new = f.rule.new or "(no replacement)"
                out.append(f"    line {f.line}: {f.kind}: {f.old} -> {new} [{f.rule.change}]")
                out.append(f"      {f.rule.note}")
            elif f.note:
                out.append(f"    line {f.line}: {f.kind}: {f.old}")
                out.append(f"      {f.note}")
            else:
                out.append(f"    line {f.line}: {f.kind}: {f.old} (no change known)")
            out.append(f"      > {f.text}")
    found = {f.old for r in conversion.scripts for f in r.findings}
    if EVENT_ID_COLUMN in found:
        out.append(_EVENT_ID_FOOT)
    if ATTRS_USE in found:
        out.append(_ATTRS_FOOT)
    if found & {_old_column(name) for name in OLD_COLUMNS}:
        out.append(_COLUMN_FOOT)
    out.append("")
    out.append("Summary")
    verb = "files written" if apply else "files written (dry run)"
    out.append(f"  {verb}: {len(conversion.rewritten)}")
    if not apply:
        out.append(f"  files that --apply would write: {len(conversion.rewrites)}")
    out.append(f"  files with something that is not converted: {len(conversion.problems)}")
    data = conversion.data
    out.append(
        f"  raw recordings: {data.raw}; without a rejections file: "
        f"{data.raw_without_rejections}"
    )
    out.append(
        f"  derivatives: {len(data.derivatives)}; of the old format: "
        f"{sum(d.format == 'old' for d in data.derivatives)}"
    )
    with_changes = [r for r in conversion.scripts if r.changes]
    out.append(
        f"  scripts read: {len(conversion.scripts)}; with places to change: "
        f"{len(with_changes)}; searched as text: "
        f"{sum(not r.parsed for r in conversion.scripts)}"
    )
    for report in with_changes:
        out.append(f"    {len(report.changes):4d}  {report.path}")
    no_change = [r.path for r in conversion.scripts if not r.changes]
    if no_change:
        out.append("  scripts that need no change:")
        out.extend(f"          {path}" for path in no_change)
    return "\n".join(out) + "\n"


def _format_data(data: DataCheck) -> list:
    """The lines of the report on the data of a project."""
    out = ["Data of the project (read only)"]
    out.append(
        f"  raw recordings: {data.raw}; without a rejections file: "
        f"{data.raw_without_rejections}"
    )
    if data.raw_without_rejections:
        out.append(
            "    preprocess leaves out a recording without a rejections file. Save "
            "its rejected intervals in the dashboard, or write a file without "
            "intervals with Dataset.save_rejections and an empty IntervalTree."
        )
    if not data.derivatives:
        out.append("  No derivative with preprocessed data under derivatives/.")
    kinds = {
        "old": "old format",
        "current": f"format {CURRENT_FORMAT}",
        "later": "the format of a later version of behapy",
    }
    for derivative in data.derivatives:
        line = (
            f"  derivatives/{derivative.name}: {derivative.recordings} recording(s), "
            f"{kinds[derivative.format]}"
        )
        if derivative.format == "old" and (derivative.current or derivative.later):
            line += (
                f" ({derivative.old} of the old format, {derivative.current} of "
                f"format {CURRENT_FORMAT}, {derivative.later} of a later one)"
            )
        out.append(line)
    if any(d.format == "old" for d in data.derivatives):
        out.append(
            "    An earlier version of behapy wrote a derivative of the old format. "
            "It is left as it is. This version does not read it: loading it raises "
            "OldFormatError, and the version that wrote it reads it. "
            "preprocess writes nothing into its folder, with overwrite either, so "
            "preprocess under another derivative name to have the data in the new "
            "format."
        )
    if any(d.format == "later" for d in data.derivatives):
        out.append(
            "    A later version of behapy wrote a derivative of a later format; "
            "this version does not read it."
        )
    without = data.preprocessed_without_rejections
    if without:
        out.append(
            f"  recordings with preprocessed data and no rejections file: {len(without)}"
        )
        out.extend(f"    {stem} (in {', '.join(names)})" for stem, names in without.items())
        out.append(
            "    preprocess leaves these out, with overwrite either: their stored "
            "data stay as they are until the recording has a rejections file."
        )
    return out


def _refuse_report(root: Path, target: str, scripts) -> str | None:
    """Why the report is not written to ``target``; None if it can be.

    Checked before anything is written. The report never replaces a
    file: a target that exists is refused, and so are a script of the
    report, anything under ``rawdata/`` or ``derivatives/``, and a
    target whose folder does not exist.
    """
    report = Path(target).resolve()
    data = [(root / name).resolve() for name in ("rawdata", "derivatives")]
    listed = {path.resolve() for path in find_scripts(root, scripts)}
    if report in listed or any(report.is_relative_to(folder) for folder in data):
        return (
            f"the report is not written to {target}: it is a script of "
            "the report or lies under rawdata/ or derivatives/"
        )
    if report.is_dir():
        return f"the report is not written to {target}: it is a folder"
    if report.exists() or report.is_symlink():
        return (
            f"the report is not written to {target}: the file exists, and the "
            "report replaces no file. Name a new file."
        )
    if not report.parent.is_dir():
        return (
            f"the report is not written to {target}: its folder "
            f"{report.parent} does not exist"
        )
    return None


DESCRIPTION = (
    "Convert a project to behapy 0.9.0 and report on its analysis "
    "scripts. Without --apply nothing is written."
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments of the converter to ``parser``.

    ``behapy convert`` is a subcommand of the ``behapy`` command
    (``behapy.console``), which builds its parser with this.
    """
    parser.add_argument("root", help="root folder of the project")
    parser.add_argument(
        "--apply",
        action="store_true",
        help=(
            "write etc/preprocess.json and the settings files of the recordings "
            f"where they need it; the old files are kept as <name>{BACKUP_SUFFIX}"
        ),
    )
    parser.add_argument(
        "--scripts",
        nargs="+",
        metavar="PATH",
        help="files or folders of scripts to report on (default: <root>/scripts)",
    )
    parser.add_argument(
        "--report",
        metavar="FILE",
        help="also write the report to FILE, which must not exist",
    )


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Run the converter for the parsed ``args``; returns the exit status.

    An error of the arguments goes to ``parser.error``, which exits with
    status 2.
    """
    root = Path(args.root)
    if not root.is_dir():
        parser.error(f"{root} is not a folder")
    if args.report:
        # before anything is written, with --apply too
        refusal = _refuse_report(root, args.report, args.scripts)
        if refusal:
            parser.error(refusal)
    conversion = convert_project(root, apply=args.apply, scripts=args.scripts)
    text = format_report(conversion)
    sys.stdout.write(text)
    if args.report:
        try:
            # "x": the report replaces no file
            with open(args.report, "x", encoding="utf-8", newline="\n") as file:
                file.write(text)
        except OSError as e:
            sys.stderr.write(f"The report was not written to {args.report}: {e}\n")
            return 1
    return 0


def main(argv=None, prog: str = "python -m behapy.convert") -> int:
    """The command line of the converter; returns the exit status.

    Args:
        argv: The arguments; None for those of the command line.
        prog: The name of the command in the help and the messages.
    """
    parser = argparse.ArgumentParser(prog=prog, description=DESCRIPTION)
    add_arguments(parser)
    return run(parser.parse_args(argv), parser)


if __name__ == "__main__":
    sys.exit(main())
