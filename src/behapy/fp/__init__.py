"""Fibre photometry: rejection and normalisation.

``normalise`` turns the channels of a recording, a
``behapy.containers.Raw``, into dF/F with the method that a
``behapy.config.PreprocessConfig`` gives each signal channel, and
returns a ``behapy.containers.Preprocessed``; ``METHODS`` is the
registry of those methods. ``downsample``, ``find_disconnects``,
``intervals_to_mask`` and ``reject`` take a ``Raw`` or a frame of
channels. The array
functions (``joint_fit_arrays``, ``sequential_fit_arrays``,
``debleach_arrays``, ``detrend_arrays``) do the same work on numpy
arrays, without a config.

Only the names below are re-exported. Everything else is reached under
its submodule: ``behapy.fp.io`` (``Event``, ``map_events``, ...),
``behapy.fp.baseline`` (``fit_dblexp``), ``behapy.fp.control`` and
``behapy.fp.steps`` (their constants), ``behapy.fp.settings``. The
functions that load, store or list recordings are methods of
``behapy.dataset.Dataset``.
"""
from .io import downsample, index_seconds
from .rejection import (
    find_disconnects,
    intervals_to_mask,
    reject,
)
from .baseline import dblexp
from .control import (
    split_ranges,
    merge_ranges,
    fit_control_ranges,
)
from .steps import starting_point
from .joint import JointFit, joint_fit_arrays
from .sequential import (
    DebleachFit,
    SequentialFit,
    debleach_arrays,
    sequential_fit_arrays,
)
from .detrend import DetrendFit, detrend_arrays
from .methods import METHODS, Method, MethodResult
from .normalise import normalise

__all__ = [
    "downsample",
    "index_seconds",
    "find_disconnects",
    "intervals_to_mask",
    "reject",
    "dblexp",
    "starting_point",
    "split_ranges",
    "merge_ranges",
    "fit_control_ranges",
    "JointFit",
    "joint_fit_arrays",
    "DebleachFit",
    "SequentialFit",
    "debleach_arrays",
    "sequential_fit_arrays",
    "DetrendFit",
    "detrend_arrays",
    "METHODS",
    "Method",
    "MethodResult",
    "normalise",
]
