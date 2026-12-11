"""The names the port tests use, bound to behapy.

This is the only test module that says where a function lives in behapy. If a function ends up
under another name or module, change it here and nowhere else. The reference implementation that
the port was checked against (not part of this repository) has a module with the same names; with
``PORT_API`` set to that module's name the tests run against it.

Array-level functions (numpy arrays in, numpy arrays out; NaN = rejected sample):

    starting_point(t, Fa, Fb) -> (x0, bounds)
        x0: (8,) double-exponential parameters of sensor then control; bounds: (8, 2).
    joint_fit_arrays(t, Fa, Fb, fs, *, fixed_steps=(), reference_window=None, inverted_sensor=False,
                     x0=None, bounds=None, min_step=0.015, n_starts=32, seed=0, **options) -> result
        An adapter, defined below, of behapy.fp.joint_fit_arrays: the reference takes the times of
        known instrument changes as fixed_steps, and gives every rejected interval of at least
        gap_step_s a step that stays in dF/F. behapy takes an instrument change as an interval
        marked "instrument", and gives a rejected interval an instrument step by default.
        min_step: detected steps smaller than this fraction are pruned (None or 0: none are).
        n_starts: both stages run from the usual start and n_starts - 1 random starts (seed).
        result.dff, .Pa, .Pb, .control_ratio: arrays as long as t.
        result.params: (8,). result.transitions: list of (start, end) in s (after the edge rule and pruning).
        result.pruned: list of (start, end, step as a fraction). result.n_detected, .n_edge: counts of
        transitions detected, and dropped or merged by the edge rule.
        result.gap_steps, .instrument_steps: lists of times in s.
        result.reference: dict with at least start, end, kept_s, short, c_ref.
        result.control_ranges: dict with at least edges, coefficients, negative_coupling.
    sequential_fit_arrays(t, Fa, Fb) -> result with .dff, .Pa, .Pb, .const, .slope
    debleach_arrays(t, F) -> result with .dff, .P
    dblexp(t, a1, a2, tau_base, tau_offset) -> 1 + a1 exp(-(t - t[0]) / tau_base) + a2 exp(-(t - t[0]) / (tau_base + tau_offset))

Template functions (pandas in, pandas out). The port tests give the data with ``attrs["fs"]``,
the events with ``event_id`` as a column and the templates as a Series named ``beta`` with a level
``event``, as the reference code does:

    template_statistics, solve_templates, fit_event_scales          (level 1 statistics and solve, level 2)
    block_statistics, BlockCV, tree_from_levels, profile_intercept, solve_hierarchy, choose_lambdas
        The solvers of behapy.templates.solvers and behapy.templates.pooling, which keep those
        conventions. fit_event_scales is called with non_negative=False: the reference code does
        not constrain the scales.
    build_templates(data, events, window, pooling=..., levels=..., penalty=..., ...) -> Series
    fit_templates(data, events, templates) -> DataFrame, one row per event
        Adapters, defined below, that call behapy.templates.build_templates and
        behapy.templates.fit_event_scales (events with ``event_id`` as an index level, ``fs`` and
        ``pooling`` by name, a TemplateFit as the result) and give the result back in the form of
        the reference code.
"""
import pandas as pd

from behapy import fp as _fp
from behapy import templates as _templates
from behapy.fp import (  # noqa: F401
    dblexp,
    debleach_arrays,
    sequential_fit_arrays,
    starting_point,
)
from behapy.templates.pooling import (  # noqa: F401
    BlockCV,
    block_statistics,
    choose_lambdas,
    profile_intercept,
    solve_hierarchy,
    tree_from_levels,
)
from behapy.templates import solvers as _solvers
from behapy.templates.solvers import (  # noqa: F401
    solve_templates,
    template_statistics,
)


def joint_fit_arrays(t, Fa, Fb, fs, *, fixed_steps=(), **options):
    """behapy.fp.joint_fit_arrays with the arguments of the reference code: an instrument step at
    each time of ``fixed_steps`` (a marked interval of no length), and the steps at rejected
    intervals kept in dF/F."""
    options.setdefault("gap_step_kind", "keep")
    marks = [(float(s), float(s), "instrument") for s in fixed_steps]
    return _fp.joint_fit_arrays(t, Fa, Fb, fs, interval_steps=marks, **options)


def fit_event_scales(data, events, templates, **arguments):
    """behapy.templates.solvers.fit_event_scales without the constraint on the scales (zero or
    above by default in behapy), which the reference code does not have."""
    arguments.setdefault("non_negative", False)
    return _solvers.fit_event_scales(data, events, templates, **arguments)


def _rejected_as_nan(data, valid):
    """``data`` with NaN where ``valid`` is False; ``attrs`` are kept."""
    if valid is None:
        return data
    keep = valid.to_numpy(dtype=bool)
    out = data.where(keep if data.ndim == 1 else keep[:, None])
    out.attrs = dict(data.attrs)
    return out


def build_templates(
    data,
    events,
    window,
    pooling="shrink",
    levels=("subject",),
    penalty="cv",
    intercept=True,
    valid=None,
    basis=None,
    min_events=10,
    event_scales=None,
    event_types=None,
    cv_block_s=300.0,
    cv_folds=6,
):
    """behapy.templates.build_templates with the arguments and result of the reference code."""
    if pooling == "group":
        pooling = _templates.Group(levels)
    elif pooling == "shrink":
        pooling = _templates.Shrink(levels, penalty, cv_block_s, cv_folds)
    indexed = events.set_index("event_id", append=True)
    weights = None
    if event_scales is not None:
        weights = pd.Series(event_scales.to_numpy(), index=indexed.index)
    fit = _templates.build_templates(
        _rejected_as_nan(data, valid),
        indexed,
        window,
        fs=data.attrs["fs"],
        pooling=pooling,
        intercept=intercept,
        basis=basis,
        min_events=min_events,
        weights=weights,
        event_types=event_types,
    )
    out = fit.templates.rename_axis(index={"event_id": "event"}).rename("beta")
    if isinstance(fit.pooling, _templates.Shrink):
        out.attrs.update(
            penalties=fit.penalties,
            cv_error=fit.cv_error,
            event_types=fit.event_types,
            levels=fit.pooling.levels,
        )
    return out


def fit_templates(data, events, templates, valid=None):
    """behapy.templates.fit_event_scales with the arguments and result of the reference code."""
    scales = _templates.fit_event_scales(
        _rejected_as_nan(data, valid),
        events.set_index("event_id", append=True),
        templates.rename_axis(index={"event": "event_id"}),
        fs=data.attrs["fs"],
        # the reference code does not constrain the scales
        non_negative=False,
    )
    return scales.reset_index("event_id")
