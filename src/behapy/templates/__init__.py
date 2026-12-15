"""Two-level regression of event responses.

Level 1 (``build_templates``) fits one response template per event
type: the data are modelled as the sum, over the events, of the template
of each event's type placed at the event's onset, plus a constant per
recording. Level 2 (``fit_event_scales``) gives every event its own
scale on the template of its type, zero or above unless
``non_negative=False``. ``two_level_fit`` runs both.

The argument ``pooling`` of ``build_templates`` says which recordings
share a template: all of them (``"all"``), those of a group (``Group``),
each recording on its own (``"recording"``), or each recording on its
own with its template shrunk through its pooling levels towards that of
its group, or of all recordings (``Shrink``).

Data are indexed by the recording levels (for example subject, session,
task, run, label) and then by ``time`` as Timedelta. Events are an
events frame (``behapy.events.check_events``): indexed by the same
recording levels, then by ``onset`` as Timedelta and by ``event_id``,
the type of the event. The sampling rate is the argument ``fs``, in Hz.
A rejected sample is NaN in the data. Windows and template offsets are
in seconds. A window is one ``(start, end)`` for every event type, or a
dict with one such pair per event type, as in
``behapy.events.extract_erts``: the template of each type then spans its
own window.

The functions here are built on the solvers of
``behapy.templates.solvers`` (``template_statistics``,
``solve_templates``, ``fit_event_scales``) and
``behapy.templates.pooling`` (``block_statistics``, ``solve_hierarchy``,
``choose_lambdas``), which work from per-recording statistics and keep
memory independent of the amount of data. Those modules have their own
conventions (``data.attrs["fs"]``, an ``event_id`` column, templates
named ``beta`` with a level ``event``) and are reached under their own
names; of them only ``bspline_basis``, ``raised_cosine_basis`` and
``break_basis`` are exported here, for the argument ``basis``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from ..events import _checked_progress, check_events
from . import pooling as _pl
from . import solvers as _sv
from .solvers import break_basis, bspline_basis, raised_cosine_basis

__all__ = [
    "DEFAULT_LEVELS",
    "POOLING",
    "Group",
    "Shrink",
    "TemplateFit",
    "TwoLevelFit",
    "break_basis",
    "bspline_basis",
    "build_templates",
    "event_weights",
    "fit_event_scales",
    "raised_cosine_basis",
    "two_level_fit",
]

logger = logging.getLogger(__name__)

# The strings that the ``pooling`` argument of build_templates accepts;
# "group" and "shrink" stand for Group() and Shrink().
POOLING = ("all", "group", "recording", "shrink")

# The grouping that ``levels=None`` stands for, the recording site:
# those of these names that are recording levels of the data.
DEFAULT_LEVELS = ("subject", "label")


@dataclass(frozen=True)
class Group:
    """Pooling within groups: one template per event type and group.

    Attributes:
        levels: The names of the recording index levels whose values
            define a group, for example ``("subject",)`` or
            ``("subject", "label")``; one name can be given as a string.
            None, the default, is the recording site: those of
            ``DEFAULT_LEVELS``, ``("subject", "label")``, that are
            recording levels of the data. ``()`` puts all recordings
            into one group.
    """

    levels: object = None


@dataclass(frozen=True)
class Shrink:
    """Partial pooling: one template per event type and recording, shrunk.

    The recordings form a tree. At its top are the groups (``groups``):
    each has a template of its own, and nothing is pooled from one group
    to another. Without groups, all recordings are one group, whose
    template is that of all recordings. Between the recording and its
    group are the pooling levels (``levels``), for example the recording
    site: the template of a recording is pulled towards that of its node
    of the first pooling level, that one towards its node of the next,
    and the last towards that of its group, by a penalty on the squared
    difference. A penalty is in units of events: a penalty of 60 weighs
    the template of the node above like 60 events of the recording. 0
    leaves the node below free, as ``"recording"`` does at the first
    edge, and infinity ties it to the node above. With a basis (the
    argument ``basis`` of ``build_templates``) the penalty is still in
    units of events: each basis is made orthonormal, so that the penalty
    weighs the squared difference of the templates over their samples,
    as without a basis.

    For example, with recordings of two brain regions, whose responses
    have no reason to be alike, ``Shrink("subject", groups="region")``
    shrinks each recording towards its subject's template in its region,
    and that towards the template of the region, and never pools one
    region with the other. ``Shrink((), groups=("subject", "label",
    "task"))`` shrinks the sessions of each subject, fibre and task
    towards their template, and pools nothing across subjects or tasks.
    A group that is not a recording level, such as a region that the
    label or the subject decides, is added as a level first
    (``behapy.columns``).

    Attributes:
        levels: The pooling levels: as the levels of ``Group``, or a
            list of tuples of names for nested pooling levels from the
            recording upwards, for example ``[("subject", "label"),
            ("subject",)]``, or ``()`` for none between the recording
            and its group. Each pooling level is taken within the
            groups: with ``groups="region"``, the level ``"subject"``
            is the subject within the region, ``("subject",
            "region")``, and a level that within the groups is the
            groups themselves is refused. None is the recording site,
            those of ``DEFAULT_LEVELS``, ``("subject", "label")``, that
            are recording levels; and none when there are neither or the
            site within the groups is the groups.
        penalty: ``"cv"`` chooses one penalty per event type and edge of
            the tree by cross-validation over time blocks: the penalties
            that give the lowest mean squared error on held-out blocks,
            found by a coordinate search over a fixed grid. Otherwise
            the penalties, in events: one value per edge of the tree
            from the recording upwards, which is one more than the
            number of pooling levels (recording to the first pooling
            level, ..., the last pooling level to the group). Each value
            is one number, or one
            number per event type in the order of ``event_types``
            (sorted, when that is None). One number alone is used for
            every edge and every event type. With events nested in
            longer events, such as rewards during a long cue, one
            penalty for both types can move differences between the
            recordings in the template of the long event into the
            template of the short one, where the long event is pooled
            more than its recordings warrant; ``"cv"``, which chooses a
            penalty per event type, and one number per event type avoid
            it. 0 is no pooling at that edge, ``inf`` full pooling.
        block_s: The length in seconds of the time blocks of the
            cross-validation, counted from the first sample of each
            recording. The statistics are accumulated per block also
            when the penalties are given.
        folds: With ``penalty="cv"``, the number of folds: block k of
            every recording is in fold k modulo ``folds``, so a
            recording with fewer blocks than folds is held out in the
            first folds only.
        groups: The names of the recording levels whose values make the
            groups: one name, or a tuple of names, for example
            ``"region"`` or ``("subject", "label", "task")``. ``()``,
            the default, makes all recordings one group, the root of the
            tree, as before groups were added.
    """

    levels: object = None
    penalty: object = "cv"
    block_s: float = 300.0
    folds: int = 6
    groups: object = ()


@dataclass
class TemplateFit:
    """Result of ``build_templates``.

    Attributes:
        templates: The templates, in the units of the data: a Series
            named ``template``, sorted by its index. The index is
            (``event_id``, ``offset``) with ``"all"``, the levels of the
            group and then ``event_id`` and ``offset`` with ``Group``,
            and the recording levels and then ``event_id`` and
            ``offset`` with ``"recording"`` and ``Shrink``; ``offset``
            is in seconds from the onset.
        intercepts: The constant of each recording, in the units of the
            data, indexed by the recording levels and named
            ``intercept``. NaN without an intercept and for a recording
            without a valid sample.
        n_events: The number of events that were placed, per recording
            (rows) and event type (columns, named ``event_id``).
        n_unmatched: Per recording, the number of events with no data
            sample within half a sample of their onset, which were
            skipped.
        rss: Per group of recordings that were fitted together, the
            residual sum of squares over the samples the fit used, in
            squared units of the data. The keys are tuples of the values
            of the pooled levels: ``()`` with ``"all"``. None with
            ``Shrink``.
        n_obs: Per group, with the keys of ``rss``, the number of
            samples the fit used. None with ``Shrink``.
        window: ``(start, end)`` of the templates in seconds; or, when
            a window per event type was given, a dict with the
            ``(start, end)`` of each type that was fitted (see also
            ``windows``).
        fs: The sampling rate in Hz.
        pooling: The pooling as it was used: ``"all"``,
            ``"recording"``, a ``Group`` whose ``levels`` is the tuple
            of names that was used, or a ``Shrink`` whose ``levels`` is
            the list of tuples of the pooling levels that were used,
            from the recording upwards, each with the names of the
            groups, and whose ``groups`` is a tuple of names, with
            ``penalty``, ``block_s`` and ``folds`` as given.
        event_types: The event types that were fitted, in the order in
            which they were given, or sorted when none were given. This
            is not always the order of the rows of ``templates``, which
            are sorted by the index.
        penalties: With ``Shrink``, the penalties that were used, in
            events: a list per edge of the tree, from the recording
            upwards to the groups, of one penalty per event type in the
            order of ``event_types``. None otherwise.
        cv_error: With ``Shrink`` and ``penalty="cv"``, the held-out
            mean squared error of the chosen penalties, in squared units
            of the data. None otherwise.
        group_templates: With ``Shrink``, the templates of the nodes
            of the tree, towards which those of the recordings are
            shrunk: a list with one Series per pooling level of
            ``pooling.levels``, from the recording upwards, and then
            the templates of the groups; without groups, the template
            of all recordings, the root of the tree. Each is named
            ``template`` and indexed by the names of its level (none for
            the root), ``event_id`` and ``offset``, and sorted by its
            index; with ``levels=()`` the list holds the groups, or the
            root, alone. None otherwise.
    """

    templates: pd.Series
    intercepts: pd.Series
    n_events: pd.DataFrame
    n_unmatched: pd.Series
    rss: Optional[dict]
    n_obs: Optional[dict]
    window: tuple
    fs: float
    pooling: object
    event_types: list
    penalties: Optional[list] = None
    cv_error: Optional[float] = None
    group_templates: Optional[list] = None

    @property
    def windows(self) -> dict:
        """The window of each fitted event type, ``{event_id: (start,
        end)}`` in seconds, whether one window or one per type was
        given."""
        if isinstance(self.window, Mapping):
            return {name: tuple(self.window[name]) for name in self.event_types}
        return {name: tuple(self.window) for name in self.event_types}


@dataclass
class TwoLevelFit:
    """Result of ``two_level_fit``.

    Attributes:
        fit: The level-1 result, as ``build_templates`` returns it. The
            templates are ``fit.templates``.
        scales: The level-2 table, as ``fit_event_scales`` returns it,
            or None when ``two_level_fit`` was called with
            ``per_event=False``.
        non_negative: Whether the scales were held at zero or above,
            the argument ``non_negative`` of ``two_level_fit``; None
            when ``per_event`` was False.
    """

    fit: TemplateFit
    scales: Optional[pd.DataFrame]
    non_negative: Optional[bool] = None


def _pooling_value(pooling):
    """``pooling`` as ``"all"``, ``"recording"``, a Group or a Shrink."""
    if isinstance(pooling, (Group, Shrink)):
        return pooling
    if isinstance(pooling, str):
        if pooling in ("all", "recording"):
            return pooling
        if pooling == "group":
            return Group()
        if pooling == "shrink":
            return Shrink()
    raise ValueError(
        "pooling must be 'all', 'recording', a Group or a Shrink ('group' "
        f"and 'shrink' stand for Group() and Shrink()), not {pooling!r}"
    )


def _pair_value(value, name: str) -> tuple:
    """``(start, end)`` in seconds, as two floats."""
    try:
        start, end = value
        start, end = float(start), float(end)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be (start, end) in seconds, got {value!r}"
        ) from None
    if not (np.isfinite(start) and np.isfinite(end) and start < end):
        raise ValueError(
            f"{name} must be (start, end) in seconds with start < end, got {value!r}"
        )
    return start, end


def _window_value(window):
    """``window`` as ``(start, end)``, or as a dict of them by event type."""
    if isinstance(window, Mapping):
        return {
            name: _pair_value(pair, f"The window of {name!r}")
            for name, pair in window.items()
        }
    return window


def _window_types(window, events_s, event_types) -> Optional[list]:
    """The event types to fit with a window per event type.

    With one window, ``event_types`` as given. With a dict: the types
    given, each of which needs a window; or, when none are given, the
    types of the events that have a window, sorted, and a warning names
    those without one, which are left out.
    """
    if not isinstance(window, Mapping):
        return event_types
    if event_types is not None:
        event_types = list(event_types)
        missing = [name for name in event_types if name not in window]
        if missing:
            raise ValueError(
                f"The event types {missing} are to be fitted but have no window"
            )
        return event_types
    present = sorted(pd.unique(events_s["event_id"].dropna()))
    without = [name for name in present if name not in window]
    if without:
        logger.warning(
            f"No window for the event types {without}; they are left out of "
            "the templates"
        )
    return [name for name in present if name in window]


def _fit_window(window, types) -> object:
    """The ``window`` of a TemplateFit: the pair, or that of each type fitted."""
    if isinstance(window, Mapping):
        return {name: window[name] for name in types}
    return (float(window[0]), float(window[1]))


def _for_solvers(data, events, fs, weights=None):
    """The arguments in the form that the solver modules take.

    Returns ``data`` as a shallow copy whose ``attrs`` hold ``fs`` (the
    solvers read the sampling rate there; the caller's frame and its
    ``attrs`` are left alone), ``events`` with ``event_id`` as a column,
    and ``weights`` with the index of those events.
    """
    check_events(events)
    number = isinstance(fs, (int, float, np.integer, np.floating))
    if isinstance(fs, (bool, np.bool_)) or not number or not 0 < fs < np.inf:
        raise ValueError(
            f"fs must be the sampling rate in Hz, a positive number, got {fs!r}"
        )
    data = data.copy(deep=False)
    data.attrs = {"fs": float(fs)}
    columns = events.reset_index("event_id")
    if weights is not None:
        if not isinstance(weights, pd.Series) or not weights.index.equals(
            events.index
        ):
            raise ValueError("weights must be a Series with the index of events")
        weights = pd.Series(weights.to_numpy(), index=columns.index)
    return data, columns, weights


def _own_names(templates: pd.Series) -> pd.Series:
    """Templates of the solvers under the names of this package."""
    if "event" in templates.index.names:
        templates = templates.rename_axis(index={"event": "event_id"})
    else:
        # the solvers return a Series without index levels when nothing
        # was fitted
        templates = pd.Series(
            dtype=float,
            index=pd.MultiIndex.from_arrays(
                [np.array([], dtype=object), np.array([], dtype=float)],
                names=("event_id", "offset"),
            ),
        )
    templates = templates.rename("template")
    templates.attrs = {}
    return templates


def _counts(stats) -> tuple:
    """The events placed and the events without a sample, per recording."""
    index = stats.recording_index()
    n_events = pd.DataFrame(
        np.asarray(stats.n_events),
        index=index,
        columns=pd.Index(list(stats.event_types), name="event_id"),
    )
    n_unmatched = pd.Series(
        np.asarray(stats.n_unmatched), index=index, name="n_unmatched"
    )
    return n_events, n_unmatched


def _grouping_levels(levels, id_names: list, kind: str) -> list:
    """``levels`` as a list of grouping levels from the recording upwards.

    Each grouping level is a tuple of names of recording levels; an
    empty list means that there is no level between the recording and
    all recordings. ``levels`` is None (the recording site, see
    ``DEFAULT_LEVELS``), one name, a sequence of names (one grouping
    level) or a sequence of such sequences (nested grouping levels).
    ``kind`` is ``"group"`` or ``"shrink"``.
    """
    if levels is None:
        site = tuple(name for name in DEFAULT_LEVELS if name in id_names)
        if site:
            return [site]
        if kind == "group":
            raise ValueError(
                "Group needs levels, the names of the index levels that "
                "define a group: the default is the recording site, "
                f"{DEFAULT_LEVELS}, and neither is a recording index level "
                f"of data, which are {id_names}"
            )
        return []
    if isinstance(levels, str):
        tree = [(levels,)]
    else:
        levels = list(levels)
        if all(isinstance(name, str) for name in levels):
            tree = [tuple(levels)] if levels else []
        else:
            tree = [
                (level,) if isinstance(level, str) else tuple(level)
                for level in levels
            ]
    unknown = [name for level in tree for name in level if name not in id_names]
    if unknown:
        raise ValueError(
            f"levels {list(dict.fromkeys(unknown))} are not recording index "
            f"levels of data, which are {id_names}"
        )
    return tree


def _group_levels(groups, id_names: list) -> tuple:
    """``groups`` of a Shrink as a tuple of names of recording levels."""
    if groups is None:
        return ()
    if isinstance(groups, str):
        names = (groups,)
    else:
        try:
            names = tuple(groups)
        except TypeError:
            names = None
        if names is None or not all(isinstance(name, str) for name in names):
            raise ValueError(
                "groups must be the name of a recording level, or a tuple of "
                f"names, not {groups!r}"
            )
    unknown = [name for name in names if name not in id_names]
    if unknown:
        raise ValueError(
            f"groups {list(dict.fromkeys(unknown))} are not recording index "
            f"levels of data, which are {id_names}"
        )
    return tuple(dict.fromkeys(names))


def _shrink_tree(shrink, id_names: list) -> tuple:
    """The pooling levels and the groups of a Shrink.

    Returns ``(levels, groups)``: ``levels`` the list of the pooling
    levels from the recording upwards, each a tuple of names with the
    names of the groups added, and ``groups`` the tuple of names of the
    groups, ``()`` for all recordings in one group.
    """
    groups = _group_levels(shrink.groups, id_names)
    levels = _grouping_levels(shrink.levels, id_names, "shrink")
    within = [level + tuple(n for n in groups if n not in level) for level in levels]
    if shrink.levels is None:
        # the recording site, unless within the groups it is the groups
        return [level for level in within if set(level) != set(groups)], groups
    if not groups:
        # the levels as they were before groups were added
        return within, groups
    for level, inside in zip(levels, within):
        if set(inside) == set(groups):
            raise ValueError(
                f"The pooling level {level} within the groups {groups} is the "
                "groups themselves: leave it out of levels"
            )
    for below, above in zip(within, within[1:]):
        if set(below) == set(above):
            raise ValueError(
                f"The pooling levels {below} and {above} are the same level "
                f"within the groups {groups}"
            )
    return within, groups


def _penalties(penalty, n_edges: int, n_types: int) -> Optional[list]:
    """``penalty`` as one array of ``n_types`` penalties per edge.

    Returns None for ``"cv"``.
    """
    if isinstance(penalty, str):
        if penalty != "cv":
            raise ValueError(
                f"penalty must be 'cv' or numbers, not {penalty!r}"
            )
        return None
    try:
        one_number = np.ndim(penalty) == 0
    except ValueError:
        # edges with one number and edges with one number per event type
        one_number = False
    per_edge = [penalty] * n_edges if one_number else list(penalty)
    if len(per_edge) != n_edges:
        raise ValueError(
            "penalty needs one value per edge of the tree from the recording "
            f"upwards, which has {n_edges}, got {len(per_edge)}"
        )
    penalties = []
    for edge, value in enumerate(per_edge):
        try:
            values = np.broadcast_to(
                np.asarray(value, dtype=float), (n_types,)
            ).copy()
        except (TypeError, ValueError):
            raise ValueError(
                f"the penalty of edge {edge} must be one number or one "
                f"number per event type ({n_types}), got {value!r}"
            ) from None
        if np.isnan(values).any() or (values < 0).any():
            raise ValueError(
                f"the penalty of edge {edge} must be 0 or larger (inf for "
                f"full pooling), got {value!r}"
            )
        penalties.append(values)
    return penalties


def _as_lists(penalties: Optional[list]) -> Optional[list]:
    """Penalties as a list per edge of one float per event type."""
    if penalties is None:
        return None
    return [[float(value) for value in edge] for edge in penalties]


# A basis whose condition number is above this does not have full
# column rank for Shrink.
_MAX_CONDITION = 1e10


def _orthonormal_bases(basis, types: list):
    """``basis`` with each array replaced by the Q of its reduced QR.

    The Q has the span of the array and orthonormal columns, so that a
    penalty on the difference of coefficients is the penalty on the
    difference of templates over their samples. One array stays one
    array; a dict becomes a dict over ``types``, with None for a type
    that has None or is missing. An array that is not two-dimensional
    is left as it is, for the statistics to refuse.

    Raises:
        ValueError: If an array has values that are not finite or does
            not have full column rank.
    """
    if basis is None:
        return None

    def orthonormal(B, whose):
        B = np.asarray(B, dtype=float)
        if B.ndim != 2:
            return B
        if not np.isfinite(B).all():
            raise ValueError(f"The basis {whose} has values that are not finite")
        n, k = B.shape
        s = np.linalg.svd(B, compute_uv=False) if k <= n and k else np.zeros(1)
        if k == 0 or k > n or not s[-1] > 0 or s[0] / s[-1] > _MAX_CONDITION:
            raise ValueError(
                f"The basis {whose} ({n} offsets, {k} functions) does not have "
                "full column rank, which Shrink needs: give fewer functions or "
                "functions that are linearly independent"
            )
        return np.linalg.qr(B, mode="reduced")[0]

    if isinstance(basis, Mapping):
        return {
            e: None if basis.get(e) is None else orthonormal(basis[e], f"of {e!r}")
            for e in types
        }
    return orthonormal(basis, "for every event type")


def _shrunk_templates(
    data, events, window, fs, shrink: Shrink, weights, event_types, progress=None,
    basis=None,
) -> TemplateFit:
    """Templates per recording, shrunk along the tree of ``shrink.levels``.

    ``data``, ``events`` and ``weights`` are in the form of the solvers.
    With ``basis``, each array is replaced by an orthonormal basis of
    its span (``_orthonormal_bases``), and the templates are returned
    over the offsets of each type's window, as without a basis.
    """
    id_names = list(data.index.names[:-1])
    pool_levels, groups = _shrink_tree(shrink, id_names)
    # The levels of the tree below its root: with groups, the groups are
    # its top level, and the edge from them to the root has the penalty
    # 0, which pools nothing across them; the root is then not reported.
    tree_levels = pool_levels + ([groups] if groups else [])
    n_edges = len(pool_levels) + 1
    # The event types of template_statistics, named here so that the
    # penalties can be checked before the statistics are accumulated.
    if event_types is None:
        types = sorted(pd.unique(events["event_id"].dropna()))
    else:
        types = list(event_types)
    penalties = _penalties(shrink.penalty, n_edges, len(types))
    if not shrink.block_s > 0:
        raise ValueError(f"block_s must be positive, got {shrink.block_s!r}")
    folds = shrink.folds
    whole = isinstance(folds, (int, np.integer)) and not isinstance(folds, bool)
    if penalties is None and not (whole and folds >= 2):
        raise ValueError(
            f"folds must be a whole number of at least 2, got {folds!r}"
        )
    used = Shrink(
        levels=pool_levels,
        penalty=shrink.penalty,
        block_s=shrink.block_s,
        folds=shrink.folds,
        groups=groups,
    )
    basis = _orthonormal_bases(basis, types)

    def nothing_fitted(types, penalties):
        return TemplateFit(
            templates=_own_names(pd.Series(dtype=float)),
            intercepts=pd.Series(dtype=float, name="intercept"),
            n_events=pd.DataFrame(columns=pd.Index(types, name="event_id")),
            n_unmatched=pd.Series(dtype=np.int64, name="n_unmatched"),
            rss=None,
            n_obs=None,
            window=_fit_window(window, types),
            fs=float(fs),
            pooling=used,
            event_types=list(types),
            penalties=_as_lists(penalties),
            cv_error=None,
            group_templates=[_own_names(pd.Series(dtype=float)) for _ in range(n_edges)],
        )

    if len(data) == 0:
        return nothing_fitted(types, penalties)

    def statistics(types):
        return _pl.block_statistics(
            data,
            events,
            window,
            block_s=shrink.block_s,
            event_scales=weights,
            valid=None,
            event_types=types,
            basis=basis,
            progress=progress,
        )

    blocks = statistics(types)
    # An event type without any event that has a data sample would get
    # templates of zeros: it is left out, and the statistics are
    # accumulated again for the other types.
    placed = np.asarray(blocks.total.n_events).sum(axis=0)
    kept = [i for i in range(len(types)) if placed[i] > 0]
    if len(kept) < len(types):
        dropped = [types[i] for i in range(len(types)) if placed[i] == 0]
        logger.warning(
            f"No event of the types {dropped} has a data sample in any "
            "recording; they are left out of the shrunk templates"
        )
        types = [types[i] for i in kept]
        if penalties is not None:
            penalties = [edge[kept] for edge in penalties]
        if not types:
            return nothing_fitted(types, penalties)
        blocks = statistics(types)
    stats = blocks.total
    tree = _pl.tree_from_levels(stats.keys, stats.id_names, tree_levels)
    # with groups, the edge from the groups to the root pools nothing
    top = [np.zeros(len(types))] if groups else []
    cv_error = None
    if penalties is None:
        if blocks.n_blocks < 2:
            raise ValueError(
                "penalty='cv' needs at least two time blocks, and no "
                f"recording is longer than block_s = {shrink.block_s} s; "
                "give a shorter block_s or the penalties"
            )
        fixed = {(n_edges, t): 0.0 for t in range(len(types))} if groups else None
        penalties, cv_error, _ = _pl.choose_lambdas(
            _pl.BlockCV(blocks, int(folds), types=types),
            tree,
            n_edges=len(tree) + 1,
            fixed=fixed,
            progress=progress,
        )
        penalties = penalties[:n_edges]
    Ap, bp, _, a, n, sy = _pl.profile_intercept(stats.A, stats.b, stats.yy)
    col_type = stats.col_type
    solution = _pl.solve_hierarchy(Ap, bp, tree, penalties + top, col_type)
    beta = solution.beta
    bases = stats.type_bases()

    def values(coefficients):
        """Templates over the offsets of each type's window, one row per
        row of ``coefficients``."""
        if bases is None:
            return coefficients
        return np.concatenate(
            [coefficients[:, col_type == i] @ B.T for i, B in enumerate(bases)],
            axis=1,
        )

    n_offsets = len(stats.offsets)
    if stats.in_window is None:
        offsets_s = stats.offsets / stats.fs
        columns = {}
    else:
        # a window per event type: the offset and the type of every value
        offsets_s = stats.offsets[stats.columns % n_offsets] / stats.fs
        columns = {"col_type": stats.columns // n_offsets}
    if stats.id_names:
        templates = _pl.templates_series(
            values(beta), stats.keys, stats.id_names, types, offsets_s, **columns
        )
    else:
        # one recording without recording levels: templates_series needs
        # a level to key the recording by
        templates = _pl.templates_series(
            values(beta), [(0,)], ["recording"], types, offsets_s, **columns
        ).droplevel("recording")
    # templates_series returns the recordings in the order of the data
    # and the event types in the order of ``types``; the result is
    # sorted by its index, as that of the other values of pooling is.
    templates = templates.sort_index()
    # the templates of the nodes of each pooling level and of the groups,
    # or of the root without groups
    group_templates = []
    level_keys = _pl.level_keys(stats.keys, stats.id_names, tree_levels)
    for names, keys, nodes in zip(tree_levels, level_keys, solution.nodes):
        group_templates.append(
            _own_names(
                _pl.templates_series(
                    values(nodes), keys, names, types, offsets_s, **columns
                ).sort_index()
            )
        )
    if not groups:
        root = _pl.templates_series(
            values(solution.nodes[-1]), [(0,)], ["all"], types, offsets_s, **columns
        )
        group_templates.append(_own_names(root.droplevel("all").sort_index()))
    n_events, n_unmatched = _counts(stats)
    return TemplateFit(
        templates=_own_names(templates),
        intercepts=pd.Series(
            _pl.recording_intercepts(beta, a, n, sy),
            index=stats.recording_index(),
            name="intercept",
        ),
        n_events=n_events,
        n_unmatched=n_unmatched,
        rss=None,
        n_obs=None,
        window=_fit_window(window, types),
        fs=float(fs),
        pooling=used,
        event_types=list(types),
        penalties=_as_lists(penalties),
        cv_error=cv_error,
        group_templates=group_templates,
    )


def build_templates(
    data: pd.DataFrame | pd.Series,
    events: pd.DataFrame,
    window: tuple[float, float] | dict,
    *,
    fs: float,
    pooling,
    intercept: bool = True,
    basis: Optional[np.ndarray | dict] = None,
    min_events: int = 10,
    weights: Optional[pd.Series] = None,
    event_types: Optional[Iterable] = None,
    progress=None,
) -> TemplateFit:
    """Level 1: one response template per event type.

    The data are modelled as the sum, over the events, of the template
    of each event's type placed at the sample nearest the event's onset
    (a finite impulse response model), plus one constant per recording.
    The templates are the least-squares solution over the recordings
    that ``pooling`` puts together. Events of one type on one sample add
    up. An event with no data sample within half a sample of its onset
    is skipped, and a warning gives their number.

    Args:
        data: One column (a DataFrame with one column, or a Series) in
            the units of the signal, for example dF/F, indexed by the
            recording levels and then by time as Timedelta. NaN samples
            are left out, so a rejected sample is NaN. Samples that are
            missing from a recording leave a gap: offsets are counted on
            the regular sample grid of the recording, not in rows.
        events: An events frame: indexed by the same recording levels,
            then by ``onset`` as Timedelta and by ``event_id``, the type
            of each event.
        window: ``(start, end)`` of the template relative to the onset,
            in seconds. The template has one value per sample offset in
            ``arange(round(start * fs), round(end * fs))``, so the
            offset at ``end`` is not part of it. Or a dict with one such
            pair per event type, keyed by ``event_id``, as in
            ``extract_erts``: the template of each type spans its own
            window, and an event's regressors cover only the offsets of
            the window of its type. With ``event_types`` None, a type of
            the events without a window is left out, and a warning names
            it; a type in ``event_types`` needs a window. A dict whose
            windows are all the same gives the fit of that one window.
        fs: The sampling rate of ``data`` in Hz. ``data.attrs`` is not
            read.
        pooling: Which recordings share a template. There is no default.
            ``"all"``: one template per event type, fitted to all
            recordings together. ``Group(levels)``: one per event type
            and group. ``"recording"``: one per event type and
            recording. ``Shrink(levels, penalty, block_s, folds,
            groups)``: one per event type and recording, shrunk through
            the pooling levels towards the template of its group, or of
            all recordings when there are no groups.
            The strings ``"group"`` and ``"shrink"`` stand for
            ``Group()`` and ``Shrink()``.
        intercept: If True, one constant per recording is fitted with
            the templates, over all valid samples of the recording. If
            False, no constant is fitted and only the samples inside an
            event window enter the fit. ``Shrink`` needs True.
        basis: Optional array of shape (number of offsets in the window,
            number of basis functions), used for every event type: the
            template is ``basis @ coefficients`` (see ``bspline_basis``,
            ``raised_cosine_basis`` and ``break_basis``). Or a dict with
            a basis per event type: an array with a row per offset of
            the window of that type, or None for one free value per
            offset of that type; a type missing from the dict has None.
            With a window per event type the basis is such a dict. None,
            or a dict without an array for any type fitted, fits one
            free value per offset of every type. A type whose window
            has a few tens of samples needs no basis; a long window is
            better served by ``break_basis`` than by one free value per
            offset or by the uniform knots of ``bspline_basis``. With
            ``Shrink`` each array is replaced by an orthonormal basis of
            the same span (the Q of its QR), so that the penalty weighs
            the difference between templates over their samples, as it
            does without a basis: the templates do not depend on which
            basis of a span is given, and each array needs full column
            rank.
        min_events: A template value is fitted only if more than this
            many valid samples of the pooled recordings have an event at
            its offset; other offsets are left out of the result. With a
            basis (an array, or a dict with an array for any type
            fitted), every event type, those with None included, is
            fitted if any of its offsets passes.
            Not used with ``Shrink``, which returns every offset of
            every event type for every recording.
        weights: Optional weight per event, a Series of finite numbers
            with the index of ``events``. The response to an event is
            modelled as its weight times the template. None gives every
            event the weight 1. See ``event_weights``.
        event_types: The event types to fit. Events of other types are
            ignored. None fits all types in ``events``, sorted. With
            ``Shrink``, a type of which no event has a data sample in
            any recording is left out, and a warning names it.
        progress: None, or a function called as ``progress(done, total,
            recording)`` after each recording: ``done`` recordings of
            ``total``, and ``recording`` the tuple of the values of its
            recording levels (``()`` for data without any). An exception
            that it raises ends the call.
            It is called as the statistics of the recordings are
            accumulated. With ``Shrink`` they are accumulated once per
            time block, so ``done`` and ``total`` count recordings times
            blocks (twice over when a type is left out). The choice of
            the penalties (``penalty="cv"``) comes next, and calls it
            after each of its held-out errors with ``recording`` the
            string ``"penalty search"``: a count of its own, of at most
            ``total`` (``pooling.choose_lambdas``).

    Returns:
        TemplateFit. Its ``templates`` is the Series of the templates.

    Raises:
        TypeError: If ``fs`` or ``pooling`` is not given.
        ValueError: If ``events`` is not an events frame; ``fs`` is not
            a positive number; ``pooling`` is not one of its values; a
            name in the levels is not a recording level, a ``Group`` is
            given nested levels, or its levels are None and neither
            default name is a recording level; the pooling levels of a
            ``Shrink`` are not nested, or within its groups one of them
            is the groups or the same as the next; its ``groups`` are not
            names of recording levels; its ``penalty`` is neither
            ``"cv"`` nor one non-negative value per edge;
            ``penalty="cv"`` has fewer than two time blocks; the
            recording levels of ``data`` and ``events`` differ; ``data``
            has more than one column or times that do not increase on
            the sampling grid; a window of a dict is not ``(start,
            end)`` with start before end or holds no sample offset, or a
            type in ``event_types`` has no window in it; ``weights``
            or ``basis`` do not fit; or, with ``Shrink``, an array of
            ``basis`` does not have full column rank.
        NotImplementedError: With ``Shrink`` and ``intercept=False``.
    """
    pooling = _pooling_value(pooling)
    progress = _checked_progress(progress)
    if isinstance(basis, Mapping) and all(b is None for b in basis.values()):
        basis = None
    data_s, events_s, weights_s = _for_solvers(data, events, fs, weights)
    window = _window_value(window)
    event_types = _window_types(window, events_s, event_types)
    if isinstance(pooling, Shrink):
        if not intercept:
            raise NotImplementedError(
                "Shrink needs the intercept per recording (intercept=True)"
            )
        return _shrunk_templates(
            data_s, events_s, window, fs, pooling, weights_s, event_types, progress,
            basis=basis,
        )
    if pooling == "all":
        by = None
        used = "all"
    elif pooling == "recording":
        by = "recording"
        used = "recording"
    else:
        id_names = list(data.index.names[:-1])
        tree_levels = _grouping_levels(pooling.levels, id_names, "group")
        if len(tree_levels) > 1:
            raise ValueError(
                f"Group takes one grouping level, got {tree_levels}; nested "
                "levels are for Shrink"
            )
        by = tree_levels[0] if tree_levels else ()
        used = Group(levels=tuple(by))
    stats = _sv.template_statistics(
        data_s,
        events_s,
        window,
        event_scales=weights_s,
        valid=None,
        event_types=event_types,
        basis=basis,
        progress=progress,
    )
    solution = _sv.solve_templates(
        stats, by=by, min_events=min_events, intercept=intercept
    )
    n_events, n_unmatched = _counts(stats)
    return TemplateFit(
        templates=_own_names(solution.templates),
        intercepts=solution.intercepts,
        n_events=n_events,
        n_unmatched=n_unmatched,
        rss=dict(solution.rss),
        n_obs=dict(solution.n_obs),
        window=_fit_window(window, stats.event_types),
        fs=float(fs),
        pooling=used,
        event_types=list(stats.event_types),
        penalties=None,
        cv_error=None,
    )


def fit_event_scales(
    data: pd.DataFrame | pd.Series,
    events: pd.DataFrame,
    templates: TemplateFit | pd.Series,
    *,
    fs: float,
    non_negative: bool = True,
    progress=None,
) -> pd.DataFrame:
    """Level 2: one scale per event on the template of its type.

    The regressor of an event is the template of its type placed at the
    sample nearest the event's onset. Events whose regressors share
    samples form a cluster, and every cluster has its own constant. The
    scales and the constant of a cluster are the least-squares solution
    on the valid samples of the cluster, by default with every scale
    zero or above; where the solution is not unique, the one of minimum
    norm (two events of one type on one sample share their scale
    evenly).

    A scale is the size of the event's response in units of the
    template, so by default a scale is not allowed to turn the template
    upside down: a response that goes the other way, or none at all,
    gives the scale 0. The template carries the shape, dips included.
    The constraint is part of the fit, so holding one scale at zero
    changes the other scales of its cluster; it is not the same as
    setting negative scales to zero afterwards. Because the noise of a
    weak response can push its scale up but not below zero, the scales
    of weak responses, and their means, are biased upwards: read a scale
    near 0 as no response, and expect a difference between conditions
    with weak responses to come out smaller than it is. If events of one
    type respond in opposite directions, give them types of their own.

    Args:
        data: As in ``build_templates``.
        events: As in ``build_templates``.
        templates: A ``TemplateFit``, or its Series of templates:
            indexed by ``event_id``, ``offset`` (in seconds) and, before
            those, any of the recording levels. A recording uses the
            templates whose values of those levels equal its own.
        fs: The sampling rate of ``data`` in Hz.
        non_negative: If True (the default), every scale is zero or
            above, and a scale of 0 is one held at that bound. If False,
            the scales are the unconstrained least-squares solution,
            negative ones included, as in earlier versions. When the
            response to a single event is small against the noise,
            holding the scales at zero or above raises their mean,
            because the negative half of the noise is cut off: on
            simulated rewards of 0.66% dF/F in noise of about 1% dF/F,
            24% of the scales were at zero and the mean of the scales
            was 1.22 times the true mean, against 1.01 with False.
            Where the mean scale of a condition is the result, False is
            the unbiased choice.
        progress: None, or a function called as ``progress(done, total,
            recording)`` after each recording: ``done`` recordings of
            ``total``, and ``recording`` the tuple of the values of its
            recording levels (``()`` for data without any). An exception
            that it raises ends the call.

    Returns:
        DataFrame with one row per event of the recordings in ``data``,
        indexed as ``events`` (the recording levels, ``onset``,
        ``event_id``), in the order of the recordings in ``data``.
        Events of recordings without data get no row. Without any such
        event, for example when ``events`` has no rows, the frame has no
        rows, the columns below and the index levels of ``events``.
        Columns:

        - ``scale``: factor on the template, without unit; zero or
          above unless ``non_negative`` is False; NaN unless ``status``
          is ``"ok"``.
        - ``cluster``: number of the event's cluster within its
          recording, -1 if the event is in none.
        - ``cluster_intercept``: constant of that cluster, in the units
          of ``data``.
        - ``n_samples``: valid samples on which the event's regressor is
          not zero.
        - ``status``: ``"ok"``; ``"no_template"`` (no template for the
          event's type in its recording); ``"unmatched"`` (no data
          sample within half a sample of the onset);
          ``"no_valid_samples"`` (all samples of the regressor are NaN
          or outside the recording).

    Raises:
        TypeError: If ``fs`` is not given, or ``non_negative`` is not
            True or False.
        ValueError: If ``events`` is not an events frame; ``fs`` is not
            a positive number; the recording levels of ``data`` and
            ``events`` differ; or ``templates`` has no index level
            ``event_id``, or a level that is neither a recording level
            nor ``event_id`` or ``offset``.
    """
    if not isinstance(non_negative, (bool, np.bool_)):
        raise TypeError(
            f"non_negative must be True or False, got {non_negative!r}"
        )
    if isinstance(templates, TemplateFit):
        templates = templates.templates
    names = list(templates.index.names)
    if "event_id" not in names:
        raise ValueError(
            "templates must be indexed by event_id and offset (and any of "
            "the recording levels), as TemplateFit.templates is; their index "
            f"levels are {names}"
        )
    progress = _checked_progress(progress)
    data_s, events_s, _ = _for_solvers(data, events, fs)
    scales = _sv.fit_event_scales(
        data_s,
        events_s,
        templates.rename_axis(index={"event_id": "event"}),
        valid=None,
        non_negative=bool(non_negative),
        progress=progress,
    )
    if len(scales) == 0:
        # The solver returns a frame without index names that has two of
        # its columns; give it the form of a result with rows.
        scales = pd.DataFrame(
            {
                "scale": pd.Series(dtype=float),
                "cluster": pd.Series(dtype=np.int64),
                "cluster_intercept": pd.Series(dtype=float),
                "n_samples": pd.Series(dtype=np.int64),
                "status": pd.Series(dtype=str),
            }
        )
        scales.index = events.index[:0]
        return scales
    scales = scales.set_index("event_id", append=True)
    return scales.reorder_levels(list(events.index.names))


def two_level_fit(
    data: pd.DataFrame | pd.Series,
    events: pd.DataFrame,
    window: tuple[float, float] | dict,
    *,
    fs: float,
    pooling,
    per_event: bool = True,
    non_negative: bool = True,
    progress=None,
    **build_templates_arguments,
) -> TwoLevelFit:
    """Both levels: templates per event type, then a scale per event.

    Calls ``build_templates`` and then, unless ``per_event`` is False,
    ``fit_event_scales`` with those templates on the same data and
    events.

    Args:
        data: As in ``build_templates``.
        events: As in ``build_templates``.
        window: As in ``build_templates``, in seconds: one ``(start,
            end)``, or a dict with one per event type. Level 2 places
            the template of each type over its own window.
        fs: The sampling rate of ``data`` in Hz.
        pooling: As in ``build_templates``. There is no default.
        per_event: If True, level 2 is fitted and the result has the
            scale of every event. If False, only the templates are
            fitted.
        non_negative: As in ``fit_event_scales``: if True (the
            default), every scale is zero or above, which raises the
            mean of the scales when single responses are small against
            the noise; where the mean scale of a condition is the
            result, False is the unbiased choice. Not used when
            ``per_event`` is False.
        progress: As in ``build_templates``, passed to both calls, so
            that ``done`` counts the recordings again for level 2.
        **build_templates_arguments: The other arguments of
            ``build_templates`` (``intercept``, ``basis``,
            ``min_events``, ``weights``, ``event_types``).

    Returns:
        TwoLevelFit with ``fit``, the result of ``build_templates``,
        ``scales`` (None when ``per_event`` is False) and
        ``non_negative`` (None when ``per_event`` is False).

    Raises:
        TypeError: If ``per_event`` or ``non_negative`` is not True or
            False, or ``fs`` or ``pooling`` is not given.
        ValueError, NotImplementedError: As ``build_templates`` and
            ``fit_event_scales``.
    """
    if not isinstance(per_event, (bool, np.bool_)):
        raise TypeError(f"per_event must be True or False, got {per_event!r}")
    if not isinstance(non_negative, (bool, np.bool_)):
        raise TypeError(
            f"non_negative must be True or False, got {non_negative!r}"
        )
    fit = build_templates(
        data, events, window, fs=fs, pooling=pooling, progress=progress,
        **build_templates_arguments,
    )
    if not per_event:
        return TwoLevelFit(fit=fit, scales=None, non_negative=None)
    scales = fit_event_scales(
        data, events, fit, fs=fs, non_negative=non_negative, progress=progress
    )
    return TwoLevelFit(fit=fit, scales=scales, non_negative=bool(non_negative))


def event_weights(events: pd.DataFrame, spec: dict) -> tuple:
    """Copies of events under a new type, with a weight per event.

    For parametric modulation: the events of a source type are copied as
    a new type, and each copy gets a weight. Passed on as ``events`` and
    ``weights`` of ``build_templates``, the new type gets a template of
    its own: the change of the response per unit of the weight.

    Args:
        events: An events frame, as in ``build_templates``.
        spec: ``{new type: (source type, weights)}``. ``weights`` is a
            Series or array with one number per row of ``events``, of
            which the rows of the source type are used, or None for the
            weight 1. A NaN weight counts as 0.

    Returns:
        ``(events, weights)``: the events with the copies added, as an
        events frame, and a Series with the same index that holds 1 for
        the events that were given and the weight for each copy. Both
        are ordered by the recording and the onset, a copy after its
        original.

    Raises:
        ValueError: If ``events`` is not an events frame.
    """
    check_events(events)
    with_copies, weights = _pl.event_weights(events.reset_index("event_id"), spec)
    with_copies = with_copies.set_index("event_id", append=True)
    with_copies = with_copies.reorder_levels(list(events.index.names))
    return with_copies, pd.Series(weights.to_numpy(), index=with_copies.index)
