"""Memory-constrained solvers for the two-level event regression.

Level 1 fits one FIR template per event type by least squares on a design matrix of
samples x (event types x window offsets). Level 2 gives every event its own scale on its type's
template, plus one intercept per cluster of overlapping event windows. Before version 0.9.0
``behapy.events`` built both design matrices densely (``build_design_matrix``, ``regress``,
``build_event_design_matrix``, ``regress_events``, removed in 0.9.0). This
module gives the same estimates with memory that does not grow with the amount of data. "The
dense code" below means those removed functions.

Level 1: statistics, then solve
    ``template_statistics`` accumulates, per recording, the normal-equation statistics of the FIR
    model with a constant column: ``A = X'X``, ``b = X'y``, ``y'y`` and sample counts. ``X`` is
    built sparse from the event times, one chunk of samples at a time, so memory is
    O(events x offsets + p^2) per recording (p = event types x offsets). ``solve_templates`` solves
    from the statistics: per recording, pooled over all recordings, or over any grouping of the
    recording index levels, with or without an unpenalised intercept per recording (profiled out
    exactly, so pooled templates keep one intercept per recording). The statistics are kept per
    recording, so shrinkage or partial pooling can be added at the solve step without touching the
    data again. ``TemplateStatistics.project`` (or ``basis=`` at accumulation) applies a smooth
    basis per event type (``bspline_basis``, ``raised_cosine_basis``, ``break_basis``).

Level 2: clusters
    ``fit_event_scales`` solves each cluster of events with overlapping windows (connected
    components of their sample supports) on its own: the events' scales plus the cluster
    intercept, by minimum-norm least squares. The full level-2 design is block diagonal over these
    clusters, so this equals the pseudo-inverse solution of the whole recording. With
    ``non_negative`` (the default) the scales are held at zero or above: a cluster whose
    least-squares scales are all zero or above keeps them, and any other cluster is solved by
    non-negative least squares with its intercept free (``_non_negative_dense``,
    ``_non_negative_normal``). The dense code did not constrain the scales: its estimates are
    those with ``non_negative=False``.

``behapy.templates.build_templates`` and ``behapy.templates.fit_templates`` are the functions to
call; they are built on the ones here.

Behaviour that differs from the dense code:
    (a) per-event weights (``event_scales``) are used; (b) an intercept per recording is fitted
    (default on in ``solve_templates``); (c) level-2 scales are matched to their own events
    when some event types have no template; (d) events with no data sample within half a sample
    are skipped and counted, not placed at the start of the recording; (e) template offsets are
    rounded to samples, not truncated; (f) events of the same type on the same sample add up.
    Offsets are counted on each recording's regular sample grid, so removed samples leave gaps
    rather than shifting later samples (the dense code counted data rows). The dense code had
    (a) and (f) corrected, and (d) at level 1, before it was removed.

Only numpy, scipy and pandas are needed; there is no I/O.

Conventions: data and events are indexed by recording levels (for example subject, session, task,
run, label) plus ``time`` / ``onset`` as Timedelta, with ``data.attrs["fs"]`` the sampling rate in
Hz; events have an ``event_id`` column. Data has one column. Windows and template offsets are in
seconds.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import linalg, optimize, sparse
from scipy.interpolate import BSpline
from scipy.sparse.csgraph import connected_components

logger = logging.getLogger(__name__)

__all__ = [
    "TemplateStatistics",
    "TemplateSolution",
    "template_statistics",
    "solve_templates",
    "fit_event_scales",
    "bspline_basis",
    "raised_cosine_basis",
    "break_basis",
]


# --------------------------------------------------------------------------------------------
# Recording helpers
# --------------------------------------------------------------------------------------------


def _id_names(data: pd.DataFrame | pd.Series) -> list:
    return list(data.index.names[:-1])


def _key(k) -> tuple:
    return k if isinstance(k, tuple) else (k,)


def _recording_rows(index: pd.MultiIndex, n_id: int):
    """(key, rows) per recording, in index order; rows is a slice when the recording's rows are
    contiguous (the layout behapy loads), else an integer array (from a groupby)."""
    n = len(index)
    if n == 0:
        return []
    codes = [np.asarray(index.codes[i]) for i in range(n_id)]
    change = np.zeros(n, dtype=bool)
    change[0] = True
    for c in codes:
        change[1:] |= c[1:] != c[:-1]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], n]
    keys = [tuple(index.levels[i][codes[i][s]] for i in range(n_id)) for s in starts]
    if len(set(keys)) == len(keys):
        return [(k, slice(int(s), int(e))) for k, s, e in zip(keys, starts, ends)]
    # Recordings interleaved: fall back to positions from a groupby (memory O(samples)).
    groups = pd.Series(np.arange(n)).groupby([pd.Index(c) for c in codes], sort=True).indices
    out = []
    for cs, pos in groups.items():
        cs = cs if isinstance(cs, tuple) else (cs,)
        out.append((tuple(index.levels[i][cs[i]] for i in range(n_id)), np.asarray(pos)))
    return out


def _iter_recordings(data, events, valid=None, event_scales=None):
    """Yield (key, data frame, events frame or None, valid or None, scales or None) per recording.

    Recordings are those in ``data``; events of recordings without data are counted and dropped.
    """
    id_names = _id_names(data)
    if list(events.index.names[:-1]) != id_names:
        raise ValueError(
            f"Mismatched group index columns between data {id_names} and events "
            f"{list(events.index.names[:-1])}"
        )
    if event_scales is not None and not event_scales.index.equals(events.index):
        raise ValueError("event_scales must have the same index as events")
    if not id_names:
        yield (), data, events, valid, event_scales
        return
    if valid is not None:
        if len(valid) != len(data) or not valid.index.equals(data.index):
            raise ValueError("valid must have the same index as data")
        valid_np = np.asarray(valid, dtype=bool)
    ev_groups = {_key(k): g for k, g in events.groupby(level=id_names, sort=False)}
    sc_groups = None
    if event_scales is not None:
        sc_groups = {_key(k): g for k, g in event_scales.groupby(level=id_names, sort=False)}
    data_keys = set()
    for k, rows in _recording_rows(data.index, len(id_names)):
        data_keys.add(k)
        yield (
            k,
            data.iloc[rows],
            ev_groups.get(k),
            None if valid is None else valid_np[rows],
            None if sc_groups is None or k not in sc_groups else sc_groups[k],
        )
    missing = set(ev_groups) - data_keys
    if missing:
        logger.warning(f"{len(missing)} recordings have events but no data; their events are skipped")


def _with_progress(items, total: int, progress):
    """``items``, with ``progress(done, total, key)`` called once each is handled.

    ``key`` is the first element of an item, the key of a recording. The
    call comes when the loop asks for the next item, so after the body
    of the loop for that item, also when the body ends with ``continue``.
    """
    if progress is None:
        yield from items
        return
    for done, item in enumerate(items, start=1):
        yield item
        progress(done, total, item[0])


def _grid(time: pd.Index, fs: float) -> np.ndarray:
    """Sample number of each data row on the recording's regular grid (first row = 0)."""
    t_ns = np.asarray(time.asi8 if hasattr(time, "asi8") else pd.to_timedelta(time).asi8, dtype=np.int64)
    g = np.rint((t_ns - t_ns[0]) * (fs / 1e9)).astype(np.int64)
    if g.size > 1 and np.any(np.diff(g) <= 0):
        raise ValueError("Data times are not increasing on the sampling grid (sort the data, check fs)")
    return g


def _match_events(time: pd.Index, grid: np.ndarray, onsets, fs: float) -> np.ndarray:
    """Grid sample of each event's nearest data row within half a sample; -1 if none."""
    if len(onsets) == 0:
        return np.zeros(0, dtype=np.int64)
    tolerance = pd.to_timedelta(0.5 / fs, unit="s")
    pos = pd.Index(time).get_indexer(pd.Index(onsets), method="nearest", tolerance=tolerance)
    return np.where(pos >= 0, grid[np.clip(pos, 0, None)], -1)


def _recording_signal(d: pd.DataFrame | pd.Series, valid, fs: float):
    """Data of one recording on its grid: (time index, grid, y on grid, valid mask on grid)."""
    if isinstance(d, pd.DataFrame):
        if d.shape[1] != 1:
            raise ValueError(f"Data must have one column, got {d.shape[1]}")
        y = d.iloc[:, 0].to_numpy(dtype=float)
    else:
        y = d.to_numpy(dtype=float)
    time = d.index.get_level_values(-1)
    g = _grid(time, fs)
    n_grid = int(g[-1]) + 1 if g.size else 0
    yg = np.full(n_grid, np.nan)
    yg[g] = y
    ok = np.isfinite(yg)
    if valid is not None:
        v = np.zeros(n_grid, dtype=bool)
        v[g] = np.asarray(valid, dtype=bool)
        ok &= v
    return time, g, np.where(ok, yg, 0.0), ok


# --------------------------------------------------------------------------------------------
# Smooth bases
# --------------------------------------------------------------------------------------------


def bspline_basis(offsets: np.ndarray, n_basis: int, degree: int = 3) -> np.ndarray:
    """Clamped B-spline basis with uniform knots over the window, evaluated at ``offsets``.

    Returns an (n_offsets, n_basis) array; rows sum to 1, so a constant template is representable.
    """
    x = np.asarray(offsets, dtype=float)
    lo, hi = x.min(), x.max()
    n_inner = n_basis - degree + 1
    if n_inner < 2:
        raise ValueError(f"n_basis must be at least degree + 1 = {degree + 1}")
    knots = np.r_[[lo] * degree, np.linspace(lo, hi, n_inner), [hi] * degree]
    return BSpline.design_matrix(x, knots, degree).toarray()


def raised_cosine_basis(offsets: np.ndarray, n_basis: int) -> np.ndarray:
    """Raised cosines with uniformly spaced centres, each spanning two spacings; rows sum to 1."""
    x = np.asarray(offsets, dtype=float)
    lo, hi = x.min(), x.max()
    centres = np.linspace(lo, hi, n_basis)
    width = centres[1] - centres[0]
    # cos^2 bump of half-width `width`: adjacent bumps sum to 1 between centres.
    u = (x[:, None] - centres[None, :]) / width
    return np.where(np.abs(u) < 1, np.cos(0.5 * np.pi * u) ** 2, 0.0)


def _segment_count(length: float, first: float, growth: float, widest: float, after_break: bool) -> float:
    """Number of knot intervals (not rounded) that the spacing rule of ``break_basis`` puts
    into a segment of ``length``."""
    if not after_break:
        return length / widest
    reach = (widest - first) / growth  # time since the break at which the spacing stops growing
    if length <= reach:
        return np.log1p(growth * length / first) / growth
    return np.log(widest / first) / growth + (length - reach) / widest


def _segment_knots(
    length: float, k: int, first: float, growth: float, widest: float, after_break: bool
) -> np.ndarray:
    """The ``k - 1`` interior knots of a segment with ``k`` intervals, as times since its start."""
    if k <= 1:
        return np.zeros(0)
    if not after_break:
        return np.linspace(0.0, length, k + 1)[1:-1]
    total = _segment_count(length, first, growth, widest, True)
    reach = (widest - first) / growth
    at_reach = np.log(widest / first) / growth
    c = total * np.arange(1, k) / k  # equal steps of the cumulative count
    grow = first * np.expm1(growth * np.minimum(c, at_reach)) / growth
    return np.where(c <= at_reach, grow, reach + (c - at_reach) * widest)


def _break_knots(
    lo: float,
    hi: float,
    n_basis: int,
    breaks: Sequence[float] = (0.0,),
    first: float = 1.0,
    ratio: float = 1.5,
    degree: int = 3,
    multiplicity: int = 3,
) -> np.ndarray:
    """Knot vector of ``break_basis`` for a window from ``lo`` to ``hi``, with ``degree + 1``
    knots at each end. The arguments are those of ``break_basis``, in one unit."""
    if not first > 0:
        raise ValueError(f"first must be above 0, got {first}")
    if not ratio > 1:
        raise ValueError(f"ratio must be above 1, got {ratio}")
    if not 1 <= multiplicity <= degree + 1:
        raise ValueError(f"multiplicity must be from 1 to degree + 1 = {degree + 1}, got {multiplicity}")
    if not lo < hi:
        raise ValueError("The window needs at least two distinct offsets")
    breaks = sorted({float(b) for b in breaks if lo < b < hi})
    edges = [lo] + breaks + [hi]
    lengths = np.diff(edges)
    after = [i > 0 for i in range(len(lengths))]
    k_total = n_basis - degree - (multiplicity - 1) * len(breaks)
    if k_total < len(lengths):
        least = degree + 1 + multiplicity * len(breaks)
        raise ValueError(
            f"{n_basis} functions are too few for {len(breaks)} breaks of multiplicity "
            f"{multiplicity} inside the window; at least {least} are needed"
        )
    growth = ratio - 1.0
    span = float(hi - lo)

    def counts(growth, widest):
        return np.array([_segment_count(L, first, growth, widest, a) for L, a in zip(lengths, after)])

    def bisect(low, high, too_many):
        a, b = np.log(low), np.log(high)
        for _ in range(80):
            m = 0.5 * (a + b)
            a, b = (m, b) if too_many(np.exp(m)) else (a, m)
        return float(np.exp(0.5 * (a + b)))

    if counts(growth, span).sum() <= k_total:
        widest = bisect(first, span, lambda w: counts(growth, w).sum() > k_total)
    else:
        # Too few functions for the rule: the spacing grows faster, so that the knots at the
        # breaks stay dense and the resolution is lost far from them.
        widest = span
        growth = bisect(growth, 1e4, lambda g: counts(g, span).sum() > k_total)
    want = counts(growth, widest)
    want *= k_total / want.sum()
    k = np.maximum(1, np.floor(want)).astype(int)
    while k.sum() < k_total:  # largest remainders
        k[np.argmax(want - k)] += 1
    while k.sum() > k_total:
        k[np.argmax(np.where(k > 1, k - want, -np.inf))] -= 1
    interior = []
    for i, (L, a_) in enumerate(zip(lengths, after)):
        interior += list(edges[i] + _segment_knots(L, int(k[i]), first, growth, widest, a_))
        if i < len(breaks):
            interior += [breaks[i]] * multiplicity
    return np.r_[[lo] * (degree + 1), interior, [hi] * (degree + 1)]


def break_basis(
    offsets: np.ndarray,
    n_basis: int,
    breaks: Sequence[float] = (0.0,),
    *,
    first: float = 1.0,
    ratio: float = 1.5,
    degree: int = 3,
    multiplicity: int = 3,
) -> np.ndarray:
    """B-splines with knots dense just after each break, evaluated at ``offsets``.

    For an event whose response is sharp at its onset or offset and slow in between, on a
    window of many samples: a long event, such as a cue of a minute or two, with a burst when
    it starts, a sustained level while it lasts and a change when it ends. ``bspline_basis``
    spaces its knots evenly, which suits a response that is smooth over the whole window; over
    a long window its knots are far apart, so a sharp burst is smoothed away and part of it is
    moved before the onset. Here the knots are packed just after each break (the onset, and
    the offset of an event of fixed duration) and spread out with the time since the break,
    and the knot at each break is repeated ``multiplicity`` times, so that the template can
    turn sharply there.

    After a break the knot spacing is ``first`` samples and grows by ``ratio - 1`` times the
    time since the break (so by about the factor ``ratio`` from one interval to the next), up
    to a widest spacing that is then kept; before the first break the spacing is the widest
    one. The widest spacing is the one that gives ``n_basis`` functions. When the functions
    are too few for that even with a widest spacing of the whole window, the spacing grows
    faster than ``ratio`` instead: the knots at the breaks stay dense and the resolution is
    lost far from them. Each segment between breaks gets a whole number of intervals, and its
    knots are placed at equal steps of the count of intervals that the rule gives.

    On simulated two-minute events at 15.9 Hz, with a burst that peaks 0.3 s after the onset,
    a sustained level and a fall at the offset, 24 to 32 functions with breaks at the onset
    and the offset recovered the burst (16 functions recovered three quarters of it), and more
    functions only added variance. A window of a few tens of samples needs no basis: one free
    value per offset (None in a ``basis`` dict) fits it.

    Limits: the break at the offset needs the duration of the event, so events whose duration
    varies from one to the next are not covered (their offset is not at a fixed place in the
    window). A break at the first offset of the window is ignored, so a window that starts at
    the onset has no dense knots there. The defaults of ``first`` and ``ratio`` were chosen on
    simulated data with a burst that peaks 0.3 s after the onset, at 15.9 Hz.

    Args:
        offsets: The sample offsets of the window, as for ``bspline_basis``. The window runs
            from the smallest to the largest.
        n_basis: The number of basis functions.
        breaks: The breaks in samples relative to the onset, not necessarily whole numbers:
            ``(0.0,)`` for the onset, ``(0.0, duration * fs)`` for an event of a fixed
            ``duration`` in seconds. A break that is not strictly between the smallest and the
            largest offset is ignored, and a break given more than once counts once.
        first: The knot spacing at a break, in samples; about one sample or more, since with
            a smaller spacing the narrowest functions fall between samples and the basis can
            lose rank.
        ratio: The growth of the knot spacing from one interval to the next after a break, at
            least; above 1.
        degree: The degree of the splines.
        multiplicity: How often the knot at a break is repeated, from 1 to ``degree + 1``. With
            ``degree`` (the default, with cubic splines) the slope and the curvature of the
            template can jump at a break and its value stays continuous; with ``degree + 1``
            the value can jump as well, at a higher condition number of the basis; 1 is an
            ordinary knot.

    Returns:
        An array of shape (len(offsets), n_basis) whose rows sum to 1.

    Raises:
        ValueError: If ``n_basis`` is too small for the breaks and their multiplicity (at
            least ``degree + 1 + multiplicity * m`` are needed, with ``m`` the number of
            breaks inside the window; the message gives the number), or an argument is out of
            its range.
    """
    x = np.asarray(offsets, dtype=float)
    knots = _break_knots(x.min(), x.max(), n_basis, breaks, first, ratio, degree, multiplicity)
    B = BSpline.design_matrix(x, knots, degree).toarray()
    if B.shape[1] != n_basis:
        raise AssertionError(f"{B.shape[1]} functions for {n_basis} asked")
    return B


# --------------------------------------------------------------------------------------------
# Level 1: sufficient statistics
# --------------------------------------------------------------------------------------------


@dataclass
class TemplateStatistics:
    """Per-recording normal-equation statistics of the level-1 FIR model.

    Columns of ``A`` and ``b`` are the regressors of the event types (type-major) followed by one
    constant column (last). With one window and one basis (or none) for every type, each type has
    ``n_coef`` columns: the number of offsets, or of basis functions if a basis has been applied.
    With a window per event type (``in_window``), a type has one column per offset of its own
    window, in the order of the offsets, or one per function of its own basis; ``col_type``
    gives the type of every column. Statistics are over all valid samples of each recording; the
    constant column is 1 on every valid sample, so ``A[:, -1, -1]`` is the number of valid
    samples.

    Attributes:
        keys: recording ids (tuples, one per recording), ``id_names`` their level names.
        event_types: event types (column blocks), sorted.
        offsets: window offsets in samples (int); with a window per event type, the offsets
            from the earliest start to the latest end of the windows.
        fs: sampling rate.
        basis: (n_offsets, n_coef) basis applied to every type; or a list with one basis per
            event type, in the order of ``event_types``, each with a row per offset of that
            type's window (the identity for a type given None in a dict of bases); or None
            (FIR, identity).
        A: (R, q, q); b: (R, q); yy: (R,) sum of y^2 over valid samples.
        yy_in_window, n_in_window: (R,) over valid samples inside any event window (the rows
            the fit without an intercept uses, as the dense code).
        counts: (R, n_types, n_offsets) valid samples where each FIR column is non-zero
            (the count that ``min_events`` is compared with); kept at FIR resolution after a
            basis is applied; 0 at the offsets outside a type's window.
        n_events: (R, n_types) events placed; n_unmatched: (R,) events with no data sample within
            half a sample (skipped); n_unknown_type: (R,) events whose type is not in
            ``event_types`` (skipped).
        in_window: None when every type uses every offset (one window); otherwise an
            (n_types, n_offsets) boolean array, True at the offsets of each type's window.
    """

    keys: list
    id_names: list
    event_types: list
    offsets: np.ndarray
    fs: float
    basis: Optional[np.ndarray]
    A: np.ndarray
    b: np.ndarray
    yy: np.ndarray
    yy_in_window: np.ndarray
    n_in_window: np.ndarray
    counts: np.ndarray
    n_events: np.ndarray
    n_unmatched: np.ndarray
    n_unknown_type: np.ndarray
    in_window: Optional[np.ndarray] = None

    @property
    def n_types(self) -> int:
        return len(self.event_types)

    @property
    def n_coef(self) -> int:
        """Columns per event type: offsets, or basis functions. Where the types differ in
        their number of columns (a window or a basis per event type), the largest number of
        a type; ``col_type`` gives the columns of each type."""
        if self.basis is None:
            if self.in_window is None:
                return len(self.offsets)
            return int(self.in_window.sum(axis=1).max()) if self.n_types else 0
        if isinstance(self.basis, list):
            return max((B.shape[1] for B in self.basis), default=0)
        return self.basis.shape[1]

    @property
    def columns(self) -> np.ndarray:
        """(n FIR columns,) position of every FIR column in the (n_types, n_offsets) grid of
        ``counts``, flattened: all of them with one window, those of each type's window
        otherwise."""
        E, L = self.n_types, len(self.offsets)
        if self.in_window is None:
            return np.arange(E * L)
        return np.flatnonzero(self.in_window.ravel())

    @property
    def col_type(self) -> np.ndarray:
        """(n coefficient columns,) index into ``event_types`` of every column but the
        constant."""
        if self.basis is None and self.in_window is not None:
            return self.columns // len(self.offsets)
        if isinstance(self.basis, list):
            return np.repeat(np.arange(self.n_types), [B.shape[1] for B in self.basis])
        return np.repeat(np.arange(self.n_types), self.n_coef)

    def type_offsets(self, e: int) -> np.ndarray:
        """Offsets in samples of the window of event type number ``e``."""
        if self.in_window is None:
            return self.offsets
        return self.offsets[self.in_window[e]]

    def type_bases(self) -> Optional[list]:
        """The basis of every event type, or None without a basis."""
        if self.basis is None:
            return None
        if isinstance(self.basis, list):
            return list(self.basis)
        return [self.basis] * self.n_types

    @property
    def n_valid(self) -> np.ndarray:
        return self.A[:, -1, -1]

    def recording_index(self) -> pd.MultiIndex | pd.Index:
        if not self.id_names:
            return pd.Index([()], tupleize_cols=False)
        return pd.MultiIndex.from_tuples(self.keys, names=self.id_names)

    def transform(self) -> np.ndarray:
        """(n FIR columns + 1, q) map from coefficients to FIR columns plus constant."""
        bases = self.type_bases()
        if bases is None:
            bases = [np.eye(len(self.type_offsets(e))) for e in range(self.n_types)]
        T = linalg.block_diag(*bases, np.ones((1, 1)))
        return T

    def project(self, basis: np.ndarray) -> "TemplateStatistics":
        """Statistics of the model whose FIR coefficients are ``basis @ c`` for every event type.

        Exact: equal to accumulating with ``basis=`` (``A -> T'AT``, ``b -> T'b``).
        """
        if self.basis is not None:
            raise ValueError("Statistics already have a basis")
        if self.in_window is not None:
            raise ValueError(
                "Statistics with a window per event type take their bases at accumulation "
                "(template_statistics(..., basis={event type: basis}))"
            )
        basis = np.asarray(basis, dtype=float)
        if basis.shape[0] != len(self.offsets):
            raise ValueError(f"basis has {basis.shape[0]} rows for {len(self.offsets)} offsets")
        T = linalg.block_diag(*([basis] * self.n_types), np.ones((1, 1)))
        A = np.einsum("ij,rjk,kl->ril", T.T, self.A, T, optimize=True)
        b = self.b @ T
        return _replace(self, basis=basis, A=A, b=b)

    def subset(self, recordings: Sequence[int]) -> "TemplateStatistics":
        idx = np.asarray(recordings, dtype=int)
        return _replace(
            self,
            keys=[self.keys[i] for i in idx],
            A=self.A[idx], b=self.b[idx], yy=self.yy[idx], yy_in_window=self.yy_in_window[idx],
            n_in_window=self.n_in_window[idx], counts=self.counts[idx], n_events=self.n_events[idx],
            n_unmatched=self.n_unmatched[idx], n_unknown_type=self.n_unknown_type[idx],
        )

    @property
    def nbytes(self) -> int:
        return int(self.A.nbytes + self.b.nbytes + self.counts.nbytes)


def _replace(s: TemplateStatistics, **kw) -> TemplateStatistics:
    d = {f: getattr(s, f) for f in s.__dataclass_fields__}
    d.update(kw)
    return TemplateStatistics(**d)


def _window_grid(window, event_types: list, fs: float) -> tuple:
    """The offsets of the statistics and the offsets of each event type's window.

    Args:
        window: ``(start, end)`` in seconds for every type, or a mapping of one such pair per
            event type.
        event_types: the event types of the statistics.
        fs: sampling rate.

    Returns:
        ``(offsets, in_window)``: the offsets in samples, ``arange(round(start * fs),
        round(end * fs))`` of the one window, or from the earliest start to the latest end of
        the windows of the types; and None when every type has the same window, otherwise an
        (n_types, n_offsets) boolean array, True at the offsets of each type's window.

    Raises:
        ValueError: if a type has no window in the mapping, or a window of the mapping has no
            offset.
    """
    if not isinstance(window, Mapping):
        return np.arange(*np.round(np.array(window) * fs).astype(int)), None
    missing = [e for e in event_types if e not in window]
    if missing:
        raise ValueError(f"No window for the event types {missing}")
    if not event_types:
        return np.zeros(0, dtype=int), None
    bounds = np.array(
        [np.round(np.asarray(window[e], dtype=float) * fs).astype(int) for e in event_types]
    ).reshape(-1, 2)
    empty = [e for e, (lo, hi) in zip(event_types, bounds) if hi <= lo]
    if empty:
        raise ValueError(
            f"The windows of the event types {empty} hold no sample offset at {fs:g} Hz"
        )
    if (bounds == bounds[0]).all():
        return np.arange(*bounds[0]), None
    offsets = np.arange(bounds[:, 0].min(), bounds[:, 1].max())
    in_window = (offsets[None, :] >= bounds[:, :1]) & (offsets[None, :] < bounds[:, 1:])
    return offsets, in_window


def _bases(basis, event_types: list, offsets: np.ndarray, in_window) -> tuple:
    """``basis`` as stored in the statistics, and the matrix that maps FIR columns to it.

    Returns ``(basis, Tb)``: ``basis`` as one array or a list of one array per event type,
    and ``Tb`` the sparse (n FIR columns, n coefficient columns) block-diagonal map; or
    ``(None, None)`` without a basis. In a dict, None or a missing type stands for the
    identity (one free value per offset of the type's window); a dict that gives no type an
    array is no basis.
    """
    if basis is None:
        return None, None
    E = len(event_types)
    if isinstance(basis, Mapping):
        if all(basis.get(e) is None for e in event_types):
            return None, None
        blocks = []
        for i, e in enumerate(event_types):
            n = int(in_window[i].sum()) if in_window is not None else offsets.size
            if basis.get(e) is None:
                blocks.append(np.eye(n))
                continue
            B = np.asarray(basis[e], dtype=float)
            if B.ndim != 2 or B.shape[0] != n:
                raise ValueError(f"basis of {e!r} has shape {B.shape} for {n} offsets")
            blocks.append(B)
        stored = blocks
    else:
        if in_window is not None:
            raise ValueError(
                "With a window per event type, give the basis as a dict with one array per "
                "event type, each with a row per offset of that type's window"
            )
        stored = np.asarray(basis, dtype=float)
        if stored.shape[0] != offsets.size:
            raise ValueError(f"basis has {stored.shape[0]} rows for {offsets.size} offsets")
        blocks = [stored] * E
    Tb = sparse.block_diag([sparse.csr_matrix(B) for B in blocks], format="csr") if E else None
    return stored, Tb


def template_statistics(
    data: pd.DataFrame | pd.Series,
    events: pd.DataFrame,
    window,
    event_scales: Optional[pd.Series] = None,
    valid: Optional[pd.Series] = None,
    event_types: Optional[Iterable] = None,
    basis=None,
    chunk_size: Optional[int] = 1 << 16,
    progress=None,
) -> TemplateStatistics:
    """Accumulate the level-1 normal-equation statistics of every recording.

    Args:
        data: one column, indexed by recording levels + time, with ``attrs["fs"]``. NaN samples
            are excluded.
        events: indexed by recording levels + onset, with ``event_id``.
        window: (start, end) of the FIR window in seconds; offsets are
            ``arange(round(start * fs), round(end * fs))`` samples, as in the dense code. Or a
            dict with one such pair per event type: each type's template then has the offsets
            of its own window, and the statistics hold only those columns (``in_window``).
            Every event type of the statistics needs a window. A dict whose windows are all
            the same gives the statistics of that one window.
        event_scales: optional weight per event (same index as ``events``); an event's
            regressors are multiplied by its weight. Events of the same type on the same sample
            add up.
        valid: optional boolean Series aligned with ``data``; False samples are excluded
            (rejected samples).
        event_types: event types to model (default: all in ``events``, sorted). Events of other
            types are skipped and counted.
        basis: optional (n_offsets, n_coef) basis applied per chunk (same result as
            ``.project(basis)`` on FIR statistics, with q^2 instead of p^2 memory); or a dict
            with one basis per event type, each with a row per offset of that type's window
            (needed with a window per event type), where None or a missing type is the identity
            (one free value per offset) and a dict that gives no type an array is no basis.
        chunk_size: samples per accumulation chunk (None: whole recording at once). Memory per
            chunk is O(events in chunk x offsets) for the sparse design plus ``chunk_size`` floats.
        progress: optional ``progress(done, total, key)``, called after each recording with
            the number of recordings done, their number and the key of the recording.

    Returns:
        TemplateStatistics.
    """
    if isinstance(data, pd.Series):
        data = data.to_frame()
    fs = float(data.attrs["fs"])
    if event_types is None:
        event_types = sorted(pd.unique(events["event_id"].dropna()))
    event_types = list(event_types)
    E = len(event_types)
    offsets, in_window = _window_grid(window, event_types, fs)
    L = offsets.size
    code_of = {e: i for i, e in enumerate(event_types)}
    if in_window is None:
        # every type has every offset: FIR column = type * L + offset
        colmap = None
        P = E * L
    else:
        # only the offsets of each type's window: FIR column number of each (type, offset)
        flat = in_window.ravel()
        P = int(flat.sum())
        colmap = np.full(E * L, -1, dtype=np.int64)
        colmap[flat] = np.arange(P)
    basis, Tb = _bases(basis, event_types, offsets, in_window)
    n_coef_cols = P if basis is None else (Tb.shape[1] if Tb is not None else 0)
    q = n_coef_cols + 1
    lo_off, hi_off = (int(offsets[0]), int(offsets[-1])) if L else (0, -1)
    if event_scales is not None:
        w_all = np.asarray(event_scales, dtype=float)
        if not np.isfinite(w_all).all():
            raise ValueError("event_scales must be finite")

    keys, yys, yyis, nis, cnts, nevs, nun, nunk = ([] for _ in range(8))
    # Statistics go straight into arrays allocated once (R x q x q), not stacked from a list.
    n_id = len(_id_names(data))
    R = len(_recording_rows(data.index, n_id)) if n_id else 1
    As = np.zeros((R, q, q))
    bs = np.zeros((R, q))
    recordings = _with_progress(_iter_recordings(data, events, valid, event_scales), R, progress)
    for r_i, (key, d, ev, va, sc) in enumerate(recordings):
        time, g, y, ok = _recording_signal(d, va, fs)
        n_grid = y.size
        if ev is None or len(ev) == 0:
            s = np.zeros(0, dtype=np.int64)
            codes = np.zeros(0, dtype=np.int64)
            w = np.zeros(0)
            n_unknown = n_unmatched = 0
        else:
            codes_all = ev["event_id"].map(code_of)
            known = codes_all.notna().to_numpy()
            n_unknown = int((~known).sum())
            s_all = _match_events(time, g, ev.index.get_level_values(-1), fs)
            w_ev = np.ones(len(ev)) if sc is None else np.asarray(sc, dtype=float)
            keep = known & (s_all >= 0)
            n_unmatched = int((known & (s_all < 0)).sum())
            s = s_all[keep]
            codes = codes_all.to_numpy()[keep].astype(np.int64)
            w = w_ev[keep]
        nun.append(n_unmatched)
        order = np.argsort(s, kind="stable")
        s, codes, w = s[order], codes[order], w[order]
        nev = np.bincount(codes, minlength=E)

        Aff = np.zeros((q - 1, q - 1))
        afc = np.zeros(q - 1)
        bf = np.zeros(q - 1)
        cnt = np.zeros(P, dtype=np.int64)
        n_ok = 0
        sy = 0.0
        yy = 0.0
        yy_in = 0.0
        n_in = 0
        step = n_grid if not chunk_size else int(chunk_size)
        col_base = np.arange(L)
        for c0 in range(0, max(n_grid, 1), max(step, 1)):
            c1 = min(c0 + step, n_grid)
            m = c1 - c0
            if m <= 0:
                break
            okc = ok[c0:c1]
            yc = y[c0:c1]
            n_ok += int(okc.sum())
            sy += float(yc.sum())
            yy += float(yc @ yc)
            i0, i1 = np.searchsorted(s, [c0 - hi_off, c1 - lo_off], side="left")
            if i1 <= i0:
                continue
            rows = (s[i0:i1, None] + offsets[None, :] - c0).ravel()
            cols = (codes[i0:i1, None] * L + col_base[None, :]).ravel()
            vals = np.repeat(w[i0:i1], L)
            inside = (rows >= 0) & (rows < m)
            if colmap is not None:
                # leave out the offsets outside each event's own window
                cols = colmap[cols]
                inside &= cols >= 0
            rows, cols, vals = rows[inside], cols[inside], vals[inside]
            inside_ok = okc[rows]
            in_win = np.zeros(m, dtype=bool)
            in_win[rows[inside_ok]] = True
            n_in += int(in_win.sum())
            yy_in += float(yc[in_win] @ yc[in_win])
            X = sparse.csr_matrix(
                (vals[inside_ok], (rows[inside_ok], cols[inside_ok])), shape=(m, P)
            )
            X.sum_duplicates()
            X.eliminate_zeros()
            cnt += np.bincount(X.indices, minlength=P)
            if Tb is not None:
                X = (X @ Tb).tocsr()
            Aff += (X.T @ X).toarray()
            bf += X.T @ yc
            afc += np.asarray(X.sum(axis=0)).ravel()
        A = As[r_i]
        A[:-1, :-1] = Aff
        A[:-1, -1] = afc
        A[-1, :-1] = afc
        A[-1, -1] = n_ok
        bs[r_i, :-1] = bf
        bs[r_i, -1] = sy
        keys.append(key)
        yys.append(yy)
        yyis.append(yy_in)
        nis.append(n_in)
        if colmap is not None:
            # counts on the (type, offset) grid, 0 outside each type's window
            full = np.zeros(E * L, dtype=np.int64)
            full[flat] = cnt
            cnt = full
        cnts.append(cnt.reshape(E, L))
        nevs.append(nev)
        nunk.append(n_unknown)
    if sum(nun):
        logger.warning(f"{sum(nun)} events have no data sample within half a sample and were skipped")
    return TemplateStatistics(
        keys=keys,
        id_names=_id_names(data),
        event_types=event_types,
        offsets=offsets,
        fs=fs,
        basis=basis,
        A=As[: len(keys)],
        b=bs[: len(keys)],
        yy=np.array(yys, dtype=float),
        yy_in_window=np.array(yyis, dtype=float),
        n_in_window=np.array(nis, dtype=np.int64),
        counts=np.array(cnts, dtype=np.int64).reshape(len(keys), E, L),
        n_events=np.array(nevs, dtype=np.int64).reshape(len(keys), E),
        n_unmatched=np.array(nun, dtype=np.int64),
        n_unknown_type=np.array(nunk, dtype=np.int64),
        in_window=in_window,
    )


# --------------------------------------------------------------------------------------------
# Level 1: solve
# --------------------------------------------------------------------------------------------


@dataclass
class TemplateSolution:
    """Templates solved from TemplateStatistics.

    Attributes:
        templates: Series indexed by (group levels..., event, offset [s]), named ``beta``.
        intercepts: per-recording intercept (NaN without intercept), indexed by recording.
        coef: per group, Series of the solved coefficients (FIR or basis), indexed by
            (event, coef).
        groups: group key per recording (same order as the statistics' recordings).
        rss: per group, residual sum of squares over the samples the fit used.
        n_obs: per group, samples the fit used.
    """

    templates: pd.Series
    intercepts: pd.Series
    coef: dict
    groups: list
    rss: dict = field(default_factory=dict)
    n_obs: dict = field(default_factory=dict)


def _psd_solve(A: np.ndarray, b: np.ndarray, rcond: Optional[float]) -> np.ndarray:
    """Minimum-norm solution of the normal equations A x = b (A symmetric PSD)."""
    if A.shape[0] == 0:
        return np.zeros(0)
    try:
        c, low = linalg.cho_factor(A, lower=True, check_finite=False)
        x = linalg.cho_solve((c, low), b, check_finite=False)
        # Accept Cholesky when well conditioned (reciprocal condition from the factor diagonal).
        dg = np.abs(np.diag(c))
        if dg.min() > 0 and (dg.min() / dg.max()) ** 2 > (rcond or A.shape[0] * np.finfo(float).eps) * 1e3:
            return x
    except linalg.LinAlgError:
        pass
    w, V = linalg.eigh(A, check_finite=False)
    tol = (rcond if rcond is not None else A.shape[0] * np.finfo(float).eps) * max(w.max(), 0)
    keep = w > tol
    return V[:, keep] @ ((V[:, keep].T @ b) / w[keep])


def _group_labels(stats: TemplateStatistics, by) -> tuple[list, list]:
    """Group key per recording and the level names of the key."""
    if by is None:
        return [()] * len(stats.keys), []
    if isinstance(by, str) and by == "recording":
        by = list(stats.id_names)
    by = [by] if isinstance(by, str) else list(by)
    missing = set(by) - set(stats.id_names)
    if missing:
        raise ValueError(f"Levels {missing} are not recording index levels {stats.id_names}")
    pos = [stats.id_names.index(n) for n in by]
    return [tuple(k[i] for i in pos) for k in stats.keys], by


def solve_templates(
    stats: TemplateStatistics,
    by=None,
    min_events: int = 10,
    intercept: bool = True,
    rcond: Optional[float] = None,
) -> TemplateSolution:
    """Solve level-1 templates from per-recording statistics.

    Args:
        stats: from ``template_statistics`` (optionally ``.project``-ed onto a basis).
        by: None pools all recordings; "recording" fits each recording; a level name or tuple
            of level names pools within each group.
        min_events: an FIR column is fitted only if more than ``min_events`` valid samples of the
            group have it non-zero (the rule of the dense code, per column). With a basis the rule
            is applied per event type: a type is fitted if any of its offsets passes.
        intercept: one unpenalised intercept per recording, over all its valid samples (profiled
            out exactly). Without it the fit uses only samples inside event windows, as the
            dense code.
        rcond: relative eigenvalue cut-off for rank-deficient normal equations (default q*eps).

    Returns:
        TemplateSolution.
    """
    groups, by_names = _group_labels(stats, by)
    E, L = stats.n_types, len(stats.offsets)
    col_type = stats.col_type
    nf = col_type.size
    # the number of every column within its type, and the offset of every FIR column
    within = np.arange(nf) - np.searchsorted(col_type, col_type, side="left")
    fir_offset = stats.columns % L if L else np.zeros(0, dtype=int)
    off_s = stats.offsets / stats.fs
    B = stats.basis
    bases = stats.type_bases()
    tpl_parts, coef = {}, {}
    rss, n_obs = {}, {}
    intercepts = np.full(len(stats.keys), np.nan)
    gkeys = list(dict.fromkeys(groups))
    for gk in gkeys:
        members = [i for i, g in enumerate(groups) if g == gk]
        Ag = np.zeros((nf, nf))
        bg = np.zeros(nf)
        yy = 0.0
        nn = 0
        for i in members:
            A, b = stats.A[i], stats.b[i]
            if intercept:
                n = A[-1, -1]
                if n > 0:
                    a = A[:-1, -1]
                    Ag += A[:-1, :-1] - np.outer(a, a) / n
                    bg += b[:-1] - a * b[-1] / n
                    yy += stats.yy[i] - b[-1] ** 2 / n
                nn += int(n)
            else:
                Ag += A[:-1, :-1]
                bg += b[:-1]
                yy += stats.yy_in_window[i]
                nn += int(stats.n_in_window[i])
        cnt = stats.counts[members].sum(axis=0)  # (E, L), 0 outside a type's window
        if B is None:
            keep_col = (cnt > min_events).ravel()[stats.columns]
        else:
            keep_type = (cnt > min_events).any(axis=1)
            keep_col = keep_type[col_type]
        idx = np.flatnonzero(keep_col)
        x = np.zeros(nf)
        x[idx] = _psd_solve(Ag[np.ix_(idx, idx)], bg[idx], rcond)
        rss[gk] = float(yy - 2 * x[idx] @ bg[idx] + x[idx] @ Ag[np.ix_(idx, idx)] @ x[idx])
        n_obs[gk] = nn
        if intercept:
            for i in members:
                n = stats.A[i, -1, -1]
                if n > 0:
                    intercepts[i] = (stats.b[i, -1] - stats.A[i, -1, :-1] @ x) / n
        coef[gk] = pd.Series(
            x[idx],
            index=pd.MultiIndex.from_arrays(
                [np.array(stats.event_types, dtype=object)[col_type[idx]], within[idx]],
                names=("event", "coef"),
            ),
            name="coef",
        )
        rows = []
        for e in range(E):
            own = np.flatnonzero(col_type == e)
            if B is None:
                cols = own[keep_col[own]]
                if cols.size == 0:
                    continue
                vals = x[cols]
                offs = off_s[fir_offset[cols]]
            else:
                if own.size == 0 or not keep_col[own[0]]:
                    continue
                vals = bases[e] @ x[own]
                offs = stats.type_offsets(e) / stats.fs
            rows.append(
                pd.Series(
                    vals,
                    index=pd.MultiIndex.from_arrays(
                        [[stats.event_types[e]] * len(offs), offs], names=("event", "offset")
                    ),
                )
            )
        if rows:
            tpl_parts[gk] = pd.concat(rows)
    if by_names:
        templates = pd.concat(tpl_parts, names=by_names).sort_index() if tpl_parts else pd.Series(dtype=float)
    else:
        templates = tpl_parts[()].sort_index() if tpl_parts else pd.Series(dtype=float)
    templates.name = "beta"
    ic = pd.Series(intercepts, index=stats.recording_index(), name="intercept")
    return TemplateSolution(templates=templates, intercepts=ic, coef=coef, groups=groups, rss=rss, n_obs=n_obs)


# --------------------------------------------------------------------------------------------
# Level 2: one scale per event, solved by clusters
# --------------------------------------------------------------------------------------------


def _templates_for(templates: pd.Series, key: tuple, id_names: list, fs: float) -> dict:
    """{event type: (sample offsets, values)} of the templates that apply to recording ``key``."""
    tnames = list(templates.index.names)
    lvl = [n for n in tnames if n not in ("event", "offset")]
    if not set(lvl).issubset(id_names):
        raise ValueError(f"Template index levels {tnames} must be recording levels plus event, offset")
    t = templates
    if lvl:
        tid = tuple(key[id_names.index(n)] for n in lvl)
        try:
            t = templates.xs(tid, level=lvl, drop_level=True)
        except KeyError:
            return {}
    out = {}
    for ev, s in t.groupby(level="event", sort=False):
        off = s.index.get_level_values("offset").to_numpy(dtype=float)
        out[ev] = (np.rint(off * fs).astype(np.int64), s.to_numpy(dtype=float))
    return out


# A scale held at zero whose gradient is within this fraction of its largest possible size
# (column norm x norm of the centred data) counts as free in the minimum-norm step of
# ``_non_negative``: well above rounding, well below any real pull towards a negative scale.
_FREE_TOL = 1e-8


def _nnls(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """argmin ||A x - b|| over x >= 0 (Lawson-Hanson; bounded least squares if it does not end)."""
    if A.shape[1] == 0:
        return np.zeros(0)
    try:
        return optimize.nnls(A, b, maxiter=max(100, 30 * A.shape[1]))[0]
    except RuntimeError:
        x = optimize.lsq_linear(A, b, bounds=(0.0, np.inf), method="bvls").x
        return np.clip(x, 0.0, None)


def _non_negative(s, g, col_norm, y_norm, solve_free, intercept_of):
    """Intercept and scales of one cluster, the scales held at zero or above.

    ``s`` is a non-negative least-squares solution of the scales with the intercept profiled out,
    and ``g`` the gradient there (``X_c' (y_c - X_c s)``, centred design and data). The fitted
    values of all solutions are the same; where the solution is not unique (for example two events
    of one type on one sample, whose regressors are equal), the one of minimum norm is wanted, as
    without the constraint. All solutions are zero where the gradient is negative, so the minimum-
    norm least-squares solution on the other columns (``solve_free``, intercept first), if its
    scales are all zero or above, is the minimum-norm solution with the constraint; else ``s``
    is returned with the intercept that goes with it (``intercept_of(s)``).
    """
    free = np.flatnonzero((s > 0) | (g >= -_FREE_TOL * col_norm * y_norm))
    beta_free = solve_free(free)
    if (beta_free[1:] >= 0).all():
        beta = np.zeros(s.size + 1)
        beta[0] = beta_free[0]
        beta[1 + free] = beta_free[1:]
        return beta
    return np.r_[intercept_of(s), s]


def _non_negative_dense(D: np.ndarray, y: np.ndarray, rcond) -> np.ndarray:
    """Least squares of ``y`` on ``D`` (constant first) with the scales zero or above."""
    X = D[:, 1:]
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    s = _nnls(Xc, yc)
    g = Xc.T @ (yc - Xc @ s)
    return _non_negative(
        s, g, np.linalg.norm(Xc, axis=0), np.linalg.norm(yc),
        lambda free: np.linalg.lstsq(D[:, np.r_[0, 1 + free]], y, rcond=rcond)[0],
        lambda s: float(np.mean(y - X @ s)),
    )


def _non_negative_normal(M: np.ndarray, m: np.ndarray, y: np.ndarray, rcond) -> np.ndarray:
    """As ``_non_negative_dense`` from the normal equations ``M = D'D``, ``m = D'y`` (large
    clusters); ``y`` is used only for its centred norm."""
    n = M[0, 0]
    a = M[1:, 0]
    G = M[1:, 1:] - np.outer(a, a) / n
    h = m[1:] - a * m[0] / n
    # Non-negative least squares on a square-root factor of G: ||R s - t||^2 = s'Gs - 2h's + c.
    w, V = linalg.eigh(G, check_finite=False)
    keep = w > G.shape[0] * np.finfo(float).eps * max(w.max(initial=0.0), 0.0)
    if keep.any():
        root = np.sqrt(w[keep])
        s = _nnls(root[:, None] * V[:, keep].T, (V[:, keep].T @ h) / root)
    else:
        s = np.zeros(G.shape[0])
    g = h - G @ s

    def solve_free(free):
        k = np.r_[0, 1 + free]
        return _psd_solve(M[np.ix_(k, k)], m[k], rcond)

    return _non_negative(
        s, g, np.sqrt(np.clip(np.diag(G), 0.0, None)), np.linalg.norm(y - y.mean()),
        solve_free, lambda s: float((m[0] - a @ s) / n),
    )


def fit_event_scales(
    data: pd.DataFrame | pd.Series,
    events: pd.DataFrame,
    templates: pd.Series,
    valid: Optional[pd.Series] = None,
    rcond: Optional[float] = None,
    return_intercepts: bool = False,
    max_dense_elements: int = 1 << 22,
    non_negative: bool = True,
    progress=None,
):
    """Level 2: one scale per event on its type's template, plus one intercept per cluster.

    Each event's regressor is its template placed at the event's sample (template offsets rounded
    to samples), on the samples of the recording grid inside the data. A cluster is a connected
    set of events whose regressors share samples; each cluster's samples get their own intercept.
    Clusters do not share samples or parameters, so each is solved on its own (minimum-norm least
    squares on its valid samples), which equals the pseudo-inverse solution of the whole design.
    With ``non_negative`` the scales are held at zero or above (the intercept is free): a
    cluster's least-squares solution is kept when its scales are all zero or above, and otherwise
    the cluster is solved by non-negative least squares, with the minimum-norm solution where it
    is not unique (whenever the minimum-norm solution on the scales not held at zero has no
    negative scale). Holding one scale at zero changes the other scales of its cluster, so this
    is not the same as setting negative scales to zero afterwards.

    Args:
        data, events: as ``template_statistics``.
        templates: indexed by (template levels..., event, offset [s]); the template levels must be
            recording levels (for example all of them for per-recording templates, or none for one
            pooled set).
        valid: optional boolean Series aligned with ``data`` (rejected samples).
        rcond: cut-off for small singular values per cluster (numpy default if None).
        return_intercepts: also return the per-sample cluster intercept (as the dense code).
        max_dense_elements: clusters whose dense block (samples x (events + 1)) is larger are
            solved from sparse normal equations instead (memory (events + 1)^2 per cluster).
            Same solution up to the conditioning of the normal equations.
        non_negative: hold the scales at zero or above (default). False gives the unconstrained
            least-squares scales, as the dense code.
        progress: as ``template_statistics``.

    Returns:
        DataFrame with the index of ``events`` and columns event_id, scale, cluster,
        cluster_intercept, n_samples (valid samples of the event's regressor) and status ("ok",
        "no_template", "unmatched", "no_valid_samples"). Scales of events that are not "ok" are
        NaN. With ``return_intercepts``, also a Series of the cluster intercept on every valid
        sample inside a cluster, indexed by recording levels + time.
    """
    if isinstance(data, pd.Series):
        data = data.to_frame()
    fs = float(data.attrs["fs"])
    id_names = _id_names(data)
    parts, icpt_parts = [], {}
    n_constrained = 0
    total = len(_recording_rows(data.index, len(id_names))) if id_names else 1
    for key, d, ev, va, _ in _with_progress(_iter_recordings(data, events, valid), total, progress):
        if ev is None or len(ev) == 0:
            continue
        time, g, y, ok = _recording_signal(d, va, fs)
        n_grid = y.size
        tpl = _templates_for(templates, key, id_names, fs)
        n = len(ev)
        out = pd.DataFrame(
            {
                "event_id": ev["event_id"].to_numpy(),
                "scale": np.nan,
                "cluster": -1,
                "cluster_intercept": np.nan,
                "n_samples": 0,
                "status": "ok",
            },
            index=ev.index,
        )
        has_t = ev["event_id"].isin(list(tpl)).to_numpy()
        s = _match_events(time, g, ev.index.get_level_values(-1), fs)
        status = np.where(~has_t, "no_template", np.where(s < 0, "unmatched", "ok")).astype(object)
        use = np.flatnonzero(status == "ok")
        # Regressor entries (event, sample, value) for samples inside the recording grid.
        ev_ids = ev["event_id"].to_numpy()
        e_idx, smp, val = [], [], []
        for i in use:
            off, v = tpl[ev_ids[i]]
            ss = s[i] + off
            inside = (ss >= 0) & (ss < n_grid)
            e_idx.append(np.full(int(inside.sum()), i))
            smp.append(ss[inside])
            val.append(v[inside])
        if use.size:
            e_idx = np.concatenate(e_idx)
            smp = np.concatenate(smp)
            val = np.concatenate(val)
        else:
            e_idx = smp = np.zeros(0, dtype=np.int64)
            val = np.zeros(0)
        # Clusters: connected components of events sharing samples (support, before NaN removal,
        # as the intercept columns of the dense code).
        M = sparse.csr_matrix((np.ones(e_idx.size), (e_idx, smp)), shape=(n, max(n_grid, 1)))
        M.data[:] = 1.0
        ncomp, lab = connected_components(M @ M.T, directed=False)
        # Valid entries only.
        okv = ok[smp]
        e_v, s_v, x_v = e_idx[okv], smp[okv], val[okv]
        n_samples = np.bincount(e_v[x_v != 0], minlength=n)
        status[(status == "ok") & (n_samples == 0)] = "no_valid_samples"
        order = np.lexsort((s_v, lab[e_v]))
        e_v, s_v, x_v = e_v[order], s_v[order], x_v[order]
        cl_v = lab[e_v]
        bounds = np.flatnonzero(np.diff(cl_v)) + 1
        starts = np.r_[0, bounds]
        ends = np.r_[bounds, cl_v.size]
        scale = np.full(n, np.nan)
        cint = np.full(n, np.nan)
        cluster_of = np.full(n, -1)
        ic_time, ic_val = [], []
        n_large = 0
        for a, z in zip(starts, ends):
            if z <= a:
                continue
            ce, cs, cx = e_v[a:z], s_v[a:z], x_v[a:z]
            us, srow = np.unique(cs, return_inverse=True)
            ue, scol = np.unique(ce, return_inverse=True)
            if us.size * (ue.size + 1) <= max_dense_elements:
                D = np.zeros((us.size, ue.size + 1))
                D[:, 0] = 1.0
                np.add.at(D, (srow, scol + 1), cx)
                beta = np.linalg.lstsq(D, y[us], rcond=rcond)[0]
                if non_negative and (beta[1:] < 0).any():
                    beta = _non_negative_dense(D, y[us], rcond)
                    n_constrained += 1
            else:
                # Large cluster (dense event streams): sparse design, minimum-norm solve of its
                # (events + 1)^2 normal equations.
                D = sparse.csr_matrix(
                    (np.r_[np.ones(us.size), cx],
                     (np.r_[np.arange(us.size), srow], np.r_[np.zeros(us.size, dtype=np.int64), scol + 1])),
                    shape=(us.size, ue.size + 1),
                )
                M = (D.T @ D).toarray()
                m = D.T @ y[us]
                beta = _psd_solve(M, m, None)
                if non_negative and (beta[1:] < 0).any():
                    beta = _non_negative_normal(M, m, y[us], None)
                    n_constrained += 1
                n_large += 1
            scale[ue] = beta[1:]
            cint[ue] = beta[0]
            cluster_of[ue] = cl_v[a]
            if return_intercepts:
                ic_time.append(us)
                ic_val.append(np.full(us.size, beta[0]))
        if n_large:
            logger.info(f"{key}: {n_large} large clusters solved from normal equations")
        bad = status != "ok"
        scale[bad] = np.nan
        out["scale"] = scale
        out["cluster_intercept"] = cint
        out["cluster"] = cluster_of
        out["n_samples"] = n_samples
        out["status"] = status
        parts.append(out)
        if return_intercepts and ic_time:
            gs = np.concatenate(ic_time)
            o = np.argsort(gs)
            # Map grid samples back to data rows.
            row = np.searchsorted(g, gs[o])
            icpt_parts[key] = pd.Series(np.concatenate(ic_val)[o], index=pd.Index(time[row], name=time.name))
    res = pd.concat(parts) if parts else pd.DataFrame(columns=["event_id", "scale"])
    if n_constrained:
        ok = res["status"] == "ok"
        logger.info(
            f"{int((ok & (res['scale'] == 0)).sum())} of {int(ok.sum())} event scales are held at "
            f"zero (non_negative), in {n_constrained} clusters"
        )
    if not return_intercepts:
        return res
    if icpt_parts:
        if id_names:
            ic = pd.concat(icpt_parts, names=id_names)
        else:
            ic = icpt_parts[()]
        ic.name = "intercept"
    else:
        ic = pd.Series(dtype=float, name="intercept")
    return res, ic
