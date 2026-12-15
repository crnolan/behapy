"""Partial pooling of level-1 templates: shrinkage along a tree of recordings, with penalties
chosen by cross-validation over time blocks, and event copies for parametric modulation.

Builds on ``behapy.templates.solvers`` (per-recording normal-equation statistics). Only numpy,
scipy and pandas are needed; there is no I/O. ``behapy.templates.build_templates`` with
``pooling="shrink"`` is the function to call; it is built on the ones here.

Level 1 with partial pooling minimises, over the templates of every recording ``beta_r`` and of
every node of a grouping tree (for example recording -> subject -> root),

    sum_r ||y_r - X_r beta_r - c_r||^2 + sum_edges (beta_child - beta_parent)' Lambda (beta_child - beta_parent)

with one unpenalised intercept ``c_r`` per recording (profiled out exactly) and a diagonal
``Lambda`` holding one penalty per event type and tree level. Penalties are in units of events:
every FIR column of an event type has one non-zero entry per event, so the diagonal of ``A_r``
for that type is about the number of events, and ``lambda = 60`` weighs the parent template like
60 events of the recording. ``lambda = 0`` leaves the child free (no pooling at that level) and
``lambda = inf`` ties it to its parent (full pooling).

The tree is solved by eliminating children bottom-up. For a child with quadratic ``(P, q)`` in its
own coefficients, minimising over the child leaves, in the parent's coefficients ``theta``,

    theta' (Lambda (P + Lambda)^-1 P) theta - 2 (Lambda (P + Lambda)^-1 q)' theta + const,

which is added to the parent. The root is solved, then every child is recovered top-down as
``x = (P + Lambda)^-1 (q + Lambda theta)``. Memory is one ``p x p`` matrix per node.

Cross-validation uses statistics accumulated per time block (``block_statistics``): a fold's
training statistics are the total minus its blocks, and its held-out residual sum of squares
follows from ``y'y - 2 theta'b + theta'A theta`` over the held-out blocks, so no residuals are
ever formed. Blocks rather than random samples are held out because the ongoing activity is
strongly autocorrelated.

Parametric modulation: ``event_weights`` copies the events of a type as a new type with one
weight per event. Fitted with those weights as ``event_scales``, the template of the new type is
the change of the response per unit of the weight. No function fits and reads out such a model
in one call yet.

Conventions are those of ``behapy.templates.solvers``: data and events are indexed by recording
levels plus ``time`` / ``onset`` as Timedelta, ``data.attrs["fs"]`` is the sampling rate in Hz,
and windows, block lengths and template offsets are in seconds. Templates and intercepts are in
the units of the data, and penalties are in events.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .solvers import (
    TemplateStatistics,
    _psd_solve,
    _replace,
    _recording_rows,
    _id_names,
    template_statistics,
)

logger = logging.getLogger(__name__)

INF = np.inf


# --------------------------------------------------------------------------------------------
# Statistics per time block
# --------------------------------------------------------------------------------------------


@dataclass
class BlockStatistics:
    """Level-1 statistics per time block of every recording.

    Attributes:
        total: TemplateStatistics over all blocks (the sum), with the metadata of the model.
        A: (K, R, q, q), b: (K, R, q), yy: (K, R): statistics of block k of recording r (the
            constant column is last, as in TemplateStatistics). Blocks that a recording does not
            reach are zero. With ``n_folds`` in ``block_statistics``, K counts folds, not blocks.
        block_s: block length in seconds.
    """

    total: TemplateStatistics
    A: np.ndarray
    b: np.ndarray
    yy: np.ndarray
    block_s: float

    @property
    def n_blocks(self) -> int:
        return self.A.shape[0]

    def folds(self, n_folds: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(F, R, q, q), (F, R, q), (F, R): statistics of each fold; block k is in fold k mod F."""
        F = int(n_folds)
        A = np.zeros((F,) + self.A.shape[1:])
        b = np.zeros((F,) + self.b.shape[1:])
        yy = np.zeros((F,) + self.yy.shape[1:])
        for k in range(self.n_blocks):
            A[k % F] += self.A[k]
            b[k % F] += self.b[k]
            yy[k % F] += self.yy[k]
        return A, b, yy

    @property
    def nbytes(self) -> int:
        return int(self.A.nbytes + self.b.nbytes + self.total.nbytes)


def _block_of_samples(data: pd.DataFrame | pd.Series, block_s: float) -> np.ndarray:
    """Block number of every data row (time since the recording's first row // block_s)."""
    id_n = len(_id_names(data))
    t = data.index.get_level_values(-1)
    t_s = np.asarray(t.asi8 if hasattr(t, "asi8") else pd.to_timedelta(t).asi8, dtype=np.int64) / 1e9
    blk = np.empty(len(data), dtype=np.int64)
    for _, rows in _recording_rows(data.index, id_n) if id_n else [((), slice(0, len(data)))]:
        tr = t_s[rows]
        blk[rows] = np.floor((tr - tr.min()) / block_s).astype(np.int64)
    return blk


def block_statistics(
    data: pd.DataFrame | pd.Series,
    events: pd.DataFrame,
    window,
    block_s: float = 300.0,
    event_scales: Optional[pd.Series] = None,
    valid: Optional[pd.Series] = None,
    event_types: Optional[Sequence] = None,
    chunk_size: Optional[int] = 1 << 16,
    n_folds: Optional[int] = None,
    basis=None,
    progress=None,
) -> BlockStatistics:
    """``template_statistics`` per time block of every recording.

    Each block's statistics use only that block's samples, but every event whose window reaches
    into the block contributes its regressors there, so the blocks add up to the statistics of
    the whole recording (to rounding). One pass over the data per block.

    With ``n_folds``, blocks are accumulated directly into folds (block k into fold k mod
    n_folds): one pass per fold and ``n_folds`` instead of ``n_blocks`` sets of statistics, with
    the same folds as ``folds(n_folds)`` on per-block statistics. ``basis`` is passed to
    ``template_statistics`` (memory q^2 instead of p^2 per set).

    Args:
        data, events, window, event_scales, valid, event_types, chunk_size, basis: as
            ``template_statistics``; ``window`` is one ``(start, end)`` or a dict with one per
            event type.
        block_s: block length in seconds. Block k of a recording holds its samples from
            ``k * block_s`` to ``(k + 1) * block_s`` after the recording's first sample.
        n_folds: if given, the number of folds to accumulate into.
        progress: optional ``progress(done, total, key)``, called after each recording of
            each block (or fold): ``done`` of ``total`` counts recordings times blocks.

    Returns:
        BlockStatistics.
    """
    blk = _block_of_samples(data, block_s)
    if n_folds is not None:
        blk = blk % int(n_folds)
    K = int(blk.max()) + 1
    base = None if valid is None else np.asarray(valid, dtype=bool)
    parts = []
    for k in range(K):
        v = blk == k
        if base is not None:
            v &= base
        # the recordings of block k count after those of the blocks before
        step = None if progress is None else (
            lambda done, total, key, k=k: progress(k * total + done, K * total, key)
        )
        parts.append(
            template_statistics(
                data, events, window, event_scales=event_scales,
                valid=pd.Series(v, index=data.index), event_types=event_types, chunk_size=chunk_size,
                basis=basis, progress=step,
            )
        )
    A = np.stack([p.A for p in parts])
    b = np.stack([p.b for p in parts])
    yy = np.stack([p.yy for p in parts])
    first = parts[0]
    total = _replace(
        first,
        A=A.sum(0), b=b.sum(0), yy=yy.sum(0),
        yy_in_window=np.sum([p.yy_in_window for p in parts], axis=0),
        n_in_window=np.sum([p.n_in_window for p in parts], axis=0),
        counts=np.sum([p.counts for p in parts], axis=0),
    )
    return BlockStatistics(total=total, A=A, b=b, yy=yy, block_s=float(block_s))


def type_columns(stats: TemplateStatistics, types: Sequence) -> np.ndarray:
    """Column indices (including the constant, last) of the given event types."""
    col_type = stats.col_type
    cols = []
    for t in types:
        e = list(stats.event_types).index(t)
        cols.append(np.flatnonzero(col_type == e))
    cols.append(np.array([stats.A.shape[-1] - 1]))
    return np.concatenate(cols)


def profile_intercept(A: np.ndarray, b: np.ndarray, yy: np.ndarray):
    """Profile the constant (last) column out of statistics (any leading batch dimensions).

    Args:
        A, b, yy: (..., q, q), (..., q), (...) statistics with the constant column last, as
            ``TemplateStatistics`` and ``BlockStatistics`` hold them.

    Returns (Ap, bp, yyp, a, n, sy): the statistics of the centred model, (..., p, p), (..., p)
    and (...) with p = q - 1, and the pieces needed to recover the intercept
    ``c = (sy - a'beta) / n``: the column sums ``a`` (..., p), the number of valid samples ``n``
    and the sum of the data ``sy``.
    """
    n = A[..., -1, -1]
    a = A[..., :-1, -1]
    sy = b[..., -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        inv_n = np.where(n > 0, 1.0 / np.where(n > 0, n, 1.0), 0.0)
    Ap = A[..., :-1, :-1] - a[..., :, None] * a[..., None, :] * inv_n[..., None, None]
    bp = b[..., :-1] - a * (sy * inv_n)[..., None]
    yyp = yy - sy ** 2 * inv_n
    return Ap, bp, yyp, a, n, sy


# --------------------------------------------------------------------------------------------
# Hierarchical shrinkage solver
# --------------------------------------------------------------------------------------------


def _inv_psd(M: np.ndarray) -> np.ndarray:
    """Inverse of a stack of symmetric PSD matrices (pseudo-inverse where not positive definite).

    The matrices are scaled to unit diagonal first (``S M S`` with ``S = diag(1 / sqrt(diag M))``,
    1 where the diagonal is 0) and the result scaled back. An infinite penalty is replaced by
    ``big`` times the largest diagonal entry (``solve_hierarchy``), so ``P + Lambda`` mixes entries
    of about 1e10 x scale with the free columns' own; without the scaling the pseudo-inverse's
    cutoff, relative to the largest singular value, discarded the free block where some columns
    were empty (a recording without events of a type) and penalties of 0 and inf were mixed
    (found on recorded data, 2026-11-29; ``test_mixed_inf_and_zero_with_empty_columns`` has the
    case).
    """
    d = np.sqrt(np.clip(np.diagonal(M, axis1=-2, axis2=-1), 0.0, None))
    s = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 1.0)
    Ms = M * s[..., :, None]
    Ms *= s[..., None, :]
    # A row of zeros (the columns of an event type that a recording has no
    # event of, under a penalty of 0) makes the matrix singular. Its
    # pseudo-inverse is the inverse of the other rows and columns, with
    # zeros in that row and column: a 1 on the diagonal of the row keeps the
    # factorisation of the whole stack, and the row is zeroed after.
    empty = ~np.any(M != 0, axis=-1)
    if empty.any():
        diagonal = np.arange(M.shape[-1])
        Ms[..., diagonal, diagonal] += empty
    try:
        L = np.linalg.cholesky(Ms)
        Li = np.linalg.inv(L)
        del L
        inv = np.swapaxes(Li, -1, -2) @ Li
    except np.linalg.LinAlgError:
        inv = np.empty_like(Ms)
        for i in range(Ms.shape[0]):
            try:
                L = np.linalg.cholesky(Ms[i])
                Li = np.linalg.inv(L)
                inv[i] = Li.T @ Li
            except np.linalg.LinAlgError:
                inv[i] = np.linalg.pinv(Ms[i], hermitian=True)
    del Ms
    if empty.any():
        keep = ~empty
        inv *= keep[..., :, None]
        inv *= keep[..., None, :]
    inv *= s[..., :, None]
    inv *= s[..., None, :]
    return inv


def tree_from_levels(keys: Sequence[tuple], id_names: Sequence[str], levels: Sequence[Sequence[str]]):
    """Node index of every recording at each grouping level.

    Args:
        keys: recording keys (``TemplateStatistics.keys``), id_names their level names.
        levels: grouping levels from the recording upwards, each a tuple of index level names,
            nested (for example ``[("subject",)]`` for recording -> subject -> root, or
            ``[("subject", "task"), ("subject",)]`` for recording -> task within subject ->
            subject -> root). The root (all recordings) is implicit.

    Returns:
        list of (R,) int arrays, one per level.
    """
    out = []
    for lev in levels:
        pos = [list(id_names).index(n) for n in lev]
        lab = [tuple(k[i] for i in pos) for k in keys]
        codes, _ = pd.factorize(pd.Series(lab, dtype=object))
        out.append(np.asarray(codes, dtype=np.int64))
    for j in range(1, len(out)):
        # nested: every node of level j-1 must lie in one node of level j
        df = pd.DataFrame({"c": out[j - 1], "p": out[j]})
        if (df.groupby("c")["p"].nunique() > 1).any():
            raise ValueError(f"Grouping level {levels[j - 1]} is not nested in {levels[j]}")
    return out


def level_keys(keys: Sequence[tuple], id_names: Sequence[str], levels: Sequence[Sequence[str]]) -> list:
    """Key of every node at each grouping level, in the order of the codes of ``tree_from_levels``.

    Args:
        keys, id_names, levels: as in ``tree_from_levels``.

    Returns:
        list per level of the tuples of the values of its names, node by node.
    """
    out = []
    for lev in levels:
        pos = [list(id_names).index(n) for n in lev]
        lab = [tuple(k[i] for i in pos) for k in keys]
        _, uniques = pd.factorize(pd.Series(lab, dtype=object))
        out.append([tuple(u) for u in uniques])
    return out


@dataclass
class PooledSolution:
    """Solution of the hierarchical shrinkage problem.

    beta: (R, p) templates of every recording (profiled model, no constant).
    nodes: list per grouping level (bottom-up, root last) of (G, p) node templates.
    intercept: (R,) recording intercepts (if the profiling pieces were given).
    """

    beta: np.ndarray
    nodes: list
    intercept: Optional[np.ndarray] = None


def solve_hierarchy(
    Ap: np.ndarray,
    bp: np.ndarray,
    groups: Sequence[np.ndarray],
    lambdas: Sequence[np.ndarray],
    col_type: np.ndarray,
    big: float = 1e10,
    rcond: Optional[float] = None,
) -> PooledSolution:
    """Shrink every recording's template towards its group's, and each group's towards its parent's.

    Args:
        Ap, bp: (R, p, p), (R, p) profiled statistics (``profile_intercept``).
        groups: node index per recording at each grouping level (``tree_from_levels``); [] for
            recording -> root.
        lambdas: len(groups) + 1 arrays of penalties per event type, for the edges recording ->
            level 0, level 0 -> level 1, ..., last level -> root. 0 = no pooling, inf = full.
        col_type: (p,) event type index of each column.
        big: an infinite penalty is replaced by ``big`` times the largest diagonal entry, which
            ties the child to its parent to about 1/big relative.

    Returns:
        PooledSolution (without intercepts).
    """
    R, p = bp.shape
    if len(lambdas) != len(groups) + 1:
        raise ValueError("Need one penalty vector per edge: len(groups) + 1")
    # per-level node index of every recording, with the root last
    rec_level = [np.arange(R)] + [np.asarray(g) for g in groups] + [np.zeros(R, dtype=np.int64)]
    P, q = Ap, bp
    saved = []
    for j, lam_t in enumerate(lambdas):
        lam_t = np.asarray(lam_t, dtype=float)
        child = rec_level[j]
        par_of_rec = rec_level[j + 1]
        G = int(par_of_rec.max()) + 1
        n_child = P.shape[0]
        par = np.zeros(n_child, dtype=np.int64)
        par[child] = par_of_rec
        lam = lam_t[col_type]
        scale = max(1.0, float(np.max(np.abs(np.diagonal(P, axis1=1, axis2=2)))) if P.size else 1.0)
        lam = np.where(np.isinf(lam), big * scale, lam)
        M = P.copy()
        M[:, np.arange(p), np.arange(p)] += lam
        Minv = _inv_psd(M)
        del M
        C = Minv @ P
        C *= lam[None, :, None]
        C = C + np.swapaxes(C, -1, -2)
        C *= 0.5
        d = lam[None, :] * np.einsum("nij,nj->ni", Minv, q)
        Pn = np.zeros((G, p, p))
        qn = np.zeros((G, p))
        np.add.at(Pn, par, C)
        np.add.at(qn, par, d)
        saved.append((Minv, lam, par, q))
        P, q = Pn, qn
    root = _psd_solve(P[0], q[0], rcond)
    theta = root[None, :]
    nodes = [theta]
    for Minv, lam, par, qc in reversed(saved):
        theta = np.einsum("nij,nj->ni", Minv, qc + lam[None, :] * theta[par])
        nodes.append(theta)
    nodes = nodes[::-1]  # bottom-up: recordings, level 0, ..., root
    return PooledSolution(beta=nodes[0], nodes=nodes[1:])


def recording_intercepts(beta: np.ndarray, a: np.ndarray, n: np.ndarray, sy: np.ndarray) -> np.ndarray:
    """(R,) intercept of every recording for the templates ``beta``: ``(sy - a'beta) / n``.

    Args:
        beta: (R, p) templates of every recording.
        a, n, sy: the pieces that ``profile_intercept`` returns, (R, p), (R,) and (R,).

    Returns:
        The intercepts in the units of the data; NaN for a recording without a valid sample.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (sy - np.einsum("rp,rp->r", a, beta)) / np.where(n > 0, n, 1.0), np.nan)


# --------------------------------------------------------------------------------------------
# Cross-validation over time blocks
# --------------------------------------------------------------------------------------------


class BlockCV:
    """Held-out prediction error of pooled level-1 fits, from block statistics.

    Folds are interleaved blocks (block k in fold k mod n_folds). For each fold the model is
    fitted on the other folds' statistics; the fitted templates and recording intercepts are scored
    on the held-out blocks. ``error`` returns the held-out mean squared error over all samples.

    Args:
        bstats: from ``block_statistics``, per block or per fold.
        n_folds: number of folds.
        types: the event types of the model (default: all of ``bstats``); the columns of the
            other types are left out.
        basis: not used.
    """

    def __init__(self, bstats: BlockStatistics, n_folds: int = 6, types: Optional[Sequence] = None,
                 basis: Optional[np.ndarray] = None):
        st = bstats.total
        self.types = list(st.event_types) if types is None else list(types)
        cols = type_columns(st, self.types)
        if bstats.n_blocks == n_folds:
            Af, bf, yyf = bstats.A, bstats.b, bstats.yy
        else:
            Af, bf, yyf = bstats.folds(n_folds)
        if len(cols) != Af.shape[-1]:
            Af = Af[:, :, cols][:, :, :, cols]
            bf = bf[:, :, cols]
        self._tot = (Af.sum(0), bf.sum(0), yyf.sum(0))
        self.K = st.n_coef
        self.n_folds = n_folds
        # the type of every column kept, numbered in the order of ``types``
        n_cols = [int(np.sum(st.col_type == list(st.event_types).index(t))) for t in self.types]
        self.col_type = np.repeat(np.arange(len(self.types)), n_cols)
        self.held = (Af, bf, yyf)
        self.n_held = Af[:, :, -1, -1].sum()
        self.keys, self.id_names = st.keys, st.id_names
        self.offsets, self.fs = st.offsets, st.fs

    @property
    def train(self):
        """Lazy sequence of profiled training statistics per fold (total minus the fold)."""
        cv = self

        class _Train:
            def __len__(self):
                return cv.n_folds

            def __getitem__(self, f):
                Af, bf, yyf = cv.held
                At, bt, yyt = cv._tot
                return profile_intercept(At - Af[f], bt - bf[f], yyt - yyf[f])
        return _Train()

    def fit_fold(self, f, groups, lambdas):
        """Templates (R, p) and intercepts (R,) fitted without fold ``f``.

        ``groups`` and ``lambdas`` are those of ``solve_hierarchy``.
        """
        Ap, bp, _, a, n, sy = self.train[f]
        sol = solve_hierarchy(Ap, bp, groups, lambdas, self.col_type)
        return sol.beta, recording_intercepts(sol.beta, a, n, sy)

    def heldout_rss(self, f, beta, c):
        """(R,) residual sum of squares on the samples of fold ``f``, per recording, of the
        templates ``beta`` (R, p) and intercepts ``c`` (R,; NaN counts as 0)."""
        Af, bf, yyf = self.held
        th = np.concatenate([beta, np.nan_to_num(c)[:, None]], axis=1)
        return yyf[f] - 2 * np.einsum("rp,rp->r", th, bf[f]) + np.einsum("rp,rpq,rq->r", th, Af[f], th)

    def error(self, groups, lambdas, per_recording=False):
        """Held-out mean squared error (in squared units of the data) of the shrinkage fit with
        ``groups`` and ``lambdas`` (as ``solve_hierarchy``), over all folds and samples. With
        ``per_recording``, the (R,) held-out residual sums of squares instead.

        The folds are fitted one after another: OpenBLAS, which NumPy's wheels use, can fail
        with an access violation when LAPACK is called from several threads at once (seen on
        Windows, 2026-12-09, in ``np.linalg.pinv``).
        """
        rss = np.zeros(len(self.keys))
        for f in range(self.n_folds):
            beta, c = self.fit_fold(f, groups, lambdas)
            rss += self.heldout_rss(f, beta, c)
        if per_recording:
            return rss
        return float(rss.sum() / self.n_held)

    def error_of(self, fit_fold, per_recording=False):
        """Held-out error of any fitting rule ``fit_fold(cv, f) -> (beta, c)``."""
        rss = np.zeros(len(self.keys))
        for f in range(self.n_folds):
            beta, c = fit_fold(self, f)
            rss += self.heldout_rss(f, beta, c)
        if per_recording:
            return rss
        return float(rss.sum() / self.n_held)


DEFAULT_GRID = np.r_[0.0, np.logspace(-1, 4, 11), INF]


def choose_lambdas(cv: BlockCV, groups, n_edges: Optional[int] = None, grid=DEFAULT_GRID, rounds: int = 2,
                   init: float = 10.0, fixed: Optional[dict] = None, progress=None):
    """Coordinate search for one penalty per event type and edge, minimising the held-out error.

    Every penalty starts at ``init``. In each round, each penalty in turn is set to every value
    of ``grid`` with the others held, and takes the value of lowest held-out error if that is
    lower than the best so far. The search stops after ``rounds`` rounds, or after a round in
    which no penalty moved.

    Args:
        cv: the cross-validation (``BlockCV``).
        groups: node index per recording at each grouping level (``tree_from_levels``); [] for
            recording -> root.
        n_edges: number of edges of the tree (default ``len(groups) + 1``).
        grid: the penalties to try, in events (0 = no pooling, inf = full pooling).
        rounds: the largest number of rounds.
        init: starting value of every penalty, in events.
        fixed: {(edge, type index): value} entries that are not searched.
        progress: None, or a function called as ``progress(done, total, "penalty search")``
            after each held-out error: ``done`` of at most ``total``, which counts every round;
            a search that stops early ends before ``total``.

    Returns:
        (lambdas, best error, trace DataFrame of every evaluation): ``lambdas`` as
        ``solve_hierarchy`` takes them, one array per edge with one penalty per event type of
        ``cv.types``; the error is the held-out mean squared error.
    """
    n_edges = len(groups) + 1 if n_edges is None else n_edges
    nt = len(cv.types)
    lam = [np.full(nt, float(init)) for _ in range(n_edges)]
    fixed = fixed or {}
    for (e, t), v in fixed.items():
        lam[e][t] = v
    searched = sum(1 for e in range(n_edges) for t in range(nt) if (e, t) not in fixed)
    total = 1 + rounds * searched * len(grid)
    done = 0

    def evaluated():
        nonlocal done
        done += 1
        if progress is not None:
            progress(done, total, "penalty search")

    best = cv.error(groups, lam)
    evaluated()
    trace = [dict(round=0, edge=-1, type="", value=np.nan, error=best)]
    for r in range(rounds):
        moved = False
        for e in range(n_edges):
            for t in range(nt):
                if (e, t) in fixed:
                    continue
                errs = []
                for g in grid:
                    trial = [x.copy() for x in lam]
                    trial[e][t] = g
                    err = cv.error(groups, trial)
                    evaluated()
                    errs.append(err)
                    trace.append(dict(round=r + 1, edge=e, type=cv.types[t], value=g, error=err))
                k = int(np.argmin(errs))
                if errs[k] < best * (1 - 1e-12) and grid[k] != lam[e][t]:
                    lam[e][t] = grid[k]
                    best = errs[k]
                    moved = True
        if not moved:
            break
    return lam, best, pd.DataFrame(trace)


# --------------------------------------------------------------------------------------------
# Templates as a Series, and event copies for parametric modulation
# --------------------------------------------------------------------------------------------


def templates_series(beta: np.ndarray, keys, id_names, types, offsets_s, col_type=None) -> pd.Series:
    """Per-recording templates (R, n_types * K) as a Series indexed by (recording levels, event, offset).

    Args:
        beta: (R, n_types * K) templates, type-major, as ``solve_hierarchy`` returns them.
        keys, id_names: the recording keys and the names of their levels
            (``TemplateStatistics.keys``, ``.id_names``).
        types: the event types, in the order of the columns.
        offsets_s: (K,) window offsets in seconds; with ``col_type``, the (p,) offset of every
            column.
        col_type: None when every type has the offsets ``offsets_s``; otherwise the (p,) index
            into ``types`` of every column (``TemplateStatistics.col_type``), for windows per
            event type.

    Returns:
        Series named ``beta``, in the order of ``keys``, then ``types``, then the offsets.
    """
    if col_type is None:
        K = len(offsets_s)
        labels = np.repeat(np.array(types, dtype=object), K)
        offsets = np.tile(offsets_s, len(types))
    else:
        labels = np.array(types, dtype=object)[np.asarray(col_type, dtype=np.int64)]
        offsets = np.asarray(offsets_s, dtype=float)
    p = len(labels)
    parts = {}
    for r, k in enumerate(keys):
        idx = pd.MultiIndex.from_arrays([labels, offsets], names=("event", "offset"))
        parts[tuple(k)] = pd.Series(beta[r, :p], index=idx)
    s = pd.concat(parts, names=list(id_names))
    s.name = "beta"
    return s


def event_weights(events: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Duplicate events into modulated copies for parametric modulation.

    Args:
        events: indexed by recording levels + onset, with ``event_id``.
        spec: {new type: (source type, weight Series aligned with events or None)}. Rows of the
            source type are copied as the new type with the given weights (NaN weights -> 0).

    Returns:
        (events with the copies added, weights Series with the same index: 1 for original
        rows, the given weights for the copies). Both are sorted by the index of the events, a
        copy after its original. Passed on as ``events`` and ``event_scales``, they give the new
        type a template of its own: the change of the response per unit of the weight.
    """
    parts = [events]
    w = [pd.Series(1.0, index=events.index)]
    for new, (src, weight) in spec.items():
        sel = (events["event_id"] == src).to_numpy()
        e = events[sel].copy()
        e["event_id"] = new
        parts.append(e)
        ww = pd.Series(1.0, index=e.index) if weight is None else pd.Series(
            np.nan_to_num(np.asarray(weight, dtype=float)[sel]), index=e.index)
        w.append(ww)
    ev = pd.concat(parts)
    ws = pd.concat(w)
    order = np.lexsort([np.arange(len(ev))] + [ev.index.get_level_values(i) for i in range(ev.index.nlevels - 1, -1, -1)])
    return ev.iloc[order], ws.iloc[order]
