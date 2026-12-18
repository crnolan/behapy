"""Step-aware baseline fit of the joint model.

The sensor channel ``Fa`` and the control channel ``Fb`` each have a
double-exponential bleaching baseline. On top of the baselines the level
of the sensor relative to the control may step: at a tonic change of the
sensor, across a rejected interval, or at a known instrument change. The
fit works on means of ``log Fa`` and ``log Fb`` in bins, in two stages
(``fit_baselines``), with settings frozen on simulations 0-4 and tested
on simulations 5-49:

1. Changes fit (``fit_changes``). 30 s bins. The changes of the log
   ratio ``la - lb`` between adjacent bins are fitted with a soft-L1
   loss scaled by their robust spread (1.4826 x MAD), the control level
   with a soft-L1 loss (scale 0.01).
2. Transitions (``find_transitions``): 30 s changes whose residual
   exceeds STEP_Z x the spread, or that lie in a 120 s window whose
   summed residual exceeds STEP_Z x the spread of such sums (changes
   there above half the 30 s spread); runs of flagged changes (gaps of
   one change merged), at most MAX_STEPS, kept by size.
3. Edge rule (``edge_rule``): a transition with less than EDGE_S of 10 s
   bins between it and the start or the end of the recording is dropped,
   and two transitions with less than EDGE_S of bins between them are
   merged. Without it such a transition has a step that no data
   constrain. A transition that would merge with an instrument step is
   then cut back towards its strongest change where that separates them
   (``apart_from_instruments``).
4. Levels fit (``fit_steps_levels``). 10 s bins: least squares on the
   log-ratio levels with a free step after each transition and the bins
   within 15 s of a transition left out; control level by soft-L1.
5. Pruning: detected transitions whose fitted step is smaller than
   ``min_step`` (a fraction of the level) and that hold no fixed step
   are removed, and the levels are fitted again, for at most MAX_PRUNE
   passes.

The changes fit and every levels fit run from the usual start and from
``n_starts - 1`` random starts (``random_starts``), and the solution of
lowest cost is kept. From one start the result depended on the ninth
decimal place of the start in 17 of 70 recorded recordings.

Rejected samples (NaN in either channel) and gaps:

- A bin is used when at least 90% of the samples of a full bin are
  valid; its means are over the valid samples.
- A change is formed only between two used bins that are adjacent in
  time. A change across a gap (a rejected interval, or a bin with too
  few valid samples) is not used in the changes fit, is not counted in
  the robust spread and cannot be flagged as a transition; the 120 s
  windows of the detection do not run across a gap either.
- Rejected intervals (gaps between the first and last valid sample)
  get a free step at their midpoint (``interval_steps_for``): a
  multiplicative step of the control baseline (both terms) and a free
  step of the sensor (the ratio term), as at a detected transition.
  Manual exclusions often coincide with fibre movement, handling,
  disconnections, changes of the excitation power or injections, when
  the level may shift. Gaps with less than 20 s of valid data between
  them are merged first (a sliver of samples inside an exclusion would
  leave the two steps unidentified), and a gap with less than 20 s of
  valid data on either side gets no step. A merged gap has one step,
  at the midpoint of one of its rejected parts, never in the data
  between them. An unmarked part of a merged gap that would have a
  step of its own counts as ``gap_step_kind``, so beside a part marked
  ``"keep"`` it makes the gap ``"instrument"`` by default; the step is
  in the part that gave the gap its kind (the longest such), or in the
  longest part. What a gap's step is comes from its kind:

  - ``"instrument"``: a change of the instrument (the light path, the
    power of an LED). Both of its steps go into the baselines, so that
    no step is left in dF/F there, whichever channel moved (in recorded
    data the sensor level also moved by up to 2% across some power
    steps, and a power step of one LED moves one channel only).
  - ``"keep"``: a change that may be real, such as a tonic response to
    an injection. The control step constrains the fit but is not put
    into the control baseline used downstream, so the control ratio
    ``N = (Fb / Pb) / mean`` divides a shift shared by both channels
    out of the signal, and the shift of the sensor relative to the
    control stays in it (putting the control step into Pb kept shared
    shifts in the signal and changed the 0.02-7 Hz output: median 2%,
    up to 40%, in recorded segments with artefact gaps).

  A gap of at least ``gap_step_s`` gets a step of the kind
  ``gap_step_kind`` (``"instrument"`` by default), unless a rejected
  interval in it is marked (``interval_steps``): one marked
  ``"instrument"`` gets an instrument step at any length, and one
  marked ``"keep"`` a kept step if it is long enough. Shorter gaps are
  bridged by the level fit with no step. For every gap the residual
  level jump is reported (``gaps``).
- An interval marked ``"instrument"`` that holds no rejected sample
  (``start == end``, say) is an instrument step at its midpoint: a known
  change of the instrument where nothing is rejected.

Detected transitions and fixed steps (the instrument and kept steps):

- Fixed steps are not detected and do not count toward MAX_STEPS; the
  30 s change across each is not formed. The levels fit gives each a
  zero-length transition (``merge_transitions``), and transitions with
  no 10 s bin between their pads are merged into one.
- An instrument step wins over what is merged with it: a transition of
  the levels fit that holds an instrument step goes into the baselines
  as a whole (``baseline_steps``), detected transitions and kept steps
  in it included. Pb steps by the control step of each fixed step in
  it, and Pa by the same plus, at its first instrument step, the rest
  of the fitted sensor step, so that no step is left in dF/F there. A
  detected transition beside an instrument step is most often the
  instrument step itself, seen in the 30 s bin that straddles it or in
  the settling of the light; the sensor's part of an instrument step
  cannot be told from a tonic change within about 30 s of it, and
  neither can be assumed to follow the control (a power step of one
  LED moves one channel only). A real tonic change that close to an
  instrument step is taken out of dF/F with it.
- Before the levels fit, a detected transition that would merge with an
  instrument step is cut back towards its strongest 30 s change, as far
  as a 10 s bin then separates the two (``apart_from_instruments``):
  the 120 s window can stretch a transition a minute or more beyond its
  step. In synthetic tests a tonic change 60 s or more before an
  instrument step, or 75 s or more after it, stayed in dF/F; closer
  than that it depends on where the 30 s bins fall. One whose strongest
  change is the one beside the change that straddles the instrument
  step cannot be separated and merges.
- Fixed steps that the bins of a fit cannot tell apart (no bin between
  them, as for a time given twice) share one control step, at the first
  of them (``distinct_steps``); the others get 0.

Zero level of dF/F (``segments``, ``reference_level``). The zero is the
fitted log-ratio level ``c_ref`` of a reference: by default the first
segment between zero-moving steps with at least MIN_REF_S of kept 10 s
bins, so dF/F averages about 0 there; or the kept bins of a window given
by the user. Detected transitions and kept steps delimit the segments;
transitions that hold an instrument step do not (their steps are in Pa
and Pb already). Against the downstream baselines a kept step moves the
log ratio by ``h - hb``, since its control step stays out of Pb.

An instrument step whose sensor step, relative to its control step, is
more than LARGE_STEP of the level takes that much out of dF/F. If the
level really changed there, as after an injection, the interval should
be marked ``"keep"``: ``behapy.fp.joint_fit_arrays`` warns and lists
those steps (``large_steps``).

``baselines`` gives the baselines on the samples, and
``behapy.fp.joint.joint_fit_arrays`` the control ratio and dF/F.
"""
from __future__ import annotations

import logging
import math

import numpy as np
from scipy.optimize import least_squares

from .baseline import fit_dblexp

logger = logging.getLogger(__name__)

BIN_S = 10.0              # width of the bins of the levels fit, s
DERIV_BIN_S = 30.0        # width of the bins of the changes fit, s
SOFT_SCALE = 0.01         # scale of the soft-L1 loss of the control level, log units
STEP_Z = 3.0              # detection threshold, robust spreads
STEP_LONG = 4             # changes summed in the long detection window (120 s)
MAX_STEPS = 6             # detected transitions kept at most
MIN_VALID = 0.9           # fraction of a full bin that must be valid
TRANSITION_PAD_S = 15.0   # bins within this of a transition are left out of the levels fit, s
GAP_STEP_S = 10.0         # rejected intervals at least this long get a free step, s
GAP_STEP_KINDS = ("instrument", "keep")   # what the step of a rejected interval is; the first is the default
LARGE_STEP = 0.05         # instrument steps that take more than this fraction out of dF/F are flagged
MARK_TOLERANCE_S = 1.0    # a marked interval this close to a gap marks the gap, s
MIN_REF_S = 120.0         # zero level: first segment with at least this much kept data, s
EDGE_S = 60.0             # edge rule: level bins needed between a transition and the ends or its neighbour, s
MIN_STEP = 0.015          # pruning: detected steps smaller than this fraction are removed from the model
MAX_PRUNE = 8             # pruning passes at most
N_STARTS = 32             # starts of the changes fit and of every levels fit
MIN_CHANGES = 2           # changes between adjacent 30 s bins that the changes fit needs at least


# ---------------------------------------------------------------------------
# binning
# ---------------------------------------------------------------------------
def bin_channels(t, Fa, Fb, width, t0=None):
    """Means of both channels in bins of ``width`` seconds.

    Only bins with enough valid samples are kept: at least MIN_VALID of
    the samples of a full bin. A sample is valid when both channels are
    finite and positive.

    Args:
        t: Time of each sample in seconds.
        Fa: Sensor samples; NaN marks a rejected sample.
        Fb: Control samples; NaN marks a rejected sample.
        width: Bin width in seconds.
        t0: Start of the first bin in seconds (default ``t[0]``).

    Returns:
        A dict with one entry per kept bin in ``k`` (bin number on the
        time grid), ``t`` (mean time of the valid samples, s), ``la``
        and ``lb`` (mean log of sensor and control), ``Fa`` and ``Fb``
        (means) and ``n`` (valid samples), and the scalars ``width`` and
        ``t0``.
    """
    t = np.asarray(t, float)
    Fa = np.asarray(Fa, float)
    Fb = np.asarray(Fb, float)
    t0 = t[0] if t0 is None else t0
    valid = np.isfinite(Fa) & np.isfinite(Fb) & (Fa > 0) & (Fb > 0)
    k = np.floor((t - t0) / width).astype(int)
    n_all = np.bincount(k)
    if valid.all():
        n = n_all
        kk, tv, a, b = k, t, Fa, Fb
    else:
        n = np.bincount(k[valid], minlength=n_all.size)
        kk, tv, a, b = k[valid], t[valid], Fa[valid], Fb[valid]
    keep = n >= MIN_VALID * n_all.max()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = lambda v: (np.bincount(kk, v, minlength=n.size) / n)[keep]  # noqa: E731
        return {"k": np.flatnonzero(keep), "t": mean(tv), "la": mean(np.log(a)), "lb": mean(np.log(b)),
                "Fa": mean(a), "Fb": mean(b), "n": n[keep], "width": width, "t0": t0}


def adjacent(b, fixed_steps=()):
    """Mask of the changes between consecutive used bins that can be fitted.

    Args:
        b: Bins from bin_channels.
        fixed_steps: Times in seconds of steps that a change must not
            span.

    Returns:
        One boolean per pair of consecutive kept bins: True when the two
        bins are adjacent in time and no fixed step lies between them.
    """
    ok = np.diff(b["k"]) == 1
    for s in fixed_steps:
        ok &= ~((b["t"][:-1] < s) & (b["t"][1:] >= s))
    return ok


# ---------------------------------------------------------------------------
# model pieces
# ---------------------------------------------------------------------------
def log_base(x, tb, t0):
    """Log of the baseline shape ``1 + a1 exp(-(t - t0) / b1) + a2 exp(-(t - t0) / (b1 + b2))``.

    Args:
        x: ``(a1, a2, b1, b2)``: two amplitudes, the fast time constant
            and the excess of the slow one, in seconds.
        tb: Times in seconds.
        t0: Time in seconds from which the decay is measured.
    """
    a1, a2, b1, b2 = x
    return np.log1p(a1 * np.exp(-(tb - t0) / b1) + a2 * np.exp(-(tb - t0) / (b1 + b2)))


def soft_l1(r, f=SOFT_SCALE):
    """Residuals whose squares are twice the soft-L1 loss of ``r`` at scale ``f``.

    ``sum(soft_l1(r, f) ** 2) = 2 f**2 sum(sqrt(1 + (r / f)**2) - 1)``, so
    a least-squares solver given these residuals minimises the soft-L1
    loss: quadratic for ``|r|`` well below ``f``, linear above.
    """
    return np.sign(r) * f * np.sqrt(2.0 * (np.sqrt(1.0 + (r / f) ** 2) - 1.0))


def step_matrix(tb, times, pad=0.0):
    """Step regressors: one row per time, 1 where ``tb > time + pad``, else 0.

    Args:
        tb: Bin times in seconds.
        times: Step times in seconds.
        pad: Seconds after each time at which its step starts.

    Returns:
        An array of shape ``(len(times), len(tb))``.
    """
    return np.array([(tb > s + pad).astype(float) for s in times]).reshape(len(times), tb.size)


def distinct_steps(H):
    """The rows of a step matrix that the bins can tell apart.

    Two steps with no bin between them (a time given twice, or two times
    in the same gap between bins) have the same row, and free steps at
    both would not be identified: only their sum would be. They share
    one parameter, that of the first of them.

    Args:
        H: Step regressors from step_matrix, one row per step.

    Returns:
        ``(rows, first)``: ``rows`` the indices of the rows that differ
        from every row before them, in order; ``first`` a boolean per
        step, True for those rows. With all rows distinct ``rows`` is
        every index.
    """
    rows = []
    for i in range(H.shape[0]):
        if not any(np.array_equal(H[i], H[j]) for j in rows):
            rows.append(i)
    first = np.zeros(H.shape[0], bool)
    first[rows] = True
    return rows, first


def _per_step(values, first):
    """Parameters of the distinct steps spread to every step: each first
    step its value, the steps that share it 0."""
    out = np.zeros(first.size)
    out[first] = values
    return out


def robust_spread(d):
    """Robust standard deviation of ``d``: 1.4826 x the median absolute deviation."""
    return 1.4826 * np.median(np.abs(d - np.median(d)))


# ---------------------------------------------------------------------------
# fits
# ---------------------------------------------------------------------------
def _offsets(xa, xb, b):
    """Starting values of the two offsets: mean log ratio and mean log control
    of the bins ``b`` against the baseline shapes ``xa`` and ``xb``."""
    return np.array([np.mean((b["la"] - b["lb"]) - (log_base(xa, b["t"], b["t0"]) - log_base(xb, b["t"], b["t0"]))),
                     np.mean(b["lb"] - log_base(xb, b["t"], b["t0"]))])


def fit_changes(x_start, bounds, b3, dscale, fixed_steps=()):
    """Changes fit: the baseline shapes from the changes of the log ratio.

    The residuals are the changes between adjacent 30 s bins of the log
    ratio against the baselines (soft-L1 at scale ``dscale``) and the
    log control against its baseline (soft-L1 at scale SOFT_SCALE). The
    control baseline has a free step at each fixed step; steps that the
    bins cannot tell apart share one (distinct_steps).

    Args:
        x_start: Starting values of the 8 baseline parameters,
            ``(a1, a2, b1, b2)`` of the sensor then of the control.
        bounds: Their bounds, shape ``(8, 2)``.
        b3: 30 s bins from bin_channels.
        dscale: Robust spread of the changes of the log ratio (log
            units).
        fixed_steps: Times in seconds of the gap and instrument steps.

    Returns:
        ``x`` (the 8 baseline parameters), the cost (half the sum of
        squared residuals) and the ``scipy.optimize.least_squares``
        result, whose ``x[10:]`` holds the control step at each distinct
        fixed step (log units; ``distinct_steps`` of
        ``step_matrix(b3["t"], fixed_steps)``).
    """
    ok = adjacent(b3, fixed_steps)
    Hf = step_matrix(b3["t"], fixed_steps)
    Hf = Hf[distinct_steps(Hf)[0]]
    nf = Hf.shape[0]
    t0, tb = b3["t0"], b3["t"]
    all_ok = ok.all()

    def res(p):
        xa, xb, c, hb = p[0:4], p[4:8], p[8:10], p[10:]
        pa, pb = log_base(xa, tb, t0), log_base(xb, tb, t0)
        if nf:
            pb = pb + hb @ Hf
        ratio = (b3["la"] - b3["lb"]) - (pa - pb + c[0])
        ctl = b3["lb"] - (pb + c[1])
        d = np.diff(ratio)
        if not all_ok:
            d = d[ok]
        return np.concatenate([soft_l1(d, dscale), soft_l1(ctl), [1e-6 * c[0]]])

    xa0, xb0 = np.asarray(x_start[:4], float), np.asarray(x_start[4:8], float)
    c0 = _offsets(xa0, xb0, b3)
    B = np.asarray(bounds, float)
    lo = np.concatenate([B[:4, 0], B[4:8, 0], [-np.inf, -np.inf], np.full(nf, -np.inf)])
    hi = np.concatenate([B[:4, 1], B[4:8, 1], [np.inf, np.inf], np.full(nf, np.inf)])
    p0 = np.clip(np.concatenate([xa0, xb0, c0, np.zeros(nf)]), lo, hi)
    r = least_squares(res, p0, bounds=(lo, hi), x_scale="jac", max_nfev=5000)
    return r.x[:8], float(r.cost), r


def find_transitions(x, b3, dscale, fixed_steps=(), hb=None):
    """Transitions where the changes fit leaves residual changes beyond STEP_Z x dscale.

    Changes are placed on the 30 s time grid; those not formed (gaps,
    fixed steps) are NaN and are neither flagged nor part of a 120 s
    window.

    Args:
        x: The 8 baseline parameters of the changes fit.
        b3: 30 s bins from bin_channels.
        dscale: Robust spread of the changes of the log ratio (log
            units).
        fixed_steps: Times in seconds of the gap and instrument steps.
        hb: Control step at each fixed step from the changes fit (log
            units).

    Returns:
        A list of ``(start, end)`` in seconds, in time order: the times
        of the bins before the first and after the last flagged change
        of each run.
    """
    r, tgrid = _change_grid(x, b3, fixed_steps, hb)
    fin = np.isfinite(r)
    med = np.median(r[fin])
    flag = np.zeros(r.size, bool)
    flag[fin] = np.abs(r[fin] - med) > STEP_Z * dscale
    w = STEP_LONG
    if fin.sum() > 4 * w:
        rs = np.convolve(np.where(fin, r, np.nan), np.ones(w), mode="valid")   # NaN if any change missing
        fs = np.isfinite(rs)
        sc = robust_spread(rs[fs])
        msr = np.median(rs[fs])
        for k in np.flatnonzero(fs & (np.abs(np.where(fs, rs, msr) - msr) > STEP_Z * sc)):
            flag[k:k + w] |= np.abs(r[k:k + w] - med) > 0.5 * dscale
    idx = np.flatnonzero(flag)
    runs = []
    for k in idx:
        if runs and k - runs[-1][1] <= 2:
            runs[-1][1] = k
        else:
            runs.append([k, k])
    size = lambda u: abs(np.nansum(r[u[0]:u[1] + 1]))  # noqa: E731
    runs = sorted(runs, key=lambda u: -size(u))[:MAX_STEPS]
    return sorted((float(_grid_time(tgrid, k0, b3)), float(_grid_time(tgrid, k1 + 1, b3))) for k0, k1 in runs)


def _change_grid(x, b3, fixed_steps=(), hb=None):
    """Residual changes of the changes fit on the 30 s grid.

    Returns:
        ``r``: the residual change of the log ratio between grid bins
        ``j`` and ``j + 1`` (NaN where the change is not formed: a bin
        missing, or a fixed step between them), and ``tgrid``: the time
        of each grid bin (NaN if the bin is not used).
    """
    xa, xb = np.asarray(x[:4]), np.asarray(x[4:8])
    t0, tb = b3["t0"], b3["t"]
    pb = log_base(xb, tb, t0)
    if len(fixed_steps) and hb is not None:
        pb = pb + np.asarray(hb) @ step_matrix(tb, fixed_steps)
    rr = np.diff((b3["la"] - b3["lb"]) - (log_base(xa, tb, t0) - pb))
    ok = adjacent(b3, fixed_steps)
    K = int(b3["k"][-1]) + 1
    r = np.full(K - 1, np.nan)
    r[b3["k"][:-1][ok]] = rr[ok]
    tgrid = np.full(K, np.nan)
    tgrid[b3["k"]] = tb
    return r, tgrid


def _grid_time(tgrid, k, b3):
    """Time of grid bin ``k``: its mean sample time, or its centre if the bin is not used."""
    v = tgrid[k]
    return v if np.isfinite(v) else b3["t0"] + (k + 0.5) * b3["width"]


def apart_from_instruments(transitions, instrument_steps, tb, x, b3, fixed_steps=(), hb=None):
    """Cut detected transitions back so that a real change beside an instrument step stays apart from it.

    A detected transition spans its run of flagged 30 s changes, and the
    120 s window can stretch the run a minute or more beyond its
    strongest change. Where a transition would merge with an instrument
    step (no 10 s bin between their pads, merge_transitions), it is cut
    back towards its strongest change, only as far as a 10 s bin then
    separates the two. If even its strongest change cannot be separated
    (it is the instrument step seen in the 30 s change beside the one
    that straddles it, as for a step marked a few seconds late), it is
    left as it is, merges, and goes into the baselines with the
    instrument step.

    Args:
        transitions: Detected transitions after the edge rule, ``(start,
            end)`` in seconds.
        instrument_steps: Times in seconds of the instrument steps.
        tb: Times of the 10 s bins in seconds.
        x: The 8 baseline parameters of the changes fit.
        b3: 30 s bins from bin_channels.
        fixed_steps: Times in seconds of the gap and instrument steps.
        hb: Control step at each fixed step from the changes fit (log
            units).

    Returns:
        The transitions, cut where needed, in time order.
    """
    if not len(instrument_steps) or not len(transitions):
        return list(transitions)
    r, tgrid = _change_grid(x, b3, fixed_steps, hb)
    fin = np.isfinite(r)
    med = np.median(r[fin])
    times = np.array([_grid_time(tgrid, k, b3) for k in range(tgrid.size)])

    def apart(lo, hi):
        return bool(np.any((tb > lo + TRANSITION_PAD_S) & (tb < hi - TRANSITION_PAD_S)))

    out = []
    for a, b in transitions:
        # changes of the transition: between grid bins k and k + 1, both within it
        ks = [k for k in np.flatnonzero(fin) if times[k] >= a - 1e-9 and times[k + 1] <= b + 1e-9]
        if not ks:
            out.append((a, b))
            continue
        top = max(ks, key=lambda k: abs(r[k] - med))
        for s in sorted(instrument_steps):
            if (s > b and apart(b, s)) or (s < a and apart(s, a)):
                continue
            if s >= times[top + 1]:
                ends = [times[k + 1] for k in range(top, r.size) if times[k + 1] <= b + 1e-9 and apart(times[k + 1], s)]
                b = max(ends) if ends else b
            elif s <= times[top]:
                starts = [times[k] for k in range(top + 1) if times[k] >= a - 1e-9 and apart(s, times[k])]
                a = min(starts) if starts else a
        out.append((float(a), float(b)))
    return sorted(out)


def fit_steps_levels(x_start, bounds, b10, transitions, fixed_steps=()):
    """Levels fit: least squares on the 10 s log-ratio levels with a free step after each transition.

    Each fixed step also counts as a transition of zero length (free
    ratio step, bins within 15 s left out) unless it lies in a detected
    one. The control level is fitted with a soft-L1 loss, with a free
    step at each fixed step; steps that the bins cannot tell apart share
    one, at the first of them (distinct_steps).

    Args:
        x_start: Starting values of the 8 baseline parameters.
        bounds: Their bounds, shape ``(8, 2)``.
        b10: 10 s bins from bin_channels.
        transitions: Detected transitions, ``(start, end)`` in seconds.
        fixed_steps: Times in seconds of the gap and instrument steps.

    Returns:
        ``x`` (8), the cost, the ``least_squares`` result and the fitted
        steps in log units: ``h`` (ratio, one per transition of
        merge_transitions, fixed steps included, in time order; NaN
        where fewer than two kept bins follow) and ``hb`` (control, one
        per fixed step; 0 for a step that shares that of an earlier one).
    """
    tb, t0 = b10["t"], b10["t0"]
    transitions = merge_transitions(tb, transitions, fixed_steps)
    keep = np.ones(tb.size, bool)
    for a, b in transitions:
        keep &= ~((tb >= a - TRANSITION_PAD_S) & (tb <= b + TRANSITION_PAD_S))
    H = np.array([(tb > b + TRANSITION_PAD_S).astype(float) for _, b in transitions]).reshape(len(transitions), tb.size)
    # a step with fewer than two kept bins after it (a transition at the end) cannot be fitted: its
    # bins stay left out, but it gets no step (h reported as NaN)
    ident = H[:, keep].sum(axis=1) >= 2
    H = H[ident]
    Hf = step_matrix(tb, fixed_steps)
    rows, first = distinct_steps(Hf)
    Hf = Hf[rows]
    nh, nf = int(ident.sum()), len(rows)

    def res(q):
        xa, xb, c, h, hb = q[:4], q[4:8], q[8:10], q[10:10 + nh], q[10 + nh:]
        pa, pb = log_base(xa, tb, t0), log_base(xb, tb, t0)
        if nf:
            pb = pb + hb @ Hf
        ratio = (b10["la"] - b10["lb"]) - (pa - pb + c[0] + h @ H)
        return np.concatenate([ratio[keep], soft_l1(b10["lb"] - (pb + c[1]))])

    xa0, xb0 = np.asarray(x_start[:4], float), np.asarray(x_start[4:8], float)
    c0 = _offsets(xa0, xb0, b10)
    B = np.asarray(bounds, float)
    lo = np.concatenate([B[:8, 0], np.full(2 + nh + nf, -np.inf)])
    hi = np.concatenate([B[:8, 1], np.full(2 + nh + nf, np.inf)])
    p0 = np.clip(np.concatenate([xa0, xb0, c0, np.zeros(nh + nf)]), lo, hi)
    r = least_squares(res, p0, bounds=(lo, hi), x_scale="jac", max_nfev=5000)
    h = np.full(len(transitions), np.nan)
    h[ident] = r.x[10:10 + nh]
    return r.x[:8], float(r.cost), r, h, _per_step(r.x[10 + nh:], first)


def merge_transitions(tb, transitions, fixed_steps=()):
    """Transitions of the levels fit: detected ones plus one per fixed step.

    A zero-length transition is added at each fixed step that is not
    inside a detected one; consecutive transitions with no 10 s bin left
    between them (their steps could not be told apart) are merged into
    one.

    Args:
        tb: Times of the 10 s bins in seconds.
        transitions: Detected transitions, ``(start, end)`` in seconds.
        fixed_steps: Times in seconds of the gap and instrument steps.

    Returns:
        A list of ``(start, end)`` in seconds, in time order.
    """
    tr = sorted(list(transitions) + [(s, s) for s in fixed_steps if not any(a <= s <= b for a, b in transitions)])
    out = []
    for a, b in tr:
        if out and not np.any((tb > out[-1][1] + TRANSITION_PAD_S) & (tb < a - TRANSITION_PAD_S)):
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _holds(entry, s):
    """Whether the transition ``entry`` (``(start, end)``) holds the time ``s``."""
    return entry[0] - 1e-9 <= s <= entry[1] + 1e-9


def edge_rule(transitions, tb, min_s=EDGE_S):
    """Drop or merge detected transitions that leave too few level bins beside them.

    A transition with less than ``min_s`` of 10 s bins between it (with
    its pad) and the start or the end of the recording is dropped: its
    step would have no data on one side, and the bins it excludes would
    leave the fast components unconstrained. Two transitions with less
    than ``min_s`` of bins between them are merged into one.

    Args:
        transitions: Detected transitions, ``(start, end)`` in seconds.
        tb: Times of the 10 s bins in seconds.
        min_s: Seconds of bins needed beside a transition.

    Returns:
        The transitions that remain, in time order, and the number
        dropped or merged.
    """
    need, pad, n = int(round(min_s / BIN_S)), TRANSITION_PAD_S, 0
    tr = sorted((float(a), float(b)) for a, b in transitions)
    while tr:
        if (tb < tr[0][0] - pad).sum() < need:
            tr, n = tr[1:], n + 1
        elif (tb > tr[-1][1] + pad).sum() < need:
            tr, n = tr[:-1], n + 1
        else:
            j = next((i for i in range(len(tr) - 1)
                      if ((tb > tr[i][1] + pad) & (tb < tr[i + 1][0] - pad)).sum() < need), None)
            if j is None:
                break
            tr, n = tr[:j] + [(tr[j][0], tr[j + 1][1])] + tr[j + 2:], n + 1
    return tr, n


def random_starts(bounds, n, rng):
    """Random starting points of the 8 baseline parameters.

    Per channel both amplitudes are uniform on 0 to a fifth of their
    upper bound, and both time constants log-uniform within their
    bounds.

    Args:
        bounds: Bounds of the 8 parameters, shape ``(8, 2)``.
        n: Number of starting points.
        rng: A ``numpy.random.Generator``; it is advanced by the draws.

    Returns:
        A list of ``n`` arrays of 8 parameters.
    """
    B = np.asarray(bounds, float)
    out = []
    for _ in range(n):
        x = np.empty(8)
        for c in (0, 4):
            amp = B[c, 1] / 10.0
            x[c:c + 2] = rng.uniform(0, 2 * amp, 2)
            x[c + 2] = np.exp(rng.uniform(np.log(B[c + 2, 0]), np.log(B[c + 2, 1])))
            x[c + 3] = np.exp(rng.uniform(np.log(B[c + 3, 0]), np.log(B[c + 3, 1])))
        out.append(np.clip(x, B[:8, 0], B[:8, 1]))
    return out


def starting_point(t, Fa, Fb):
    """Starting point and bounds of the step-aware fit.

    Each channel gets a double exponential through all its samples
    (``behapy.fp.baseline.fit_dblexp``), clipped into the bounds.

    Args:
        t: Time of each sample in seconds. The time constants are
            bounded by ``max(t)`` and ``2 max(t)``, the largest time
            value as given, not the duration.
        Fa: Sensor samples, positive; NaN marks a rejected sample.
        Fb: Control samples, positive; NaN marks a rejected sample.

    Returns:
        ``x0``: 8 parameters, ``(a1, a2, tau_base, tau_offset)`` of the
        sensor baseline then of the control baseline; ``bounds``: array
        of shape ``(8, 2)``. Amplitudes are bounded by 0 and
        ``10 (max(F) / min(F) - 1)``, ``tau_base`` by 10 s and
        ``max(t)``, ``tau_offset`` by 100 s and ``2 max(t)``.
    """
    t, Fa, Fb = (np.asarray(v, float) for v in (t, Fa, Fb))
    t_max = t.max()

    def channel_bounds(F):
        v = F[~np.isnan(F)]
        am = 10 * (v.max() / v.min() - 1)
        return [(0.0, am), (0.0, am), (10.0, t_max), (100.0, 2 * t_max)]

    bounds = np.asarray(channel_bounds(Fa) + channel_bounds(Fb), float)
    a, b = fit_dblexp(t, Fa), fit_dblexp(t, Fb)
    x0 = [a[0], a[1], min(max(a[2], 10.0), t_max), min(max(a[3], 100.0), 2 * t_max),
          b[0], b[1], min(max(b[2], 10.0), t_max), min(max(b[3], 100.0), 2 * t_max)]
    return np.clip(np.array(x0, float), bounds[:, 0], bounds[:, 1]), bounds


def find_gaps(t, Fa, Fb):
    """Rejected intervals between the first and last valid sample.

    Returns:
        A list of ``(last valid time before, first valid time after)``
        in seconds.
    """
    t = np.asarray(t, float)
    valid = np.isfinite(Fa) & np.isfinite(Fb)
    ii = np.flatnonzero(valid)
    jumps = np.flatnonzero(np.diff(ii) > 1)
    return [(float(t[ii[j]]), float(t[ii[j + 1]])) for j in jumps]


def merged_gap_parts(t, Fa, Fb, min_valid_s=2 * BIN_S):
    """The gaps of find_gaps, grouped as merged_gaps merges them.

    Returns:
        One list of ``(last valid time before, first valid time after)``
        per merged gap, its parts in time order.
    """
    out = []
    for a, b in find_gaps(t, Fa, Fb):
        if out and a - out[-1][-1][1] < min_valid_s:
            out[-1].append((a, b))
        else:
            out.append([(a, b)])
    return out


def merged_gaps(t, Fa, Fb, min_valid_s=2 * BIN_S):
    """find_gaps with gaps merged when less than ``min_valid_s`` seconds of data lie between them.

    A sliver of valid samples inside an exclusion cannot pin a baseline
    step on either side.
    """
    return [(parts[0][0], parts[-1][1]) for parts in merged_gap_parts(t, Fa, Fb, min_valid_s)]


def _touches(start, end, a, b):
    """Whether the marked interval ``start`` to ``end`` touches the gap ``a`` to ``b`` (within MARK_TOLERANCE_S)."""
    return start <= b + MARK_TOLERANCE_S and end >= a - MARK_TOLERANCE_S


def _step_place(parts, marks, kind, by_mark, unmarked):
    """Where the step of a merged gap goes: ``(time, start, end)`` in seconds.

    The step lies at the midpoint of one rejected part of the gap, never
    in the data between the parts, which would then take the baseline
    of the wrong side: when a mark gave the gap its kind (``by_mark``),
    the longest part that a mark of that kind touches; otherwise the
    longest of ``unmarked``, the parts that count as the kind of the
    config, or the longest part when there are none. A gap marked only
    by an interval of no length in the data between its parts has its
    step at that mark (``start == end``), as an interval marked
    ``"instrument"`` that touches no gap does.
    """
    if by_mark:
        hit = [p for p in parts if any(k == kind and _touches(s, e, *p) for s, e, k in marks)]
    else:
        hit = unmarked or parts
    if hit:
        start, end = max(hit, key=lambda p: p[1] - p[0])
        return 0.5 * (start + end), start, end
    a, b = parts[0][0], parts[-1][1]
    s, e, _ = max((m for m in marks if m[2] == kind and _touches(m[0], m[1], a, b)), key=lambda m: m[1] - m[0])
    m = min(max(0.5 * (s + e), a), b)
    return m, m, m


def check_interval_steps(interval_steps) -> list:
    """The marked intervals of a fit, checked: a list of ``(start, end, kind)``.

    Args:
        interval_steps: ``(start, end, kind)`` per marked interval: times
            in seconds with ``start <= end``, and ``kind`` one of
            GAP_STEP_KINDS.

    Raises:
        ValueError: For an entry that is not of that form.
    """
    out = []
    for entry in interval_steps:
        try:
            start, end, kind = entry
            start, end = float(start), float(end)
        except (TypeError, ValueError):
            raise ValueError(
                f"A marked interval is (start, end, kind) with times in seconds, not {entry!r}."
            ) from None
        if not (math.isfinite(start) and math.isfinite(end) and start <= end):
            raise ValueError(
                f"A marked interval needs finite times with start <= end, not {entry!r}."
            )
        if kind not in GAP_STEP_KINDS:
            raise ValueError(
                f"The kind of the marked interval {start:g} to {end:g} s is {kind!r}; it must be one "
                f"of {', '.join(map(repr, GAP_STEP_KINDS))}."
            )
        out.append((start, end, kind))
    return out


def interval_steps_for(t, Fa, Fb, gap_step_s=GAP_STEP_S, gap_step_kind=GAP_STEP_KINDS[0], interval_steps=(),
                       min_side_s=2 * BIN_S):
    """The steps given to rejected intervals, and the kind of each.

    The gaps of ``merged_gaps`` (rejected intervals between the first
    and last valid sample, those with less than ``min_side_s`` of data
    between them merged) are taken in turn. A gap that a marked interval
    touches (within MARK_TOLERANCE_S) takes the mark; with both kinds
    among its marks it is ``"instrument"``. A rejected part of a merged
    gap that no mark touches and that is at least ``gap_step_s`` long,
    so that it would have a step of its own, counts as
    ``gap_step_kind``: with ``"instrument"``, it makes the gap
    ``"instrument"`` beside a part marked ``"keep"``. Then:

    - marked ``"instrument"``, or holding such a part when
      ``gap_step_kind`` is ``"instrument"``: an instrument step,
      whatever the length of the gap;
    - marked ``"keep"``, or not marked: a step if the gap is at least
      ``gap_step_s`` long, of the marked kind or else ``gap_step_kind``;
      none for a shorter gap;
    - no step for a gap with less than ``min_side_s`` of valid data on
      either side, which could not identify it (a marked one is named in
      a warning).

    The step of a gap of several rejected parts lies at the midpoint of
    one of them, not in the data between them (``_step_place``): the
    longest part that a mark of the gap's kind touches when a mark gave
    the kind, else the longest unmarked part that counts as
    ``gap_step_kind``, else the longest part. Marked ``"keep"`` and
    ``"instrument"``, it is in the part marked ``"instrument"``; marked
    ``"keep"`` beside an unmarked part of ``gap_step_s`` or more, with
    the default ``gap_step_kind``, it is an instrument step in the
    unmarked part.

    An interval marked ``"instrument"`` that touches no gap is an
    instrument step at its midpoint, when that lies between the first
    and the last valid sample (a known change of the instrument where
    nothing was rejected); otherwise it is passed over with a warning.
    Marks ``"keep"`` that touch no gap give nothing.

    Args:
        t: Time of each sample in seconds.
        Fa: Sensor samples; NaN marks a rejected sample.
        Fb: Control samples; NaN marks a rejected sample.
        gap_step_s: Shortest gap in seconds that gets a step when it is
            not marked ``"instrument"``; None or 0 for none.
        gap_step_kind: The kind of the step of a gap that is not marked.
        interval_steps: The marked intervals, ``(start, end, kind)``
            (check_interval_steps).
        min_side_s: Seconds of valid data needed on each side of a gap.

    Returns:
        One dict per step, in time order: ``time`` (the midpoint of the
        rejected part that holds it, s), ``start`` and ``end`` (the last
        valid sample before that part and the first after it, s; both
        ``time`` for a step where nothing was rejected), ``kind`` and
        ``marked`` (whether a mark gave the kind, not the config).
    """
    t = np.asarray(t, float)
    valid = np.isfinite(Fa) & np.isfinite(Fb)
    dt = float(np.median(np.diff(t)))
    marks = check_interval_steps(interval_steps)
    used = [False] * len(marks)
    out = []
    for parts in merged_gap_parts(t, Fa, Fb):
        a, b = parts[0][0], parts[-1][1]
        kinds = set()
        for i, (s, e, k) in enumerate(marks):
            if _touches(s, e, a, b):
                used[i] = True
                kinds.add(k)
        marked = next((k for k in GAP_STEP_KINDS if k in kinds), None)
        # an unmarked part long enough for a step of its own counts as gap_step_kind
        unmarked = [p for p in parts if gap_step_s and p[1] - p[0] >= gap_step_s
                    and not any(_touches(s, e, *p) for s, e, _ in marks)]
        if marked == "instrument" or (unmarked and gap_step_kind == "instrument"):
            kind = "instrument"
        elif gap_step_s and b - a >= gap_step_s:
            kind = marked or gap_step_kind
        else:
            continue
        by_mark = marked == kind
        before, after = valid[t <= a].sum() * dt, valid[t >= b].sum() * dt
        if before < min_side_s or after < min_side_s:
            if marked is not None:
                logger.warning(
                    f"The rejected interval from {a:.1f} to {b:.1f} s, marked {marked!r}, has less than "
                    f"{min_side_s:.0f} s of data on one side, and gets no step."
                )
            continue
        time, start, end = _step_place(parts, marks, kind, by_mark, unmarked)
        out.append({"time": time, "start": start, "end": end, "kind": kind, "marked": by_mark})
    tv = t[valid]
    for (s, e, k), hit in zip(marks, used):
        if hit or k != "instrument":
            continue
        m = 0.5 * (s + e)
        if not (tv.size and tv[0] < m < tv[-1]):
            logger.warning(
                f"The interval from {s:g} to {e:g} s, marked 'instrument', lies outside the valid samples "
                "and gets no step."
            )
            continue
        out.append({"time": m, "start": m, "end": m, "kind": k, "marked": True})
    return sorted(out, key=lambda g: g["time"])


def fit_baselines(t, Fa, Fb, fs=None, interval_steps=(), x0=None, bounds=None, gap_step_s=GAP_STEP_S,
                  ref_rule="first", min_ref_s=MIN_REF_S, reference_window=None, min_step=MIN_STEP,
                  n_starts=N_STARTS, seed=0, gap_step_kind=GAP_STEP_KINDS[0]):
    """Step-aware baselines of one recording.

    The order of the fit: changes fit from all starts; find_transitions;
    edge_rule; apart_from_instruments; levels fit from all starts; then, while a detected
    transition has a step below ``min_step``, those transitions are
    removed and the levels are fitted again from all starts (MAX_PRUNE
    passes at most). A detected transition merged with a fixed step is
    not pruned.

    The random starts come from one generator,
    ``numpy.random.default_rng(seed)``, per call. Every multi-start fit
    draws ``n_starts - 1`` new starts from it (``random_starts``): first
    the changes fit, then each levels fit in turn. The changes fit runs
    from ``x0`` and its draws, each levels fit from the solution of the
    changes fit and its draws, and the first solution of lowest cost is
    kept. With ``n_starts=1`` nothing is drawn.

    Args:
        t: Time of each sample in seconds.
        Fa: Sensor samples; NaN marks a rejected sample.
        Fb: Control samples; NaN marks a rejected sample.
        fs: Not used; kept so that calls written for the reference code
            still work.
        interval_steps: Rejected intervals marked with the kind of their
            step, ``(start, end, kind)`` (interval_steps_for).
        x0: Starting values of the 8 baseline parameters; from
            starting_point when ``x0`` or ``bounds`` is None.
        bounds: Their bounds, shape ``(8, 2)``.
        gap_step_s: Rejected intervals of at least this many seconds get
            a free step; None or 0 for none but those marked
            ``"instrument"``.
        ref_rule: Rule of the zero level, see reference_level.
        min_ref_s: Seconds of kept bins a reference segment needs.
        reference_window: ``(start, end)`` in seconds of a reference
            given by the user; None for ``ref_rule``.
        min_step: Detected transitions whose fitted step is smaller than
            this fraction (``abs(expm1(h)) < min_step``) and that hold
            no fixed step are pruned; None or 0 for no pruning.
        n_starts: Starts of the changes fit and of every levels fit.
        seed: Seed of the generator of the random starts.
        gap_step_kind: The kind of the step of a rejected interval that
            is not marked, one of GAP_STEP_KINDS.

    Returns:
        ``x``: the 8 baseline parameters (``a1, a2, b1, b2`` of sensor
        and control; time from ``t[0]``).

        ``transitions``: the detected transitions after the edge rule,
        apart_from_instruments and pruning, a list of ``(start, end)`` in seconds.

        ``diagnostics``: a dict with the solution of the changes fit
        (``x_deriv``, ``stage1_cost``), the spread ``dscale``, the
        transitions of the levels fit (``transitions_with_fixed``) with
        their ratio steps ``h`` and the control steps ``hb`` at
        ``fixed_steps`` (log units), the times of the
        ``instrument_steps`` and of the kept ``gap_steps`` (s), the
        ``interval_steps`` (interval_steps_for), ``cost``, ``status`` and ``nfev`` of the last
        levels fit, the ``gaps`` in the bins with their residual level
        jump, the offsets ``c_ratio`` and ``c_control``, the 10 s bins
        ``b10``, ``n_detected``, ``n_edge`` (dropped or merged by the
        edge rule), ``pruned`` (list of ``(start, end, step)``, the step
        as a fraction), the ``segments`` between the steps that move the
        zero level and the ``reference`` of the zero level.

    Raises:
        ValueError: If fewer than MIN_CHANGES changes between adjacent
            30 s bins are left once rejected intervals and fixed steps
            are taken out, the changes have no spread, or a marked
            interval or ``gap_step_kind`` is not valid.
    """
    t = np.asarray(t, float)
    if x0 is None or bounds is None:
        g0, gb = starting_point(t, Fa, Fb)
        x0 = g0 if x0 is None else x0
        bounds = gb if bounds is None else bounds
    if gap_step_kind not in GAP_STEP_KINDS:
        raise ValueError(
            f"gap_step_kind must be one of {', '.join(map(repr, GAP_STEP_KINDS))}, not {gap_step_kind!r}."
        )
    steps_at = interval_steps_for(t, Fa, Fb, gap_step_s, gap_step_kind, interval_steps)
    instrument = tuple(g["time"] for g in steps_at if g["kind"] == "instrument")
    gap_steps = tuple(g["time"] for g in steps_at if g["kind"] == "keep")
    fixed_steps = tuple(sorted(instrument + gap_steps))
    b10 = bin_channels(t, Fa, Fb, BIN_S)
    b3 = bin_channels(t, Fa, Fb, DERIV_BIN_S)
    ok = adjacent(b3, fixed_steps)
    if ok.sum() < MIN_CHANGES:
        raise ValueError(
            f"The joint fit needs at least {MIN_CHANGES} changes between adjacent {DERIV_BIN_S:.0f} s bins that "
            f"no rejected interval or step interrupts, and this recording has {int(ok.sum())} "
            f"({b3['t'].size} usable {DERIV_BIN_S:.0f} s bins; steps at "
            f"{', '.join(f'{s:g}' for s in fixed_steps) or 'none'} s). Reject less of it, "
            "or use the sequential or debleach method."
        )
    dr = np.diff(b3["la"] - b3["lb"])[ok]
    dscale = robust_spread(dr)
    if not dscale > 0:
        raise ValueError(
            f"The changes of the log ratio between adjacent {DERIV_BIN_S:.0f} s bins have no spread "
            f"({int(ok.sum())} changes), so the joint fit cannot weigh them. Use the sequential or debleach method."
        )
    rng = np.random.default_rng(seed)
    extra = (lambda: random_starts(bounds, n_starts - 1, rng)) if n_starts > 1 else (lambda: [])
    fits = [fit_changes(xs, bounds, b3, dscale, fixed_steps) for xs in [x0] + extra()]
    x_deriv, cost_d, r_d = fits[int(np.argmin([f[1] for f in fits]))]
    hb_d = _per_step(r_d.x[10:], distinct_steps(step_matrix(b3["t"], fixed_steps))[1])
    trans = find_transitions(x_deriv, b3, dscale, fixed_steps, hb_d)
    n_detected, pruned = len(trans), []
    trans, n_edge = edge_rule(trans, b10["t"], EDGE_S)
    trans = apart_from_instruments(trans, instrument, b10["t"], x_deriv, b3, fixed_steps, hb_d)

    def levels(tr):
        fits = [fit_steps_levels(xs, bounds, b10, tr, fixed_steps) for xs in [x_deriv] + extra()]
        return fits[int(np.argmin([f[1] for f in fits]))]

    x, cost, r, h, hb = levels(trans)
    if min_step:
        for _ in range(MAX_PRUNE):
            small = [(a, b, float(np.expm1(hk))) for (a, b), hk in zip(merge_transitions(b10["t"], trans, fixed_steps), h)
                     if a < b and not any(a - 1e-9 <= s <= b + 1e-9 for s in fixed_steps) and np.isfinite(hk)
                     and abs(np.expm1(hk)) < min_step]
            if not small:
                break
            trans = [tr for tr in trans if not any(a - 1e-9 <= tr[0] and tr[1] <= b + 1e-9 for a, b, _ in small)]
            pruned += small
            x, cost, r, h, hb = levels(trans)
    trans_all = merge_transitions(b10["t"], trans, fixed_steps)
    diag = {"transitions_with_fixed": trans_all, "fixed_steps": fixed_steps, "instrument_steps": instrument,
            "gap_steps": gap_steps, "interval_steps": steps_at, "x_deriv": x_deriv, "dscale": float(dscale),
            "h": h, "hb": hb, "cost": cost,
            "status": int(r.status), "nfev": int(r.nfev), "n_bins10": int(b10["t"].size),
            "n_changes30": int(ok.sum()), "gaps": level_gaps(x, b10, trans_all, h, fixed_steps, hb),
            "c_ratio": float(r.x[8]), "c_control": float(r.x[9]), "b10": b10,
            "n_detected": n_detected, "n_edge": n_edge, "pruned": pruned, "stage1_cost": float(cost_d)}
    diag["segments"] = segments(x, diag)
    diag["reference"] = reference_level(x, diag, ref_rule, min_ref_s, reference_window)
    return x, trans, diag


def level_gaps(x, b10, transitions, h, fixed_steps, hb, n=3):
    """Residual level jump across every gap in the 10 s bins.

    Returns:
        A list of ``(time of the last bin before, time of the next bin,
        jump)``: times in seconds, the jump the mean residual of the
        ``n`` bins after minus that of the ``n`` bins before (log units;
        positive when the level is higher after the gap).
    """
    tb = b10["t"]
    res = levels_residual(x, b10, transitions, h, fixed_steps, hb)
    out = []
    for j in np.flatnonzero(np.diff(b10["k"]) > 1):
        jump = np.mean(res[j + 1:j + 1 + n]) - np.mean(res[max(0, j + 1 - n):j + 1])
        out.append((float(tb[j]), float(tb[j + 1]), float(jump)))
    return out


def levels_residual(x, b10, transitions, h, fixed_steps=(), hb=()):
    """Residual of the levels fit in every 10 s bin, with its median removed (log units)."""
    tb, t0 = b10["t"], b10["t0"]
    pb = log_base(x[4:8], tb, t0)
    if len(fixed_steps):
        pb = pb + np.asarray(hb) @ step_matrix(tb, fixed_steps)
    r = (b10["la"] - b10["lb"]) - (log_base(x[:4], tb, t0) - pb)
    if len(transitions):
        H = np.array([(tb > b + TRANSITION_PAD_S).astype(float) for _, b in transitions])
        r = r - np.nan_to_num(np.asarray(h, float)) @ H
    return r - np.median(r)


# ---------------------------------------------------------------------------
# zero level of dF/F
# ---------------------------------------------------------------------------
def _in_baselines(diag):
    """Mask over transitions_with_fixed: True for the transitions that hold an instrument step, whose
    steps ``baselines`` puts into Pa and Pb as a whole (see baseline_steps)."""
    inst = diag["instrument_steps"]
    return np.array([any(_holds(e, s) for s in inst) for e in diag["transitions_with_fixed"]], bool)


def baseline_steps(diag):
    """The steps that ``baselines`` puts into Pa and Pb.

    Every transition of the levels fit that holds an instrument step
    (``_in_baselines``), detected transitions and kept steps in it
    included, goes into the baselines as a whole: at each fixed step in
    it Pb steps by that step's control step ``hb``, and Pa by the same,
    except at the first instrument step in it, where Pa steps by the
    fitted sensor step ``h`` of the transition less the control steps of
    the other fixed steps in it. Across the transition Pa therefore
    steps by ``h`` and Pb by the sum of the control steps. For a
    transition that holds one instrument step alone, Pa steps by ``h``
    and Pb by ``hb`` there. An ``h`` that is not fitted (NaN) counts as
    0.

    Args:
        diag: The diagnostics of fit_baselines.

    Returns:
        A list of ``(time, Pa step, Pb step)``: time in s, the steps in
        log units, in the order of the fixed steps.
    """
    fixed, hb = diag["fixed_steps"], diag["hb"]
    inst = diag["instrument_steps"]
    out = []
    for e, h, whole in zip(diag["transitions_with_fixed"], diag["h"], _in_baselines(diag)):
        if not whole:
            continue
        members = [i for i, s in enumerate(fixed) if _holds(e, s)]
        lead = next(i for i in members if fixed[i] in inst)
        rest = sum(hb[i] for i in members if i != lead)
        out += [(fixed[i], np.nan_to_num(h) - rest if i == lead else hb[i], hb[i]) for i in members]
    return out


def relative_steps(diag) -> dict:
    """The step that each instrument step takes out of dF/F.

    The step of the sensor relative to the control that ``baselines``
    puts into Pa and Pb at each instrument step (``baseline_steps``): the
    whole transition's for its first instrument step, 0 for the others
    in it. dF/F would have had this step there had the interval been
    marked ``"keep"``.

    Args:
        diag: The diagnostics of fit_baselines.

    Returns:
        Time of each instrument step (s) to the step as a fraction of the
        level, or None where the step of its transition is not fitted.
    """
    unfitted = [e for e, h, whole in zip(diag["transitions_with_fixed"], diag["h"], _in_baselines(diag))
                if whole and not np.isfinite(h)]
    out = {}
    for s, va, vb in baseline_steps(diag):
        if s not in diag["instrument_steps"]:
            continue
        if any(_holds(e, s) for e in unfitted):
            out[s] = None
        elif out.get(s, 0.0) is not None:
            out[s] = float(np.expm1(np.log1p(out.get(s, 0.0)) + va - vb))
    return out


def large_steps(diag, limit=LARGE_STEP) -> list:
    """The instrument steps that take more than ``limit`` out of dF/F.

    Returns:
        ``(time, step)`` in time order, ``step`` from relative_steps.
    """
    return [(s, v) for s, v in sorted(relative_steps(diag).items()) if v is not None and abs(v) > limit]


def _downstream_log_ratio(x, diag, tb):
    """log Pa - log Pb of ``baselines(x, t, diag)`` (unscaled, instrument steps included) at times tb."""
    t0 = diag["b10"]["t0"]
    pa, pb = log_base(x[:4], tb, t0), log_base(x[4:8], tb, t0)
    for s, va, vb in baseline_steps(diag):
        pb = pb + np.where(tb > s, vb, 0.0)
        pa = pa + np.where(tb > s, va, 0.0)
    return pa - pb


def bin_offsets(x, diag):
    """Offset of every 10 s bin from the downstream baselines.

    Returns:
        Per bin ``(la - lb) - (log Pa - log Pb)`` against the baselines
        of ``baselines`` (log units), and the kept mask of the levels
        fit (bins within TRANSITION_PAD_S of any transition, fixed steps
        included, left out). ``exp`` of the mean over the kept bins of a
        window is the zero level of that window.
    """
    b10 = diag["b10"]
    tb = b10["t"]
    keep = np.ones(tb.size, bool)
    for a, b in diag["transitions_with_fixed"]:
        keep &= ~((tb >= a - TRANSITION_PAD_S) & (tb <= b + TRANSITION_PAD_S))
    return (b10["la"] - b10["lb"]) - _downstream_log_ratio(x, diag, tb), keep


def segments(x, diag):
    """Segments between the steps that move the zero level, with their fitted log-ratio level.

    The levels fit is ``la - lb = pa - (pb + hb Hf) + c_ratio + h H``;
    ``baselines`` puts the transitions that hold an instrument step into
    Pa and Pb (baseline_steps), so against those baselines the log ratio
    is ``c_ratio + sum(h)`` over the detected transitions and ``h - hb``
    over the kept steps (whose control step is kept out of Pb and divided
    out by N downstream). Transitions that hold an instrument step
    therefore do not delimit segments and add nothing; their +-15 s bins
    are still left out.
    Unidentified steps (h NaN) count as 0.

    Args:
        x: The 8 baseline parameters.
        diag: The diagnostics of fit_baselines.

    Returns:
        One dict per segment: ``index``, ``start`` / ``end`` (end of the
        previous / start of the next delimiting transition, or the first
        / last bin edge; s), ``kept_s`` (seconds of kept bins),
        ``first_kept`` / ``last_kept`` (bin times, s), ``level``
        (fitted, log units) and ``level_bins`` (mean offset of its kept
        bins; equal to ``level`` at the least-squares solution, since
        every segment has a free level).
    """
    b10 = diag["b10"]
    tb = b10["t"]
    off, keep = bin_offsets(x, diag)
    trans = list(diag["transitions_with_fixed"])
    h = np.nan_to_num(np.asarray(diag["h"], float))
    inst = _in_baselines(diag)
    gap = [(s, v) for s, v in zip(diag["fixed_steps"], diag["hb"]) if s not in diag["instrument_steps"]]
    delim = [k for k in range(len(trans)) if not inst[k]]
    t_lo = b10["t0"] + b10["k"][0] * b10["width"]
    t_hi = b10["t0"] + (b10["k"][-1] + 1) * b10["width"]
    edges = [-np.inf] + [trans[k][1] + TRANSITION_PAD_S for k in delim] + [np.inf]
    level = float(diag["c_ratio"])
    out = []
    for j in range(len(delim) + 1):
        if j:
            a, b = trans[delim[j - 1]]
            level += h[delim[j - 1]] - sum(v for s, v in gap if a - 1e-9 <= s <= b + 1e-9)
        m = keep & (tb > edges[j]) & (tb <= edges[j + 1])
        out.append({"index": j, "start": float(t_lo if j == 0 else trans[delim[j - 1]][1]),
                    "end": float(t_hi if j == len(delim) else trans[delim[j]][0]),
                    "kept_s": float(m.sum() * BIN_S),
                    "first_kept": float(tb[m][0]) if m.any() else np.nan,
                    "last_kept": float(tb[m][-1]) if m.any() else np.nan,
                    "level": float(level), "level_bins": float(np.mean(off[m])) if m.any() else np.nan})
    return out


def reference_level(x, diag, rule="first", min_s=MIN_REF_S, window=None):
    """Reference (zero level) of dF/F: ``c_ref`` such that dF/F averages about 0 there.

    Args:
        x: The 8 baseline parameters.
        diag: The diagnostics of fit_baselines.
        rule: ``first``: the first segment (in time) with at least
            ``min_s`` of kept 10 s bins, else the segment with the most
            kept bins (``fallback``). ``window``: see ``window``.
        min_s: Seconds of kept bins below which a reference is ``short``.
        window: ``(start, end)`` in seconds on the recording's clock:
            the reference is the mean offset of the kept bins in the
            window, whichever segments they belong to; a reference given
            by the user, such as the period before the first injection.
            A ValueError is raised if no kept bin lies in the window.

    Returns:
        A dict with ``rule``, ``c_ref`` (log units), ``segment`` (index,
        or None for a window), ``start``, ``end`` (s), ``kept_s``,
        ``is_first``, ``fallback`` and ``short`` (fewer than ``min_s``
        kept seconds: the zero then carries more of the slow activity of
        the reference; it is still used).
    """
    segs = diag["segments"] if "segments" in diag else segments(x, diag)
    if window is not None or rule == "window":
        if window is None:
            raise ValueError("rule 'window' needs window=(t0, t1)")
        off, keep = bin_offsets(x, diag)
        tb = diag["b10"]["t"]
        m = keep & (tb >= window[0]) & (tb <= window[1])
        if not m.any():
            raise ValueError(
                f"No kept 10 s bin in the reference window {tuple(window)}. The window must hold data that is "
                "not rejected and not within 15 s of a transition or a step at a rejected interval."
            )
        kept_s = float(m.sum() * BIN_S)
        return {"rule": "window", "c_ref": float(np.mean(off[m])), "segment": None, "start": float(window[0]),
                "end": float(window[1]), "kept_s": kept_s, "is_first": False, "fallback": False,
                "short": kept_s < min_s}
    kept = np.array([s["kept_s"] for s in segs])
    if rule != "first":
        raise ValueError(f"unknown reference rule {rule!r}")
    ok = np.flatnonzero(kept >= min_s)
    j = int(ok[0]) if ok.size else int(np.argmax(kept))
    fallback = not ok.size
    s = segs[j]
    return {"rule": rule, "c_ref": s["level"], "segment": j, "start": s["start"], "end": s["end"],
            "kept_s": s["kept_s"], "is_first": j == 0, "fallback": fallback, "short": s["kept_s"] < min_s}


# ---------------------------------------------------------------------------
# baselines on the samples
# ---------------------------------------------------------------------------
def baselines(x, t, diag=None):
    """Unscaled baselines Pa, Pb (1 + double exponential) on the samples t.

    With ``diag`` from fit_baselines: Pb times ``exp(hb)`` and Pa times
    ``exp(h)`` after every instrument step (kept steps stay out of both
    baselines; see the module docstring). The ratio term is ``la - lb``
    against ``pa - (pb + hb) + h``, and ``lb`` follows ``pb + hb``, so
    the sensor level steps by ``h``. What the levels fit merges with an
    instrument step, detected transitions included, goes in with it
    (baseline_steps).

    Args:
        x: The 8 baseline parameters.
        t: Time of each sample in seconds; the decay is measured from
            ``t[0]``.
        diag: The diagnostics of fit_baselines, or None for the plain
            double exponentials.

    Returns:
        ``Pa`` and ``Pb``, one value per sample.
    """
    t = np.asarray(t, float)
    Pa = 1.0 + np.expm1(log_base(x[:4], t, t[0]))
    Pb = 1.0 + np.expm1(log_base(x[4:8], t, t[0]))
    if diag is None:
        return Pa, Pb
    for s, va, vb in baseline_steps(diag):
        Pb = Pb * np.where(t > s, np.exp(vb), 1.0)
        Pa = Pa * np.where(t > s, np.exp(va), 1.0)
    return Pa, Pb
