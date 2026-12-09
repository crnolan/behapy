"""Unit tests of behapy.templates.solvers against small dense reference implementations.

The test against the dense functions of behapy.events (removed in 0.9.0) went with those
functions.
"""
import numpy as np
import pandas as pd
import pytest

from behapy import templates
from behapy.templates import solvers as TS

FS = 10.0
WINDOW = (-1.0, 3.0)
LEVELS = ("subject", "session")
OFFSETS = np.arange(*np.round(np.array(WINDOW) * FS).astype(int))
L = OFFSETS.size


def kernel(off, kind):
    t = off / FS
    tp, order = (0.5, 2.0) if kind == "a" else (0.8, 3.0)
    x = np.clip(t, 0, None) / tp
    return np.where(t >= 0, x ** order * np.exp(order * (1 - x)), 0.0)


def make_recording(rng, duration=600.0, rate=0.5, offset=0.0, noise=0.1, amp_sd=0.0):
    n = int(duration * FS)
    na = rng.poisson(rate * duration)
    nb = rng.poisson(0.3 * rate * duration)
    on = np.r_[rng.uniform(0.5, duration - 0.5, na), rng.uniform(0.5, duration - 0.5, nb)]
    on = np.round(on * FS) / FS + rng.uniform(-0.3, 0.3, on.size) / FS  # jitter within a sample
    kind = np.array(["a"] * na + ["b"] * nb)
    # At most one event of a type per sample (duplicates are tested separately).
    first = ~pd.DataFrame({"s": np.rint(on * FS), "k": kind}).duplicated().to_numpy()
    on, kind = on[first], kind[first]
    o = np.argsort(on, kind="stable")
    on, kind = on[o], kind[o]
    amp = np.exp(rng.normal(0, amp_sd, on.size))
    y = np.full(n, offset) + noise * rng.standard_normal(n)
    for t0, k, a in zip(on, kind, amp):
        s = int(round(t0 * FS))
        idx = s + OFFSETS
        m = (idx >= 0) & (idx < n)
        y[idx[m]] += a * kernel(OFFSETS[m], k)
    return y, on, kind, amp


def to_frames(recs):
    datas, evs = {}, {}
    for key, (y, on, kind) in recs.items():
        t = pd.to_timedelta(np.arange(y.size) / FS, unit="s")
        datas[key] = pd.DataFrame({"y": y}, index=pd.Index(t, name="time"))
        evs[key] = pd.DataFrame({"event_id": kind}, index=pd.Index(pd.to_timedelta(on, unit="s"), name="onset"))
    data = pd.concat(datas, names=LEVELS)
    data.attrs["fs"] = FS
    events = pd.concat(evs, names=LEVELS)
    return data, events


@pytest.fixture(scope="module")
def recordings():
    rng = np.random.default_rng(3)
    recs, amps = {}, {}
    for sub in ("s1", "s2"):
        for ses in ("1", "2"):
            y, on, kind, amp = make_recording(rng, offset=0.3 if sub == "s2" else 0.0, amp_sd=0.3)
            recs[(sub, ses)] = (y, on, kind)
            amps[(sub, ses)] = amp
    return recs, amps


# --------------------------------------------------------------------------------------------
# Dense references
# --------------------------------------------------------------------------------------------


def dense_design(n, on, kind, types, w=None):
    X = np.zeros((n, len(types) * L))
    s = np.rint(on * FS).astype(int)
    w = np.ones(on.size) if w is None else w
    for si, k, wi in zip(s, kind, w):
        if k not in types or si < 0 or si >= n:
            continue
        e = types.index(k)
        idx = si + OFFSETS
        m = (idx >= 0) & (idx < n)
        X[idx[m], e * L + np.flatnonzero(m)] += wi
    return X


def dense_templates(recs, types, intercept, min_events=10, weights=None):
    """Pooled dense fit; per-recording intercept columns when intercept is True."""
    Xs, ys, Cs = [], [], []
    keys = list(recs)
    for r, key in enumerate(keys):
        y, on, kind = recs[key]
        X = dense_design(y.size, on, kind, types, None if weights is None else weights[key])
        ok = np.isfinite(y)
        rows = ok if intercept else ok & (X != 0).any(axis=1)
        Xs.append(X[rows])
        ys.append(y[rows])
        c = np.zeros((rows.sum(), len(keys)))
        c[:, r] = 1
        Cs.append(c)
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    keep = (X != 0).sum(axis=0) > min_events
    D = np.hstack([X[:, keep], np.vstack(Cs)]) if intercept else X[:, keep]
    beta = np.linalg.lstsq(D, y, rcond=None)[0]
    full = np.full(X.shape[1], np.nan)
    full[keep] = beta[: keep.sum()]
    return full.reshape(len(types), L), (beta[keep.sum():] if intercept else None)


def as_array(tpl, types, prefix=()):
    out = np.full((len(types), L), np.nan)
    for e, k in enumerate(types):
        key = prefix + (k,) if prefix else k
        if key not in tpl.index.droplevel(-1):
            continue
        s = tpl.loc[key]
        j = np.rint(s.index.to_numpy() * FS).astype(int) - OFFSETS[0]
        out[e, j] = s.to_numpy()
    return out


# --------------------------------------------------------------------------------------------
# Level 1
# --------------------------------------------------------------------------------------------


def test_statistics_match_dense(recordings):
    recs, amps = recordings
    rng = np.random.default_rng(0)
    key = ("s1", "1")
    y, on, kind = recs[key]
    y = y.copy()
    y[rng.choice(y.size, 300, replace=False)] = np.nan          # NaN samples
    on = np.r_[on, on[:5], [700.0, -5.0]]                     # duplicates; two events outside
    kind = np.r_[kind, kind[:5], ["a", "b"]]
    o = np.argsort(on, kind="stable")
    on, kind = on[o], kind[o]
    w = rng.lognormal(0, 0.3, on.size)
    reject = np.ones(y.size, bool)
    reject[1000:1100] = False                                  # rejected samples
    data, events = to_frames({key: (y, on, kind)})
    wser = pd.Series(w, index=events.index)
    valid = pd.Series(reject, index=data.index)
    st = TS.template_statistics(data, events, WINDOW, event_scales=wser, valid=valid, chunk_size=97)
    types = ["a", "b"]
    X = dense_design(y.size, on, kind, types, w)
    ok = np.isfinite(y) & reject
    Xo = X[ok]
    yo = y[ok]
    A_ref = np.block([[Xo.T @ Xo, Xo.sum(0)[:, None]], [Xo.sum(0)[None, :], np.array([[ok.sum()]])]])
    np.testing.assert_allclose(st.A[0], A_ref, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(st.b[0], np.r_[Xo.T @ yo, yo.sum()], rtol=1e-12, atol=1e-10)
    assert st.yy[0] == pytest.approx(yo @ yo, rel=1e-12)
    inw = (Xo != 0).any(axis=1)
    assert st.n_in_window[0] == inw.sum()
    assert st.yy_in_window[0] == pytest.approx(yo[inw] @ yo[inw], rel=1e-12)
    np.testing.assert_array_equal(st.counts[0].ravel(), (Xo != 0).sum(axis=0))
    assert st.n_unmatched[0] == 2
    assert st.n_events[0].sum() == on.size - 2


def test_chunking_does_not_change_statistics(recordings):
    recs, _ = recordings
    data, events = to_frames(recs)
    ref = TS.template_statistics(data, events, WINDOW, chunk_size=None)
    for c in (7, 40, 1001):
        st = TS.template_statistics(data, events, WINDOW, chunk_size=c)
        np.testing.assert_allclose(st.A, ref.A, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(st.b, ref.b, rtol=1e-12, atol=1e-9)
        np.testing.assert_array_equal(st.counts, ref.counts)


def test_unknown_types_are_skipped(recordings):
    recs, _ = recordings
    data, events = to_frames(recs)
    st = TS.template_statistics(data, events, WINDOW, event_types=["a"])
    n_b = int((events.event_id == "b").sum())
    assert st.n_unknown_type.sum() == n_b
    full = TS.template_statistics(data, events, WINDOW)
    # Type a's block is the same with or without b in the model.
    np.testing.assert_allclose(st.A[:, :L, :L], full.A[:, :L, :L])


@pytest.mark.parametrize("intercept", [False, True])
def test_per_recording_templates_match_dense(recordings, intercept):
    recs, _ = recordings
    data, events = to_frames(recs)
    st = TS.template_statistics(data, events, WINDOW)
    sol = TS.solve_templates(st, by="recording", intercept=intercept)
    for key in recs:
        ref, ic = dense_templates({key: recs[key]}, ["a", "b"], intercept)
        np.testing.assert_allclose(as_array(sol.templates, ["a", "b"], key), ref, rtol=1e-9, atol=1e-10)
        if intercept:
            assert sol.intercepts.loc[key] == pytest.approx(ic[0], rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("intercept", [False, True])
def test_pooled_templates_match_dense(recordings, intercept):
    recs, _ = recordings
    data, events = to_frames(recs)
    st = TS.template_statistics(data, events, WINDOW)
    sol = TS.solve_templates(st, by=None, intercept=intercept)
    ref, ic = dense_templates(recs, ["a", "b"], intercept)
    np.testing.assert_allclose(as_array(sol.templates, ["a", "b"]), ref, rtol=1e-9, atol=1e-10)
    if intercept:
        np.testing.assert_allclose(sol.intercepts.to_numpy(), ic, rtol=1e-9, atol=1e-10)
    # Grouped by subject: each subject's recordings pooled.
    sol_s = TS.solve_templates(st, by="subject", intercept=intercept)
    for sub in ("s1", "s2"):
        sub_recs = {k: v for k, v in recs.items() if k[0] == sub}
        ref, _ = dense_templates(sub_recs, ["a", "b"], intercept)
        np.testing.assert_allclose(as_array(sol_s.templates, ["a", "b"], (sub,)), ref, rtol=1e-9, atol=1e-10)


def test_weighted_templates_match_dense(recordings):
    recs, amps = recordings
    data, events = to_frames(recs)
    w = pd.Series(np.concatenate([amps[k] for k in recs]), index=events.index)
    st = TS.template_statistics(data, events, WINDOW, event_scales=w)
    sol = TS.solve_templates(st, by=None, intercept=True)
    ref, _ = dense_templates(recs, ["a", "b"], True, weights=amps)
    np.testing.assert_allclose(as_array(sol.templates, ["a", "b"]), ref, rtol=1e-9, atol=1e-10)


def test_min_events_is_per_column():
    rng = np.random.default_rng(5)
    y, on, kind, _ = make_recording(rng, duration=200.0, rate=0.1)
    data, events = to_frames({("s", "1"): (y, on, kind)})
    st = TS.template_statistics(data, events, WINDOW)
    cb = st.counts[0, 1]
    thr = int(cb.max()) - 1
    sol = TS.solve_templates(st, by="recording", min_events=thr)
    got = sol.templates.loc[("s", "1", "b")]
    assert len(got) == int((cb > thr).sum())
    sol2 = TS.solve_templates(st, by="recording", min_events=int(cb.max()))
    assert ("s", "1", "b") not in sol2.templates.index.droplevel(-1)


def test_intercept_recovers_kernels_with_offset():
    rng = np.random.default_rng(11)
    y, on, kind, _ = make_recording(rng, offset=2.0, noise=0.0)
    data, events = to_frames({("s", "1"): (y, on, kind)})
    st = TS.template_statistics(data, events, WINDOW)
    sol = TS.solve_templates(st, by="recording", intercept=True)
    for k in ("a", "b"):
        np.testing.assert_allclose(sol.templates.loc[("s", "1", k)].to_numpy(), kernel(OFFSETS, k), atol=1e-9)
    assert sol.intercepts.iloc[0] == pytest.approx(2.0, abs=1e-9)
    no = TS.solve_templates(st, by="recording", intercept=False)
    assert np.abs(no.templates.loc[("s", "1", "a")].to_numpy() - kernel(OFFSETS, "a")).max() > 0.1


def test_basis_projection_equals_accumulation(recordings):
    recs, _ = recordings
    data, events = to_frames(recs)
    B = TS.bspline_basis(OFFSETS, 12)
    np.testing.assert_allclose(B.sum(axis=1), 1.0, atol=1e-12)
    R = TS.raised_cosine_basis(OFFSETS, 12)
    np.testing.assert_allclose(R.sum(axis=1), 1.0, atol=1e-12)
    fir = TS.template_statistics(data, events, WINDOW)
    proj = fir.project(B)
    acc = TS.template_statistics(data, events, WINDOW, basis=B, chunk_size=50)
    np.testing.assert_allclose(proj.A, acc.A, rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(proj.b, acc.b, rtol=1e-10, atol=1e-8)
    s1 = TS.solve_templates(proj, by=None)
    s2 = TS.solve_templates(acc, by=None)
    np.testing.assert_allclose(s1.templates.to_numpy(), s2.templates.to_numpy(), rtol=1e-8, atol=1e-10)
    # Dense reference: least squares on X (I x B) with per-recording intercepts.
    Xs, Cs, ys = [], [], []
    for r, key in enumerate(recs):
        y, on, kind = recs[key]
        X = dense_design(y.size, on, kind, ["a", "b"])
        Xs.append(np.hstack([X[:, :L] @ B, X[:, L:] @ B]))
        c = np.zeros((y.size, len(recs)))
        c[:, r] = 1
        Cs.append(c)
        ys.append(y)
    D = np.hstack([np.vstack(Xs), np.vstack(Cs)])
    beta = np.linalg.lstsq(D, np.concatenate(ys), rcond=None)[0]
    ref = np.r_[B @ beta[:12], B @ beta[12:24]]
    np.testing.assert_allclose(s1.templates.to_numpy(), ref, rtol=1e-8, atol=1e-10)
    # Identity basis = FIR.
    ident = TS.solve_templates(fir.project(np.eye(L)), by=None)
    np.testing.assert_allclose(ident.templates.to_numpy(), TS.solve_templates(fir, by=None).templates.to_numpy(),
                               rtol=1e-9, atol=1e-10)


def test_removed_samples_leave_gaps(recordings):
    """Dropping rows (instead of NaN) must not shift later samples: same statistics."""
    recs, _ = recordings
    key = ("s1", "1")
    y, on, kind = recs[key]
    yn = y.copy()
    yn[2000:2100] = np.nan
    # Keep events away from the removed stretch so all events match in both versions.
    far = (on * FS < 1990) | (on * FS > 2110)
    d_nan, events = to_frames({key: (yn, on[far], kind[far])})
    d_drop = d_nan.dropna()
    d_drop.attrs["fs"] = FS
    a = TS.template_statistics(d_nan, events, WINDOW)
    b = TS.template_statistics(d_drop, events, WINDOW)
    assert b.n_unmatched[0] == 0
    np.testing.assert_allclose(a.A, b.A)
    np.testing.assert_allclose(a.b, b.b)


# --------------------------------------------------------------------------------------------
# Level 2
# --------------------------------------------------------------------------------------------


def dense_level2(y, on, kind, templates):
    """Dense level-2 design as behapy (sorted events, equal-length templates) and its pinv fit."""
    n = y.size
    s = np.rint(on * FS).astype(int)
    use = [i for i, k in enumerate(kind) if k in templates]
    S = np.zeros((n, len(use)))
    Ind = np.zeros((n, len(use)), bool)
    for c, i in enumerate(use):
        off, v = templates[kind[i]]
        idx = s[i] + off
        m = (idx >= 0) & (idx < n)
        S[idx[m], c] = v[m]
        Ind[idx[m], c] = True
    cl = np.r_[0, (~(Ind[:, :-1] & Ind[:, 1:]).any(axis=0)).cumsum()]
    Q = np.stack([Ind[:, cl == c].any(axis=1) for c in np.unique(cl)], axis=1).astype(float)
    rows = Ind.any(axis=1) & np.isfinite(y)
    D = np.hstack([Q[rows], S[rows]])
    beta = np.linalg.pinv(D) @ y[rows]
    return np.array(use), beta[Q.shape[1]:], Q[rows] @ beta[: Q.shape[1]]


def test_level2_matches_dense_pinv(recordings):
    recs, _ = recordings
    data, events = to_frames(recs)
    st = TS.template_statistics(data, events, WINDOW)
    tpl = TS.solve_templates(st, by="recording").templates
    res, ic = TS.fit_event_scales(data, events, tpl, return_intercepts=True, non_negative=False)
    for key, (y, on, kind) in recs.items():
        t = {k: (OFFSETS, tpl.loc[key + (k,)].reindex(OFFSETS / FS).to_numpy()) for k in ("a", "b")}
        use, sc, icpt = dense_level2(y, on, kind, t)
        got = res.loc[key]
        np.testing.assert_allclose(got.scale.to_numpy()[use], sc, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(ic.loc[key].to_numpy(), icpt, rtol=1e-8, atol=1e-10)


def test_level2_noiseless_scales_are_amplitudes():
    rng = np.random.default_rng(2)
    y, on, kind, amp = make_recording(rng, noise=0.0, amp_sd=0.4, offset=1.0)
    data, events = to_frames({("s", "1"): (y, on, kind)})
    tpl = pd.concat({("s", "1", k): pd.Series(kernel(OFFSETS, k), index=pd.Index(OFFSETS / FS, name="offset"))
                     for k in ("a", "b")}, names=[*LEVELS, "event"])
    res = TS.fit_event_scales(data, events, tpl)
    np.testing.assert_allclose(res.scale.to_numpy(), amp, rtol=1e-8, atol=1e-8)
    assert (res.status == "ok").all()


def test_level2_without_template_and_unmatched(recordings):
    recs, _ = recordings
    key = ("s1", "1")
    y, on, kind = recs[key]
    data, events = to_frames({key: (y, on, kind)})
    st = TS.template_statistics(data, events, WINDOW)
    tpl = TS.solve_templates(st, by="recording").templates
    base = TS.fit_event_scales(data, events, tpl)
    # Two events of a type without a template, and one event after the end of the data.
    on2 = np.r_[on, [10.05, 33.3, 900.0]]
    kind2 = np.r_[kind, ["mag", "mag", "a"]]
    o = np.argsort(on2, kind="stable")
    d2, e2 = to_frames({key: (y, on2[o], kind2[o])})
    res = TS.fit_event_scales(d2, e2, tpl)
    assert (res.status == "no_template").sum() == 2
    assert (res.status == "unmatched").sum() == 1
    ok = res[res.status == "ok"]
    np.testing.assert_allclose(ok.scale.to_numpy(), base.scale.to_numpy(), rtol=1e-10, atol=1e-12)
    # fit_event_scales of the package (events with event_id in the index, templates with a level
    # event_id) gives one row per event; the events with a template are those of the base fit and
    # the one after the end of the data, whose scale is NaN.
    sc = templates.fit_event_scales(
        d2, e2.set_index("event_id", append=True), tpl.rename_axis(index={"event": "event_id"}), fs=FS
    )
    assert list(sc.index.names) == [*e2.index.names, "event_id"]
    assert len(sc) == len(on) + 3
    with_template = sc.loc[sc.status != "no_template", "scale"]
    assert len(with_template) == len(on) + 1 and with_template.isna().sum() == 1


def test_level2_duplicate_events_split_evenly():
    """Two same-type events on one sample have identical regressors: the minimum-norm solution
    splits their summed scale evenly, and other events are as with one merged event."""
    rng = np.random.default_rng(6)
    y, on, kind, amp = make_recording(rng, noise=0.05, amp_sd=0.3)
    data, events = to_frames({("s", "1"): (y, on, kind)})
    tpl = pd.concat({("s", "1", k): pd.Series(kernel(OFFSETS, k), index=pd.Index(OFFSETS / FS, name="offset"))
                     for k in ("a", "b")}, names=[*LEVELS, "event"])
    base = TS.fit_event_scales(data, events, tpl)
    i = np.flatnonzero(kind == "a")[10]
    on2 = np.r_[on, on[i] + 0.01]
    kind2 = np.append(kind, "a")
    o = np.argsort(on2, kind="stable")
    d2, e2 = to_frames({("s", "1"): (y, on2[o], kind2[o])})
    res = TS.fit_event_scales(d2, e2, tpl)
    pair = np.flatnonzero(np.isin(o, [i, on.size]))
    np.testing.assert_allclose(res.scale.to_numpy()[pair], base.scale.to_numpy()[i] / 2, rtol=1e-9)
    rest = np.delete(res.scale.to_numpy(), pair)
    np.testing.assert_allclose(rest, np.delete(base.scale.to_numpy(), i), rtol=1e-9, atol=1e-12)


def test_level2_rounds_offsets():
    # Offsets stored as k / fs with a rounding error just below k are placed at k.
    rng = np.random.default_rng(4)
    y, on, kind, amp = make_recording(rng, noise=0.0, amp_sd=0.3)
    data, events = to_frames({("s", "1"): (y, on, kind)})
    off = OFFSETS / FS - 1e-12
    tpl = pd.concat({("s", "1", k): pd.Series(kernel(OFFSETS, k), index=pd.Index(off, name="offset"))
                     for k in ("a", "b")}, names=[*LEVELS, "event"])
    res = TS.fit_event_scales(data, events, tpl)
    np.testing.assert_allclose(res.scale.to_numpy(), amp, rtol=1e-8, atol=1e-8)


def test_level2_large_cluster_path_matches_dense(recordings):
    recs, _ = recordings
    data, events = to_frames(recs)
    tpl = TS.solve_templates(TS.template_statistics(data, events, WINDOW), by="recording").templates
    dense = TS.fit_event_scales(data, events, tpl)
    normal = TS.fit_event_scales(data, events, tpl, max_dense_elements=0)
    np.testing.assert_allclose(normal.scale.to_numpy(), dense.scale.to_numpy(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(normal.cluster_intercept.to_numpy(), dense.cluster_intercept.to_numpy(),
                               rtol=1e-8, atol=1e-10)


# --------------------------------------------------------------------------------------------
# Level 2 with the scales held at zero or above (non_negative)
# --------------------------------------------------------------------------------------------


def signed_recording(rng, duration=1200.0, rate=0.15, noise=0.3, p_negative=0.2):
    """A recording in which some events respond the other way (negative amplitude) and the noise
    is large enough for weak responses to fit below zero. One event per sample."""
    n = int(duration * FS)
    on = np.unique(np.round(rng.uniform(0.5, duration - 0.5, rng.poisson(rate * duration)) * FS) / FS)
    kind = rng.choice(np.array(["a", "b"]), on.size)
    amp = np.exp(rng.normal(0, 0.5, on.size)) * np.where(rng.random(on.size) < p_negative, -1.0, 1.0)
    y = 0.3 + noise * rng.standard_normal(n)
    for t0, k, a in zip(on, kind, amp):
        idx = int(round(t0 * FS)) + OFFSETS
        m = (idx >= 0) & (idx < n)
        y[idx[m]] += a * kernel(OFFSETS[m], k)
    return y, on, kind, amp


def true_templates(key):
    return pd.concat({key + (k,): pd.Series(kernel(OFFSETS, k), index=pd.Index(OFFSETS / FS, name="offset"))
                      for k in ("a", "b")}, names=[*LEVELS, "event"])


def bounded_level2(y, on, kind, templates):
    """The dense level-2 design of dense_level2, fitted with the scales bounded below by zero and
    the cluster intercepts free (bounded-variable least squares)."""
    from scipy.optimize import lsq_linear
    n = y.size
    s = np.rint(on * FS).astype(int)
    use = [i for i, k in enumerate(kind) if k in templates]
    S = np.zeros((n, len(use)))
    Ind = np.zeros((n, len(use)), bool)
    for c, i in enumerate(use):
        off, v = templates[kind[i]]
        idx = s[i] + off
        m = (idx >= 0) & (idx < n)
        S[idx[m], c] = v[m]
        Ind[idx[m], c] = True
    cl = np.r_[0, (~(Ind[:, :-1] & Ind[:, 1:]).any(axis=0)).cumsum()]
    Q = np.stack([Ind[:, cl == c].any(axis=1) for c in np.unique(cl)], axis=1).astype(float)
    rows = Ind.any(axis=1) & np.isfinite(y)
    D = np.hstack([Q[rows], S[rows]])
    nq = Q.shape[1]
    lower = np.r_[np.full(nq, -np.inf), np.zeros(len(use))]
    x = lsq_linear(D, y[rows], bounds=(lower, np.inf), method="bvls", tol=1e-14).x
    return np.array(use), x[nq:]


@pytest.fixture(scope="module")
def signed():
    key = ("s", "1")
    y, on, kind, amp = signed_recording(np.random.default_rng(11))
    data, events = to_frames({key: (y, on, kind)})
    tpl = true_templates(key)
    return y, on, kind, data, events, tpl


def test_level2_non_negative_is_bounded_least_squares(signed):
    y, on, kind, data, events, tpl = signed
    got = TS.fit_event_scales(data, events, tpl)
    free = TS.fit_event_scales(data, events, tpl, non_negative=False)
    use, want = bounded_level2(y, on, kind, {k: (OFFSETS, kernel(OFFSETS, k)) for k in ("a", "b")})
    scale = got.scale.to_numpy()
    np.testing.assert_allclose(scale[use], want, rtol=1e-7, atol=1e-9)
    assert (got.status == "ok").all() and (scale >= 0).all()
    # the unconstrained fit has negative scales, which are held at zero here
    held = scale == 0
    assert held.sum() > 10 and (free.scale.to_numpy() < 0).sum() > 10
    # not the same as setting negative scales to zero: holding one scale at zero changes the
    # other scales of its cluster
    clipped = np.clip(free.scale.to_numpy(), 0, None)
    assert np.abs(scale - clipped).max() > 1e-3
    # a cluster whose unconstrained scales are all zero or above keeps them, to the bit
    negative = free.cluster[free.scale < 0].unique()
    kept = ~free.cluster.isin(negative).to_numpy()
    assert kept.sum() > 50
    np.testing.assert_array_equal(scale[kept], free.scale.to_numpy()[kept])
    np.testing.assert_array_equal(got.cluster_intercept.to_numpy()[kept], free.cluster_intercept.to_numpy()[kept])
    # the clusters and the other columns do not depend on the constraint
    pd.testing.assert_frame_equal(got.drop(columns=["scale", "cluster_intercept"]),
                                  free.drop(columns=["scale", "cluster_intercept"]))


def test_level2_non_negative_large_cluster_path(signed):
    y, on, kind, data, events, tpl = signed
    dense = TS.fit_event_scales(data, events, tpl)
    normal = TS.fit_event_scales(data, events, tpl, max_dense_elements=0)
    np.testing.assert_allclose(normal.scale.to_numpy(), dense.scale.to_numpy(), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(normal.cluster_intercept.to_numpy(), dense.cluster_intercept.to_numpy(),
                               rtol=1e-7, atol=1e-9)
    assert (normal.scale.to_numpy()[dense.scale.to_numpy() == 0] == 0).all()


def test_level2_non_negative_intercepts(signed):
    y, on, kind, data, events, tpl = signed
    res, ic = TS.fit_event_scales(data, events, tpl, return_intercepts=True)
    # the intercept of every sample is that of its cluster
    first = res.groupby("cluster").cluster_intercept.first()
    assert ic.index.is_unique and np.isin(ic.to_numpy(), first.to_numpy()).all()
    # an event whose cluster has no other event and whose response goes the other way: scale 0,
    # and the intercept is the mean of the samples of its window
    sizes = res.cluster.map(res.cluster.value_counts())
    alone = np.flatnonzero((sizes.to_numpy() == 1) & (res.scale.to_numpy() == 0))
    assert alone.size > 0
    i = alone[0]
    s = int(round(on[i] * FS))
    np.testing.assert_allclose(res.cluster_intercept.iloc[i], y[s + OFFSETS].mean(), rtol=1e-12)


def test_level2_non_negative_duplicates_split_evenly():
    """Two same-type events on one sample in a cluster where a scale is held at zero share their
    summed scale evenly (the minimum-norm solution, as without the constraint)."""
    key = ("s", "1")
    rng = np.random.default_rng(5)
    n = int(60 * FS)
    y = 0.2 + 0.01 * rng.standard_normal(n)
    for t0, k, a in ((20.0, "a", -1.0), (21.0, "b", 1.5)):
        y[int(round(t0 * FS)) + OFFSETS] += a * kernel(OFFSETS, k)
    tpl = true_templates(key)
    one, e1 = to_frames({key: (y, np.array([20.0, 21.0]), np.array(["a", "b"]))})
    two, e2 = to_frames({key: (y, np.array([20.0, 21.0, 21.01]), np.array(["a", "b", "b"]))})
    free = TS.fit_event_scales(one, e1, tpl, non_negative=False)
    assert free.scale.iloc[0] < -0.9
    merged = TS.fit_event_scales(one, e1, tpl)
    pair = TS.fit_event_scales(two, e2, tpl)
    assert merged.scale.iloc[0] == 0 and pair.scale.iloc[0] == 0
    np.testing.assert_allclose(pair.scale.iloc[1:].to_numpy(), merged.scale.iloc[1] / 2, rtol=1e-9)
    np.testing.assert_allclose(pair.cluster_intercept.to_numpy(), merged.cluster_intercept.iloc[0], rtol=1e-9)
    # the large-cluster path too
    normal = TS.fit_event_scales(two, e2, tpl, max_dense_elements=0)
    np.testing.assert_allclose(normal.scale.to_numpy(), pair.scale.to_numpy(), rtol=1e-7, atol=1e-12)


def test_level2_non_negative_scale_not_identified():
    """An event with one valid sample: its regressor is collinear with the cluster intercept, and
    the minimum-norm unconstrained solution splits the sample between them, here with a negative
    scale. Held at zero or above, the minimum-norm solution is scale 0 and the intercept the
    sample."""
    key = ("s", "1")
    y = np.full(100, np.nan)
    y[45] = -2.0                       # 0.5 s after the event at 4 s, the peak of kernel "a" (1)
    data, events = to_frames({key: (y, np.array([4.0]), np.array(["a"]))})
    free = TS.fit_event_scales(data, events, true_templates(key), non_negative=False)
    np.testing.assert_allclose(free[["scale", "cluster_intercept"]].to_numpy()[0], [-1.0, -1.0])
    for large in (1 << 22, 0):
        held = TS.fit_event_scales(data, events, true_templates(key), max_dense_elements=large)
        assert held.scale.iloc[0] == 0
        np.testing.assert_allclose(held.cluster_intercept.iloc[0], -2.0, rtol=1e-12)


def test_level2_non_negative_keeps_non_negative_fits():
    # noiseless positive amplitudes are recovered as they are
    rng = np.random.default_rng(2)
    y, on, kind, amp = make_recording(rng, noise=0.0, amp_sd=0.4, offset=1.0)
    data, events = to_frames({("s", "1"): (y, on, kind)})
    free = TS.fit_event_scales(data, events, true_templates(("s", "1")), non_negative=False)
    held = TS.fit_event_scales(data, events, true_templates(("s", "1")))
    pd.testing.assert_frame_equal(held, free, check_exact=True)
    np.testing.assert_allclose(held.scale.to_numpy(), amp, rtol=1e-8, atol=1e-8)


def test_interleaved_recordings_give_same_statistics(recordings):
    recs, _ = recordings
    data, events = to_frames(recs)
    ref = TS.template_statistics(data, events, WINDOW)
    # Interleave the rows of the recordings (order within each recording kept).
    n = len(data)
    rec = data.index.droplevel(-1).factorize()[0]
    within = data.groupby(level=list(LEVELS)).cumcount().to_numpy()
    perm = np.lexsort((rec, within))
    shuffled = data.iloc[perm]
    shuffled.attrs["fs"] = FS
    st = TS.template_statistics(shuffled, events, WINDOW)
    order = [st.keys.index(k) for k in ref.keys]
    np.testing.assert_allclose(st.A[order], ref.A)
    np.testing.assert_allclose(st.b[order], ref.b)
    assert n == len(shuffled)
