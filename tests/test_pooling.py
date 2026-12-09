"""Unit tests of behapy.templates.pooling against dense references."""
import numpy as np
import pandas as pd
import pytest

from behapy.templates import pooling as PL
from behapy.templates import solvers as TS

FS = 10.0
WINDOW = (-0.5, 1.5)
LEVELS = ("subject", "session")


def _cohort(n_sub=2, n_ses=3, dur=400.0, seed=0, noise=0.5):
    rng = np.random.default_rng(seed)
    datas, evs = {}, {}
    t = np.arange(int(dur * FS)) / FS
    for s in range(n_sub):
        for x in range(n_ses):
            on = {"a": np.sort(rng.uniform(1, dur - 2, 60)), "b": np.sort(rng.uniform(1, dur - 2, 25))}
            y = rng.normal(0, noise, t.size) + 0.3
            for e, o in on.items():
                k = (1.0 if e == "a" else -0.7) * (1 + 0.2 * rng.normal())
                for ti in o:
                    y += k * np.exp(-0.5 * ((t - ti - 0.3) / 0.2) ** 2)
            key = (f"s{s}", f"x{x}")
            datas[key] = pd.DataFrame({"y": y}, index=pd.Index(pd.to_timedelta(t, unit="s"), name="time"))
            ev = pd.DataFrame({"event_id": np.r_[["a"] * 60, ["b"] * 25]},
                              index=pd.Index(pd.to_timedelta(np.r_[on["a"], on["b"]], unit="s"), name="onset"))
            evs[key] = ev.sort_index()
    data = pd.concat(datas, names=LEVELS)
    data.attrs["fs"] = FS
    return data, pd.concat(evs, names=LEVELS)


@pytest.fixture(scope="module")
def cohort():
    data, ev = _cohort()
    bs = PL.block_statistics(data, ev, WINDOW, block_s=100.0)
    return data, ev, bs


def test_blocks_add_up(cohort):
    data, ev, bs = cohort
    st = TS.template_statistics(data, ev, WINDOW)
    assert np.allclose(bs.total.A, st.A, rtol=1e-12, atol=1e-9)
    assert np.allclose(bs.total.b, st.b, rtol=1e-12, atol=1e-9)
    assert np.allclose(bs.total.yy, st.yy, rtol=1e-12)
    assert bs.n_blocks == 4


def _dense(Ap, bp, groups, lambdas, col_type):
    """Augmented least squares over all recording and node templates (sqrt(lambda) rows)."""
    R, p = bp.shape
    levels = [np.arange(R)] + list(groups) + [np.zeros(R, dtype=int)]
    sizes = [int(l.max()) + 1 for l in levels]
    offs = np.cumsum([0] + [s * p for s in sizes])
    N = offs[-1]
    H = np.zeros((N, N))
    g = np.zeros(N)
    for r in range(R):
        H[r * p:(r + 1) * p, r * p:(r + 1) * p] += Ap[r]
        g[r * p:(r + 1) * p] += bp[r]
    for j, lam_t in enumerate(lambdas):
        lam = np.asarray(lam_t, float)[col_type]
        child, par = levels[j], levels[j + 1]
        seen = set()
        for r in range(R):
            c, pa = int(child[r]), int(par[r])
            if c in seen:
                continue
            seen.add(c)
            ci = offs[j] + c * p + np.arange(p)
            pi = offs[j + 1] + pa * p + np.arange(p)
            H[ci, ci] += lam
            H[pi, pi] += lam
            H[ci, pi] -= lam
            H[pi, ci] -= lam
    x = np.linalg.lstsq(H, g, rcond=None)[0]
    return x[: R * p].reshape(R, p), x


@pytest.mark.parametrize("nested", [False, True])
def test_hierarchy_matches_dense(cohort, nested):
    _, _, bs = cohort
    st = bs.total
    Ap, bp, *_ = PL.profile_intercept(st.A, st.b, st.yy)
    col_type = np.repeat(np.arange(st.n_types), st.n_coef)
    if nested:
        groups = PL.tree_from_levels(st.keys, st.id_names, [("subject",)])
        lambdas = [np.array([5.0, 20.0]), np.array([50.0, 3.0])]
    else:
        groups = []
        lambdas = [np.array([5.0, 20.0])]
    sol = PL.solve_hierarchy(Ap, bp, groups, lambdas, col_type)
    ref, _ = _dense(Ap, bp, groups, lambdas, col_type)
    assert np.max(np.abs(sol.beta - ref)) / np.max(np.abs(ref)) < 1e-8


def test_limits_match_solve_templates(cohort):
    _, _, bs = cohort
    st = bs.total
    Ap, bp, _, a, n, sy = PL.profile_intercept(st.A, st.b, st.yy)
    col_type = np.repeat(np.arange(st.n_types), st.n_coef)
    nt = st.n_types
    # lambda = 0: per recording
    sol = PL.solve_hierarchy(Ap, bp, [], [np.zeros(nt)], col_type)
    ref = TS.solve_templates(st, by="recording", min_events=0)
    for r, k in enumerate(st.keys):
        assert np.allclose(sol.beta[r], ref.coef[k].to_numpy(), rtol=1e-9, atol=1e-10)
    c = PL.recording_intercepts(sol.beta, a, n, sy)
    assert np.allclose(c, ref.intercepts.to_numpy(), rtol=1e-9)
    # lambda = inf: pooled over all
    sol = PL.solve_hierarchy(Ap, bp, [], [np.full(nt, np.inf)], col_type)
    ref = TS.solve_templates(st, by=None, min_events=0)
    assert np.allclose(sol.beta, ref.coef[()].to_numpy()[None], rtol=1e-7, atol=1e-8)
    # nested: session free... subject pooled (inf, 0)
    groups = PL.tree_from_levels(st.keys, st.id_names, [("subject",)])
    sol = PL.solve_hierarchy(Ap, bp, groups, [np.full(nt, np.inf), np.zeros(nt)], col_type)
    ref = TS.solve_templates(st, by="subject", min_events=0)
    for r, k in enumerate(st.keys):
        assert np.allclose(sol.beta[r], ref.coef[(k[0],)].to_numpy(), rtol=1e-7, atol=1e-8)


def test_mixed_inf_and_zero_with_empty_columns():
    """Type a tied within subject (inf), types b and c free (0); one recording has 3 b events and no
    c events (empty columns, so the pseudo-inverse fallback of ``_inv_psd`` is used).

    Exact reference: least squares with one a-template per subject and b, c templates per
    recording, from the same profiled statistics. Before the diagonal scaling in ``_inv_psd`` the
    fallback's cutoff discarded the free block here (relative error 0.80; found on recorded data).
    """
    data, ev = _cohort()
    rid = ev.index.droplevel("onset")
    k0 = sorted(set(rid))[0]
    m0 = np.asarray(rid == k0)
    lab = ev.event_id.to_numpy().copy()
    keep = np.ones(len(ev), bool)
    keep[np.flatnonzero(m0 & (lab == "b"))[3:]] = False
    ia = np.flatnonzero(~m0 & (lab == "a"))
    lab[ia[::2]] = "c"
    ev2 = ev.assign(event_id=lab)[keep]
    st = TS.template_statistics(data, ev2, WINDOW)
    Ap, bp, *_ = PL.profile_intercept(st.A, st.b, st.yy)
    K, nt = st.n_coef, st.n_types
    col_type = np.repeat(np.arange(nt), K)
    groups = PL.tree_from_levels(st.keys, st.id_names, [("subject",)])
    sol = PL.solve_hierarchy(Ap, bp, groups, [np.array([np.inf, 0.0, 0.0]), np.zeros(nt)], col_type)
    R, G = len(st.keys), int(groups[0].max()) + 1
    F = (nt - 1) * K
    N = G * K + R * F
    H, g = np.zeros((N, N)), np.zeros(N)
    for r in range(R):
        idx = np.r_[groups[0][r] * K + np.arange(K), G * K + r * F + np.arange(F)]
        H[np.ix_(idx, idx)] += Ap[r]
        g[idx] += bp[r]
    x = np.linalg.lstsq(H, g, rcond=None)[0]
    for r in range(R):
        ref = np.r_[x[groups[0][r] * K:(groups[0][r] + 1) * K], x[G * K + r * F:G * K + (r + 1) * F]]
        assert np.max(np.abs(sol.beta[r] - ref)) < 1e-6 * np.abs(x).max()


def test_inverse_of_empty_rows_is_the_pseudo_inverse():
    """Rows of zeros (event types that a recording has no event of, without a penalty) keep the
    inverse of the stack on its Cholesky path, and give the pseudo-inverse."""
    from unittest import mock

    rng = np.random.default_rng(3)
    X = rng.standard_normal((3, 6, 9))
    M = X @ np.swapaxes(X, -1, -2)
    M[0][2, :] = 0
    M[0][:, 2] = 0
    M[2][[1, 4], :] = 0
    M[2][:, [1, 4]] = 0
    with mock.patch.object(np.linalg, "pinv", side_effect=AssertionError("pinv")):
        inv = PL._inv_psd(M)
    for i in range(3):
        np.testing.assert_allclose(inv[i], np.linalg.pinv(M[i], hermitian=True), rtol=1e-9, atol=1e-12)
    assert np.all(inv[0][2] == 0) and np.all(inv[2][:, [1, 4]] == 0)


def test_cv_heldout_rss_matches_residuals(cohort):
    data, ev, bs = cohort
    cv = PL.BlockCV(bs, n_folds=2)
    lam = [np.array([10.0, 10.0])]
    beta, c = cv.fit_fold(0, [], lam)
    rss = cv.heldout_rss(0, beta, c)
    # explicit residuals on fold-0 blocks (blocks 0 and 2) of recording 0
    st = bs.total
    tpl = PL.templates_series(beta, st.keys, st.id_names, st.event_types, st.offsets / st.fs)
    key = st.keys[0]
    d = data.xs(key, level=list(LEVELS))
    y = d["y"].to_numpy()
    t = d.index.total_seconds().to_numpy()
    fit = np.full(y.size, c[0])
    e0 = ev.xs(key, level=list(LEVELS))
    for et, o in zip(e0.event_id, e0.index.total_seconds()):
        k = tpl.loc[key + (et,)]
        idx = int(round(o * FS)) + np.rint(k.index.to_numpy() * FS).astype(int)
        ok = (idx >= 0) & (idx < y.size)
        fit[idx[ok]] += k.to_numpy()[ok]
    blk = np.floor(t / 100.0).astype(int)
    m = (blk % 2) == 0
    assert np.isclose(rss[0], np.sum((y[m] - fit[m]) ** 2), rtol=1e-9)


def test_event_weights_modulated_copy(cohort):
    data, ev, _ = cohort
    x = pd.Series(np.where(ev.event_id == "b", np.arange(len(ev), dtype=float), np.nan), index=ev.index)
    ev2, w = PL.event_weights(ev, {"b_x": ("b", x)})
    assert (ev2.event_id == "b_x").sum() == (ev.event_id == "b").sum()
    assert np.allclose(np.sort(w[ev2.event_id == "b_x"].to_numpy()), np.sort(x.dropna().to_numpy()))
    st = TS.template_statistics(data, ev2, WINDOW, event_scales=w)
    assert st.event_types == ["a", "b", "b_x"]


def test_fold_accumulation_matches_blocks(cohort):
    data, ev, bs = cohort
    fs_ = PL.block_statistics(data, ev, WINDOW, block_s=100.0, n_folds=2)
    A, b, yy = bs.folds(2)
    assert fs_.n_blocks == 2
    assert np.allclose(fs_.A, A, rtol=1e-12, atol=1e-9) and np.allclose(fs_.b, b, rtol=1e-12, atol=1e-9)
    lam = [np.array([10.0, 3.0])]
    e1 = PL.BlockCV(bs, n_folds=2).error([], lam)
    e2 = PL.BlockCV(fs_, n_folds=2).error([], lam)
    assert np.isclose(e1, e2, rtol=1e-10)
