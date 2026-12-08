"""The two-level regression against the reference implementation (fixture templates_poster.npz).

The unit tests of the solvers themselves are test_template_solvers.py and test_pooling.py. This
file checks the whole path on six simulated recordings, and the ``pooling`` argument of
build_templates.
"""
import numpy as np
import pytest

from conftest_port import FIXTURES, api, pf, template_frames

pytestmark = pytest.mark.skipif(not FIXTURES.exists(), reason="port fixtures not found (set PORT_FIXTURES)")

RTOL = 1e-7     # the solvers are numpy and scipy in both places


@pytest.fixture(scope="module")
def T():
    T = pf.load_templates(FIXTURES)
    T["frames"] = template_frames(T)
    return T


def as_array(templates, keys, types):
    """(len(keys), n_types, n_offsets) from a Series indexed by (key levels..., event, offset)."""
    return np.stack([np.stack([templates.loc[tuple(k) + (e,)].to_numpy(float) for e in types]) for k in keys])


def close(a, b, rtol=RTOL):
    return np.allclose(a, b, rtol=rtol, atol=rtol * float(np.max(np.abs(b))))


def test_level1_fixed_pooling(T):
    data, events = T["frames"]
    m = T["meta"]
    types, window = m["event_types"], tuple(m["window"])
    stats = api.template_statistics(data, events, window, event_types=types)
    assert close(as_array(api.solve_templates(stats, by=None, min_events=10, intercept=True).templates, [()], types)[0], T["templates_all"])
    assert close(as_array(api.solve_templates(stats, by=None, min_events=10, intercept=False).templates, [()], types)[0],
                 T["templates_all_no_intercept"])
    grp = api.solve_templates(stats, by=("subject",), min_events=10, intercept=True).templates
    assert close(as_array(grp, [(g,) for g in T["group_keys"]], types), T["templates_group"])
    rec = api.solve_templates(stats, by="recording", min_events=10, intercept=True).templates
    assert close(as_array(rec, m["keys"], types), T["templates_recording"])


def test_level2_event_scales(T):
    data, events = T["frames"]
    m = T["meta"]
    stats = api.template_statistics(data, events, tuple(m["window"]), event_types=m["event_types"])
    tpl = api.solve_templates(stats, by=None, min_events=10, intercept=True).templates
    sc = api.fit_event_scales(data, events, tpl)
    assert list(sc["status"].to_numpy(str)) == list(T["scale_status"])
    assert np.allclose(sc["scale"].to_numpy(float), T["scale"], rtol=1e-6, atol=1e-6 * np.nanmax(np.abs(T["scale"])), equal_nan=True)
    assert np.array_equal(sc["n_samples"].to_numpy(), T["scale_n_samples"])
    assert {str(k): int(v) for k, v in sc["status"].value_counts().items()} == m["scale_status_counts"]


def test_shrinkage_and_cross_validation(T):
    data, events = T["frames"]
    m = T["meta"]
    types = m["event_types"]
    bstat = api.block_statistics(data, events, tuple(m["window"]), block_s=m["block_s"], event_types=types)
    st = bstat.total
    K = st.n_coef
    cv = api.BlockCV(bstat, m["n_folds"], types=types)
    tree = api.tree_from_levels(st.keys, st.id_names, [tuple(lv) for lv in m["tree_levels"]])
    Ap, bp = api.profile_intercept(st.A, st.b, st.yy)[:2]
    col = np.repeat(np.arange(len(types)), K)
    inf = lambda rows: [np.array([np.inf if v is None else v for v in r], float) for r in rows]  # noqa: E731
    assert close(api.solve_hierarchy(Ap, bp, tree, inf(m["lambda_fixed"]), col).beta, T["beta_fixed"])
    assert close(api.solve_hierarchy(Ap, bp, [], inf([m["lambda_one_level"]]), col).beta, T["beta_one_level"])
    nt = len(types)
    limits = {"recording": ([], [np.zeros(nt)]), "group": (tree, [np.full(nt, np.inf), np.zeros(nt)]), "all": ([], [np.full(nt, np.inf)])}
    for k, (g, lam) in limits.items():
        assert close(api.solve_hierarchy(Ap, bp, g, lam, col).beta, T[f"beta_limit_{k}"]), k
        assert np.isclose(cv.error(g, lam), m["cv_error"][k], rtol=1e-9), k
    assert np.isclose(cv.error(tree, inf(m["lambda_fixed"])), m["cv_error"]["fixed"], rtol=1e-9)
    lam, err, _ = api.choose_lambdas(cv, tree)
    assert [[None if not np.isfinite(v) else float(v) for v in e] for e in lam] == m["lambda_cv"]
    assert np.isclose(err, m["cv_error"]["chosen"], rtol=1e-9)


@pytest.mark.parametrize("pooling", ["all", "group", "recording"])
def test_build_templates_fixed_levels(T, pooling):
    data, events = T["frames"]
    m = T["meta"]
    types = m["event_types"]
    tpl = api.build_templates(data, events, tuple(m["window"]), pooling=pooling, levels=("subject",), event_types=types)
    if pooling == "all":
        assert close(as_array(tpl, [()], types)[0], T["templates_all"])
    elif pooling == "group":
        assert close(as_array(tpl, [(g,) for g in T["group_keys"]], types), T["templates_group"])
    else:
        assert close(as_array(tpl, m["keys"], types), T["templates_recording"])


def test_build_templates_shrink(T):
    data, events = T["frames"]
    m = T["meta"]
    types, keys, window = m["event_types"], m["keys"], tuple(m["window"])
    shape = (len(keys), len(types), -1)
    fixed = api.build_templates(data, events, window, pooling="shrink", levels=("subject",), penalty=(30.0, 100.0), event_types=types)
    assert close(as_array(fixed, keys, types), T["beta_fixed"].reshape(shape))
    one = api.build_templates(data, events, window, pooling="shrink", levels=(), penalty=(30.0,), event_types=types)
    assert close(as_array(one, keys, types), T["beta_one_level"].reshape(shape))
    cv = api.build_templates(data, events, window, pooling="shrink", levels=("subject",), penalty="cv", event_types=types)
    assert close(as_array(cv, keys, types), T["beta_chosen"].reshape(shape))
    chosen = [[None if not np.isfinite(v) else float(v) for v in edge] for edge in cv.attrs["penalties"]]
    assert chosen == m["lambda_cv"]
    assert np.isclose(cv.attrs["cv_error"], m["cv_error"]["chosen"], rtol=1e-9)


def test_fit_templates_returns_one_row_per_event(T):
    data, events = T["frames"]
    m = T["meta"]
    tpl = api.build_templates(data, events, tuple(m["window"]), pooling="all", event_types=m["event_types"])
    sc = api.fit_templates(data, events, tpl)
    assert len(sc) == len(events) and list(sc.index.names) == list(events.index.names)
    assert {"event_id", "scale", "cluster", "cluster_intercept", "n_samples", "status"} <= set(sc.columns)
    assert np.allclose(sc["scale"].to_numpy(float), T["scale"], rtol=1e-6, atol=1e-6 * np.nanmax(np.abs(T["scale"])), equal_nan=True)
