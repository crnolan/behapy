"""The step-aware joint fit against the reference implementation (fixtures joint_*.npz).

Two kinds of check:

- from the stored starting point (``x0``, ``bounds``) the fit is the reference's own numpy and
  scipy code, so the result must agree to the fixture's ``atol_g`` (1e-6 for most);
- from behapy's own starting point the result is only required to agree for the fixtures marked
  ``stable``, within ``atol_g_own_start``, and the baselines only at samples valid in both
  channels: at rejected samples (above all before the first valid one) the baselines extend the
  fit beyond the data and move with the start. From a single start the fit can end in another solution
  after a tiny change of the start; the default of 32 starts mostly removes that, and the
  ``__one_start`` fixtures are the ones to look at first when a stage of the fit is wrong.

Every fixture stores the arguments of its call (``min_step``, ``n_starts``, ``seed`` besides the
others); the random starts must be drawn exactly as the reference draws them.

behapy departs from the reference on purpose where a fixture is in ``DEPARTS``: there the steps
(transitions, pruning, gap and instrument steps, the reference segment) must still agree, and
the baselines and dF/F are checked against the rule that behapy has instead.
"""
import numpy as np
import pytest

from conftest_port import BASES, FIXTURES, JOINT, PREFIT_RTOL, api, close_nan, max_abs, pf

pytestmark = pytest.mark.skipif(not FIXTURES.exists(), reason="port fixtures not found (set PORT_FIXTURES)")

# Fixtures whose baselines and dF/F behapy gives differently from the reference, on purpose.
DEPARTS = {
    # An instrument step (sensor x0.8, control x0.7 at 901 s) merged with a detected tonic
    # shift (796-886 s). The reference keeps the whole sensor step of the instrument in dF/F;
    # behapy puts what is merged with an instrument step into both baselines with it, so the
    # tonic shift goes too, and dF/F has no step across the merged transition.
    "bright2_signal_shift__instrument_in_transition",
}


def run(f, stored_start: bool):
    kw = dict(fixed_steps=tuple(f["fixed_steps"]), inverted_sensor=bool(f["inverted_sensor"]),
              reference_window=None if f["reference_window"] is None else tuple(f["reference_window"]),
              min_step=f["min_step"], n_starts=int(f["n_starts"]), seed=int(f["seed"]))
    if stored_start:
        kw.update(x0=f["x0"], bounds=f["bounds"])
    return api.joint_fit_arrays(f["t"], f["Fa"], f["Fb"], f["fs"], **kw)


def check(res, f, own_start: bool):
    m, e = f["meta"], f["meta"]["expected"]
    departs = m["name"] in DEPARTS
    sfx = "_own_start" if own_start else ""
    assert np.allclose(np.asarray(res.transitions, float).reshape(-1, 2), np.asarray(e["transitions"], float).reshape(-1, 2), atol=1e-6)
    assert res.n_detected == e["n_detected"] and res.n_edge == e["n_edge"]
    assert np.allclose(np.asarray(res.pruned, float).reshape(-1, 3)[:, :2], np.asarray(e["pruned"], float).reshape(-1, 3)[:, :2], atol=1e-6)
    assert np.allclose(np.asarray(res.pruned, float).reshape(-1, 3)[:, 2], np.asarray(e["pruned"], float).reshape(-1, 3)[:, 2], atol=1e-4)
    assert np.allclose(np.asarray(res.gap_steps, float), np.asarray(e["gap_steps"], float), atol=1e-6)
    assert np.allclose(np.asarray(res.instrument_steps, float), np.asarray(e["instrument_steps"], float), atol=1e-6)
    if departs:
        return check_departure(res, f)
    for k in ("start", "end", "kept_s"):
        assert abs(res.reference[k] - e["reference"][k]) <= 1e-6, k
    assert bool(res.reference["short"]) == e["reference"]["short"]
    assert list(res.control_ranges["edges"]) == e["control_ranges"]["edges"]
    assert bool(res.control_ranges["negative_coupling"]) == e["control_ranges"]["negative_coupling"]
    assert np.allclose(res.control_ranges["coefficients"], e["control_ranges"]["coefficients"], rtol=0, atol=m["atol_coef" + sfx])
    assert close_nan(res.dff, f["g"], atol=m["atol_g" + sfx]), f"max |d dF/F| = {max_abs(res.dff, f['g']):.3g}"
    S = pf.SUB
    # the baselines are defined at rejected samples too; from the own start compare them only where there are data
    assert np.all(np.isfinite(np.asarray(res.Pa))) and np.all(np.isfinite(np.asarray(res.Pb)))
    valid = (np.isfinite(f["Fa"]) & np.isfinite(f["Fb"]))[::S] if own_start else slice(None)
    assert np.allclose(np.asarray(res.Pa)[::S][valid], f["Pa_sub"][valid], rtol=m["rtol_P" + sfx], atol=0)
    assert np.allclose(np.asarray(res.Pb)[::S][valid], f["Pb_sub"][valid], rtol=m["rtol_P" + sfx], atol=0)
    assert np.allclose(np.asarray(res.control_ratio)[::S], f["N_sub"], rtol=0, atol=10 * m["atol_g" + sfx], equal_nan=True)


def check_departure(res, f):
    """The instrument step of an instrument_in_transition fixture: the transition it is merged
    with goes into both baselines with it, so that it no longer ends the reference segment, dF/F
    keeps the reference's level before the transition and has no step across it."""
    assert f["meta"]["transform"] == "instrument_step"
    s = float(f["meta"]["transform_arg"])
    diag = res.diagnostics
    (entry, h), = [(e, h) for e, h in zip(diag["transitions_with_fixed"], diag["h"]) if e[0] <= s <= e[1]]
    assert entry[0] < s
    e = f["meta"]["expected"]
    assert res.reference["start"] == pytest.approx(e["reference"]["start"], abs=1e-6)
    assert e["reference"]["end"] == pytest.approx(entry[0], abs=1e-6)
    assert res.reference["end"] > entry[1]
    hb = dict(zip(diag["fixed_steps"], diag["hb"]))[s]
    assert np.exp(hb) == pytest.approx(0.7, abs=0.01)
    t = np.asarray(f["t"], float)
    k = np.searchsorted(t, s, side="right")   # the first sample after the step
    Pa, Pb = np.asarray(res.Pa, float), np.asarray(res.Pb, float)
    assert Pa[k] / Pa[k - 1] == pytest.approx(np.exp(h), rel=1e-3)
    assert Pb[k] / Pb[k - 1] == pytest.approx(np.exp(hb), rel=1e-3)
    g, ref = 1 + np.asarray(res.dff, float), 1 + np.asarray(f["g"], float)
    before = (t > 100.0) & (t < entry[0] - 60.0)
    after = (t > entry[1] + 120.0) & (t < 2300.0)
    assert np.nanmedian(g[before] / ref[before]) == pytest.approx(1.0, abs=0.005)
    assert np.nanmedian(g[after]) / np.nanmedian(g[before]) == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("name", JOINT)
def test_joint_from_stored_start(name):
    f = pf.load_joint(FIXTURES, name)
    check(run(f, stored_start=True), f, own_start=False)


@pytest.mark.parametrize("name", [n for n in JOINT if pf.load_joint(FIXTURES, n)["meta"]["stable"]])
def test_joint_from_own_start(name):
    f = pf.load_joint(FIXTURES, name)
    check(run(f, stored_start=False), f, own_start=True)


@pytest.mark.parametrize("name", JOINT)
def test_starting_point(name):
    f = pf.load_joint(FIXTURES, name)
    x0, bounds = api.starting_point(f["t"], f["Fa"], f["Fb"])
    x0, bounds = np.asarray(x0, float), np.asarray(bounds, float)
    assert x0.shape == (8,) and bounds.shape == (8, 2)
    assert np.all(x0 >= bounds[:, 0]) and np.all(x0 <= bounds[:, 1])
    # the stored bounds were computed in float32
    assert np.allclose(bounds, f["bounds"], rtol=1e-5, atol=0)
    # parameters are not identified (an amplitude of 0 leaves its time constant free): compare the baselines,
    # to the reproducibility of the static fit across machines (PREFIT_RTOL)
    for sl in (slice(0, 4), slice(4, 8)):
        assert np.allclose(api.dblexp(f["t"], *x0[sl]), api.dblexp(f["t"], *f["x0_numpy"][sl]), rtol=PREFIT_RTOL, atol=0)


def test_inverted_is_minus_upright():
    f = pf.load_joint(FIXTURES, "bright3_noise_shift")
    up = api.joint_fit_arrays(f["t"], f["Fa"], f["Fb"], f["fs"], x0=f["x0"], bounds=f["bounds"])
    inv = api.joint_fit_arrays(f["t"], f["Fa"], f["Fb"], f["fs"], x0=f["x0"], bounds=f["bounds"], inverted_sensor=True)
    assert close_nan(inv.dff, -np.asarray(up.dff), atol=1e-12)


def test_defaults_are_the_fixture_defaults():
    """A call without min_step, n_starts and seed is the call the base fixtures were made with."""
    f = pf.load_joint(FIXTURES, "bright2_constant")
    assert (f["min_step"], f["n_starts"], f["seed"]) == (0.015, 32, 0)
    res = api.joint_fit_arrays(f["t"], f["Fa"], f["Fb"], f["fs"], x0=f["x0"], bounds=f["bounds"])
    check(res, f, own_start=False)


def test_fit_is_repeatable():
    """The random starts come from a seeded generator: the same call gives the same result."""
    f = pf.load_joint(FIXTURES, "bright2_signal_shift__eight_starts_seed3")
    a, b = run(f, stored_start=True), run(f, stored_start=True)
    assert np.array_equal(np.asarray(a.dff), np.asarray(b.dff), equal_nan=True)


@pytest.mark.parametrize("name", ["bright3_noise_shift__sensor_step_early", "bright3_noise_shift__sensor_step_late"])
def test_edge_rule_drops_transitions_at_the_ends(name):
    f = pf.load_joint(FIXTURES, name)
    assert f["meta"]["expected"]["n_edge"] >= 1
    res = run(f, stored_start=True)
    assert res.n_edge >= 1
    t0, t1 = f["t"][0], f["t"][-1]
    assert all(a - t0 > 60.0 and t1 - b > 60.0 for a, b in res.transitions)
    assert np.all(np.isfinite(np.asarray(res.dff)))


def test_pruning_follows_min_step():
    base, off = pf.load_joint(FIXTURES, "bright2_constant"), pf.load_joint(FIXTURES, "bright2_constant__no_pruning")
    r_on, r_off = run(base, stored_start=True), run(off, stored_start=True)
    assert len(r_on.pruned) >= 1 and len(r_off.pruned) == 0
    assert len(r_off.transitions) == len(r_on.transitions) + len(r_on.pruned)
    assert all(abs(step) < base["min_step"] for _, _, step in r_on.pruned)
    f = pf.load_joint(FIXTURES, "bright2_signal_shift__min_step_7pct")
    r = run(f, stored_start=True)
    assert all(abs(step) < 0.07 for _, _, step in r.pruned) and len(r.pruned) >= 1


def test_rejected_samples_stay_nan():
    f = pf.load_joint(FIXTURES, "bright2_constant__gaps")
    res = run(f, stored_start=True)
    assert np.array_equal(np.isnan(res.dff), ~(np.isfinite(f["Fa"]) & np.isfinite(f["Fb"])))
    assert f["meta"]["expected"]["n_nan"] == int(np.isnan(res.dff).sum())


def test_reference_window_sets_the_zero_level():
    f = pf.load_joint(FIXTURES, "bright2_signal_shift__reference_window")
    res = run(f, stored_start=True)
    w = f["reference_window"]
    inside = (f["t"] >= w[0]) & (f["t"] < w[1])
    # dF/F averages about zero over the window that defines the zero level
    assert abs(float(np.nanmean(np.asarray(res.dff)[inside]))) < 2e-3


@pytest.mark.parametrize("name", BASES[:1])
def test_inputs_are_validated(name):
    """Unusable input raises ValueError with a message, not an error from inside the optimiser."""
    f = pf.load_joint(FIXTURES, name)
    t, Fa, Fb, fs = f["t"], f["Fa"], f["Fb"], f["fs"]
    short = t < t[0] + 20.0
    with pytest.raises(ValueError):
        api.joint_fit_arrays(t[short], Fa[short], Fb[short], fs)
    with pytest.raises(ValueError):
        api.joint_fit_arrays(t, np.full_like(Fa, np.nan), Fb, fs)
    bad = Fa.copy()
    bad[500] = 0.0
    with pytest.raises(ValueError, match="positive"):
        api.joint_fit_arrays(t, bad, Fb, fs)
    with pytest.raises(ValueError):
        api.joint_fit_arrays(t, Fa[:-1], Fb, fs)
    with pytest.raises(ValueError):
        api.joint_fit_arrays(t, Fa, Fb, fs, n_starts=0)
    with pytest.raises(ValueError):
        api.joint_fit_arrays(t, Fa, Fb, fs, min_step=-0.01)
