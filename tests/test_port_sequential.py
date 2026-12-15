"""The sequential fit and the single-channel fit against their torch versions before 0.9.0.

Both fit a double exponential through all samples of a channel. The sequential fit then regresses
sensor on control with a robust regression and a constant:

    Pa, Pb          fitted baselines, each scaled so that mean(F / P) = 1
    const, slope    RLM of Fa / Pa on [1, Fb / Pb]   (statsmodels, default Huber norm)
    dff             Fa / Pa - (const + slope * Fb / Pb)

The stored tolerances are ten times the difference between the torch original and a float64 numpy
version of the same fit, measured when the fixtures were made. The tests use them with a floor of
``PREFIT_RTOL`` (1e-3): the double-exponential fit is reproducible across machines only to about
1e-4 (see conftest_port.py), and the regression coefficients and dF/F follow it. The single-channel
dF/F is compared within ``atol_g``.
"""
import numpy as np
import pytest

from conftest_port import BASES, FIXTURES, PREFIT_RTOL, api, pf


def tolerances(f):
    return {k: max(float(f["meta"]["sequential"][k]), PREFIT_RTOL) for k in ("rtol_P", "atol_g", "atol_coef")}

pytestmark = pytest.mark.skipif(not FIXTURES.exists(), reason="port fixtures not found (set PORT_FIXTURES)")


@pytest.mark.parametrize("name", BASES)
def test_sequential(name):
    f = pf.load_joint(FIXTURES, name)
    tol = tolerances(f)
    res = api.sequential_fit_arrays(f["t"], f["Fa"], f["Fb"])
    S = pf.SUB
    assert np.allclose(np.asarray(res.Pa)[::S], f["seq_Pa_sub"], rtol=tol["rtol_P"], atol=0)
    assert np.allclose(np.asarray(res.Pb)[::S], f["seq_Pb_sub"], rtol=tol["rtol_P"], atol=0)
    assert abs(res.const - float(f["seq_const"])) <= tol["atol_coef"]
    assert abs(res.slope - float(f["seq_slope"])) <= tol["atol_coef"]
    assert np.allclose(np.asarray(res.dff)[::S], f["seq_g_sub"], rtol=0, atol=tol["atol_g"])
    # definition
    dff = f["Fa"] / res.Pa - (res.const + res.slope * f["Fb"] / res.Pb)
    assert np.allclose(res.dff, dff, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", BASES)
def test_debleach(name):
    f = pf.load_joint(FIXTURES, name)
    tol = tolerances(f)
    res = api.debleach_arrays(f["t"], f["Fa"])
    S = pf.SUB
    assert np.allclose(np.asarray(res.P)[::S], f["debleach_P_sub"], rtol=tol["rtol_P"], atol=0)
    assert np.allclose(np.asarray(res.dff)[::S], f["debleach_dff_sub"], rtol=0, atol=tol["atol_g"])
    assert np.allclose(res.dff, f["Fa"] / res.P - 1.0, rtol=0, atol=1e-12)
    assert abs(float(np.mean(res.dff))) < 1e-9          # the baseline is scaled so that mean(F / P) = 1


def test_sequential_keeps_rejected_samples():
    f = pf.load_joint(FIXTURES, "bright2_constant__gaps")
    res = api.sequential_fit_arrays(f["t"], f["Fa"], f["Fb"])
    assert np.array_equal(np.isnan(res.dff), ~(np.isfinite(f["Fa"]) & np.isfinite(f["Fb"])))
