"""Shared helpers of the port tests (imported by them; not a pytest conftest)."""
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import port_fixtures as pf  # noqa: E402

FIXTURES = Path(os.environ.get("PORT_FIXTURES", HERE / "fixtures"))
api = importlib.import_module(os.environ.get("PORT_API", "port_api"))
JOINT = pf.joint_names(FIXTURES) if FIXTURES.exists() else []
BASES = [n for n in JOINT if "__" not in n]
# The static double-exponential fit (fit_dblexp: the joint fit's starting point, and the whole
# baseline of the sequential and single-channel fits) stops at scipy's default ftol, and rounding
# decides whether it takes one more iteration. Its baseline is therefore reproducible across
# machines only to about 1e-4 (largest seen: 1.2e-4, dim1_both sensor; a change of the input in the
# last bit gives the same on one machine). Tighter optimiser tolerances do not remove it. Tests of
# that fit's output use at least this tolerance, about nine times the largest difference seen.
PREFIT_RTOL = 1e-3


def close_nan(a, b, atol=0.0, rtol=0.0):
    """True when a and b have NaN in the same places and agree elsewhere."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    ok = ~np.isnan(a)
    return bool(np.all(np.abs(a[ok] - b[ok]) <= atol + rtol * np.abs(b[ok])))


def max_abs(a, b):
    return float(np.nanmax(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def template_frames(T):
    """data and events of the template fixture as behapy expects them."""
    datas, evs = {}, {}
    for key, t, y, onsets, kinds in T["recordings"]:
        datas[key] = pd.DataFrame({"dff": y}, index=pd.Index(pd.to_timedelta(t, unit="s"), name="time"))
        evs[key] = pd.DataFrame({"event_id": kinds}, index=pd.Index(pd.to_timedelta(onsets, unit="s"), name="onset"))
    data = pd.concat(datas, names=T["meta"]["id_names"])
    data.attrs["fs"] = T["fs"]
    events = pd.concat(evs, names=T["meta"]["id_names"])
    return data, events
