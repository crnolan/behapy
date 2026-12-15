"""behapy.simulate: events, spectra, the recording model, presets, profiles and writing.

The statistical tests simulate long series and compare band variances,
rates and spreads with the values the specification gives. The profile
tests simulate recordings from the default profile, preprocess them with
the joint fit and check that build_profile measures the profile again.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("KMP_AFFINITY", "disabled")

from behapy.dataset import Dataset, RecordingId  # noqa: E402
from behapy.fp import normalise  # noqa: E402
from behapy.fp.io import index_seconds  # noqa: E402
from behapy.simulate import presets as P  # noqa: E402
from behapy.simulate.events import (Outcome, RandomInterval, RandomRatio, ResponseProcess,  # noqa: E402
                                    annotate_runs, simulate_events)
from behapy.simulate.model import (Bleaching, ChannelSpec, Dropout, FloorNoise, PowerSchedule,  # noqa: E402
                                   RecordingSpec, SharedSpec, Simulation, simulate_recording, spec_to_dict)
from behapy.simulate.profiles import (Profile, ProfileEntry, build_profile, default_profile,  # noqa: E402
                                      measure_spectra, profile_grid, with_floor)
from behapy.simulate.sensor import (EventResponse, GammaKernel, Modulation, ResponseKernel,  # noqa: E402
                                    SensorSpec, sensor_signal)
from behapy.simulate.spectra import (Gain, Spectrum, apply_gain, band_variance_of_series,  # noqa: E402
                                     grid_edges, synthesize)
from behapy.simulate.write import load_truth, rejected_intervals, write_recording  # noqa: E402
from behapy.containers import Preprocessed  # noqa: E402

FS_LOW = 1017.2526245117188 / 64
FS_RAW = 1017.2526245117188
BANDS = [(0.02, 0.2), (0.2, 1.0), (1.0, 7.0)]


def _spec(fs, duration=1200.0, level_b=20.0, gain=None, floor=None, coupling=0.0, **kw):
    floor = floor or FloorNoise(light=Spectrum.flat(1e-3))
    return RecordingSpec(
        signal=ChannelSpec("sig", "signal", Bleaching(40.0, 0.2, 60.0), floor),
        control=ChannelSpec("ctl", "isosbestic", Bleaching(level_b, 0.1, 80.0), floor,
                            sensor_coupling=coupling),
        shared=SharedSpec(artefact=Spectrum.power_law(1e-6, 1.0),
                          gain=gain or Gain.constant(1.0)),
        duration=duration, fs=fs, **kw)


def _between(x: pd.Series, a: float, b: float) -> pd.Series:
    """The values of a series indexed by a TimedeltaIndex from ``a`` to ``b`` seconds."""
    t = index_seconds(x.index)
    return x[(t >= a) & (t <= b)]


# --- events -------------------------------------------------------------

def test_random_ratio_reward_probability():
    ev = simulate_events(RandomRatio(10), 36000, np.random.default_rng(0))
    press = ev.event_id == "press"
    assert ev.columns.tolist() == ["onset", "duration", "event_id", "n_responses", "elapsed",
                                   "response_number"]
    assert ev.attrs == {}
    # Variable rate: the session mean scatters around ``rate``.
    assert press.sum() / 36000 == pytest.approx(0.2, rel=0.15)
    assert (ev.event_id == "reward").sum() / press.sum() == pytest.approx(0.1, rel=0.1)
    assert np.diff(ev.onset[press]).min() >= 0.5


def test_random_interval_rate_and_arming():
    rng = np.random.default_rng(1)
    resp = ResponseProcess(rate=1.0, min_interval=0.2)
    ev = simulate_events(RandomInterval(20), 36000, rng, responses=resp,
                         outcome=Outcome(delay=(0.0, 0.0)))
    rew = ev.onset[ev.event_id == "reward"].to_numpy()
    # Mean inter-reward interval = interval + mean wait for the next response.
    assert np.diff(rew).mean() == pytest.approx(20 + 1.0, rel=0.1)
    # Every reward coincides with a response.
    assert np.isin(rew, ev.onset[ev.event_id == "press"].to_numpy()).all()


def _fano(t, duration, window):
    c = np.histogram(t, bins=np.arange(0, duration + window / 2, window))[0]
    return c.var() / c.mean()


def test_response_rate_fixed_and_variable():
    fixed = ResponseProcess(rate=0.2, min_interval=0.5, rate_sd=0.0)
    t = fixed.times(0.0, 36000.0, np.random.default_rng(4))
    assert t.size / 36000 == pytest.approx(0.2, rel=0.03)
    assert np.diff(t).min() >= 0.5
    assert _fano(t, 36000, 60) < 1.1
    var = ResponseProcess(rate=0.11, min_interval=0.2)  # defaults: rate_sd 0.8, 60 s
    fanos = [_fano(var.times(0.0, 2400.0, np.random.default_rng(s)), 2400, 60) for s in range(20)]
    assert 2.5 < np.median(fanos) < 5.5
    edges, r = var.rate_trace(0.0, 36000.0, np.random.default_rng(5))
    assert np.std(np.log(r)) == pytest.approx(0.8, rel=0.15)
    assert r.max() <= 0.9 / 0.2 + 1e-12


def test_annotate_runs_agent_perspective():
    # Presses at 1, 2, 3 earn a reward delivered at 4; the press at 3.5 falls in the
    # delivery delay and counts towards that reward. The next reward (zero delay)
    # coincides with its earning press at 6. The reward at 6.5 had no presses since 6.
    ev = pd.DataFrame({"onset": [1, 2, 3, 3.5, 4, 5, 6, 6, 6.5, 7],
                       "duration": 0.1,
                       "event_id": ["press", "press", "press", "press", "reward", "press", "press",
                                    "reward", "reward", "press"]})
    out = annotate_runs(ev.sample(frac=1, random_state=0), start=0.0).sort_index()
    rew = out[out.event_id == "reward"]
    assert rew.n_responses.tolist() == [4, 2, 0]
    assert rew.elapsed.tolist() == pytest.approx([4.0, 2.0, 0.5])
    assert out[out.event_id == "press"].response_number.tolist() == [1, 2, 3, 4, 1, 2, 1]
    assert np.isnan(annotate_runs(ev).loc[4, "elapsed"])  # NaN without start


def test_simulated_counts_consistent():
    ev, rate = simulate_events(RandomRatio(10), 7200, np.random.default_rng(6), start=100.0,
                               return_rate=True)
    rew = ev[ev.event_id == "reward"]
    press = ev[ev.event_id == "press"]
    assert rew.n_responses.sum() == (press.onset <= rew.onset.max()).sum()
    assert rew.elapsed.sum() == pytest.approx(rew.onset.max() - 100.0)
    # The last press of each run carries the run's count.
    run = np.searchsorted(rew.onset.to_numpy(), press.onset.to_numpy(), side="left")
    last = press.groupby(run).response_number.max()
    assert (last.loc[last.index < len(rew)].to_numpy()
            == rew.n_responses.to_numpy()[last.index[last.index < len(rew)]]).all()
    assert rate.columns.tolist() == ["time", "rate"] and rate.time.iloc[0] == 100.0
    # The same draws with and without the rate.
    again = simulate_events(RandomRatio(10), 7200, np.random.default_rng(6), start=100.0)
    pd.testing.assert_frame_equal(ev, again)


def test_events_reproducible():
    a = simulate_events(RandomRatio(5), 600, np.random.default_rng(3))
    b = simulate_events(RandomRatio(5), 600, np.random.default_rng(3))
    pd.testing.assert_frame_equal(a, b)


def test_gamma_kernel_shape():
    fs = 1000.0
    k = GammaKernel(0.5, 3.0).sample(fs)
    t = np.arange(k.size) / fs
    assert t[np.argmax(k)] == pytest.approx(0.5, abs=1e-3) and k.max() == pytest.approx(1.0)
    assert k[int(2.0 * fs)] < 0.01 and k[-1] < 1e-4
    assert GammaKernel(0.5, 2.0).sample(fs)[int(2.0 * fs)] == pytest.approx(0.040, abs=0.002)
    for r in P.default_responses():
        kk = r.kernel.sample(fs)
        assert np.argmax(kk) / fs == pytest.approx(0.5, abs=1e-3) and kk[int(2.0 * fs)] < 0.05


def test_modulation_gain():
    m = Modulation("n_responses", exponent=0.5, reference=10)
    assert m.gain(np.array([10.0, 40.0, 2.5])) == pytest.approx([1.0, 2.0, 0.5])
    assert Modulation("x", 0.0).gain(np.array([0.0, 3.0])) == pytest.approx([1.0, 1.0])
    assert Modulation("x", 0.5, 10, bounds=(0.25, 4)).gain(np.array([0.0, 1e4])) == pytest.approx([0.25, 4])
    with pytest.raises(ValueError):
        m.gain(np.array([np.nan]))
    with pytest.raises(ValueError):
        Modulation("x", -1.0).gain(np.array([0.0]))


def test_sensor_modulated_amplitudes():
    ev = simulate_events(RandomRatio(10), 3600, np.random.default_rng(7))
    resp = EventResponse("reward", 0.01, ResponseKernel(0.05, 0.3), amplitude_cv=0.0,
                         modulation=[Modulation("n_responses", 0.5, 10, bounds=(0.25, 4))])
    fs = 50.0
    s, tab = sensor_signal(SensorSpec([resp]), ev, int(3600 * fs), fs, np.random.default_rng(0))
    rew = ev[ev.event_id == "reward"]
    expect = 0.01 * np.clip((rew.n_responses.to_numpy() / 10) ** 0.5, 0.25, 4)
    assert tab.amplitude.to_numpy() == pytest.approx(expect)
    assert tab.mean_amplitude.to_numpy() == pytest.approx(expect)
    assert tab.n_responses.tolist() == rew.n_responses.tolist()
    with pytest.raises(KeyError):
        sensor_signal(SensorSpec([resp]), ev[["onset", "duration", "event_id"]], 100, fs,
                      np.random.default_rng(0))


def test_sensor_exact_onsets():
    fs = FS_LOW
    k = GammaKernel(0.4, 2.5)
    onsets = np.array([10.013, 20.5, 30.97])
    ev = pd.DataFrame({"onset": onsets, "event_id": "reward"})
    spec = SensorSpec([EventResponse("reward", 1.0, k, latency=-0.1)])
    n = int(40 * fs)
    s, tab = sensor_signal(spec, ev, n, fs, np.random.default_rng(0), exact_onsets=True)
    t = np.arange(n) / fs
    expect = sum(k.evaluate(t - (o - 0.1)) for o in onsets)
    assert np.abs(s - expect).max() < 1e-12
    assert len(tab) == 3
    nh = int(40 * FS_RAW)
    a, _ = sensor_signal(spec, ev, nh, FS_RAW, np.random.default_rng(0))
    b, _ = sensor_signal(spec, ev, nh, FS_RAW, np.random.default_rng(0), exact_onsets=True)
    assert np.abs(a - b).max() < 0.01


# --- spectra ------------------------------------------------------------

def test_grid_edges_half_octave():
    e = grid_edges(FS_LOW / 2)
    assert e[0] == 0.02 and np.allclose(e[1] / e[0], np.sqrt(2))
    assert e[-1] == pytest.approx(FS_LOW / 2)


@pytest.mark.parametrize("fs", [FS_LOW, FS_RAW])
def test_synthesize_band_variance(fs):
    spec = Spectrum.power_law(1e-5, 1.0)
    x = synthesize(spec, int(3600 * fs), fs, np.random.default_rng(0))
    for lo, hi in BANDS:
        assert band_variance_of_series(x, fs, lo, hi) == pytest.approx(spec.band_variance(lo, hi), rel=0.1)


def test_apply_gain():
    fs = FS_LOW
    x = synthesize(Spectrum.flat(1.0), int(3600 * fs), fs, np.random.default_rng(1))
    g = Gain(np.array([0.1, 0.5, 2.0]), np.array([1.0, 2.0, 0.5]))
    y = apply_gain(x, g, fs)
    for f0 in (0.1, 0.5, 2.0):
        lo, hi = f0 / 1.05, f0 * 1.05
        r = band_variance_of_series(y, fs, lo, hi) / band_variance_of_series(x, fs, lo, hi)
        assert np.sqrt(r) == pytest.approx(g(np.array([f0]))[0], rel=0.1)


def test_step_spectrum_preserves_band_means():
    low = np.array([1.0, 2.0, 4.0])
    high = np.array([2.0, 4.0, 8.0])
    dens = np.array([1.0, 1e-2, 1e-6])
    sp = Spectrum.from_components(low, high, dens)
    for lo_, hi_, d in zip(low, high, dens):
        assert sp.band_variance(lo_, hi_, n=4096) == pytest.approx(d * (hi_ - lo_), rel=0.01)
    fs = 32.0
    x = synthesize(sp, int(3600 * fs), fs, np.random.default_rng(0))
    assert band_variance_of_series(x, fs, 4.0, 8.0) == pytest.approx(4e-6, rel=0.1)


def test_spectrum_and_gain_round_trip():
    f = np.geomspace(0.001, 100, 50)
    for sp in (Spectrum.power_law(1e-5, 1.5), Spectrum.from_components([1.0, 2.0], [2.0, 4.0], [1.0, 0.5]),
               Spectrum.from_function(lambda x: 1 / (1 + x ** 2), units="u")):
        back = Spectrum.from_dict(json.loads(json.dumps(sp.to_dict())))
        np.testing.assert_array_equal(back(f), sp(f))
        assert back.units == sp.units
    g = Gain(np.array([0.1, 1.0]), np.array([1.0, 2.0]), below=0.5)
    np.testing.assert_array_equal(Gain.from_dict(json.loads(json.dumps(g.to_dict())))(f), g(f))


# --- model --------------------------------------------------------------

def test_seed_reproducible_and_streams_independent():
    a = simulate_recording(_spec(FS_LOW), seed=7)
    b = simulate_recording(_spec(FS_LOW), seed=7)
    pd.testing.assert_frame_equal(a.raw.data, b.raw.data)
    pd.testing.assert_frame_equal(a.truth, b.truth)
    # The entropy repeats the recording.
    c = simulate_recording(_spec(FS_LOW), seed=a.seed_entropy)
    pd.testing.assert_frame_equal(a.raw.data, c.raw.data)
    louder = _spec(FS_LOW, floor=FloorNoise(light=Spectrum.flat(4e-3)))
    d = simulate_recording(louder, seed=7)
    # Changing the floor leaves the artefact realisation unchanged.
    np.testing.assert_array_equal(a.truth["artefact_ctl"], d.truth["artefact_ctl"])


def test_a_seed_sequence_repeats_the_recording():
    spec = _spec(FS_LOW, duration=60.0)
    seed = np.random.SeedSequence([1, 2, 3])
    a = simulate_recording(spec, seed=seed)
    assert a.seed_entropy == (1, 2, 3)
    # the same SeedSequence again (it is not advanced), an equal one and the entropy
    assert seed.n_children_spawned == 0
    for again in (seed, np.random.SeedSequence([1, 2, 3]), a.seed_entropy, [1, 2, 3]):
        b = simulate_recording(spec, seed=again)
        pd.testing.assert_frame_equal(a.raw.data, b.raw.data)
    # a child of spawn has the entropy of its parent and is repeated by its spawn key
    child = np.random.SeedSequence(5).spawn(2)[1]
    c = simulate_recording(spec, seed=child)
    assert c.seed_entropy == 5
    d = simulate_recording(spec, seed=np.random.SeedSequence(5, spawn_key=(1,)))
    pd.testing.assert_frame_equal(c.raw.data, d.raw.data)
    parent = simulate_recording(spec, seed=5)
    assert not np.allclose(c.raw.data.to_numpy(), parent.raw.data.to_numpy())


def test_simulate_recording_exact_onsets():
    k = GammaKernel(0.4, 2.5)
    spec = _spec(FS_LOW, duration=40.0, sensor=SensorSpec([EventResponse("reward", 1.0, k)]))
    onsets = np.array([10.013, 20.5])  # between two samples
    ev = pd.DataFrame({"onset": onsets, "event_id": "reward"})
    near = simulate_recording(spec, ev, seed=3)
    exact = simulate_recording(spec, ev, seed=3, exact_onsets=True)
    t = np.arange(len(exact.truth)) / FS_LOW
    expect = sum(k.evaluate(t - o) for o in onsets)
    assert np.abs(exact.truth["dff"].to_numpy() - expect).max() < 1e-12
    assert np.abs(near.truth["dff"].to_numpy() - expect).max() > 1e-3
    # the noise is the same: only the responses moved
    np.testing.assert_array_equal(near.truth["noise_sig"], exact.truth["noise_sig"])


def test_simulation_is_a_raw_recording():
    sim = simulate_recording(_spec(FS_LOW, duration=60.0), seed=1)
    assert isinstance(sim, Simulation)
    assert sim.raw.fs == FS_LOW and sim.raw.signals == ["sig"]
    assert sim.raw.types == {"sig": "signal", "ctl": "isosbestic"}
    assert sim.raw.references == {"sig": "ctl", "ctl": None}
    assert isinstance(sim.raw.data.index, pd.TimedeltaIndex) and sim.raw.data.index.name == "time"
    assert index_seconds(sim.raw.data.index)[:3] == pytest.approx(np.arange(3) / FS_LOW)
    assert sim.truth.index.equals(sim.raw.data.index)
    assert sim.truth.columns.tolist() == ["dff", "baseline_sig", "artefact_sig", "noise_sig",
                                          "baseline_ctl", "artefact_ctl", "noise_ctl", "shared", "light"]
    assert sim.raw.data.attrs == {} and sim.truth.attrs == {}
    assert simulate_recording(_spec(FS_LOW, duration=60.0), seed=1, truth=False).truth is None
    bad = _spec(FS_LOW)
    bad.control.name = "sig"
    with pytest.raises(ValueError, match="both named"):
        simulate_recording(bad)


def test_floor_independent_of_level():
    fs = FS_LOW
    v = []
    for level in (10.0, 80.0):
        sim = simulate_recording(_spec(fs, level_b=level, duration=3600), seed=2)
        v.append(band_variance_of_series(sim.truth["noise_ctl"].to_numpy(), fs, 1, 7))
    assert v[0] == pytest.approx(v[1], rel=0.1)
    assert v[0] == pytest.approx(1e-3 * 6, rel=0.1)


def test_shared_component_scales_with_level():
    fs = FS_LOW
    sd = []
    for level in (10.0, 40.0):
        sim = simulate_recording(_spec(fs, level_b=level, floor=FloorNoise()), seed=3)
        resid = sim.raw.data["ctl"] - sim.truth["baseline_ctl"] * sim.truth["shared"]
        sd.append(np.sqrt(band_variance_of_series(resid.to_numpy(), fs, 0.2, 1.0)))
    assert sd[1] / sd[0] == pytest.approx(4.0, rel=0.05)


def test_gain_in_signal_channel():
    fs = FS_LOW
    g = Gain(np.array([0.05, 0.5, 3.0]), np.array([1.0, 2.0, 0.3]))
    sim = simulate_recording(_spec(fs, gain=g, duration=3600), seed=4)
    ma, mb = sim.truth["artefact_sig"].to_numpy(), sim.truth["artefact_ctl"].to_numpy()
    r = band_variance_of_series(ma, fs, 0.45, 0.55) / band_variance_of_series(mb, fs, 0.45, 0.55)
    assert np.sqrt(r) == pytest.approx(2.0, rel=0.05)


def test_band_content_independent_of_fs():
    v = []
    for fs in (FS_LOW, FS_RAW):
        sim = simulate_recording(_spec(fs, duration=1800), seed=5)
        v.append(band_variance_of_series(sim.truth["artefact_ctl"].to_numpy(), fs, 0.2, 1.0))
    assert v[0] == pytest.approx(v[1], rel=0.15)


def test_light_off_and_power_steps():
    fs = FS_LOW
    spec = _spec(fs, light_on=100.0)
    spec.control.power = PowerSchedule([(600.0, 4.0)], settle_tau=0.0)
    spec.control.floor = FloorNoise(dark=Spectrum.flat(1e-4), dark_offset=1.5)
    sim = simulate_recording(spec, seed=6)
    t = index_seconds(sim.truth.index)
    assert not sim.truth["light"][t < 100].any()
    assert sim.raw.data["ctl"][t < 100].mean() == pytest.approx(1.5, abs=0.05)
    P_ctl = sim.truth["baseline_ctl"]
    assert _between(P_ctl, 600.01, 610).mean() / _between(P_ctl, 590, 599.99).mean() == pytest.approx(4.0, rel=0.02)


def test_sensor_responses_and_coupling():
    fs = FS_LOW
    ev = pd.DataFrame({"onset": [100.0, 400.0], "duration": [0.3, 0.3], "event_id": ["press", "press"]})
    spec = _spec(fs, coupling=-0.2, floor=FloorNoise())
    spec.shared.artefact = None
    spec.sensor = SensorSpec([EventResponse("press", 0.05, ResponseKernel(0.1, 0.5))])
    sim = simulate_recording(spec, ev, seed=8)
    s = sim.truth["dff"].to_numpy()
    assert s.max() == pytest.approx(0.05, rel=0.01)
    a = sim.raw.data["sig"] / sim.truth["baseline_sig"] - 1
    b = sim.raw.data["ctl"] / sim.truth["baseline_ctl"] - 1
    i = int(np.argmax(s))
    assert a.iloc[i] == pytest.approx(0.05, rel=0.01)
    assert b.iloc[i] == pytest.approx(-0.01, rel=0.01)
    assert sim.responses.onset.tolist() == [100.0, 400.0]


def test_dropout_both_channels():
    spec = _spec(FS_LOW)
    spec.shared.dropouts = [Dropout(300.0, 5.0, depth=0.1)]
    d = simulate_recording(spec, seed=9).truth["shared"]
    assert _between(d, 301, 304).max() == pytest.approx(0.1)
    assert _between(d, 200, 290).min() == pytest.approx(1.0)


def test_shared_shift_both_channels():
    spec = P.with_shared_shift(_spec(FS_LOW), [(300.0, 1.0), (600.0, 0.8), (700.0, 0.8), (705.0, 1.0)])
    sim = simulate_recording(spec, seed=9)
    ref = simulate_recording(_spec(FS_LOW), seed=9)
    d = sim.truth["shared"]
    assert _between(d, 0, 299).max() == pytest.approx(1.0) and _between(d, 710, 1e9).min() == pytest.approx(1.0)
    assert _between(d, 450, 450.1).iloc[0] == pytest.approx(0.9, abs=1e-3)
    assert _between(d, 610, 690).max() == pytest.approx(0.8)
    # Same factor in both channels; nothing else changes (noise-free part).
    for ch in ("sig", "ctl"):
        clean = sim.raw.data[ch] - sim.truth[f"noise_{ch}"]
        clean_ref = ref.raw.data[ch] - ref.truth[f"noise_{ch}"]
        assert np.allclose(clean / clean_ref, d, rtol=1e-9)
    assert np.array_equal(sim.truth["dff"], ref.truth["dff"])


def test_magnitude_detector_light_off_and_on():
    fs = FS_LOW
    spec = _spec(fs, duration=2400.0, light_on=1200.0, floor=FloorNoise(quadrature=Spectrum.flat(1e-2)))
    spec.shared.artefact = None
    sim = simulate_recording(spec, seed=11)
    t = index_seconds(sim.truth.index)
    sigma2 = 1e-2 * fs / 2
    off = sim.raw.data["ctl"].to_numpy()[t < 1200]
    # Rayleigh mean of |n_x + i n_y|.
    assert off.mean() == pytest.approx(np.sqrt(sigma2 * np.pi / 2), rel=0.05)
    e_on = sim.truth["noise_ctl"].to_numpy()[t >= 1200]
    assert band_variance_of_series(e_on, fs, 1, 7) == pytest.approx(1e-2 * 6, rel=0.1)


def test_relative_noise_scales_with_level():
    fs = FS_RAW
    v = []
    for level in (10.0, 40.0):
        spec = _spec(fs, duration=300.0, level_b=level, floor=FloorNoise())
        spec.shared.artefact = None
        spec.control.relative = Spectrum.flat(1e-8)
        sim = simulate_recording(spec, seed=12)
        resid = (sim.raw.data["ctl"] - sim.truth["baseline_ctl"]).to_numpy()
        v.append(band_variance_of_series(resid, fs, 50, 400))
    assert v[1] / v[0] == pytest.approx(16.0, rel=0.1)


def test_spec_to_dict_is_json():
    spec = P.bright_clean_control(default_profile(), np.random.default_rng(0), fs=FS_LOW, duration=60.0)
    spec.shared.dropouts = [Dropout(10.0, 2.0)]
    d = json.loads(json.dumps(spec_to_dict(spec)))
    assert d["signal"]["name"] == "sensor" and d["shared"]["dropouts"][0]["onset"] == 10.0
    assert d["shared"]["gain"]["type"] == "Gain" and d["shared"]["artefact"]["type"] == "Spectrum"
    assert {r["kernel"]["type"] for r in d["sensor"]["responses"]} == {"GammaKernel"}
    assert d["meta"]["profile_entry"] == "default"


# --- presets ---------------------------------------------------------------

def _toy_profile():
    """Two entries on the half-octave grid; the second with twice the artefact."""
    low, high = profile_grid(FS_LOW, 200.0)
    k = np.arange(low.size)
    centre = np.sqrt(low * high)
    entries = []
    for name, scale in (("A", 1.0), ("B", 2.0)):
        entries.append(ProfileEntry(
            name, Spectrum.from_components(low, high, scale * 1e-5 / (1 + k + 1)),
            Gain(centre, np.where(centre > 0.5, 2.0, 1.0), below=1.0),
            Spectrum.from_components(low, high, 1e-5 * np.ones(k.size)),
            signal_level=100.0, control_level=80.0,
            signal_bleaching=Bleaching(1.0, 0.1, 100.0, 0.3, 2000.0),
            control_bleaching=Bleaching(1.0, 0.1, 100.0, 0.3, 2000.0)))
    floor = Spectrum.from_function(lambda f: 0.01 / (1 + (f / 6.0) ** 8))
    return Profile(entries, floor_signal=floor.scaled(1.4), floor_control=floor,
                   relative_control=Spectrum(np.array([8.0, 500.0]), np.array([1e-10, 1e-15]), below=0.0))


@pytest.mark.parametrize("name", ["bright_clean_control", "dim_control", "stepped_control_power",
                                  "low_light", "inverted_control", "following_control"])
def test_presets_build_and_simulate(name):
    profile = _toy_profile()
    rng = np.random.default_rng(0)
    kw = {"entry": "A", "fs": FS_LOW}
    if name == "stepped_control_power":
        kw.update(segment_range=(300, 300), light_off_range=(60, 60), order=("mid", "low", "high"))
    else:
        kw["duration"] = 600.0
    spec = P.PRESETS[name](profile, rng, **kw)
    assert spec.meta["profile_entry"] == "A"
    ev = simulate_events(RandomRatio(10), spec.duration, rng)
    sim = simulate_recording(spec, ev, seed=1)
    lit = sim.truth["light"].to_numpy()
    assert np.isfinite(sim.raw.data[["sensor", "control"]].to_numpy()).all()
    assert (sim.raw.data.loc[lit, ["sensor", "control"]] > 0).all().all()
    if name == "stepped_control_power":
        t = index_seconds(sim.truth.index)
        power = sim.truth["baseline_control"].to_numpy() / spec.control.bleaching(t - spec.light_on)
        lv = [power[(t > a) & (t < b)].mean() for a, b in ((100, 350), (400, 650), (700, 950))]
        assert lv[1] / lv[0] == pytest.approx(21 / 49, rel=0.05)
        assert lv[2] / lv[0] == pytest.approx(85 / 49, rel=0.05)
    if name == "inverted_control":
        assert spec.control.sensor_coupling < 0
    if name == "following_control":
        assert spec.control.sensor_coupling > 0


def test_base_spec_takes_the_entry():
    profile = _toy_profile()
    spec = P.base_spec(profile, np.random.default_rng(0), entry="B", duration=600.0, fs=FS_LOW)
    e = profile.entry("B")
    t = np.linspace(0, 600.0, 512)
    assert spec.signal.bleaching(t).mean() == pytest.approx(100.0, rel=1e-9)
    assert spec.control.bleaching(t).mean() == pytest.approx(80.0, rel=1e-9)
    assert spec.signal.bleaching.fast_amp == 0.1 and spec.control.bleaching.slow_tau == 2000.0
    f = np.array([0.1, 1.0])
    np.testing.assert_array_equal(spec.shared.artefact(f), e.artefact(f))
    np.testing.assert_array_equal(spec.shared.gain(f), e.gain(f))
    assert spec.signal.floor.quadrature is profile.floor_signal
    assert spec.control.relative is profile.relative_control and spec.signal.relative is None
    # an entry drawn at random, from the generator
    names = {P.base_spec(profile, np.random.default_rng(s), duration=60.0).meta["profile_entry"]
             for s in range(20)}
    assert names == {"A", "B"}


def test_modifiers():
    rng = np.random.default_rng(2)
    spec = P.bright_clean_control(_toy_profile(), rng, entry="A", fs=FS_LOW, duration=3600.0)
    P.with_dropouts(spec, rng, rate_per_hour=10)
    P.with_coupling_steps(spec, rng, rate_per_hour=5)
    assert len(spec.shared.dropouts) > 0 and len(spec.shared.coupling_steps) > 0
    sim = simulate_recording(spec, seed=3)
    assert sim.truth["shared"].min() < 1.0
    assert P.shortened(spec, 100.0).duration == 100.0


def test_kernel_for_peak():
    fs = 1000.0
    for tp, decay in ((1.2, 3.0), (1.95, 4.0), (0.3, 0.6)):
        k = P.kernel_for_peak(tp, decay).sample(fs)
        assert np.argmax(k) / fs == pytest.approx(tp, abs=2e-3)
    with pytest.raises(ValueError):
        P.kernel_for_peak(1.2, 1.0)


def test_response_scale_relative_to_ongoing():
    """Default amplitudes: reward 3x, press 1x the entry's ongoing SD (0.02-7 Hz); fixed without it."""
    r = {x.event_id: x.amplitude for x in P.default_responses(ongoing_sd=0.01)}
    assert r["reward"] == pytest.approx(0.03) and r["press"] == pytest.approx(0.01)
    fixed = {x.event_id: x.amplitude for x in P.default_responses()}
    assert fixed == pytest.approx({"press": 0.004, "reward": 0.005})
    profile = _toy_profile()
    for scale in (1.0, 4.0):
        spec = P.bright_clean_control(profile, np.random.default_rng(3), duration=60.0, ongoing_scale=scale,
                                      entry="A")
        sd = P.ongoing_sd(spec.sensor.ongoing)
        amp = {x.event_id: x.amplitude for x in spec.sensor.responses}
        assert amp["reward"] == pytest.approx(3 * sd) and amp["press"] == pytest.approx(sd)
    base = P.bright_clean_control(profile, np.random.default_rng(3), duration=60.0, entry="A")
    assert sd == pytest.approx(2 * P.ongoing_sd(base.sensor.ongoing))   # ongoing_scale scales variance


# --- response-shape variation ---------------------------------------------

def _shape_variation(scale=1.0):
    return P.ShapeVariation(
        subject={"press": P.ShapeSpread(0.10, 0.30, 0.20, 0.40), "reward": P.ShapeSpread(0.05, 0.35, 0.0, 0.50)},
        session={"press": P.ShapeSpread(0.02, 0.05, 0.10, 0.20), "reward": P.ShapeSpread(0.03, 0.10, 0.0, 0.20)},
    ).scaled(scale)


def _draw_cohort(variation, n_sub, n_ses, seed, **kw):
    rows = []
    for i, ss in enumerate(np.random.SeedSequence(seed).spawn(n_sub)):
        sub_ss, ses_ss = ss.spawn(2)
        sub = P.draw_shape_offsets(variation.subject, np.random.default_rng(sub_ss), ("press", "reward"))
        for j, s2 in enumerate(ses_ss.spawn(n_ses)):
            ses = P.draw_shape_offsets(variation.session, np.random.default_rng(s2), ("press", "reward"))
            _, rec = P.apply_shape_offsets(P.default_responses(), sub, ses, **kw)
            for eid, r in rec.items():
                rows.append(dict(subject=i, session=j, event_id=eid,
                                 **{k: v for k, v in r.items() if not isinstance(v, dict)}))
    return pd.DataFrame(rows)


def test_shape_draw_reproducible():
    a = _draw_cohort(_shape_variation(), 5, 3, seed=11)
    b = _draw_cohort(_shape_variation(), 5, 3, seed=11)
    c = _draw_cohort(_shape_variation(), 5, 3, seed=12)
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a.peak_time, c.peak_time)


def test_shape_offsets_proportional_across_scales():
    v = _shape_variation()
    a = P.draw_shape_offsets(v.subject, np.random.default_rng(3), ("press", "reward"))
    b = P.draw_shape_offsets(v.scaled(2.0).subject, np.random.default_rng(3), ("press", "reward"))
    c = P.draw_shape_offsets(v.only("latency").subject, np.random.default_rng(3), ("press", "reward"))
    for eid in a:
        for k in a[eid]:
            assert b[eid][k] == pytest.approx(2 * a[eid][k])
        assert c[eid]["latency"] == a[eid]["latency"] and c[eid]["log_time_to_peak"] == 0.0


def test_shape_spreads_as_specified():
    v = _shape_variation()
    d = _draw_cohort(v, 1500, 4, seed=5, min_order=0.01)
    for eid in ("press", "reward"):
        g = d[d.event_id == eid]
        su, se = v.subject[eid], v.session[eid]
        x = pd.DataFrame({"subject": g.subject, "peak": g.peak_time - g.base_peak_time,
                          "tp": np.log(g.time_to_peak / g.base_time_to_peak),
                          "order": np.log(g.order / g.base_order), "amp": np.log(g.amplitude / g.base_amplitude)})
        for col, s_sub, s_ses in (("peak", su.latency, se.latency), ("tp", su.time_to_peak, se.time_to_peak),
                                  ("order", su.order, se.order), ("amp", su.amplitude, se.amplitude)):
            within = x.groupby("subject")[col].var(ddof=1).mean()
            means = x.groupby("subject")[col].mean()
            between = means.var(ddof=1) - within / 4
            assert np.sqrt(within) == pytest.approx(s_ses, rel=0.05, abs=1e-12)
            assert np.sqrt(max(between, 0)) == pytest.approx(s_sub, rel=0.08, abs=0.01 * s_ses + 1e-12)
            assert abs(x[col].mean()) < 4 * np.sqrt(s_sub ** 2 + s_ses ** 2 / 4) / np.sqrt(1500) + 1e-12


def test_shape_zero_spread_unchanged():
    v = P.SHAPE_SCENARIOS["none"]
    base = P.default_responses()
    rng = np.random.default_rng(0)
    sub = P.draw_shape_offsets(v.subject, rng, ("press", "reward"))
    ses = P.draw_shape_offsets(v.session, rng, ("press", "reward"))
    out, rec = P.apply_shape_offsets(base, sub, ses)
    assert out == base
    out2, _ = P.apply_shape_offsets(base, *(P.draw_shape_offsets(_shape_variation(0.0).subject, rng)
                                            for _ in range(2)))
    assert out2 == base
    assert rec["reward"]["peak_time"] == rec["reward"]["base_peak_time"]


def test_shape_stretch_about_peak_or_onset():
    v = P.ShapeVariation(subject={"press": P.ShapeSpread(time_to_peak=0.3),
                                  "reward": P.ShapeSpread(time_to_peak=0.3)})
    d = _draw_cohort(v, 20, 2, seed=1)
    assert np.allclose(d.peak_time, d.base_peak_time)
    assert d.time_to_peak.std() > 0.05
    assert np.allclose(d.latency + d.time_to_peak, d.base_latency + d.base_time_to_peak)
    d2 = _draw_cohort(v, 20, 2, seed=1, stretch_about="onset")
    assert np.allclose(d2.latency, d2.base_latency)
    assert np.allclose(d2.time_to_peak, d.time_to_peak)


def test_shape_response_kernel_and_order_floor():
    base = [EventResponse("press", 0.01, ResponseKernel(0.1, 0.6)),
            EventResponse("reward", 0.01, GammaKernel(0.5, 1.2))]
    off = {"press": {"log_time_to_peak": np.log(2.0)}, "reward": {"log_order": -1.0}}
    out, rec = P.apply_shape_offsets(base, off)
    assert out[0].kernel.rise == pytest.approx(0.2) and out[0].kernel.decay == pytest.approx(1.2)
    assert rec["press"]["peak_time"] == pytest.approx(rec["press"]["base_peak_time"])
    assert out[1].kernel.order == 1.0


def test_shape_recorded_in_spec_and_simulation():
    rng = np.random.default_rng(4)
    spec = P.bright_clean_control(_toy_profile(), rng, entry="A", fs=FS_LOW, duration=300.0)
    resp, rec = P.apply_shape_offsets(P.default_responses(), {"reward": {"latency": 0.1, "log_time_to_peak": 0.2}})
    P.with_response_shapes(spec, resp, rec)
    ev = simulate_events(RandomRatio(10), spec.duration, rng)
    d = spec_to_dict(simulate_recording(spec, ev, seed=1).spec)
    rs = d["meta"]["response_shapes"]["reward"]
    assert rs["time_to_peak"] == pytest.approx(0.5 * np.exp(0.2))
    assert rs["peak_time"] == pytest.approx(0.6)
    kern = [r for r in d["sensor"]["responses"] if r["event_id"] == "reward"][0]
    assert kern["kernel"]["time_to_peak"] == pytest.approx(rs["time_to_peak"])
    assert kern["latency"] == pytest.approx(rs["latency"])


def test_mean_target_gains():
    """mean_target divides by the expected event gain (interval scaling, modulation) and draw gain."""
    # presses 1 s apart: interval factor 0.5 + 0.5 * (1 - 0.5) / 4.5 for all but the first
    ev = pd.DataFrame({"onset": np.arange(10.0), "duration": 0.0, "event_id": "press"})
    press = EventResponse("press", 0.02, GammaKernel(0.5, 2.0), amplitude_cv=0.3, interval_scaling=(0.5, 5.0, 0.5))
    f = 0.5 + 0.5 * 0.5 / 4.5
    assert P.expected_event_gain(press, ev) == pytest.approx((1 + 9 * f) / 10)
    # modulation: mean of the clipped gain over the events
    evr = pd.DataFrame({"onset": [0.0, 5.0, 9.0], "duration": 0.0, "event_id": "reward",
                        "n_responses": [1.0, 10.0, 40.0]})
    reward = EventResponse("reward", 0.03, GammaKernel(0.5, 3.0),
                           modulation=[Modulation("n_responses", 0.5, 10.0, (0.25, 4.0))])
    assert P.expected_event_gain(reward, evr) == pytest.approx((np.sqrt(0.1) + 1 + 2) / 3)
    # draw gain of a lognormal subject x session factor, and the moderate scenario
    v = P.SHAPE_SCENARIOS["moderate"]
    for eid in ("press", "reward"):
        assert v.subject[eid].amplitude == pytest.approx(0.5 * P.SHAPE_SCENARIOS["realistic"].subject[eid].amplitude)
        assert v.session[eid] == P.SHAPE_SCENARIOS["realistic"].session[eid]
        sd2 = v.subject[eid].amplitude ** 2 + v.session[eid].amplitude ** 2
        assert P.amplitude_draw_gain(v, eid) == pytest.approx(np.exp(sd2 / 2))
        rng = np.random.default_rng(1)
        z = rng.standard_normal((200000, 2))
        mc = np.exp(v.subject[eid].amplitude * z[:, 0] + v.session[eid].amplitude * z[:, 1]).mean()
        assert mc == pytest.approx(P.amplitude_draw_gain(v, eid), rel=0.01)
    assert P.amplitude_draw_gain(None, "press") == 1.0
    assert P.amplitude_draw_gain(P.SHAPE_SCENARIOS["none"], "press") == 1.0
    out, gains = P.mean_target([press], ev, v)
    assert out[0].amplitude == pytest.approx(0.02 / (P.expected_event_gain(press, ev) * P.amplitude_draw_gain(v, "press")))
    assert gains["press"]["target"] == pytest.approx(0.02)


# --- profiles ----------------------------------------------------------------

def test_default_profile():
    profile = default_profile()
    assert profile.names == ["default"]
    s = profile.summary().loc["default"]
    assert s.ongoing_sd == pytest.approx(0.0085, abs=3e-4)
    assert s.artefact_sd == pytest.approx(0.0036, abs=2e-4)
    assert s.signal_level == 450 and s.control_level == 450
    e = profile.entry("default")
    assert e.gain(np.array([0.01, 0.1, 0.5, 1.0, 1.5, 4.0, 20.0])) == pytest.approx([1, 1, 2, 2, 2, 1, 1])
    assert e.artefact(np.array([1.0]))[0] == pytest.approx(1e-6, rel=1e-3)
    assert e.artefact(np.array([0.001]))[0] == pytest.approx(1e-3, rel=1e-3)
    floor = profile.floor_control
    assert floor(np.array([0.01, 1.0]))[0] == pytest.approx(0.01, rel=1e-3)
    assert floor(np.array([6.0]))[0] == pytest.approx(0.005, rel=1e-2)
    assert floor(np.array([20.0]))[0] < 1e-5
    assert default_profile(bandwidth=3.0).floor_control(np.array([3.0]))[0] == pytest.approx(0.005, rel=1e-2)


def test_profile_entries_and_errors():
    profile = _toy_profile()
    assert profile.entry(1).name == "B" and profile.entry("A").name == "A"
    assert profile.entry(None, np.random.default_rng(0)).name in ("A", "B")
    with pytest.raises(KeyError, match="no entry 'C'"):
        profile.entry("C")
    with pytest.raises(ValueError):
        profile.entry()
    with pytest.raises(ValueError, match="at least one"):
        Profile([])
    with pytest.raises(ValueError, match="must differ"):
        Profile([profile.entries[0], profile.entries[0]])


def test_profile_save_and_load(tmp_path):
    for profile in (default_profile(), _toy_profile()):
        fn = profile.save(tmp_path / "sub" / "profile.json")
        assert b"\r\n" not in fn.read_bytes()
        back = Profile.load(fn)
        assert back.to_dict() == profile.to_dict()
        f = np.geomspace(1e-3, 400, 97)
        for a, b in zip(profile.entries, back.entries):
            for name in ("artefact", "ongoing"):
                np.testing.assert_array_equal(getattr(a, name)(f), getattr(b, name)(f))
            np.testing.assert_array_equal(a.gain(f), b.gain(f))
            assert a.signal_bleaching == b.signal_bleaching
    (tmp_path / "other.json").write_text(json.dumps({"format": "x", "version": 1}))
    with pytest.raises(ValueError, match="Not a profile"):
        Profile.load(tmp_path / "other.json")


def test_profile_grid():
    low, high = profile_grid(FS_LOW, 200.0)
    assert low[0] == pytest.approx(0.01) and high[0] == pytest.approx(0.02)
    assert np.allclose(low[1:], high[:-1])
    assert high[-1] == pytest.approx(0.02 * 2 ** 8.5) and high[-1] <= FS_LOW / 2
    low, high = profile_grid(FS_LOW, 800.0)
    assert low[:3] == pytest.approx([0.0025, 0.005, 0.01])


def _preprocessed(preset, seed, duration=2400.0, **kw):
    """A recording of the default profile, simulated at the analysis rate and fitted by the joint fit."""
    spec = preset(default_profile(), np.random.default_rng(seed), fs=FS_LOW, duration=duration, **kw)
    sim = simulate_recording(spec, None, seed=seed)
    return sim, normalise(sim.raw)


def _band_means(sp, low, high):
    return np.array([sp.band_variance(lo, hi, n=2048) / (hi - lo) for lo, hi in zip(low, high)])


def test_build_profile_measures_the_default_profile():
    """With the floor known, a bright recording gives back the artefact, gain, activity and bleaching."""
    sim, pre = _preprocessed(P.bright_clean_control, 1, duration=3600.0)
    profile = build_profile(pre, floor=0.01)
    (e,) = profile.entries
    d = default_profile().entry("default")
    assert e.name == "0:sensor" and e.meta["method"] == "joint" and e.meta["control"] == "control"
    low, high = np.array(e.meta["measured"]["low_hz"]), np.array(e.meta["measured"]["high_hz"])
    c = np.sqrt(low * high)
    band = (c > 0.05) & (c < 4.0)
    v0 = _band_means(e.artefact, low, high) / _band_means(d.artefact, low, high)
    s = _band_means(e.ongoing, low, high) / _band_means(d.ongoing, low, high)
    assert np.median(v0[band]) == pytest.approx(1.0, abs=0.1) and np.all(np.abs(np.log(v0[band])) < 0.4)
    assert np.median(s[band]) == pytest.approx(1.0, abs=0.1) and np.all(np.abs(np.log(s[band])) < 0.4)
    gain = (c > 0.2) & (c < 3.5)
    assert e.gain(c[gain]) == pytest.approx(d.gain(c[gain]), rel=0.2)
    assert e.signal_level == pytest.approx(sim.truth["baseline_sensor"].mean(), rel=0.02)
    assert e.control_level == pytest.approx(sim.truth["baseline_control"].mean(), rel=0.02)
    for got, true in ((e.signal_bleaching, sim.spec.signal.bleaching),
                      (e.control_bleaching, sim.spec.control.bleaching)):
        t = np.linspace(0, 3600, 50)
        shape = lambda b: b(t) / b(t)[-1]  # noqa: E731
        assert shape(got) == pytest.approx(shape(true), rel=0.03)
    # the floor of the profile is that number within the measured band
    assert profile.floor_control(np.array([1.0]))[0] == pytest.approx(0.01)
    assert profile.floor_control(np.array([20.0]))[0] == 0.0
    # with_floor measures the same again from the spectra the entry keeps
    again = with_floor(build_profile(pre), 0.01)
    f = np.geomspace(0.005, 7, 40)
    np.testing.assert_allclose(again.entries[0].artefact(f), e.artefact(f), rtol=1e-12)
    np.testing.assert_allclose(again.entries[0].gain(f), e.gain(f), rtol=1e-12)


def test_build_profile_without_floor_reproduces_the_recording():
    """With a floor of 0, a simulation of the profile at its levels has the measured spectra.

    Here the floor of a dim control goes into the artefact. The cross
    spectrum is checked by its median only: where the coherence is low its
    estimate scatters widely from band to band.
    """
    _, pre = _preprocessed(P.dim_control, 2)
    first = build_profile(pre)
    assert first.floor_control is None and first.floor_signal is None
    (e,) = first.entries
    spec = P.base_spec(first, np.random.default_rng(0), entry=0, fs=FS_LOW, duration=2400.0)
    assert spec.signal.floor.quadrature is None
    sim = simulate_recording(spec, None, seed=5)
    assert sim.truth["baseline_control"].mean() == pytest.approx(e.control_level, rel=0.01)
    second = measure_spectra(normalise(sim.raw), "sensor")
    m = e.meta["measured"]
    low = np.array(m["low_hz"])
    band = (low >= 0.02) & (low < 3.0)
    for key in ("psd_control", "psd_signal", "csd"):
        ratio = np.array(second[key])[band] / np.array(m[key])[band]
        assert np.median(ratio) == pytest.approx(1.0, abs=0.15), key
        if key != "csd":
            assert np.all(np.abs(np.log(ratio)) < 0.4), key


def test_build_profile_skips_signals_without_baselines():
    sim = simulate_recording(_spec(FS_LOW, duration=300.0), seed=1)
    data = pd.DataFrame({("sig", "dff"): np.zeros(len(sim.raw.data)), ("sig", "raw"): sim.raw.data["sig"].to_numpy()},
                        index=sim.raw.data.index)
    data.columns = pd.MultiIndex.from_tuples(data.columns, names=["signal", "quantity"])
    pre = Preprocessed(data=data, fs=FS_LOW, fits={"sig": {"method": "detrend"}}, types=sim.raw.types,
                       references=sim.raw.references)
    with pytest.raises(ValueError, match="No signal"):
        build_profile([pre])
    with pytest.raises(KeyError, match="'detrend'"):
        build_profile([pre], signals=["sig"])
    with pytest.raises(TypeError, match="item 0"):
        build_profile([sim.raw])
    # a recording shorter than the shortest segment is left out
    pre = normalise(simulate_recording(_spec(FS_LOW, duration=300.0), seed=1).raw)
    assert measure_spectra(pre, "sig", segment_s=400.0, min_segment_s=400.0) is None
    with pytest.raises(ValueError, match="No signal"):
        build_profile(pre, segment_s=400.0, min_segment_s=400.0)
    assert build_profile(pre, segment_s=400.0).entries[0].meta["segment_s"] < 300.0


# --- writing -----------------------------------------------------------------

def test_write_recording_and_read_it_with_dataset(tmp_path):
    """Session and channel names with dots keep their names; Dataset reads every file back."""
    spec = _spec(FS_LOW, duration=300.0, light_on=20.0)
    spec.signal.name, spec.control.name = "dLight", "dLight.iso"
    spec.shared.dropouts = [Dropout(100.0, 5.0)]
    ev = simulate_events(RandomRatio(5), 280.0, np.random.default_rng(0), start=20.0)
    sim = simulate_recording(spec, ev, seed=3)
    rec = RecordingId("1", "Mag.1", "Mag", "1", "LDMS")
    written = write_recording(sim, tmp_path, rec, events=ev, rejected=rejected_intervals(sim))
    assert len(written) == 2 * 2 + 1 + 1 + 2
    for fn in written:
        if fn.suffix in (".json", ".csv"):
            assert b"\r\n" not in fn.read_bytes(), fn
    ds = Dataset(tmp_path)
    assert ds.recordings() == [rec]
    raw = ds.load_raw(rec)
    assert raw.fs == FS_LOW and raw.references == {"dLight": "dLight.iso", "dLight.iso": None}
    assert raw.types == {"dLight": "signal", "dLight.iso": "isosbestic"}
    for ch in ("dLight", "dLight.iso"):
        assert np.allclose(raw.data[ch].to_numpy(), sim.raw.data[ch].to_numpy(), rtol=1e-6)
    assert raw.data.index.equals(sim.raw.data.index)
    loaded = ds.load_events(rec)
    assert len(loaded) == len(ev)
    assert sorted(ds.load_rejections(rec)) == sorted(
        __import__("intervaltree").IntervalTree.from_tuples(rejected_intervals(sim)))
    assert rejected_intervals(sim) == [(0.0, 21.0), (98.8, 106.2)]
    truth, meta = load_truth(tmp_path, rec)
    assert truth.columns.tolist() == sim.truth.columns.tolist() and truth.index.equals(sim.truth.index)
    assert np.allclose(truth["dff"], sim.truth["dff"], atol=1e-7) and truth["light"].dtype == bool
    assert meta["seed_entropy"] == sim.seed_entropy and meta["spec"]["signal"]["name"] == "dLight"
    assert meta["fs"] == FS_LOW and isinstance(meta["responses"], pd.DataFrame)
    # the truth is not a derivative of the project
    assert ds.derivatives() == []


def test_write_recording_options(tmp_path):
    sim = simulate_recording(_spec(FS_LOW, duration=60.0), seed=1, truth=False)
    rec = RecordingId("a", "b", "c", "1", "x")
    with pytest.raises(ValueError, match="no ground truth"):
        write_recording(sim, tmp_path, rec)
    written = write_recording(sim, tmp_path, rec, rejected=None, truth=False)
    assert len(written) == 4
    assert Dataset(tmp_path).load_rejections(rec) is None
    write_recording(sim, tmp_path, rec, truth=False)
    assert len(Dataset(tmp_path).load_rejections(rec)) == 0
    # the entropy of a SeedSequence made from a sequence of numbers is read back as a tuple
    sim = simulate_recording(_spec(FS_LOW, duration=60.0), seed=np.random.SeedSequence([4, 5]))
    write_recording(sim, tmp_path, rec)
    _, meta = load_truth(tmp_path, rec)
    assert meta["seed_entropy"] == (4, 5)


def test_simulated_project_preprocesses_and_profiles(tmp_path):
    """write_recording, then Dataset.preprocess, then build_profile on the derivative."""
    profile = default_profile()
    ds = Dataset(tmp_path)
    recs = []
    for i in range(2):
        rng = np.random.default_rng(i)
        spec = P.bright_clean_control(profile, rng, duration=900.0, light_on=5.0)
        ev = simulate_events(RandomRatio(10), spec.duration - spec.light_on, rng, start=spec.light_on)
        sim = simulate_recording(spec, ev, seed=i)
        rec = RecordingId(f"sim{i}", "1", "RR10", "1", "site")
        write_recording(sim, tmp_path, rec, events=ev, rejected=rejected_intervals(sim), truth=False)
        assert ds.preprocess(rec, "fit")
        recs.append(rec)
    der = ds.derivative("fit")
    assert len(der.events) > 0
    built = build_profile(der)
    assert built.names == [f"{rec.stem}:sensor" for rec in recs]
    assert built.entries[0].meta["recording"]["subject"] == "sim0"
    assert built.entries[0].meta["duration_s"] == pytest.approx(894, abs=2)
