"""Regime presets: recording specifications drawn from a profile.

Each preset is a function ``preset(profile, rng, **options) ->
RecordingSpec``. The spectra of the artefact, its gain ``H(f)`` and the
ongoing sensor activity come from one entry of the profile
(``behapy.simulate.profiles``), drawn at random unless ``entry`` names
one; the light levels are drawn around the preset's own values, so
repeated calls give a cohort with spread between subjects. Presets are
named by regime:

- ``bright_clean_control``: bright sensor (~470 raw) and clean control
  (~450 raw); the floor is negligible.
- ``dim_control``: control at ~20 raw, where a coefficient of 1 adds
  control noise to the signal.
- ``stepped_control_power``: control power changed twice (three levels,
  ~4x range), with a light-off period before light-on.
- ``low_light``: both channels at ~30 raw; the floor dominates above
  1 Hz.
- ``inverted_control``: the control carries an inverted copy of the
  sensor signal (``r`` around -0.17).
- ``following_control``: bright control following the sensor signal by a
  few percent, with large sensor transients.

The light levels of the presets are in the units of ``default_profile``,
in which a bright channel is about 450 and the floor 0.01 raw**2 / Hz.
With a profile in other units, give the levels (``base_spec`` takes the
levels of the entry when none are given).

Modifiers change a specification in place and return it:
``with_dropouts``, ``with_coupling_steps``, ``with_tonic_shift``,
``with_shared_shift``, ``with_drift``, ``with_response_shapes``.

Response-shape variation between subjects and sessions (``ShapeSpread``,
``ShapeVariation``, ``SHAPE_SCENARIOS``): ``draw_shape_offsets`` draws
the offsets of one level (call it once per subject and once per
session), ``apply_shape_offsets`` turns base responses plus offsets into
the responses of one session, and ``with_response_shapes`` puts them and
the drawn parameters into a specification.

Response scale: ``default_responses`` sets each peak amplitude relative
to the ongoing activity (``RESPONSE_SNR``). That amplitude is the peak
before interval scaling, modulation and shape-variation draws.
``mean_target`` rescales responses so that the expected mean of the
realised amplitudes, over the events of a task (``expected_event_gain``)
and over the subject and session draws of a scenario
(``amplitude_draw_gain``), equals the amplitude it was given.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .model import (DEFAULT_FS, ChannelSpec, Dropout, FloorNoise, PowerSchedule, RecordingSpec,
                    SharedSpec)
from .profiles import ONGOING_SD_BAND, Profile
from .sensor import EventResponse, GammaKernel, ResponseKernel, SensorSpec, event_amplitudes
from .spectra import Spectrum

# Event responses. Shapes are gamma kernels peaking at 0.5 s and back near
# baseline by about 2 s (at 4% of the peak for order 2, 0.8% for order 3).
# The amplitudes (peak dF/F) are used only without an ongoing activity to
# scale them to (see default_responses).
DEFAULT_RESPONSES = {
    "press": dict(amplitude=0.004, time_to_peak=0.5, order=2.0),
    "reward": dict(amplitude=0.005, time_to_peak=0.5, order=3.0),
}
# Response peaks relative to the SD of the ongoing sensor activity of the
# profile entry (the true activity only, without the shared artefact or the
# channel noise) in ONGOING_SD_BAND: a reward is three times, a press once
# that SD.
RESPONSE_SNR = {"press": 1.0, "reward": 3.0}


def ongoing_sd(spectrum: Optional[Spectrum], band: Tuple[float, float] = ONGOING_SD_BAND) -> float:
    """SD (dF/F as a fraction) of the ongoing sensor activity in ``band`` (0 without a spectrum)."""
    if spectrum is None:
        return 0.0
    return float(np.sqrt(spectrum.band_variance(*band)))


# Orders of the three control power levels of stepped_control_power.
STEP_ORDERS = (("mid", "low", "high"), ("low", "mid", "high"), ("high", "low", "mid"),
               ("high", "mid", "low"))


def kernel_for_peak(time_to_peak: float, decay: float) -> ResponseKernel:
    """Difference-of-exponentials kernel with a given time to peak and decay."""
    if time_to_peak <= 0:
        raise ValueError("time_to_peak must be positive")
    if time_to_peak >= decay:
        raise ValueError("time_to_peak must be shorter than decay: the peak of "
                         "(1 - e^{-t/r}) e^{-t/d} is always before t = d")
    # Peak of (1 - e^{-t/r}) e^{-t/d} is at t = r ln(1 + d / r); solve for r.
    lo, hi = 1e-6, 1e6
    for _ in range(100):
        r = np.sqrt(lo * hi)
        tp = r * np.log1p(decay / r)
        lo, hi = (r, hi) if tp < time_to_peak else (lo, r)
    return ResponseKernel(rise=float(np.sqrt(lo * hi)), decay=decay)


def default_responses(scale: float = 1.0, cv: float = 0.3,
                      press_interval_scaling: Optional[Tuple[float, float, float]] = (0.5, 5.0, 0.5),
                      ongoing_sd: Optional[float] = None,
                      snr: Optional[Mapping[str, float]] = None) -> list[EventResponse]:
    """Responses to 'press' and 'reward' events.

    With ``ongoing_sd`` (the SD of the ongoing activity, ``ongoing_sd``),
    each peak amplitude is ``snr[event] * ongoing_sd * scale`` (``snr``
    defaults to ``RESPONSE_SNR``: reward 3, press 1). This is the default
    scale wherever a spec is built (``base_spec``). Without it, the fixed
    amplitudes of ``DEFAULT_RESPONSES`` (reward 0.5%, press 0.4% dF/F)
    times ``scale`` are used. The amplitude is the peak for a reward at
    the modulation reference and for a press after a long interval
    (``interval_scaling`` lowers it after short ones). ``mean_target``
    turns it into the expected mean of the realised amplitudes of a task
    and shape scenario instead.
    """
    snr = dict(RESPONSE_SNR if snr is None else snr)
    out = []
    for eid, p in DEFAULT_RESPONSES.items():
        amp = p["amplitude"] if ongoing_sd is None else snr[eid] * float(ongoing_sd)
        out.append(EventResponse(
            eid, amp * scale, GammaKernel(p["time_to_peak"], p["order"]),
            amplitude_cv=cv, interval_scaling=press_interval_scaling if eid == "press" else None))
    return out


# --- response-shape variation between subjects and sessions ---------------

SHAPE_FIELDS = ("latency", "time_to_peak", "order", "amplitude")


@dataclass
class ShapeSpread:
    """SDs of the offsets of one event type's response at one level (subject or session).

    Attributes:
        latency: SD of the shift of the response in seconds. With
            ``stretch_about='peak'`` (default) this is the SD of the peak time.
        time_to_peak: SD of ln(time to peak), i.e. of the log stretch of the
            kernel (rise and decay together for ``ResponseKernel``).
        order: SD of ln(order) of a ``GammaKernel`` (sharper or broader
            at the same time to peak; ignored for other kernels).
        amplitude: SD of ln(amplitude); the median amplitude is unchanged.
    """

    latency: float = 0.0
    time_to_peak: float = 0.0
    order: float = 0.0
    amplitude: float = 0.0

    def scaled(self, factor: float) -> "ShapeSpread":
        return ShapeSpread(*(factor * getattr(self, f) for f in SHAPE_FIELDS))

    def only(self, *fields: str) -> "ShapeSpread":
        """Copy with every spread except ``fields`` set to 0."""
        return ShapeSpread(*(getattr(self, f) if f in fields else 0.0 for f in SHAPE_FIELDS))


@dataclass
class ShapeVariation:
    """Hierarchical spread of response shapes: subject offsets plus session offsets.

    ``subject`` and ``session`` map event ids to ``ShapeSpread``; event
    types not listed do not vary. Offsets of different event types and
    fields are independent.
    """

    subject: Mapping[str, ShapeSpread] = field(default_factory=dict)
    session: Mapping[str, ShapeSpread] = field(default_factory=dict)

    def scaled(self, factor: float) -> "ShapeVariation":
        return ShapeVariation({k: v.scaled(factor) for k, v in self.subject.items()},
                              {k: v.scaled(factor) for k, v in self.session.items()})

    def only(self, *fields: str) -> "ShapeVariation":
        return ShapeVariation({k: v.only(*fields) for k, v in self.subject.items()},
                              {k: v.only(*fields) for k, v in self.session.items()})


# Spreads of the response shapes between subjects (one recording site each) and between the
# sessions of a subject. Latency is the shift of the peak time; time_to_peak the log stretch
# about the peak; order does not vary (a change of order is almost a stretch).
DEFAULT_SHAPE_SPREAD = ShapeVariation(
    subject={"press": ShapeSpread(latency=0.115, time_to_peak=0.311, order=0.0, amplitude=0.483),
             "reward": ShapeSpread(latency=0.043, time_to_peak=0.349, order=0.0, amplitude=0.497)},
    session={"press": ShapeSpread(latency=0.032, time_to_peak=0.059, order=0.0, amplitude=0.241),
             "reward": ShapeSpread(latency=0.029, time_to_peak=0.095, order=0.0, amplitude=0.189)},
)
# DEFAULT_SHAPE_SPREAD with the between-subject amplitude spread halved.
MODERATE_SHAPE_SPREAD = ShapeVariation(
    subject={k: replace(v, amplitude=0.5 * v.amplitude) for k, v in DEFAULT_SHAPE_SPREAD.subject.items()},
    session=dict(DEFAULT_SHAPE_SPREAD.session),
)
#: Named scenarios for testing template pooling. On the same generator state all draw the same
#: standard normals, so they differ only in the spreads:
#:   none       every session has the base shape (full pooling is optimal)
#:   latency    latency spreads only (a pooled template plus its time derivative fits to first
#:              order)
#:   realistic  DEFAULT_SHAPE_SPREAD: spreads of latency, time to peak and amplitude
#:   moderate   realistic, with the between-subject amplitude spread halved (shapes and session
#:              spreads unchanged), so that a single subject is more representative of the
#:              response scale
#:   large      twice the realistic spreads (shifts beyond the first-order range of a
#:              derivative term)
SHAPE_SCENARIOS: Dict[str, ShapeVariation] = {
    "none": DEFAULT_SHAPE_SPREAD.scaled(0.0),
    "latency": DEFAULT_SHAPE_SPREAD.only("latency"),
    "realistic": DEFAULT_SHAPE_SPREAD,
    "moderate": MODERATE_SHAPE_SPREAD,
    "large": DEFAULT_SHAPE_SPREAD.scaled(2.0),
}


def amplitude_draw_gain(variation: Optional[ShapeVariation], event_id: str) -> float:
    """Expected factor of the subject and session amplitude draws of one event type.

    The offsets are normal in log units, so the factor ``exp(subject + session)`` has the mean
    ``exp((sd_subject**2 + sd_session**2) / 2)`` (1 without variation).
    """
    if variation is None:
        return 1.0
    sd = [lvl[event_id].amplitude for lvl in (variation.subject, variation.session) if event_id in lvl]
    return float(np.exp(0.5 * sum(v * v for v in sd)))


def expected_event_gain(response: EventResponse, events) -> float:
    """Mean factor of the modulation and interval scaling of ``response`` over ``events``.

    ``events`` is a long sample of the task (an events table as from
    ``behapy.simulate.simulate_events``, with the modulation columns); the factor is the mean of
    the amplitudes ``behapy.simulate.sensor.event_amplitudes`` gives for a unit amplitude, before
    the trial-to-trial factor (which has mean 1). 1 for an event type absent from ``events``.
    """
    unit = replace(response, amplitude=1.0, amplitude_cv=0.0)
    tab = event_amplitudes(events, unit, np.random.default_rng(0))
    return float(tab["mean_amplitude"].mean()) if len(tab) else 1.0


def mean_target(responses: Sequence[EventResponse], events, variation: Optional[ShapeVariation] = None
                ) -> Tuple[list, Dict[str, dict]]:
    """Responses whose expected mean realised amplitude is the amplitude they were given.

    Each amplitude is divided by ``expected_event_gain`` (on ``events``, a long sample of the
    task) times ``amplitude_draw_gain`` (of ``variation``, the shape scenario whose offsets
    will be applied). Returns the responses and, per event id, the target, both gains and the new
    base amplitude.
    """
    out, gains = [], {}
    for r in responses:
        ge = expected_event_gain(r, events)
        gd = amplitude_draw_gain(variation, r.event_id)
        out.append(replace(r, amplitude=r.amplitude / (ge * gd)))
        gains[r.event_id] = {"target": r.amplitude, "event_gain": ge, "draw_gain": gd,
                             "base_amplitude": r.amplitude / (ge * gd)}
    return out, gains


def draw_shape_offsets(spreads: Mapping[str, ShapeSpread], rng: np.random.Generator,
                       event_ids: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, float]]:
    """Offsets of one level (one subject or one session) for each event type.

    Returns ``{event_id: {"latency": s, "log_time_to_peak": .., "log_order": ..,
    "log_amplitude": ..}}``. Four standard normals are drawn per event type
    (in sorted order of ``event_ids``, default the keys of ``spreads``)
    whatever the spreads, so the generator always advances by the same
    amount, and scenarios that differ only in spreads get proportional
    offsets on the same seed. Event types missing from ``spreads`` get zero
    offsets.
    """
    ids = sorted(event_ids if event_ids is not None else spreads)
    out = {}
    for eid in ids:
        z = rng.standard_normal(4)
        sp = spreads.get(eid, ShapeSpread())
        out[eid] = {"latency": float(sp.latency * z[0]), "log_time_to_peak": float(sp.time_to_peak * z[1]),
                    "log_order": float(sp.order * z[2]), "log_amplitude": float(sp.amplitude * z[3])}
    return out


def apply_shape_offsets(responses: Sequence[EventResponse], *offsets: Mapping[str, Mapping[str, float]],
                        stretch_about: str = "peak", min_order: float = 1.0
                        ) -> Tuple[list, Dict[str, dict]]:
    """Responses of one session: base responses with summed (subject, session, ...) offsets.

    The kernel is stretched by ``exp(log_time_to_peak)``. With
    ``stretch_about='peak'`` the latency is adjusted so that the peak stays
    at the base peak time plus the latency offset (width differences then
    leave the peak time unchanged; the onset moves and may precede the
    event); with ``'onset'`` the onset stays at the base latency plus the
    offset. The order is multiplied by ``exp(log_order)`` and kept at least
    ``min_order``; the amplitude by ``exp(log_amplitude)``. Modulation,
    interval scaling and trial-to-trial variation are kept.

    Returns the responses and, per event id, the drawn parameters
    (amplitude, latency, kernel parameters, peak time, the base values and
    the offsets of each level, ``offsets_0``, ``offsets_1``, ...).
    """
    if stretch_about not in ("peak", "onset"):
        raise ValueError("stretch_about must be 'peak' or 'onset'")
    out, record = [], {}
    for r in responses:
        off = {k: 0.0 for k in ("latency", "log_time_to_peak", "log_order", "log_amplitude")}
        for level in offsets:
            for k, v in level.get(r.event_id, {}).items():
                off[k] += v
        stretch = float(np.exp(off["log_time_to_peak"]))
        k0 = r.kernel
        if isinstance(k0, GammaKernel):
            order = max(k0.order * float(np.exp(off["log_order"])), min_order)
            k1 = replace(k0, time_to_peak=k0.time_to_peak * stretch, order=order,
                         length=None if k0.length is None else k0.length * stretch)
        elif isinstance(k0, ResponseKernel):
            k1 = replace(k0, rise=k0.rise * stretch, decay=k0.decay * stretch,
                         length=None if k0.length is None else k0.length * stretch)
        else:
            raise TypeError(f"cannot vary the shape of {type(k0).__name__}")
        latency = r.latency + off["latency"]
        if stretch_about == "peak":
            latency += k0.peak_time() - k1.peak_time()
        r1 = replace(r, kernel=k1, latency=latency, amplitude=r.amplitude * float(np.exp(off["log_amplitude"])))
        out.append(r1)
        rec = {"amplitude": r1.amplitude, "latency": r1.latency, "peak_time": r1.latency + k1.peak_time(),
               "kernel": type(k1).__name__, "stretch_about": stretch_about, "base_amplitude": r.amplitude,
               "base_latency": r.latency, "base_peak_time": r.latency + k0.peak_time()}
        if isinstance(k1, GammaKernel):
            rec.update(time_to_peak=k1.time_to_peak, order=k1.order,
                       base_time_to_peak=k0.time_to_peak, base_order=k0.order)
        else:
            rec.update(rise=k1.rise, decay=k1.decay, base_rise=k0.rise, base_decay=k0.decay)
        for i, level in enumerate(offsets):
            rec[f"offsets_{i}"] = dict(level.get(r.event_id, {}))
        record[r.event_id] = rec
    return out, record


def with_response_shapes(spec: RecordingSpec, responses: Sequence[EventResponse],
                         record: Optional[Mapping[str, dict]] = None) -> RecordingSpec:
    """Set the sensor responses and record the drawn shapes in ``meta['response_shapes']``."""
    spec.sensor = replace(spec.sensor, responses=list(responses))
    if record is not None:
        spec.meta = {**spec.meta, "response_shapes": {k: dict(v) for k, v in record.items()}}
    return spec


# --- presets ------------------------------------------------------------------

def _lognormal_level(rng: np.random.Generator, median: float, sd_log: float = 0.15) -> float:
    return float(median * np.exp(sd_log * rng.standard_normal()))


def base_spec(
    profile: Profile,
    rng: np.random.Generator,
    signal_level: Optional[float] = None,
    control_level: Optional[float] = None,
    duration: float = 1800.0,
    fs: float = DEFAULT_FS,
    entry: Union[int, str, None] = None,
    r: float = 0.0,
    control_type: str = "isosbestic",
    responses: Optional[Sequence[EventResponse]] = None,
    ongoing_scale: float = 1.0,
    artefact_scale: float = 1.0,
    bleaching_entry: Union[int, str, None] = None,
    light_on: float = 0.0,
    signal_name: str = "sensor",
    control_name: str = "control",
) -> RecordingSpec:
    """Specification with the spectra of one profile entry and the given light levels.

    Args:
        profile: The profile (``behapy.simulate.profiles``).
        rng: Generator for the entry, if it is drawn.
        signal_level, control_level: Mean raw levels over the lit part of
            the recording; None for those of the entry.
        duration: Length in seconds, light-off period included.
        fs: Sampling rate in Hz.
        entry: The profile entry (position or name); None draws one.
        r: Sensor coupling of the control (``S_b = 1 + r s``).
        control_type: behapy type of the control channel.
        responses: Event responses (default ``default_responses`` scaled
            to the entry's ongoing activity: reward 3x, press 1x its SD in
            0.02-7 Hz).
        ongoing_scale: Factor on the ongoing-signal variance.
        artefact_scale: Factor on the shared-artefact variance.
        bleaching_entry: Entry whose bleaching shapes are used (default:
            ``entry``).
        light_on: Time at which the light comes on.
        signal_name, control_name: Names of the channels.
    """
    e = profile.entry(entry, rng)
    b = e if bleaching_entry is None else profile.entry(bleaching_entry, rng)
    signal_level = e.signal_level if signal_level is None else signal_level
    control_level = e.control_level if control_level is None else control_level
    active = duration - light_on
    sig = ChannelSpec(signal_name, "signal", b.signal_bleaching.with_mean(signal_level, active),
                      FloorNoise(quadrature=profile.floor_signal), relative=profile.relative_signal)
    ctl = ChannelSpec(control_name, control_type, b.control_bleaching.with_mean(control_level, active),
                      FloorNoise(quadrature=profile.floor_control), sensor_coupling=r,
                      relative=profile.relative_control)
    ong = e.ongoing.scaled(ongoing_scale) if (e.ongoing is not None and ongoing_scale > 0) else None
    if responses is None:
        responses = default_responses(ongoing_sd=ongoing_sd(ong)) if ong is not None else default_responses()
    sensor = SensorSpec(responses=list(responses), ongoing=ong)
    spec = RecordingSpec(sig, ctl, SharedSpec(artefact=e.artefact.scaled(artefact_scale), gain=e.gain), sensor,
                         duration=duration, fs=fs, light_on=light_on)
    spec.meta.update({"profile_entry": e.name, "bleaching_entry": b.name, "r": r})
    return spec


def bright_clean_control(profile: Profile, rng: np.random.Generator, **kw) -> RecordingSpec:
    """Bright sensor (~470 raw) and clean control (~450 raw)."""
    return base_spec(profile, rng, _lognormal_level(rng, 470.0), _lognormal_level(rng, 450.0), **kw)


def dim_control(profile: Profile, rng: np.random.Generator, control_level: float = 21.0,
                **kw) -> RecordingSpec:
    """Sensor at ~50 raw and a dim control (~21 raw), where the floor matters."""
    return base_spec(profile, rng, _lognormal_level(rng, 50.0), _lognormal_level(rng, control_level), **kw)


def low_light(profile: Profile, rng: np.random.Generator, **kw) -> RecordingSpec:
    """Both channels at ~30 raw; the floor dominates above 1 Hz."""
    return base_spec(profile, rng, _lognormal_level(rng, 30.0), _lognormal_level(rng, 30.0), **kw)


def stepped_control_power(
    profile: Profile,
    rng: np.random.Generator,
    levels: Tuple[float, float, float] = (21.0, 49.0, 85.0),
    segment_range: Tuple[float, float] = (480.0, 840.0),
    light_off_range: Tuple[float, float] = (60.0, 590.0),
    order: Optional[Tuple[str, str, str]] = None,
    settle_tau: float = 5.0,
    **kw,
) -> RecordingSpec:
    """Control power stepped between three levels (low, mid, high raw), after a light-off period."""
    order = order or STEP_ORDERS[int(rng.integers(len(STEP_ORDERS)))]
    lv = dict(zip(("low", "mid", "high"), levels))
    seg = rng.uniform(*segment_range, size=3)
    light_on = float(rng.uniform(*light_off_range))
    duration = light_on + float(seg.sum())
    first = lv[order[0]]
    spec = base_spec(profile, rng, _lognormal_level(rng, 50.0), first, duration=duration,
                     light_on=light_on, **kw)
    t1 = light_on + seg[0]
    t2 = t1 + seg[1]
    spec.control.power = PowerSchedule([(t1, lv[order[1]] / first), (t2, lv[order[2]] / first)],
                                       settle_tau=settle_tau)
    spec.meta.update({"step_order": list(order), "step_times": [t1, t2],
                      "levels": [lv[o] for o in order]})
    return spec


def inverted_control(profile: Profile, rng: np.random.Generator, r_median: float = -0.17,
                     r_sd: float = 0.07, control_type: str = "isosbestic", **kw) -> RecordingSpec:
    """Control with an inverted copy of the sensor signal (a 405 nm channel off the isosbestic point)."""
    r = min(-0.01, r_median + r_sd * rng.standard_normal())
    kw.setdefault("ongoing_scale", 4.0)
    return base_spec(profile, rng, _lognormal_level(rng, 200.0, 0.5), _lognormal_level(rng, 200.0, 0.5),
                     r=r, control_type=control_type, **kw)


def following_control(profile: Profile, rng: np.random.Generator, r_range=(0.01, 0.05),
                      response_scale: float = 10.0, **kw) -> RecordingSpec:
    """Bright control that follows large sensor transients by a few percent."""
    kw.setdefault("responses", default_responses(scale=response_scale))
    r = float(rng.uniform(*r_range))
    return base_spec(profile, rng, _lognormal_level(rng, 470.0), _lognormal_level(rng, 450.0), r=r, **kw)


PRESETS = {
    "bright_clean_control": bright_clean_control,
    "dim_control": dim_control,
    "stepped_control_power": stepped_control_power,
    "low_light": low_light,
    "inverted_control": inverted_control,
    "following_control": following_control,
}


# --- modifiers -----------------------------------------------------------

def with_dropouts(spec: RecordingSpec, rng: np.random.Generator, rate_per_hour: float = 4.0,
                  duration_range=(1.0, 20.0), depth_range=(0.0, 0.5)) -> RecordingSpec:
    """Add transient losses of light (Poisson in time over the lit period)."""
    lit = spec.duration - spec.light_on
    n = rng.poisson(rate_per_hour * lit / 3600.0)
    onsets = np.sort(rng.uniform(spec.light_on + 30.0, spec.duration - 30.0, size=n))
    drops = [Dropout(float(t), float(rng.uniform(*duration_range)), float(rng.uniform(*depth_range)))
             for t in onsets]
    spec.shared.dropouts = list(spec.shared.dropouts) + drops
    return spec


def with_coupling_steps(spec: RecordingSpec, rng: np.random.Generator, rate_per_hour: float = 0.7,
                        sd_log: float = 0.1) -> RecordingSpec:
    """Abrupt shared steps of collected light (gain 1 in both channels)."""
    lit = spec.duration - spec.light_on
    n = rng.poisson(rate_per_hour * lit / 3600.0)
    times = np.sort(rng.uniform(spec.light_on + 60.0, spec.duration - 60.0, size=n))
    steps = [(float(t), float(np.exp(sd_log * rng.standard_normal()))) for t in times]
    spec.shared.coupling_steps = list(spec.shared.coupling_steps) + steps
    return spec


def with_tonic_shift(spec: RecordingSpec, knots: Sequence[Tuple[float, float]]) -> RecordingSpec:
    """Slow shifts of the sensor's tonic level, ``(time_s, dF/F)`` knots."""
    spec.sensor.tonic = list(knots)
    return spec


def with_shared_shift(spec: RecordingSpec, knots: Sequence[Tuple[float, float]]) -> RecordingSpec:
    """Slow shifts of the light collected in both channels, ``(time_s, factor)`` knots.

    Piecewise linear, gain 1 in both channels (e.g. a cable that twists
    over minutes and untwists slowly or within seconds).
    """
    spec.shared.shift = list(knots)
    return spec


def with_drift(spec: RecordingSpec, spectrum: Spectrum) -> RecordingSpec:
    """Slow shared drift with gain 1 in both channels (e.g. fibre twisting)."""
    spec.shared.drift = spectrum
    return spec


def shortened(spec: RecordingSpec, duration: float) -> RecordingSpec:
    """Copy with a shorter lit duration (light-off period kept)."""
    return replace(spec, duration=spec.light_on + duration)
