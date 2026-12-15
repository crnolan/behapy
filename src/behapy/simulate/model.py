"""Two-channel fibre photometry recording model.

For channel ``c`` (sensor ``a`` or control ``b``), in raw fluorescence
units::

    F_c(t) = P_c(t) * L_c(t) * D(t) * S_c(t) * (1 + m_c(t)) + e_c(t)

- ``P_c``: bleaching baseline (``Bleaching``), sets the light level.
- ``L_c``: excitation power schedule (``PowerSchedule``).
- ``D``: slow shared drift, piecewise-linear shifts, coupling steps and
  dropouts, gain 1 in both channels (``SharedSpec``).
- ``S_c = 1 + k_c * s``: sensor term; ``s`` is the true dF/F
  (``behapy.simulate.sensor``), ``k_a = 1`` (``-1`` for a sensor whose
  fluorescence falls with activity) and ``k_b = r`` (0 for an isosbestic
  control, negative for a control carrying an inverted copy of the
  signal, small positive for a control that follows it).
- ``m_b``: shared multiplicative artefact seen by the control (motion,
  haemodynamic and optical modulation); ``m_a`` is ``m_b`` filtered with
  the real, zero-phase gain ``H(f)``.
- ``e_c``: noise in raw units that does not depend on the light level,
  independent between channels. By default it enters through a
  magnitude detector, ``F = |clean + n_x + i n_y|``, with quadrature
  noises ``n_x``, ``n_y`` of spectrum ``N(f)``: with the light on this is
  additive noise of spectrum ``N(f)``, with the light off it is
  Rayleigh-distributed, as the output of a lock-in amplifier is.
  Optional extra additive terms and shot noise.

A per-channel multiplicative noise ``(1 + u_c)`` with its own spectrum
can model light-proportional noise of each channel, independent between
channels (for example above the band of the shared artefact).

The light-level independence of ``e_c`` is the property that makes dim
controls noisy relative to their shared component.

Each random component is drawn from its own stream of one
``numpy.random.SeedSequence``, so changing one component's settings does
not change the realisation of the others.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..containers import Raw
from .sensor import SensorSpec, sensor_signal
from .spectra import Gain, Spectrum, synthesize, synthesize_with_gain

# 1017.2526 Hz, the rate of the demodulated streams of a TDT system
DEFAULT_FS = 24414.0625 / 24

# Stream indices of the SeedSequence; fixed so that realisations are
# stable when components are switched on or off.
_STREAMS = ("sensor", "artefact", "drift", "floor_a", "floor_b", "shot_a", "shot_b", "spare",
            "quad_a", "quad_b", "rel_a", "rel_b")


@dataclass
class Bleaching:
    """Bleaching baseline ``level * (1 + fast_amp e^(-t/fast_tau) + slow_amp e^(-t/slow_tau))``.

    ``t`` is the time since light-on; ``level`` is the asymptotic raw
    level.
    """

    level: float
    fast_amp: float = 0.0
    fast_tau: float = 60.0
    slow_amp: float = 0.0
    slow_tau: float = 1200.0

    def __call__(self, t: np.ndarray) -> np.ndarray:
        t = np.maximum(t, 0.0)
        return self.level * (1.0 + self.fast_amp * np.exp(-t / self.fast_tau)
                             + self.slow_amp * np.exp(-t / self.slow_tau))

    def with_mean(self, mean_level: float, duration: float) -> "Bleaching":
        """Copy whose mean over the first ``duration`` seconds is ``mean_level``."""
        t = np.linspace(0.0, max(duration, 0.0), 512)
        shape = Bleaching(1.0, self.fast_amp, self.fast_tau, self.slow_amp, self.slow_tau)(t)
        return Bleaching(mean_level / float(shape.mean()), self.fast_amp, self.fast_tau,
                         self.slow_amp, self.slow_tau)


@dataclass
class PowerSchedule:
    """Piecewise-constant excitation power factor.

    ``steps`` are ``(time_s, factor)`` pairs; the factor is 1 before the
    first step. Each change settles exponentially with ``settle_tau``
    seconds (0 for an instantaneous step).
    """

    steps: Sequence[Tuple[float, float]] = ()
    settle_tau: float = 5.0

    def __call__(self, t: np.ndarray) -> np.ndarray:
        out = np.ones_like(t, dtype=float)
        prev = 1.0
        for t_step, factor in sorted(self.steps):
            after = t >= t_step
            if self.settle_tau > 0:
                w = 1.0 - np.exp(-(t[after] - t_step) / self.settle_tau)
            else:
                w = 1.0
            out[after] = out[after] * (prev + (factor - prev) * w) / prev
            prev = factor
        return out


@dataclass
class FloorNoise:
    """Noise of one channel in raw units that does not scale with light.

    Attributes:
        quadrature: Spectrum ``N(f)`` of each quadrature noise of the
            magnitude detector (raw**2 / Hz); None for no detector noise.
        dark: PSD of extra additive noise present at all times
            (raw**2 / Hz).
        light: PSD of extra additive noise present with the light on
            (raw**2 / Hz).
        dark_offset: Constant added to the output (raw).
        shot: Shot-noise density per raw unit (raw**2 / Hz per raw):
            white noise with PSD ``shot * F``.
    """

    quadrature: Optional[Spectrum] = None
    dark: Optional[Spectrum] = None
    light: Optional[Spectrum] = None
    dark_offset: float = 0.0
    shot: float = 0.0


@dataclass
class ChannelSpec:
    """One photometry channel.

    Attributes:
        name: Channel name (column name and channel label of the files).
        type: behapy channel type: 'signal', 'isosbestic', 'control' or
            'ratiometric'.
        bleaching: Baseline (sets the raw light level).
        floor: Additive noise.
        power: Excitation power schedule.
        sensor_coupling: ``k`` in ``S = 1 + k s``.
        relative: Spectrum of channel-specific multiplicative noise ``u``
            (ratio**2 / Hz), or None.
    """

    name: str
    type: str
    bleaching: Bleaching
    floor: FloorNoise = field(default_factory=FloorNoise)
    power: PowerSchedule = field(default_factory=PowerSchedule)
    sensor_coupling: float = 1.0
    relative: Optional[Spectrum] = None


@dataclass
class Dropout:
    """Transient loss of collected light in both channels.

    The shared factor falls to ``depth`` (fraction of normal) with
    ``edge`` second cosine ramps.
    """

    onset: float
    duration: float
    depth: float = 0.2
    edge: float = 0.2


@dataclass
class SharedSpec:
    """Variation shared by both channels.

    Attributes:
        artefact: PSD of the control's multiplicative artefact ``m_b``
            (ratio**2 / Hz).
        gain: ``H(f)``, gain of the artefact in the sensor channel
            relative to the control (``m_a = H * m_b``).
        drift: PSD of slow shared drift with gain 1 in both channels
            (ratio**2 / Hz), or None.
        coupling_steps: ``(time_s, factor)`` multiplicative steps of the
            collected light in both channels (e.g. a fibre coupling
            change); each factor applies from its time onward.
        dropouts: Transient losses of light (``Dropout``).
        min_factor: Lower limit applied to ``1 + m`` and ``D``.
        shift: Piecewise-linear factor on the collected light in both
            channels as ``(time_s, factor)`` knots (held beyond the
            ends); empty for none. Used for slow shifts of the shared
            level, e.g. a patch cable that twists over minutes and then
            untwists slowly or within seconds.
    """

    artefact: Optional[Spectrum] = None
    gain: Gain = field(default_factory=lambda: Gain.constant(1.0))
    drift: Optional[Spectrum] = None
    coupling_steps: Sequence[Tuple[float, float]] = ()
    dropouts: Sequence[Dropout] = ()
    min_factor: float = 0.05
    shift: Sequence[Tuple[float, float]] = ()


@dataclass
class RecordingSpec:
    """A complete two-channel recording.

    Attributes:
        signal: Sensor channel.
        control: Control channel.
        shared: Shared variation.
        sensor: True sensor signal.
        duration: Length in seconds (including any light-off period).
        fs: Sampling rate in Hz (default ``DEFAULT_FS``).
        light_on: Time at which the excitation light comes on; before it
            the channels hold only the dark offset and dark noise.
        light_off: Time at which the light goes off again, or None.
        meta: Free-form information (e.g. what a preset drew).
    """

    signal: ChannelSpec
    control: ChannelSpec
    shared: SharedSpec = field(default_factory=SharedSpec)
    sensor: SensorSpec = field(default_factory=SensorSpec)
    duration: float = 1800.0
    fs: float = DEFAULT_FS
    light_on: float = 0.0
    light_off: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)


def _streams(seed: Union[int, Sequence[int], np.random.SeedSequence, None]) -> Tuple[Dict[str, np.random.Generator], np.random.SeedSequence]:
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    # The streams are spawned from a copy, so that one SeedSequence gives the same streams
    # however often it is used, and the caller's is not advanced.
    base = np.random.SeedSequence(ss.entropy, spawn_key=ss.spawn_key, pool_size=ss.pool_size)
    return {name: np.random.default_rng(child) for name, child in zip(_STREAMS, base.spawn(len(_STREAMS)))}, ss


def _seed_entropy(ss: np.random.SeedSequence) -> Union[int, Tuple[int, ...]]:
    """The entropy of ``ss``: an int, or a tuple of ints for a SeedSequence made from a
    sequence of numbers."""
    if isinstance(ss.entropy, (int, np.integer)):
        return int(ss.entropy)
    return tuple(int(x) for x in ss.entropy)


def _dropout_factor(t: np.ndarray, dropouts: Sequence[Dropout]) -> np.ndarray:
    out = np.ones_like(t)
    for d in dropouts:
        t0, t1 = d.onset, d.onset + d.duration
        w = np.zeros_like(t)
        core = (t >= t0) & (t <= t1)
        w[core] = 1.0
        if d.edge > 0:
            up = (t > t0 - d.edge) & (t < t0)
            w[up] = 0.5 * (1 - np.cos(np.pi * (t[up] - (t0 - d.edge)) / d.edge))
            dn = (t > t1) & (t < t1 + d.edge)
            w[dn] = 0.5 * (1 + np.cos(np.pi * (t[dn] - t1) / d.edge))
        out *= 1.0 - (1.0 - d.depth) * w
    return out


# Classes whose name spec_to_dict records, because a field can hold one of several.
_TYPED = ("ResponseKernel", "GammaKernel")


def spec_to_dict(x: Any) -> Any:
    """A specification (or any part of one) as numbers, strings, lists and dicts.

    Dataclasses become dicts of their fields; ``"type"`` names the class
    of a kernel, a spectrum and a gain. Arrays and tuples become lists.
    ``json.dumps`` writes the result.
    """
    if isinstance(x, (Spectrum, Gain)):
        return {"type": type(x).__name__, **x.to_dict()}
    if is_dataclass(x) and not isinstance(x, type):
        out = {f.name: spec_to_dict(getattr(x, f.name)) for f in fields(x)}
        if type(x).__name__ in _TYPED:
            out = {"type": type(x).__name__, **out}
        return out
    if isinstance(x, dict):
        return {k: spec_to_dict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [spec_to_dict(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


@dataclass(eq=False)
class Simulation:
    """One simulated recording.

    Attributes:
        raw: The two channels as a ``behapy.containers.Raw``, indexed by
            a TimedeltaIndex named ``time`` from 0: the signal channel,
            typed ``spec.signal.type``, with the control as its
            reference. ``behapy.fp.normalise`` takes it as it is.
        truth: The ground truth, indexed as ``raw.data``, or None:
            ``dff`` (the true dF/F of the sensor, ``s``); for each
            channel ``<name>``: ``baseline_<name>`` (bleaching times
            excitation power, ``P * L``, raw units), ``artefact_<name>``
            (the multiplicative artefact ``m``, with any light-proportional
            noise of the channel) and ``noise_<name>`` (the additive
            noise ``e``, raw units); ``shared`` (the factor ``D`` of
            drift, shifts, coupling steps and dropouts) and ``light``
            (bool, the excitation light is on).
        responses: The event responses that were generated: ``onset``
            (the event onset plus the latency, s), ``event_id``,
            ``amplitude``, ``mean_amplitude`` (before the trial-to-trial
            factor) and any modulation covariates.
        spec: The specification that was simulated.
        seed_entropy: The entropy of the ``numpy.random.SeedSequence``
            that drew every random component: an int, or a tuple of ints
            when the seed was a sequence of numbers or a SeedSequence
            made from one. For a seed given as a number, a sequence of
            numbers, None, or a SeedSequence that is not a child of
            ``spawn``, ``simulate_recording(spec, events,
            seed=seed_entropy)`` repeats the recording. A child of
            ``spawn`` has the entropy of its parent and a spawn key: its
            recording is repeated by passing the same SeedSequence, or
            one made with the same entropy and ``spawn_key``.
    """

    raw: Raw
    truth: Optional[pd.DataFrame]
    responses: pd.DataFrame
    spec: RecordingSpec
    seed_entropy: Union[int, Tuple[int, ...]]

    def __repr__(self):
        return (f"Simulation({len(self.raw.data)} samples at {self.raw.fs:g} Hz, "
                f"channels {list(self.raw.data.columns)}, {len(self.responses)} responses)")


def simulate_recording(
    spec: RecordingSpec,
    events: Optional[pd.DataFrame] = None,
    seed: Union[int, Sequence[int], np.random.SeedSequence, None] = None,
    truth: bool = True,
    exact_onsets: bool = False,
) -> Simulation:
    """Simulate one recording.

    Args:
        spec: Recording specification.
        events: Events table (``onset``, ``event_id``; seconds from the
            recording start) driving the sensor responses, or None.
        seed: Seed for all random components: a number, a sequence of
            numbers, a ``numpy.random.SeedSequence`` or None. The same
            seed gives the same recording, also when it is one
            SeedSequence used again.
        truth: Keep the ground truth.
        exact_onsets: If True, each response is the kernel evaluated at
            the exact times after its onset, as a signal simulated at a
            high rate and decimated would have it; use it to simulate
            directly at an analysis rate. If False (the default), each
            response starts at the sample nearest its onset, an error of
            up to half a sample (about 31 ms at 15.9 Hz). See
            ``sensor_signal``.

    Returns:
        A ``Simulation``: the channels as a ``Raw``, the ground truth,
        the responses generated and the specification.

    Raises:
        ValueError: If the signal and the control have the same name.
    """
    if spec.signal.name == spec.control.name:
        raise ValueError(f"The signal and the control are both named {spec.signal.name!r}.")
    rng, ss = _streams(seed)
    fs = float(spec.fs)
    n = int(round(spec.duration * fs))
    t = np.arange(n) / fs
    light = t >= spec.light_on
    if spec.light_off is not None:
        light &= t < spec.light_off
    t_light = t - spec.light_on

    s, responses = sensor_signal(spec.sensor, events, n, fs, rng["sensor"], exact_onsets=exact_onsets)

    sh = spec.shared
    if sh.artefact is not None:
        m_b, m_a = synthesize_with_gain(sh.artefact, sh.gain, n, fs, rng["artefact"])
    else:
        m_b = np.zeros(n)
        m_a = np.zeros(n)
    D = np.ones(n)
    if sh.drift is not None:
        D = D + synthesize(sh.drift, n, fs, rng["drift"])
    for t_step, factor in sorted(sh.coupling_steps):
        D[t >= t_step] *= factor
    if len(sh.shift):
        knots = np.asarray(sorted(sh.shift), dtype=float)
        D = D * np.interp(t, knots[:, 0], knots[:, 1])
    if sh.dropouts:
        D = D * _dropout_factor(t, sh.dropouts)
    D = np.maximum(D, sh.min_factor)

    out: Dict[str, np.ndarray] = {}
    tr: Dict[str, np.ndarray] = {}
    for ch, m, key in ((spec.signal, m_a, "a"), (spec.control, m_b, "b")):
        P = ch.bleaching(t_light) * ch.power(t)
        S = 1.0 + ch.sensor_coupling * s
        mult = 1.0 + m
        if ch.relative is not None:
            mult = mult + synthesize(ch.relative, n, fs, rng[f"rel_{key}"])
        clean = P * D * S * np.maximum(mult, sh.min_factor)
        clean = np.where(light, clean, 0.0)
        if ch.floor.quadrature is not None:
            qr = rng[f"quad_{key}"]
            nx = synthesize(ch.floor.quadrature, n, fs, qr)
            ny = synthesize(ch.floor.quadrature, n, fs, qr)
            detected = np.sqrt((clean + nx) ** 2 + ny ** 2)
        else:
            detected = clean
        e = detected - clean
        if ch.floor.dark is not None:
            e += synthesize(ch.floor.dark, n, fs, rng[f"floor_{key}"])
        if ch.floor.light is not None:
            # Same stream, drawn after the dark part.
            e += np.where(light, synthesize(ch.floor.light, n, fs, rng[f"floor_{key}"]), 0.0)
        if ch.floor.shot > 0:
            e += np.sqrt(ch.floor.shot * np.maximum(clean, 0.0) * fs / 2.0) * \
                rng[f"shot_{key}"].standard_normal(n)
        out[ch.name] = clean + ch.floor.dark_offset + e
        tr[f"baseline_{ch.name}"] = P
        tr[f"artefact_{ch.name}"] = mult - 1.0
        tr[f"noise_{ch.name}"] = e

    index = pd.to_timedelta(pd.Index(t), unit="s")
    index.name = "time"
    raw = Raw(
        data=pd.DataFrame(out, index=index),
        fs=fs,
        types={spec.signal.name: spec.signal.type, spec.control.name: spec.control.type},
        references={spec.signal.name: spec.control.name},
    )
    table = None
    if truth:
        table = pd.DataFrame({"dff": s, **tr, "shared": D, "light": light}, index=index.copy())
    return Simulation(raw=raw, truth=table, responses=responses, spec=spec,
                      seed_entropy=_seed_entropy(ss))
