"""True sensor signal (dF/F) built from behavioural events.

The sensor signal ``s(t)`` is the fractional change in sensor
fluorescence caused by the measured quantity (e.g. dopamine). It is the
sum of event-locked responses, optional ongoing activity with a given
spectrum, and an optional slow tonic level. Responses are specified per
event type, so any events table with ``onset`` and ``event_id`` columns
can drive it (see ``behapy.simulate.events``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.signal import oaconvolve

from .spectra import Spectrum, synthesize


@dataclass
class ResponseKernel:
    """Difference-of-exponentials response, normalised to a peak of 1.

    ``k(t) = (1 - exp(-t / rise)) * exp(-t / decay)`` for ``t >= 0``,
    divided by its maximum.
    """

    rise: float = 0.1
    decay: float = 0.6
    length: Optional[float] = None

    def duration(self) -> float:
        return self.length if self.length is not None else 8.0 * self.decay + 5.0 * self.rise

    def peak_time(self) -> float:
        return float(self.rise * np.log1p(self.decay / self.rise))

    def sample(self, fs: float) -> np.ndarray:
        t = np.arange(int(np.ceil(self.duration() * fs)) + 1) / fs
        k = (1.0 - np.exp(-t / self.rise)) * np.exp(-t / self.decay)
        return k / k.max()

    def evaluate(self, t: np.ndarray) -> np.ndarray:
        """Kernel at arbitrary times (0 before onset and after ``duration``), peak 1."""
        t = np.asarray(t, dtype=float)
        tp = self.peak_time()
        peak = (1.0 - np.exp(-tp / self.rise)) * np.exp(-tp / self.decay)
        tc = np.clip(t, 0.0, None)
        k = (1.0 - np.exp(-tc / self.rise)) * np.exp(-tc / self.decay) / peak
        return np.where((t >= 0) & (t <= self.duration()), k, 0.0)


@dataclass
class GammaKernel:
    """Gamma-shaped response, normalised to a peak of 1 at ``time_to_peak``.

    ``k(t) = (t / tp) ** order * exp(order * (1 - t / tp))`` for ``t >= 0``.
    Higher ``order`` gives a sharper response that returns to baseline
    sooner: with ``tp = 0.5`` s the kernel is at 4% (order 2) or 0.8%
    (order 3) of its peak at 2 s. Unlike ``ResponseKernel``, whose
    tail at four times the time to peak is at least 20% of the peak, it can
    be brief and still peak late.
    """

    time_to_peak: float = 0.5
    order: float = 3.0
    length: Optional[float] = None

    def duration(self) -> float:
        return self.length if self.length is not None else \
            self.time_to_peak * (1.0 + 12.0 / np.sqrt(self.order))

    def peak_time(self) -> float:
        return float(self.time_to_peak)

    def sample(self, fs: float) -> np.ndarray:
        if self.time_to_peak <= 0 or self.order <= 0:
            raise ValueError("time_to_peak and order must be positive")
        x = np.arange(int(np.ceil(self.duration() * fs)) + 1) / fs / self.time_to_peak
        k = x ** self.order * np.exp(self.order * (1.0 - x))
        return k / k.max()

    def evaluate(self, t: np.ndarray) -> np.ndarray:
        """Kernel at arbitrary times (0 before onset and after ``duration``), peak 1 at ``time_to_peak``."""
        if self.time_to_peak <= 0 or self.order <= 0:
            raise ValueError("time_to_peak and order must be positive")
        t = np.asarray(t, dtype=float)
        x = np.clip(t, 0.0, None) / self.time_to_peak
        k = x ** self.order * np.exp(self.order * (1.0 - x))
        return np.where((t >= 0) & (t <= self.duration()), k, 0.0)


@dataclass
class Modulation:
    """Scaling of response amplitudes by a per-event covariate.

    The gain is ``(x / reference) ** exponent`` where ``x`` is the value in
    the events-table column ``column`` (e.g. ``n_responses`` from
    ``annotate_runs``), clipped to ``bounds`` if given.
    ``exponent = 0`` gives a gain of 1. Choosing ``reference`` near the
    typical value of ``x`` keeps the mean amplitude near the response's
    ``amplitude``.

    Attributes:
        column: Covariate column in the events table.
        exponent: Power-law exponent (negative for responses that shrink
            as ``x`` grows).
        reference: Value of ``x`` at which the gain is 1.
        bounds: Optional ``(low, high)`` limits of the gain.
    """

    column: str
    exponent: float
    reference: float = 1.0
    bounds: Optional[Tuple[float, float]] = None

    def gain(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError(f"column {self.column!r} has missing or non-finite values on modulated events")
        if self.reference <= 0:
            raise ValueError("reference must be positive")
        with np.errstate(divide="ignore"):
            g = (x / self.reference) ** self.exponent
        if self.bounds is not None:
            g = np.clip(g, *self.bounds)
        if not np.isfinite(g).all():
            raise ValueError(f"gain for {self.column!r} is not finite (x = 0 with a negative exponent?); "
                             "set bounds")
        return g


@dataclass
class EventResponse:
    """Response of the sensor to one event type.

    Attributes:
        event_id: Event type in the events table.
        amplitude: Mean peak response in dF/F (negative for a dip).
        kernel: Response shape (``ResponseKernel`` or
            ``GammaKernel``; anything with ``sample(fs)``).
        latency: Delay of the response after the event onset in seconds.
        amplitude_cv: Trial-to-trial coefficient of variation of the
            amplitude (log-normal; 0 for fixed amplitudes).
        interval_scaling: Optional ``(interval_min, interval_full,
            fraction_min)``: the amplitude is scaled by ``fraction_min``
            when the preceding event of the same type is
            ``interval_min`` seconds earlier, rising linearly to 1 at
            ``interval_full`` and beyond. The first event gets 1.
        modulation: Scalings by per-event covariates (multiplied
            together); see ``Modulation``.

    The amplitude of each event is ``amplitude`` times the modulation
    gains, times the interval factor, times the log-normal trial factor.
    """

    event_id: str
    amplitude: float
    kernel: Union[ResponseKernel, GammaKernel] = field(default_factory=ResponseKernel)
    latency: float = 0.0
    amplitude_cv: float = 0.0
    interval_scaling: Optional[Tuple[float, float, float]] = None
    modulation: Sequence[Modulation] = ()


@dataclass
class SensorSpec:
    """Specification of the true sensor signal.

    Attributes:
        responses: Event-locked responses.
        ongoing: Spectrum of ongoing (not event-locked) activity in
            (dF/F)**2 / Hz, or None.
        tonic: Piecewise-linear tonic level as ``(time_s, dF/F)`` knots
            (held beyond the ends); empty for none. Used for slow shifts
            of the sensor baseline, e.g. after a drug injection.
        floor: Lower limit of ``s``; values below are clipped so that the
            fluorescence stays positive.
    """

    responses: Sequence[EventResponse] = ()
    ongoing: Optional[Spectrum] = None
    tonic: Sequence[Tuple[float, float]] = ()
    floor: float = -0.9


def event_amplitudes(events: pd.DataFrame, response: EventResponse,
                     rng: np.random.Generator) -> pd.DataFrame:
    """Responses to the events of one type.

    Returns a table sorted by onset with ``onset`` (event onset plus
    latency), ``event_id``, ``amplitude`` (as generated),
    ``mean_amplitude`` (before the log-normal trial factor) and one column
    per modulation covariate.
    """
    ev = events.loc[events["event_id"] == response.event_id].sort_values("onset", kind="stable")
    onsets = ev["onset"].to_numpy(dtype=float) + response.latency
    mean = np.full(onsets.shape, float(response.amplitude))
    out = pd.DataFrame({"onset": onsets, "event_id": response.event_id})
    for mod in response.modulation:
        if mod.column not in ev.columns:
            raise KeyError(f"events table has no column {mod.column!r} for {response.event_id!r} modulation")
        x = ev[mod.column].to_numpy(dtype=float)
        mean = mean * mod.gain(x)
        out[mod.column] = x
    if response.interval_scaling is not None and onsets.size > 1:
        t_min, t_full, f_min = response.interval_scaling
        iv = np.diff(onsets)
        mean[1:] *= np.interp(iv, (t_min, t_full), (f_min, 1.0))
    amp = mean.copy()
    if response.amplitude_cv > 0:
        sigma = np.sqrt(np.log1p(response.amplitude_cv ** 2))
        amp *= rng.lognormal(-0.5 * sigma ** 2, sigma, size=amp.shape)
    out["amplitude"] = amp
    out["mean_amplitude"] = mean
    return out


def _exact_responses(s: np.ndarray, onsets: np.ndarray, amps: np.ndarray, kernel, fs: float, t0: float,
                     chunk: int = 4096) -> None:
    """Add ``amps * kernel(t - onsets)`` to ``s`` with the kernel evaluated at the exact times."""
    n = len(s)
    m = int(np.ceil(kernel.duration() * fs)) + 2
    j = np.arange(m)
    for a in range(0, len(onsets), chunk):
        on, am = onsets[a:a + chunk], amps[a:a + chunk]
        i0 = np.ceil((on - t0) * fs - 1e-9).astype(int)
        idx = i0[:, None] + j[None, :]
        tt = t0 + idx / fs - on[:, None]
        v = am[:, None] * kernel.evaluate(tt)
        ok = (idx >= 0) & (idx < n)
        np.add.at(s, idx[ok], v[ok])


def sensor_signal(spec: SensorSpec, events: Optional[pd.DataFrame], n: int, fs: float,
                  rng: np.random.Generator, t0: float = 0.0,
                  exact_onsets: bool = False) -> Tuple[np.ndarray, pd.DataFrame]:
    """True dF/F of the sensor at ``t0 + arange(n) / fs``.

    Returns the signal and a table of the responses generated (onset,
    event_id, amplitude, mean_amplitude and any modulation covariates)
    for ground-truth comparisons.

    By default each response starts at the sample nearest its onset (an
    error of up to half a sample, about 31 ms at 15.9 Hz).  With
    ``exact_onsets`` the kernels are evaluated at the exact times after
    each onset (kernels need ``evaluate`` and ``duration``), which is what
    a signal simulated at a high rate and decimated gives; use it to
    simulate directly at an analysis rate.  Responses whose onset is
    before ``t0`` then contribute their tails, and the response table
    keeps every response that overlaps the data.
    """
    s = np.zeros(n)
    rows = []
    if events is not None and len(events) and spec.responses:
        for resp in spec.responses:
            tab = event_amplitudes(events, resp, rng)
            if len(tab) == 0:
                continue
            on = tab["onset"].to_numpy()
            if exact_onsets:
                ok = (on + resp.kernel.duration() >= t0) & (on < t0 + n / fs)
                _exact_responses(s, on[ok], tab["amplitude"].to_numpy()[ok], resp.kernel, fs, t0)
            else:
                impulses = np.zeros(n)
                idx = np.round((on - t0) * fs).astype(int)
                ok = (idx >= 0) & (idx < n)
                np.add.at(impulses, idx[ok], tab["amplitude"].to_numpy()[ok])
                k = resp.kernel.sample(fs)
                s += oaconvolve(impulses, k)[:n]
            rows.append(tab.loc[ok].reset_index(drop=True))
    if spec.ongoing is not None:
        s += synthesize(spec.ongoing, n, fs, rng)
    if len(spec.tonic):
        knots = np.asarray(spec.tonic, dtype=float)
        t = t0 + np.arange(n) / fs
        s += np.interp(t, knots[:, 0], knots[:, 1])
    s = np.maximum(s, spec.floor)
    table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["onset", "event_id", "amplitude", "mean_amplitude"])
    return s, table
