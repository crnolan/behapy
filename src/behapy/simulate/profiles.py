"""Profiles: the spectra, light levels and bleaching that presets draw from.

A ``Profile`` holds what the presets of ``behapy.simulate.presets`` need
to build a recording specification:

- ``floor_signal`` and ``floor_control``: the noise of each channel that
  does not depend on the light level (raw**2 / Hz, the quadrature noise
  of the magnitude detector), or None for none.
- ``relative_signal`` and ``relative_control``: light-proportional noise
  of each channel (ratio**2 / Hz), independent between the channels, or
  None.
- ``entries``: one ``ProfileEntry`` per source, for example per recording
  that the profile was measured on. An entry has the spectrum ``V0(f)``
  of the shared artefact of the control, its gain ``H(f)`` in the sensor
  channel, the spectrum ``S_ss(f)`` of the ongoing sensor activity, the
  mean light levels of both channels and the shapes of their bleaching.
  A preset draws one entry per simulated recording.
- ``meta``: free-form information on where the profile came from.

``default_profile`` gives a smooth profile with round numbers.
``build_profile`` measures one entry per signal of each preprocessed
recording that it is given. ``Profile.save`` writes a profile as one JSON
file and ``Profile.load`` reads it back.

The floor is in the raw units of the recordings, so light levels and
floor go together: the presets that set light levels of their own
(``dim_control``, ``low_light`` and others) assume the units of the
default profile, in which a bright channel is about 450.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import signal as ss

from ..containers import Derivative, Preprocessed
from .model import Bleaching
from .spectra import GRID_START, Gain, Spectrum

logger = logging.getLogger(__name__)

# Written into every profile file; Profile.load refuses other values.
PROFILE_FORMAT = "behapy.simulate.profile"
PROFILE_VERSION = 1

# Band of the ongoing activity that sets the response scale of the presets.
ONGOING_SD_BAND = (0.02, 7.0)


@dataclass
class ProfileEntry:
    """The spectra, light levels and bleaching of one source.

    Attributes:
        name: Name of the entry, unique within its profile.
        artefact: ``V0(f)``, the spectrum of the multiplicative artefact
            of the control (ratio**2 / Hz).
        gain: ``H(f)``, the gain of that artefact in the sensor channel.
        ongoing: ``S_ss(f)``, the spectrum of the ongoing (not
            event-locked) sensor activity in (dF/F)**2 / Hz, or None.
        signal_level: Mean raw level of the sensor channel.
        control_level: Mean raw level of the control channel.
        signal_bleaching: Shape of the bleaching of the sensor channel
            (``level`` 1; the presets set the level).
        control_bleaching: Shape of the bleaching of the control.
        meta: Free-form information on the entry.
    """

    name: str
    artefact: Spectrum
    gain: Gain
    ongoing: Optional[Spectrum]
    signal_level: float
    control_level: float
    signal_bleaching: Bleaching = field(default_factory=lambda: Bleaching(1.0))
    control_bleaching: Bleaching = field(default_factory=lambda: Bleaching(1.0))
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """The entry as a dict of numbers, strings and lists."""
        bl = lambda b: {k: float(getattr(b, k)) for k in ("fast_amp", "fast_tau", "slow_amp", "slow_tau")}  # noqa: E731
        return {"name": self.name, "artefact": self.artefact.to_dict(), "gain": self.gain.to_dict(),
                "ongoing": None if self.ongoing is None else self.ongoing.to_dict(),
                "signal_level": float(self.signal_level), "control_level": float(self.control_level),
                "signal_bleaching": bl(self.signal_bleaching), "control_bleaching": bl(self.control_bleaching),
                "meta": _plain(self.meta)}

    @classmethod
    def from_dict(cls, d: dict) -> "ProfileEntry":
        """The entry that ``to_dict`` wrote."""
        return cls(d["name"], Spectrum.from_dict(d["artefact"]), Gain.from_dict(d["gain"]),
                   None if d.get("ongoing") is None else Spectrum.from_dict(d["ongoing"]),
                   float(d["signal_level"]), float(d["control_level"]),
                   Bleaching(1.0, **d["signal_bleaching"]), Bleaching(1.0, **d["control_bleaching"]),
                   dict(d.get("meta", {})))


@dataclass
class Profile:
    """Noise, artefact and activity of the recordings that presets simulate.

    Attributes:
        entries: The entries, at least one; presets draw from them.
        floor_signal: Light-independent noise of the sensor channel
            (raw**2 / Hz), or None.
        floor_control: Light-independent noise of the control channel
            (raw**2 / Hz), or None.
        relative_signal: Light-proportional noise of the sensor channel
            (ratio**2 / Hz), or None.
        relative_control: Light-proportional noise of the control
            (ratio**2 / Hz), or None.
        meta: Free-form information on the profile.

    Raises:
        ValueError: If there is no entry, or two entries share a name.
    """

    entries: list
    floor_signal: Optional[Spectrum] = None
    floor_control: Optional[Spectrum] = None
    relative_signal: Optional[Spectrum] = None
    relative_control: Optional[Spectrum] = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.entries = list(self.entries)
        if not self.entries:
            raise ValueError("A profile needs at least one entry.")
        names = [e.name for e in self.entries]
        if len(set(names)) != len(names):
            raise ValueError(f"The names of the entries of a profile must differ: {names}.")

    @property
    def names(self) -> list:
        """The names of the entries, in order."""
        return [e.name for e in self.entries]

    def entry(self, key: Union[int, str, None] = None,
              rng: Optional[np.random.Generator] = None) -> ProfileEntry:
        """One entry: by position or name, or drawn with ``rng`` when ``key`` is None.

        Raises:
            KeyError: If no entry has the name ``key``.
            ValueError: If ``key`` and ``rng`` are both None.
        """
        if key is None:
            if rng is None:
                raise ValueError("Give the entry, or a generator to draw one with.")
            return self.entries[int(rng.integers(len(self.entries)))]
        if isinstance(key, (int, np.integer)):
            return self.entries[int(key)]
        for e in self.entries:
            if e.name == key:
                return e
        raise KeyError(f"The profile has no entry {key!r}; its entries are {self.names}.")

    def summary(self) -> pd.DataFrame:
        """One row per entry: levels, bleaching and the SDs of artefact and activity.

        ``artefact_sd`` and ``ongoing_sd`` are the SDs (as fractions) of
        the control's artefact and of the ongoing activity between 0.02
        and 7 Hz.
        """
        rows = []
        for e in self.entries:
            rows.append({
                "name": e.name, "signal_level": e.signal_level, "control_level": e.control_level,
                "artefact_sd": float(np.sqrt(e.artefact.band_variance(*ONGOING_SD_BAND))),
                "ongoing_sd": 0.0 if e.ongoing is None else float(np.sqrt(e.ongoing.band_variance(*ONGOING_SD_BAND))),
                **{f"signal_{k}": getattr(e.signal_bleaching, k) for k in ("fast_amp", "fast_tau", "slow_amp", "slow_tau")},
                **{f"control_{k}": getattr(e.control_bleaching, k) for k in ("fast_amp", "fast_tau", "slow_amp", "slow_tau")},
            })
        return pd.DataFrame(rows).set_index("name")

    def to_dict(self) -> dict:
        """The profile as a dict of numbers, strings and lists (the JSON file)."""
        sp = lambda s: None if s is None else s.to_dict()  # noqa: E731
        return {"format": PROFILE_FORMAT, "version": PROFILE_VERSION, "meta": _plain(self.meta),
                "floor_signal": sp(self.floor_signal), "floor_control": sp(self.floor_control),
                "relative_signal": sp(self.relative_signal), "relative_control": sp(self.relative_control),
                "entries": [e.to_dict() for e in self.entries]}

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        """The profile that ``to_dict`` wrote.

        Raises:
            ValueError: If ``d`` is not a profile of this version.
        """
        if d.get("format") != PROFILE_FORMAT or d.get("version") != PROFILE_VERSION:
            raise ValueError(f"Not a profile of version {PROFILE_VERSION} (format {d.get('format')!r}, "
                             f"version {d.get('version')!r}).")
        sp = lambda s: None if s is None else Spectrum.from_dict(s)  # noqa: E731
        return cls([ProfileEntry.from_dict(e) for e in d["entries"]], sp(d.get("floor_signal")),
                   sp(d.get("floor_control")), sp(d.get("relative_signal")), sp(d.get("relative_control")),
                   dict(d.get("meta", {})))

    def save(self, path) -> Path:
        """Write the profile as one JSON file; returns its path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8", newline="\n")
        return path

    @classmethod
    def load(cls, path) -> "Profile":
        """Read a profile that ``save`` wrote."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _plain(x):
    """``x`` as JSON gives it back."""
    return json.loads(json.dumps(x, default=float))


# --- the default profile ------------------------------------------------------

def default_profile(bandwidth: float = 6.0) -> Profile:
    """A smooth profile with round numbers, in the units of a bright channel at about 450.

    One entry, ``"default"``:

    - floor of both channels: 0.01 raw**2 / Hz;
    - artefact of the control: ``1e-6 * f**-1.5`` ratio**2 / Hz (held
      below 0.01 Hz), an SD of about 0.36% between 0.02 and 7 Hz;
    - gain in the sensor channel: 1 below 0.2 Hz, 2 from 0.5 to 1.5 Hz,
      1 from 4 Hz, linear in log-frequency in between;
    - ongoing activity: ``1e-4 / (1 + (f / 0.5)**2)`` (dF/F)**2 / Hz, an
      SD of about 0.85% dF/F between 0.02 and 7 Hz;
    - light levels of 450 in both channels;
    - bleaching of the sensor channel by 15% with 150 s and 40% with
      2500 s, of the control by 12% with 120 s and 45% with 2500 s.

    Every spectrum is multiplied by ``1 / (1 + (f / bandwidth)**8)``, the
    roll-off of a fourth-order low-pass filter as in the demodulator of
    a lock-in amplifier.

    Args:
        bandwidth: Corner frequency of the roll-off in Hz.
    """
    def roll(f):
        return 1.0 / (1.0 + (f / bandwidth) ** 8)

    floor = Spectrum.from_function(lambda f: 0.01 * roll(f), units="raw^2/Hz")
    artefact = Spectrum.from_function(lambda f: 1e-6 * np.maximum(f, 0.01) ** -1.5 * roll(f), units="ratio^2/Hz")
    ongoing = Spectrum.from_function(lambda f: 1e-4 / (1.0 + (f / 0.5) ** 2) * roll(f), units="ratio^2/Hz")
    gain = Gain(np.array([0.2, 0.5, 1.5, 4.0]), np.array([1.0, 2.0, 2.0, 1.0]), below=1.0)
    entry = ProfileEntry("default", artefact, gain, ongoing, signal_level=450.0, control_level=450.0,
                         signal_bleaching=Bleaching(1.0, 0.15, 150.0, 0.40, 2500.0),
                         control_bleaching=Bleaching(1.0, 0.12, 120.0, 0.45, 2500.0))
    return Profile([entry], floor_signal=floor, floor_control=floor,
                   meta={"source": "default_profile", "bandwidth_hz": bandwidth})


# --- profiles measured on preprocessed recordings ------------------------------

def profile_grid(fs: float, segment_s: float) -> Tuple[np.ndarray, np.ndarray]:
    """Components on which ``build_profile`` measures spectra.

    Half-octave components from 0.02 Hz, ``0.02 * 2**(k / 2)`` to
    ``0.02 * 2**((k + 1) / 2)`` Hz, up to the last that ends at or below
    the Nyquist frequency ``fs / 2``; below 0.02 Hz, octaves down to the
    last that starts at or above ``2 / segment_s`` (so that each holds
    at least two frequencies of a segment).

    Returns:
        The low and high edges of the components in Hz.
    """
    lows = []
    lo = GRID_START / 2
    while lo >= 2.0 / segment_s - 1e-12:
        lows.append(lo)
        lo /= 2
    low = sorted(lows)
    high = [2 * x for x in low]
    k = 0
    while GRID_START * 2 ** ((k + 1) / 2) <= fs / 2 + 1e-9:
        low.append(GRID_START * 2 ** (k / 2))
        high.append(GRID_START * 2 ** ((k + 1) / 2))
        k += 1
    return np.asarray(low), np.asarray(high)


def _spans(valid: np.ndarray) -> list:
    d = np.diff(np.r_[0, valid.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _band_means(f: np.ndarray, s: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    out = np.full(low.size, np.nan)
    for j, (lo, hi) in enumerate(zip(low, high)):
        m = (f >= lo) & (f < hi) & (f > 0)
        if m.any():
            out[j] = s[m].mean()
    return out


def _floor_means(floor, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Mean density of a floor (a number or a Spectrum) in each component."""
    if floor is None:
        return np.zeros(low.size)
    if isinstance(floor, Spectrum):
        return np.array([floor.band_variance(lo, hi, n=1024) / (hi - lo) for lo, hi in zip(low, high)])
    value = float(floor)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"A floor must be a density of 0 or above, not {floor!r}.")
    return np.full(low.size, value)


def _floor_spectrum(floor, low: np.ndarray, high: np.ndarray) -> Optional[Spectrum]:
    """The floor as it goes into the profile: a number is white within the measured band."""
    if floor is None:
        return None
    if isinstance(floor, Spectrum):
        return floor
    value = float(floor)
    if value == 0:
        return None
    return Spectrum.from_components(low, high, np.full(low.size, value), below=None, above=0.0,
                                    units="raw^2/Hz")


def measure_spectra(pre: Preprocessed, signal: str, segment_s: float = 200.0,
                    min_segment_s: float = 120.0) -> Optional[dict]:
    """Spectra of one signal of a preprocessed recording, on the grid of ``profile_grid``.

    With ``a = raw / baseline - 1`` (the signal relative to its baseline,
    before any correction by the control) and ``n = control_raw /
    control_baseline - 1`` (the control relative to its baseline), on the
    stretches without a rejected sample: Welch estimates with Hann
    segments of ``segment_s`` seconds, half overlapping, each detrended
    linearly, averaged over the frequencies inside each component and
    over the stretches, weighted by their length. A recording without a
    stretch of ``segment_s`` uses its longest stretch as the segment if
    that is at least ``min_segment_s`` long.

    Returns:
        None if no stretch is long enough. Otherwise a dict: ``low_hz``,
        ``high_hz`` (the components), ``psd_control`` (of ``n``),
        ``psd_signal`` (of ``a``) and ``csd`` (the real part of their
        cross-spectrum), all per Hz; ``signal_level`` and
        ``control_level`` (the mean baselines), ``signal_floor_level``
        and ``control_floor_level`` (``mean(1 / baseline**2) ** -0.5``,
        the level at which a light-independent floor enters the
        spectra); ``fs``, ``segment_s`` and ``duration_s`` (the seconds
        that were used).

    Raises:
        KeyError: If the signal lacks ``raw``, ``baseline``,
            ``control_raw`` or ``control_baseline``.
    """
    q = pre[signal]
    missing = [c for c in ("raw", "baseline", "control_raw", "control_baseline") if c not in q.columns]
    if missing:
        method = pre.fits.get(signal, {}).get("method")
        raise KeyError(f"Signal {signal!r} (method {method!r}) has no {', '.join(missing)}: a profile "
                       "needs a signal fitted with its control by 'joint' or 'sequential'.")
    fa, pa = q["raw"].to_numpy(float), q["baseline"].to_numpy(float)
    fb, pb = q["control_raw"].to_numpy(float), q["control_baseline"].to_numpy(float)
    valid = np.isfinite(fa) & np.isfinite(pa) & np.isfinite(fb) & np.isfinite(pb) & (pa > 0) & (pb > 0)
    fs = float(pre.fs)
    spans = _spans(valid)
    longest = max((s1 - s0 for s0, s1 in spans), default=0)
    nseg = int(round(segment_s * fs))
    if longest < nseg:
        nseg = longest if longest >= int(round(min_segment_s * fs)) else 0
    if nseg == 0:
        return None
    low, high = profile_grid(fs, nseg / fs)
    a = np.where(valid, fa / np.where(valid, pa, 1.0) - 1.0, np.nan)
    n = np.where(valid, fb / np.where(valid, pb, 1.0) - 1.0, np.nan)
    acc = {k: np.zeros(low.size) for k in ("psd_control", "psd_signal", "csd")}
    used = 0
    for s0, s1 in spans:
        if s1 - s0 < nseg:
            continue
        f, snn = ss.welch(n[s0:s1], fs=fs, nperseg=nseg, detrend="linear")
        _, saa = ss.welch(a[s0:s1], fs=fs, nperseg=nseg, detrend="linear")
        _, san = ss.csd(n[s0:s1], a[s0:s1], fs=fs, nperseg=nseg, detrend="linear")
        w = s1 - s0
        used += w
        acc["psd_control"] += w * _band_means(f, snn, low, high)
        acc["psd_signal"] += w * _band_means(f, saa, low, high)
        acc["csd"] += w * _band_means(f, san.real, low, high)
    out = {"low_hz": low, "high_hz": high, **{k: v / used for k, v in acc.items()}}
    out.update({
        "signal_level": float(pa[valid].mean()), "control_level": float(pb[valid].mean()),
        "signal_floor_level": float(np.mean(pa[valid] ** -2.0) ** -0.5),
        "control_floor_level": float(np.mean(pb[valid] ** -2.0) ** -0.5),
        "fs": fs, "segment_s": nseg / fs, "duration_s": used / fs,
    })
    return out


def entry_from_spectra(name: str, spectra: dict, floor_signal=0.0, floor_control=0.0,
                       min_artefact_fraction: float = 0.2,
                       gain_limits: Tuple[float, float] = (0.0, 15.0)) -> ProfileEntry:
    """A profile entry from the spectra of ``measure_spectra``.

    With the floors ``N_s`` and ``N_c`` (raw**2 / Hz) and the levels
    ``L_s`` and ``L_c`` at which they enter, per component::

        V0   = psd_control - N_c / L_c**2
        H    = csd / V0
        S_ss = psd_signal - H**2 V0 - N_s / L_s**2

    ``H`` is measured where ``V0`` is more than ``min_artefact_fraction``
    of ``psd_control``; elsewhere it is interpolated in log-frequency
    between the components where it was measured (held beyond them), and
    ``V0`` is set to ``csd / H`` (at most ``psd_control``) so that the
    measured coupling is kept. ``H`` is limited to ``gain_limits``;
    negative ``V0`` and ``S_ss`` are set to 0. With a floor of 0 the
    entry gives back the measured spectra at the measured light levels.

    Above the last component the spectra are 0; below the first they are
    held. Bleaching is left flat: ``build_profile`` sets it from the fit.

    Args:
        name: Name of the entry.
        spectra: What ``measure_spectra`` returned.
        floor_signal, floor_control: Floors in the raw units of the
            recording: a number (raw**2 / Hz) or a ``Spectrum``.
        min_artefact_fraction: See above.
        gain_limits: ``(low, high)`` limits of ``H``.
    """
    low, high = np.asarray(spectra["low_hz"]), np.asarray(spectra["high_hz"])
    centre = np.sqrt(low * high)
    psd_n, psd_a, re = (np.asarray(spectra[k], float) for k in ("psd_control", "psd_signal", "csd"))
    Nc = _floor_means(floor_control, low, high) / spectra["control_floor_level"] ** 2
    Ns = _floor_means(floor_signal, low, high) / spectra["signal_floor_level"] ** 2
    V0 = psd_n - Nc
    ok = V0 > min_artefact_fraction * psd_n
    H = np.where(ok, re / np.where(ok, V0, 1.0), np.nan)
    filled = ~ok
    if ok.sum() >= 2:
        H[filled] = np.interp(np.log(centre[filled]), np.log(centre[ok]), H[ok])
    elif ok.sum() == 1:
        H[filled] = H[ok][0]
    else:
        H[:] = 1.0
    H = np.clip(H, *gain_limits)
    fill_v0 = filled & (H > 0) & (re > 0)
    V0 = np.where(fill_v0, np.minimum(re / np.where(H > 0, H, 1.0), psd_n), V0)
    V0 = np.clip(V0, 0.0, None)
    S = psd_a - H ** 2 * V0 - Ns
    meta = {"gain_measured": [bool(x) for x in ok], "ongoing_negative": [bool(x) for x in S < 0],
            **{k: spectra[k] for k in ("signal_level", "control_level", "signal_floor_level",
                                         "control_floor_level", "fs", "segment_s", "duration_s")},
            "measured": {k: np.asarray(spectra[k], float).tolist()
                         for k in ("low_hz", "high_hz", "psd_control", "psd_signal", "csd")}}
    return ProfileEntry(
        name=name,
        artefact=Spectrum.from_components(low, high, V0, below=None, above=0.0, units="ratio^2/Hz"),
        gain=Gain(centre, H, below=float(H[0])),
        ongoing=Spectrum.from_components(low, high, np.clip(S, 0.0, None), below=None, above=0.0,
                                         units="ratio^2/Hz"),
        signal_level=spectra["signal_level"], control_level=spectra["control_level"], meta=meta)


def _bleaching(record: dict, channel: str) -> Bleaching:
    """Shape of the bleaching of one channel from a fit record (flat if it has none)."""
    p = record.get("baselines", {}).get(channel)
    if not p or not all(k in p for k in ("a1", "a2", "b1", "b2")):
        return Bleaching(1.0)
    return Bleaching(1.0, float(p["a1"]), float(p["b1"]), float(p["a2"]), float(p["b1"]) + float(p["b2"]))


def _preprocessed(recordings) -> Iterable[Preprocessed]:
    if isinstance(recordings, Derivative):
        from ..dataset import RecordingId

        keys = recordings.recordings.index.droplevel("signal").unique()
        for key in keys:
            yield recordings.dataset.load_preprocessed(RecordingId(*key), recordings.name)
        return
    if isinstance(recordings, Preprocessed):
        yield recordings
        return
    for i, pre in enumerate(recordings):
        if not isinstance(pre, Preprocessed):
            raise TypeError(f"build_profile takes Preprocessed recordings or a Derivative; item {i} is "
                            f"{type(pre).__name__}.")
        yield pre


def build_profile(
    recordings: Union[Derivative, Preprocessed, Iterable[Preprocessed]],
    *,
    floor=0.0,
    signals: Optional[Sequence[str]] = None,
    segment_s: float = 200.0,
    min_segment_s: float = 120.0,
    min_artefact_fraction: float = 0.2,
    gain_limits: Tuple[float, float] = (0.0, 15.0),
) -> Profile:
    """A profile measured on preprocessed recordings: one entry per signal and recording.

    Each signal must have been fitted with its control by ``joint`` or
    ``sequential``, which store both baselines. Its spectra are measured
    by ``measure_spectra`` and turned into an entry by
    ``entry_from_spectra``. The bleaching of each channel is the shape of
    the fitted baseline (``a1``, ``a2``, ``b1``, ``b2`` of the fit
    record). The entry is named ``<stem>:<signal>`` for a recording of a
    project, ``<n>:<signal>`` (from 0) otherwise.

    The light-independent floor cannot be told apart from the shared
    artefact without changes of light level (excitation power steps) or
    periods without light, so it is given. With the default of 0 all
    control noise is taken as artefact: the profile then gives back the
    spectra of the recordings at their own light levels, and a
    simulation at a lower light level has too little noise. The
    recordings hold only frequencies below their Nyquist frequency; the
    spectra of the profile are 0 above the last component.

    Args:
        recordings: A ``Derivative`` (all its recordings), one
            ``Preprocessed``, or an iterable of them.
        floor: The floor in the raw units of the recordings: a number
            (raw**2 / Hz, white within the measured band), a
            ``Spectrum``, or a pair ``(signal, control)`` of either.
        signals: The signals to measure; None for every signal that has
            both baselines (others are passed over, with a log message).
        segment_s, min_segment_s: See ``measure_spectra``.
        min_artefact_fraction, gain_limits: See ``entry_from_spectra``.

    Raises:
        KeyError: If a signal named in ``signals`` lacks a baseline.
        ValueError: If no entry could be measured.
    """
    floor_signal, floor_control = floor if isinstance(floor, (tuple, list)) else (floor, floor)
    entries = []
    grid = None
    for i, pre in enumerate(_preprocessed(recordings)):
        stem = pre.id.stem if pre.id is not None else str(i)
        names = pre.signals if signals is None else [s for s in signals if s in pre.signals]
        for sig in names:
            try:
                spectra = measure_spectra(pre, sig, segment_s, min_segment_s)
            except KeyError as err:
                if signals is not None:
                    raise
                logger.info(f"{stem}: {err.args[0]}")
                continue
            if spectra is None:
                logger.warning(f"{stem}: signal {sig!r} has no stretch of {min_segment_s:g} s without "
                               "a rejected sample; it is left out of the profile.")
                continue
            entry = entry_from_spectra(f"{stem}:{sig}", spectra, floor_signal, floor_control,
                                       min_artefact_fraction, gain_limits)
            fit = pre.fits.get(sig, {})
            entry.signal_bleaching = _bleaching(fit, "signal")
            entry.control_bleaching = _bleaching(fit, "control")
            entry.meta.update({"method": fit.get("method"),
                               "control": fit.get("channels", {}).get("control"),
                               "recording": None if pre.id is None else dict(zip(pre.id.LEVELS, (
                                   pre.id.subject, pre.id.session, pre.id.task, pre.id.run, pre.id.label))),
                               "signal": sig})
            entries.append(entry)
            if grid is None:
                grid = (np.asarray(spectra["low_hz"]), np.asarray(spectra["high_hz"]))
    if not entries:
        raise ValueError("No signal of the recordings could be measured: a profile needs signals "
                         f"fitted with their control by 'joint' or 'sequential', with {min_segment_s:g} s "
                         "or more without a rejected sample.")
    return Profile(entries,
                   floor_signal=_floor_spectrum(floor_signal, *grid),
                   floor_control=_floor_spectrum(floor_control, *grid),
                   meta={"source": "build_profile", "n_entries": len(entries), "segment_s": segment_s,
                         "min_artefact_fraction": min_artefact_fraction,
                         "gain_limits": list(gain_limits)})


def with_floor(profile: Profile, floor, min_artefact_fraction: Optional[float] = None,
               gain_limits: Optional[Tuple[float, float]] = None) -> Profile:
    """The profile measured again with another floor, from the spectra its entries keep.

    Only for a profile from ``build_profile``: each entry is rebuilt by
    ``entry_from_spectra`` from the measured spectra in its ``meta``.

    Args:
        profile: A profile from ``build_profile``.
        floor: As for ``build_profile``.
        min_artefact_fraction, gain_limits: None to keep those of the
            profile.

    Raises:
        ValueError: If an entry keeps no measured spectra.
    """
    floor_signal, floor_control = floor if isinstance(floor, (tuple, list)) else (floor, floor)
    frac = profile.meta.get("min_artefact_fraction", 0.2) if min_artefact_fraction is None else min_artefact_fraction
    limits = tuple(profile.meta.get("gain_limits", (0.0, 15.0))) if gain_limits is None else tuple(gain_limits)
    entries = []
    grid = None
    for e in profile.entries:
        m = e.meta.get("measured")
        if m is None:
            raise ValueError(f"Entry {e.name!r} keeps no measured spectra; only a profile from "
                             "build_profile can be measured again.")
        spectra = {**{k: e.meta[k] for k in ("signal_level", "control_level", "signal_floor_level",
                                               "control_floor_level", "fs", "segment_s", "duration_s")}, **m}
        new = entry_from_spectra(e.name, spectra, floor_signal, floor_control, frac, limits)
        new.meta.update({k: v for k, v in e.meta.items() if k not in new.meta})
        entries.append(replace(new, signal_bleaching=e.signal_bleaching, control_bleaching=e.control_bleaching))
        if grid is None:
            grid = (np.asarray(m["low_hz"]), np.asarray(m["high_hz"]))
    return Profile(entries, floor_signal=_floor_spectrum(floor_signal, *grid),
                   floor_control=_floor_spectrum(floor_control, *grid),
                   relative_signal=profile.relative_signal, relative_control=profile.relative_control,
                   meta={**profile.meta, "min_artefact_fraction": frac, "gain_limits": list(limits)})
