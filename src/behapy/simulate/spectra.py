"""Spectra, frequency gains and Gaussian noise synthesis.

Spectra are one-sided power spectral densities in units per Hz. Measured
spectra are given on the half-octave grid of the control ranges of the
joint fit, component ``k`` spanning ``0.02 * 2**(k / 2)`` to
``0.02 * 2**((k + 1) / 2)`` Hz, as step functions that keep the mean
density of every component (``Spectrum.from_components``). Spectra given
at points are interpolated linearly in log-frequency and log-density.

Because spectra are given in Hz, a series synthesised at any sampling
rate has the same content in every band below that rate's Nyquist
frequency.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import fft as sfft

GRID_START = 0.02
GRID_STEP = 0.5  # octaves


def grid_edges(f_max: float, f_start: float = GRID_START, step: float = GRID_STEP) -> np.ndarray:
    """Component edges ``f_start * 2**(k * step)`` up to ``f_max``.

    The last edge is ``f_max`` itself if it does not fall on the grid.
    """
    k_max = int(np.floor(np.log2(f_max / f_start) / step + 1e-9))
    edges = f_start * 2.0 ** (np.arange(k_max + 1) * step)
    if f_max - edges[-1] > 1e-9 * f_max:
        edges = np.append(edges, f_max)
    return edges


def component_centres(edges: np.ndarray) -> np.ndarray:
    """Geometric centres of the components between ``edges``."""
    return np.sqrt(edges[:-1] * edges[1:])


@dataclass
class Spectrum:
    """A one-sided PSD given at frequencies (normally component centres).

    Attributes:
        freqs: Increasing frequencies in Hz (> 0).
        density: PSD at ``freqs`` (units**2 / Hz), >= 0.
        below: Density used below ``freqs[0]`` (None: hold ``density[0]``).
            DC is always 0.
        above: Density used above ``freqs[-1]`` (None: extrapolate the
            log-log slope of the last two points; 0 cuts the spectrum).
        units: Free-text units for bookkeeping.
        edges: Optional component edges (``len(density) + 1`` values). If
            given, the spectrum is the step function that equals
            ``density[k]`` between ``edges[k]`` and ``edges[k + 1]``, which
            preserves the band mean of every component exactly; ``below``
            and ``above`` apply outside the edges. Use this for spectra
            measured as component means (interpolating such means in
            log-log overshoots where the spectrum is steep).
    """

    freqs: np.ndarray
    density: np.ndarray
    below: Optional[float] = None
    above: Optional[float] = None
    units: str = ""
    edges: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.freqs = np.asarray(self.freqs, dtype=float)
        self.density = np.asarray(self.density, dtype=float)
        if self.freqs.shape != self.density.shape or self.freqs.ndim != 1:
            raise ValueError("freqs and density must be 1-D and the same length")
        if np.any(np.diff(self.freqs) <= 0) or self.freqs[0] <= 0:
            raise ValueError("freqs must be positive and increasing")
        if np.any(self.density < 0):
            raise ValueError("density must be non-negative")
        if self.edges is not None:
            self.edges = np.asarray(self.edges, dtype=float)
            if self.edges.size != self.density.size + 1 or np.any(np.diff(self.edges) <= 0):
                raise ValueError("edges must be increasing with len(density) + 1 values")

    @classmethod
    def from_components(cls, low: np.ndarray, high: np.ndarray, density: np.ndarray,
                        below: Optional[float] = None, above: Optional[float] = 0.0,
                        units: str = "") -> "Spectrum":
        """Step spectrum from contiguous components ``[low, high)`` and their mean densities."""
        low, high = np.asarray(low, float), np.asarray(high, float)
        if np.any(np.abs(low[1:] - high[:-1]) > 1e-9 * high[:-1]):
            raise ValueError("components must be contiguous")
        edges = np.append(low, high[-1])
        if edges[0] <= 0:  # a component starting at 0 Hz: use a small positive edge
            edges[0] = min(1e-6, edges[1] / 10)
        return cls(np.sqrt(edges[:-1] * edges[1:]), np.asarray(density, float), below=below, above=above,
                   units=units, edges=edges)

    @classmethod
    def flat(cls, density: float, units: str = "") -> "Spectrum":
        """White spectrum with the same density at every frequency."""
        return cls(np.array([1.0, 2.0]), np.array([density, density]), below=density,
                   above=density, units=units)

    @classmethod
    def power_law(cls, density_at_1hz: float, exponent: float, f_min: float = 0.001,
                  f_max: float = 1000.0, units: str = "") -> "Spectrum":
        """``density_at_1hz * f**(-exponent)`` between ``f_min`` and ``f_max``."""
        f = np.array([f_min, 1.0, f_max])
        return cls(f, density_at_1hz * f ** (-exponent), units=units)

    @classmethod
    def from_function(cls, density, f_min: float = 1e-4, f_max: float = 1e4, n: int = 401,
                      below: Optional[float] = None, above: Optional[float] = 0.0,
                      units: str = "") -> "Spectrum":
        """Spectrum of a function of frequency, sampled at ``n`` log-spaced points.

        Args:
            density: Function of an array of frequencies in Hz that
                returns the density there (units**2 / Hz), positive
                between ``f_min`` and ``f_max``.
            f_min, f_max: Range of the points in Hz.
            n: Number of points; between them the density is
                interpolated linearly in log-frequency and log-density.
            below, above: Density below ``f_min`` and above ``f_max``
                (``below=None`` holds the density at ``f_min``).
            units: Free-text units.
        """
        f = np.geomspace(f_min, f_max, n)
        return cls(f, np.asarray(density(f), dtype=float), below=below, above=above, units=units)

    def to_dict(self) -> dict:
        """The spectrum as a dict of numbers and lists (``from_dict`` reads it)."""
        return {"freqs": self.freqs.tolist(), "density": self.density.tolist(), "below": self.below,
                "above": self.above, "units": self.units,
                "edges": None if self.edges is None else self.edges.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Spectrum":
        """The spectrum that ``to_dict`` wrote."""
        return cls(np.asarray(d["freqs"], float), np.asarray(d["density"], float), below=d.get("below"),
                   above=d.get("above"), units=d.get("units", ""),
                   edges=None if d.get("edges") is None else np.asarray(d["edges"], float))

    def scaled(self, factor: float) -> "Spectrum":
        """Copy with the density multiplied by ``factor``."""
        return Spectrum(self.freqs.copy(), self.density * factor,
                        None if self.below is None else self.below * factor,
                        None if self.above is None else self.above * factor, self.units,
                        None if self.edges is None else self.edges.copy())

    def __call__(self, f: np.ndarray) -> np.ndarray:
        f = np.asarray(f, dtype=float)
        if self.edges is not None:
            out = np.zeros_like(f)
            k = np.searchsorted(self.edges, f, side="right") - 1
            inside = (k >= 0) & (k < self.density.size)
            out[inside] = self.density[k[inside]]
            lo = (f > 0) & (f < self.edges[0])
            out[lo] = self.density[0] if self.below is None else self.below
            hi = f >= self.edges[-1]
            out[hi] = self.density[-1] if self.above is None else self.above
            return out
        out = np.zeros_like(f)
        pos = self.density > 0
        inside = (f >= self.freqs[0]) & (f <= self.freqs[-1])
        if inside.any():
            if pos.all():
                out[inside] = np.exp(np.interp(np.log(f[inside]), np.log(self.freqs),
                                               np.log(self.density)))
            else:
                out[inside] = np.interp(np.log(f[inside]), np.log(self.freqs), self.density)
        lo = (f > 0) & (f < self.freqs[0])
        out[lo] = self.density[0] if self.below is None else self.below
        hi = f > self.freqs[-1]
        if hi.any():
            if self.above is not None:
                out[hi] = self.above
            elif self.freqs.size >= 2 and self.density[-1] > 0 and self.density[-2] > 0:
                slope = np.log(self.density[-1] / self.density[-2]) / np.log(
                    self.freqs[-1] / self.freqs[-2])
                out[hi] = self.density[-1] * (f[hi] / self.freqs[-1]) ** slope
            else:
                out[hi] = self.density[-1]
        return out

    def band_variance(self, lo: float, hi: float, n: int = 512) -> float:
        """Variance between ``lo`` and ``hi`` Hz (numerical integral)."""
        f = np.geomspace(max(lo, 1e-6), hi, n)
        return float(np.trapezoid(self(f), f))


@dataclass
class Gain:
    """A real, zero-phase gain as a function of frequency.

    Values are interpolated linearly in log-frequency between ``freqs``;
    ``below`` is used for ``f < freqs[0]`` (and at DC), the last value is
    held above ``freqs[-1]``.
    """

    freqs: np.ndarray
    values: np.ndarray
    below: float = 1.0

    def __post_init__(self) -> None:
        self.freqs = np.asarray(self.freqs, dtype=float)
        self.values = np.asarray(self.values, dtype=float)
        if self.freqs.shape != self.values.shape or np.any(np.diff(self.freqs) <= 0):
            raise ValueError("freqs must be increasing and match values")

    @classmethod
    def constant(cls, value: float) -> "Gain":
        """The same gain at every frequency."""
        return cls(np.array([1.0]), np.array([value]), below=value)

    def to_dict(self) -> dict:
        """The gain as a dict of numbers and lists (``from_dict`` reads it)."""
        return {"freqs": self.freqs.tolist(), "values": self.values.tolist(), "below": self.below}

    @classmethod
    def from_dict(cls, d: dict) -> "Gain":
        """The gain that ``to_dict`` wrote."""
        return cls(np.asarray(d["freqs"], float), np.asarray(d["values"], float), below=float(d["below"]))

    def __call__(self, f: np.ndarray) -> np.ndarray:
        f = np.asarray(f, dtype=float)
        out = np.full(f.shape, self.below, dtype=float)
        sel = f >= self.freqs[0]
        if sel.any():
            out[sel] = np.interp(np.log(f[sel]), np.log(self.freqs), self.values)
        return out


def _spectrum_coefficients(spectrum: Spectrum, m: int, fs: float,
                           rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    f = sfft.rfftfreq(m, d=1.0 / fs)
    psd = spectrum(f)
    psd[0] = 0.0
    # E|X_k|^2 = psd * fs * m / 2 for 0 < k < m/2 with the irfft scaling.
    sd = np.sqrt(psd * fs * m / 4.0)
    X = sd * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    if m % 2 == 0:
        X[-1] = np.sqrt(psd[-1] * fs * m / 2.0) * rng.standard_normal()
    return f, X


def synthesize(spectrum: Spectrum, n: int, fs: float, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean Gaussian series with one-sided PSD ``spectrum`` (units/Hz).

    Frequency-domain synthesis with independent complex Gaussian
    coefficients on a circular series of fast FFT length ``m >= n``,
    truncated to ``n`` samples. The expected variance is the integral of
    the PSD from ``fs / m`` to ``fs / 2``.
    """
    m = sfft.next_fast_len(n, real=True)
    _, X = _spectrum_coefficients(spectrum, m, fs, rng)
    return sfft.irfft(X, n=m)[:n]


def synthesize_with_gain(spectrum: Spectrum, gain: "Gain", n: int, fs: float,
                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A series with PSD ``spectrum`` and the same series filtered by ``gain``.

    Both are computed in one frequency-domain pass on the circular series
    (no edge effects from the filter), then truncated to ``n`` samples.
    """
    m = sfft.next_fast_len(n, real=True)
    f, X = _spectrum_coefficients(spectrum, m, fs, rng)
    g = gain(f)
    g[0] = gain.below
    return sfft.irfft(X, n=m)[:n], sfft.irfft(X * g, n=m)[:n]


def apply_gain(x: np.ndarray, gain: Gain, fs: float) -> np.ndarray:
    """Filter ``x`` with the real, zero-phase frequency response ``gain``."""
    n = x.size
    f = sfft.rfftfreq(n, d=1.0 / fs)
    g = gain(f)
    g[0] = gain.below
    return sfft.irfft(sfft.rfft(x) * g, n=n)


def band_variance_of_series(x: np.ndarray, fs: float, lo: float, hi: float) -> float:
    """Variance of ``x`` between ``lo`` and ``hi`` Hz from its periodogram."""
    n = x.size
    X = sfft.rfft(x - x.mean())
    f = sfft.rfftfreq(n, d=1.0 / fs)
    p = np.abs(X) ** 2 / n ** 2
    p[1:] *= 2.0
    if n % 2 == 0:
        p[-1] /= 2.0
    sel = (f >= lo) & (f < hi)
    return float(p[sel].sum())
