"""Filter-based normalisation of a single channel.

The channel is high-pass filtered and divided by its low-pass filtered
level, so the zero of dF/F is the local mean of the channel on the time
scale of the high-pass filter. Both filters are zero-phase FIR filters
(``scipy.signal.firwin`` applied forwards and backwards), set by the
``detrend`` section of the preprocess config
(``behapy.fp.settings.DetrendSettings``).

Rejected samples (NaN in the channel) are filled by linear interpolation
for the filters only: every output is NaN where the channel is NaN.
"""
from dataclasses import dataclass
from functools import lru_cache
import logging
import numpy as np
import scipy.signal as sig
from .settings import DetrendSettings


logger = logging.getLogger(__name__)

# Value of "method" and of "zero_level" in the fit record
DETREND_METHOD = "detrend"
DETREND_ZERO_LEVEL = "highpass"
# The defaults of detrend_arrays. They are stated once, in
# DetrendSettings.
HP_NUMTAPS = DetrendSettings.hp_numtaps
HP_CUTOFF = DetrendSettings.hp_cutoff
LP_NUMTAPS = DetrendSettings.lp_numtaps
LP_CUTOFF = DetrendSettings.lp_cutoff
SCALE = DetrendSettings.scale


@dataclass
class DetrendFit:
    """Result of detrend_arrays.

    Attributes:
        dff: dF/F as a fraction, one value per sample: the high-pass
            filtered channel divided by the low-pass filtered channel,
            or by its mean over the valid samples.
        fhp: The high-pass filtered channel, in raw units.
        flp: The low-pass filtered channel, in raw units.

    All three are float64 arrays as long as the channel, NaN where the
    channel is NaN.
    """

    dff: np.ndarray
    fhp: np.ndarray
    flp: np.ndarray


@lru_cache(maxsize=16)
def _fir(numtaps: int, cutoff: float, fs: float, pass_zero: bool) -> np.ndarray:
    """Coefficients of a FIR filter with one cutoff frequency.

    The coefficients are kept for the settings used last, the sampling
    rate among them, so that a filter is designed once for the
    recordings that share them.

    Args:
        numtaps: Length of the filter in samples.
        cutoff: Cutoff frequency in Hz.
        fs: Sampling rate in Hz.
        pass_zero: True for a low-pass filter, False for a high-pass
            filter (which needs an odd ``numtaps``).

    Returns:
        The ``numtaps`` coefficients, as a read-only array.
    """
    kind = "low-pass" if pass_zero else "high-pass"
    logger.debug(
        f"Creating new {kind} FIR filter with numtaps={numtaps}, "
        f"cutoff={cutoff}, fs={fs}"
    )
    b = sig.firwin(numtaps, cutoff=[cutoff], fs=fs, pass_zero=pass_zero)
    b.flags.writeable = False
    return b


def _filter(
    F: np.ndarray, fs: float, numtaps: int, cutoff: float, pass_zero: bool
) -> np.ndarray:
    """Zero-phase FIR filter of a channel.

    Args:
        F: Fluorescence of one channel as a float64 array; NaN marks a
            rejected sample.
        fs: Sampling rate in Hz.
        numtaps: Length of the filter in samples.
        cutoff: Cutoff frequency in Hz.
        pass_zero: True for a low-pass filter, False for a high-pass
            filter.

    Returns:
        The filtered samples in raw units, as a float64 array as long as
        ``F``. NaN samples are filled by linear interpolation over the
        sample positions (by the nearest valid sample at the ends)
        before filtering, and are NaN again in the result.
    """
    b = _fir(int(numtaps), float(cutoff), float(fs), pass_zero)
    rejected = np.isnan(F)
    filled = F
    if rejected.any() and not rejected.all():
        position = np.arange(F.size)
        filled = np.interp(position, position[~rejected], F[~rejected])
    filtered = sig.filtfilt(b, 1, filled, axis=0).astype(np.float64)
    filtered[rejected] = np.nan
    return filtered


def detrend_arrays(
    F: np.ndarray,
    fs: float,
    *,
    hp_numtaps: int = HP_NUMTAPS,
    hp_cutoff: float = HP_CUTOFF,
    lp_numtaps: int = LP_NUMTAPS,
    lp_cutoff: float = LP_CUTOFF,
    scale: bool = SCALE,
) -> DetrendFit:
    """Detrend one channel with a high-pass filter.

    dF/F is the high-pass filtered channel divided by the low-pass
    filtered channel sample by sample (``scale``, the default) or by the
    mean of the low-pass filtered channel over the valid samples. Its
    zero is the local mean of the channel on the time scale of the
    high-pass filter.

    Args:
        F: Fluorescence samples of one channel, at a constant sampling
            rate; NaN marks a rejected sample. Rejected samples are
            interpolated for the filters and are NaN in every output.
        fs: Sampling rate in Hz.
        hp_numtaps: Length of the high-pass filter in samples (odd).
        hp_cutoff: Cutoff frequency of the high-pass filter in Hz.
        lp_numtaps: Length of the low-pass filter in samples.
        lp_cutoff: Cutoff frequency of the low-pass filter in Hz.
        scale: True: divide by the low-pass filtered channel sample by
            sample. False: divide by its mean over the valid samples.

    The defaults are those of DetrendSettings, and so of the default
    preprocess config.

    Returns:
        A DetrendFit with ``dff``, ``fhp`` and ``flp``. A channel
        without a valid sample gives NaN everywhere.

    Raises:
        ValueError: If ``F`` is not one-dimensional, or (from
            ``scipy.signal.filtfilt``) if it has no more than three
            times as many samples as the longer filter has taps.
    """
    F = np.asarray(F, dtype=np.float64)
    if F.ndim != 1:
        raise ValueError(f"F must be one-dimensional (its shape is {F.shape}).")
    fhp = _filter(F, fs, hp_numtaps, hp_cutoff, pass_zero=False)
    flp = _filter(F, fs, lp_numtaps, lp_cutoff, pass_zero=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        if scale:
            dff = fhp / flp
        elif np.isnan(flp).all():
            dff = np.full(F.shape, np.nan)
        else:
            # the mean over the valid samples: the rejected ones are NaN
            dff = fhp / np.nanmean(flp)
    return DetrendFit(dff=dff, fhp=fhp, flp=flp)
