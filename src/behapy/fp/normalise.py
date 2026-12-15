"""Normalisation of the signal channels of a recording."""
import json
import logging
import numpy as np
import pandas as pd

from ..containers import QUANTITIES, Preprocessed, Raw
from .io import index_seconds
from .methods import METHODS


logger = logging.getLogger(__name__)

# The types of a reference channel. A signal without a reference channel
# takes the method that the config gives for "raw".
REFERENCE_TYPES = ("isosbestic", "control", "ratiometric")


def _plain(value):
    """``value`` in the types that it has after a round trip through JSON."""
    return json.loads(json.dumps(value))


def normalise(raw: Raw, config=None, *, interval_steps=()) -> Preprocessed:
    """Normalise every signal channel of a recording to dF/F.

    The method of a signal channel follows from the type of its
    reference channel: ``config.normalisation`` gives a key of
    ``behapy.fp.METHODS`` for ``"isosbestic"``, ``"control"`` and
    ``"ratiometric"``, and for ``"raw"``, a signal without a reference.
    The methods: ``detrend`` (high-pass filter), ``debleach`` (double
    exponential through all samples of the signal), ``sequential`` (a
    double exponential per channel, then a robust regression of signal
    on control) and ``joint`` (step-aware joint fit of signal and
    control). A control of type ``ratiometric`` is fitted by ``joint``
    exactly as an isosbestic control, with a warning.

    Args:
        raw: A ``behapy.containers.Raw``: the channels of one recording,
            indexed by time (a TimedeltaIndex, or seconds), with rejected
            samples NaN, their sampling rate, the type of each channel
            and the reference channel of each signal.
        config: A ``behapy.config.PreprocessConfig``: the method for
            each type of reference channel, and the settings of
            ``detrend`` and ``joint``. None: the default config.
        interval_steps: The rejected intervals whose step is of a kind
            of their own, ``(start, end, kind)``: times in seconds on
            the clock of the recording, and ``"instrument"`` or
            ``"keep"`` (``behapy.fp.joint_fit_arrays``). Only ``joint``
            uses them. ``Dataset.normalise`` takes them from the
            rejections file.

    Returns:
        A ``behapy.containers.Preprocessed`` with the index, the
        sampling rate, the types, the references and the id of ``raw``.
        Its ``data`` has the column levels ``(signal, quantity)``, the
        signals sorted. For every signal channel: ``dff``, the dF/F as a
        fraction; ``raw``, the channel as it was given; and for a signal
        with a reference channel ``control_raw``, that channel, whether
        or not the method uses it. The other quantities depend on the
        method:

        - ``detrend``: ``highpass`` and ``lowpass``, the high-pass and
          low-pass filtered channel;
        - ``debleach``: ``baseline``, the baseline of the signal;
        - ``sequential``: ``baseline`` and ``control_baseline``, those
          of signal and control;
        - ``joint``: ``baseline``, ``control_baseline`` and
          ``control_ratio``, so that
          ``1 + dff = raw / (baseline * control_ratio)``.

        The z-score of the dF/F is not a column: ``Preprocessed.z``
        gives it.

        ``fits`` holds, under each signal name, the fit record of that
        channel: ``method``, ``zero_level`` (the rule that sets the zero
        of dF/F), ``channels`` (``signal``, the name of the channel;
        ``control`` and ``control_type``, the name and the type of the
        control that the method used, both None for a method that uses
        none), ``settings`` (the section of the method in
        ``config.to_dict()``, ``{}`` for a method without settings),
        ``baselines`` and ``diagnostics`` (see ``behapy.fp.methods``).
        The records are in the types of JSON (lists, not tuples), so
        that a stored recording loads equal to what was stored.
        ``config`` is ``config.to_dict()``.

    Raises:
        TypeError: If ``raw`` is not a ``Raw``, or ``config`` not a
            ``PreprocessConfig``.
        ValueError: If the recording has no signal channel; if the
            config gives a name that is not a method, or a method that
            needs a control for a signal without a reference; if a
            reference channel has an unknown type; or if a method cannot
            fit the channel (its message names the channel).
    """
    # imported here: behapy.config imports this package
    from ..config import PreprocessConfig

    if not isinstance(raw, Raw):
        raise TypeError(
            "normalise takes a behapy.containers.Raw, not "
            f"{type(raw).__name__}; Raw(data, fs, types, references) makes one "
            "from a frame of channels."
        )
    if config is None:
        config = PreprocessConfig()
    if not isinstance(config, PreprocessConfig):
        raise TypeError(
            "config must be a behapy.config.PreprocessConfig, not "
            f"{type(config).__name__}; PreprocessConfig.from_dict makes one "
            "from a dict."
        )
    channels = raw.data
    channel_types = raw.types
    references = raw.references
    t = index_seconds(channels.index)
    signals = raw.signals
    if not signals:
        raise ValueError(
            "The recording has no channel of type 'signal'; the types of its "
            f"channels are {dict(channel_types)}."
        )
    columns = {}
    records = {}
    for ch in signals:
        quantities = {"raw": channels[ch]}
        ref_ch = references[ch]
        if ref_ch is None:
            # Signal has no reference, use method for raw
            ref_type = "raw"
        else:
            ref_type = channel_types[ref_ch]
            if ref_type not in REFERENCE_TYPES:
                raise ValueError(
                    f"Unknown reference channel type {ref_type} for channel {ch}"
                )
            quantities["control_raw"] = channels[ref_ch]
        name = config.normalisation.get(ref_type)
        if name not in METHODS:
            raise ValueError(
                f"'{name}' is not a normalisation method (given for the "
                f"reference type '{ref_type}' of channel '{ch}'; valid: "
                f"{', '.join(METHODS)})."
            )
        method = METHODS[name]
        if method.needs_control and ref_ch is None:
            free = [m for m in METHODS if not METHODS[m].needs_control]
            raise ValueError(
                f"The method '{name}' needs a control channel, and channel "
                f"'{ch}' has no reference channel. A signal without a "
                f"reference takes one of: {', '.join(free)}."
            )
        logger.info(f"Normalising channel {ch} using method {name}")
        control = ref_ch if method.needs_control else None
        control_type = None if control is None else ref_type
        if name == "joint" and control_type == "ratiometric":
            logger.warning(
                f"Control '{control}' is typed 'ratiometric'. It is fitted as "
                "an isosbestic control. If it carries an inverted copy of the "
                "sensor signal with ratio r < 0, slow levels are scaled by 1 - r "
                "and the `negative_coupling` flag may not be raised for small r. "
                "See the documentation."
            )
        fit = method.run(
            t,
            channels[ch].to_numpy(dtype=np.float64),
            None if control is None else channels[control].to_numpy(dtype=np.float64),
            raw.fs,
            getattr(config, name) if method.settings is not None else None,
            names=(f"channel '{ch}'", f"channel '{control}'"),
            interval_steps=interval_steps,
        )
        quantities.update(fit.columns)
        records[ch] = _plain({
            "method": fit.record["method"],
            "zero_level": fit.record["zero_level"],
            "channels": {
                "signal": ch,
                "control": control,
                "control_type": control_type,
            },
            "settings": fit.record["settings"],
            "baselines": fit.record["baselines"],
            "diagnostics": fit.record["diagnostics"],
        })
        columns[ch] = quantities
        logger.info(
            f"Normalised channel {ch} using method {name}, with quantities "
            f"{[q for q in QUANTITIES if q in quantities]}"
        )
    data = pd.DataFrame(
        {
            (ch, quantity): columns[ch][quantity]
            for ch in columns
            for quantity in QUANTITIES
            if quantity in columns[ch]
        },
        index=channels.index,
    )
    data.columns = pd.MultiIndex.from_tuples(data.columns, names=["signal", "quantity"])
    return Preprocessed(
        data=data,
        fs=raw.fs,
        fits=records,
        types=dict(raw.types),
        references=dict(raw.references),
        id=raw.id,
        config=_plain(config.to_dict()),
    )
