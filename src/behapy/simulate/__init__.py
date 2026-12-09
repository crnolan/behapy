"""Simulated two-channel fibre photometry recordings with a known truth.

A recording is a sensor channel and a control channel in raw units: the
bleaching of each channel, a multiplicative artefact shared by both with
a gain ``H(f)`` in the sensor channel, noise that does not depend on the
light level, and the true dF/F of the sensor built from behavioural
events and ongoing activity (see ``behapy.simulate.model``).

Modules:

- ``events``: behavioural schedules (random ratio, random interval) with
  a variable response rate, producing event tables with per-outcome
  response counts; independent of photometry.
- ``spectra``: spectra and frequency gains, Gaussian noise synthesis.
- ``sensor``: the true sensor signal (dF/F) from events, with amplitudes
  optionally scaled by per-event covariates.
- ``model``: the recording model, ``simulate_recording`` and the
  ``Simulation`` it returns.
- ``profiles``: ``Profile``, the spectra, light levels and bleaching that
  presets draw from; ``default_profile``; ``build_profile`` measures one
  on preprocessed recordings.
- ``presets``: recording specifications by regime, and modifiers.
- ``write``: writing recordings into a project folder that behapy reads.

Everything but ``write`` and ``Profile.save`` and ``Profile.load`` works
in memory.

Example::

    import numpy as np
    from behapy.dataset import RecordingId
    from behapy.simulate import (RandomRatio, default_profile, presets, simulate_events,
                                 simulate_recording, write_recording)

    rng = np.random.default_rng(1)
    spec = presets.dim_control(default_profile(), rng, duration=1800)
    events = simulate_events(RandomRatio(10), spec.duration, rng)
    sim = simulate_recording(spec, events, seed=2)        # sim.raw, sim.truth
    write_recording(sim, "sim-project", RecordingId("sim01", "dim", "RR10", "1", "sim"),
                    events=events)
"""
from .events import Outcome, RandomInterval, RandomRatio, ResponseProcess, annotate_runs, simulate_events
from .model import (DEFAULT_FS, Bleaching, ChannelSpec, Dropout, FloorNoise, PowerSchedule, RecordingSpec,
                    SharedSpec, Simulation, simulate_recording, spec_to_dict)
from .profiles import Profile, ProfileEntry, build_profile, default_profile, with_floor
from .sensor import EventResponse, GammaKernel, Modulation, ResponseKernel, SensorSpec
from .spectra import Gain, Spectrum
from .write import load_truth, rejected_intervals, write_recording
from . import presets

__all__ = [
    "Outcome", "RandomInterval", "RandomRatio", "ResponseProcess", "annotate_runs", "simulate_events",
    "DEFAULT_FS", "Bleaching", "ChannelSpec", "Dropout", "FloorNoise", "PowerSchedule", "RecordingSpec",
    "SharedSpec", "Simulation", "simulate_recording", "spec_to_dict",
    "Profile", "ProfileEntry", "build_profile", "default_profile", "with_floor",
    "EventResponse", "GammaKernel", "Modulation", "ResponseKernel", "SensorSpec",
    "Gain", "Spectrum",
    "load_truth", "rejected_intervals", "write_recording",
    "presets",
]
