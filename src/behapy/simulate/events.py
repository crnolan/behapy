"""Behavioural event schedules for simulated sessions.

This module knows nothing about photometry. It produces BIDS-style event
tables (``onset``, ``duration``, ``event_id``; seconds) that the
photometry generator, or any other consumer, can use.

Two reinforcement schedules are provided:

- ``RandomRatio``: every response is rewarded with probability
  ``1 / ratio``, independently of time.
- ``RandomInterval``: a reward is armed after an exponentially
  distributed interval with mean ``interval``; the first response after
  arming is rewarded, and the next interval starts at that response.

Responses come from a ``ResponseProcess``: after each response there
is a dead time of ``min_interval``, then an exponential wait whose rate
follows a slowly varying response rate (log-normal, Ornstein-Uhlenbeck in
log rate, mean ``rate``). The rate varies by default, so the number of
responses per outcome is not tied to the time taken to make them; set
``rate_sd = 0`` for a fixed rate.

``annotate_runs`` adds the count of responses each outcome took, as the
agent experienced it, to any events table (see its docstring).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd

EVENT_COLUMNS = ("onset", "duration", "event_id")


@dataclass
class ResponseProcess:
    """Operant responses (e.g. lever presses) with a slowly varying rate.

    The target response rate is ``r(t) = rate * exp(x(t) - rate_sd**2 / 2)``
    where ``x`` is an Ornstein-Uhlenbeck process with standard deviation
    ``rate_sd`` and time constant ``rate_timescale``, so ``r`` is
    log-normal with mean ``rate``. After each response there is a dead
    time of ``min_interval``; the next response then arrives with hazard
    ``1 / (1 / r(t) - min_interval)``, so that while ``r`` is constant the
    mean interval is ``1 / r``. The first response follows ``start`` with
    hazard ``r(t)``. ``r`` is capped at ``max_rate_fraction / min_interval``.

    Attributes:
        rate: Mean target response rate in Hz.
        min_interval: Minimum interval between responses in seconds.
        duration: Duration recorded for each response in seconds.
        event_id: Label of the response events.
        rate_sd: Standard deviation of the log rate (0 for a fixed rate).
        rate_timescale: Time constant of the log-rate fluctuations in
            seconds.
        max_rate_fraction: Cap on ``r * min_interval``.

    With the defaults ``rate_sd = 0.8`` and ``rate_timescale = 60`` the
    press counts in windows of 30 to 300 s have Fano factors of about 2.5
    to 6 at 0.11 Hz, as in recorded operant sessions; a fixed rate gives
    about 0.8. Bursts on shorter time scales are not modelled (the
    coefficient of variation of the intervals between responses is about
    1.4).
    """

    rate: float = 0.2
    min_interval: float = 0.5
    duration: float = 0.3
    event_id: str = "press"
    rate_sd: float = 0.8
    rate_timescale: float = 60.0
    max_rate_fraction: float = 0.9

    def __post_init__(self) -> None:
        if self.rate <= 0:
            raise ValueError("rate must be positive")
        if self.min_interval < 0 or self.min_interval >= 1.0 / self.rate:
            raise ValueError("min_interval must be in [0, 1 / rate)")
        if self.rate_sd < 0:
            raise ValueError("rate_sd must be >= 0")
        if self.rate_timescale <= 0:
            raise ValueError("rate_timescale must be positive")
        if not 0 < self.max_rate_fraction < 1:
            raise ValueError("max_rate_fraction must be in (0, 1)")

    def rate_trace(self, start: float, stop: float, rng: np.random.Generator
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """Target rate ``r`` on a grid covering ``[start, stop]``.

        Returns the grid edges (seconds) and the rate in each cell (Hz);
        the rate is constant within a cell.
        """
        dt = min(1.0, self.rate_timescale / 10.0)
        n = max(1, int(np.ceil((stop - start) / dt)))
        edges = start + dt * np.arange(n + 1)
        if self.rate_sd > 0:
            a = np.exp(-dt / self.rate_timescale)
            eps = rng.standard_normal(n)
            x = np.empty(n)
            x[0] = self.rate_sd * eps[0]
            b = self.rate_sd * np.sqrt(1.0 - a * a)
            for i in range(1, n):
                x[i] = a * x[i - 1] + b * eps[i]
            r = self.rate * np.exp(x - 0.5 * self.rate_sd ** 2)
        else:
            r = np.full(n, float(self.rate))
        if self.min_interval > 0:
            r = np.minimum(r, self.max_rate_fraction / self.min_interval)
        return edges, r

    def sample(self, start: float, stop: float, rng: np.random.Generator
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Response times in ``[start, stop)`` with the rate trace used.

        Returns ``(times, edges, rate)``; see :meth:`rate_trace`.
        """
        edges, r = self.rate_trace(start, stop, rng)
        widths = np.diff(edges)
        cum_r = np.concatenate(([0.0], np.cumsum(r * widths)))
        lam = 1.0 / (1.0 / r - self.min_interval)
        cum_lam = np.concatenate(([0.0], np.cumsum(lam * widths)))
        n_block = int(max(16, 1.5 * (stop - start) * self.rate + 10))
        waits = rng.exponential(1.0, size=n_block)
        k = 0
        out = []
        u = waits[k]
        k += 1
        if u < cum_r[-1]:
            t = float(np.interp(u, cum_r, edges))
            while t < stop:
                out.append(t)
                t0 = t + self.min_interval
                if t0 >= stop:
                    break
                if k == waits.size:
                    waits = rng.exponential(1.0, size=n_block)
                    k = 0
                u = float(np.interp(t0, edges, cum_lam)) + waits[k]
                k += 1
                if u >= cum_lam[-1]:
                    break
                t = float(np.interp(u, cum_lam, edges))
        return np.asarray(out, dtype=float), edges, r

    def times(self, start: float, stop: float, rng: np.random.Generator) -> np.ndarray:
        """Response times in ``[start, stop)``."""
        return self.sample(start, stop, rng)[0]


@dataclass
class Outcome:
    """Outcome delivered by a schedule (e.g. a food pellet).

    Attributes:
        delay: (min, max) delay from the earning response to delivery,
            uniform, in seconds.
        duration: Duration recorded for each outcome in seconds.
        event_id: Label of the outcome events.
    """

    delay: Tuple[float, float] = (0.5, 1.5)
    duration: float = 0.5
    event_id: str = "reward"


@dataclass
class RandomRatio:
    """Random-ratio schedule: each response is rewarded with p = 1 / ratio."""

    ratio: float = 10.0

    def earning_responses(self, responses: np.ndarray, rng: np.random.Generator,
                          start: float = 0.0) -> np.ndarray:
        if self.ratio < 1:
            raise ValueError("ratio must be >= 1")
        return responses[rng.random(responses.shape) < 1.0 / self.ratio]


@dataclass
class RandomInterval:
    """Random-interval schedule with exponentially distributed intervals.

    A reward is armed ``Exp(interval)`` seconds after the session start or
    after the previous earning response, and is earned by the first
    response after it is armed.
    """

    interval: float = 30.0

    def earning_responses(self, responses: np.ndarray, rng: np.random.Generator,
                          start: float = 0.0) -> np.ndarray:
        if self.interval <= 0:
            raise ValueError("interval must be positive")
        earned = []
        armed_at = start + rng.exponential(self.interval)
        i = int(np.searchsorted(responses, armed_at, side="left"))
        while i < responses.size:
            r = responses[i]
            earned.append(r)
            armed_at = r + rng.exponential(self.interval)
            i = int(np.searchsorted(responses, armed_at, side="left"))
        return np.asarray(earned, dtype=float)


Schedule = Union[RandomRatio, RandomInterval]


def simulate_events(
    schedule: Schedule,
    duration: float,
    rng: Optional[np.random.Generator] = None,
    responses: Optional[ResponseProcess] = None,
    outcome: Optional[Outcome] = None,
    start: float = 0.0,
    return_rate: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """Simulate one session of responses and outcomes.

    Args:
        schedule: ``RandomRatio`` or ``RandomInterval``.
        duration: Session length in seconds; events lie in
            ``[start, start + duration)``.
        rng: Random generator (``np.random.default_rng()`` if None).
        responses: Response process (defaults of ``ResponseProcess``
            if None).
        outcome: Outcome delivered by the schedule (defaults of
            ``Outcome`` if None).
        start: Session start time in seconds.
        return_rate: Also return the response-rate trace.

    Returns:
        Events table with columns ``onset``, ``duration``, ``event_id``
        and the columns added by ``annotate_runs``, sorted by onset, with
        a plain RangeIndex. Outcomes whose delivery falls after the end
        of the session are dropped. With ``return_rate``, the pair
        ``(events, rate)``: ``rate`` has the columns ``time`` (start of
        each cell, s) and ``rate`` (target response rate, Hz).
    """
    rng = np.random.default_rng() if rng is None else rng
    responses = ResponseProcess() if responses is None else responses
    outcome = Outcome() if outcome is None else outcome
    stop = start + duration
    press, rate_edges, rate = responses.sample(start, stop, rng)
    earning = schedule.earning_responses(press, rng, start=start)
    delivery = earning + rng.uniform(*outcome.delay, size=earning.shape)
    delivery = delivery[delivery < stop]
    df = pd.DataFrame(
        {
            "onset": np.concatenate((press, delivery)),
            "duration": np.concatenate(
                (np.full(press.shape, responses.duration), np.full(delivery.shape, outcome.duration))
            ),
            "event_id": np.concatenate(
                (np.repeat(responses.event_id, press.size), np.repeat(outcome.event_id, delivery.size))
            ),
        }
    )
    df = df.sort_values("onset", kind="stable").reset_index(drop=True)
    df = annotate_runs(df, responses.event_id, outcome.event_id, start=start)
    if return_rate:
        return df, pd.DataFrame({"time": rate_edges[:-1], "rate": rate})
    return df


def preceding_interval(events: pd.DataFrame, event_id: str) -> pd.Series:
    """Interval from the previous event of the same type (NaN for the first)."""
    sel = events["event_id"] == event_id
    out = pd.Series(np.nan, index=events.index)
    out[sel] = events.loc[sel, "onset"].diff()
    return out


def annotate_runs(events: pd.DataFrame, response_id: str = "press", outcome_id: str = "reward",
                  start: Optional[float] = None) -> pd.DataFrame:
    """Count responses between outcomes as the agent experienced them.

    A run is the time from one outcome to the next (from ``start``, or
    the first event, for the first run). The agent cannot know when a
    response has already earned an outcome, so every response up to and
    including the time of an outcome counts towards it, including those
    made during the delivery delay. Works on any events table with
    ``onset`` and ``event_id``, simulated or recorded.

    Adds the columns:

    - ``n_responses`` (outcome rows): responses since the previous outcome.
    - ``elapsed`` (outcome rows): time since the previous outcome, or since
      ``start`` for the first one (NaN if ``start`` is None).
    - ``response_number`` (response rows): position of the response in its
      run (1 for the first response after an outcome).

    Other rows get NaN. Returns a copy.
    """
    df = events.copy()
    order = np.argsort(df["onset"].to_numpy(dtype=float), kind="stable")
    onset = df["onset"].to_numpy(dtype=float)
    is_resp = (df["event_id"] == response_id).to_numpy()
    is_out = (df["event_id"] == outcome_id).to_numpy()
    resp_t = np.sort(onset[is_resp])
    out_idx = order[is_out[order]]
    out_t = onset[out_idx]
    cum = np.searchsorted(resp_t, out_t, side="right")
    n_resp = np.diff(np.concatenate(([0], cum)))
    prev = np.concatenate(([np.nan if start is None else start], out_t[:-1]))
    df["n_responses"] = np.nan
    df["elapsed"] = np.nan
    df["response_number"] = np.nan
    col = df.columns.get_loc
    df.iloc[out_idx, col("n_responses")] = n_resp.astype(float)
    df.iloc[out_idx, col("elapsed")] = out_t - prev
    resp_idx = order[is_resp[order]]
    # Responses at or before an outcome belong to it, so the run of a
    # response starts after the last outcome strictly before it.
    n_before = np.searchsorted(out_t, onset[resp_idx], side="left")
    run_start = np.concatenate(([0], cum))[n_before]
    df.iloc[resp_idx, col("response_number")] = (np.arange(resp_idx.size) - run_start + 1).astype(float)
    return df
