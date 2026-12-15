# %% [markdown]

# # Example event analysis
#
# This script demonstrates a simple analysis of events from a preprocessed
# dataset: one response template per event type and recording, fitted by
# regression, and one scale per event on the template of its type.

# %%
import logging
from pathlib import Path
import pandas as pd
from behapy.dataset import Dataset
from behapy.events import find_events
from behapy.templates import build_templates, fit_event_scales
import seaborn as sns

sns.set_theme()

logging.basicConfig(format="%(levelname)s:%(message)s", level=logging.INFO)

# %%
BIDSROOT = Path("..")
# Name of the signal channel whose dF/F is analysed
CHANNEL = "dLight"
# The derivative: pre.recordings has one row per recording and signal,
# with the method that normalised it and its sampling rate, and
# pre.events the events of the recordings.
pre = Dataset(BIDSROOT).derivative("detrend")
# dF/F of the signal in every recording, as one Series indexed by the
# recording (subject, session, task, run, label) and time. Rejected
# samples are NaN, and the regression leaves them out. The call raises
# if the recordings were normalised with different methods.
signals = pre.dff(CHANNEL)
# The sampling rate of the signal in Hz; it raises if the recordings
# differ in it.
FS = pre.fs(CHANNEL)

# %%
# The events are indexed by the recording (subject, session, task, run,
# label), the onset and the event type, event_id. Name the lever presses
# by the side of the recording site: a press of the right lever is
# ipsilateral to a site on the right (RDMS).
SIDES = {
    "RDMS": {"rlp": "ipsilp", "llp": "contralp"},
    "LDMS": {"rlp": "contralp", "llp": "ipsilp"},
}
by_side = []
for label, of_label in pre.events.groupby(level="label"):
    if label not in SIDES:
        raise ValueError(f"Unknown label {label}")
    by_side.append(of_label.rename(index=SIDES[label], level="event_id"))
events = pd.concat(by_side).sort_index()
events

# %%
# Find events by what follows them: a magazine entry that follows a
# reward (REWmag) or not (NOREWmag), and a lever press that follows
# another press or a magazine entry within 2 s (chain) or not (first).
events = find_events(
    events,
    reference="mag",
    source=["pel", "suc"],
    direction="forward",
    concatenate_as="REWmag",
    add_inverse_as="NOREWmag",
)
events = find_events(
    events,
    reference="ipsilp",
    source=["ipsilp", "mag"],
    direction="forward",
    allow_exact_matches=False,
    tolerance=pd.to_timedelta("2s"),
    concatenate_as="chain_ipsilp",
    add_inverse_as="first_ipsilp",
)
events = find_events(
    events,
    reference="contralp",
    source=["contralp", "mag"],
    direction="forward",
    allow_exact_matches=False,
    tolerance=pd.to_timedelta("2s"),
    concatenate_as="chain_contralp",
    add_inverse_as="first_contralp",
)

# %%
plot_meta = {
    "Magazine": ["REWmag", "NOREWmag"],
    "Reward": ["pel", "suc"],
    "First press": ["first_ipsilp", "first_contralp"],
    "Other press": ["chain_ipsilp", "chain_contralp"],
}
event_ids_of_interest = sum(plot_meta.values(), [])
event_id = events.index.get_level_values("event_id")
events_of_interest = events.loc[event_id.isin(event_ids_of_interest)]


# %%
# One template per event type and recording, from 1 s before to 2 s
# after the event. The data of a recording are modelled as the sum of
# the templates of its events, each placed at the onset of its event,
# plus a constant. pooling=Group(("subject",)) would fit one template
# per subject, pooling="all" one for all recordings, and
# pooling=Shrink() one per recording, shrunk towards the template of its
# recording site and of all recordings (Group and Shrink are in
# behapy.templates).
fit = build_templates(
    signals, events_of_interest, (-1, 2), fs=FS, pooling="recording", min_events=10
)

# %%
# fit.templates is a Series named "template", indexed by the recording
# levels, the event type and the offset from the event in seconds.
# fit.intercepts has the constant of each recording, and fit.n_events
# the number of events of each type that each recording contributed.
templates_long = fit.templates.reset_index()
templates_long["event_type"] = templates_long["event_id"].map(
    {v: k for k, l in plot_meta.items() for v in l}
)
sns.relplot(
    data=templates_long,
    x="offset",
    y="template",
    hue="event_id",
    row="event_type",
    col="task",
    kind="line",
    hue_order=sum(plot_meta.values(), []),
    aspect=2,
)

# %%
# One scale per event on the template of its type: 1 is a response of
# the size of the template. The table has one row per event, indexed as
# the events are; status says why an event has no scale ("no_template",
# "unmatched", "no_valid_samples").
scales = fit_event_scales(signals, events_of_interest, fit, fs=FS)
scales.loc[scales.status == "ok"].groupby("event_id").scale.describe()

# %%
