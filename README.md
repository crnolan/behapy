<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/crnolan/behapy/dev/docs/logo/png/behapy-logo-dark-h256.png">
    <img alt="behapy" src="https://raw.githubusercontent.com/crnolan/behapy/dev/docs/logo/png/behapy-logo-h256.png" height="80">
  </picture>
</h1>

Fibre photometry preprocessing and analysis for behavioural neuroscience:
raw recordings in a BIDS-like project folder, rejected intervals and
settings set in a dashboard or the desktop app, normalisation to dF/F,
and event-related transients (ERTs) and response templates of behavioural events.

Version 0.9.1.
[CHANGELOG.md](https://github.com/crnolan/behapy/blob/dev/CHANGELOG.md)
lists what changed since earlier versions, and how a script written for
them is rewritten.

## Installation

behapy needs Python 3.14 or later. It is on PyPI:

```bash
pip install "behapy[desktop]"     # with the desktop app
pip install "behapy[dashboard]"   # with the dashboard and the viewer
```

From the folder of the repository:

```bash
pip install -e .                             # the package and the behapy command
pip install -e ".[desktop]"                  # with the desktop app
pip install -e ".[dashboard]"                # with the dashboard and the viewer
pip install -e ".[desktop,dashboard,test]"   # all, and pytest, to run the tests
```

The extra `desktop` installs `PySide6-Essentials` (Qt) and `pyqtgraph`,
and the extra `dashboard` installs `panel`, `holoviews`, `bokeh` and
`param`; without them `behapy desktop`, `behapy dashboard` and
`behapy view` name the command that installs them. Or with conda, from
conda-forge:

```bash
conda env create -f environment.yaml
conda activate behapy
pip install -e . --no-deps
```

`behapy --version` prints the version.

## The pipeline

```
behapy import <root> [--profile NAME]
behapy dashboard <root>
behapy preprocess <root> [<derivative>] [--overwrite]
behapy view <root> [<derivative>]
```

or all of it, the import too, in one window:

```
behapy desktop <root>
```

1. **`behapy import <root>`** imports the instrument data (TDT blocks,
   MedPC files) that an import profile of the project describes into raw
   recordings, one file per channel, and the events of each run, under
   `<root>/rawdata`; see *Importing* below.
   `behapy tdt2bids <session_fn> <experiment_fn> <root> [--overwrite]`
   does it from a session map, as before. `behapy medpc2csv <source_pattern>
   <output_path> <config_fn>` converts MedPC files into two CSV files,
   the information of each file and the events of all of them.
2. **`behapy dashboard <root>`** opens the preprocessing dashboard in a
   browser. For each recording it shows the raw channels and what
   preprocessing would make of them. In it you set:
   - the **rejected intervals** of the recording. The first time a
     recording is opened, the dashboard saves what
     `behapy.fp.find_disconnects` finds (the samples at which a channel
     or the whole fibre lost its light). With *Reject* chosen above the
     trace, a box selection adds an interval and a double tap removes
     the interval under it. With *Instrument step* or *Keep step*, a box
     selection adds an interval marked with that kind of step, and a
     double tap marks the interval under it, or takes that mark off (see
     [Steps at rejected intervals](#steps-at-rejected-intervals)). The
     buttons reset the intervals, find the disconnects again, or reject
     the recording before its first event and after its last.
   - the **settings of the project**, `etc/preprocess.json`: the
     downsampling factor, the seconds rejected at the start of every
     recording, the method for each type of reference channel, and the
     settings of `detrend` and of the joint fit.
   - the **settings of the recording**: the seconds rejected at its
     start and its reference window (with *Reference window* chosen, a
     box selection sets it). They apply to that recording only.

   Every change is written at once. *Update normalised data* draws the
   recording normalised as `preprocess` would store it; for a joint fit
   it also draws the reference segment that the fit used, the detected
   transitions, the kept and instrument steps, and the instrument steps
   that took more than 5% out of dF/F. A line under the mode
   buttons says what a box selection does in that mode, and a legend
   above the trace and one above the plots of the fit name each mark.
3. **`behapy preprocess <root> [<derivative>]`** normalises every
   recording that has a rejections file and stores it under
   `derivatives/<derivative>/`. Without a name it takes
   `default_derivative` of the config. It does not overwrite a stored
   recording unless `--overwrite` is given, goes on after a recording
   that fails, and ends with one line that counts what it did; the exit
   status is 1 when a recording failed. A recording without a rejections
   file is not processed: open it in the dashboard first.
4. **`behapy view <root> [<derivative>]`** shows the stored recordings
   of a derivative with the panels of the dashboard.
5. **Analysis** is a script that loads the derivative with `Dataset`
   and fits response templates with `behapy.templates`; see the worked
   example below. The desktop app runs the same calls, saves their
   tables in the project and writes the script that makes them.

Each subcommand has `--help`. An error is printed as `ERROR: <message>`
and gives exit status 1.

## Importing

An import profile, `etc/import/<name>.json`, says where the instrument
data of a project are and what they become. The Import tab of the
desktop app makes and edits it; `behapy import <root> [--profile NAME]`
runs it. An example (the names are made up):

```
{
  "format": "tdt",
  "source_root": "//instrument-share/synapse",
  "include": ["Rig1-*/*"],
  "streams": [
    {"store": "A405", "box": "A", "type": "isosbestic", "channel": "iso",
     "label": "DLS"},
    {"store": "A465", "box": "A", "type": "signal", "channel": "GCaMP",
     "reference": "iso", "label": "DLS"}
  ],
  "events": [
    {"store": "PrtA", "box": "A", "events": "events", "decode": "bits",
     "names": {"0": "lp", "1": "mag"}},
    {"store": "Cam1", "events": "sync", "decode": "bounded",
     "names": {"1": "frame"}}
  ],
  "names": {
    "subject": {"A": "{Subject.1}", "B": "{Subject.2}"},
    "session": "{path.-1}",
    "task": "{path.-1.1}",
    "run": "01"
  },
  "short_ids": true,
  "dots": true,
  "edits": [{"source": "Rig1-0624/Mag-02", "box": "B", "subject": "S07"}]
}
```

- **Sources** are found under `source_root` (a path relative to the
  project, or `sourcedata/` when it is empty) and selected by the
  `include` patterns: for `"tdt"` every block (a folder with a `.tsq`
  file), for `"medpc"` every file whose name holds `Subject`.
- **Stores** become raw channels (`streams`: type, channel, reference,
  label; `store_channel` picks a channel of a store of several) and
  events files (`events`: the name of the file, `"events"` or another
  such as `"sync"`, and how its values are decoded: `"bits"` of a port
  word, with `invert`; `"bounded"` values with offsets; `"medpc"`
  arrays). A store has the **box** of the subject it belongs to; a store
  without one belongs to every box of its block.
- **Names**: each of subject, session, task and run is a template:
  text, with the values the scan found in braces. A source has its
  `path` under `source_root` and its folders `path.1`, `path.2`, …
  (`path.-1` is the last), the fields of its header (in a Synapse
  block `Subject`, `Experiment`, `User`, `block`, `tank`; in a MedPC
  file `Subject`, `Experiment`, `Group`, `Box`, …) and its `start`.
  Each value has numbered parts, split at `_`, `-`, `.` and spaces:
  `{Subject.2}` of `046139_40` is `40`, and `{path.-1.1}` of
  `Rig1-0624/Mag-02` is `Mag`. A time takes a format, as
  `{start:%Y%m%d}`. A name can have a template per box, and
  `short_ids` completes short subject IDs from the first box
  (`046139` and `40` give `046139` and `046140`). `dots` turns `_` and
  `-` into `.`, since a name cannot hold `_`. `behapy.importers` has
  `source_fields` and `render` to try a template on a source.
- **Edits** change the names of a source (or of one box of it), for
  names that the files and paths do not hold, the label, channel, type
  or reference of one of its stores, or skip it; they are kept by the
  path of the source, so a new scan keeps them.

The import scans the headers of the sources, makes the **plan** (one
row per channel of a recording and per events file of a run), checks
it (names, types, a signal in every recording, references, two rows
writing one file, sampling rates, a channel chosen for a store of
several), and gives each row a status: *new*, *imported* (its file
records this source, unchanged), *source changed*, *exists* (a file
without a record, or from another source), *skipped* or *problem*. It
writes the new rows; `--reimport-changed` adds those whose source
changed, `--overwrite` every one. `--dry-run` writes nothing and
`--plan FILE` writes the plan as a CSV file. Each channel and events
file records its source (`Dataset.raw_sources`, `events_source`), and
the rows of each import are saved beside the profile as
`etc/import/<name>-<time>.csv`, in the form of a session map. A stored
result of `preprocess` made from raw data imported again is reported
stale (`"raw"`).

MedPC events are on the clock of their box. `"align": {"to": "events",
"by": {"ledon": "led"}}` on their store pairs the `ledon` events of the
file with the `led` events of the run's events file (imported first),
fits a line through the pairs (an offset and a drift), and fails the
run when the counts differ or the line misses a pair by more than 0.05
s; `{"offset": 1.5}` moves every event by a fixed time. The fit is
recorded with the events file.

## The desktop app

```
behapy desktop <root>
```

`behapy desktop` opens the desktop app, a window with three tabs on one
project (the root can be left out and the project opened, or made, from
the window). It needs the extra `desktop`. The dashboard and the viewer
stay as they are; the app does what they do on the same files, and adds
the import and event extraction.

- **Import** makes and runs an import profile (see Importing) in four
  steps. *Source*: the format and the folder of the sources, and a
  scan of their headers. *Stores*: a table of the stores it found,
  whose cells are edited in place: the role of each (a channel of a
  recording, with its box, channel, label and reference, or an events
  file) chosen in a list, the rest typed and taken when the cell is
  left. *Names*:
  a table of what the scan found in each source, one column per value;
  a click on a value shows its parts, and a click on a part puts it in
  the template of the name being edited. Below it, the names each
  source (and box) gets, which a click types in by hand, for
  names that the files and paths do not hold. *Plan and import*: the
  status of each row, its problems, and the channels of the selected
  recording as they were recorded. A double click changes a name,
  label, channel, type, reference or events file of the selected rows
  (an edit, marked `*`), and a right click leaves rows or sources
  out. The profile is
  written at every change, with undo and redo. *From session map…*
  makes it from the session map and `experiment.json` of `tdt2bids`:
  each store gets the box of its subject in the map, the names of the
  blocks of the map are kept as edits, and only those blocks are
  imported (a project with two maps of different experiments has a
  profile for each). *Import*
  writes the new rows, or with its options the changed ones or every
  one (the files it replaces are listed first, with their rejected
  intervals and the derivatives that store them), and *Open in
  Preprocessing* goes on to the recordings. *New project…* makes the
  folders of a new project.
- **Preprocessing** is the dashboard in a window: the table of the
  recordings with what each has for preprocessing, the raw trace of the
  open recording, two modes (Shift and a drag rejects, or sets the
  reference window; a double click removes an interval), with a click
  to select a rejected interval and keys to mark its step (I for
  instrument, K for keep, D for the kind of the config) or remove it
  (Delete), all with undo and redo, the config of the
  project and the settings of the recording (the seconds rejected at its
  start among them, drawn on the trace), a preview of what
  `preprocess` would store (a recording that the chosen derivative
  stores opens with the stored result in the preview; once the marks or
  the settings change, the preview is greyed out until it is made
  again), and preprocessing of the selected recordings, or of all, into
  a derivative. A drag without Shift pans
  and the wheel zooms the time axis. The trace is drawn from a min/max
  pyramid, so recordings of millions of samples pan and zoom smoothly.
- **Event extraction** runs on a derivative: the signal and `dff` or `z`; the event types of the events files and the values of the recording levels (subject, session and so on), each checked to keep it or unchecked to leave it out (a value goes with its recordings, their events and their data; the types of the events files are opt-in, each unchecked until checked, unless a saved analysis is opened); the events recipe, steps that rename event types by a recording level, find events by the events around them (`find_events`), combine types into a new one (`combine_events`) or keep some types, with the events per recording and type after them; the event-related transients (ERTs, `extract_erts`), cut around the events of the types checked in their form, shown as the mean per type with the standard error or deviation, over the events or over the means of recordings or of subjects (or another recording level), or the same for one type in each group of a recording level, such as each session (`mean_erts`); as a heat map of the traces of one type; or as the mean per recording; and the templates with the scales of the events (`two_level_fit`): on top, the templates of the checked types (the template of all recordings, or the mean and standard error of those of the recordings or groups), and beside it a panel per level of the fit for the selected type, down to the recordings, where a click on a curve shows what it pools in the panels to its right; then the events placed and skipped, and the scales with their distribution. Under them, the trace of one recording is drawn with its events, as a raster above it or as spans on it, and with the fit of the templates, each scaled by its event's fit or not. The data, the events and the saved analyses are panes one above the other on the left; on the right, the tab of the ERTs and the tab of the templates each have the form of their run beside the view. A result is greyed out, with a note of what changed, once the data, the events or its run form are not those it ran with.
- **The windows of the event types**: one set of windows for the ERTs and the templates. The form of the ERTs lists the event types after the steps, with their numbers of events, in a table: a box to check the types to cut, and the start and the end of the window of each type (and, for the ERTs with a baseline method, of its baseline). The types are opt-in: each comes unchecked (in a new project, in another derivative, and a type that a step adds), and while none is checked the run button says "Check the event types to cut". Above the table is the window of all types: a type takes it until a value of its own is typed, which is shown bold (the values a type takes from all types are grey italic), and ↺ gives it that of all types again. The recipe gets the types checked (`event_types`, None while every type is checked), one `(start, end)` while no checked type has its own window, and a window per checked type otherwise; a recipe opened again checks exactly its types. "As text…" gives the windows as text to copy or paste, `-1, 2` or `REWmag: -1, 2; pel: -0.5, 1.5` (the types not named are unchecked). The form of the templates shows the same windows with its own check boxes, the types fitted (each comes checked), and the basis of each type: free values for a short window and `break_basis` for a long one by default, or one chosen in the row, with its number of functions and its breaks; "Set them on the ERTs…" shows the windows on the ERTs. There, "Windows on the means, per type" and "Windows on the heat maps, per type" draw a panel per type checked in the form of the ERTs (with none, a hint says to check them; the other views show a hint until the ERTs run) on the axis of its window and a margin, with a curve per session (the mean over the subjects) or a row per recording sorted by session, where the window of each type is dragged (its ends snap to the samples of the data) and a double click gives it the window of all types again; a strip under each panel of where the other events fall around the events of the type, with ticks where the basis of its template puts its functions; notes of the windows that often hold an event of another type; and the windows as spans on the trace of the recording. The traces are cut with a margin each side to be seen past their windows, and saved and exported cut to the windows, as the recipe's script gives them.

The plots follow the light or dark mode of the system, and change when
it does.

Previews, batches and runs take place in worker processes, with progress
and cancel, so the window never waits for a fit. The tab of the ERTs and
the tab of the templates each keep their own result, with a bar on top
that says what it is and whether it is saved. "Save to the project…"
there (Ctrl+S) saves it as an analysis of the project, in a dialog that
lists what goes in its folder; "Export…" writes it into a folder as
parquet or CSV with `recipe.json` and `script.py`, a script that makes
the same tables with behapy alone, to the last bit.

An analysis is a folder of its own beside the derivative it read,
BIDS style:

```
<root>/derivatives/<analysis>/
  dataset_description.json             names the derivative it read
  analysis.json                        the recipe, and for each recording
                                       its config and a SHA-256 of its files
  <table>.parquet                      erts, or templates, intercepts,
                                       n_events, n_unmatched, scales and,
                                       shrunk, group_templates_<k>
  script.py                            makes the tables again
```

The app lists the analyses of a project and marks one stale when a
recording it read has changed since, or was added or taken out, naming
the recordings. `script.py` finds the project from its own path, so it
still runs after the project is moved.

## A project folder

```
<root>/
  etc/preprocess.json                  the preprocess config
  etc/columns.json                     the columns of the recordings
  etc/import/<name>.json               an import profile, and the plans
  etc/import/<name>-<time>.csv         of its imports
  rawdata/sub-<s>/ses-<s>/
    fp/<stem>_channel-<c>.npy          a raw channel, with its .json
    <run>_events.csv                   the events of a run
  derivatives/preprocess/sub-<s>/ses-<s>/
    <stem>_rejected-intervals.csv      the rejected intervals of a recording,
                                       with the kind of step of each
    <stem>_preprocess.json             the settings of a recording
  derivatives/<derivative>/
    dataset_description.json           what preprocess made, from rawdata
    sub-<s>/ses-<s>/fp/
      <stem>.parquet, <stem>.json      a recording as preprocess stored it,
                                       with the config and the rejected
                                       intervals it used
  derivatives/<analysis>/              an analysis of a derivative
```

A recording is named by its subject, session, task, run and label (the
recording site): its stem is `sub-<s>_ses-<s>_task-<t>_run-<r>_label-<l>`.
A raw recording can also be one parquet file, `fp/<stem>.parquet` with
its `.json`. `derivatives/preprocess/` holds the hand-made inputs to
preprocessing, not a derivative: `preprocess` is a reserved name, and no
derivative can have it. A rejections file has the columns `start_time`,
`end_time` (seconds) and `step` (`instrument`, `keep` or empty; see
[Steps at rejected intervals](#steps-at-rejected-intervals)); a file of
an earlier version, without `step`, has no marks. A rejections file
without intervals means that nothing is rejected; a recording without a
file has not been looked at.

## The methods

`behapy.fp.normalise` normalises each signal channel with the method
that the config gives the type of its reference channel (`isosbestic`,
`control`, `ratiometric`, or `raw` for a signal without one). Each
method returns dF/F and a fit record (`Preprocessed.fits[signal]`) that
holds the method, `zero_level` (the rule that sets the zero of dF/F),
the baselines, every setting and the diagnostics of the fit.

- **`joint`** (the default for every type of control). The sensor and the control each get a double-exponential bleaching baseline, and the level of the sensor relative to the control may step: at a detected tonic change of the sensor, and across a rejected interval (see [Steps at rejected intervals](#steps-at-rejected-intervals)). The control, divided by its baseline, divides the sensor, with a coefficient fitted per frequency range (`control_ranges`), so that artefacts shared by both channels are removed. **The zero** (`zero_level` `"reference"`) is the level of the reference segment: the `reference_window`, or the first segment with at least 120 s of kept data; dF/F averages about 0 over it. **Slow changes** of the sensor stay in dF/F, apart from the steps, which the fit takes out. The fit runs from `n_starts` starts (32) and keeps the best. An instrument step is a known change of the instrument: both baselines step there, so dF/F does not, whichever channel it moved. A detected step that the fit cannot place apart from one (its strongest 30 s change next to the one across the instrument step) goes into the baselines with it, so a real tonic change within about 30 to 45 s of an instrument step is taken out of dF/F too. A detected step further away is cut back to its strongest change where the 120 s window stretched it towards the instrument step, and stays in dF/F; in synthetic tests one 60 s or more before, or 75 s or more after, an instrument step was always kept, and between those and 30 s it depends on where the 30 s bins fall.
- **`sequential`**. Each channel gets a double-exponential baseline
  through all its valid samples, and a robust regression of the sensor
  on the control (both divided by their baselines) gives
  `dff = Fa / Pa - (const + slope * Fb / Pb)`. **The zero**
  (`"regression"`) is the regression line, so dF/F averages close to 0
  over the recording. **Slow changes** that the double exponential does
  not follow stay in dF/F, and a step is not modelled.
- **`debleach`**. One channel: `dff = F / P - 1` with its
  double-exponential baseline `P`. **The zero** (`"mean"`) is the mean
  of the recording. No control is used.
- **`detrend`** (the default for a signal without a control). One
  channel, high-pass filtered and divided by its low-pass filtered
  level (by its mean, with `scale` false). **The zero** (`"highpass"`)
  is the local mean on the time scale of the high-pass filter (0.05 Hz
  by default), so slow changes are removed with the bleaching. No
  control is used.

Rejected samples are NaN in the output of every method.

### Steps at rejected intervals

Most intervals are rejected for noise from the fibre moving or from
handling, and the level across one often steps because the light path
changed. The joint fit therefore takes a step across a rejected interval
as a change of the instrument by default (`joint.gap_step_kind`
`"instrument"`): both baselines step there, so dF/F does not. With
`"keep"`, what earlier versions did, the step of the sensor relative to
the control stays in dF/F as a tonic change, and only a step shared by
both channels is divided out.

A rejected interval of at least `gap_step_s` (10 s) gets a step of that
kind; the fit bridges a shorter one with no step. One interval can have
a kind of its own in the column `step` of the rejections file,
`instrument` or `keep` (empty: the kind of the config); the dashboard
marks it in the modes *Instrument step* and *Keep step*, and the desktop
app with the keys I, K and D on a selected interval. An interval marked `instrument` gets an instrument step whatever
its length, so a known change of the instrument, such as a change of LED
power, is a short rejected interval around it, marked `instrument`. A
mark applies to the gap it touches (within 1 s). Rejected intervals with
less than 20 s of data between them are one gap, with one step. An
unmarked interval in it that would have a step of its own (at least
`gap_step_s`) counts as the kind of the config, and `instrument` wins:
the gap is `instrument` if any of its intervals is, by its mark or, with
the default `gap_step_kind`, unmarked. The step goes inside the rejected
interval that gave the kind (the longest such; with no mark, the longest
interval), never in the data between them: a `keep` interval next to an
`instrument` one, or (by default) next to an unmarked one of at least
`gap_step_s`, leaves the step in the other one. A step needs 20 s of
data on each side, and a marked interval that cannot have one is named
in a warning.

**Designs that reject the handling around an injection should mark
those intervals `keep`**, or set `gap_step_kind` to `"keep"` for the
project. As instrument steps, they would take a tonic response that
starts while the animal is handled out of dF/F. An instrument step that
takes more than 5% of the level out of dF/F
(`behapy.fp.steps.LARGE_STEP`) is named in a warning, listed in
`large_steps` of the fit record and drawn on the plots of the fit:
check each one.

## The config and the settings of a recording

`etc/preprocess.json` holds a `behapy.config.PreprocessConfig` in its
dict form; a key that is absent has its default. A project without the
file gets the default config, which is logged once, and the *Project
config* tab of the desktop app says so and can write the file. A project
made with `Dataset.create` (*New project…* in the app) gets the file,
with the defaults, so that it keeps them when the defaults of behapy
change. For example:

```json
{
  "default_derivative": "dff",
  "downsample_factor": 64,
  "reject_start_s": 0,
  "normalisation": {"raw": "detrend", "isosbestic": "joint",
                    "control": "joint", "ratiometric": "joint"},
  "detrend": {"hp_numtaps": 1001, "hp_cutoff": 0.05,
              "lp_numtaps": 1001, "lp_cutoff": 1.0, "scale": true},
  "joint": {"reference_window": null, "gap_step_s": 10.0,
            "gap_step_kind": "instrument"}
}
```

`reject_start_s` rejects the first seconds of every recording, from its
first sample, as if they were a rejected interval. It is for a signal
that falls faster at light-on than the double-exponential baseline can
follow, which otherwise leaves a dip at the start of dF/F; the
rejections file is not changed. 0, the default, rejects nothing.

The `joint` section has the settings of `JointSettings` (in
`behapy.config`): `inverted_sensor`, `control_ranges`,
`control_min_samples`, `control_max_coefficient`, `reference_window`,
`gap_step_s`, `gap_step_kind`, `min_step`, `n_starts` and `seed`; the
`detrend` section those of `DetrendSettings`. A key that the config does
not have, or a method name that is not a method, raises: `behapy
convert` rewrites a config of an earlier version. Times are in seconds
on the clock of the recording.

The settings of one recording, `<stem>_preprocess.json`, are a partial config of the same form (any key but `default_derivative`), for example `{"joint": {"reference_window": [300, 900], "gap_step_kind": "keep"}}` or `{"reject_start_s": 10}`. They replace the values of the project for that recording; the other keys keep the values of the project. The dashboard writes the seconds rejected at the start and the reference window. `Dataset.load_overrides` and `Dataset.save_overrides` read and write the file, `Dataset.update_overrides` changes some of its keys and keeps the others, and `Dataset.effective_config` gives the config that a recording gets, that of the project with its settings in it.

## The API

- **`behapy.dataset`**: `Dataset(root)` is a project folder. It lists
  recordings (`recordings`, `preprocessed`, `derivatives`), loads them
  (`load_raw`, `load_events`, `load_rejections`, `load_overrides`,
  `load_preprocessed`, `derivative`), stores them (`save_rejections`,
  `save_overrides`, `update_overrides`, `save_config`), gives their
  paths, and preprocesses (`preprocess` returns a `PreprocessStatus`;
  `normalise` returns what `preprocess` would store, without storing it,
  and takes intervals and settings that are not saved yet). It saves an
  analysis of a derivative (`save_analysis`), lists and loads them
  (`analyses`, `load_analysis`), and says which recordings changed since
  one was saved (`analysis_is_stale`) and whether a stored recording is
  what `preprocess` would store now (`preprocessed_is_stale`).
  `RecordingId(subject, session, task, run, label)` names a recording.
- **`behapy.containers`**: `Raw` is a raw recording (`data`, `fs`,
  `types`, `references`). `Preprocessed` is a normalised one:
  `pre[signal]` has the stored quantities of a signal (`dff`, `raw`,
  `baseline`, `control_raw`, `control_baseline`, `control_ratio`,
  `highpass`, `lowpass`, as its method has them), `pre.z(signal)` the
  z-score, `pre.fits` the fit records and `pre.config` the config.
  `Derivative` is a loaded derivative: `der.dff(signal)` and
  `der.z(signal)` are Series over all its recordings, `der.recordings`
  has one row per recording and signal with its method and sampling
  rate, and `der.fs(signal)` and `der.events` are the sampling rate and
  the events. A derivative that an earlier version wrote raises
  `OldFormatError`. `Analysis` is a saved analysis: its tables, recipe,
  script, the derivative and recordings it read, and when it was saved.
- **`behapy.fp`**: `normalise(raw, config)`; `downsample`,
  `find_disconnects`, `intervals_to_mask` and `reject`, which take a
  `Raw` or a frame of channels; `METHODS`, the registry of the methods
  (each a `Method`, whose function returns a `MethodResult`); and the
  array functions `joint_fit_arrays`, `sequential_fit_arrays`,
  `debleach_arrays` and `detrend_arrays`, which work on numpy arrays
  without a config.
- **`behapy.config`**: `PreprocessConfig`, with `from_dict`, `to_dict`
  and `with_overrides`; `JointSettings` and `DetrendSettings`;
  `CONFIG_FIELDS`, a `ConfigField` for each key (its section, kind,
  default, label, help and, for a method, the names it takes), for
  forms that are generated from the config.
- **`behapy.events`**: an events frame is indexed by the recording, `onset` and `event_id`. `find_events` names events by what precedes or follows them, and `combine_events` makes a new event type of the events of several (a `rew` at each `pel` and `suc`); `keep_events` keeps the events of some types that meet a condition, and can name them and the others, such as `keep_events(events, "CS", "1 <= trial <= 4", name="CS_early", others="CS_late")` (the condition reads the columns of the events file, `onset`, `duration`, `number` and `count` of each event among its type, the names of its recording, `after("pel")` and `before("pel")`, the seconds to the next or since the last `pel`, and `during("CS")`, and nothing in it runs as Python code); `event_ends` adds an event at the end of each long one (`CS_off`); `leave_out_events` leaves out events picked one by one by recording, type and onset, and says so when a pick no longer matches an event; `leave_out_stretches` leaves out stretches of time, of events or of data (its samples become NaN, as rejected ones are); `fixed_window_erts`, `per_event_erts` and `extract_erts` cut event-related transients (ERTs), with one window `(start, end)` for every event type or one per type in a dict keyed by `event_id`, such as `{"lever": (-2.0, 5.0), "pellet": (-1.0, 10.0)}`; and `mean_erts` averages them within units (subjects, say) and then across the units, in groups of a recording level (each session, say), with their standard deviation and standard error.
- **`behapy.templates`**: `build_templates(data, events, window, fs=, pooling=)` fits a response template per event type by regression and returns a `TemplateFit`; `window` is one `(start, end)` or a dict with one per event type, as in `extract_erts`, and the template of each type spans its own window; `pooling` is `"recording"`, `"all"`,
  `Group(levels)` or `Shrink(...)` (partial pooling, with a penalty
  chosen by cross-validation, which also returns the templates of the
  groups it shrinks towards, and takes `groups` that are never pooled
  with each other, such as brain regions; the search for the penalties fits the model
  up to a few hundred times, and its time grows with about the fourth
  power of the number of event types, so leave out the types that you do
  not model). `fit_event_scales` fits one scale per
  event on the template of its type, zero or above unless
  `non_negative=False`, and `two_level_fit` does both and returns a
  `TwoLevelFit`.
- **`behapy.workbench`**: what the desktop app does, without a window, on the names above only. `ProjectSession(root)` has the table of the recordings and what each has for preprocessing, and opens a recording as a `RecordingEditor`: its rejected intervals and their marks, and its reference window, edited as the dashboard edits them and saved at once, with undo, and a preview of what `preprocess` would store. `JobPool` runs long calls in worker processes, with progress, logs and cancel. `EventsRecipe`, `ErtRecipe` and `TemplateRecipe` hold the arguments of an analysis (`ErtRecipe.event_types` names the types whose events the ERTs are cut around, None for every type; `TemplateRecipe.basis` takes a basis per event type, such as `{"CS": ("break", 32, {"breaks": (0.0, 120.0)})}`, with the breaks in seconds, and `default_basis` gives the basis that the guidance of `break_basis` gives a window): `run(derivative)` makes the calls, and `to_script(derivative, output)` writes a script that makes the same calls with behapy alone and gives the same tables to the last bit. `save_analysis(derivative, result, name)` saves the tables as an analysis with the recipe (`recipe_to_dict`, read back with `recipe_from_dict`) and its script. `behapy.workbench.summaries` makes what the app draws of the ERTs and templates, as frames, `template_fit` the fit of the templates on the trace of a recording, and `relative_onsets` and `window_overlaps` where the events fall around each other and how often the window of a type holds an event of another. `ImportSession(root)` is the Import tab without a window: an import profile edited with undo, the scan, the plan with its status, and the import, as calls for a `JobPool`.
- **`behapy.columns`**: `Column(name, by, values)` gives the recordings a value that some of their levels decide, such as the region of a label; `add_columns` adds columns to data or events as recording levels, so that `Group` and `Shrink` can name them. A project keeps its columns in `etc/columns.json` (`Dataset.load_columns`, `Dataset.save_columns`).
- **`behapy.importers`**: the import of instrument data (see Importing). `Profile` is an import profile, `scan_sources` reads the headers of the sources, `plan_project` makes and checks the plan with the status of each row, `run_import` writes it and `record_import` saves its record; `import_project(dataset, profile)` does all of it. An importer of another format subclasses `Importer` (`find`, `scan`, `read`) and is registered with `register`.
- **`behapy.simulate`**: simulated recordings with a known truth, for
  testing a pipeline or an analysis. `simulate_events` draws the events
  of a schedule (`RandomRatio`, `RandomInterval`) with a variable
  response rate. `simulate_recording(spec, events, seed)` returns a
  `Simulation`: `sim.raw`, a `Raw` of a signal channel and its control
  in raw units, and `sim.truth`, the true dF/F, the baseline, shared
  artefact and noise of each channel, and the light. A `RecordingSpec`
  is made by the presets of `behapy.simulate.presets` (a bright or a dim
  control, low light, steps of the control power, a control that carries
  inverted or following sensor signal), each drawing the spectra, levels
  and bleaching of a `Profile`. `default_profile()` is a generic
  profile; `build_profile(derivative, floor=...)` measures one on your
  own preprocessed recordings (joint fit), and `Profile.save` and
  `Profile.load` keep it as JSON. `write_recording(sim, root, rec)`
  writes a simulation into a project folder that `Dataset` reads, with
  its truth under `derivatives/simulation-truth/` (`load_truth`).

## Worked example

`examples/analyse.py` does the following on a derivative of a lever
press task, and also draws the templates with seaborn, which behapy does
not install. The tests run these statements on a stored derivative.

```python
import logging
from pathlib import Path
import pandas as pd
from behapy.dataset import Dataset
from behapy.events import find_events
from behapy.templates import build_templates, fit_event_scales

logging.basicConfig(format="%(levelname)s:%(message)s", level=logging.INFO)

BIDSROOT = Path("..")
CHANNEL = "dLight"
# the derivative, the dF/F of one signal in every recording as one
# Series, and its sampling rate
pre = Dataset(BIDSROOT).derivative("detrend")
signals = pre.dff(CHANNEL)
FS = pre.fs(CHANNEL)

# name the lever presses by the side of the recording site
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

# magazine entries after a reward or not, and presses that follow
# another press or a magazine entry within 2 s or not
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

plot_meta = {
    "Magazine": ["REWmag", "NOREWmag"],
    "Reward": ["pel", "suc"],
    "First press": ["first_ipsilp", "first_contralp"],
    "Other press": ["chain_ipsilp", "chain_contralp"],
}
event_ids_of_interest = sum(plot_meta.values(), [])
event_id = events.index.get_level_values("event_id")
events_of_interest = events.loc[event_id.isin(event_ids_of_interest)]

# one template per event type and recording, from 1 s before to 2 s
# after the event
fit = build_templates(
    signals, events_of_interest, (-1, 2), fs=FS, pooling="recording", min_events=10
)

templates_long = fit.templates.reset_index()
templates_long["event_type"] = templates_long["event_id"].map(
    {v: k for k, l in plot_meta.items() for v in l}
)

# one scale per event on the template of its type
scales = fit_event_scales(signals, events_of_interest, fit, fs=FS)
scales.loc[scales.status == "ok"].groupby("event_id").scale.describe()
```

## Moving from earlier versions

```
behapy convert <root> [--apply] [--scripts PATH ...] [--report FILE]
```

Without `--apply` it reports what it would change in the config and in
the settings files of the recordings, and which names that changed the
scripts of the project use (`<root>/scripts`, or the paths given), with
their new form. With `--apply` it rewrites those files and keeps each
old one as `<name>.before-convert`; it never edits a script. Derivatives
of earlier versions are not read: preprocess again under a new name.
A config of 0.0.3 (keys `method` and `detrend_cutoff`) is reported but
not converted: set `normalisation` and `detrend` by hand. Fixed steps
(`joint.fixed_steps` of the config or of the settings of a recording,
or the old `<stem>_joint-settings.json`) become rejected intervals marked
`instrument`: a time inside a rejected interval marks that interval, and
any other time gets a new one from 1 s before to 1 s after it. For a
recording without a rejections file the report names the intervals to
reject and mark when it is reviewed.
`python -m behapy.convert` is the same command.

## Known limits

- **Rejection.** `find_disconnects` finds loss of light only: a partial
  loss, in which every channel stays above a quarter of its level, is
  not found, and nor are movement, coupling steps or reconnection
  transients. A channel that stays between 5% of its 90th percentile
  and 25% of its level is rejected whole for up to about 30 s; for
  longer than about 35 s its local level follows it, so it is rejected
  for at most about 5 s at an edge and can be left whole. Check the
  intervals in the dashboard.
- **The joint fit.** Step detection marks about one transition per simulated recording that has no shift, and gradual drifts are untested. A real tonic change within about 30 to 45 s of an instrument step is taken out of dF/F with it (see `joint` above). A transition at the edge of a recording is not modelled as a step, and pruning treats a tonic change below `min_step` as no step. From 32 starts the fit still depends on the seed in some recorded recordings (in 10 of 70, dF/F differed by more than 0.001 between 20 seeds, in most of them only in the first 120 s); a recording that matters can be fitted again with another `seed`.
- **A control that carries inverted sensor signal** (a 405 nm channel
  away from the isosbestic point, or the second wavelength of a
  ratiometric sensor). With the control `1 + r s` and `r < 0`, below
  0.02 Hz the output is scaled by `1 - r`, and above it by `1 - c_k r`
  with the coefficient `c_k` of each range; a negative coefficient is
  set to 0, and the shared artefact in that range is then not
  corrected. The zero level and the transition detection are not
  affected. The warning for negative coupling is raised reliably from
  about `r = -0.2` and misses small inversions.
- **`detrend`.** Rejected samples are interpolated for the filters, and
  each filter runs forwards and backwards, so the valid samples within
  about one filter length of a rejected stretch (1000 samples with the
  default 1001 taps, 63 s at 15.9 Hz) are computed in part from
  interpolated samples. `build_templates` leaves out NaN samples only;
  every method gives NaN at rejected samples, so those do not enter.
- **Templates.** With the intercept (the default) every valid sample of
  a recording enters the fit, not only those inside an event window: a
  response whose event is not in `events`, or whose type is left out
  with `event_types`, is unexplained signal in the fit of the whole
  recording. Shrunk templates were tested on simulations and checked on
  recorded data; the penalties of rare event types (fewer than about 300
  events, or present at a minority of sites) are not stable, and event
  types with a small response are attenuated relative to pooling over
  all recordings.
- **Simulation profiles.** `build_profile` cannot tell the noise floor
  of the instrument from the shared artefact without being told the
  floor: with `floor=0` (the default) the floor is counted as artefact,
  which reproduces the measured recordings but biases the artefact up
  and the gain of the sensor channel down where the floor dominates
  (above about 1 Hz in the default profile). Give the floor in the units of
  the raw channels when it is known (`with_floor` applies it to a built
  profile). Build profiles from recordings with a bright control: in a
  dim control the artefact and the gain cannot be measured even with
  the floor known. The bands below about 0.02 Hz are measured low,
  because the baseline fit takes up part of the slowest variation.
- **`find_events`** has the defects listed under "Known defects that
  stay" in [CHANGELOG.md](https://github.com/crnolan/behapy/blob/dev/CHANGELOG.md).

## Contributors

behapy is maintained by [Chris Nolan](https://github.com/crnolan).

This project would not exist without the energetic contributions from folks in the BrainHack community. Thanks in particular to:

* [Thomas Burton](https://github.com/thomasjburton)
* [Karly Turner](https://github.com/karlyturner)
* [Phil JRDB](https://github.com/philjrdb)
* [Dylan Black](https://github.com/dylanablack)
* [Ilya Kuzovkin](https://github.com/kuz)
* [Daniel Naoumenko](https://github.com/dnao)
* [Almudena Ramirez](https://github.com/almudena607)
* [Joanne Gladding](https://github.com/jmgladding)
* [Lydia Barnes](https://github.com/lydiabarnes01)
* J Bertran-Gonzalez
* [Priscila Levi](https://github.com/levipriscila)
* [Gabriella Chan](https://github.com/ga-cha)
