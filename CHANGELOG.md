# Changelog

## 0.9.1

Two fixes to 0.9.0, and one message less. Config files, rejections
files and stored results of 0.9.0 are read as they are.

- TDT blocks were not imported: every row of `behapy import`, of
  `behapy tdt2bids` and of the Import tab of the desktop app failed with
  "the block has no store ...", and the Import tab showed no channels.
  `tdt` gives the stores of a block as `StructType`, a `dict` that keeps
  its entries as attributes, so `in` found none of them.
- Rejected intervals with less than 20 s of data between them are one
  gap, with one step. Its step went at the midpoint of the merged gap,
  which can lie in the data between the intervals, so that data took the
  baseline of the other side. It now goes inside the rejected interval
  that gave the gap its kind (the longest such; with no mark, the
  longest interval). An unmarked interval that would have a step of its
  own (at least `gap_step_s`) counts as the kind of the config, and
  `instrument` still wins: with the default `gap_step_kind`, an interval
  marked `keep` next to such an unmarked one gives an instrument step,
  in the unmarked one, where 0.9.0 gave the whole gap a kept step.
  `marked` of a step in the fit record says whether a mark, not the
  config, gave its kind. Recordings with such gaps change when they are
  preprocessed again. Their stored results are not marked stale, so
  preprocess them with `--overwrite` or under a new derivative name.
- A project without `etc/preprocess.json` logged "No preprocess config
  found ..." each time the config of a recording was worked out, once
  for each recording at every refresh; it is logged once now.
  `Dataset.create` (*New project…* in the Import tab) writes the file
  with the default config, so that a new project keeps its settings when
  the defaults of behapy change; a project is never written to by
  reading it. `Dataset.has_config` says whether a project has the file.
  The *Project config* tab says when a project has no file, and *Write
  the defaults* writes it.

## 0.9.0

The first release since 0.0.3. It is a rewrite of the preprocessing and
analysis interfaces: most scripts written for earlier code need changes.
`behapy convert <root>` reports what a project and its scripts need, and
`behapy convert <root> --apply` rewrites the config files. The section
[Moving to 0.9.0](#moving-to-090-from-earlier-versions)
lists every public name that changed, with its new form. A config of
0.0.3 holds `method` and `detrend_cutoff`, which the converter reports
and does not convert: set `normalisation` and `detrend` by hand.

Derivatives that an earlier version wrote are not read by this one:
preprocess again under a new derivative name.

### The command and the installation

- One command, `behapy`, with eight subcommands: `desktop`, `dashboard`,
  `view`, `preprocess`, `import`, `tdt2bids`, `medpc2csv` and `convert`.
  The console scripts `ppd`, `ppv`, `preprocess`, `tdt2bids` and
  `medpc2csv` are gone.
- `behapy preprocess <root> [<derivative>] [--overwrite]` and
  `behapy view <root> [<derivative>]` take the default derivative of the
  project when none is named. `preprocess` goes on after a recording that
  fails, ends with one line that counts the recordings written, already
  stored, without a rejections file and failed, and exits with status 1
  when one failed. Every subcommand prints an error as `ERROR: <message>`
  and exits with status 1.
- `behapy medpc2csv` works again: it failed for every file.
- Python 3.14 or later. `torch` is no longer needed or installed. The
  dependencies are `numpy`, `scipy`, `pandas`, `statsmodels`,
  `intervaltree`, `pyarrow`, `tqdm` and `tdt`; `seaborn`, `matplotlib`,
  `datashader`, `bottleneck`, `jupyter_bokeh`, `mathjax` and `rpy2` are
  gone. The dashboard and the viewer need the extra:
  `pip install "behapy[dashboard]"` (`panel`, `holoviews`, `bokeh`,
  `param`). The desktop app needs the extra
  `pip install "behapy[desktop]"` (`PySide6-Essentials`, `pyqtgraph`).
  `behapy desktop`, `behapy dashboard` and `behapy view` without theirs
  exit with a message that names the extra.
- `behapy.__version__` exists.
- The events files that `tdt2bids` and `medpc2csv` write have LF line
  ends on Windows.

### The project folder and `Dataset`

- `behapy.dataset.Dataset` is the one way to load, store and list the
  recordings of a project; `behapy.pathutils` and `behapy.utils` are
  gone. `fp.load_raw`, `fp.preprocess`, `fp.load_preprocessed_fibre`,
  `fp.load_rejections`, `fp.save_rejections`, `events.load_events` and
  `utils.load_preprocessed_experiment` are methods of `Dataset` and take
  a `RecordingId`.
- `Dataset.preprocess` returns a `PreprocessStatus`, where it returned
  True or False; only `WRITTEN` is true in a condition. Its messages are
  logged by `behapy.dataset`.
- Loaders raise `FileNotFoundError`, where `load_preprocessed_fibre`
  returned None and `load_preprocessed_experiment` a tuple of None.
  `load_events` without any raw recording raises `FileNotFoundError` too.
- A derivative can be loaded without its name when the project names a
  default (`default_derivative` in `etc/preprocess.json`).
- Listings, `load_events` without a recording and `derivative` return
  their recordings in sorted order, and the listings read only file
  names of the exact form.
- `derivatives/preprocess/` holds the hand-made inputs to preprocessing
  (the rejected intervals and the settings of each recording) and is a
  reserved name: no derivative can be called `preprocess`. The dashboard
  keeps the rejections file of a raw recording stored as one parquet
  file there too; a file under `rawdata/derivatives/preprocess/` is no
  longer read.
- **A recording without a rejections file is not preprocessed**, also
  with `overwrite`, which then leaves a stored result as it is.
  `load_rejections` returns None for it, and `fp.reject` and
  `fp.intervals_to_mask` raise for None. A rejections file without
  intervals means that nothing is rejected: `Dataset.save_rejections`
  with an empty `IntervalTree` writes one, and a file without content
  loads as a tree without intervals. The dashboard writes the file the
  first time it opens a recording. `save_rejections` writes the
  intervals sorted, so that the same intervals give the same file.
- `behapy.config.preprocess_config_path` gives the path of the config.
- `Dataset.normalise(rec)` returns what `preprocess` would store for a
  recording, equal to the last bit, and stores nothing; it takes rejected
  intervals and settings of the recording that are not saved yet, and
  `preprocess` stores what it returns. `Dataset.effective_config(rec)` is
  the config that a recording gets: that of the project with the
  settings of the recording in it. The dashboard previews with both.
- `preprocess` writes `dataset_description.json` of a derivative that
  has none (BIDS: a derivative dataset whose source is `rawdata`), and
  keeps one that is there.
- The JSON file of a stored recording holds the rejected intervals that
  `preprocess` used (`rejections`) beside its config, and
  `Dataset.preprocessed_is_stale(rec, name)` says what changed since:
  `"config"` when the config the recording gets now is another, and
  `"rejections"` when its rejected intervals are other ones. For a file
  without the intervals, a rejections file written after it counts as a
  change.
- `Dataset.save_analysis(name, tables, source=..., recipe=...,
  script=...)` saves an analysis of a derivative as
  `derivatives/<name>/`: a BIDS derivative of its own, whose description
  names the derivative it analysed, with each table as
  `<table>.parquet`, the script that makes them as `script.py`, and
  `analysis.json`, which holds the recipe and, for each recording of the
  source, the config it was preprocessed with and a SHA-256 of its files
  and its events file. `load_analysis(name)` returns an `Analysis`
  (`tables=False` reads all but the tables; `Analysis.saved` is when
  its `analysis.json` was written),
  `analyses()` lists them, and `analysis_is_stale(name)` gives the
  recordings whose data changed since, or that were added or taken out.
  `derivatives()` does not list an analysis, and `preprocess` refuses
  its name.
- `Dataset.derivative_state(name)` gives the state on disk of what
  `derivative(name)` and the rejections of its recordings are read
  from, by a stat of each file (its size and time of change), without
  reading them: every file under `derivatives/<name>/`, the events file
  and the rejections file of each of its recordings, and the config.
  Two equal states say that a read at both times gives the same.

### The config

- The config is a `behapy.config.PreprocessConfig`. `etc/preprocess.json`
  keeps its layout, without the removed options. **A file with a key
  that the config does not have, or with a method name that is not a
  method, no longer loads**: `behapy convert <root> --apply` rewrites it
  and keeps the old file as `preprocess.json.before-convert`. Until then
  `preprocess`, the dashboard and a call that takes the default
  derivative from the config raise for that project; calls that name
  their derivative work. The error names the converter only when the
  converter would change the file.
- These keys now raise: `downsample.factor` (it is `downsample_factor`);
  the sections `exp_fit` and `smooth`; `debleach.fit_points`,
  `debleach.dynamic_fit`, `debleach.window_length`, `debleach.step`;
  `sequential.fit_signal_limit`, `sequential.inverted_sensor`,
  `sequential.dynamic_fit`, `sequential.window_length`,
  `sequential.step`; `joint.window_length`, `joint.step`, `joint.method`,
  `joint.maxiter`, `joint.weights`, `joint.autoweight`,
  `joint.fit_noise_scale`; `detrend.numtaps` and `detrend.cutoff` (they
  are `detrend.hp_numtaps` and `detrend.hp_cutoff`; the low-pass filter
  is `detrend.lp_numtaps` and `detrend.lp_cutoff`). The converter drops
  or renames each, with a note.
- The method names are `joint`, `sequential`, `debleach` and `detrend`;
  `normalisation.raw` takes `debleach` or `detrend`. Any other name
  raises, `fit` and `ratio` among them; the converter cannot choose for
  them, and its report names the value to set by hand.
- After the conversion, earlier versions of behapy no longer find the
  removed options in the file and use their own defaults for them.
- **The settings of a recording** are in
  `derivatives/preprocess/.../<stem>_preprocess.json`, a partial config
  that can set any key but `default_derivative`, the method among them;
  they replace those of the project for that recording. An unknown key
  in the file raises. `Dataset.load_overrides` and
  `Dataset.save_overrides` read and write the file, and
  `Dataset.update_overrides(rec, changes, remove=)` changes some of its
  keys and keeps the others: a key that is removed takes the value of
  the project again, and the file goes when nothing is left.
- `behapy.config.CONFIG_FIELDS` describes every key of the config but
  `default_derivative` (a `ConfigField`: section, key, kind, default,
  label, help, and the method names a key takes), so that forms can be
  generated from it; the dashboard builds its widgets from it.
- `detrend` reads its settings from the `detrend` section
  (`hp_numtaps`, `hp_cutoff`, `lp_numtaps`, `lp_cutoff`, `scale`); before,
  changed settings had no effect. Its filters are kept per sampling rate.
- A new key, `reject_start_s` (default 0), rejects the first seconds of
  every recording, from its first sample, with its rejected intervals:
  for a signal that falls faster at light-on than the bleaching baseline
  can follow. A recording can set its own value in its settings file.
  The rejections file is not changed. A config with the key does not
  load in 0.9.0rc1 or earlier.
- `joint.fixed_steps`, of 0.9.0rc1 and rc2, is gone and raises, in the
  config and in the settings of a recording: a known change of the
  instrument is a rejected interval marked `instrument` (see
  Normalisation). `behapy convert <root> --apply` turns each fixed step
  into one: a time inside a rejected interval marks that interval, and
  any other time gets a new interval from 1 s before to 1 s after it.
  It writes the rejections files before the config and the settings
  files, so a conversion stopped half way can be run again. A new key,
  `joint.gap_step_kind` (`"instrument"`, the default, or `"keep"`), is
  the kind of the step across a rejected interval that is not marked.
  A config with it does not load in 0.9.0rc2 or earlier.

### Normalisation

- `fp.joint_fit`, `fp.sequential_fit`, `fp.debleach`, `fp.detrend` and
  `fp.smooth` are gone. A recording is normalised with `fp.normalise`
  and a `PreprocessConfig`, or with the array functions
  (`joint_fit_arrays`, `sequential_fit_arrays`, `debleach_arrays`,
  `detrend_arrays`). `behapy.types` is gone, and `behapy.fp.detrend` is a
  module.
- The joint fit is step-aware: it has an edge rule, prunes steps smaller
  than `min_step`, gives a step across rejected intervals, takes a
  reference window, fits the control coefficient per frequency range,
  and runs from `n_starts` starts (32 by default). The rolling-window
  fits are gone.
- **A step across a rejected interval is an instrument step by
  default** (`joint.gap_step_kind` `"instrument"`): both baselines step
  there, so dF/F does not. Most intervals are rejected for noise from
  the fibre moving or from handling, which also moves the light path.
  In 0.9.0rc2 and earlier the step of the sensor relative to the control
  stayed in dF/F, as `"keep"` does now. A rejected interval of at least
  `gap_step_s` gets a step of the kind of the config. One interval can
  have a kind of its own in the column `step` of the rejections file:
  marked `instrument` it gets an instrument step whatever its length
  (`fixed_steps` are gone: a known change of the instrument is a short
  rejected interval marked `instrument`, and one that holds no rejected
  sample is a step at its midpoint), and marked `keep` its step stays in
  dF/F. A mark applies to the gap it touches, within 1 s; where gaps
  merge (less than 20 s of data between them), `instrument` wins, and a
  marked interval that cannot have a step is named in a warning.
  `fp.normalise` and `joint_fit_arrays` take the marks as
  `interval_steps`, and `Dataset` passes those of the rejections file.
  The steps in the fit record say whether a mark gave their kind
  (`marked`).
- An instrument step that takes more than 5% of the level out of dF/F
  (`behapy.fp.steps.LARGE_STEP`) is named in a warning and listed in
  `large_steps` of the fit record (and of `JointFit`); the dashboard and
  the desktop app draw it. If the level really changed there, as after
  an injection, the interval should be marked `keep`.
- The steps across rejected intervals (instrument and kept steps) are not detected and do not count toward the six detected steps the fit keeps at most. An instrument step wins over what the levels fit merges with it (within about 30 s): other instrument steps, gap steps and detected transitions go into both baselines with it, so no part of a known instrument change is left in dF/F, whichever channel it moved. A detected transition there is most often the instrument step itself, seen in the 30 s bin that straddles it; a real tonic change that close to an instrument step (about 30 to 45 s) is taken out with it. Before the levels fit, a detected transition that would merge with an instrument step is cut back towards its strongest 30 s change, as far as a 10 s bin then separates the two (`apart_from_instruments`): the 120 s window can stretch a transition a minute or more beyond its step, and without the cut a tonic change up to about 2 min from an instrument step was removed. `steps` in the fit record gives a transition's step relative to the control steps of the gap steps it holds. Steps that no bin separates share one control step. A recording with fewer than two changes between adjacent 30 s bins once its rejected intervals are taken out raises.
- `debleach` and `sequential` fit a double exponential through all
  valid samples; `fit_points` is gone.
- `detrend` gives NaN at rejected samples (`dff`, `highpass`, `lowpass`),
  and `z` changes with it; template fits on such channels change,
  because the interpolated stretches no longer enter. Called without a
  config, `scale` is True, as in the default config.
- A signal without a reference whose method needs a control raises; it
  was normalised with `detrend`, with a warning. Constant and too short
  channels raise with a message that says so.
- The fit record `fits[signal]` (was `attrs["fit_params"]`) is nested:
  `method` and `zero_level` (the rule that sets the zero of dF/F); the
  baseline parameters under `baselines` by role; every setting under
  `settings`; `steps`, `reference`, `control_ranges`, `optimiser`,
  `const` and `slope` under `diagnostics`; the name and the type of the
  control.
- A derivative can hold recordings that were normalised with different
  methods; `Derivative.dff` raises for them.
- The negative-coupling warning of `fit_control_ranges` describes an
  inverted control instead of advising a channel type.

### Containers

- `Dataset.load_raw` returns a `Raw`: the frame is `raw.data`, and
  `raw.fs`, `raw.types` and `raw.references` are what `attrs` held. Its
  channels are sorted by name, and channels of different lengths are cut
  to the shortest with a warning.
- `fp.normalise` takes a `Raw` and returns a `Preprocessed`;
  `include_raw` is gone. `fp.downsample` and `fp.reject` return what
  they are given, a `Raw` or a frame. `fp.find_disconnects` and
  `fp.downsample` take `fs` for a frame. `intervals_to_mask` and
  `reject` also take an index in seconds.
- `Dataset.load_preprocessed` returns a `Preprocessed`, and
  `Dataset.derivative` a `Derivative`: `der.dff(signal)` and
  `der.z(signal)` in place of a selection from `dff`, `der.recordings`
  with one row per recording and signal, `der.fs(signal)`, `der.events`.
  `der.without(subject="s3", task=["a", "b"])` is the derivative without
  the recordings that have one of those values, and without their
  events; `der.without(("s4", "6", "cs", "1", "DMS"))` leaves out one
  recording by the values of its names. The events of many recordings
  are read faster (from 9 s to about 1 s for 200 recordings).
- The stored columns are `(signal, quantity)`, where they were
  `(signal, channel, quantity)`. The dF/F of every method is `dff`: the
  joint fit and `debleach` stored it as `g_est`. `raw_fit` of the signal
  is `baseline`, `raw_fit` of the control is `control_baseline`, the raw
  control is `control_raw`, `noise` of the joint fit is `control_ratio`,
  and `fhp` and `flp` are `highpass` and `lowpass`. The sequential fit
  stores `dff`, `baseline` and `control_baseline`, where it stored
  `g_est` of both channels, `df_diff`, `dff_fit` and `control_fit`.
  `raw_error_fit` is not stored, and neither is `z`:
  `Preprocessed.z(signal)` and `Derivative.z(signal)` give it.
- A derivative that was written before this version is not read: loading
  it raises `OldFormatError` and names the code that reads it, and
  `preprocess` refuses its name.
- Nothing is in `attrs` any more: `fs`, the types, the references and
  the fit records are fields.

### Rejected intervals

- `fp.find_disconnects` finds loss of light, where it looked
  for shifts of a running mean: one-channel and short losses of light
  are rejected; the ends follow the light, with 2 s of padding; a
  recording without usable light is rejected whole; start ramps are
  rejected; darkness of any channel counts, also of a channel that no
  fit uses. Its thresholds are constants of `behapy.fp.rejection`, and
  its only arguments are `pad` and `fs`; `find_discontinuities` is gone.
  Rejections files that exist are not touched: the rule runs for a
  recording without a file, or when the button of the dashboard is
  pressed.
- `fp.downsample` extends each channel before filtering, so
  the dashboard no longer shows a dip at the start and an overshoot at
  the end of each recording. The output of `preprocess` changes in the
  first and last 10 downsampled samples (0.6 s at 15.9 Hz) where they
  are not rejected; fits that use those samples can change slightly
  everywhere. For a recording whose channels differ in length, the
  shorter channel has NaN in its first 10 downsampled samples as well as
  at its end.
- `fp.reject` takes `start_s`, the seconds from the first sample to
  reject with the intervals (`reject_start_s` of the config), and
  `fp.rejection.start_interval` gives that interval.
- The rejections file has a third column, `step`: `instrument`, `keep`
  or empty, the kind of the step of the joint fit across that interval
  (the `data` of its `Interval`). A file without it loads with no
  marks. `fp.rejection.add_rejection` and `mark_rejection` are the
  edits of the dashboard and the desktop app, `merge_kinds` the kind of
  two merged intervals, and `interval_steps` the marks as `fp.normalise`
  takes them.

### Events and templates

- An events frame has `event_id` in its index. `events.event_id` and
  `events["event_id"]` no longer work;
  `events.index.get_level_values("event_id")`,
  `events.query("event_id == ...")` and
  `events.xs(name, level="event_id")` do. `events.reset_index("event_id")`
  gives the old form. `find_events`, `per_event_erts`, `extract_erts`,
  `build_templates` and `fit_event_scales` raise for a frame with an
  `event_id` column.
- `Dataset.load_events` and `find_events` return events sorted by the
  recording, the onset and `event_id`.
- `find_events` decides each reference event by the nearest of the
  source and `reject` events that lead to it. Earlier versions,
  0.9.0rc1 and 0.9.0rc2 included, kept only the first of several events
  of one type that led to the same reference event. With
  `direction="forward"` (the default), a `reject` event between a source
  event and the reference event was then missed when an earlier event of
  its type led to the reference event too, and a source event that
  followed a `reject` event was missed when an earlier source event did;
  and the latency, and with it the bin of `bins`, was measured from the
  first source event, not the nearest. Results with `reject` or `bins`
  change; without them the same events are found. On simulated
  sessions, the first `mag` within 5 s after each `pel` unless `lp`
  comes between found 1,211 entries where 855 is right.
- `find_events` matches the events of all recordings in one pass, 15
  to 25 times faster with many recordings. A column of the events that
  is empty for some types, such as a trial number that only some types
  have, no longer loses the matches of their events: `find_events`
  found nothing for a reference type without the column.
- `keep_events(events, types, where, name=, others=)` keeps the events
  of some types that meet a condition, such as `"1 <= trial <= 4"` or
  `'after("pel") <= 3'`, under their type or a new one, and names the
  others or leaves them out. The condition reads the columns of the
  events, `onset`, `duration`, `number` and `count` (of each event among
  those of its type in its recording), the names of its recording,
  `after(...)` and `before(...)` (the seconds to the next, or since the
  last, event of other types) and `during(...)` (whether it falls within
  an event of another type); nothing in it runs as Python code.
  `check_condition`, `condition_names`, `event_values` and
  `condition_table` say what a condition reads, and for which events.
- `event_ends(events, types, name)` adds an event at the end of each
  event of some types, such as `CS_off` at the end of each `CS`.
- `leave_out_events(events, picks)` leaves out events picked one by
  one, by recording, type and onset, and raises when a pick no longer
  matches an event (or warns, or ignores it).
  `leave_out_stretches(frame, stretches, keep=)` leaves out stretches of
  time of one recording or of all: the events in them, or the samples of
  data, which become NaN as rejected samples do; with `keep`, what lies
  outside a range of time too.
- `extract_erts` runs with a window per event type. It
  raises for a recording that fails, where it logged a warning and
  returned the other recordings. A recording without events
  gives no rows, and a result without rows has its columns and index
  levels. The index of `per_event_erts` is that of `fixed_window_erts`.
  `fixed_window_erts`, `per_event_erts` and `extract_erts` need `fs=`;
  `fixed_window_erts` skips events without a data sample. `extract_erts`
  takes a Series, such as `Derivative.dff(signal)`, as a frame of one
  column, as `build_templates` does.
- `combine_events(events, types, name, keep=True)` makes a new event
  type of the events of several: each event of any of `types` again as
  an event of type `name` (with `keep=False`, in place of them).
- `mean_erts(erts, unit="subject", by=())` averages the traces of each
  unit (each subject, or each value of other recording levels; `None`
  for each event) and then the means of the units, in each group of the
  levels of `by`, with the standard deviation and standard error across
  the units and their number at each offset.
- `extract_erts`, `build_templates`, `fit_event_scales` and
  `two_level_fit` take `progress=`, a function called as
  `progress(done, total, recording)` after each recording, for a window
  that shows the progress; `extract_erts` shows its `tqdm` bar only
  without it. With `Shrink(penalty="cv")` the penalty search that follows
  the recordings calls it after each of its fits, with the string
  `"penalty search"` in place of the recording and a total that counts
  every round (`pooling.choose_lambdas` takes `progress=`): its time
  grows with about the fourth power of the number of event types.
- `build_templates` and `fit_templates` of `behapy.events` are
  `build_templates` and `fit_event_scales` of `behapy.templates`, whose
  solver functions are under `behapy.templates.solvers` and
  `behapy.templates.pooling`.
- `build_templates` takes `fs` and `pooling` by name and returns a
  `TemplateFit`; the Series is `fit.templates`, named `template` with
  the level `event_id`, where it was named `beta` with the level `event`.
  `pooling` is `"all"`, for what `levels=None` did; a `Group`, for a
  grouping by `levels`; `"recording"`; or a `Shrink` (partial pooling:
  one template per recording, shrunk towards its recording site and all
  recordings, or towards its group, with the penalty chosen by
  cross-validation). `Group` and
  `Shrink` without `levels` group by the recording site, subject and
  label. `event_scales` is `weights`, and `intercepts` and `data_fit`
  are gone.
- `build_templates` and `two_level_fit` take a window per event type, as `extract_erts` does: `window` is one `(start, end)` for every type, or a dict `{event_id: (start, end)}`. The template of each type spans its own window, an event's regressors cover only the offsets of the window of its type, and level 2 places each template over its own window; the statistics hold only those offsets, so a short window costs no more than before. With `event_types` None, a type of the events without a window is left out with a warning; a type in `event_types` needs one. A dict whose windows are all the same gives the fit of that one window to the last bit. `TemplateFit.window` is then the dict, for the types fitted, and `TemplateFit.windows` gives the window of each fitted type whichever form was given. With a window per type, `basis` is a dict with a basis per type: an array with a row per offset of the window of the type, or None for one free value per offset (a type missing from the dict has None as well, and a dict without an array is the fit without a basis); a dict serves with one window too. `extract_erts` and `per_event_erts` take one `baseline_window` with a window per type, and a `baseline_window` per type with one window. The workbench's `TemplateRecipe` takes a window per type and evaluates its basis on the window of each, and a basis per type (see the workbench, below).
- `break_basis(offsets, n_basis, breaks=(0.0,))` of `behapy.templates` gives B-splines whose knots are dense just after each break and spread out with the time since it, for a long event whose response is sharp at its onset or offset and slow in between, such as a cue of a minute or two; `bspline_basis` spaces its knots evenly and suits a response that is smooth over the whole window. The breaks are in samples from the onset: `(0.0, duration * fs)` for an event of a fixed duration. Each break is a knot of multiplicity 3 by default, so that the slope of the template can jump there. On simulated two-minute events at 15.9 Hz with a burst that peaks 0.3 s after the onset, 32 functions with breaks at the onset and the offset recovered the burst, where `bspline_basis` with 32 functions kept 0.14 of it. A window of a few tens of samples needs no basis (None in the dict).
- With `Shrink`, `TemplateFit.group_templates` holds the templates
  towards which those of the recordings are shrunk: those of the nodes
  of each pooling level, from the recording upwards, and then those of
  the groups, or the template of all recordings without groups.
- `Shrink` takes `groups`, the recording levels whose values each get a template of their own with nothing pooled from one to another, such as two brain regions whose responses have no reason to be alike, or each subject, fibre and task: `Shrink("subject", groups="region")` shrinks each recording towards its subject in its region and that towards the region, and `Shrink((), groups=("subject", "label", "task"))` shrinks the sessions of each subject, fibre and task towards their template alone. Its `levels` are the pooling levels between the recording and its group, each taken within the groups (`"subject"` under `groups="region"` is the subject within the region); the default, the recording site, is left out when within the groups it is the groups. The edge above the groups has the penalty 0 and is not searched by `penalty="cv"`, so `penalty` still has one value per pooling level and one more, and the last entry of `group_templates` holds the templates of the groups in place of the template of all recordings. `groups=()`, the default, is the tree up to all recordings as before, to the last bit. Without groups the template of all recordings is a pull towards a mixture: on simulated recordings of a DMS and an NAc fibre in each of 6 subjects, with differently shaped responses and 24 events per fibre, the root-mean-square error of the templates of the recordings against the truth was 0.19 (DMS) and 0.18 (NAc) with the default tree and 0.11 with the region as the groups. The templates view of the workbench (`summaries.template_panels`) shows the groups as its top panel.
- `behapy.columns` gives the recordings columns that their levels decide, such as the region of a label or the condition of a subject: `Column("region", "label", {"RDMS": "DMS", "LDMS": "DMS"})`, added to data and events as a recording level by `add_columns`, which refuses a recording without a value and names it. A column can then be named wherever a recording level can, such as in the `groups` and `levels` of `Shrink` and in `Group`. A project keeps its columns in `etc/columns.json` (`Dataset.load_columns`, `Dataset.save_columns`).
- `Shrink` takes a `basis`. Each array is replaced by an orthonormal basis of the same span (the Q of its QR), so that the penalty weighs the squared difference of the templates over their samples and stays in units of events, as without a basis; the templates do not depend on which basis of a span is given, and an array that does not have full column rank is refused. The templates and `group_templates` have a value at every offset of each type's window, as without a basis. A basis makes cross-validated shrinkage of a long event practical: on a simulated cohort of 24 recordings (1.1 million samples) with a two-minute event on 32 functions, `penalty="cv"` took under 10 s and under 50 MB, against an estimated 2.7 hours and 12 GB with one free value per offset.
- `fit_event_scales` takes `fs` and returns one table with a row per
  event and `event_id` in the index, where `fit_templates` returned the
  scales and the intercepts as two Series. `two_level_fit` fits the
  templates and the scales in one call and returns a `TwoLevelFit` with
  `fit` and `scales`.
- The scales of `fit_event_scales` and `two_level_fit` are zero or
  above. A scale is the size of an event's response in units of the
  template of its type, so it no longer turns the template upside down:
  an event that responds the other way, or not at all, gets 0, and the
  template carries the shape, dips included. The constraint is part of
  the fit (non-negative least squares per cluster, with the cluster's
  constant free), so holding one scale at zero changes the other scales
  of its cluster; a cluster without a negative scale is fitted as
  before. Since noise can push the scale of a weak response up but not
  below zero, weak responses come out biased upwards and differences
  between them smaller: read a scale near 0 as no response.
  `non_negative=False` gives the unconstrained scales, negative ones
  included, as earlier versions and 0.9.0rc1 did, and
  `TwoLevelFit.non_negative` records which was used.
- Against the dense functions of earlier versions: an intercept per
  recording is fitted by default; events of a type that has no template
  no longer shift the scales of other events; events with no data
  sample within half a sample are skipped and reported; template
  offsets are rounded to samples, not truncated;
  removed samples leave gaps on the sampling grid; the scales are one
  table, in which events of a type without a template have the status
  `no_template`, an event whose window holds no valid sample has scale
  NaN, and the scales do not depend on the order of the events. With
  `intercept=False` and the grouping of the old call, the templates
  equal the old ones to rounding, and so do the scales with
  `non_negative=False`.

### The dashboard and the viewer

- `behapy dashboard <root>` sets the rejected intervals, the settings of
  the project (every key of the config but `default_derivative`) and the
  settings of a recording: the seconds rejected at its start and its
  reference window. The trace draws the rejected start in grey. A
  box selection on the raw trace rejects an interval, rejects one marked
  as an instrument step or a kept step, or sets the reference window, as
  the mode above the trace says (*Reject*, *Instrument step*, *Keep
  step*, *Reference window*); a double tap removes an interval, or in a
  step mode marks the interval under it or takes that mark off. The
  trace draws marked intervals in their own colours.
- It normalises with the settings of the recording, as `preprocess`
  does, and for a joint fit draws the reference segment, the detected
  transitions, the kept and instrument steps of the fit, and the
  instrument steps of `large_steps`.
- A legend above the trace and one above the plots of the fit name each
  mark, and a line under the mode buttons says what each mode does. The
  settings of the recording are above the list of recordings. Before
  *Update normalised data* the plots of the fit are drawn empty, one for
  each panel that the methods of the recording fill. The trace and the
  plots of the fit are as wide as each other.
- When `find_disconnects` raises at the first opening of a recording,
  the dashboard warns and writes no file. "Add event-bound rejects"
  works in seconds on every kind of index.
- It has no settings of removed options, and it does not open for a
  project whose config is not converted.
- `behapy view <root> [<derivative>]` lists the recordings of a
  derivative in a table that cannot be edited and draws the selected
  one with the panels of the dashboard and their legend.

### The workbench

- `behapy.workbench` is the layer of the coming desktop app that has no
  window. It imports only public names of behapy and reads and writes
  every file through `Dataset`.
- `ProjectSession(root).status(derivative)` is the table of the
  recordings: whether each has a rejections file and how many intervals,
  the keys of its settings file, why its config cannot be made, and the
  method of each signal stored in the derivative.
  `ProjectSession.open(rec)` gives a `RecordingEditor`, which edits the
  rejected intervals, their marks and the reference window as the
  dashboard does (the same first opening, the same gestures in the four
  modes, saved at once) with undo and redo, changes other settings with
  `update_settings`, and previews with `Dataset.normalise`.
  `preprocess_recordings` preprocesses a list of recordings as
  `behapy preprocess` does all of them, with progress and a result per
  recording.
- `JobPool` keeps worker processes (`spawn`) that run calls with
  progress (`PROGRESS` stands for the callback), keeps their log records
  and warnings per job, and cancels a job by ending its worker.
- `EventsRecipe` (steps `Relabel`, `FindEvents`, `CombineTypes`,
  `SelectTypes`, `KeepEvents`, `EventEnds` and `LeaveOutEvents`, after
  leaving out the recordings of the values in `exclude_levels` and the
  recordings in `exclude_recordings`, with their events and data, the
  events of the types in `exclude_types`, the stretches of time in
  `exclude_stretches`, events and data, and what lies outside
  `time_range`),
  `ErtRecipe` and `TemplateRecipe` (with `non_negative`) hold the
  arguments of an analysis;
  `run(derivative)` makes the calls and `to_script(derivative, output)`
  writes a script that gives the same tables to the last bit.
  `save_analysis(derivative, result, name)` saves the tables as an
  analysis of the project with the recipe and a script that finds the project from
  its own path, so that it still runs when the project moves.
  `recipe_to_dict` and `recipe_from_dict` give a recipe as JSON holds
  it, and back, without loss.
- `behapy.workbench.summaries` makes what the views of event extraction draw, as frames: the events per recording and type, the mean and standard error of the traces per type, the traces of one type one row per event, the mean trace per recording, the templates of one type one row per recording or group, and where the events fall around each other. `relative_onsets(events, span)` gives, for each event, the other events of its recording within a span around it, with their latency in seconds (the event itself left out), and `window_overlaps(events, windows)` the share of the events of each type whose window holds at least one event of each type, from one window for every type or one per type, and with how many such events a window holds on average; the panels of the windows in the desktop app draw and note them. `relative_onsets` takes the types whose events are the references (`event_types`), and `window_overlaps` pairs the events of each type over its own window only, so that a long window of one type does not make the work of the others long. `template_top` gives what is on top of a fit, per type: the template of all recordings, or the mean and standard error of the templates of the recordings or groups; `template_panels` the templates of one type at each level of the fit, from the top grouping level down to the recordings, each row with the group it belongs to in the level above. `template_fit` places the templates of a fit on the trace of one recording as the fit places them: the constant of the recording plus the template of each event, or, with the scales of the events, the constant of each cluster plus each template times its scale.
- `TemplateRecipe.columns` holds columns of the recordings (`behapy.columns.Column`), which its run adds to the data and the events as recording levels before the fit, so that its `Group` or `Shrink` can name them (`Shrink("subject", groups=("region",))`); the tables of the fit have them as levels too. `recipe_to_dict` keeps a column as its name, its `by` and its values as rows, and the script adds them with `add_columns`, to the last bit. `pooling_columns(pooling, columns)` picks the columns that a pooling names. `column_keys(recordings, by)` gives the values of some recording levels that the recordings have, and `column_table(recordings, columns)` the value of each column for each recording. `summaries.template_fit` takes tables with columns as levels: the values of a recording come from the levels of the constants of the recordings. `add_columns` gives its levels the string dtype of the level that decides them (the strings of pandas 3), so that the tables come back from parquet as they were.
- `TemplateRecipe.basis` takes a basis per event type: None (one free value per offset), `(name, n_basis)`, or `(name, n_basis, keywords)` for every type, or a dict of these by event type, a type it does not name having None. `BASES` has `"break"` (`break_basis`) beside `"bspline"` and `"raised_cosine"`, with its keywords: `breaks` in seconds from the onset, as a recipe has its windows (put in samples at the rate of the signal when the basis is made), and `first`, `ratio`, `degree` and `multiplicity` as `break_basis` takes them. `basis_spec` makes a basis canonical (keywords at their defaults left out, None left out of a dict, a dict without a basis None), so that equal recipes compare equal; `basis_matrix`, `basis_size` and `basis_peaks` give a basis at the offsets of a window, the number of values it fits and where its functions are largest; `default_basis(window, fs, duration)` follows the guidance of `break_basis` (free values for a window of up to 128 samples, else `break_basis` with 32 functions, with a break at the onset and one at the end of events of a fixed duration, which `fixed_durations(events, fs)` finds). `recipe_to_dict` and `to_script` hold the bases of the types, and the script makes them with the functions of `behapy.templates`, to the last bit.
- `ErtRecipe.wide(margin)` gives the same recipe with each window widened by a margin each side (`widened`; by default `MARGIN`, a quarter of the window and at least 2 s, and always holding the onset), and `ErtRecipe.crop(traces)` cuts what the wide recipe gives back to the windows of the recipe: exactly what `run` gives. The desktop app cuts the traces wide, to draw them past their windows, and saves and exports the cropped traces.
- `ErtRecipe.event_types` names the event types whose events the ERTs are cut around; None (the default, and what a recipe saved without it reads as) is every type. The events of the other types are left out before the cut, in `run` and in the script alike, so the script and the saved result still match to the last bit, one `(start, end)` serves the types named, and `extract_erts` warns of no missing window for a type left out on purpose. With a window per type, each type named needs a window, and the windows and the baselines of the types not named are dropped. `wide` and `crop` keep the types.
- `behapy.workbench.panels` says what a preview of a normalised
  recording draws, for the dashboard and the desktop app alike: the
  panels and their curves (`panel_curves`), the panels a method fills
  (`panels_for`), the marks of a joint fit (`joint_marks`, moved from
  `behapy.visuals`, which still has the name) and how each kind of mark
  is drawn and named (`MARK_STYLES`). The dashboard draws from it.
- `RecordingEditor.refresh_trace()` makes the trace again when the
  downsampling factor of the project has changed.
- `behapy.workbench.event_steps` makes what the Events tab of the app
  shows, as frames: the events after each step of a recipe
  (`step_trail`, which reuses the steps that did not change), what each
  step added and took, the step that made each type and from what
  (`type_origins`), the session raster (`raster_layers`), where the
  events of the events files go up to the runs (`accounting`) with a
  draft of the methods text (`methods_text`), the matches and delays of
  a find step (`find_preview`), the data around events (`event_rows`),
  and how picks made on the events after some steps map to the events
  before them (`map_picks`).

### The desktop app (preprocessing)

- `behapy desktop [<root>]` (or `python -m behapy.desktop [<root>]`) opens the desktop app, a Qt (PySide6) window on the workbench that needs PySide6 and pyqtgraph, with a tab for preprocessing and one for event extraction on the same project (and, first, one for the import; see Importing). Its plots follow the light or dark mode of the system, and change when it does. The preprocessing tab does what the dashboard does, on the same files: the table of the recordings with what each has for preprocessing (rejections file and intervals, settings, a problem with its config, and the method of each signal stored in the chosen derivative); the raw trace of the open recording, one plot per channel, downsampled as the dashboard draws it or at the full rate; two modes on the trace (Shift and a drag rejects, or sets the reference window; a double click removes an interval), a click that selects a rejected interval and keys on it (I and K mark its step instrument or keep, D takes the mark off, Delete removes it), saved at once, with undo and redo; the config of the project in a form made from `CONFIG_FIELDS`, saved as it changes, with a value the config refuses shown and not saved; the seconds rejected at the start of the recording (`reject_start_s`, drawn on the trace), and its reference window, typed or drawn, with what its settings file holds and the config it gets; a preview, made in a worker process, of what `preprocess` would store, in the panels of the dashboard linked to the trace's time axis, with the marks of a joint fit and its whole fit record in a tree (a recording that the chosen derivative stores opens with the stored result there, and the preview, stored or made, is greyed out with a note of what changed once it is no longer what `preprocess` would store); and preprocessing of the selected recordings, or of all, into a derivative in a worker, with progress, cancel and the counts at the end. The log of the window holds the warnings of its jobs.
- The desktop app has the behapy logo, in a soft green app-icon version, as its window and taskbar icon. The logo files (SVG, PNG, ICO and ICNS) are in `docs/logo` of the repository.
- The trace is drawn from a min/max pyramid of each channel, one (max,
  min) pair per bin of half a pixel to a pixel, aligned to the data, so
  that a recording of millions of samples pans and zooms smoothly and
  does not alias; every sample is drawn once the view holds fewer than
  twice its pixels.

### The desktop app (event extraction)

- The event extraction tab runs the recipes of the workbench on a derivative: the data (the derivative, the signal, dF/F or z, and the error of `Derivative.dff` when the recordings were normalised with different methods, with the choice to analyse them together), the recordings as a grid of two recording levels (subjects by sessions, say), each recording and each row or column checked to keep it or unchecked to leave it out with its events and data, and the part of each recording analysed, the whole or from one minute to another; the events and their steps (the Events tab, below); the event-related transients (ERTs), shown as the mean per type with the standard error or the standard deviation, over the events or over the means of units (the recordings, or the values of a recording level such as the subjects, each counted once), or the same for one type in each group of a recording level (each session, say); as a heat map of the traces of one type; or as the mean per recording; and the templates with the scales of the events (held at zero or above, or not): on top, the templates of the checked types in their colours (the template of all recordings, or the mean and standard error of those of the recordings or groups), and beside it a panel per level of the fit for the selected type, from the groups of the top level down to the recordings, with the template they belong to dashed; a click on a curve picks it, and what it pools stands out in the panels to its right. Under them, the events placed and skipped, the scales and their distribution, and what the fit used. The forms of the runs fold away to give the views the width. A run takes place in a worker process, with progress, the time left at its pace so far, and cancel. The data and the saved analyses are panes one above the other on the left; each tab of results on the right has the form of its run beside the view. The event types of the ERTs and of the templates are each a table of the types after the steps, with their windows (see below). Those of the ERTs are opt-in: each comes unchecked (in a new project, in another derivative, and a type that a step adds), while none is checked the run button says "Check the event types to cut" and the views show a hint in place of empty plots, and fewer types make fewer panels and a shorter run; those of the templates come checked. The tab shown again reads the derivative chosen again only when what it was read from changed (`Dataset.derivative_state`: its files, the events files, the rejections files of its recordings or the config), so the steps, the views and the zoom stay as they are, and a project of 243 recordings and 505,386 events shows the tab in about 0.15 s where it took 2.4 to 3 s (the state costs about 0.12 s of it); a rejection saved in the preprocessing tab, or a derivative preprocessed again, is there the next time it is shown. Opening a project, choosing a derivative and "Read the project again" read it in any case. The ERTs or templates shown are greyed out, with a note of what changed (the data, the events or the run form), once they are not what a run with the choices of now would give.
- The Events tab, first of the results, shows the events of every recording as a raster, a row per recording and a lane per type of the events files, long events as bands, rejected data hatched and the recordings left out in grey, after any step. It draws the event types checked, with their events that a step, a stretch of time or a recording left out takes in grey; the unchecked types are not drawn, and get no lane, unless "Show the unchecked types in grey" is checked (it stays as it is while the app is open, and is not saved with the recipes); checked, it warns, naming the biggest, when they hold 200,000 events or more (the LED events of a session, say), as drawing them slows every change in the tab. The event types of the events files are checked to keep them, with their numbers of events, and All and None check or uncheck them all. They are opt-in: with no saved steps (a project opened, or another derivative while there are no steps) each comes unchecked, and so does a type read later, while hints in the Events tab, the forms and the views of the ERTs say to check the types to use, and the runs say "Check the event types on the Events tab"; "Read the project again" keeps the checks. A saved analysis opened checks the types its events recipe does not leave out, and a type that the recipe does not name comes checked, as its script keeps it. The steps are cards that say what each does as a sentence ("For each pel, the first mag after it, within 5 s → REWmag") and what it added and took; one is added, edited, moved or removed in place, and a step that fails says why on its card. A step is edited beside a preview: a find step with the links it makes in one recording, the delays sorted, their histogram (with a tolerance to drag) and the share found per recording; a keep step with the data around each event, those kept above the others, the mean of each and the response by what the condition reads. Events are picked out by hand, by a drag or Alt and a click, with a reason, and kept as a step on the types of the events files, or a stretch of time is left out, events and data. Under the raster, the types after the steps (the step that made each, their numbers, whether the ERTs and the templates take them, as their check boxes change), the events per recording, and where the events go, from the events files to the runs, with a draft of the methods text to copy. With more than 40,000 events the steps run in a thread and the window answers at once, and the raster zooms to the whole sessions once their events are first drawn (it showed the first second).
- The windows of the event types are one set for the ERTs and the templates. They are set in a table in the form of the ERTs, in place of the window typed as text and the "A window per event type" box: an "All types" row on top with the window of all types (and, for the ERTs with a method, the baseline of all types), then a row per type with its box, its colour and name, its number of events after the steps, the start and the end of its window (and of its baseline), and ↺. A type takes the window of all types until a value of its own is typed, which is shown bold, while one taken from all types is grey italic; ↺ gives it that of all types again. Each run keeps its own check boxes: the types that the ERTs cut, and the types that the templates fit. The form of the templates shows the windows beside its check boxes without editing them, with "Set them on the ERTs…", which shows them on the panels of the ERTs. The recipe has one window while no checked type has its own and a window per checked type otherwise, and the same for the baselines; the recipe of the ERTs names the checked types (`ErtRecipe.event_types`, None while every type is checked). A recipe opened again puts its windows into the set and checks exactly its types, so that the result of the other run is greyed out if they changed it. Under the table: All, None and "As text…" (the windows as text to copy or paste, `-1, 2` or `REWmag: -1, 2; pel: -0.5, 1.5`, the types not named unchecked).
- The windows are set on the traces, in two modes of the view of the ERTs: "Windows on the means, per type" and "Windows on the heat maps, per type". A panel per type checked in the form of the ERTs (with none checked, a hint says to check the types to cut), in a grid, each on the axis of its window and a margin (a long window takes two columns), titled in the colour of its type with its number of events and its window. On the means, a curve per group of a recording level ("Curves per", the sessions by default when they vary), each the mean over the units chosen ("Mean over", the subjects by default), in sequential colours with a legend, the mean of every group dashed, and a band per Band; on the heat maps, a row per recording, unit or event, sorted by a level (the sessions, then the subjects, by default), with lines between the groups, on a diverging scale symmetric about 0 per panel. In both, the window of the type is a region to drag (solid edges when it is the type's own, dashed when it is that of all types), its ends at whole samples of the data while "Snap to the samples" is checked, and a double click gives the type the window of all types again; the baseline of the ERTs with a method is a hatched region to drag. Under each panel, a strip of where the other events fall around the events of its type, per event and per second, stacked by type; with a basis for its templates, ticks at the top of the strip where its functions are largest, so the detail of each template shows. "Only" draws the recordings of some values of the recording levels (display only). The notes say which windows often hold an event of another type, as a share of the windows or, for a long window, as an average count ("CS: 14 press events per window"), and the offsets of the longest window. While "Show on the recording" is checked, the windows are spans on the trace of the recording under the views, and follow a drag.
- The traces are cut wider than their windows, by a margin set in the form of the ERTs ("Margin: 25% each side, at least 2 s"), so that the panels show them past the windows; what is shown in the other modes, saved and exported is cut back to the windows, and is the result of the recipe's script to the last bit.
- In the form of the templates, each type has a basis in its row (Basis): free (one value per sample of its window), B-spline, raised cosine or break, with the number of functions and, under "…", the breaks (in seconds from the onset), the spacing of the knots at a break, their growth, how often the knot at a break is repeated and the degree. A type takes the basis that the guidance gives its window, shown grey italic, until one of its own is chosen, shown bold: free for a window of up to 128 samples, else break with 32 functions and a break at the onset and at the end of events of a fixed duration; ↺ gives it the default again. Values gives the number of values of each template and of the samples of its window. A basis that its window refuses (more functions than samples, too few for its breaks) is said in the row and stops the run. The recipe has one basis when every type fitted has the same, else a dict of the types with a basis; a recipe opened again gives each type the basis it has there.
- The form of the templates takes the groups of a `Shrink` (Groups, typed as `subject, label, task`), and calls its levels "Pooling levels". Above the templates, a Level box draws one level of the fit for the selected type in place of the plot on top: its groups, a pooling level or the recordings, as small multiples (a plot per value of the levels chosen for Rows and Columns, the templates of the level below faint behind, coloured by a level), as the templates overlaid in the colours of a level beside their mean ± SEM over another level ("Average over", each template counted once, such as the mean over the subjects of each task), or as a heat map (a row per template, sorted by a level, a line between its blocks and the mean of each block above, on a diverging scale symmetric about 0). A level of more than 24 templates opens as a heat map; a fit whose groups were each fitted alone (`Group`, or `Shrink` with groups) opens on its groups, and the plot on top says what it is the mean of. A click on a curve or a row names its template. The panels of the levels beside stay as they were. `summaries.level_facets`, `level_means` and `level_order` give the layout, the means and the order, and each `TemplatePanel` names its levels (`names`).
- The Recordings tab of preprocessing has "Columns of the recordings…", a dialog that adds, edits and removes the columns of the project: a name, the recording levels that set it (Set by, one or several of subject, session, task, run and label), and a table with a row per value of those levels that the recordings have, whose values are typed or pasted (Ctrl+V fills them down from a column copied from a sheet). A value left empty is flagged in the table and counted under it. Saved, the columns are in `etc/columns.json` and in the table of the recordings, and the event extraction tab reads them when it is shown: the form of the templates names them under the levels, and a run takes those that its Groups and levels name, so that "region" can be typed there. A result whose columns changed since it ran is greyed out ("the columns of the recordings changed").
- Under the views, the trace of one recording (chosen in a list, or by a click in the table of the recordings) is drawn with its events, as a raster above the trace (a row per type) or as spans on it (the windows on the panels of the ERTs while they are shown with "Show on the recording", else the window of the ERTs or templates shown, or the duration of each event), and with the fit of the templates shown, each template scaled by its event's fit or not. The events are those of the result shown, or those after the steps when none is shown.
- The tab of the ERTs and the tab of the templates each hold their own
  result: the last run of their kind, or a saved analysis of that kind
  opened, which goes to the tab of its kind. A bar on top of each tab,
  above the view and the form, says what it holds (the quantity, the
  signal and the derivative, its events and types, and when it ran or
  was saved) and its state as a pill: not saved; saved as an analysis,
  with a link that selects it under Saved analyses; a saved analysis
  opened; or out of date, with what changed and "Run again". "Save to
  the project…" in the bar, or Ctrl+S on the tab, opens a dialog with
  the name (the name saved last, or `erts-<signal>` and
  `templates-<signal>`), the folder it goes to, what goes in it, file by
  file and from the tables of the result, and what is not saved; a name
  that is that of a saved analysis says what that holds and when it was
  saved, and the button reads Replace. The result is saved as it ran, as
  an analysis of the project (`derivatives/<name>/`), or exported
  ("Export…", with the format and the folder) into a folder as parquet
  or CSV with `recipe.json` and a script that writes the tables there
  again. The Script tab shows the script of the tab of results viewed
  last, and the trace of a recording under the views its events. The
  saved analyses are listed, each marked stale with the recordings that
  changed since, and one can be opened again: its tables in the views
  and its recipe in the forms.
- ERT stands for event-related transients: the app (the Event-related transients tab, "Run the ERTs", "Set them on the ERTs…", the ERTs column of the Events tab and `in the ERTs` of `accounting`), the docstrings, the README and this changelog spell it so, where they said event-related traces.

### Simulation

- `behapy.simulate` simulates recordings with a known truth: behavioural
  events from random-ratio and random-interval schedules with a
  variable response rate; a sensor signal of event responses (amplitudes
  optionally scaled by covariates of the events, such as the number of
  responses per reward) and ongoing activity; and a signal channel and a
  control in raw units, each with its bleaching, light power and noise
  floor, a multiplicative artefact shared by both with a gain in the
  signal channel, dropouts, coupling steps and shifts. `simulate_recording`
  returns a `Simulation` with the `Raw` recording and its truth.
- Presets build a recording by regime (a bright or a dim control, low
  light, steps of the control power, a control that carries inverted or
  following sensor signal) from a `Profile`, which holds the spectra,
  gain, light levels and bleaching of one or more recording sites.
  `default_profile()` is generic. `build_profile` measures a profile on
  preprocessed recordings (a derivative, or `Preprocessed` recordings
  normalised with the joint fit), with the noise floor of the
  instrument given by the user; `with_floor` sets the floor of a built
  profile again. Profiles are saved and loaded as JSON.
- `write_recording` writes a simulation into a project folder that
  `Dataset` reads (raw channels, events, rejected intervals) and its
  truth into `derivatives/simulation-truth/`, read back with `load_truth`.
- `simulate_recording` takes as its seed a sequence of numbers, or a `numpy.random.SeedSequence` made from one, where it raised a `TypeError`: `Simulation.seed_entropy` is then a tuple, and `seed=seed_entropy` repeats the recording. A `SeedSequence` gives the same recording however often it is passed, and is not advanced. A child of `SeedSequence.spawn` has the entropy of its parent: it is repeated by the same `SeedSequence`, not by `seed_entropy` alone.
- `simulate_recording(..., exact_onsets=True)` evaluates each response at the exact times after its onset, as `sensor_signal` does, for simulating directly at an analysis rate; by default a response starts at the sample nearest its onset.

### Importing

- `behapy tdt2bids` ends with one line that counts the rows of the
  session map written, skipped and failed, and exits with status 1 when
  one failed. A row that fails no longer stops the other rows of its
  block, and a block that cannot be read fails its rows with an error
  that names the path it tried.
- Port events with `invert_events` true were all read as 0, so no events
  were written; they are read inverted now.
- `tdt.generate_mapping`: a `label` group of `filename_re` gives the
  label of the streams only. It renamed the events file of the epocs
  too, which `Dataset.load_events` then did not read.
- The values of an epoc store with offsets (`bounded_epoc`) are named by
  a dict (`{"1": "frame"}`), and a value without a name is a whole
  number (`1`, where it was `1.0`). A list of names, which names the
  bits of a port, is ignored with a warning: it was passed to a pandas
  call that changed nothing and is deprecated.
- `medpc.events_to_bids` writes the onsets, in seconds, which it left
  out, and takes the root as a string too.
- `Dataset.save_raw(rec, raw)` and `Dataset.save_raw_channel(rec,
  channel, samples, fs, ...)` write raw recordings, and
  `Dataset.save_events(rec, events, name=...)` events files, as
  `load_raw` and `load_events` read them; `tdt2bids`,
  `medpc.events_to_bids`, the importers and `behapy.simulate` write
  through them. Each file is written to a temporary file first. A name
  that the listings cannot read back (with `_`, for one; see
  `dataset.name_problem`) is refused, where it was written and then not
  listed. With `source`, the JSON file of a channel, and a JSON file
  beside an events file, record where the data came from
  (`raw_sources`, `events_source`).
- `Dataset.load_events(rec, name="sync")` reads another events file of
  the run, such as the camera frames written as `<run stem>_sync.csv`;
  `Dataset.events_names(rec)` lists the names a run has.
- `preprocess` records a fingerprint of the raw files it read
  (`Dataset.raw_fingerprint`), and `preprocessed_is_stale` returns
  `"raw"` when they were written again with other data. The desktop app
  greys out such a stored result, as it does when the settings changed.
- `behapy import <root> [--profile NAME]` and the package
  `behapy.importers` import instrument data with an import profile,
  `etc/import/<name>.json` (`Dataset.import_profiles`,
  `load_import_profile`, `save_import_profile`): the format, the folder
  of the sources, what each store becomes, and a template for each name
  (or one per box of a rig), with edits by hand kept by the path of the
  source. A template is text with the values the scan found in braces:
  the folders of the path (`{path.2}`, `{path.-1}`), the fields of the
  header (`{Subject}`), the start (`{start:%Y%m%d}`), and their parts
  split at `_ - .` and spaces (`{Subject.2}`, `{path.-1.1}`);
  `short_ids` completes short subject IDs from the first box. The
  sources are scanned (headers only), the plan is checked before
  anything is written, and each row has a status: new, imported, source
  changed, exists, skipped or problem. Only new rows are written unless
  `--reimport-changed` or `--overwrite` is given; `--dry-run` and
  `--plan FILE` report the plan. The rows of each import are saved as
  `etc/import/<name>-<time>.csv`, in the form of a session map. The
  formats are TDT blocks and the events of MedPC files.
- `behapy tdt2bids` reads its session map as such a plan: it is checked
  against the headers of the blocks first, files that exist are skipped
  unless `--overwrite` is given (they were written again), each failed
  row is named by its line in the map, and each file records its block
  and store. A store of several channels failed (a 2-D array was
  written as one channel); the map can choose one in a column
  `tdt_channel`.
- MedPC events can be moved onto the clock of the recording: `align`
  pairs sync events seen by both devices, fits an offset and a drift,
  and fails a run whose counts differ or whose fit misses a pair by more
  than 0.05 s (`behapy.importers.align`).
- `medpc.get_events` with an `offset_map` failed: the durations, as
  Timedeltas, could not be made floats. They are seconds now.
- `Dataset.create(root)` makes the folders of a new project.
- `profile_from_map(..., keep_names=True)` keeps the names of each block
  of a session map as edits, so that the plan of the profile gives the
  rows of the map and the templates name the blocks that the map does
  not have. When the blocks hold several subjects, each store gets the
  box of its subject (`map_boxes`: the stores that share a subject in a
  block, named by the letter their names end in, as `_405A`, `_465A`
  and `PrtA` are box `A`), and the names are kept per box. With
  `only_map=True` the profile imports only the blocks of the map (its
  `include` lists them); a profile made in the Import tab does. A name
  typed in for a source or box, or changed in the plan, replaces the
  names a map set for its stores, and the Names step shows those (as
  `01, 02` when the stores of a box differ).
- `behapy.workbench.ImportSession` is the import of a project without a
  window: the profile edited with undo and redo (the roles of the
  stores as rows of a table, the templates of the names, names typed in
  by hand per source or box, edits of rows, rows and sources left out,
  a profile made from a session map), the scan, the values each source
  holds and their parts, the plan with its status, the names each
  source gets, what an import would replace (with
  the rejected intervals and the stored results that depend on it), a
  preview of the channels of a recording, and the import, as calls for
  the worker processes of a window.
- The desktop app has an Import tab, the first of three, in four steps:
  the source and its scan; the stores, each given its role in a table;
  the names, as templates filled by clicking the parts of the values in
  a table of what the scan found, with the names each source gets
  below, typed in by hand for names the files and paths do not hold;
  and the plan with the status of each row, its problems, edits by hand
  (a double click on
  a name, label, channel, type, reference or events file; a right click
  to leave rows or sources out), and the channels of the selected
  recording as recorded. The profile is written at every change, with
  undo and redo; a profile can be made from a session map. The import
  runs in a worker with progress and cancel; with *Overwrite*, the files
  it replaces are listed first. *New project…* makes a project, and
  *Open in Preprocessing* goes on to the recordings imported. The app
  opens on the Import tab without a project, and on the preprocessing
  tab with one; the preprocessing tab reads the recordings again when it
  is shown.

### Known defects that stay

`find_events`: it returns a new event twice when two source
events at one onset are equally near a reference event; `bins` without
`labels` raises; a latency outside every bin gives the new event the
`event_id` NaN; an `event_id` that is not text (numbers in some events
files) fails as a bare `reference` and with `add_inverse_as`. And
`n_events` of a `TemplateFit` counts an event whose sample is NaN as
placed.

## Moving to 0.9.0 from earlier versions

Every public name of earlier versions that changed, by module, with its
new form where there is one. `behapy convert <root> --scripts PATH`
reports the uses of these names in a project's scripts.

### `behapy.fp`

- `behapy.fp.CONTROL_FILTER_ORDER`: moved. New form: `behapy.fp.control.CONTROL_FILTER_ORDER`. behapy.fp no longer re-exports the name; it is where it was defined.
- `behapy.fp.CONTROL_FLAG_Z`: moved. New form: `behapy.fp.control.CONTROL_FLAG_Z`. behapy.fp no longer re-exports the name; it is where it was defined.
- `behapy.fp.CONTROL_MAX_COEFFICIENT`: moved. New form: `behapy.fp.control.CONTROL_MAX_COEFFICIENT`. behapy.fp no longer re-exports the name; it is where it was defined.
- `behapy.fp.CONTROL_MIN_SAMPLES`: moved. New form: `behapy.fp.control.CONTROL_MIN_SAMPLES`. behapy.fp no longer re-exports the name; it is where it was defined.
- `behapy.fp.CONTROL_RANGES`: moved. New form: `behapy.fp.control.CONTROL_RANGES`. behapy.fp no longer re-exports the name; it is where it was defined.
- `behapy.fp.CONTROL_RATIO_FLOOR`: moved. New form: `behapy.fp.control.CONTROL_RATIO_FLOOR`. behapy.fp no longer re-exports the name; it is where it was defined.
- `behapy.fp.debleach`: removed. New form: `behapy.fp.normalise(raw, config) or behapy.fp.debleach_arrays(t, F)`. The frame functions are gone. A recording is normalised with behapy.fp.normalise(raw, config), where raw is a behapy.containers.Raw (Dataset.load_raw returns one, and Raw(frame, fs, types, references) makes one from a frame) and config is a behapy.config.PreprocessConfig that names the method for each type of reference channel ('debleach'); debleach_arrays is the fit on arrays.
- `behapy.fp.detrend`: removed. New form: `behapy.fp.normalise(raw, config) or behapy.fp.detrend_arrays(F, fs, ...)`. The frame functions are gone. A recording is normalised with behapy.fp.normalise(raw, config), where raw is a behapy.containers.Raw (Dataset.load_raw returns one, and Raw(frame, fs, types, references) makes one from a frame) and config is a behapy.config.PreprocessConfig that names the method for each type of reference channel ('detrend') and holds its settings in config.detrend; detrend_arrays is the filter on arrays. behapy.fp.detrend is now the module that holds it.
- `behapy.fp.downsample`: new arguments. New form: `behapy.fp.downsample(signal, factor=None, max_fs=20.0, fs=None)`. signal is a behapy.containers.Raw or a frame of channels, and attrs are not read. The result is of the kind that was given: a Raw with its new sampling rate, or a frame. A frame needs fs= when factor is None. Beyond its two ends a channel is now extended by the line through its first and last sample, where zeros pulled the first and last ten samples towards zero.
- `behapy.fp.downsample_factor`: moved. New form: `behapy.fp.io.downsample_factor`. behapy.fp no longer re-exports the name; it is where it was defined.
- `behapy.fp.epoch_events`: moved. New form: `behapy.fp.io.epoch_events`. behapy.fp no longer re-exports the name; it is where it was defined.
- `behapy.fp.err_dblexp`: removed. New form: `behapy.fp.baseline.fit_dblexp(t, F)`. The residual of the double exponential is private; fit_dblexp fits it.
- `behapy.fp.err_joint_rolling`: removed. The rolling-window fits are gone; behapy.fp.joint_fit_arrays is the step-aware joint fit.
- `behapy.fp.Event`: moved. New form: `behapy.fp.io.Event`. behapy.fp no longer re-exports the name; it is where it was defined.
- `behapy.fp.find_disconnects`: new arguments. New form: `behapy.fp.find_disconnects(signal, pad=2.0, fs=None)`. find_disconnects no longer looks for shifts of a running mean: it marks the samples at which a channel, or the whole fibre, has lost its light, and returns them as intervals. Its thresholds are constants of behapy.fp.rejection, and it has no other arguments than pad and fs. signal is a behapy.containers.Raw, or a frame of channels with its sampling rate as fs=; attrs are not read.
- `behapy.fp.find_discontinuities`: removed. New form: `behapy.fp.find_disconnects(signal, pad=2.0, fs=None)`. find_disconnects no longer looks for shifts of a running mean: it marks the samples at which a channel, or the whole fibre, has lost its light, and returns them as intervals. Its thresholds are constants of behapy.fp.rejection, and it has no other arguments than pad and fs. signal is a behapy.containers.Raw, or a frame of channels with its sampling rate as fs=; attrs are not read.
- `behapy.fp.fit_dblexp`: moved. New form: `behapy.fp.baseline.fit_dblexp`. behapy.fp no longer re-exports the name; it is where it was defined.
- `behapy.fp.FitPointsLiteral`: removed. The option fit_points is gone: debleach and sequential fit a double exponential through all samples.
- `behapy.fp.get_normalisation_method`: removed. New form: `behapy.config.PreprocessConfig().normalisation[reference_type]`. The method of a signal is the entry of config.normalisation for the type of its reference channel ('raw' without one); behapy.fp.METHODS holds the methods. An invalid name raises; it is not replaced.
- `behapy.fp.get_signal_channels`: removed. New form: `[ch for ch, kind in raw.types.items() if kind == 'signal']`. The signal channels are those typed 'signal' in the field types of a behapy.containers.Raw.
- `behapy.fp.guess_x0`: removed. New form: `behapy.fp.starting_point(t, Fa, Fb)`. starting_point returns the start and the bounds of the joint fit, (x0, bounds).
- `behapy.fp.intervals_to_mask`: new arguments. New form: `behapy.fp.intervals_to_mask(signal, intervals)`. signal is a behapy.containers.Raw or a frame of channels, and attrs are not read. The index may be in seconds as well as a TimedeltaIndex.
- `behapy.fp.is_reference_type`: removed. New form: `channel_type in ('isosbestic', 'control', 'ratiometric')`. The types of a reference channel are the keys of config.normalisation other than 'raw'.
- `behapy.fp.joint_bounds`: removed. New form: `behapy.fp.starting_point(t, Fa, Fb)`. starting_point returns the start and the bounds of the joint fit, (x0, bounds).
- `behapy.fp.joint_fit`: removed. New form: `behapy.fp.normalise(raw, config) or behapy.fp.joint_fit_arrays(t, Fa, Fb, fs, ...)`. The frame functions are gone. A recording is normalised with behapy.fp.normalise(raw, config), where raw is a behapy.containers.Raw (Dataset.load_raw returns one, and Raw(frame, fs, types, references) makes one from a frame) and config is a behapy.config.PreprocessConfig that names the method for each type of reference channel ('joint') and holds its settings in config.joint; joint_fit_arrays is the fit on arrays.
- `behapy.fp.joint_fit_run`: removed. New form: `behapy.fp.joint_fit_arrays(t, Fa, Fb, fs)`. The rolling-window fits are gone; behapy.fp.joint_fit_arrays is the step-aware joint fit.
- `behapy.fp.JOINT_PARAM_NAMES`: removed. The parameters of the joint fit are under 'baselines' in the fit record, fits[signal] of the behapy.containers.Preprocessed that behapy.fp.normalise returns.
- `behapy.fp.load_channel`: removed. New form: `behapy.dataset.Dataset(root).load_raw(rec)`. load_raw reads all channels of a recording; raw_path(rec, channel) is the file of one. It returns a behapy.containers.Raw: the frame of the channels is raw.data, and raw.fs, raw.types and raw.references are what the attrs of the frame held. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names.
- `behapy.fp.load_preprocessed_fibre`: moved. New form: `behapy.dataset.Dataset(root).load_preprocessed(rec, name=None)`. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names. The derivative comes after it. It returns a behapy.containers.Preprocessed: pre[signal] has the columns of one signal under the names dff (was g_est of the joint fit and debleach), raw, baseline (was raw_fit), control_raw, control_baseline (was raw_fit of the control), control_ratio (was noise of the joint fit), highpass (was fhp) and lowpass (was flp); pre.z(signal) is the z-score, which is no longer a column; and pre.fs and pre.fits (was attrs['fit_params']) are fields. A recording that is not in the derivative raises FileNotFoundError, where None was returned. A derivative that an earlier version of behapy wrote raises behapy.containers.OldFormatError: that version reads it, and preprocess writes the new format under another derivative name.
- `behapy.fp.load_raw`: moved. New form: `behapy.dataset.Dataset(root).load_raw(rec)`. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names. It returns a behapy.containers.Raw: the frame of the channels is raw.data, and raw.fs, raw.types and raw.references are what the attrs of the frame held. The channels are sorted by name, and channels of different lengths are cut to the shortest with a warning. A recording without raw data raises FileNotFoundError.
- `behapy.fp.load_raw_parquet`: removed. New form: `behapy.dataset.Dataset(root).load_raw(rec)`. load_raw reads a recording stored as one parquet file and one stored per channel. It returns a behapy.containers.Raw: the frame of the channels is raw.data, and raw.fs, raw.types and raw.references are what the attrs of the frame held. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names.
- `behapy.fp.load_rejections`: moved. New form: `behapy.dataset.Dataset(root).load_rejections(rec)`. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names. It returns None for a recording without a rejections file.
- `behapy.fp.map_events`: moved. New form: `behapy.fp.io.map_events`. behapy.fp no longer re-exports the name; it is where it was defined.
- `behapy.fp.normalise`: new arguments. New form: `behapy.fp.normalise(raw, config=None)`. normalise takes a behapy.containers.Raw, where it took a frame with attrs (Raw(frame, fs, types, references) makes one from a frame), and a behapy.config.PreprocessConfig, where it took methods and params; include_raw is gone. It returns a behapy.containers.Preprocessed: pre[signal] has the columns of one signal under the names dff (was g_est of the joint fit and debleach), raw, baseline (was raw_fit), control_raw, control_baseline (was raw_fit of the control), control_ratio (was noise of the joint fit), highpass (was fhp) and lowpass (was flp); pre.z(signal) is the z-score, which is no longer a column; and pre.fs and pre.fits (was attrs['fit_params']) are fields.
- `behapy.fp.preprocess`: moved. New form: `behapy.dataset.Dataset(root).preprocess(rec, name=None, overwrite=False)`. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names. It returns a behapy.dataset.PreprocessStatus (WRITTEN, EXISTS, NO_REJECTIONS_FILE, OLD_FORMAT) in place of True or False; only WRITTEN is true in a condition. It stores the columns of a recording as (signal, quantity) and writes nothing into a derivative that an earlier version of behapy wrote (OLD_FORMAT): such a derivative stays as it is, and the new one needs another name.
- `behapy.fp.reject`: new arguments. New form: `behapy.fp.reject(signal, intervals, trim=True)`. signal is a behapy.containers.Raw or a frame of channels, and attrs are not read. The result is of the kind that was given, a Raw or a frame, and the index may be in seconds as well as a TimedeltaIndex.
- `behapy.fp.rolling_err_weights`: removed. The rolling-window fits are gone; behapy.fp.joint_fit_arrays is the step-aware joint fit.
- `behapy.fp.save_rejections`: moved. New form: `behapy.dataset.Dataset(root).save_rejections(rec, intervals)`. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names. The intervals come after it.
- `behapy.fp.sequential_fit`: removed. New form: `behapy.fp.normalise(raw, config) or behapy.fp.sequential_fit_arrays(t, Fa, Fb)`. The frame functions are gone. A recording is normalised with behapy.fp.normalise(raw, config), where raw is a behapy.containers.Raw (Dataset.load_raw returns one, and Raw(frame, fs, types, references) makes one from a frame) and config is a behapy.config.PreprocessConfig that names the method for each type of reference channel ('sequential'); sequential_fit_arrays is the fit on arrays.
- `behapy.fp.series_like`: removed. Nothing called it. It made pd.Series(default, index=frame.index, name=name) and copied the attrs of the frame, where behapy keeps nothing any more.
- `behapy.fp.smooth`: removed. New form: `behapy.fp.detrend_arrays(F, fs, ...).flp`. The low-pass filtered channel is flp of the result of detrend_arrays.
- `behapy.fp.solve_dblexp`: removed. New form: `behapy.fp.baseline.fit_dblexp(t, F)`. fit_dblexp fits the double exponential through all samples and returns its four shape parameters.
- `behapy.fp.solve_dblexp_rolling`: removed. New form: `behapy.fp.baseline.fit_dblexp(t, F)`. The rolling-window fit is gone; fit_dblexp fits through all samples.
- `behapy.fp.solve_joint_rolling_err`: removed. New form: `behapy.fp.joint_fit_arrays(t, Fa, Fb, fs)`. The rolling-window fits are gone; behapy.fp.joint_fit_arrays is the step-aware joint fit.

### `behapy.events`

- `behapy.events.build_design_matrices`: removed. New form: `behapy.templates.build_templates(data, events, window, fs=fs, pooling=pooling)`. The dense regression is gone: build_templates fits the templates without a design matrix. build_templates takes the sampling rate fs and pooling by name, and neither has a default: pooling is 'all' for what levels=None did, behapy.templates.Group(levels) for a grouping by levels, 'recording' for a template per recording, or behapy.templates.Shrink(levels, penalty, block_s, folds) for partial pooling. event_scales is now weights; intercepts and data_fit are gone, and an intercept per recording is fitted unless intercept=False. It returns a behapy.templates.TemplateFit whose field templates is the Series, named 'template' with the level event_id (it was 'beta' with the level event). Events are an events frame: event_id is a level of the index, after the recording levels and onset, and no longer a column (events.set_index('event_id', append=True) gives that form); a frame with the column raises ValueError.
- `behapy.events.build_design_matrix`: removed. New form: `behapy.templates.build_templates(data, events, window, fs=fs, pooling=pooling)`. The dense regression is gone: build_templates fits the templates without a design matrix. build_templates takes the sampling rate fs and pooling by name, and neither has a default: pooling is 'all' for what levels=None did, behapy.templates.Group(levels) for a grouping by levels, 'recording' for a template per recording, or behapy.templates.Shrink(levels, penalty, block_s, folds) for partial pooling. event_scales is now weights; intercepts and data_fit are gone, and an intercept per recording is fitted unless intercept=False. It returns a behapy.templates.TemplateFit whose field templates is the Series, named 'template' with the level event_id (it was 'beta' with the level event). Events are an events frame: event_id is a level of the index, after the recording levels and onset, and no longer a column (events.set_index('event_id', append=True) gives that form); a frame with the column raises ValueError.
- `behapy.events.build_ert_matrices`: removed. New form: `behapy.events.extract_erts(data, events, window)`. The deprecated matrix of event-related transients is gone; extract_erts returns the traces as a frame.
- `behapy.events.build_ert_matrix`: removed. New form: `behapy.events.extract_erts(data, events, window)`. The deprecated matrix of event-related transients is gone; extract_erts returns the traces as a frame.
- `behapy.events.build_event_design_matrix`: removed. New form: `behapy.templates.fit_event_scales(data, events, templates, fs=fs)`. The dense regression is gone: fit_event_scales fits the scale of every event without a design matrix. fit_event_scales takes the sampling rate fs by name and a TemplateFit or its Series of templates, and data_fit is gone. It returns one table with a row per event (scale, cluster, cluster_intercept, n_samples, status), indexed as the events are: event_id is a level of its index, not a column. The scales are zero or above; non_negative=False gives the unconstrained scales of earlier versions. Events are an events frame: event_id is a level of the index, after the recording levels and onset, and no longer a column (events.set_index('event_id', append=True) gives that form); a frame with the column raises ValueError.
- `behapy.events.build_templates`: moved. New form: `behapy.templates.build_templates(data, events, window, fs=fs, pooling=pooling)`. build_templates takes the sampling rate fs and pooling by name, and neither has a default: pooling is 'all' for what levels=None did, behapy.templates.Group(levels) for a grouping by levels, 'recording' for a template per recording, or behapy.templates.Shrink(levels, penalty, block_s, folds) for partial pooling. event_scales is now weights; intercepts and data_fit are gone, and an intercept per recording is fitted unless intercept=False. It returns a behapy.templates.TemplateFit whose field templates is the Series, named 'template' with the level event_id (it was 'beta' with the level event). Events are an events frame: event_id is a level of the index, after the recording levels and onset, and no longer a column (events.set_index('event_id', append=True) gives that form); a frame with the column raises ValueError.
- `behapy.events.extract_erts`: new arguments. New form: `behapy.events.extract_erts(data, events, window, fs=fs, ...)`. The sampling rate of the data is the keyword argument fs, which has no default; data.attrs is not read. Events are an events frame: event_id is a level of the index, after the recording levels and onset, and no longer a column (events.set_index('event_id', append=True) gives that form); a frame with the column raises ValueError. A window per event type (a dict) now works, and gives the index of a call with one window: the recording levels, onset, event_id, time and offset. A recording whose traces cannot be cut raises RuntimeError that names it, where a warning was logged and the recording left out; a recording without events has no rows; and a result without rows has the columns of the data and those index levels.
- `behapy.events.find_events`: new arguments. New form: `behapy.events.find_events(events, reference, source, ...)`. Events are an events frame: event_id is a level of the index, after the recording levels and onset, and no longer a column (events.set_index('event_id', append=True) gives that form); a frame with the column raises ValueError. With concatenate_as or bins the result is an events frame too, sorted by its index; without them it is the events found, indexed by the recording levels and onset, as before.
- `behapy.events.fit_templates`: moved. New form: `behapy.templates.fit_event_scales(data, events, templates, fs=fs)`. fit_event_scales takes the sampling rate fs by name and a TemplateFit or its Series of templates, and data_fit is gone. It returns one table with a row per event (scale, cluster, cluster_intercept, n_samples, status), indexed as the events are: event_id is a level of its index, not a column. The scales are zero or above; non_negative=False gives the unconstrained scales of earlier versions. fit_templates returned the scales and the intercepts as two Series. Events are an events frame: event_id is a level of the index, after the recording levels and onset, and no longer a column (events.set_index('event_id', append=True) gives that form); a frame with the column raises ValueError.
- `behapy.events.fixed_window_erts`: new arguments. New form: `behapy.events.fixed_window_erts(data, events, window, fs=fs, ...)`. The sampling rate of the data is the keyword argument fs, which has no default; data.attrs is not read. The traces are indexed by the index levels of the events, then time and offset: with the events of load_events or find_events these are onset and event_id, where onset alone came before. The function still takes events without a type.
- `behapy.events.load_events`: moved. New form: `behapy.dataset.Dataset(root).load_events(rec) or behapy.dataset.Dataset(root).load_events(**filters)`. With a RecordingId it returns the events of its run, indexed by onset and event_id; with filters (subject=..., session=..., ...) those of every raw recording selected, indexed by the five names, onset and event_id. event_id is a level of the index and no longer a column, and the rows are sorted by the index. The form with the name of a derivative is gone: behapy.dataset.Dataset(root).derivative(name).events holds the events of its recordings. No raw recording raises FileNotFoundError.
- `behapy.events.per_event_erts`: new arguments. New form: `behapy.events.per_event_erts(data, events, window, fs=fs, ...)`. The sampling rate of the data is the keyword argument fs, which has no default; data.attrs is not read. Events are an events frame: event_id is a level of the index, after the recording levels and onset, and no longer a column (events.set_index('event_id', append=True) gives that form); a frame with the column raises ValueError. The traces are indexed by onset, event_id, time and offset, the index of fixed_window_erts, and sorted by it; event_id came first.
- `behapy.events.regress`: removed. New form: `behapy.templates.build_templates(data, events, window, fs=fs, pooling=pooling)`. The dense regression is gone: build_templates fits the templates without a design matrix. build_templates takes the sampling rate fs and pooling by name, and neither has a default: pooling is 'all' for what levels=None did, behapy.templates.Group(levels) for a grouping by levels, 'recording' for a template per recording, or behapy.templates.Shrink(levels, penalty, block_s, folds) for partial pooling. event_scales is now weights; intercepts and data_fit are gone, and an intercept per recording is fitted unless intercept=False. It returns a behapy.templates.TemplateFit whose field templates is the Series, named 'template' with the level event_id (it was 'beta' with the level event). Events are an events frame: event_id is a level of the index, after the recording levels and onset, and no longer a column (events.set_index('event_id', append=True) gives that form); a frame with the column raises ValueError.
- `behapy.events.regress_events`: removed. New form: `behapy.templates.fit_event_scales(data, events, templates, fs=fs)`. The dense regression is gone: fit_event_scales fits the scale of every event without a design matrix. fit_event_scales takes the sampling rate fs by name and a TemplateFit or its Series of templates, and data_fit is gone. It returns one table with a row per event (scale, cluster, cluster_intercept, n_samples, status), indexed as the events are: event_id is a level of its index, not a column. The scales are zero or above; non_negative=False gives the unconstrained scales of earlier versions. Events are an events frame: event_id is a level of the index, after the recording levels and onset, and no longer a column (events.set_index('event_id', append=True) gives that form); a frame with the column raises ValueError.
- `behapy.events.regress_levels`: removed. New form: `behapy.templates.build_templates(data, events, window, fs=fs, pooling=pooling)`. The dense regression is gone: build_templates fits the templates without a design matrix. build_templates takes the sampling rate fs and pooling by name, and neither has a default: pooling is 'all' for what levels=None did, behapy.templates.Group(levels) for a grouping by levels, 'recording' for a template per recording, or behapy.templates.Shrink(levels, penalty, block_s, folds) for partial pooling. event_scales is now weights; intercepts and data_fit are gone, and an intercept per recording is fitted unless intercept=False. It returns a behapy.templates.TemplateFit whose field templates is the Series, named 'template' with the level event_id (it was 'beta' with the level event). Events are an events frame: event_id is a level of the index, after the recording levels and onset, and no longer a column (events.set_index('event_id', append=True) gives that form); a frame with the column raises ValueError.

### `behapy.pathutils`

- `behapy.pathutils.get_events_path`: moved. New form: `behapy.dataset.Dataset(root).events_path(rec, name='events')`. The events file belongs to the run: give any recording of that run. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names.
- `behapy.pathutils.get_preprocessed_fibre_path`: removed. New form: `behapy.dataset.Dataset(root).preprocessed_path(rec, name=None, ext='parquet')`. The old function pointed into derivatives/preprocess whatever the derivative; preprocessed_path gives the file of a recording in the derivative that is named. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names.
- `behapy.pathutils.get_raw_fibre_path`: moved. New form: `behapy.dataset.Dataset(root).raw_path(rec, channel=None, ext=None)`. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names.
- `behapy.pathutils.get_rejected_intervals_path`: moved. New form: `behapy.dataset.Dataset(root).rejections_path(rec)`. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names.
- `behapy.pathutils.get_session_meta_path`: removed. It had no caller and has no replacement; the path was <root>/session-meta.csv.
- `behapy.pathutils.get_session_root`: moved. New form: `behapy.dataset.Dataset(root).session_path(rec, name=None)`. The folder of the session under rawdata, or under derivatives/<name>; the base folder is no longer an argument. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names.
- `behapy.pathutils.list_channels`: removed. New form: `behapy.dataset.Dataset(root).load_raw(rec)`. load_raw reads all channels of a recording, and the columns of its raw.data are their names; raw_path(rec, channel) is the file of one. The recording is a behapy.dataset.RecordingId(subject, session, task, run, label) in place of the five names.
- `behapy.pathutils.list_preprocessed`: moved. New form: `behapy.dataset.Dataset(root).preprocessed(name=None, **filters)`. It returns each recording of the derivative once, sorted, as a RecordingId, where it returned named tuples with file_path; preprocessed_path(rec, name) is the file.
- `behapy.pathutils.list_recordings`: moved. New form: `behapy.dataset.Dataset(root).recordings(**filters)`. It returns each raw recording once, sorted, as a RecordingId, where it returned one named tuple with file_path per file. The Dataset takes the project root, not its rawdata folder.
- `behapy.pathutils.preprocess_config_path`: moved. New form: `behapy.dataset.Dataset(root).config_path()`. Also behapy.config.preprocess_config_path(root).

### `behapy.utils`

- `behapy.utils.load_preprocessed_experiment`: moved. New form: `behapy.dataset.Dataset(root).derivative(name=None, **filters)`. It returns a behapy.containers.Derivative in place of the named tuple (recordings, dff, events): der.dff(signal) and der.z(signal) are one Series for all recordings, indexed by the five names and time, and raise ValueError when the recordings were normalised with different methods (mixed_methods='allow' returns them); der.recordings has one row per recording and signal, with its method and sampling rate; der.fs(signal) is the sampling rate; der.events are the events; and der.load(rec) is one recording. A derivative without any recording raises FileNotFoundError, where a tuple of None was returned. A derivative that an earlier version of behapy wrote raises behapy.containers.OldFormatError: that version reads it, and preprocess writes the new format under another derivative name.

### `behapy.config`

- `behapy.config.default_preprocess_config`: removed. New form: `behapy.config.PreprocessConfig().to_dict()`. The preprocess config is a behapy.config.PreprocessConfig. A key that it does not have and a method name that is not a method raise ValueError; behapy convert rewrites a config file of an earlier version. PreprocessConfig() holds the defaults, and to_dict() is the form of a config file: 'downsample_factor' in place of 'downsample': {'factor': ...}, and no sections 'debleach' and 'sequential'.
- `behapy.config.load_preprocess_config`: removed. New form: `behapy.dataset.Dataset(root).load_config()`. The preprocess config is a behapy.config.PreprocessConfig. A key that it does not have and a method name that is not a method raise ValueError; behapy convert rewrites a config file of an earlier version. load_config returns a PreprocessConfig, not a dict.
- `behapy.config.save_preprocess_config`: removed. New form: `behapy.dataset.Dataset(root).save_config(config)`. The preprocess config is a behapy.config.PreprocessConfig. A key that it does not have and a method name that is not a method raise ValueError; behapy convert rewrites a config file of an earlier version. save_config takes a PreprocessConfig only.
- `behapy.config.update`: removed. New form: `behapy.config.PreprocessConfig.with_overrides(overrides)`. with_overrides returns a new config in which the keys of a partial config replace those of the config; an unknown key raises.

### `behapy.types`

- `behapy.types.FP_CONTROL_METHODS`: removed. New form: `list(behapy.fp.METHODS)`. Every method of behapy.fp.METHODS can normalise a signal with a control.
- `behapy.types.FP_RATIOMETRIC_METHODS`: removed. New form: `list(behapy.fp.METHODS)`. Every method of behapy.fp.METHODS can normalise a signal with a control; a control typed 'ratiometric' is fitted as an isosbestic one.
- `behapy.types.FP_RAW_METHODS`: removed. New form: `[m for m in behapy.fp.METHODS if not behapy.fp.METHODS[m].needs_control]`. A signal without a reference takes a method that needs no control.
- `behapy.types.FP_REFERENCE_TYPES`: removed. New form: `('isosbestic', 'control', 'ratiometric')`. The types of a reference channel are the keys of config.normalisation other than 'raw'.
