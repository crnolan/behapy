"""The ``behapy`` command.

::

    behapy dashboard <root>
    behapy view <root> [<derivative>]
    behapy preprocess <root> [<derivative>] [--overwrite]
    behapy import <root> [--profile NAME] [--dry-run] [--plan FILE]
                  [--reimport-changed] [--overwrite]
    behapy tdt2bids <session_fn> <experiment_fn> <root> [--sourcedata-root DIR]
                    [--overwrite]
    behapy medpc2csv <source_pattern> <output_path> <config_fn>
    behapy convert <root> [--apply] [--scripts PATH ...] [--report FILE]
    behapy --version

``main`` returns the exit status: 0, 1 when the subcommand fails (with
one line ``ERROR: <message>``), and 2 when the arguments are wrong.
Each subcommand imports what it needs when it runs, so ``preprocess``
and ``convert`` do not load the packages of the dashboard, which are an
extra: ``pip install "behapy[dashboard]"``.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from . import __version__

logger = logging.getLogger(__name__)

DASHBOARD_EXTRA = 'pip install "behapy[dashboard]"'
# The packages of the extra "dashboard" (pyproject.toml)
DASHBOARD_PACKAGES = ("panel", "holoviews", "bokeh", "param")
DESKTOP_EXTRA = 'pip install "behapy[desktop]"'
# The modules of the extra "desktop" (pyproject.toml), in the order the
# app imports them
DESKTOP_MODULES = ("PySide6", "pyqtgraph")


class CommandError(Exception):
    """An error that the command reports in one line, with exit status 1."""


def _folder(root) -> Path:
    root = Path(root)
    if not root.is_dir():
        raise CommandError(f"{root} is not a folder.")
    return root


def _dashboard_modules():
    """``panel`` and ``behapy.visuals``; CommandError without the extra."""
    try:
        import panel as pn

        from . import visuals
    except ImportError as e:
        if (e.name or "").split(".")[0] not in DASHBOARD_PACKAGES:
            raise
        raise CommandError(
            f"The dashboard needs the package '{e.name}', which is not "
            f"installed: {DASHBOARD_EXTRA}"
        ) from e
    return pn, visuals


def tdt2bids(
    session_fn: str,
    experiment_fn: str,
    bids_root: str,
    sourcedata_root: str | None = None,
    overwrite: bool = False,
):
    """Convert TDT tanks into BIDS format.

    The session map is read as the plan of an import
    (``behapy.importers.plan_session_map``): it is checked against the
    headers of its blocks before anything is written, and each file is
    written with a record of its block and store.

    Args:
        session_fn: Map of the files to sessions
        experiment_fn: JSON file with experiment details (currently event
                       mapping)
        bids_root: Root path of the BIDS structure (data will be put in the
                   `rawdata` sub-folder of `bids_root`)
        sourcedata_root: Path to which the entries in the sessions file are
                         relative (a relative path is relative to the folder
                         of the sessions file); if None, the location of the
                         sessions file is used.
        overwrite: Whether files that exist are replaced; without it they
            are skipped.

    Returns:
        The result of each row of the session map, in its order:
        ``"written"``, ``"skipped"`` (its file exists), or ``"failed: "``
        and why (a problem that the checks found, or an error).
    """
    import pandas as pd

    from .dataset import Dataset
    from .importers import plan_session_map, run_import
    from .tdt import load_experiment_params

    folder = Path(session_fn).resolve().parent
    root = folder if sourcedata_root is None else folder / sourcedata_root
    table = pd.read_csv(session_fn, dtype=str)
    experiment = load_experiment_params(experiment_fn)
    dataset = Dataset(bids_root)
    profile, plan, status, sources = plan_session_map(dataset, table, experiment, root)
    result = run_import(dataset, profile, plan, status, overwrite=overwrite, sources=sources)
    results = pd.Series("skipped", index=plan.index, dtype=object)
    problems = plan["problem"] != ""
    results[problems] = "failed: " + plan.loc[problems, "problem"]
    results.update(result.rows["result"])
    return results


def medpc2csv(source_pattern: str, output_path: str, config_fn: str) -> None:
    """Convert MedPC timestamp and event arrays to CSV.

    Writes two CSV files into ``output_path``: ``<experiment>_info.csv``,
    one row of experiment information per file, indexed by subject, and
    ``<experiment>_events.csv``, the events of every file, indexed by
    subject and onset. ``<experiment>`` is the experiment of the files,
    or ``multi`` when they name more than one.

    Args:
        source_pattern: Glob path pattern for source files
        output_path: Folder for the two output CSV files
        config_fn: JSON file with the names of the MedPC variables that
            hold the timestamps (``timestamp``) and the event indices
            (``event_index``), and the map from event index to event
            name (``event_map``).

    Raises:
        FileNotFoundError: If no file matches ``source_pattern``.
    """
    import pandas as pd

    from . import medpc

    with open(config_fn) as file:
        config = json.load(file)
    event_map = {int(key): value for key, value in config["event_map"].items()}
    filenames = sorted(glob.glob(source_pattern))
    if not filenames:
        raise FileNotFoundError(f"No file matches '{source_pattern}'.")
    all_info = []
    all_events = []
    for fn in filenames:
        variables = medpc.parse_file(fn)
        info = medpc.experiment_info(variables)
        events = medpc.get_events(
            variables[config["timestamp"]],
            variables[config["event_index"]],
            event_map,
        )
        events["subject"] = info["subject"]
        events = events.set_index("subject", append=True).reorder_levels(
            ["subject", "onset"]
        )
        all_info.append(info)
        all_events.append(events)

    info_df = pd.DataFrame(all_info).set_index("subject")
    events_df = pd.concat(all_events)
    experiments = info_df["experiment"].unique()
    exp_name = "multi" if len(experiments) > 1 else experiments[0]
    info_df.to_csv(Path(output_path) / f"{exp_name}_info.csv", lineterminator="\n")
    events_df.to_csv(
        Path(output_path) / f"{exp_name}_events.csv", lineterminator="\n"
    )


def dashboard(root) -> None:
    """Serve the preprocessing dashboard of a project."""
    root = _folder(root)
    pn, visuals = _dashboard_modules()
    pn.serve(visuals.PreprocessDashboard(root))


def view(root, name: str | None = None) -> None:
    """Serve the viewer of a derivative; None for the default derivative."""
    from .dataset import Dataset

    root = _folder(root)
    pn, visuals = _dashboard_modules()
    if name is None:
        name = Dataset(root).default_derivative
    pn.serve(visuals.PreprocessViewer(bidsroot=root, name=name))


@dataclass
class PreprocessCounts:
    """What ``preprocess`` did, counted by recording."""

    # the name of the derivative
    derivative: str
    # processed and stored
    written: int = 0
    # a result was stored already and nothing was written
    exists: int = 0
    # no rejections file, so not processed
    no_rejections_file: int = 0
    # an error, which was logged
    failed: int = 0

    def __str__(self):
        return (
            f"{self.written} written, {self.exists} already stored, "
            f"{self.no_rejections_file} without a rejections file, "
            f"{self.failed} failed"
        )


def preprocess(root, name: str | None = None, overwrite: bool = False):
    """Preprocess every raw recording of a project into a derivative.

    Args:
        root: The root folder of the project.
        name: The name of the derivative; None for the default derivative
            of the project (``Dataset.default_derivative``).
        overwrite: Whether to replace stored results.

    An error of one recording is logged, counted, and the next recording
    is processed.

    Returns:
        The ``PreprocessCounts`` of the derivative.

    Raises:
        ValueError: If the preprocess config of the project does not
            load, if no derivative is named and the project has no
            default, or if the name is not one a derivative can have.
            These are checked once, before the first recording: it would
            be the same error for every one of them. Also if the
            derivative holds data of the old format: nothing is written
            into such a derivative, for any recording, so the first
            recording stops the run.
    """
    from .dataset import Dataset, PreprocessStatus

    dataset = Dataset(root)
    config = dataset.load_config()
    name = dataset._derivative_name(name, config)
    counts = PreprocessCounts(name)
    for rec in dataset.recordings():
        try:
            status = dataset.preprocess(rec, name, overwrite)
        except Exception as e:
            logger.error("Error processing %s: %s", rec, e)
            counts.failed += 1
            continue
        if status is PreprocessStatus.OLD_FORMAT:
            raise ValueError(
                f"The derivative '{name}' holds data that an earlier version of "
                "behapy wrote, and nothing was written into it. Give the "
                "derivative another name."
            )
        setattr(counts, status.value, getattr(counts, status.value) + 1)
    return counts


def _run_preprocess(args) -> int:
    counts = preprocess(_folder(args.root), args.derivative, args.overwrite)
    print(f"Derivative '{counts.derivative}': {counts}.")
    return 1 if counts.failed else 0


def _run_dashboard(args) -> int:
    dashboard(args.root)
    return 0


def _run_view(args) -> int:
    view(args.root, args.derivative)
    return 0


def _run_desktop(args) -> int:
    if args.root is not None:
        _folder(args.root)
    for name in DESKTOP_MODULES:
        if importlib.util.find_spec(name) is None:
            raise CommandError(
                f"The desktop app needs the package '{name}', which is not "
                f"installed: {DESKTOP_EXTRA}"
            )
    from .desktop import main as desktop

    return desktop([] if args.root is None else [str(args.root)])


def _run_tdt2bids(args) -> int:
    results = tdt2bids(
        args.session_fn, args.experiment_fn, args.root, args.sourcedata_root, args.overwrite
    )
    failed = results[results.str.startswith("failed")]
    for row, result in failed.items():
        print(f"Row {row + 2} of the map: {result}")
    written = int((results == "written").sum())
    skipped = int((results == "skipped").sum())
    print(
        f"{written} written, {skipped} skipped, {len(failed)} failed."
        + (" (The skipped ones exist; --overwrite replaces them.)" if skipped else "")
    )
    return 1 if len(failed) else 0


# How many rows of a plan the command lists, at most
_LISTED = 20


def _list_rows(title: str, rows, text) -> None:
    if not len(rows):
        return
    print(f"{title}:")
    for _, row in rows.head(_LISTED).iterrows():
        print(f"  {text(row)}")
    if len(rows) > _LISTED:
        print(f"  ... and {len(rows) - _LISTED} more")


def _where(row) -> str:
    where = f"{row['source']}, store {row['store']}" if row["store"] else row["source"]
    if row["kind"] == "stream":
        what = (f"sub-{row['subject']} ses-{row['session']} label-{row['label']} "
                f"channel {row['channel']}")
    elif row["kind"]:
        what = f"sub-{row['subject']} ses-{row['session']} events {row['events']}"
    else:
        what = ""
    return f"{where} -> {what}" if what else where


def _run_import(args) -> int:
    from .dataset import Dataset
    from .importers import (
        STATUSES,
        Profile,
        plan_project,
        record_import,
        run_import,
        scan_sources,
        select,
        source_root,
    )

    dataset = Dataset(_folder(args.root))
    name = args.profile
    if name is None:
        names = dataset.import_profiles()
        if len(names) != 1:
            raise CommandError(
                "The project has no import profile (etc/import/<name>.json); the "
                "Import tab of the desktop app makes one." if not names else
                f"The project has {len(names)} import profiles: give one with "
                f"--profile ({', '.join(names)})."
            )
        name = names[0]
    profile = Profile.from_dict(dataset.load_import_profile(name))
    root = source_root(dataset, profile)
    print(f"Scanning {root} ...")
    sources = scan_sources(root, profile.format, profile.include)
    plan, status = plan_project(dataset, profile, sources)
    counts = status.value_counts()
    summary = ", ".join(f"{counts[s]} {s}" for s in STATUSES if s in counts)
    print(f"Profile '{name}': {len(plan)} rows from {len(sources)} sources"
          + (f": {summary}." if summary else "."))
    _list_rows("Problems (not imported)", plan[status == "problem"],
               lambda row: f"{_where(row)}: {row['problem']}")
    if args.plan:
        plan.assign(status=status).to_csv(args.plan, index=False, lineterminator="\n")
        print(f"The plan is in {args.plan}.")
    chosen = select(plan, status, reimport_changed=args.reimport_changed,
                    overwrite=args.overwrite)
    _list_rows("Replaced", plan[chosen & (status != "new")],
               lambda row: f"{_where(row)} ({status[row.name]})")
    if args.dry_run:
        print(f"{int(chosen.sum())} files would be written.")
        return 1 if (status == "problem").any() else 0
    result = run_import(
        dataset, profile, plan, status, name=name, reimport_changed=args.reimport_changed,
        overwrite=args.overwrite, sources={s.path: s for s in sources},
    )
    record = record_import(dataset, name, result)
    _list_rows("Failed", result.rows[result.rows["result"].str.startswith("failed")],
               lambda row: f"{_where(row)}: {row['result'][len('failed: '):]}")
    left = status.isin(["imported", "exists", "source changed"]) & ~chosen
    print(f"{result.written} written, {result.failed} failed, {int(left.sum())} left as they are."
          + (f" The record is {record}." if record is not None else ""))
    return 1 if result.failed or (status == "problem").any() else 0


def _run_medpc2csv(args) -> int:
    medpc2csv(args.source_pattern, args.output_path, args.config_fn)
    return 0


def _parser() -> argparse.ArgumentParser:
    from . import convert

    parser = argparse.ArgumentParser(
        prog="behapy",
        description="Fibre photometry preprocessing and analysis.",
    )
    parser.add_argument(
        "--version", action="version", version=f"behapy {__version__}"
    )
    commands = parser.add_subparsers(
        title="subcommands", dest="command", metavar="<subcommand>"
    )
    commands.required = True

    sub = commands.add_parser(
        "dashboard",
        help="the preprocessing dashboard: rejected intervals and settings",
        description=(
            "Serve the preprocessing dashboard of a project, in which the "
            "rejected intervals, the settings of the project and the settings "
            "of each recording are set. Needs " + DASHBOARD_EXTRA + "."
        ),
    )
    sub.add_argument("root", help="root folder of the project")
    sub.set_defaults(run=_run_dashboard)

    sub = commands.add_parser(
        "view",
        help="view the recordings of a derivative",
        description=(
            "Serve a viewer of the preprocessed recordings of a derivative. "
            "Needs " + DASHBOARD_EXTRA + "."
        ),
    )
    sub.add_argument("root", help="root folder of the project")
    sub.add_argument(
        "derivative",
        nargs="?",
        help="name of the derivative (default: the default derivative of the project)",
    )
    sub.set_defaults(run=_run_view)

    sub = commands.add_parser(
        "desktop",
        help="the desktop app: preprocessing and event extraction",
        description=(
            "Open the desktop app on a project: the preprocessing of the "
            "dashboard and event extraction, in one window. Needs "
            + DESKTOP_EXTRA + "."
        ),
    )
    sub.add_argument(
        "root",
        nargs="?",
        default=None,
        help="root folder of the project (default: open one from the window)",
    )
    sub.set_defaults(run=_run_desktop)

    sub = commands.add_parser(
        "preprocess",
        help="preprocess every recording into a derivative",
        description=(
            "Preprocess every raw recording that has a rejections file into a "
            "derivative, and count what was done. The exit status is 1 when a "
            "recording failed."
        ),
    )
    sub.add_argument("root", help="root folder of the project")
    sub.add_argument(
        "derivative",
        nargs="?",
        help="name of the derivative (default: the default derivative of the project)",
    )
    sub.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the stored results of the derivative",
    )
    sub.set_defaults(run=_run_preprocess)

    sub = commands.add_parser(
        "import",
        help="import instrument data into a project, with an import profile",
        description=(
            "Scan the sources of an import profile of the project "
            "(etc/import/<name>.json), check the plan, and write what is new "
            "into the rawdata folder. Files that exist are left as they are: "
            "--reimport-changed replaces those whose source changed, "
            "--overwrite every one. The exit status is 1 when a row has a "
            "problem or failed."
        ),
    )
    sub.add_argument("root", help="root folder of the project")
    sub.add_argument(
        "--profile", metavar="NAME",
        help="name of the import profile (default: the only one of the project)",
    )
    sub.add_argument("--dry-run", action="store_true",
                     help="check and report the plan, and write nothing")
    sub.add_argument("--plan", metavar="FILE", help="write the checked plan to a CSV file")
    sub.add_argument("--reimport-changed", action="store_true",
                     help="import again the rows whose source changed since their import")
    sub.add_argument("--overwrite", action="store_true",
                     help="replace every file of the plan that exists")
    sub.set_defaults(run=_run_import)

    sub = commands.add_parser(
        "tdt2bids",
        help="convert TDT tanks into a project",
        description=(
            "Convert TDT tanks into the rawdata folder of a project. The session "
            "map is checked against the blocks before anything is written, and "
            "files that exist are skipped unless --overwrite is given. The exit "
            "status is 1 when a row failed."
        ),
    )
    sub.add_argument("session_fn", help="CSV file with TDT session information")
    sub.add_argument("experiment_fn", help="JSON file with experiment details")
    sub.add_argument(
        "root",
        help="root folder of the project (data go into its rawdata folder)",
    )
    sub.add_argument(
        "--sourcedata-root",
        metavar="DIR",
        help=(
            "folder to which the entries of the sessions file are relative "
            "(default: the folder of the sessions file)"
        ),
    )
    sub.add_argument("--overwrite", action="store_true",
                     help="replace the files that exist (default: skip them)")
    sub.set_defaults(run=_run_tdt2bids)

    sub = commands.add_parser(
        "medpc2csv",
        help="convert MedPC timestamp and event arrays to CSV",
        description=(
            "Convert MedPC timestamp and event arrays to two CSV files, one of "
            "experiment information and one of events."
        ),
    )
    sub.add_argument("source_pattern", help="glob pattern of the MedPC files")
    sub.add_argument("output_path", help="folder for the two CSV files")
    sub.add_argument(
        "config_fn", help="JSON file that names the variables and maps the events"
    )
    sub.set_defaults(run=_run_medpc2csv)

    sub = commands.add_parser(
        "convert",
        help="convert a project to this version and report on its scripts",
        description=convert.DESCRIPTION,
    )
    convert.add_arguments(sub)
    sub.set_defaults(run=lambda args, sub=sub: convert.run(args, sub))
    return parser


def main(argv=None) -> int:
    """Run the ``behapy`` command; returns the exit status."""
    logging.basicConfig(format="%(levelname)s:%(message)s", level=logging.INFO)
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except (CommandError, ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
