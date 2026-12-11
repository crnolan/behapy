"""The ``behapy`` command.

::

    behapy dashboard <root>
    behapy view <root> [<derivative>]
    behapy preprocess <root> [<derivative>] [--overwrite]
    behapy tdt2bids <session_fn> <experiment_fn> <root> [--sourcedata-root DIR]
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
):
    """Convert TDT tanks into BIDS format.

    Args:
        session_fn: Map of the files to sessions
        experiment_fn: JSON file with experiment details (currently event
                       mapping)
        bids_root: Root path of the BIDS structure (data will be put in the
                   `rawdata` sub-folder of `bids_root`)
        sourcedata_root: Path to which the entries in the sessions file are
                         relative; if None, the location of the sessions file
                         is used.

    Returns:
        The result of each row of the session map (``tdt.convert_block``).
    """
    from .tdt import convert_block, load_experiment_params, load_session_tank_map

    session_df = load_session_tank_map(session_fn, sourcedata_root)
    ep = load_experiment_params(experiment_fn)
    return convert_block(session_df, Path(bids_root), ep["event_names"], ep["invert_events"])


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
    results = tdt2bids(args.session_fn, args.experiment_fn, args.root, args.sourcedata_root)
    failed = int(results.str.startswith("failed").sum())
    written = int((results == "written").sum())
    print(
        f"{written} written, {int((results == 'skipped').sum())} skipped, "
        f"{failed} failed."
    )
    return 1 if failed else 0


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
        "tdt2bids",
        help="convert TDT tanks into a project",
        description="Convert TDT tanks into the rawdata folder of a project.",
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
