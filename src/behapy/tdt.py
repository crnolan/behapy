from typing import List, Union
import logging
from pathlib import Path
import re
import numpy as np
import pandas as pd
import scipy.signal as sig
from tdt import read_block
import json
from collections import defaultdict
from .dataset import Dataset, RecordingId

logger = logging.getLogger(__name__)


def load_session_tank_map(
    filename: str, sourcedata_root: Union[str, Path, None] = None
) -> pd.DataFrame:
    """Loads a file mapping sessions to the tank files.

    Args:
        filename (str): path to the session mapping file
        sourcedata_root (str): path to which the entries in the sessions
                               file are relative; if None, the location of
                               the sessions file is used
    """
    dtypes = {
        "block": str,
        "subject": str,
        "session": str,
        "task": str,
        "run": str,
        "type": str,
        "tdt_id": str,
        "channel": str,
        "reference": str,
        "label": str,
    }
    info = pd.read_csv(filename, dtype=dtypes)
    # info.replace({np.nan: None}, inplace=True)
    filename_parent = Path(filename).resolve().parent
    if sourcedata_root is None:
        sourcedata_root = filename_parent
    else:
        sourcedata_root = Path(sourcedata_root)
        if not sourcedata_root.is_absolute():
            sourcedata_root = (filename_parent / sourcedata_root).resolve()

    info.block = info.block.apply(lambda x: sourcedata_root / x)
    return info


def load_experiment_params(filename: str) -> Union[List[str], None]:
    with open(filename) as file:
        params = json.load(file)
    if "event_names" not in params:
        params["event_names"] = None
        logger.warning(
            "No event names found in experiment file, using " "default names"
        )
    if "invert_events" not in params:
        params["invert_events"] = False
        logger.warning("Event polarity not defined, assuming 0 is off")
    return params


def get_epoch_df(epoch, event_names=None, invert_events=False):
    if event_names is None:
        event_names = [str(i) for i in range(16)]
    else:
        # Pad event names to ensure we have 16 entries
        event_names = event_names + [str(i) for i in range(len(event_names), 16)]
    bits = np.array([list("{:016b}".format(x.astype(int))) for x in epoch.data]).astype(int)
    if invert_events:
        # (the bits are made numbers first: every string, "0" too, is true)
        bits = 1 - bits
    # Add a row of zeros to ensure all events have offsets
    bits = np.concatenate([bits, np.zeros_like(bits[:1, :])])
    onsets = np.concatenate([epoch.onset, epoch.onset[-1:]])
    oo = np.concatenate([bits[:1, :], np.diff(bits, axis=0)])
    event_onsets = [onsets[x == 1] for x in oo.T]
    event_offsets = [onsets[x == -1] for x in oo.T]
    event_id = [
        [event_names[i]] * len(x) for i, x in zip(np.flip(np.arange(16)), event_onsets)
    ]
    # Now make a DataFrame, adding the event ID as a column
    df = pd.DataFrame(
        {
            "onset": np.concatenate(event_onsets),
            "offset": np.concatenate(event_offsets),
            "event_id": np.concatenate(event_id),
        }
    )
    df["duration"] = df.offset - df.onset
    df = df.loc[:, ["onset", "duration", "event_id"]].sort_values(by="onset")
    return df.set_index("onset")


def _value_names(values) -> pd.Series:
    """The values of an epoc as strings: whole numbers without ``.0``."""
    values = pd.Series(np.asarray(values))
    if pd.api.types.is_numeric_dtype(values) and np.all(np.mod(values, 1) == 0):
        return values.astype(np.int64).astype(str)
    return values.astype(str)


def get_bounded_epoch_df(epoch, event_names=None):
    """The events of an epoc store with onsets, offsets and values.

    Args:
        epoch: The epoc store of a TDT block.
        event_names: A dict from a value (as a string, such as ``"1"``)
            to the name of its events; a value without a name keeps its
            value as its name. A list names the bits of a port word
            (``get_epoch_df``), not the values of such a store: it is
            ignored, with a warning. None keeps the values as names.

    Returns:
        A frame indexed by ``onset`` with the columns ``duration`` and
        ``event_id``, sorted by onset.
    """
    df = pd.DataFrame(
        {
            "onset": epoch.onset,
            "duration": epoch.offset - epoch.onset,
            "event_id": _value_names(epoch.data),
        }
    )
    if isinstance(event_names, dict):
        names = {str(key): value for key, value in event_names.items()}
        df["event_id"] = df["event_id"].map(lambda value: names.get(value, value))
    elif event_names is not None:
        logger.warning(
            "A list of event names names the bits of a port; the values of "
            "an epoc store with offsets need a dict from value to name. "
            "The values are kept as the names of the events."
        )
    df = df.loc[:, ["onset", "duration", "event_id"]].sort_values(by="onset")
    return df.set_index("onset")


def convert_stream(df, block, root, event_names=None, invert_events=False) -> str:
    """Write one row of a session map from an open block.

    Returns:
        ``"written"``, or ``"skipped"`` for a row of an unknown type
        (with a warning).

    Raises:
        KeyError: The store is not in the block, or the label of an
            epoc row has no names in ``event_names``.
    """
    info_msg = (
        "Creating raw data for subject {}, session {}, task {}, "
        "run {}, channel {}, reference {}, label {} "
        "from block {}, stream {}"
    )
    # If event names is a single list, convert to a dict (for backward
    # compatibility)
    if event_names is not None and not isinstance(event_names, dict):
        event_names = {"events": event_names}

    info_msg = info_msg.format(
        df.subject,
        df.session,
        df.task,
        df.run,
        df.channel,
        df.reference,
        df.label,
        df.block,
        df.tdt_id,
    )
    logger.info(info_msg)
    dataset = Dataset(root)
    # The names as they are formatted into file names, whatever their type
    # in the session table.
    rec = RecordingId(
        str(df.subject), str(df.session), str(df.task), str(df.run), str(df.label)
    )
    if df.type in ["stream", "signal", "ratiometric", "isosbestic", "control"]:
        data_fn = dataset.raw_path(rec, df.channel, "npy")
        meta_fn = dataset.raw_path(rec, df.channel, "json")
        data_fn.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "fs": block.streams[df.tdt_id].fs,
            "start_time": block.streams[df.tdt_id].start_time,
            "type": "signal" if df.type == "stream" else df.type,
        }
        if not df.isna().reference:
            meta["reference"] = df.reference
        np.save(data_fn, block.streams[df.tdt_id].data, allow_pickle=False)
        with open(meta_fn, "w", newline="\n") as file:
            json.dump(meta, file, indent=4)
        return "written"
    elif df.type == "epoc":
        _event_names = event_names[df.label] if event_names else None
        fn = dataset.events_path(rec, name=rec.label)
        fn.parent.mkdir(parents=True, exist_ok=True)
        events_df = get_epoch_df(
            block.epocs[df.tdt_id], event_names=_event_names, invert_events=invert_events
        )
        events_df.to_csv(fn, sep=",", na_rep="n/a", lineterminator="\n")
        return "written"
    elif df.type == "bounded_epoc":
        _event_names = event_names[df.label] if event_names else None
        fn = dataset.events_path(rec, name=rec.label)
        fn.parent.mkdir(parents=True, exist_ok=True)
        events_df = get_bounded_epoch_df(
            block.epocs[df.tdt_id], event_names=_event_names
        )
        events_df.to_csv(fn, sep=",", na_rep="n/a", lineterminator="\n")
        return "written"
    else:
        logger.warning(
            "Unknown type {} for stream {}, skipping".format(df.type, df.tdt_id)
        )
        return "skipped"


def convert_block(df, root, event_names=None, invert_events=False) -> pd.Series:
    """Write the rows of a session map, opening each block once.

    A block that cannot be read fails all its rows; a row that fails
    does not stop the other rows of its block.

    Returns:
        The result of each row, indexed as ``df``: ``"written"``,
        ``"skipped"`` (a type that is not known), or ``"failed: "`` and
        the reason, which is logged as an error too.
    """
    results = pd.Series("", index=df.index, dtype=object)
    for block_path, rows in df.groupby("block", sort=False):
        logger.info("Opening block {}".format(block_path))
        if not Path(block_path).is_dir():
            reason = (
                f"there is no block at {block_path} (block paths are relative "
                "to the folder given as the source data root, or to the "
                "folder of the session map)"
            )
            logger.error("Cannot open block: %s", reason)
            results[rows.index] = f"failed: {reason}"
            continue
        try:
            block = read_block(block_path)
        except Exception as e:
            logger.error("Error reading block {}: {}".format(block_path, e), exc_info=True)
            results[rows.index] = f"failed: {e}"
            continue
        for index, row in rows.iterrows():
            try:
                results[index] = convert_stream(
                    row, block, root, event_names=event_names, invert_events=invert_events
                )
            except Exception as e:
                reason = f"{type(e).__name__}: {e}"
                logger.error(
                    "Error writing store %s of block %s: %s", row.tdt_id, block_path, reason
                )
                results[index] = f"failed: {reason}"
    return results


def generate_mapping(
    root: str,
    files_from: str = None,
    filename_re: str = None,
    default_subject: str = None,
    default_session: str = None,
    default_task: str = None,
    default_run: str = None,
    subject_map: dict[str, str] = None,
    session_map: dict[str, str] = None,
    task_map: dict[str, str] = None,
    run_map: dict[str, str] = None,
    stream_map: dict[str, (str, str)] = None,
    epoc_map: dict[str, str] = None,
) -> pd.DataFrame:
    """Generates a session mapping table.

    Given a root directory and optionally a relative path, generates a
    list of entries for data streams and events files from each TDT
    dataset.

    Args:
        root: Path to the location that any files will be
          referenced from, e.g. the BIDS root directory.
        files_from: Path (relative to root) in which to search for
          TDT files. Must be a subdirectory of root.
        filename_re: A regular expression to extract variables from the
          filenames.
        subject: Default subject ID.
        session: Default session ID.
        task: Default task ID.
        run: Default run ID.
        subject_map: Dictionary for remapping subject IDs.
        session_map: Dictionary for remapping session IDs.
        task_map: Dictionary for remapping task IDs.
        run_map: Dictionary for remapping run IDs.
        stream_map: Dictionary for mapping TDT stream IDs to a tuple
            ``(type, channel, reference, label)``: the type of the
            channel (``"signal"``, ``"isosbestic"``, ...), its name, the
            name of its reference channel (``""`` for none) and the
            recording site. A ``label`` group of ``filename_re``
            replaces the label of the streams.
        epoc_map: Dictionary for mapping TDT epoc IDs to the name of their
            events file (usually ``"events"``).

    Returns:
        A pandas DataFrame with the following columns:
            block (str): Path to the TDT block file, relative to root.
            subject (str): Subject ID.
            session (str): Session ID.
            task (str): Task ID.
            run (str): Run ID.
            type (str): Type of data (stream or epoc).
            tdt_id (str): TDT ID of the data.
            channel (str): Channel name.
            label (str): Label of the data.
    """
    root = Path(root)
    if files_from is None:
        files_from = root
    else:
        files_from = root / files_from
    files_from = files_from.resolve()
    if filename_re is None:
        filename_re = r".*"
    session_dict = defaultdict(list)
    for tev_path in files_from.glob("**/*.tev"):
        # First get the TDT block and extract any metadata from it that
        # we can
        block_path = tev_path.relative_to(root).parent
        block = read_block(tev_path.parent)
        # Now add / overwrite any information with what we can extract
        # from the filename.
        match = re.search(filename_re, str(tev_path))
        if not match:
            logger.warning(f"Bad template match for {tev_path}")
            continue
        groups = match.groupdict()
        subject = groups.get("subject", default_subject)
        session = groups.get("session", default_session)
        task = groups.get("task", default_task)
        run = groups.get("run", default_run)
        label = groups.get("label", None)
        if subject is None:
            subject = block.info.subject
        if session is None:
            session = block.info.start_date.strftime("%Y%m%d_%H%M%S")

        if subject is None or session is None or task is None or run is None:
            logger.warning(
                f"Incomplete subject/session information for "
                f"{tev_path.name}, skipping file"
            )
            continue

        # Ignore any streams and epocs that don't have a mapping
        streams = []
        if stream_map:
            streams = block.streams.keys() & stream_map.keys()
        logger.info(f"Ignoring streams {block.streams.keys() - streams}")
        epocs = []
        if epoc_map:
            epocs = block.epocs.keys() & epoc_map.keys()
        logger.info(f"Ignoring epocs {block.epocs.keys() - epocs}")

        for stream in streams:
            session_dict["block"].append(block_path)
            session_dict["subject"].append(subject)
            session_dict["session"].append(session)
            session_dict["task"].append(task)
            session_dict["run"].append(run)
            session_dict["type"].append(stream_map[stream][0])
            session_dict["tdt_id"].append(stream)
            session_dict["channel"].append(stream_map[stream][1])
            session_dict["reference"].append(stream_map[stream][2])
            session_dict["label"].append(stream_map[stream][3] if label is None else label)
        for epoc in epocs:
            session_dict["block"].append(block_path)
            session_dict["subject"].append(subject)
            session_dict["session"].append(session)
            session_dict["task"].append(task)
            session_dict["run"].append(run)
            session_dict["type"].append("epoc")
            session_dict["tdt_id"].append(epoc)
            session_dict["channel"].append("events")
            session_dict["reference"].append("")
            # the label of an epoc names its events file; a label from the
            # file name is a recording site and is not used here
            session_dict["label"].append(epoc_map[epoc])

    df = pd.DataFrame(
        session_dict,
        columns=[
            "block",
            "subject",
            "session",
            "task",
            "run",
            "type",
            "tdt_id",
            "channel",
            "reference",
            "label",
        ],
    )

    def format_column(col, mapper):
        if mapper is None:
            return col.str.replace("-", ".").str.replace("_", ".")
        else:
            return col.replace(mapper).str.replace("-", ".").str.replace("_", ".")

    df["subject"] = format_column(df["subject"], subject_map)
    df["session"] = format_column(df["session"], session_map)
    df["task"] = format_column(df["task"], task_map)
    df["run"] = format_column(df["run"], run_map)

    return df.sort_values(by=["block", "tdt_id"])
