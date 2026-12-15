"""Export of an analysis to a folder that the person chooses.

This is the one module of the app that writes files itself: the rest
reads and writes through ``Dataset``, but a folder outside the project
is not the Dataset's. It writes into the folder it is given and nowhere
else.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

__all__ = ["FORMATS", "export"]

# The formats of the tables, by the suffix of their files
FORMATS = ("parquet", "csv")


def export(folder, tables: dict, *, recipe: dict | None = None, script: str | None = None,
           fmt: str = "parquet") -> list:
    """Write the tables of an analysis, its recipe and its script into
    ``folder``.

    Args:
        folder: The folder; made if it is not there. Files of the same
            names in it are replaced.
        tables: The tables, frames by name: each is written as
            ``<name>.parquet`` or ``<name>.csv``.
        recipe: The recipe as ``recipe_to_dict`` gives it, written as
            ``recipe.json``; None writes none.
        script: The script that makes the tables, written as
            ``script.py``; None writes none.
        fmt: ``"parquet"`` or ``"csv"``.

    Returns:
        The paths written, in order.
    """
    if fmt not in FORMATS:
        raise ValueError(f"The format is one of {FORMATS}, not {fmt!r}.")
    for name, frame in tables.items():
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"The table {name!r} is not a DataFrame.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, frame in tables.items():
        fn = folder / f"{name}.{fmt}"
        if fmt == "parquet":
            frame.to_parquet(fn, engine="pyarrow")
        else:
            frame.to_csv(fn, lineterminator="\n")
        written.append(fn)
    if recipe is not None:
        fn = folder / "recipe.json"
        with open(fn, "w", newline="\n") as file:
            json.dump(recipe, file, indent=4, allow_nan=False)
        written.append(fn)
    if script is not None:
        fn = folder / "script.py"
        with open(fn, "w", newline="\n") as file:
            file.write(script)
        written.append(fn)
    return written
