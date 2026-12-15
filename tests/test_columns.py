"""Tests of the columns of the recordings: values that their levels decide."""
import json

import numpy as np
import pandas as pd
import pytest

from behapy.columns import Column, add_columns, columns_from_json, columns_to_json
from behapy.dataset import Dataset

LEVELS = ["subject", "session", "task", "run", "label"]
REGION = Column("region", "label", {"RDMS": "DMS", "LDMS": "DMS", "RNAc": "NAc"})
CONDITION = Column("condition", ("subject",), {"s1": "HH", "s2": "LL"})


def _data():
    keys = [("s1", "1", "t", "1", "RDMS"), ("s1", "1", "t", "1", "RNAc"), ("s2", "2", "t", "1", "LDMS")]
    time = pd.to_timedelta([0.0, 0.1], unit="s")
    index = pd.MultiIndex.from_tuples([(*k, t) for k in keys for t in time], names=[*LEVELS, "time"])
    data = pd.DataFrame({"dff": np.arange(6.0)}, index=index)
    data.attrs = {"fs": 10.0}
    return data


def _events():
    index = pd.MultiIndex.from_tuples(
        [("s1", "1", "t", "1", "RDMS", pd.Timedelta(1, "s"), "rew"),
         ("s2", "2", "t", "1", "LDMS", pd.Timedelta(2, "s"), "cue")],
        names=[*LEVELS, "onset", "event_id"],
    )
    return pd.DataFrame({"duration": [0.1, 0.2]}, index=index)


def test_a_column_as_given_and_as_kept():
    assert REGION.by == ("label",)
    assert Column("region", ("label",), {("RDMS",): "DMS"}).values == {"RDMS": "DMS"}
    both = Column("site", ["subject", "label"], {("s1", "RDMS"): "a"})
    assert both.by == ("subject", "label") and both.values == {("s1", "RDMS"): "a"}
    assert Column("region", "label", {"RDMS": "DMS"}) == Column("region", ("label",), {"RDMS": "DMS"})


@pytest.mark.parametrize(
    "args, message",
    [
        (("", "label", {}), "non-empty string"),
        (("time", "label", {}), "cannot be called"),
        (("region", (), {}), "by of the column"),
        (("region", ("label", "label"), {}), "different levels"),
        (("region", "region", {}), "different levels"),
        (("region", "label", [("RDMS", "DMS")]), "must be a dict"),
        (("region", "label", {1: "DMS"}), "must be a string"),
        (("region", "label", {"RDMS": 1}), "non-empty string"),
        (("region", "label", {"RDMS": ""}), "non-empty string"),
        (("site", ("subject", "label"), {"s1": "a"}), "tuple of 2 strings"),
        (("site", ("subject", "label"), {("s1",): "a"}), "tuple of 2 strings"),
    ],
)
def test_a_column_refused(args, message):
    with pytest.raises(ValueError, match=message):
        Column(*args)


def test_columns_added_as_recording_levels():
    data = _data()
    got = add_columns(data, [REGION, CONDITION])
    assert list(got.index.names) == [*LEVELS, "region", "condition", "time"]
    assert list(got.index.get_level_values("region")) == ["DMS", "DMS", "NAc", "NAc", "DMS", "DMS"]
    assert list(got.index.get_level_values("condition")) == ["HH"] * 4 + ["LL"] * 2
    # the rows, values and attrs are those of the data, which is not changed
    np.testing.assert_array_equal(got["dff"].to_numpy(), data["dff"].to_numpy())
    assert got.attrs == {"fs": 10.0}
    assert list(data.index.names) == [*LEVELS, "time"]
    pd.testing.assert_frame_equal(got.droplevel(["region", "condition"]), data)
    # events: before the onset; a Series as a DataFrame
    events = add_columns(_events(), REGION)
    assert list(events.index.names) == [*LEVELS, "region", "onset", "event_id"]
    assert list(events.index.get_level_values("region")) == ["DMS", "DMS"]
    series = add_columns(data["dff"], REGION)
    assert isinstance(series, pd.Series) and list(series.index.names)[-2:] == ["region", "time"]
    # a table of recordings: at the end, or before a level given
    table = data.groupby(level=LEVELS).size().rename("n").to_frame()
    assert list(add_columns(table, REGION).index.names) == [*LEVELS, "region"]
    signal = table.assign(signal="dff").set_index("signal", append=True)
    assert list(add_columns(signal, REGION, before="signal").index.names) == [*LEVELS, "region", "signal"]
    # an index of one level
    one = pd.DataFrame({"n": [1, 2]}, index=pd.Index(["RDMS", "RNAc"], name="label"))
    assert list(add_columns(one, REGION).index) == [("RDMS", "DMS"), ("RNAc", "NAc")]


@pytest.mark.parametrize("dtype", [object, "string", pd.StringDtype(na_value=np.nan)])
def test_the_levels_of_columns_are_strings_as_those_of_the_recordings(dtype):
    # the strings of pandas 3 (or a string dtype) stay strings of that dtype,
    # as those of the recording levels of data read from a file are
    data = _data()
    index = data.index
    data.index = index.set_levels([index.levels[i].astype(dtype) for i in range(len(LEVELS))],
                                  level=list(range(len(LEVELS))))
    got = add_columns(data, [REGION, CONDITION])
    for name in ("region", "condition"):
        level = got.index.levels[got.index.names.index(name)]
        assert level.dtype == data.index.levels[LEVELS.index("label")].dtype


def test_a_column_of_two_levels():
    site = Column("site", ("subject", "label"), {
        ("s1", "RDMS"): "a", ("s1", "RNAc"): "b", ("s2", "LDMS"): "a",
    })
    got = add_columns(_data(), site)
    assert list(got.index.get_level_values("site")) == ["a", "a", "b", "b", "a", "a"]


def test_values_that_a_column_lacks():
    short = Column("region", "label", {"RDMS": "DMS"})
    with pytest.raises(ValueError, match=r"no value for the label 'RNAc', 'LDMS'|no value for the label 'LDMS', 'RNAc'"):
        add_columns(_data(), short)
    # a value that no row has is not needed
    more = Column("region", "label", {**REGION.values, "LNAc": "NAc"})
    assert list(add_columns(_data(), more).index.names)[5] == "region"


@pytest.mark.parametrize(
    "columns, kwargs, message",
    [
        (Column("label", "subject", {"s1": "x", "s2": "y"}), {}, "has the name of an index level"),
        (Column("area", "probe", {"x": "y"}), {}, "not index levels"),
        ([REGION, Column("region", "subject", {"s1": "x", "s2": "y"})], {}, "same name"),
        (REGION, {"before": "offset"}, "not an index level"),
    ],
)
def test_add_columns_refused(columns, kwargs, message):
    with pytest.raises(ValueError, match=message):
        add_columns(_data(), columns, **kwargs)


def test_add_columns_needs_columns():
    with pytest.raises(TypeError):
        add_columns(_data(), [{"name": "region"}])


def test_json_round_trip():
    site = Column("site", ("subject", "label"), {("s1", "RDMS"): "a"})
    stored = columns_to_json([REGION, CONDITION, site])
    assert stored["columns"][0] == {
        "name": "region", "by": ["label"],
        "values": [["RDMS", "DMS"], ["LDMS", "DMS"], ["RNAc", "NAc"]],
    }
    assert stored["columns"][2]["values"] == [["s1", "RDMS", "a"]]
    assert columns_from_json(json.loads(json.dumps(stored))) == [REGION, CONDITION, site]


@pytest.mark.parametrize(
    "value",
    [
        [],
        {"columns": {}},
        {"columns": [{"name": "region", "by": ["label"]}]},
        {"columns": [{"name": "region", "by": "label", "values": []}]},
        {"columns": [{"name": "region", "by": ["label"], "values": [["RDMS"]]}]},
        {"columns": [{"name": "region", "by": ["label"], "values": [["RDMS", 3]]}]},
    ],
)
def test_json_refused(value):
    with pytest.raises(ValueError):
        columns_from_json(value)


def test_the_columns_of_a_project(tmp_path):
    dataset = Dataset(tmp_path)
    assert dataset.columns_path() == tmp_path / "etc" / "columns.json"
    assert dataset.load_columns() == []
    dataset.save_columns([REGION, CONDITION])
    assert dataset.load_columns() == [REGION, CONDITION]
    assert json.loads(dataset.columns_path().read_text()) == columns_to_json([REGION, CONDITION])
    dataset.save_columns([])
    assert dataset.load_columns() == []
    # what is refused leaves the file as it is
    dataset.save_columns([REGION])
    with pytest.raises(ValueError):
        dataset.save_columns([REGION, REGION])
    assert dataset.load_columns() == [REGION]
    dataset.columns_path().write_text("{not json")
    with pytest.raises(ValueError, match="columns.json is not the columns of a project: not JSON"):
        dataset.load_columns()
    dataset.columns_path().write_text('{"columns": [{"name": "time", "by": ["label"], "values": []}]}')
    with pytest.raises(ValueError, match="cannot be called"):
        dataset.load_columns()
