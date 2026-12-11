"""The converter: the table of changed names, the report on scripts,
the conversion of ``etc/preprocess.json`` and of the settings files of
the recordings, the checks of the data, and what ``--report`` refuses.
"""
import ast
import hashlib
import importlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest import mock

from intervaltree import Interval

import behapy
from behapy import convert

SRC = Path(behapy.__file__).parent
OLD_MODULES = (
    "behapy.fp", "behapy.events", "behapy.pathutils", "behapy.utils",
    "behapy.config", "behapy.types", "behapy.templates",
)

# The public names of behapy.fp and behapy.events that the rewrite of the
# fits and of the regression removed, counted from the code before 0.9.0.
REMOVED_BEFORE = {
    "behapy.fp": {
        "FitPointsLiteral", "JOINT_PARAM_NAMES", "err_dblexp", "err_joint_rolling",
        "guess_x0", "joint_bounds", "joint_fit_run", "rolling_err_weights",
        "solve_dblexp", "solve_dblexp_rolling", "solve_joint_rolling_err",
    },
    "behapy.events": {
        "build_design_matrices", "build_design_matrix", "build_ert_matrices",
        "build_ert_matrix", "build_event_design_matrix", "regress", "regress_events",
        "regress_levels",
    },
}
# The names that this phase moved or removed.
MOVED_NOW = {
    "behapy.fp": {
        "load_raw_parquet", "load_channel", "load_raw", "load_joint_settings",
        "save_joint_settings", "preprocess", "load_preprocessed_fibre",
        "save_rejections", "load_rejections",
    },
    "behapy.events": {"load_events"},
    "behapy.pathutils": {
        "get_session_root", "get_events_path", "get_raw_fibre_path",
        "get_rejected_intervals_path", "get_joint_settings_path",
        "get_preprocessed_fibre_path", "list_recordings", "list_channels",
        "list_preprocessed", "get_session_meta_path", "preprocess_config_path",
    },
    "behapy.utils": {"load_preprocessed_experiment"},
}
# The names removed since: find_discontinuities, with the rule of
# find_disconnects that it served.
REMOVED_SINCE = {"behapy.fp": {"find_discontinuities"}}
# The names that the method contract unbinds: the frame functions and
# the helpers of normalise; the names that behapy.fp no longer
# re-exports; the config as a dict; behapy.types.
METHOD_CONTRACT = {
    "behapy.fp": {
        "joint_fit", "sequential_fit", "debleach", "detrend", "smooth",
        "get_normalisation_method", "is_reference_type", "get_signal_channels",
        "Event", "series_like", "downsample_factor", "map_events", "epoch_events",
        "fit_dblexp", "CONTROL_RANGES", "CONTROL_MIN_SAMPLES",
        "CONTROL_MAX_COEFFICIENT", "CONTROL_FILTER_ORDER", "CONTROL_FLAG_Z",
        "CONTROL_RATIO_FLOOR", "MIN_STEP", "N_STARTS",
    },
    "behapy.config": {
        "default_preprocess_config", "load_preprocess_config", "save_preprocess_config",
        "update", "drop_removed_keys", "drop_removed_sections", "REMOVED_KEYS",
        "REMOVED_SECTIONS", "REMOVED_NOTES",
    },
    "behapy.types": {
        "FP_REFERENCE_TYPES", "FP_RAW_METHODS", "FP_CONTROL_METHODS",
        "FP_RATIOMETRIC_METHODS",
    },
}
# The names of the events and template API: the functions that take or
# return events, whose form changed; the template functions, which have
# new arguments and results; and the names of the solver modules that
# behapy.templates no longer re-exports.
EVENTS_API = {
    "behapy.events": {
        "find_events", "extract_erts", "fixed_window_erts", "per_event_erts",
        "build_templates", "fit_templates",
    },
    "behapy.templates": {
        "build_templates", "fit_templates", "two_level_fit", "TwoLevelFit",
        "fit_event_scales", "event_weights",
        "template_statistics", "solve_templates", "TemplateStatistics", "TemplateSolution",
        "block_statistics", "BlockStatistics", "BlockCV", "choose_lambdas",
        "profile_intercept", "solve_hierarchy", "templates_series", "tree_from_levels",
    },
}
# The functions of behapy.fp that take or return a container since the
# containers: a Raw in place of a frame with attrs.
CONTAINERS = {
    "behapy.fp": {
        "normalise", "downsample", "reject", "find_disconnects", "intervals_to_mask",
    },
}
# Changes that leave the name where it was
STILL_BOUND = ("new arguments", "new result")
OLD_CONFIG = {
    "downsample": {"factor": 16},
    "normalisation": {"raw": "detrend", "isosbestic": "joint"},
    "detrend": {"hp_cutoff": 0.1, "numtaps": 501},
    "debleach": {"fit_points": "min", "step": 20},
    "sequential": {"fit_signal_limit": True},
    "joint": {"window_length": 60, "n_starts": 8, "method": "least_squares"},
    "smooth": {"numtaps": 301},
}
NEW_CONFIG = {
    "downsample_factor": 16,
    "normalisation": {"raw": "detrend", "isosbestic": "joint"},
    "detrend": {"hp_cutoff": 0.1},
    "joint": {"n_starts": 8},
}
SETTINGS_STEM = "derivatives/preprocess/sub-1/ses-a/sub-1_ses-a_task-t_run-1_label-L"
SETTINGS_REJECTIONS = SETTINGS_STEM + "_rejected-intervals.csv"


def _checksums(root):
    """sha256 of every file under the root."""
    root = Path(root)
    return {
        fn.relative_to(root).as_posix(): hashlib.sha256(fn.read_bytes()).hexdigest()
        for fn in sorted(root.rglob("*"))
        if fn.is_file()
    }


def _project(root):
    """A project with a config, a settings file, raw and preprocessed
    files (as bytes) and two scripts."""
    root = Path(root)
    files = {
        "etc/preprocess.json": json.dumps(OLD_CONFIG, indent=4),
        "etc/preprocess.json.old": "{}",
        "rawdata/sub-1/ses-a/fp/sub-1_ses-a_task-t_run-1_label-L_channel-iso.npy": "raw",
        "rawdata/sub-1/ses-a/sub-1_ses-a_task-t_run-1_events.csv": "onset,duration,event_id\n",
        "derivatives/preprocess/sub-1/ses-a/"
        "sub-1_ses-a_task-t_run-1_label-L_rejected-intervals.csv": "start_time,end_time\n",
        "derivatives/preprocess/sub-1/ses-a/"
        "sub-1_ses-a_task-t_run-1_label-L_joint-settings.json": '{"fixed_steps": [1.0]}',
        "derivatives/dff/sub-1/ses-a/fp/sub-1_ses-a_task-t_run-1_label-L.parquet": "stored",
        "derivatives/dff/sub-1/ses-a/fp/sub-1_ses-a_task-t_run-1_label-L.json": "{}",
        "scripts/analyse.py": (
            "from behapy.fp import load_preprocessed_fibre\n"
            "from behapy.pathutils import list_preprocessed\n"
            "for r in list_preprocessed(root, 'dff'):\n"
            "    data = load_preprocessed_fibre(root, 'dff', *r[:5])\n"
        ),
        "scripts/sub/broken.py": (
            "from behapy.events import load_events, find_events\n"
            "events = load_events(root\n"
            "print 'no python 3'\n"
        ),
        "scripts/plain.py": "import numpy as np\nprint(np.pi)\n",
        "scripts/notes.txt": (
            "from behapy.events import load_events\n"
            "load_events is used in this file, which is no Python\n"
        ),
    }
    for name, text in files.items():
        fn = root / name
        fn.parent.mkdir(parents=True, exist_ok=True)
        fn.write_text(text)
    return root


def _run(*argv):
    """Run the command line in this process; returns what it printed."""
    out = io.StringIO()
    with redirect_stdout(out):
        status = convert.main([str(a) for a in argv])
    return status, out.getvalue()


def _refused(*argv):
    """Run a command line that ends in an error; returns its exit status
    and what it wrote to stderr."""
    err = io.StringIO()
    with redirect_stdout(io.StringIO()), redirect_stderr(err):
        try:
            status = convert.main([str(a) for a in argv])
        except SystemExit as e:
            status = e.code
    return status, err.getvalue()


class TableTests(unittest.TestCase):
    def test_a_row_for_every_name_that_changed(self):
        rows = {}
        for rule in convert.TABLE:
            rows.setdefault(rule.module, set()).add(rule.name)
        expected = {
            module: REMOVED_BEFORE.get(module, set())
            | MOVED_NOW.get(module, set())
            | REMOVED_SINCE.get(module, set())
            | METHOD_CONTRACT.get(module, set())
            | EVENTS_API.get(module, set())
            | CONTAINERS.get(module, set())
            for module in OLD_MODULES
        }
        self.assertEqual(rows, expected)
        self.assertEqual(sum(map(len, REMOVED_BEFORE.values())), 19)
        self.assertEqual(sum(map(len, METHOD_CONTRACT.values())), 35)
        self.assertEqual(sum(map(len, EVENTS_API.values())), 6 + 18)
        self.assertEqual(len(convert.TABLE), 19 + 22 + 1 + 35 + 24 + 5)
        self.assertIn("behapy.types", convert.REMOVED_MODULES)
        # no name twice
        self.assertEqual(len({(r.module, r.name) for r in convert.TABLE}), len(convert.TABLE))

    def test_every_row_is_complete(self):
        for rule in convert.TABLE:
            with self.subTest(name=f"{rule.module}.{rule.name}"):
                self.assertIn(rule.change, convert.CHANGES)
                self.assertTrue(rule.note.endswith("."), rule.note)
                # a name that moved has a new form; a removed one may have none
                if rule.change != "removed":
                    self.assertTrue(rule.new)

    def test_a_name_is_bound_in_its_old_module_only_if_it_stayed(self):
        for rule in convert.TABLE:
            with self.subTest(name=f"{rule.module}.{rule.name}"):
                try:
                    module = importlib.import_module(rule.module)
                except ModuleNotFoundError:
                    self.assertIn(rule.module, convert.REMOVED_MODULES)
                    continue
                bound = getattr(module, rule.name, None)
                if rule.change in STILL_BOUND:
                    # the name is where it was, with new arguments or a
                    # new result, and its new form is that name
                    self.assertTrue(callable(bound), bound)
                    self.assertTrue(rule.new.startswith(f"{rule.module}.{rule.name}"), rule.new)
                    continue
                # behapy.fp.detrend was a function and is now the submodule
                # that holds detrend_arrays
                self.assertTrue(bound is None or isinstance(bound, ModuleType), bound)
        still = {(r.module, r.name) for r in convert.TABLE if r.change in STILL_BOUND}
        self.assertEqual(
            still,
            {("behapy.events", name) for name in
             ("find_events", "extract_erts", "fixed_window_erts", "per_event_erts")}
            | {("behapy.templates", name) for name in
               ("build_templates", "two_level_fit", "TwoLevelFit", "fit_event_scales", "event_weights")}
            | {("behapy.fp", name) for name in CONTAINERS["behapy.fp"]},
        )

    def test_the_rows_of_the_containers(self):
        rules = {(r.module, r.name): r for r in convert.TABLE}
        # what the loaders return now
        self.assertIn("behapy.containers.Raw", rules[("behapy.fp", "load_raw")].note)
        self.assertIn("sorted by name", rules[("behapy.fp", "load_raw")].note)
        fibre = rules[("behapy.fp", "load_preprocessed_fibre")].note
        for part in ("behapy.containers.Preprocessed", "baseline (was raw_fit)",
                     "highpass (was fhp)", "lowpass (was flp)", "pre.z(signal)",
                     "OldFormatError", "that version reads it"):
            self.assertIn(part, fibre)
        experiment = rules[("behapy.utils", "load_preprocessed_experiment")].note
        for part in ("behapy.containers.Derivative", "der.dff(signal)", "der.z(signal)",
                     "mixed_methods='allow'", "der.fs(signal)", "OldFormatError"):
            self.assertIn(part, experiment)
        self.assertIn("OLD_FORMAT", rules[("behapy.fp", "preprocess")].note)
        # the sampling rate of the trace functions
        for name in ("extract_erts", "fixed_window_erts", "per_event_erts"):
            rule = rules[("behapy.events", name)]
            self.assertEqual(rule.change, "new arguments")
            self.assertIn("fs=fs", rule.new)
            self.assertIn("keyword argument fs", rule.note)
        # the functions of behapy.fp that take a Raw
        for name in CONTAINERS["behapy.fp"]:
            rule = rules[("behapy.fp", name)]
            self.assertEqual(rule.change, "new arguments")
            self.assertIn("behapy.containers.Raw", rule.note)
        self.assertEqual(
            rules[("behapy.fp", "find_disconnects")].new,
            rules[("behapy.fp", "find_discontinuities")].new,
        )
        self.assertIn("fs=None", rules[("behapy.fp", "find_disconnects")].new)
        self.assertIn("include_raw is gone", rules[("behapy.fp", "normalise")].note)
        # series_like is gone and has no new form
        self.assertEqual(rules[("behapy.fp", "series_like")].change, "removed")
        self.assertEqual(rules[("behapy.fp", "series_like")].new, "")
        # no row sends a script to the attrs of a frame, to a frame given
        # to normalise or to the named tuple of a derivative
        text = " ".join(f"{rule.new} {rule.note}" for rule in convert.TABLE)
        for gone in ("normalise(channels", "channels.attrs", "same named tuple",
                     "of the frame that behapy.fp.normalise returns", "series_like("):
            self.assertNotIn(gone, text)
        # a script on the frames of an earlier version
        source = (
            "from behapy.fp import load_raw, downsample, find_disconnects, reject\n"   # 1
            "from behapy.fp import normalise, intervals_to_mask, series_like\n"        # 2
            "from behapy.utils import load_preprocessed_experiment\n"                  # 3
            "raw = downsample(load_raw(root, *rec))\n"                                 # 4
            "intervals = find_disconnects(raw)\n"                                      # 5
            "mask = intervals_to_mask(raw, intervals)\n"                               # 6
            "dff = normalise(reject(raw, intervals))\n"                                # 7
            "ones = series_like(dff, 'ones', 1.0)\n"                                   # 8
            "pre = load_preprocessed_experiment(root, 'dff')\n"                        # 9
        )
        report = convert.scan_source(source)
        self.assertEqual(
            [(f.line, f.kind, f.old) for f in report.findings if f.kind != "import"],
            [
                (4, "call", "behapy.fp.downsample"),
                (4, "call", "behapy.fp.load_raw"),
                (5, "call", "behapy.fp.find_disconnects"),
                (6, "call", "behapy.fp.intervals_to_mask"),
                (7, "call", "behapy.fp.normalise"),
                (7, "call", "behapy.fp.reject"),
                (8, "call", "behapy.fp.series_like"),
                (9, "call", "behapy.utils.load_preprocessed_experiment"),
            ],
        )
        # the same names from the modules that define them now
        report = convert.scan_source(
            "from behapy.fp.io import downsample\n"
            "from behapy.fp.rejection import reject\n"
            "a = reject(downsample(raw), intervals)\n"
        )
        self.assertEqual(
            [(f.line, f.kind, f.old) for f in report.findings if f.kind != "import"],
            [(3, "call", "behapy.fp.io.downsample"), (3, "call", "behapy.fp.rejection.reject")],
        )

    def test_the_rows_of_the_template_api(self):
        from behapy.templates import pooling, solvers

        rules = {(r.module, r.name): r for r in convert.TABLE}
        build = "behapy.templates.build_templates(data, events, window, fs=fs, pooling=pooling)"
        scales = "behapy.templates.fit_event_scales(data, events, templates, fs=fs)"
        # the dense functions and the two names that behapy.events held
        for name in ("build_design_matrix", "build_design_matrices", "regress", "regress_levels",
                     "build_templates"):
            self.assertEqual(rules[("behapy.events", name)].new, build)
        for name in ("build_event_design_matrix", "regress_events", "fit_templates"):
            self.assertEqual(rules[("behapy.events", name)].new, scales)
        self.assertEqual(rules[("behapy.templates", "build_templates")].new, build)
        self.assertEqual(rules[("behapy.templates", "fit_templates")].new, scales)
        self.assertEqual(rules[("behapy.templates", "fit_templates")].change, "renamed")
        self.assertEqual(rules[("behapy.templates", "fit_event_scales")].new, scales)
        # a name that behapy.templates re-exported is named with the
        # module that defines it
        moved = [r for r in convert.TABLE if r.module == "behapy.templates" and r.change == "moved"]
        self.assertEqual(len(moved), 12)
        for rule in moved:
            module_name, _, name = rule.new.rpartition(".")
            self.assertIn(module_name, (solvers.__name__, pooling.__name__))
            self.assertEqual(name, rule.name)
            defined = getattr(importlib.import_module(module_name), name)
            self.assertEqual(defined.__module__, module_name, rule.new)
        # no row sends a script to a name or an argument that is gone
        text = " ".join(f"{rule.new} {rule.note}" for rule in convert.TABLE)
        self.assertNotIn("behapy.templates.fit_templates", text)
        self.assertNotIn("window, pooling)", text)
        # a name of the solver modules, imported from them, is no finding
        report = convert.scan_source(
            "from behapy.templates.solvers import fit_event_scales, template_statistics\n"
            "from behapy.templates import pooling, Group, Shrink\n"
            "from behapy import templates\n"
            "a = fit_event_scales(d, e, t)\n"
            "b = pooling.block_statistics(d, e, w)\n"
            "c = templates.solvers.solve_templates(s)\n"
            "d = templates.Group(('subject',))\n"
        )
        self.assertEqual(report.changes, [])

    def test_no_row_names_something_that_is_gone(self):
        from behapy import fp

        text = " ".join(f"{rule.new} {rule.note}" for rule in convert.TABLE)
        for gone in ("joint_settings", "load_preprocess_config(", "behapy.fp.joint_fit "):
            self.assertNotIn(gone, text)
        # a name that the text reaches as behapy.fp.<name> is exported
        for name in set(re.findall(r"behapy\.fp\.([A-Za-z_]\w*)", text)):
            self.assertTrue(
                name in fp.__all__ or isinstance(getattr(fp, name), ModuleType), name
            )

    def test_the_new_forms_exist(self):
        from behapy import config, dataset, events, fp, templates  # noqa: F401

        namespace = {"behapy": behapy}
        for rule in convert.TABLE:
            for form in rule.new.split(" or "):
                if not form:
                    continue
                with self.subTest(name=f"{rule.module}.{rule.name}", new=form):
                    if "Dataset(root)" in form:
                        method = form.split("Dataset(root).")[1].split("(")[0]
                        self.assertTrue(callable(getattr(dataset.Dataset, method)), method)
                        continue
                    # every dotted name of behapy in the form exists
                    for dotted in re.findall(r"behapy(?:\.[A-Za-z_]\w*)+", form):
                        eval(dotted, namespace)
                    if form.startswith("behapy.") and "(" in form:
                        # a call: what is in front of the arguments is callable
                        self.assertTrue(callable(eval(form.split("(")[0], namespace)), form)


def _script_with_every_name():
    """A script that uses every name of the table three times: imported
    by name, imported under an alias, and through a module alias.

    Returns the source and, per kind of import, the line of each use.
    """
    lines = ["import numpy as np"]
    expected = {"plain": {}, "alias": {}, "module": {}}
    aliases = {module: f"m{i}" for i, module in enumerate(OLD_MODULES)}
    for module, alias in aliases.items():
        lines.append(f"import {module} as {alias}")
    for i, rule in enumerate(convert.TABLE):
        key = (rule.module, rule.name)
        lines.append(f"from {rule.module} import {rule.name}")
        lines.append(f"a{i} = {rule.name}(np.pi)")
        expected["plain"][key] = len(lines)
        lines.append(f"from {rule.module} import {rule.name} as alias{i}")
        lines.append(f"b{i} = [alias{i}]")
        expected["alias"][key] = len(lines)
        lines.append(f"c{i} = {aliases[rule.module]}.{rule.name}(")
        expected["module"][key] = len(lines)
        lines.append("    1, 2)")
    return "\n".join(lines) + "\n", expected


class ScanTests(unittest.TestCase):
    def test_every_name_under_each_kind_of_import(self):
        source, expected = _script_with_every_name()
        report = convert.scan_source(source, "all.py")
        self.assertTrue(report.parsed)
        uses = {}
        for f in report.findings:
            if f.kind in ("call", "use"):
                uses.setdefault((f.rule.module, f.rule.name), []).append((f.line, f.kind))
        for rule in convert.TABLE:
            key = (rule.module, rule.name)
            with self.subTest(name=".".join(key)):
                self.assertEqual(
                    sorted(uses[key]),
                    [
                        (expected["plain"][key], "call"),
                        (expected["alias"][key], "use"),
                        (expected["module"][key], "call"),
                    ],
                )
        # every import of behapy is listed, with its line
        imports = [f for f in report.findings if f.kind == "import"]
        self.assertEqual(len(imports), len(OLD_MODULES) + 2 * len(convert.TABLE))
        self.assertEqual(sum(f.rule is not None for f in imports), 2 * len(convert.TABLE))
        for f in report.findings:
            self.assertEqual(f.text, source.splitlines()[f.line - 1].strip())
        # and the text of the report names each use
        text = convert.format_report(
            convert.Conversion(Path("."), False, [], [], [report])
        )
        for rule in convert.TABLE:
            key = (rule.module, rule.name)
            for kind in ("plain", "alias", "module"):
                self.assertRegex(
                    text,
                    rf"line {expected[kind][key]}: (call|use): {rule.module}\.{rule.name} ",
                )
            self.assertIn(rule.note, text)

    def test_forms_of_import(self):
        source = (
            "import behapy\n"                               # 1
            "import behapy.fp\n"                            # 2
            "from behapy import fp as F, pathutils\n"       # 3
            "from behapy.fp import io, normalise\n"         # 4
            "from behapy.events import *\n"                 # 5
            "from behapy.dataset import Dataset\n"          # 6
            "from .fp import load_raw\n"                    # 7: not behapy
            "import other.fp as fp\n"                       # 8: not behapy
            "a = behapy.fp.load_raw(1)\n"                   # 9
            "b = F.preprocess\n"                            # 10
            "c = pathutils.list_recordings('x')\n"          # 11
            "d = io.load_channel(1)\n"                      # 12
            "e = load_events(root)\n"                       # 13: through the star
            "f = fp.load_raw(1)\n"                          # 14: another package
            "g = normalise(frame)\n"                        # 15
            "h = behapy.fp.load_raw(1).attrs\n"             # 16
            "i = F.load_raw.__name__\n"                     # 17
        )
        report = convert.scan_source(source)
        got = [(f.line, f.kind, f.old) for f in report.findings if f.kind != "import"]
        self.assertEqual(
            got,
            [
                (9, "call", "behapy.fp.load_raw"),
                (10, "use", "behapy.fp.preprocess"),
                (11, "call", "behapy.pathutils.list_recordings"),
                (12, "call", "behapy.fp.io.load_channel"),
                (13, "call", "behapy.events.load_events"),
                (15, "call", "behapy.fp.normalise"),
                (16, "call", "behapy.fp.load_raw"),
                (16, "attrs", convert.ATTRS_USE),
                (17, "use", "behapy.fp.load_raw"),
            ],
        )
        imports = [(f.line, f.old, bool(f.rule or f.note)) for f in report.findings
                   if f.kind == "import"]
        self.assertEqual(
            imports,
            [
                (1, "behapy", False),
                (2, "behapy.fp", False),
                (3, "behapy.fp", False),
                (3, "behapy.pathutils", True),
                (4, "behapy.fp.io", False),
                (4, "behapy.fp.normalise", True),
                (5, "behapy.events.*", False),
                (6, "behapy.dataset.Dataset", False),
            ],
        )
        # the places to change: the removed module, the import of
        # normalise, the eight uses and the attrs
        self.assertEqual(len(report.changes), 1 + 1 + 8 + 1)

    def test_a_file_that_does_not_parse_is_searched_as_text(self):
        source = (
            "from behapy.events import load_events, find_events\n"
            "import behapy.utils\n"
            "events = load_events(root\n"
            "print 'no python 3'\n"
            "x = list_preprocessed(root, name) + list_preprocessed(root, other)\n"
        )
        with self.assertRaises(SyntaxError):
            ast.parse(source)
        report = convert.scan_source(source, "broken.py")
        self.assertFalse(report.parsed)
        self.assertIn("SyntaxError", report.error)
        self.assertTrue(all(f.kind == "text" for f in report.findings))
        # the names of the modules that the file imports are searched as
        # words; list_preprocessed is a name of behapy.pathutils, which this
        # file does not import
        self.assertEqual(
            [(f.line, f.old) for f in report.findings],
            [
                (1, "behapy.events"),
                (1, "behapy.events.load_events"),
                (1, "behapy.events.find_events"),
                (2, "behapy.utils"),
                (3, "behapy.events.load_events"),
            ],
        )
        text = convert.format_report(convert.Conversion(Path("."), False, [], [], [report]))
        self.assertIn("searched as text, it does not parse as Python", text)
        # with its module imported, the name is found
        for line in ("from behapy.pathutils import list_preprocessed", "import behapy",
                     "from behapy import pathutils"):
            report = convert.scan_source(source.replace("import behapy.utils", line))
            self.assertEqual(
                [(f.line, f.old) for f in report.findings][-1],
                (5, "behapy.pathutils.list_preprocessed"),
            )
        # a common word is no finding where its module is not imported
        common = (
            "from behapy.dataset import Dataset\n"
            "params.update(detrend=True)\n"
            "print 'no python 3'\n"
        )
        self.assertEqual(
            [(f.line, f.old) for f in convert.scan_source(common).findings],
            [(1, "behapy.dataset")],
        )
        both = convert.scan_source(common.replace("from behapy.dataset import Dataset", "import behapy"))
        self.assertEqual(
            [(f.line, f.old) for f in both.findings],
            [(1, "behapy"), (2, "behapy.config.update"), (2, "behapy.fp.detrend")],
        )
        # a name of two modules is listed for each module that is imported
        twice = (
            "from behapy.events import build_templates\n"
            "from behapy import templates\n"
            "print 'no python 3'\n"
        )
        self.assertEqual(
            [(f.line, f.old) for f in convert.scan_source(twice).findings],
            [
                (1, "behapy.events"),
                (1, "behapy.events.build_templates"),
                (1, "behapy.templates.build_templates"),
                (2, "behapy"),
            ],
        )

    def test_a_name_imported_twice_is_that_of_the_import_before_the_use(self):
        source = (
            "from behapy.events import build_templates, fit_templates\n"   # 1
            "a = build_templates(d, e, w, 'all')\n"                          # 2
            "from behapy.templates import build_templates\n"                # 3
            "b = build_templates(d, e, w, 'all')\n"                          # 4
            "c = fit_templates(d, e, b)\n"                                   # 5
            "def later():\n"                                                 # 6
            "    return two_level_fit(d, e, w, 'all')\n"                     # 7: used before its import
            "from behapy.templates import two_level_fit\n"                  # 8
        )
        report = convert.scan_source(source)
        self.assertEqual(
            [(f.line, f.kind, f.old) for f in report.findings if f.kind != "import"],
            [
                (2, "call", "behapy.events.build_templates"),
                (4, "call", "behapy.templates.build_templates"),
                (5, "call", "behapy.events.fit_templates"),
                (7, "call", "behapy.templates.two_level_fit"),
            ],
        )

    def test_event_id_as_a_column(self):
        source = (
            "import pandas as pd\n"                                          # 1
            "from behapy.dataset import Dataset\n"                           # 2
            "events = Dataset(root).load_events()\n"                         # 3
            "a = events.event_id\n"                                          # 4: attribute
            "b = events['event_id']\n"                                       # 5: subscript
            "c = events[['duration', 'event_id']]\n"                         # 6: in a list
            "d = events.loc[rows, 'event_id']\n"                             # 7: with rows
            "e = events.loc[rows, ['event_id', 'duration']]\n"               # 8
            "events['event_id'] = 'lp'\n"                                    # 9: set
            "f = events.loc[events.event_id.isin(ids), :]\n"                 # 10
            "g = events.query('event_id == \"lp\"')\n"                       # 11: keeps working
            "h = events.groupby('event_id').size()\n"                        # 12: keeps working
            "i = events.index.get_level_values('event_id')\n"                # 13: the new form
            "j = events.reset_index('event_id')\n"                           # 14
            "k = events['duration']\n"                                       # 15
            "m = {'event_id': 1}\n"                                          # 16
            "n = row['event_id'] + other.event_ids\n"                        # 17: found by its form
        )
        report = convert.scan_source(source)
        found = [f for f in report.findings if f.kind == "event_id"]
        self.assertEqual([f.line for f in found], [4, 5, 6, 7, 8, 9, 10, 17])
        for f in found:
            self.assertEqual(f.old, convert.EVENT_ID_COLUMN)
            self.assertIsNone(f.rule)
            self.assertIn("level of the index", f.note)
            self.assertEqual(f.text, source.splitlines()[f.line - 1].strip())
        # they are places to change
        self.assertEqual(len(report.changes), len(found))
        text = convert.format_report(convert.Conversion(Path("."), False, [], [], [report]))
        for f in found:
            self.assertIn(f"line {f.line}: event_id: event_id as a column", text)
        # one paragraph says how they were found and what keeps working
        self.assertEqual(text.count("Lines marked 'event_id'"), 1)
        self.assertIn("found by their form", text)
        self.assertIn('events.query("event_id == ...")', text)
        self.assertIn("8 place(s) to change", text)
        # a script that does not import behapy has none, and no paragraph
        other = convert.scan_source(source.replace("from behapy.dataset import Dataset\n", "\n"))
        self.assertEqual(other.findings, [])
        text = convert.format_report(convert.Conversion(Path("."), False, [], [], [other]))
        self.assertNotIn("Lines marked 'event_id'", text)
        # a file that does not parse is searched as text
        broken = convert.scan_source(source + "print 'no python 3'\n")
        self.assertFalse(broken.parsed)
        self.assertEqual(
            [f.line for f in broken.findings if f.old == convert.EVENT_ID_COLUMN],
            [4, 5, 6, 7, 8, 9, 10, 17],
        )
        self.assertTrue(all(f.kind == "text" for f in broken.findings))

    def test_attrs_and_the_old_stored_columns(self):
        source = (
            "from behapy.dataset import Dataset\n"                           # 1
            "pre = Dataset(root).derivative('dff')\n"                        # 2
            "fs = pre.dff.attrs['fs']\n"                                     # 3: read
            "frame.attrs = {'fs': 10.0}\n"                                   # 4: set
            "a = data[signal, control, 'raw_fit']\n"                         # 5
            "b = data.loc[:, [(signal, signal, 'z')]]\n"                     # 6: in a list
            "c = data[kinds == 'fhp']\n"                                     # 7: compared
            "d = data.loc[:, idx[:, :, ['flp', 'z']]]\n"                     # 8: two names
            "e = data[signal, signal, 'dff']\n"                              # 9: not gone
            "f = data.xs('z', level=2, axis=1)\n"                            # 10: no subscript
            "g = {'z': 1}['z']\n"                                            # 11: by its form
            "h = attrs['fs']\n"                                              # 12: a name
            "i = data[signal, signal, 'g_est']\n"                            # 13
            "j = data.loc[:, (signal, control, 'control_fit')]\n"            # 14
        )
        report = convert.scan_source(source)
        attrs = [f for f in report.findings if f.kind == "attrs"]
        self.assertEqual(
            [(f.line, f.old) for f in attrs],
            [(3, convert.ATTRS_USE), (4, convert.ATTRS_USE)],
        )
        for f in attrs:
            self.assertIsNone(f.rule)
            self.assertIn("behapy keeps nothing in attrs", f.note)
            self.assertEqual(f.text, source.splitlines()[f.line - 1].strip())
        columns = [f for f in report.findings if f.kind == "column"]
        self.assertEqual(
            [(f.line, f.old) for f in columns],
            [
                (5, "the stored column 'raw_fit'"),
                (6, "the stored column 'z'"),
                (7, "the stored column 'fhp'"),
                (8, "the stored column 'flp'"),
                (8, "the stored column 'z'"),
                (11, "the stored column 'z'"),
                (13, "the stored column 'g_est'"),
                (14, "the stored column 'control_fit'"),
            ],
        )
        self.assertEqual(
            columns[0].note,
            "Now 'baseline' for the signal and 'control_baseline' for the control.",
        )
        self.assertEqual(columns[2].note, "Now 'highpass'.")
        self.assertEqual(columns[3].note, "Now 'lowpass'.")
        self.assertIn("z is not stored", columns[1].note)
        self.assertEqual(columns[6].note, "Now 'dff', the dF/F of every method.")
        self.assertIn("fits[signal]['diagnostics']", columns[7].note)
        self.assertEqual(
            sorted(convert.OLD_COLUMNS),
            ["control_fit", "df_diff", "dff_fit", "fhp", "flp", "g_est", "noise",
             "raw_error_fit", "raw_fit", "z"],
        )
        # they are places to change
        self.assertEqual(len(report.changes), len(attrs) + len(columns))
        text = convert.format_report(convert.Conversion(Path("."), False, [], [], [report]))
        self.assertIn("line 3: attrs: attrs of a frame", text)
        self.assertIn("line 5: column: the stored column 'raw_fit'", text)
        self.assertIn("10 place(s) to change", text)
        # one paragraph for each kind says how they were found
        self.assertEqual(text.count("Lines marked 'attrs'"), 1)
        self.assertEqual(text.count("Lines marked 'column'"), 1)
        self.assertEqual(text.count("some may not concern behapy"), 2)
        self.assertNotIn("Lines marked 'event_id'", text)
        # a script that does not import behapy has none, and no paragraph
        other = convert.scan_source(source.replace("from behapy.dataset import Dataset\n", "\n"))
        self.assertEqual(other.findings, [])
        text = convert.format_report(convert.Conversion(Path("."), False, [], [], [other]))
        self.assertNotIn("Lines marked", text)
        # a file that does not parse is searched as text: a line has each
        # name once, and the last name of a key with several
        broken = convert.scan_source(source + "print 'no python 3'\n")
        self.assertFalse(broken.parsed)
        self.assertTrue(all(f.kind == "text" for f in broken.findings))
        self.assertEqual(
            [(f.line, f.old) for f in broken.findings if f.line > 1],
            [
                (3, convert.ATTRS_USE),
                (4, convert.ATTRS_USE),
                (5, "the stored column 'raw_fit'"),
                (6, "the stored column 'z'"),
                (7, "the stored column 'fhp'"),
                (8, "the stored column 'z'"),
                (11, "the stored column 'z'"),
                (13, "the stored column 'g_est'"),
                (14, "the stored column 'control_fit'"),
            ],
        )

    def test_a_script_on_the_old_events_and_template_api(self):
        # every name of the new rows, and event_id as an attribute and
        # as a subscript: each use is listed with its line
        source = (
            "import pandas as pd\n"                                                   # 1
            "from behapy.events import find_events, extract_erts, fixed_window_erts\n"  # 2
            "from behapy.events import per_event_erts\n"                              # 3
            "from behapy import events as E, templates as T\n"                        # 4
            "from behapy.templates import TwoLevelFit, two_level_fit, event_weights\n"  # 5
            "ev = find_events(ev, reference='mag', source=['pel'])\n"                 # 6
            "ev = ev[ev.event_id.isin(['a', 'b'])]\n"                                 # 7
            "erts = extract_erts(data, ev, {'a': (-1, 2)})\n"                         # 8
            "one = fixed_window_erts(data, ev, (-1, 2))\n"                            # 9
            "per = per_event_erts(data, ev, {'a': (-1, 2)})\n"                        # 10
            "tpl = E.build_templates(data, ev, (-1, 2), 'group', ('subject',))\n"     # 11
            "fit = E.fit_templates(data, ev, tpl)\n"                                  # 12
            "ok = fit[fit['event_id'] == 'a']\n"                                      # 13
            "tpl = T.build_templates(data, ev, (-1, 2), 'shrink', penalty='cv')\n"    # 14
            "fit = T.fit_templates(data, ev, tpl, valid=valid)\n"                     # 15
            "both = two_level_fit(data, ev, (-1, 2), 'all')\n"                        # 16
            "assert isinstance(both, TwoLevelFit)\n"                                  # 17
            "ev2, w = event_weights(ev, {'a_x': ('a', x)})\n"                         # 18
            "st = T.template_statistics(data, ev2, (-1, 2), event_scales=w)\n"        # 19
            "sol = T.solve_templates(st, by='recording')\n"                           # 20
            "sc = T.fit_event_scales(data, ev2, sol.templates)\n"                     # 21
            "bl = T.block_statistics(data, ev2, (-1, 2))\n"                           # 22
            "cv = T.BlockCV(bl, 3)\n"                                                 # 23
            "tree = T.tree_from_levels(st.keys, st.id_names, [('subject',)])\n"       # 24
            "lam = T.choose_lambdas(cv, tree)\n"                                      # 25
            "Ap, bp = T.profile_intercept(st.A, st.b, st.yy)[:2]\n"                   # 26
            "beta = T.solve_hierarchy(Ap, bp, tree, lam, col_type).beta\n"            # 27
            "out = T.templates_series(beta, st.keys, st.id_names, types, offsets)\n"  # 28
            "kinds = (T.TemplateStatistics, T.TemplateSolution, T.BlockStatistics)\n"  # 29
        )
        report = convert.scan_source(source, "old.py")
        self.assertTrue(report.parsed)
        got = [(f.line, f.kind, f.old) for f in report.findings if f.kind != "import"]
        E, T = "behapy.events", "behapy.templates"
        self.assertEqual(
            got,
            [
                (6, "call", f"{E}.find_events"),
                (7, "event_id", convert.EVENT_ID_COLUMN),
                (8, "call", f"{E}.extract_erts"),
                (9, "call", f"{E}.fixed_window_erts"),
                (10, "call", f"{E}.per_event_erts"),
                (11, "call", f"{E}.build_templates"),
                (12, "call", f"{E}.fit_templates"),
                (13, "event_id", convert.EVENT_ID_COLUMN),
                (14, "call", f"{T}.build_templates"),
                (15, "call", f"{T}.fit_templates"),
                (16, "call", f"{T}.two_level_fit"),
                (17, "use", f"{T}.TwoLevelFit"),
                (18, "call", f"{T}.event_weights"),
                (19, "call", f"{T}.template_statistics"),
                (20, "call", f"{T}.solve_templates"),
                (21, "call", f"{T}.fit_event_scales"),
                (22, "call", f"{T}.block_statistics"),
                (23, "call", f"{T}.BlockCV"),
                (24, "call", f"{T}.tree_from_levels"),
                (25, "call", f"{T}.choose_lambdas"),
                (26, "call", f"{T}.profile_intercept"),
                (27, "call", f"{T}.solve_hierarchy"),
                (28, "call", f"{T}.templates_series"),
                (29, "use", f"{T}.BlockStatistics"),
                (29, "use", f"{T}.TemplateSolution"),
                (29, "use", f"{T}.TemplateStatistics"),
            ],
        )
        used = {f.old.rpartition(".") [::2] for f in report.findings if f.rule is not None}
        wanted = {(module, name) for module, names in EVENTS_API.items() for name in names}
        self.assertEqual(used, wanted)
        text = convert.format_report(convert.Conversion(Path("."), False, [], [], [report]))
        self.assertIn(
            "line 14: call: behapy.templates.build_templates -> "
            "behapy.templates.build_templates(data, events, window, fs=fs, pooling=pooling) "
            "[new arguments]",
            text,
        )
        self.assertIn(
            "line 12: call: behapy.events.fit_templates -> "
            "behapy.templates.fit_event_scales(data, events, templates, fs=fs) [moved]",
            text,
        )
        self.assertIn(
            "line 22: call: behapy.templates.block_statistics -> "
            "behapy.templates.pooling.block_statistics [moved]",
            text,
        )

    def test_a_script_without_behapy(self):
        report = convert.scan_source("import numpy as np\nload_events = 3\nprint(load_events)\n")
        self.assertEqual(report.findings, [])
        self.assertEqual(report.changes, [])
        # also when it does not parse: the names of the table are common
        # words, and are searched as text only where behapy is imported
        report = convert.scan_source("# preprocess the videos\nprint 'regress'\n")
        self.assertFalse(report.parsed)
        self.assertEqual(report.findings, [])

    def test_a_byte_order_mark_is_not_a_syntax_error(self):
        with tempfile.TemporaryDirectory() as root:
            fn = Path(root) / "bom.py"
            fn.write_bytes(
                b"\xef\xbb\xbffrom behapy.fp import load_raw\nraw = load_raw(root, *names)\n"
            )
            report = convert.scan_script(fn)
        self.assertTrue(report.parsed, report.error)
        self.assertEqual(
            [(f.line, f.kind) for f in report.findings], [(1, "import"), (2, "call")]
        )


class ProjectTests(unittest.TestCase):
    def test_a_dry_run_changes_no_file_and_apply_the_config_and_the_settings(self):
        with tempfile.TemporaryDirectory() as root:
            root = _project(root)
            before = _checksums(root)
            status, text = _run(root)
            self.assertEqual(status, 0)
            self.assertEqual(_checksums(root), before)
            self.assertIn("Dry run: no file was written.", text)
            self.assertIn("files that --apply would write: 3", text)
            status, text = _run(root, "--apply")
            self.assertEqual(status, 0)
            after = _checksums(root)
            self.assertIn("files written: 3", text)
            # the config and its copy; the new settings file, and the old
            # one under its new name; the rejections file, which takes the
            # fixed step of the old one, and its copy; nothing else
            old, new = SETTINGS_STEM + "_joint-settings.json", SETTINGS_STEM + "_preprocess.json"
            self.assertEqual(
                {name for name in set(before) | set(after) if before.get(name) != after.get(name)},
                {
                    "etc/preprocess.json",
                    "etc/preprocess.json.before-convert",
                    old,
                    old + ".before-convert",
                    new,
                    SETTINGS_REJECTIONS,
                    SETTINGS_REJECTIONS + ".before-convert",
                },
            )
            self.assertEqual(after["etc/preprocess.json.before-convert"], before["etc/preprocess.json"])
            self.assertEqual(after[old + ".before-convert"], before[old])
            self.assertEqual(after[SETTINGS_REJECTIONS + ".before-convert"], before[SETTINGS_REJECTIONS])
            self.assertNotIn(old, after)
            self.assertEqual(json.loads((root / "etc/preprocess.json").read_text()), NEW_CONFIG)
            self.assertEqual(json.loads((root / new).read_text()), {})
            self.assertEqual(
                (root / SETTINGS_REJECTIONS).read_text(), "start_time,end_time,step\n0.0,2.0,instrument\n"
            )
            # a second run changes nothing
            for argv in ((root, "--apply"), (root,)):
                status, text = _run(*argv)
                self.assertEqual(status, 0)
                self.assertEqual(_checksums(root), after, argv)
                self.assertIn("needs no change", text)
            self.assertIn("files written: 0", _run(root, "--apply")[1])

    def test_the_report_on_the_scripts_of_a_project(self):
        with tempfile.TemporaryDirectory() as root:
            root = _project(root)
            before = _checksums(root)
            conversion = convert.convert_project(root)
            text = convert.format_report(conversion)
            # every .py file under scripts, and nothing else
            self.assertEqual(
                [r.path.relative_to(root).as_posix() for r in conversion.scripts],
                ["scripts/analyse.py", "scripts/plain.py", "scripts/sub/broken.py"],
            )
            analyse, plain, broken = conversion.scripts
            self.assertEqual(
                [(f.line, f.kind, f.old) for f in analyse.findings],
                [
                    (1, "import", "behapy.fp.load_preprocessed_fibre"),
                    (2, "import", "behapy.pathutils.list_preprocessed"),
                    (3, "call", "behapy.pathutils.list_preprocessed"),
                    (4, "call", "behapy.fp.load_preprocessed_fibre"),
                ],
            )
            self.assertEqual(plain.findings, [])
            self.assertFalse(broken.parsed)
            self.assertIn(f"{root / 'scripts/analyse.py'}: 4 place(s) to change", text)
            self.assertIn(
                "line 4: call: behapy.fp.load_preprocessed_fibre -> "
                "behapy.dataset.Dataset(root).load_preprocessed(rec, name=None) [moved]",
                text,
            )
            self.assertIn("> data = load_preprocessed_fibre(root, 'dff', *r[:5])", text)
            self.assertIn("scripts that need no change:", text)
            self.assertIn("scripts read: 3; with places to change: 2; searched as text: 1", text)
            # the data of the project: its one raw recording has a
            # rejections file, and its derivative is of the old format
            self.assertEqual(conversion.data.raw, 1)
            self.assertIn("raw recordings: 1; without a rejections file: 0", text)
            self.assertIn("derivatives/dff: 1 recording(s), old format", text)
            self.assertIn("derivatives: 1; of the old format: 1", text)
            self.assertEqual(_checksums(root), before)

    def test_scripts_named_on_the_command_line_and_the_report_file(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as out:
            root = _project(root)
            before = _checksums(root)
            report = Path(out) / "report.txt"
            status, text = _run(
                root, "--scripts", root / "scripts/sub", root / "scripts/notes.txt",
                "--report", report,
            )
            self.assertEqual(status, 0)
            self.assertEqual(report.read_text(), text)
            # the folder gives its .py files; a file that is named is read
            # whatever its name, as text if it does not parse
            self.assertIn(f"{root / 'scripts/notes.txt'}: 2 place(s) to change", text)
            self.assertIn(f"{root / 'scripts/sub/broken.py'}", text)
            self.assertNotIn("analyse.py", text)
            self.assertEqual(_checksums(root), before)
            # the report is not written over a script or into the data
            for target in (
                root / "scripts/sub/broken.py",
                root / "rawdata/report.txt",
                root / "derivatives/dff/report.txt",
            ):
                status, message = _refused(
                    root, "--scripts", root / "scripts/sub", "--report", target
                )
                self.assertEqual(status, 2)
                self.assertIn(str(target), message)
            self.assertEqual(_checksums(root), before)

    def test_the_report_replaces_no_file(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as out:
            root = _project(root)
            outside = Path(out) / "script.py"
            outside.write_text("print('a script outside the folders of the report')\n")
            (root / "notes.txt").write_text("notes\n")
            before = _checksums(root)
            existing = (
                root / "etc/preprocess.json",   # a file of etc/
                root / "etc/preprocess.json.old",
                outside,                        # a script that the report does not cover
                root / "notes.txt",             # any other file
                root / "scripts/analyse.py",
            )
            for target in existing:
                for apply in ((), ("--apply",)):
                    with self.subTest(target=target.name, apply=apply):
                        status, message = _refused(root, *apply, "--report", target)
                        self.assertEqual(status, 2)
                        self.assertIn(str(target), message)
                        # nothing changed: the check comes before --apply writes
                        self.assertEqual(_checksums(root), before)
                        self.assertEqual(
                            outside.read_text().splitlines()[0],
                            "print('a script outside the folders of the report')",
                        )
            # a folder, and a file in a folder that does not exist: a
            # message and a status, no traceback
            for target in (root / "etc", Path(out) / "missing" / "report.txt"):
                status, message = _refused(root, "--report", target)
                self.assertEqual(status, 2)
                self.assertIn(str(target), message)
                self.assertNotIn("Traceback", message)
            self.assertEqual(_checksums(root), before)
            # a new file is written, with --apply too
            report = Path(out) / "report.txt"
            status, text = _run(root, "--apply", "--report", report)
            self.assertEqual(status, 0)
            self.assertEqual(report.read_text(), text)

    def test_the_module_runs_as_a_command(self):
        with tempfile.TemporaryDirectory() as root:
            root = _project(root)
            before = _checksums(root)
            done = subprocess.run(
                [sys.executable, "-m", "behapy.convert", str(root)],
                capture_output=True, text=True,
                env={"PYTHONPATH": str(SRC.parent), "PATH": "", "PYTHONDONTWRITEBYTECODE": "1",
                     "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")},
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("scripts read: 3", done.stdout)
            self.assertEqual(_checksums(root), before)


REC = "sub-{0}/ses-a/fp/sub-{0}_ses-a_task-t_run-1_label-{1}"
REJECTIONS = (
    "derivatives/preprocess/sub-{0}/ses-a/"
    "sub-{0}_ses-a_task-t_run-1_label-{1}_rejected-intervals.csv"
)


def _stem(subject, label):
    return f"sub-{subject}_ses-a_task-t_run-1_label-{label}"


def _data_project(root):
    """A project with four raw recordings, two of them with a rejections
    file, and derivatives of each format. The files of samples hold
    text: the checks open none of them."""
    root = Path(root)
    old, new = "{}", json.dumps({"format_version": 2})
    files = {
        # raw: stored per channel, and as one file
        "rawdata/" + REC.format(1, "L") + "_channel-iso.npy": "raw",
        "rawdata/" + REC.format(1, "L") + "_channel-sig.npy": "raw",
        "rawdata/" + REC.format(1, "R") + ".parquet": "raw",
        "rawdata/" + REC.format(1, "R") + ".json": "{}",
        "rawdata/" + REC.format(2, "L") + "_channel-sig.npy": "raw",
        "rawdata/" + REC.format(3, "L") + "_channel-sig.npy": "raw",
        # not recordings: a file in the folder of another subject, a file
        # with another name, the events of a run
        "rawdata/sub-9/ses-a/fp/" + _stem(8, "L") + "_channel-sig.npy": "raw",
        "rawdata/sub-1/ses-a/fp/notes.txt": "notes",
        "rawdata/sub-1/ses-a/sub-1_ses-a_task-t_run-1_events.csv": "onset\n",
        REJECTIONS.format(1, "L"): "start_time,end_time\n",
        REJECTIONS.format(2, "L"): "start_time,end_time\n",
        # a derivative of the old format: a JSON file without the key, a
        # parquet file without a JSON file, a JSON file without a parquet file
        "derivatives/old/" + REC.format(1, "L") + ".parquet": "stored",
        "derivatives/old/" + REC.format(1, "L") + ".json": old,
        "derivatives/old/" + REC.format(1, "R") + ".parquet": "stored",
        "derivatives/old/" + REC.format(2, "L") + ".json": old,
        # of the format of this version
        "derivatives/new/" + REC.format(1, "L") + ".parquet": "stored",
        "derivatives/new/" + REC.format(1, "L") + ".json": new,
        "derivatives/new/" + REC.format(3, "L") + ".parquet": "stored",
        "derivatives/new/" + REC.format(3, "L") + ".json": new,
        # with both, which counts as old; one JSON file is not JSON
        "derivatives/mixed/" + REC.format(1, "L") + ".parquet": "stored",
        "derivatives/mixed/" + REC.format(1, "L") + ".json": new,
        "derivatives/mixed/" + REC.format(2, "L") + ".parquet": "stored",
        "derivatives/mixed/" + REC.format(2, "L") + ".json": "not json",
        # of a later version
        "derivatives/later/" + REC.format(2, "L") + ".parquet": "stored",
        "derivatives/later/" + REC.format(2, "L") + ".json": json.dumps({"format_version": 3}),
        # the folder of another tool
        "derivatives/other-tool/sub-1/ses-a/anat/image.parquet": "other",
    }
    for name, content in files.items():
        fn = root / name
        fn.parent.mkdir(parents=True, exist_ok=True)
        fn.write_text(content)
    return root


class DataCheckTests(unittest.TestCase):
    def test_the_recordings_and_the_derivatives_of_a_project(self):
        with tempfile.TemporaryDirectory() as root:
            root = _data_project(root)
            before = _checksums(root)
            check = convert.check_data(root)
            self.assertEqual((check.raw, check.raw_without_rejections), (4, 2))
            self.assertEqual(
                [
                    (d.name, d.recordings, d.old, d.current, d.later, d.format)
                    for d in check.derivatives
                ],
                [
                    ("later", 1, 0, 0, 1, "later"),
                    ("mixed", 2, 1, 1, 0, "old"),
                    ("new", 2, 0, 2, 0, "current"),
                    ("old", 2, 3, 0, 0, "old"),
                ],
            )
            self.assertEqual(
                check.preprocessed_without_rejections,
                {_stem(1, "R"): ["old"], _stem(3, "L"): ["new"]},
            )
            status, text = _run(root)
            self.assertEqual(status, 0)
            for line in (
                "Data of the project (read only)",
                "  raw recordings: 4; without a rejections file: 2",
                "  derivatives/later: 1 recording(s), the format of a later version of behapy",
                "  derivatives/mixed: 2 recording(s), old format (1 of the old format, "
                "1 of format 2, 0 of a later one)",
                "  derivatives/new: 2 recording(s), format 2",
                "  derivatives/old: 2 recording(s), old format",
                "  recordings with preprocessed data and no rejections file: 2",
                f"    {_stem(1, 'R')} (in old)",
                f"    {_stem(3, 'L')} (in new)",
                "  derivatives: 4; of the old format: 2",
            ):
                self.assertIn(line + "\n", text)
            # what the old format means, once
            self.assertEqual(text.count("OldFormatError"), 1)
            for part in ("It is left as it is", "the version that wrote it reads it",
                         "preprocess writes nothing into its folder",
                         "another derivative name"):
                self.assertIn(part, text)
            self.assertNotIn("other-tool", text)
            self.assertNotIn("derivatives/preprocess:", text)
            # nothing was written, with --apply either
            self.assertEqual(_checksums(root), before)
            self.assertEqual(_run(root, "--apply")[0], 0)
            self.assertEqual(_checksums(root), before)

    def test_the_checks_are_those_of_the_dataset(self):
        from behapy.dataset import FORMAT_VERSION, Dataset

        self.assertEqual(convert.CURRENT_FORMAT, FORMAT_VERSION)
        with tempfile.TemporaryDirectory() as root:
            root = _data_project(root)
            check = convert.check_data(root)
            dataset = Dataset(root)
            recordings = dataset.recordings()
            self.assertEqual(check.raw, len(recordings))
            self.assertEqual(
                check.raw_without_rejections,
                sum(not dataset.rejections_path(rec).exists() for rec in recordings),
            )
            self.assertEqual([d.name for d in check.derivatives], dataset.derivatives())
            for derivative in check.derivatives:
                with self.subTest(derivative=derivative.name):
                    stored = dataset.preprocessed(derivative.name)
                    self.assertEqual(derivative.recordings, len(stored))
                    self.assertEqual(
                        derivative.without_rejections,
                        [rec.stem for rec in stored
                         if not dataset.rejections_path(rec).exists()],
                    )
                    if derivative.format == "later":
                        with self.assertRaisesRegex(ValueError, "a later version"):
                            dataset._old_format_file(derivative.name)
                    else:
                        self.assertEqual(
                            dataset._old_format_file(derivative.name) is not None,
                            derivative.format == "old",
                        )

    def test_a_project_without_data(self):
        with tempfile.TemporaryDirectory() as root:
            check = convert.check_data(root)
            self.assertEqual((check.raw, check.raw_without_rejections), (0, 0))
            self.assertEqual(check.derivatives, [])
            status, text = _run(root)
            self.assertEqual(status, 0)
            self.assertIn("  raw recordings: 0; without a rejections file: 0\n", text)
            self.assertIn("  No derivative with preprocessed data under derivatives/.\n", text)
            self.assertNotIn("OldFormatError", text)
            self.assertNotIn("preprocess leaves", text)
            self.assertEqual(list(Path(root).iterdir()), [])
            # a derivative of this version only: nothing about the old format
            (Path(root) / "derivatives/new/sub-1/ses-a/fp").mkdir(parents=True)
            stem = Path(root) / "derivatives/new" / REC.format(1, "L")
            stem.with_name(stem.name + ".parquet").write_text("stored")
            stem.with_name(stem.name + ".json").write_text('{"format_version": 2}')
            text = _run(root)[1]
            self.assertIn("  derivatives/new: 1 recording(s), format 2\n", text)
            self.assertNotIn("OldFormatError", text)
            self.assertIn("  recordings with preprocessed data and no rejections file: 1\n", text)


class RewriteTests(unittest.TestCase):
    def test_the_first_state_of_a_file_is_kept(self):
        with tempfile.TemporaryDirectory() as root:
            fn = Path(root) / "preprocess.json"
            backup = Path(root) / "preprocess.json.before-convert"
            fn.write_text("first")
            # the same content: nothing is written, and no copy is made
            self.assertFalse(convert.rewrite_file(fn, "first"))
            self.assertEqual(sorted(p.name for p in Path(root).iterdir()), ["preprocess.json"])
            # the copy is made before the file is rewritten
            self.assertTrue(convert.rewrite_file(fn, "second"))
            self.assertEqual(fn.read_text(), "second")
            self.assertEqual(backup.read_text(), "first")
            # a second run changes nothing
            state = _checksums(root)
            self.assertFalse(convert.rewrite_file(fn, "second"))
            self.assertEqual(_checksums(root), state)
            # an existing copy is never overwritten
            self.assertTrue(convert.rewrite_file(fn, "third"))
            self.assertEqual(fn.read_text(), "third")
            self.assertEqual(backup.read_text(), "first")
            self.assertEqual(
                sorted(p.name for p in Path(root).iterdir()),
                ["preprocess.json", "preprocess.json.before-convert"],
            )

    def test_copies_made_by_hand_and_other_files_of_etc_are_not_touched(self):
        with tempfile.TemporaryDirectory() as root:
            root = _project(root)
            others = {
                "etc/preprocess.json.old": "{}",
                "etc/preprocess.json.fixedjoint": json.dumps(OLD_CONFIG),
                "etc/archive/preprocess.json": json.dumps(OLD_CONFIG),
                "etc/other.json": '{"joint": {"window_length": 60}}',
            }
            for name, text in others.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            self.assertEqual(_run(root, "--apply")[0], 0)
            for name, text in others.items():
                self.assertEqual((root / name).read_text(), text, name)

    def test_an_existing_copy_of_the_config_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            root = _project(root)
            backup = root / "etc/preprocess.json.before-convert"
            backup.write_text("the first state")
            self.assertEqual(_run(root, "--apply")[0], 0)
            self.assertEqual(backup.read_text(), "the first state")
            self.assertEqual(json.loads((root / "etc/preprocess.json").read_text()), NEW_CONFIG)

    def test_line_ends(self):
        # a file with CRLF line ends is rewritten with LF, and its copy
        # keeps its bytes
        with tempfile.TemporaryDirectory() as root:
            root = _project(root)
            first = json.dumps(OLD_CONFIG, indent=4).replace("\n", "\r\n").encode()
            (root / "etc/preprocess.json").write_bytes(first)
            self.assertEqual(_run(root, "--apply")[0], 0)
            self.assertEqual((root / "etc/preprocess.json.before-convert").read_bytes(), first)
            written = (root / "etc/preprocess.json").read_bytes()
            self.assertNotIn(b"\r", written)
            self.assertEqual(json.loads(written), NEW_CONFIG)


class ConfigConversionTests(unittest.TestCase):
    def test_the_keys_of_the_converter_are_those_of_the_config(self):
        # convert.py cannot import behapy.config and stay on the standard
        # library, so it states the keys of the dict form itself
        from behapy import fp
        from behapy.config import PreprocessConfig

        form = PreprocessConfig().to_dict()
        self.assertEqual(list(convert.CONFIG_KEYS), list(form))
        for key, keys in convert.CONFIG_KEYS.items():
            if isinstance(form[key], dict):
                self.assertEqual(list(keys), list(form[key]), key)
            else:
                self.assertIsNone(keys, key)
        self.assertEqual(list(convert.METHOD_NAMES), list(fp.METHODS))
        self.assertEqual(
            list(convert.METHODS_WITHOUT_CONTROL),
            [name for name, m in fp.METHODS.items() if not m.needs_control],
        )
        # no removed option is a current one
        for section, keys in convert.REMOVED_KEYS.items():
            self.assertFalse(set(keys) & set(convert.CONFIG_KEYS.get(section) or ()), section)
        self.assertFalse(set(convert.REMOVED_SECTIONS) & set(convert.CONFIG_KEYS))

    def test_removed_keys_and_sections_are_dropped_and_listed(self):
        config, notes, problems = convert.convert_config(OLD_CONFIG)
        self.assertEqual(config, NEW_CONFIG)
        # everything else stays, in the order of the file, with the
        # factor at the place of its section
        self.assertEqual(list(config), ["downsample_factor", "normalisation", "detrend", "joint"])
        self.assertEqual(problems, [])
        text = "\n".join(notes)
        # each key and section that is dropped, with the value it held
        for held in (
            "'detrend.numtaps', which held 501",
            "'debleach.fit_points', which held \"min\"",
            "'debleach.step', which held 20",
            "'sequential.fit_signal_limit', which held true",
            "'joint.window_length', which held 60",
            "'joint.method', which held \"least_squares\"",
            "the section 'smooth', which held {\"numtaps\": 301}",
            "the section 'debleach' (the method has no settings)",
            "the section 'sequential' (the method has no settings)",
            "'downsample.factor' is now 'downsample_factor' (16)",
        ):
            self.assertIn(held, text)
        self.assertEqual(len(notes), 10)
        # and its note
        self.assertIn("the high-pass filter is set by 'detrend.hp_numtaps'", text)
        self.assertIn("the fit now uses all samples", text)
        # the dict that was given is not changed, and a second conversion
        # changes nothing
        self.assertIn("smooth", OLD_CONFIG)
        self.assertEqual(convert.convert_config(config), (config, [], []))

    def test_every_removed_option_is_dropped(self):
        stored = {
            **{section: {key: 1 for key in keys} for section, keys in convert.REMOVED_KEYS.items()},
            **{section: {"x": 1} for section in convert.REMOVED_SECTIONS},
        }
        config, notes, problems = convert.convert_config(stored)
        self.assertEqual(config, {"joint": {}, "detrend": {}})
        self.assertEqual(problems, [])
        dropped = sum(map(len, convert.REMOVED_KEYS.values())) + len(convert.REMOVED_SECTIONS)
        self.assertEqual(len(notes), dropped + 2)   # and the two sections without settings

    def test_what_cannot_be_mapped_is_left_and_reported(self):
        # the two method names of one project file, and keys that are
        # neither current nor removed
        stored = {
            "downsample": {"factor": 64, "method": "fir"},
            "normalisation": {"raw": "fit", "isosbestic": "joint", "ratiometric": "ratio",
                              "isobestic": "joint"},
            "detrend": {"hp_cutof": 0.1},
            "sequential": {"robust": True, "step": 20},
            "joint": 3,
            "colour": "red",
        }
        config, notes, problems = convert.convert_config(stored)
        self.assertEqual(
            config,
            {
                "downsample_factor": 64,
                "downsample": {"method": "fir"},
                "normalisation": stored["normalisation"],
                "detrend": {"hp_cutof": 0.1},
                "sequential": {"robust": True},
                "joint": 3,
                "colour": "red",
            },
        )
        text = "\n".join(problems)
        for named in (
            "'normalisation.raw' is \"fit\", which is not a normalisation method",
            "'normalisation.ratiometric' is \"ratio\", which is not a normalisation method",
            "the converter guesses none",
            "'normalisation.isobestic'",
            "'detrend.hp_cutof' (0.1)",
            "the section 'sequential' holds {\"robust\": true}",
            "the section 'downsample' holds {\"method\": \"fir\"}",
            "'joint' holds 3",
            "'colour' (\"red\")",
        ):
            self.assertIn(named, text)
        self.assertEqual(len(problems), 8)
        # a method that needs a control is no method for a signal without one
        _, _, problems = convert.convert_config({"normalisation": {"raw": "joint"}})
        self.assertIn("needs a control channel", problems[0])
        # what is not a JSON object is left as it is
        self.assertEqual(convert.convert_config([1])[0], [1])
        self.assertTrue(convert.convert_config([1])[2])

    def test_fixed_steps_leave_the_config(self):
        # fixed steps are no longer a setting: their times become rejected
        # intervals marked "instrument" (convert_project), and the config
        # loses them, whatever they held
        from behapy.config import PreprocessConfig

        for held, note in (
            ([300.0, 1200], "moved: 'joint.fixed_steps' held [300.0, 1200]"),
            ([], "dropped: 'joint.fixed_steps', which held []"),
            (None, "dropped: 'joint.fixed_steps', which held null"),
        ):
            with self.subTest(held=held):
                stored = {"joint": {"fixed_steps": held, "n_starts": 4}}
                with self.assertRaisesRegex(ValueError, "joint.fixed_steps.*behapy convert"):
                    PreprocessConfig.from_dict(stored)
                config, notes, problems = convert.convert_config(stored)
                self.assertEqual(config, {"joint": {"n_starts": 4}})
                self.assertEqual(problems, [])
                self.assertEqual(len(notes), 1)
                self.assertIn(note, notes[0])
                self.assertEqual(PreprocessConfig.from_dict(config).joint.n_starts, 4)
                # the dict that was given is not changed; a second run changes nothing
                self.assertEqual(stored["joint"]["fixed_steps"], held)
                self.assertEqual(convert.convert_config(config), (config, [], []))
        # with removed keys in the same section
        config, notes, _ = convert.convert_config(
            {"joint": {"window_length": 60, "fixed_steps": None}}
        )
        self.assertEqual(config, {"joint": {}})
        self.assertEqual(len(notes), 2)
        # what is no list of times is left, and the config does not load
        for held in ("300", [300.0, "x"], [True], [float("nan")]):
            with self.subTest(held=held):
                config, notes, problems = convert.convert_config({"joint": {"fixed_steps": held}})
                self.assertEqual(config, {"joint": {"fixed_steps": held}})
                self.assertEqual(len(problems), 1)
                self.assertIn("which is not a list of times", problems[0])
        # null elsewhere is left to the loading: reference_window takes it
        self.assertEqual(
            convert.convert_config({"joint": {"reference_window": None}})[1], []
        )

    def test_a_converted_file_loads_and_an_unconverted_one_names_the_converter(self):
        from behapy.config import PreprocessConfig
        from behapy.dataset import Dataset

        with tempfile.TemporaryDirectory() as root:
            root = _project(root)
            with self.assertRaisesRegex(ValueError, "downsample") as caught:
                Dataset(root).load_config()
            self.assertIn("behapy convert", str(caught.exception))
            self.assertIn(str(root / "etc/preprocess.json"), str(caught.exception))
            self.assertEqual(_run(root, "--apply")[0], 0)
            with self.assertNoLogs(level="WARNING"):
                loaded = Dataset(root).load_config()
            self.assertEqual(loaded, PreprocessConfig.from_dict(NEW_CONFIG))
            self.assertEqual(loaded.downsample_factor, 16)
            self.assertEqual(loaded.joint.n_starts, 8)
            self.assertEqual(loaded.detrend.hp_cutoff, 0.1)

    def test_a_config_with_something_unmapped_is_reported_and_does_not_load(self):
        from behapy.dataset import Dataset

        with tempfile.TemporaryDirectory() as root:
            root = _project(root)
            stored = {**OLD_CONFIG, "normalisation": {"raw": "fit", "ratiometric": "ratio"}}
            (root / "etc/preprocess.json").write_text(json.dumps(stored))
            status, text = _run(root, "--apply")
            self.assertEqual(status, 0)
            # both names are reported, and that the file does not load
            self.assertIn("NOT CONVERTED: 'normalisation.raw' is \"fit\"", text)
            self.assertIn("NOT CONVERTED: 'normalisation.ratiometric' is \"ratio\"", text)
            self.assertIn("The config does not load until this is set by hand", text)
            self.assertIn("files with something that is not converted: 1", text)
            # the rest is converted, and the two names are left
            written = json.loads((root / "etc/preprocess.json").read_text())
            self.assertEqual(written["normalisation"], stored["normalisation"])
            self.assertEqual(written["downsample_factor"], 16)
            with self.assertRaisesRegex(ValueError, "normalisation.raw"):
                Dataset(root).load_config()
            # set by hand, it loads
            written["normalisation"] = {"raw": "debleach", "ratiometric": "joint"}
            (root / "etc/preprocess.json").write_text(json.dumps(written))
            self.assertEqual(Dataset(root).load_config().normalisation["raw"], "debleach")

    def test_the_report_says_what_earlier_versions_do(self):
        with tempfile.TemporaryDirectory() as root:
            root = _project(root)
            text = _run(root)[1]
            self.assertEqual(text.count("Earlier versions of behapy read"), 1)
            self.assertIn("64 for the factor", text)
            # a file that is not JSON is reported and left
            (root / "etc/preprocess.json").write_text("{not json")
            before = _checksums(root)
            status, text = _run(root, "--apply")
            self.assertEqual(status, 0)
            self.assertIn("cannot be read as JSON", text)
            self.assertEqual(
                {n for n in before if before[n] != _checksums(root).get(n)},
                {SETTINGS_STEM + "_joint-settings.json", SETTINGS_REJECTIONS},
            )


class SettingsConversionTests(unittest.TestCase):
    OLD = Path(SETTINGS_STEM + "_joint-settings.json")
    NEW = Path(SETTINGS_STEM + "_preprocess.json")

    def test_the_new_file_holds_the_old_one_under_joint(self):
        from behapy.dataset import Dataset, RecordingId

        with tempfile.TemporaryDirectory() as root:
            root = _project(root)
            first = '{"reference_window": [300, 900], "fixed_steps": [1.0, 2.5], "comment": "x"}'
            (root / self.OLD).write_text(first)
            status, text = _run(root, "--apply")
            self.assertEqual(status, 0)
            self.assertEqual(
                json.loads((root / self.NEW).read_text()),
                {"joint": {"reference_window": [300, 900]}},
            )
            # the fixed steps are rejected intervals marked "instrument"
            self.assertEqual(
                (root / SETTINGS_REJECTIONS).read_text(),
                "start_time,end_time,step\n0.0,2.0,instrument\n1.5,3.5,instrument\n",
            )
            self.assertIn("moved: 'fixed_steps' held [1.0, 2.5]", text)
            # the old file is kept under its new name, and the key that
            # the old code ignored is dropped and listed
            self.assertFalse((root / self.OLD).exists())
            self.assertEqual(
                (root / (str(self.OLD) + convert.BACKUP_SUFFIX)).read_text(), first
            )
            self.assertIn("dropped: 'comment', which held \"x\"", text)
            # it is the settings file of the recording
            dataset = Dataset(root)
            rec = RecordingId("1", "a", "t", "1", "L")
            self.assertEqual(dataset.overrides_path(rec), root / self.NEW)
            self.assertEqual(
                dataset.load_overrides(rec),
                {"joint": {"reference_window": [300.0, 900.0]}},
            )
            self.assertEqual(
                sorted(dataset.load_rejections(rec)),
                [Interval(0.0, 2.0, "instrument"), Interval(1.5, 3.5, "instrument")],
            )

    def test_no_fixed_steps_are_dropped(self):
        from behapy.dataset import Dataset, RecordingId

        with tempfile.TemporaryDirectory() as root:
            root = _project(root)
            first = '{"reference_window": null, "fixed_steps": null}'
            (root / self.OLD).write_text(first)
            status, text = _run(root, "--apply")
            self.assertEqual(status, 0)
            self.assertEqual(
                json.loads((root / self.NEW).read_text()), {"joint": {"reference_window": None}}
            )
            self.assertIn("dropped: 'fixed_steps', which held null", text)
            rec = RecordingId("1", "a", "t", "1", "L")
            self.assertEqual(
                Dataset(root).load_overrides(rec), {"joint": {"reference_window": None}}
            )
            # the rejections file is left
            self.assertEqual((root / SETTINGS_REJECTIONS).read_text(), "start_time,end_time\n")
            # a second run changes nothing
            before = _checksums(root)
            self.assertEqual(_run(root, "--apply")[0], 0)
            self.assertEqual(_checksums(root), before)

    def test_an_existing_new_file_or_copy_is_left_as_it_is(self):
        for existing in (self.NEW, Path(str(self.OLD) + convert.BACKUP_SUFFIX)):
            with self.subTest(existing=existing.name), tempfile.TemporaryDirectory() as root:
                root = _project(root)
                (root / existing).write_text('{"joint": {"n_starts": 4}}')
                before = _checksums(root)
                status, text = _run(root, "--apply")
                self.assertEqual(status, 0)
                after = _checksums(root)
                # nothing is written or renamed for the recording
                self.assertEqual(
                    {n for n in set(before) | set(after) if before.get(n) != after.get(n)},
                    {"etc/preprocess.json", "etc/preprocess.json.before-convert"},
                )
                self.assertIn(f"NOT CONVERTED: {existing.name} exists already", text)

    def test_a_file_that_is_no_json_object_is_left(self):
        for content in ("[1, 2]", "{broken"):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as root:
                root = _project(root)
                (root / self.OLD).write_text(content)
                status, text = _run(root, "--apply")
                self.assertEqual(status, 0)
                self.assertEqual((root / self.OLD).read_text(), content)
                self.assertFalse((root / self.NEW).exists())
                self.assertIn("NOT CONVERTED", text)

    def test_no_settings_file_no_change(self):
        with tempfile.TemporaryDirectory() as root:
            root = _project(root)
            (root / self.OLD).unlink()
            text = _run(root)[1]
            self.assertIn("No settings file of an earlier version", text)
            self.assertIn("files that --apply would write: 1", text)


class FixedStepTests(unittest.TestCase):
    """Fixed steps of the joint fit become rejected intervals marked "instrument"."""

    STEM = "sub-{0}_ses-a_task-t_run-1_label-L"
    PRE = "derivatives/preprocess/sub-{0}/ses-a/" + STEM

    def _project(self, root):
        """Three recordings: the first with rejections, the second with
        rejections and fixed steps of its own in a settings file of an
        earlier version, the third with fixed steps of its own in a
        settings file of this version and no rejections; the project has
        fixed steps at 600 and 1500 s."""
        root = Path(root)
        files = {
            "etc/preprocess.json": json.dumps({"joint": {"fixed_steps": [600.0, 1500], "n_starts": 4}}),
            self.PRE.format(1) + "_rejected-intervals.csv": "start_time,end_time\n590.0,610.0\n100.0,120.5\n",
            self.PRE.format(2) + "_rejected-intervals.csv": "start_time,end_time\n",
            self.PRE.format(2) + "_joint-settings.json": '{"reference_window": [300, 900], "fixed_steps": [42.0]}',
            self.PRE.format(3) + "_preprocess.json": '{"joint": {"fixed_steps": [7.5], "n_starts": 2}}',
        }
        for sub in (1, 2, 3, 4):
            files[f"rawdata/sub-{sub}/ses-a/fp/{self.STEM.format(sub)}_channel-iso.npy"] = "raw"
        for name, text in files.items():
            fn = root / name
            fn.parent.mkdir(parents=True, exist_ok=True)
            fn.write_text(text)
        return root

    def test_the_times_of_a_recording_or_of_the_project_are_rejected(self):
        from behapy.dataset import Dataset, RecordingId

        with tempfile.TemporaryDirectory() as root:
            root = self._project(root)
            status, text = _run(root, "--apply")
            self.assertEqual(status, 0)
            dataset = Dataset(root)
            rec = [RecordingId(str(sub), "a", "t", "1", "L") for sub in (1, 2, 3)]
            # the project's: the interval that holds 600 s is marked, and
            # 1500 s gets an interval of its own
            self.assertEqual(
                sorted(dataset.load_rejections(rec[0])),
                [Interval(100.0, 120.5), Interval(590.0, 610.0, "instrument"),
                 Interval(1499.0, 1501.0, "instrument")],
            )
            self.assertEqual(
                (root / (self.PRE.format(1) + "_rejected-intervals.csv")).read_text(),
                "start_time,end_time,step\n100.0,120.5,\n590.0,610.0,instrument\n"
                "1499.0,1501.0,instrument\n",
            )
            # its own replace those of the project
            self.assertEqual(
                sorted(dataset.load_rejections(rec[1])), [Interval(41.0, 43.0, "instrument")]
            )
            self.assertEqual(dataset.load_overrides(rec[1]), {"joint": {"reference_window": [300.0, 900.0]}})
            # a settings file of this version is rewritten without them
            self.assertEqual(dataset.load_overrides(rec[2]), {"joint": {"n_starts": 2}})
            self.assertEqual(
                (root / (self.PRE.format(3) + "_preprocess.json.before-convert")).read_text(),
                '{"joint": {"fixed_steps": [7.5], "n_starts": 2}}',
            )
            self.assertEqual(dataset.load_config().joint.n_starts, 4)
            # what has no rejections file is in the report
            self.assertIn("reject 6.5 to 8.5 s and mark each interval 'instrument'", text)
            self.assertIn(
                "1 raw recording(s) have no rejections file, so the fixed steps of the "
                "project are not moved for them", text,
            )
            self.assertIn("reject 599.0 to 601.0 s, 1499.0 to 1501.0 s", text)
            self.assertIn("files written: 5", text)
            # a second run changes nothing
            before = _checksums(root)
            self.assertIn("files written: 0", _run(root, "--apply")[1])
            self.assertEqual(_checksums(root), before)

    def test_a_run_that_stops_halfway_ends_as_one_that_does_not(self):
        with tempfile.TemporaryDirectory() as root:
            root = self._project(root)
            self.assertEqual(_run(root, "--apply")[0], 0)
            whole = _checksums(root)
        rewrite = convert.rewrite_file
        # it stops before the config, or before the settings of the third
        # recording, after the settings of the earlier version
        for stop in ("preprocess.json", self.STEM.format(3) + "_preprocess.json"):
            def stopping(path, text):
                if Path(path).name == stop:
                    raise RuntimeError("stopped")
                return rewrite(path, text)

            with self.subTest(stop=stop), tempfile.TemporaryDirectory() as root:
                root = self._project(root)
                with mock.patch.object(convert, "rewrite_file", stopping):
                    with self.assertRaisesRegex(RuntimeError, "stopped"):
                        _run(root, "--apply")
                text = _run(root, "--apply")[1]
                self.assertEqual(_checksums(root), whole)
                self.assertNotIn("added:", text)
                self.assertNotIn("marked:", text)

    def test_a_rejections_file_that_cannot_be_read_is_left(self):
        for content in ("a,b\n1,2\n", "start_time,end_time\n1.0,x\n"):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as root:
                root = self._project(root)
                fn = root / (self.PRE.format(1) + "_rejected-intervals.csv")
                fn.write_text(content)
                status, text = _run(root, "--apply")
                self.assertEqual(status, 0)
                self.assertEqual(fn.read_text(), content)
                self.assertIn(
                    "the fixed steps of the project are not moved: reject 599.0 to 601.0 s, "
                    "1499.0 to 1501.0 s and mark each interval 'instrument' by hand", text,
                )
                self.assertIn("files with something that is not converted: 1", text)

    def test_a_kept_interval_that_holds_a_fixed_step_becomes_instrument(self):
        with tempfile.TemporaryDirectory() as root:
            root = self._project(root)
            fn = root / (self.PRE.format(1) + "_rejected-intervals.csv")
            fn.write_text("start_time,end_time,step\n590.0,610.0,keep\n")
            text = _run(root, "--apply")[1]
            self.assertEqual(
                fn.read_text(),
                "start_time,end_time,step\n590.0,610.0,instrument\n1499.0,1501.0,instrument\n",
            )
            self.assertIn("its step is now 'instrument' (it was 'keep')", text)


class ImportTests(unittest.TestCase):
    def test_the_module_needs_the_standard_library_only(self):
        code = (
            "import sys\n"
            "before = set(sys.modules)\n"
            "import behapy.convert\n"
            "new = {m.split('.')[0] for m in set(sys.modules) - before}\n"
            "print(sorted(new - set(sys.stdlib_module_names)))\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, check=True,
            env={"PYTHONPATH": str(SRC.parent), "PATH": "", "PYTHONDONTWRITEBYTECODE": "1",
                 "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")},
        )
        self.assertEqual(done.stdout.strip(), "['behapy']")

    def test_it_opens_no_file_for_writing_but_the_report(self):
        # the only writes of the module: the copy and the new content of the
        # config (rewrite_file), a new settings file and the new name of the
        # old one (convert_project), and the report, which replaces no file
        tree = ast.parse((SRC / "convert.py").read_text())
        writers = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Attribute) and inner.attr in (
                        "write_text", "write_bytes", "copy2", "copy", "open", "unlink",
                        "rename", "replace", "mkdir",
                    ):
                        writers.append((node.name, inner.attr))
                    if isinstance(inner, ast.Name) and inner.id == "open":
                        writers.append((node.name, "open"))
        self.assertEqual(
            sorted(set(writers)),
            [
                ("convert_project", "rename"),
                ("convert_project", "write_text"),
                ("rewrite_file", "copy2"),
                ("rewrite_file", "write_text"),
                ("run", "open"),
            ],
        )
        source = (SRC / "convert.py").read_text()
        # the report is opened so that an existing file makes the call fail
        self.assertIn('open(args.report, "x"', source)


if __name__ == "__main__":
    unittest.main()
