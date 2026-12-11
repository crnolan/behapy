"""The ``behapy`` command (``behapy.console``)."""

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from intervaltree import IntervalTree

import behapy
from behapy import console
from behapy.dataset import Dataset, RecordingId

SRC = Path(behapy.__file__).parent
REPO = Path(__file__).resolve().parents[1]
FS = 10.0
REC = RecordingId("s1", "a", "t", "1", "L")
SUBCOMMANDS = ("desktop", "dashboard", "view", "preprocess", "import", "tdt2bids",
               "medpc2csv", "convert")


def _project(root, recordings=(REC,), config=None):
    """A project of synthetic recordings with rejections files; its Dataset."""
    dataset = Dataset(root)
    for i, rec in enumerate(recordings):
        rng = np.random.default_rng(i)
        t = np.arange(int(200 * FS)) / FS
        fn = dataset.raw_path(rec)
        fn.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "sig": 60 * (1 + 0.4 * np.exp(-t / 300)) * (1 + 0.01 * rng.standard_normal(t.size)),
                "ctl": 80 * (1 + 0.2 * np.exp(-t / 400)) * (1 + 0.01 * rng.standard_normal(t.size)),
            },
            index=pd.Index(pd.to_timedelta(t, unit="s"), name="time"),
        ).to_parquet(fn)
        with open(fn.with_suffix(".json"), "w") as f:
            json.dump(
                {"fs": FS, "types": {"sig": "signal", "ctl": "isosbestic"},
                 "references": {"sig": "ctl", "ctl": None}},
                f,
            )
        dataset.save_rejections(rec, IntervalTree.from_tuples([(50.0, 53.0)]))
    (Path(root) / "etc").mkdir(exist_ok=True)
    with open(Path(root) / "etc" / "preprocess.json", "w") as f:
        json.dump(
            config or {"downsample_factor": 1, "normalisation": {"isosbestic": "sequential"}},
            f,
        )
    return dataset


def _main(*argv):
    """Run the command in this process: (status, stdout, stderr).

    The status of an error of the arguments, which argparse raises as
    SystemExit, is returned as well.
    """
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            status = console.main([str(a) for a in argv])
        except SystemExit as e:
            status = e.code
    return status, out.getvalue(), err.getvalue()


MPC = """File: example
Start Date: 01/02/24
End Date: 01/02/24
Subject: {subject}
Experiment: {experiment}
Group: 1
Box: 1
Start Time: 10:00:00
End Time: 10:30:00
MSN: example
T:
     0:        1.000        2.500        4.000
E:
     0:        1.000        2.000        1.000
"""
MPC_CONFIG = {"timestamp": "T", "event_index": "E", "event_map": {"1": "lp", "2": "mag"}}


class CommandTests(unittest.TestCase):
    def test_the_subcommands_and_their_help(self):
        status, out, _ = _main("--help")
        self.assertEqual(status, 0)
        for name in SUBCOMMANDS:
            self.assertIn(name, out)
        for name in SUBCOMMANDS:
            with self.subTest(name=name):
                status, out, _ = _main(name, "--help")
                self.assertEqual(status, 0)
                self.assertTrue(out.startswith(f"usage: behapy {name} "), out)

    def test_version(self):
        status, out, _ = _main("--version")
        self.assertEqual(status, 0)
        self.assertEqual(out, f"behapy {behapy.__version__}\n")

    def test_errors_of_the_arguments_give_status_2(self):
        for argv in ((), ("nothing",), ("preprocess",), ("convert",),
                     ("preprocess", ".", "a", "b")):
            with self.subTest(argv=argv):
                status, out, err = _main(*argv)
                self.assertEqual(status, 2)
                self.assertIn("usage: behapy", err)

    def test_an_error_of_a_subcommand_is_one_line_and_status_1(self):
        with tempfile.TemporaryDirectory() as root:
            missing = Path(root) / "missing"
            for argv in (
                ("preprocess", missing, "dff"),
                ("view", missing, "dff"),
                ("dashboard", missing),
                ("desktop", missing),
            ):
                with self.subTest(argv=argv[0]):
                    status, out, err = _main(*argv)
                    self.assertEqual(status, 1)
                    self.assertEqual(err, f"ERROR: {missing} is not a folder.\n")
                    self.assertEqual(out, "")
            # a reserved name, and no name in a project without a default
            _project(root)
            for argv, part in (
                (("preprocess", root, "preprocess"), "reserved"),
                (("preprocess", root), "No derivative is named"),
            ):
                with self.subTest(argv=argv):
                    status, out, err = _main(*argv)
                    self.assertEqual(status, 1)
                    self.assertTrue(err.startswith("ERROR: "), err)
                    self.assertIn(part, err)
                    self.assertEqual(Dataset(root).derivatives(), [])

    def test_preprocess_counts_and_takes_the_default_derivative(self):
        recs = [REC, RecordingId("s2", "a", "t", "1", "L"), RecordingId("s3", "a", "t", "1", "L")]
        with tempfile.TemporaryDirectory() as root:
            dataset = _project(
                root, recs,
                {"default_derivative": "dff", "downsample_factor": 1,
                 "normalisation": {"isosbestic": "sequential"}},
            )
            dataset.rejections_path(recs[2]).unlink()
            status, out, _ = _main("preprocess", root)
            self.assertEqual(status, 0)
            self.assertEqual(
                out,
                "Derivative 'dff': 2 written, 0 already stored, 1 without a "
                "rejections file, 0 failed.\n",
            )
            self.assertEqual(dataset.preprocessed("dff"), recs[:2])
            status, out, _ = _main("preprocess", root, "--overwrite")
            self.assertEqual(status, 0)
            self.assertIn("2 written, 0 already stored", out)
            status, out, _ = _main("preprocess", root, "other")
            self.assertIn("Derivative 'other': 2 written", out)

    def test_view_takes_the_default_derivative(self):
        with tempfile.TemporaryDirectory() as root:
            _project(root, config={"default_derivative": "dff", "downsample_factor": 1,
                                   "normalisation": {"isosbestic": "sequential"}})
            try:
                import panel
            except ImportError:
                self.skipTest("the packages of the dashboard are not installed")
            served = []
            with mock.patch.object(panel, "serve", served.append):
                self.assertEqual(_main("view", root)[0], 0)
                self.assertEqual(_main("view", root, "other")[0], 0)
                self.assertEqual(_main("dashboard", root)[0], 0)
            self.assertEqual([type(s).__name__ for s in served],
                             ["PreprocessViewer", "PreprocessViewer", "PreprocessDashboard"])
            self.assertEqual([served[0].name, served[1].name], ["dff", "other"])

    def test_the_dashboard_without_its_packages(self):
        with tempfile.TemporaryDirectory() as root:
            _project(root)
            for package in ("panel", "holoviews"):
                with self.subTest(package=package):
                    if package != "panel" and importlib.util.find_spec("panel") is None:
                        # without panel the message names panel, which
                        # the dashboard imports first
                        self.skipTest("panel is not installed")
                    blocked = {package: None}
                    if package != "panel":
                        # visuals is imported again, and fails at its import
                        blocked["behapy.visuals"] = None
                    with mock.patch.dict(sys.modules, blocked), mock.patch.dict(behapy.__dict__):
                        if package != "panel":
                            del sys.modules["behapy.visuals"]
                            # a test before this one may have imported
                            # visuals, which leaves it on the package, where
                            # `from . import visuals` finds it and the
                            # dashboard is served
                            behapy.__dict__.pop("visuals", None)
                        status, out, err = _main("dashboard", root)
                    self.assertEqual(status, 1)
                    self.assertIn(f"'{package}'", err)
                    self.assertIn('pip install "behapy[dashboard]"', err)

    def test_the_desktop_without_its_packages(self):
        with tempfile.TemporaryDirectory() as root:
            for package in console.DESKTOP_MODULES:
                with self.subTest(package=package):
                    with mock.patch.dict(sys.modules, {package: None}):
                        status, out, err = _main("desktop", root)
                    self.assertEqual(status, 1)
                    self.assertEqual(
                        err,
                        f"ERROR: The desktop app needs the package '{package}', which "
                        'is not installed: pip install "behapy[desktop]"\n',
                    )
                    self.assertEqual(out, "")

    def test_the_desktop_opens_the_app_on_the_folder(self):
        for name in console.DESKTOP_MODULES:
            if importlib.util.find_spec(name) is None:
                self.skipTest(f"{name} is not installed")
        import behapy.desktop

        with tempfile.TemporaryDirectory() as root, \
                mock.patch.object(behapy.desktop, "main", return_value=0) as opened:
            self.assertEqual(_main("desktop", root)[0], 0)
            self.assertEqual(_main("desktop")[0], 0)
        self.assertEqual(opened.call_args_list, [mock.call([root]), mock.call([])])

    def test_tdt2bids_passes_its_arguments(self):
        import pandas as pd

        with mock.patch.object(
            console, "tdt2bids", return_value=pd.Series(["written", "skipped"])
        ) as called:
            status, out, _ = _main("tdt2bids", "s.csv", "e.json", "root")
            self.assertEqual(status, 0)
            self.assertEqual(
                out,
                "1 written, 1 skipped, 0 failed. (The skipped ones exist; --overwrite "
                "replaces them.)\n",
            )
            self.assertEqual(
                _main("tdt2bids", "s.csv", "e.json", "root", "--sourcedata-root", "src",
                      "--overwrite")[0], 0
            )
        self.assertEqual(
            called.call_args_list,
            [mock.call("s.csv", "e.json", "root", None, False),
             mock.call("s.csv", "e.json", "root", "src", True)],
        )
        # a row that failed gives status 1, and is named by its line in the map
        with mock.patch.object(
            console, "tdt2bids", return_value=pd.Series(["written", "failed: no block"])
        ):
            status, out, _ = _main("tdt2bids", "s.csv", "e.json", "root")
        self.assertEqual(
            (status, out), (1, "Row 3 of the map: failed: no block\n1 written, 0 skipped, 1 failed.\n")
        )

    def test_convert_is_the_converter(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "etc").mkdir()
            fn = Path(root) / "etc" / "preprocess.json"
            fn.write_text(json.dumps({"downsample": {"factor": 16}}))
            status, out, _ = _main("convert", root)
            self.assertEqual(status, 0)
            self.assertIn("'downsample.factor' is now 'downsample_factor'", out)
            self.assertEqual(json.loads(fn.read_text()), {"downsample": {"factor": 16}})
            status, out, _ = _main("convert", root, "--apply")
            self.assertEqual(status, 0)
            self.assertEqual(json.loads(fn.read_text()), {"downsample_factor": 16})
            # its errors name the subcommand
            status, _, err = _main("convert", Path(root) / "missing")
            self.assertEqual(status, 2)
            self.assertIn("behapy convert: error:", err)
            report = Path(root) / "report.txt"
            report.write_text("x")
            status, _, err = _main("convert", root, "--report", report)
            self.assertEqual(status, 2)
            self.assertEqual(report.read_text(), "x")
        # and python -m behapy.convert keeps its own name
        done = subprocess.run(
            [sys.executable, "-m", "behapy.convert", "--help"],
            capture_output=True, text=True, check=True,
            env={"PYTHONPATH": str(SRC.parent), "PATH": "", "PYTHONDONTWRITEBYTECODE": "1",
                 "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")},
        )
        self.assertTrue(done.stdout.startswith("usage: python -m behapy.convert"))


class MedpcTests(unittest.TestCase):
    """``behapy medpc2csv``."""

    def _files(self, folder, experiments=("exp", "exp")):
        folder = Path(folder)
        for subject, experiment in zip(("s1", "s2"), experiments):
            (folder / f"{subject}.txt").write_text(
                MPC.format(subject=subject, experiment=experiment)
            )
        (folder / "config.json").write_text(json.dumps(MPC_CONFIG))
        (folder / "out").mkdir()
        return folder

    def test_the_two_files(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = self._files(folder)
            status, _, err = _main(
                "medpc2csv", folder / "*.txt", folder / "out", folder / "config.json"
            )
            self.assertEqual(status, 0, err)
            self.assertEqual(
                sorted(p.name for p in (folder / "out").iterdir()),
                ["exp_events.csv", "exp_info.csv"],
            )
            info = pd.read_csv(folder / "out" / "exp_info.csv", index_col="subject")
            self.assertEqual(list(info.index), ["s1", "s2"])
            self.assertEqual(list(info["experiment"]), ["exp", "exp"])
            events = pd.read_csv(folder / "out" / "exp_events.csv")
            self.assertEqual(list(events.columns), ["subject", "onset", "duration", "event_id"])
            self.assertEqual(list(events["subject"]), ["s1"] * 3 + ["s2"] * 3)
            self.assertEqual(list(events["event_id"]), ["lp", "mag", "lp"] * 2)
            self.assertEqual(
                list(pd.to_timedelta(events["onset"]).dt.total_seconds()), [1.0, 2.5, 4.0] * 2
            )
            # line feeds on every platform
            for fn in (folder / "out").iterdir():
                self.assertNotIn(b"\r", fn.read_bytes())

    def test_files_of_two_experiments(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = self._files(folder, experiments=("exp", "other"))
            self.assertEqual(
                _main("medpc2csv", folder / "*.txt", folder / "out", folder / "config.json")[0], 0
            )
            self.assertEqual(
                sorted(p.name for p in (folder / "out").iterdir()),
                ["multi_events.csv", "multi_info.csv"],
            )

    def test_a_pattern_that_matches_no_file(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = self._files(folder)
            status, _, err = _main(
                "medpc2csv", folder / "*.none", folder / "out", folder / "config.json"
            )
            self.assertEqual(status, 1)
            self.assertEqual(err, f"ERROR: No file matches '{folder / '*.none'}'.\n")
            self.assertEqual(list((folder / "out").iterdir()), [])


class PackageTests(unittest.TestCase):
    def test_one_console_script_and_no_torch(self):
        project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
        self.assertEqual(project["scripts"], {"behapy": "behapy.console:main"})
        self.assertEqual(project["version"], "0.9.0rc2")
        names = [d.split(">")[0].split("=")[0].split("[")[0] for d in project["dependencies"]]
        self.assertNotIn("torch", names)
        for name in console.DASHBOARD_PACKAGES:
            self.assertNotIn(name, names)
        self.assertEqual(
            sorted(project["optional-dependencies"]["dashboard"]),
            sorted(console.DASHBOARD_PACKAGES),
        )
        desktop = [d.split(">")[0] for d in project["optional-dependencies"]["desktop"]]
        self.assertEqual(desktop, ["PySide6-Essentials", "pyqtgraph"])
        for name in desktop:
            self.assertNotIn(name, names)
        environment = (REPO / "environment.yaml").read_text()
        self.assertNotIn("torch", environment)
        for name in names:
            self.assertIn(f"- {name}", environment)

    def test_the_command_loads_neither_the_dashboard_nor_torch(self):
        code = (
            "import sys\n"
            "import behapy.console\n"
            "print(sorted({m.split('.')[0] for m in sys.modules} & "
            "{'panel', 'holoviews', 'bokeh', 'param', 'torch', 'PySide6', "
            "'pyqtgraph'}))\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, check=True,
            env={"PYTHONPATH": str(SRC.parent), "PATH": "", "PYTHONDONTWRITEBYTECODE": "1",
                 "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")},
        )
        self.assertEqual(done.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
