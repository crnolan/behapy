"""README.md and CHANGELOG.md against the code.

The changelog has one row for every name of the table of the converter
that an earlier release had, with its change and its new form. The
README names every subcommand and every public class, its config example
loads, and its worked example is the example that test_templates.py runs.
"""
import argparse
import ast
import json
import re
import unittest
from pathlib import Path

from behapy import console, convert
from behapy.config import PreprocessConfig

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
CHANGELOG = ROOT / "CHANGELOG.md"
EXAMPLE = ROOT / "examples" / "analyse.py"
MOVING = "## Moving to 0.9.0 from earlier versions"
# The public classes of the API (section 4 of the proposal)
CLASSES = (
    "Dataset", "RecordingId", "PreprocessStatus", "Raw", "Preprocessed", "Derivative",
    "OldFormatError", "PreprocessConfig", "JointSettings", "DetrendSettings", "Method",
    "MethodResult", "Group", "Shrink", "TemplateFit", "TwoLevelFit", "ConfigField",
)


def _blocks(text, language):
    """The fenced code blocks of one language in a markdown text."""
    return re.findall(rf"^```{language}\n(.*?)^```", text, flags=re.S | re.M)


class ChangelogTests(unittest.TestCase):
    def test_a_row_for_every_released_name_of_the_table_of_the_converter(self):
        text = CHANGELOG.read_text(encoding="utf-8")
        self.assertEqual(text.count(MOVING), 1)
        section = text.split(MOVING)[1]
        rows = {}
        for line in section.splitlines():
            match = re.match(r"- `([\w.]+)\.(\w+)`: ([a-z ]+)\.(?: New form: `(.*?)`\.)? ", line)
            if line.startswith("- "):
                self.assertIsNotNone(match, line)
                module, name, change, new = match.groups()
                self.assertNotIn((module, name), rows)
                rows[module, name] = (change, new or "", line)
        released = [rule for rule in convert.TABLE if rule.released]
        self.assertEqual(set(rows), {(r.module, r.name) for r in released})
        # no release had behapy.templates, nor 10 other names of the table
        unreleased = [rule for rule in convert.TABLE if not rule.released]
        self.assertEqual(len(unreleased), 28)
        self.assertEqual(
            {r.name for r in unreleased if r.module == "behapy.templates"},
            {r.name for r in convert.TABLE if r.module == "behapy.templates"},
        )
        for rule in released:
            change, new, line = rows[rule.module, rule.name]
            with self.subTest(name=f"{rule.module}.{rule.name}"):
                self.assertEqual(change, rule.change)
                self.assertEqual(new, rule.new)
                self.assertTrue(line.endswith(rule.note), line)

    def test_the_release_and_the_issues(self):
        text = CHANGELOG.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("# Changelog\n\n## 0.9.1\n"))
        self.assertEqual(text.count("\n## 0.9.0\n"), 1)
        for name in ("ppd", "ppv", "torch", "behapy[dashboard]", "Known defects that stay"):
            self.assertIn(name, text)


class ReadmeTests(unittest.TestCase):
    def setUp(self):
        self.text = README.read_text(encoding="utf-8")

    def test_every_subcommand_and_every_public_class(self):
        parser = console._parser()
        (commands,) = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        self.assertEqual(
            set(commands.choices),
            {"dashboard", "desktop", "view", "preprocess", "import", "tdt2bids", "medpc2csv",
             "convert"},
        )
        for command in commands.choices:
            self.assertIn(f"behapy {command} <", self.text)
        for name in CLASSES:
            self.assertRegex(self.text, rf"`{name}\b", name)
        # the old console scripts are not named as commands
        for old in ("`ppd", "`ppv", "`preprocess [", "`tdt2bids ["):
            self.assertNotIn(old, self.text)

    def test_the_config_example_loads(self):
        (block,) = _blocks(self.text, "json")
        config = PreprocessConfig.from_dict(json.loads(block))
        self.assertEqual(config.normalisation, PreprocessConfig().normalisation)
        self.assertEqual(config.detrend, PreprocessConfig().detrend)
        self.assertEqual(config.joint, PreprocessConfig().joint)
        self.assertEqual(config.downsample_factor, PreprocessConfig().downsample_factor)

    def test_the_worked_example_is_the_example_that_the_tests_run(self):
        (block,) = _blocks(self.text, "python")
        example = [
            node for node in ast.parse(EXAMPLE.read_text(encoding="utf-8")).body
            if not (isinstance(node, ast.Import) and any(a.name == "seaborn" for a in node.names))
            and "sns" not in {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        ]
        self.assertEqual(
            [ast.dump(node) for node in ast.parse(block).body],
            [ast.dump(node) for node in example],
        )


if __name__ == "__main__":
    unittest.main()
