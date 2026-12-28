"""The documentation agrees with itself and with the repository, as far as a script can tell: files and sections that are referred to exist, the baseline
settings quoted in the main documents are those of config.yml, and CLAUDE.md and the README list the tests. Needs no configuration. Whether the text is true is not checked.
"""
import glob
import os
import re
import unittest

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHORT_NAMES = {"HANDOFF": "HANDOFF_tauf_hybrid.md"}  # Names used for a document in the text
NOT_IN_REPOSITORY = {"ebe_ape.py", "validate_elastic_overlap_brick.py"}  # Files that the documents mention, and say that they are not there
UNMAINTAINED_TESTS = {"test_parton_propagation"}
BASELINE = {  # Text that quotes the baseline: file, start, end
    "CLAUDE.md": ("- The baseline is shells only:", "\n- "),
    "claude_docs/open_points.md": ("**Where the model stands.**", "\n\n"),
    "claude_docs/tauf_hybrid_summary.md": ("| **Shells only, the baseline**", "\n"),
}


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


def find(*patterns):
    return sorted(os.path.relpath(p, ROOT) for pattern in patterns for p in glob.glob(os.path.join(ROOT, pattern)))


DOCS = find("*.md", "claude_docs/*.md", "coupling_fit/*.md")
SOURCES = DOCS + find("*.py", "tests/*.py", "coupling_fit/*.py", "analysis/*.py", "tools/*.py", "config.yml")


def resolve(name, source):
    """The path of the document that `source` calls `name`, or None."""
    name = SHORT_NAMES.get(name, name)
    for folder in ("", "claude_docs", os.path.dirname(source)):
        path = os.path.normpath(os.path.join(folder, name))
        if os.path.isfile(os.path.join(ROOT, path)):
            return path
    return None


def sections(path):
    return set(re.findall(r"^#{2,4} (\d+(?:\.\d+)?)[. ]", read(path), re.M))


def settings(tree):
    """Every option of a parsed configuration, as {name: [values]}."""
    found = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            for name, values in settings(value).items():
                found.setdefault(name, []).extend(values)
        else:
            found.setdefault(key, []).append(value)
    return found


def quoted_settings(text):
    """(name, value) of `NAME: value`, `NAME` value and `NAME` = value."""
    pairs = re.findall(r"`([A-Z][A-Z0-9_]+): ([^`]+)`", text)
    pairs += re.findall(r"`([A-Z][A-Z0-9_]+)` (?:= )?(\"\w+\"|\d+(?:\.\d+)?)", text)
    return [(name, yaml.safe_load(value)) for name, value in pairs]


class TestReferences(unittest.TestCase):
    def test_documents_exist(self):
        missing = [(source, name) for source in SOURCES for name in re.findall(r"[\w/.-]*\w\.md\b", read(source)) if resolve(name, source) is None]
        self.assertEqual(missing, [])

    def test_sections_exist(self):
        pattern = r"(HANDOFF|[\w/.-]*\w\.md)`?,?\s+\(?sections?\s+(\d+(?:\.\d+)?)"
        missing, n_found = [], 0
        for source in SOURCES:
            for name, section in re.findall(pattern, read(source)):
                n_found += 1
                path = resolve(name, source)
                if path is None or section not in sections(path):
                    missing.append((source, name, section))
        self.assertEqual(missing, [])
        self.assertGreater(n_found, 20)  # The pattern still finds the references

    def test_scripts_exist(self):
        """Python files named in the documents exist somewhere in the repository."""
        known = {os.path.basename(p) for p in find("*.py", "*/*.py")}
        missing = [(source, name) for source in DOCS for name in re.findall(r"(?<![\w*<>])(\w+\.py)\b", read(source))
                   if name not in known | NOT_IN_REPOSITORY and not name.startswith(("_", "X_"))]  # "_stage2.py" abbreviates a name, "X_stage1.py" stands for any
        self.assertEqual(missing, [])


class TestAgreement(unittest.TestCase):
    def test_baseline_is_that_of_the_template(self):
        template = settings(yaml.safe_load(read("config.yml")))
        for path, (start, end) in BASELINE.items():
            text = read(path)
            self.assertIn(start, text, f"{path}: the baseline is no longer described there, change BASELINE")
            text = text[text.index(start):]
            quoted = quoted_settings(text[:text.index(end, len(start))])
            self.assertGreaterEqual(len(quoted), 3, path)
            for name, value in quoted:
                with self.subTest(document=path, option=name):
                    self.assertIn(name, template)
                    self.assertEqual(template[name], [value])

    def test_maintained_tests_are_listed(self):
        tests = {os.path.basename(p)[:-3] for p in find("tests/test_*.py")} - UNMAINTAINED_TESTS
        commands = [line for line in read("CLAUDE.md").splitlines() if line.startswith("python -m unittest tests.test_plasma")]
        self.assertEqual(len(commands), 1)
        self.assertEqual(set(re.findall(r"tests\.(test_\w+)", commands[0])), tests)
        self.assertLessEqual(tests, set(re.findall(r"tests\.(test_\w+)", read("README.md"))), "README.md")


if __name__ == "__main__":
    unittest.main()
