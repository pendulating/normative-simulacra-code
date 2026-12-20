"""Guard the text-forward split boundary (tests/boundaries.py)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from tests.boundaries import CVPR27, DAGSPACE_ROOTS, FRAMEWORK, FRAMEWORK_TEST_DIRS, PROJECT, folder

REPO = Path(__file__).resolve().parents[1]
OUTSIDE = sorted(PROJECT | CVPR27)
# A module path, or a dagspace name as a whole string literal (parametrize tables).
_MENTION = re.compile(r"dagspaces[./](%s)\b|[\"'](%s)[\"']" % ("|".join(OUTSIDE), "|".join(OUTSIDE)))


def test_every_dagspace_is_assigned_once():
    on_disk = [p.name for root in DAGSPACE_ROOTS for p in (REPO / root).iterdir()
               if p.is_dir() and (p / "__init__.py").is_file()]
    assert len(on_disk) == len(set(on_disk)), "a dagspace name is in two roots"
    on_disk = set(on_disk)
    assert all(folder(d).is_dir() for d in on_disk), "tests/boundaries.py MOVED is stale"
    groups = [FRAMEWORK, PROJECT, CVPR27]
    assert on_disk == set().union(*groups), "assign every dagspace in tests/boundaries.py"
    assert sum(len(g) for g in groups) == len(on_disk)


def _framework_test_files():
    for d in sorted(FRAMEWORK_TEST_DIRS):
        yield from sorted((REPO / "tests" / d).rglob("*.py"))


@pytest.mark.parametrize("path", list(_framework_test_files()), ids=lambda p: str(p.relative_to(REPO)))
def test_framework_tests_use_only_framework_dagspaces(path):
    hits = [f"{i}: {line.strip()}" for i, line in enumerate(path.read_text().splitlines(), 1)
            if _MENTION.search(line)]
    assert not hits, "project/CVPR code in a framework test (move it to tests/research or tests/cvpr27):\n" + "\n".join(hits)


def _imports(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module


@pytest.mark.parametrize("dagspace", sorted(FRAMEWORK))
def test_framework_code_imports_no_project_code(dagspace):
    bad = [f"{p.relative_to(REPO)}: {m}"
           for p in sorted((REPO / "dagspaces" / dagspace).rglob("*.py"))
           for m in _imports(p)
           if m.split(".")[0] in ("research", "cvpr27")
           or (m.split(".")[0] == "dagspaces" and len(m.split(".")) > 1
               and m.split(".")[1] in PROJECT | CVPR27)]
    assert not bad, "\n".join(bad)


def test_project_code_imports_only_the_project_api():
    """Project, CVPR-27 and scripts/ code import from the framework only the
    names tests/test_project_api.py lists."""
    from tests.test_project_api import API, PRIVATE_IN_USE

    roots = [folder(d) for d in sorted(PROJECT | CVPR27)] + [REPO / "scripts"]
    unlisted = []
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if (isinstance(node, ast.ImportFrom) and node.module and node.level == 0
                        and node.module.startswith("dagspaces.")
                        and node.module.split(".")[1] in FRAMEWORK):
                    allowed = set(API.get(node.module, ())) | set(PRIVATE_IN_USE.get(node.module, ()))
                    unlisted += [f"{path.relative_to(REPO)}: {node.module}.{a.name}"
                                 for a in node.names if a.name not in allowed]
    assert not unlisted, ("framework names outside the project API (add them to "
                          "tests/test_project_api.py, or use a listed name):\n" + "\n".join(unlisted))
