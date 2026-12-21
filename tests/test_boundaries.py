"""The project uses only the public text-forward API.

text-forward's tests/test_project_api.py lists the framework names a project
may import (and checks they exist); here every import of the framework from
research/, cvpr27/ and scripts/ must be one of them. The list is read from the
installed framework checkout (TEXT_FORWARD_HOME, dagspaces.common.paths).
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

from dagspaces.common.paths import framework_home

from tests.boundaries import CVPR27, DAGSPACE_ROOTS, PROJECT, folder

REPO = Path(__file__).resolve().parents[1]


def _framework_api():
    path = framework_home() / "tests" / "test_project_api.py"
    spec = importlib.util.spec_from_file_location("_text_forward_project_api", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.API, getattr(mod, "PRIVATE_IN_USE", {})


def test_every_project_dagspace_is_listed():
    on_disk = [p.name for root in DAGSPACE_ROOTS for p in (REPO / root).iterdir()
               if p.is_dir() and (p / "__init__.py").is_file()]
    assert len(on_disk) == len(set(on_disk)), "a dagspace name is in two roots"
    assert all(folder(d).is_dir() for d in on_disk), "tests/boundaries.py MOVED is stale"
    assert set(on_disk) == PROJECT | CVPR27, "list every project dagspace in tests/boundaries.py"


def test_project_code_imports_only_the_framework_api():
    """research/, cvpr27/ and scripts/ import from text-forward only the names
    its tests/test_project_api.py lists."""
    api, private = _framework_api()
    unlisted = []
    for root in (REPO / "research", REPO / "cvpr27", REPO / "scripts"):
        for path in sorted(root.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if (isinstance(node, ast.ImportFrom) and node.module and node.level == 0
                        and node.module.split(".")[0] == "dagspaces"):
                    allowed = set(api.get(node.module, ())) | set(private.get(node.module, ()))
                    unlisted += [f"{path.relative_to(REPO)}: {node.module}.{a.name}"
                                 for a in node.names if a.name not in allowed]
    assert not unlisted, ("text-forward names outside its project API (add them to "
                          "text-forward's tests/test_project_api.py, or use a listed name):\n"
                          + "\n".join(unlisted))
