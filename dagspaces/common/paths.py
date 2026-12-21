"""The 2 roots of a run: the framework checkout and the project.

| Name | Meaning |
|------|---------|
| ``TEXT_FORWARD_HOME`` | The framework checkout: ``scripts/``, ``examples/``. |
| ``TEXT_FORWARD_PROJECT_ROOT`` | The project: ``server.env``, ``.env``, the project configs. |

Ported from image-forward (``dagspaces/common/paths.py``) with the same API, so
the two frameworks can later share it. A project repo installs the framework and
holds its own configs. Its ``pyproject.toml`` names its config folders::

    [tool.text-forward]
    conf-roots = ["cluster/conf", "research/conf"]

With no project, the two roots are the same folder: the framework checkout. That
is the case in this repo until the split (docs/project-repos.md has the layout).

``TRAWLER_PROJECT_ROOT`` is read as the old name of ``TEXT_FORWARD_PROJECT_ROOT``
until phase 3b renames the prefixes.

This module imports only the standard library, because the Hydra search-path
plugin imports it.
"""

from __future__ import annotations

import os
from pathlib import Path

try:  # Python 3.11+
    import tomllib as _toml
except ImportError:  # pragma: no cover
    _toml = None  # type: ignore[assignment]

#: The table of the project settings in a project ``pyproject.toml``.
TOOL_TABLE = "text-forward"

#: Environment variables for the project root, new name first (the old one is
#: in dagspaces/common/env_names.py; this module repeats it to stay stdlib-only
#: without an import cycle).
PROJECT_ROOT_VARS = ("TEXT_FORWARD_PROJECT_ROOT", "TRAWLER_PROJECT_ROOT")


def framework_home() -> Path:
    """The framework checkout: the folder that holds the ``dagspaces`` package."""
    env = os.environ.get("TEXT_FORWARD_HOME")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2]


def _tool_settings(pyproject: Path) -> dict | None:
    """The ``[tool.text-forward]`` table of ``pyproject``, or None."""
    if _toml is None or not pyproject.is_file():
        return None
    try:
        with open(pyproject, "rb") as f:
            data = _toml.load(f)
    except (OSError, ValueError):
        return None
    table = data.get("tool", {}).get(TOOL_TABLE)
    return table if isinstance(table, dict) else None


def find_project_root(start: Path | None = None) -> Path | None:
    """The first folder at or above ``start`` that is a project.

    A project folder holds ``server.env``, or a ``pyproject.toml`` with a
    ``[tool.text-forward]`` table. ``start`` is the current folder by default.
    """
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / "server.env").is_file():
            return folder
        if _tool_settings(folder / "pyproject.toml") is not None:
            return folder
    return None


def _env_project_root() -> str | None:
    for var in PROJECT_ROOT_VARS:
        if os.environ.get(var):
            return os.environ[var]
    return None


def project_root() -> Path:
    """``TEXT_FORWARD_PROJECT_ROOT`` (or the old ``TRAWLER_PROJECT_ROOT``), else
    the project above the current folder, else the framework checkout."""
    env = _env_project_root()
    if env:
        return Path(env)
    return find_project_root() or framework_home()


def conf_roots(root: Path | None = None) -> list[Path]:
    """The project config folders, in search order.

    ``TEXT_FORWARD_CONF_ROOTS`` (folders with ``:`` between them) wins over the
    ``conf-roots`` list of the project ``pyproject.toml``. A relative folder is
    relative to the project root. A folder that does not exist is left out.
    """
    root = root or project_root()
    env = os.environ.get("TEXT_FORWARD_CONF_ROOTS")
    if env is not None:
        names = [n for n in env.split(":") if n.strip()]
    else:
        settings = _tool_settings(root / "pyproject.toml") or {}
        names = list(settings.get("conf-roots") or [])
    out: list[Path] = []
    for name in names:
        folder = Path(name)
        if not folder.is_absolute():
            folder = root / folder
        if folder.is_dir():
            out.append(folder)
    return out


def main() -> None:
    """The console script ``text-forward-home``: print the framework checkout.

    A git or wheel install has no ``scripts/`` folder. Then this prints a
    warning, because the SLURM launchers source the scripts of the checkout.
    """
    import sys

    home = framework_home()
    if not (home / "scripts").is_dir():
        print(
            f"text-forward-home: {home} has no scripts/ folder. The SLURM launchers "
            f"need a checkout: install the framework editable from a clone, or set "
            f"TEXT_FORWARD_HOME.",
            file=sys.stderr,
        )
    print(home)
