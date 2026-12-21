"""The package list. pyproject.toml holds all the other settings.

`[tool.setuptools.packages.find]` with `namespaces = true` walks each folder of
the repo, outputs/ and data/ included, which is slow. So this file walks only
the code roots and takes every folder that holds a .py file. The framework
(dagspaces, hydra_plugins) is the text-forward dependency.
"""

import os

from setuptools import setup

ROOTS = ("research", "cvpr27")


def _packages(root: str) -> list[str]:
    found = []
    for path, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
        if any(f.endswith(".py") for f in files):
            found.append(path.replace(os.sep, "."))
    return found


setup(packages=[p for root in ROOTS for p in _packages(root)])
