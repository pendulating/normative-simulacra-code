"""The package list. pyproject.toml holds all the other settings.

`[tool.setuptools.packages.find]` cannot find `hydra_plugins`, because it is a
namespace package (it has no __init__.py; hydra-submitit-launcher adds to the
same namespace). With `namespaces = true`, the finder walks each folder of the
repo, outputs/ and data/ included, which is slow. One package folder,
dagspaces/privacylens/stages, has no __init__.py either. So this file walks only
the three code roots, takes every folder that holds a .py file, and adds the
plugin by name.
"""

import os

from setuptools import setup

ROOTS = ("dagspaces", "research", "cvpr27")


def _packages(root: str) -> list[str]:
    found = []
    for path, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
        if any(f.endswith(".py") for f in files):
            found.append(path.replace(os.sep, "."))
    return found


setup(
    packages=[p for root in ROOTS for p in _packages(root)]
    + ["hydra_plugins.text_forward_searchpath"],
)
