"""Add the config folders of a project to the Hydra search path of each dagspace.

The framework (`dagspaces/`) does not know about a project. A project repo names
its config folders in its `pyproject.toml`:

    [tool.text-forward]
    conf-roots = ["site/conf", "conf"]

Then a command such as `python -m dagspaces.mmlu.cli pipeline=my_pipeline`, run inside the
project, finds `conf/mmlu/pipeline/my_pipeline.yaml`. See
`dagspaces/common/paths.py` for how the project root is found, and
`wiki/text-forward-split-plan.md` for the layout.

Hydra finds this plugin through the `hydra_plugins` namespace package.

A project config root has this layout:

| Folder | Search path of |
|--------|----------------|
| `<root>/<dagspace>/` | the dagspace `<dagspace>` only (for example `mmlu/pipeline/`) |
| `<root>/common/` | all dagspaces (shared groups, for example `data/`) |
"""

import os
import re

from hydra.core.config_search_path import ConfigSearchPath
from hydra.plugins.search_path_plugin import SearchPathPlugin

from dagspaces.common.paths import conf_roots

#: The main config path of a dagspace: `.../dagspaces/<name>/conf` or `pkg://...dagspaces.<name>.conf`.
_DAGSPACE = re.compile(r"dagspaces[/.](?P<name>[A-Za-z0-9_]+)[/.]conf/?$")

#: The provider name in `--info searchpath`.
PROVIDER = "text-forward-project"


def dagspace_of(search_path: ConfigSearchPath):
    """Return the dagspace name of the main config path, or None."""
    for element in search_path.get_path():
        if element.provider != "main" or not element.path:
            continue
        m = _DAGSPACE.search(element.path)
        if m and m.group("name") != "common":
            return m.group("name")
    return None


class TextForwardSearchPathPlugin(SearchPathPlugin):
    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        # TEXT_FORWARD_NO_PROJECT_ROOTS=1 gives the framework configs only. The
        # tests use it.
        if os.environ.get("TEXT_FORWARD_NO_PROJECT_ROOTS") == "1":
            return
        name = dagspace_of(search_path)
        if name is None:
            return
        roots = conf_roots()
        # A dagspace folder comes before the common folders. Thus a dagspace-local
        # config wins over a shared config with the same name, as in dagspaces/.
        for sub in (name, "common"):
            for root in roots:
                folder = root / sub
                if folder.is_dir():
                    search_path.append(provider=PROVIDER, path=f"file://{folder}")
