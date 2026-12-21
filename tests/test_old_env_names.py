"""No project code names an old setting (TRAWLER_*, UAIR_*).

text-forward stopped reading them on 2026-12-21 (it warns when one is still
set); server.env was migrated the same day. The wiki and papers keep their
dated record as written.
"""

from __future__ import annotations

import re
import subprocess

from tests.boundaries import REPO

_OLD = re.compile(r"\b(TRAWLER|UAIR)_[A-Z][A-Z0-9_]*\b")
_SKIP = re.compile(r"^(wiki/|papers/|tests/test_old_env_names\.py$)")


def test_no_tracked_file_names_an_old_setting():
    files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True).stdout.split()
    hits = []
    for f in files:
        if _SKIP.match(f) or not (REPO / f).is_file():
            continue
        try:
            text = (REPO / f).read_text()
        except UnicodeDecodeError:
            continue
        hits += [f"{f}: {m.group(0)}" for m in _OLD.finditer(text)]
    assert not hits, "use the TEXT_FORWARD_ name:\n" + "\n".join(hits)
