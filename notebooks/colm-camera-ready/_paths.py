"""Repo root for the camera-ready notebooks.

Every notebook here imports `PROJECT_ROOT` from this module instead of
hardcoding a path; the repo moved on 2026-09-29 (/share/ju/matt/normative-simulacra ->
/share/ju/matt/normative-simulacra) and 22 literals broke at once.

Resolution order, matching `dagspaces.common.stage_utils.ensure_dotenv`
(process env wins; then `.env`; then `server.env`):

1. `TEXT_FORWARD_PROJECT_ROOT` in the process environment
2. `TEXT_FORWARD_PROJECT_ROOT` in the repo's `.env`
3. `TEXT_FORWARD_PROJECT_ROOT` in the repo's `server.env`
4. this file's location (two levels up)

Only that one key is read; the rest of `.env` is not exported into
`os.environ` (it carries LD_PRELOAD, which would leak into every subprocess a
notebook starts). Both notebook entry points find this module without any
path setup: `python <notebook>.py` and `marimo edit` each put the notebook's
directory on `sys.path`.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

_KEY = "TEXT_FORWARD_PROJECT_ROOT"
_CHECKOUT = Path(__file__).resolve().parents[2]


def _resolve() -> Path:
    if os.environ.get(_KEY):
        return Path(os.environ[_KEY])
    try:
        from dotenv import dotenv_values
    except ImportError:
        return _CHECKOUT
    for name in (".env", "server.env"):
        env_file = _CHECKOUT / name
        if env_file.is_file() and (val := dotenv_values(env_file).get(_KEY)):
            return Path(val)
    return _CHECKOUT


PROJECT_ROOT = _resolve()

if not PROJECT_ROOT.is_dir():
    raise RuntimeError(
        f"{_KEY}={PROJECT_ROOT} does not exist. Set it in {_CHECKOUT / '.env'} "
        f"to the repo root (this checkout is {_CHECKOUT})."
    )
# Several notebooks write straight into papers/; a root that is not this
# checkout means reading code from one tree and writing results into another.
if PROJECT_ROOT.resolve() != _CHECKOUT:
    warnings.warn(
        f"{_KEY}={PROJECT_ROOT} is not the checkout these notebooks live in "
        f"({_CHECKOUT}); outputs will be written under {_KEY}.",
        stacklevel=2,
    )
