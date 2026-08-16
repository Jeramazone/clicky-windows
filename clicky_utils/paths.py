"""
Single source of truth for Clicky's on-disk locations.

Everything Clicky writes lives under %LOCALAPPDATA%\\Clicky (falling back to
the user's home directory on non-Windows / when LOCALAPPDATA is unset).
"""

from __future__ import annotations

import os
from pathlib import Path

APP_DIR_NAME = "Clicky"


def app_root() -> Path:
    """Base directory Clicky stores data in. Not created by this call."""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return Path(base) / APP_DIR_NAME


def data_dir(*subdirs: str) -> Path:
    """Return (and create) %LOCALAPPDATA%\\Clicky[\\subdirs...]."""
    d = app_root()
    for part in subdirs:
        d = d / part
    d.mkdir(parents=True, exist_ok=True)
    return d


def data_file(name: str, *subdirs: str) -> Path:
    """Path to a file inside the data dir, creating the parent directory."""
    return data_dir(*subdirs) / name
