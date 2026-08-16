"""
Central logging for Clicky.

Clicky runs as a background tray app with no console attached in the packaged
build, so anything that only reaches stdout — or worse, gets swallowed by a
bare `except` — is invisible. Every module logs through here instead, and the
log file lives next to the journal / diagnostics report so users can attach it
to a bug report:

    %LOCALAPPDATA%\\Clicky\\clicky.log      (rotating, 1 MB x 3)

Level is INFO by default; set CLICKY_LOG_LEVEL=DEBUG for verbose output.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

ROOT_LOGGER_NAME = "clicky"
LOG_FILE_NAME = "clicky.log"
MAX_BYTES = 1_000_000
BACKUP_COUNT = 3

_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"

_LEVELS = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
}

_configured = False
_lock = threading.Lock()


def log_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    d = Path(base) / "Clicky"
    d.mkdir(parents=True, exist_ok=True)
    return d


def log_path() -> Path:
    return log_dir() / LOG_FILE_NAME


def get_logger(name: str) -> logging.Logger:
    """Logger for a module — always a child of the 'clicky' logger."""
    if name in ("__main__", ROOT_LOGGER_NAME):
        return logging.getLogger(ROOT_LOGGER_NAME)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


def setup_logging(level: Optional[int] = None) -> Optional[Path]:
    """Attach a rotating file handler + stderr handler. Idempotent.

    Returns the log file path, or None when the file handler could not be
    created (read-only profile, locked file) — stderr logging still works.
    """
    global _configured
    with _lock:
        if _configured:
            return log_path() if _file_handler_attached() else None

        if level is None:
            name = os.environ.get("CLICKY_LOG_LEVEL", "INFO").strip().upper()
            level = _LEVELS.get(name, logging.INFO)

        logger = logging.getLogger(ROOT_LOGGER_NAME)
        logger.setLevel(level)
        logger.propagate = False
        formatter = logging.Formatter(_FORMAT)

        stream = logging.StreamHandler(stream=sys.stderr)
        stream.setFormatter(formatter)
        logger.addHandler(stream)

        path: Optional[Path] = None
        try:
            path = log_path()
            file_handler = RotatingFileHandler(
                path, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError as e:
            path = None
            logger.warning("File logging disabled (%s)", e)

        _configured = True
        return path


def install_excepthooks() -> None:
    """Log exceptions that escape the main thread or a worker thread.

    Clicky spawns several daemon threads (mic watchdog, setup-wizard workers,
    wake-word detection). Without a threading excepthook those threads die
    quietly and the feature they own just stops working.
    """
    logger = logging.getLogger(ROOT_LOGGER_NAME)

    previous_hook = sys.excepthook

    def _excepthook(exc_type, exc, tb):
        logger.critical("Unhandled exception", exc_info=(exc_type, exc, tb))
        previous_hook(exc_type, exc, tb)

    sys.excepthook = _excepthook

    def _thread_excepthook(args):
        if args.exc_type is SystemExit:
            return
        logger.error(
            "Unhandled exception in thread %s",
            args.thread.name if args.thread else "?",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    threading.excepthook = _thread_excepthook


def _file_handler_attached() -> bool:
    return any(
        isinstance(h, RotatingFileHandler)
        for h in logging.getLogger(ROOT_LOGGER_NAME).handlers
    )
