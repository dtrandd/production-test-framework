# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""Logging for the production test: Rich on the console, everything at DEBUG in a file."""

import logging
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

__all__ = ["FILE_ONLY", "LOGGER_NAME", "setup_logging"]

LOGGER_NAME = "production_test_framework"
_FILE_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

#: Pass as ``extra=`` to keep a record out of the console, e.g. when the live table already shows it.
FILE_ONLY = {"file_only": True}


def _not_file_only(record: logging.LogRecord) -> bool:
    return not getattr(record, "file_only", False)


def setup_logging(level: str, log_file: Path | None, console: Console) -> logging.Logger:
    """Log to *console* at *level* (above any live view) and to *log_file* at DEBUG, replacing earlier handlers."""
    logger = logging.getLogger(LOGGER_NAME)
    for handler in [h for h in logger.handlers if getattr(h, "_production_test", False)]:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    console_handler = RichHandler(console=console, show_path=False, rich_tracebacks=True, markup=False)
    console_handler.setLevel(level.upper())
    console_handler.addFilter(_not_file_only)
    handlers: list[logging.Handler] = [console_handler]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(_FILE_FORMAT))
        handlers.append(file_handler)
    for handler in handlers:
        handler._production_test = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    return logger
