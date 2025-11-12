"""
Centralized logging utilities.
"""

from __future__ import annotations

import logging
from logging import Logger

from rich.console import Console
from rich.logging import RichHandler


def get_logger(name: str) -> Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=Console(), rich_tracebacks=True)],
    )
    return logging.getLogger(name)

