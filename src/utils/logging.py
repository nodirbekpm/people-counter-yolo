"""Logging utilities for consistent console output across scripts."""

import logging
import sys


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Return a configured root logger for all project modules.

    Why:
    A single logging setup keeps training/inference output consistent and
    easier to troubleshoot across multiple entrypoints.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger("people-counter-yolo")

