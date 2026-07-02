"""
utils.py — Shared utilities for the Data Cleaning Pipeline.
Logging, JSON persistence, timing, and pretty-print helpers.
"""

import os
import json
import logging
import time
from datetime import datetime
from typing import Any

# ── Logging ──────────────────────────────────────────────────────────────────

LOG_FILE = os.path.join(os.path.dirname(__file__), "logs", "cleaning.log")
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("DataCleaner")


# ── Cleaning Log ─────────────────────────────────────────────────────────────

_cleaning_log: list[dict] = []


def log_step(
    step: str,
    problem: str,
    solution: str,
    reason: str,
    before: Any,
    after: Any,
    business_impact: str = "",
    risk: str = "",
) -> None:
    """Record a cleaning decision and write to the cleaning log."""
    entry = {
        "timestamp": datetime.now().isoformat(),
        "step": step,
        "problem": problem,
        "solution": solution,
        "reason": reason,
        "before": str(before),
        "after": str(after),
        "business_impact": business_impact,
        "risk": risk,
    }
    _cleaning_log.append(entry)
    logger.info(f"[{step}] {problem} → {solution}")


def save_cleaning_log(path: str = "reports/cleaning_log.json") -> None:
    """Persist the cleaning log to JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(_cleaning_log, f, indent=2)
    logger.info(f"Cleaning log saved → {path}")


def get_cleaning_log() -> list[dict]:
    return _cleaning_log


# ── Timer ─────────────────────────────────────────────────────────────────────

class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, label: str = ""):
        self.label = label

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start
        logger.info(f"⏱  {self.label}: {self.elapsed:.3f}s")


# ── Helpers ───────────────────────────────────────────────────────────────────

def pct(n: float, total: float) -> str:
    if total == 0:
        return "0.00%"
    return f"{n / total * 100:.2f}%"


def memory_mb(df) -> float:
    return df.memory_usage(deep=True).sum() / 1024 ** 2


def section(title: str, width: int = 60) -> None:
    print(f"\n{'='*width}")
    print(f"  {title}")
    print(f"{'='*width}")
