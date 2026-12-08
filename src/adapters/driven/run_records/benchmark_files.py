"""The files of one speed benchmark: ``results.csv``, ``updates.csv`` and ``run.json``, with the
machine it ran on. ``evaluation`` measures and knows nothing about them.
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import platform
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numba
import numpy as np

from evaluation import BenchmarkResult, GrowingUpdate, SizeResult

from .folders import RUN_FILE

RESULTS_FILE = "results.csv"
UPDATES_FILE = "updates.csv"


def hardware_info(threads: int = 1) -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            cpu = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            ).stdout.strip()

    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        memory = None

    return {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "memory_bytes": memory,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "threads_per_query": threads,
    }


def write_benchmark(
    result: BenchmarkResult, hardware: Mapping[str, Any], output_dir: Path
) -> list[Path]:
    """``results.csv`` (one row per size and query length) and ``run.json`` (settings,
    hardware, results); for a growing search also ``updates.csv``, one row per update."""

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(size_result) for size_result in result.sizes]
    csv_path = output_dir / RESULTS_FILE
    _write_csv(csv_path, list(SizeResult.__dataclass_fields__), rows)
    written = [csv_path]
    if result.updates:
        updates_path = output_dir / UPDATES_FILE
        updates = [asdict(update) for update in result.updates]
        _write_csv(updates_path, list(GrowingUpdate.__dataclass_fields__), updates)
        written.append(updates_path)

    json_path = output_dir / RUN_FILE
    record = {
        "config": asdict(result.config),
        "hardware": dict(hardware),
        "results": rows,
        "note": "augmented situations: speed and pruning only, never quality (D15)",
    }
    json_path.write_text(json.dumps(record, indent=2) + "\n")

    return [*written, json_path]


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
