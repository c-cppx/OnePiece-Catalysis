from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

PRIVATE_TESTS = {
    "test_convergence_appendix.py",
    "test_thesis_workflow.py",
    "test_validation_reports.py",
}

try:
    import matplotlib
except Exception:
    matplotlib = None

if matplotlib is not None:
    matplotlib.use("Agg", force=True)


def pytest_ignore_collect(collection_path, config):
    if os.environ.get("ONEPIECE_INCLUDE_PRIVATE_TESTS"):
        return False
    return Path(str(collection_path)).name in PRIVATE_TESTS
