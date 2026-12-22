from __future__ import annotations

import os
import subprocess  # nosec B404
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TEST_FILE = "tests/ui/test_chapter3_phase_workflow_ui.py"
TESTS = (
    "test_chapter3_bulk_formation_selection_and_lower_hull_through_python_editor",
    "test_chapter3_surface_gates_and_fixed_condition_stability_through_python_editor",
    "test_chapter3_oxide_buffer_chemical_potential_scan_through_python_editor",
)


def main() -> int:
    environment = os.environ.copy()
    paths = [str(REPOSITORY_ROOT / "src"), str(REPOSITORY_ROOT / "ui" / "src")]
    if environment.get("PYTHONPATH"):
        paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    failures: list[str] = []
    for index, name in enumerate(TESTS, start=1):
        print(f"[{index}/{len(TESTS)}] {name}", flush=True)
        result = subprocess.run(  # nosec B603
            [sys.executable, "-m", "pytest", "-q", f"{TEST_FILE}::{name}"],
            cwd=REPOSITORY_ROOT,
            env=environment,
            check=False,
        )
        if result.returncode:
            failures.append(name)
    if failures:
        print("Failed Chapter 3 UI tests: " + ", ".join(failures), file=sys.stderr)
        return 1
    print(f"All {len(TESTS)} Chapter 3 Tkinter UI tests passed in isolated processes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
