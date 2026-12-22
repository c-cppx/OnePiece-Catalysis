from __future__ import annotations

import os
import subprocess  # nosec B404
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
UI_TEST_TARGET = "tests/ui"


def main() -> int:
    environment = os.environ.copy()
    source_paths = [str(REPOSITORY_ROOT / "src"), str(REPOSITORY_ROOT / "ui" / "src")]
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join([*source_paths, *([existing] if existing else [])])
    collection = subprocess.run(  # nosec B603
        [sys.executable, "-m", "pytest", "--collect-only", "-q", UI_TEST_TARGET],
        cwd=REPOSITORY_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    if collection.returncode:
        print(collection.stdout, end="")
        print(collection.stderr, file=sys.stderr, end="")
        return collection.returncode
    test_ids = tuple(
        line.strip()
        for line in collection.stdout.splitlines()
        if line.startswith("tests/ui/") and "::" in line
    )
    if not test_ids:
        print("No Tkinter UI tests were collected.", file=sys.stderr)
        return 1
    failures: list[str] = []
    for index, test_id in enumerate(test_ids, start=1):
        print(f"[{index}/{len(test_ids)}] {test_id}", flush=True)
        result = subprocess.run(  # nosec B603
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test_id],
            cwd=REPOSITORY_ROOT,
            env=environment,
            check=False,
        )
        if result.returncode:
            failures.append(test_id)
    if failures:
        print("Failed UI tests: " + ", ".join(failures), file=sys.stderr)
        return 1
    print(f"All {len(test_ids)} Tkinter UI tests passed in isolated processes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
