from __future__ import annotations

import os
import subprocess  # nosec B404
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = (
    "tests/test_symbolic_thermochemistry.py::test_symbolic_gibbs_columns_use_canonical_temperature_symbol",
    "tests/test_symbolic_thermochemistry.py::test_symbolic_gas_and_adsorbate_expressions_match_existing_numeric_functions",
    "tests/test_symbolic_thermochemistry.py::test_symbolic_columns_report_missing_terms_without_assuming_zero",
    "tests/test_symbolic_thermochemistry.py::test_python_transform_accepts_function_style_and_sympy_temperature_substitution",
    "tests/test_symbolic_thermochemistry.py::test_python_transform_function_must_return_dataframe",
    "tests/ui/test_transformation_editors.py::test_python_editor_executes_function_style_transform",
    "tests/ui/test_transformation_editors.py::test_column_operation_editor_creates_named_column_from_existing_columns",
)


def main() -> int:
    environment = os.environ.copy()
    paths = [str(ROOT / "src"), str(ROOT / "ui" / "src")]
    if environment.get("PYTHONPATH"):
        paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    failures: list[str] = []
    for index, test_id in enumerate(TESTS, start=1):
        print(f"[{index}/{len(TESTS)}] {test_id.rsplit('::', 1)[-1]}", flush=True)
        result = subprocess.run(  # nosec B603
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test_id],
            cwd=ROOT,
            env=environment,
            check=False,
        )
        if result.returncode:
            failures.append(test_id)
    if failures:
        print(f"\n{len(failures)} expected contracts are not implemented:", file=sys.stderr)
        for test_id in failures:
            print(f"- {test_id}", file=sys.stderr)
        return 1
    print(f"All {len(TESTS)} symbolic thermochemistry/UI tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
