from __future__ import annotations

import argparse
import ast
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / "harness" / "task_matrix.yml"


@dataclass(frozen=True)
class TaskFamily:
    name: str
    keywords: tuple[str, ...]
    read: tuple[str, ...]
    verify: tuple[str, ...]
    implementation_home: tuple[str, ...]


TASK_FAMILIES = (
    TaskFamily(
        name="backend_science",
        keywords=("backend", "adsorption", "reference", "thermo", "gibbs", "phase", "vasp", "bader", "dos", "chgcar"),
        read=(
            "docs/source/onepiece_backend_api.md",
            "docs/source/dataframe_schema.md",
            "docs/source/fair_and_provenance.md",
        ),
        verify=(
            "PYTHONPATH=src python -m pytest -q tests/test_adsorption.py",
            "PYTHONPATH=src python -m pytest -q tests/test_phase_diagrams.py",
        ),
        implementation_home=("src/onepiece",),
    ),
    TaskFamily(
        name="thesis_workflow",
        keywords=("thesis", "chapter", "figure", "reservoir", "convergence", "surface alloy", "workflow script"),
        read=(
            "docs/source/pandas_workflow_style.md",
            "docs/source/artifact_policy.md",
            "../OnePieceApplications/local/phd_thesis_figures/README.md",
        ),
        verify=(
            "cd ../OnePieceApplications && PYTHONPATH=../OnePiece/src python -m py_compile scripts/thesis_workflow/<script>.py",
            "Run external application tests from ../OnePieceApplications when requested.",
        ),
        implementation_home=(
            "../OnePieceApplications/scripts/thesis_workflow",
            "../OnePieceApplications/local/phd_thesis_figures",
        ),
    ),
    TaskFamily(
        name="dataframe_workbench",
        keywords=("ui", "onepiece-studio", "studio", "dataframe", "workbench", "visualize"),
        read=("docs/source/node_workbench_design.md", "docs/source/onepiece_backend_api.md", "ui/README.md"),
        verify=(
            "PYTHONPATH=src:ui/src python -m pytest -q tests/test_dataframe_graph.py",
            "PYTHONPATH=src:ui/src python -m pytest -q tests/ui/test_dataframe_workbench.py",
        ),
        implementation_home=("ui/src/onepiece_studio",),
    ),
    TaskFamily(
        name="tutorials",
        keywords=("tutorial", "notebook", "example", "config", "workflow inputs"),
        read=(
            "docs/source/pandas_workflow_style.md",
            "../OnePieceApplications/notebooks/tutorial_workflows/README.md",
            "docs/source/artifact_policy.md",
        ),
        verify=("cd ../OnePieceApplications && PYTHONPATH=../OnePiece/src python notebooks/tutorial_workflows/run_all_configured_workflows.py",),
        implementation_home=("../OnePieceApplications/notebooks/tutorial_workflows", "../OnePieceApplications/notebooks"),
    ),
    TaskFamily(
        name="cluster",
        keywords=("cluster", "justus", "sbatch", "submit", "stage", "poscar archive"),
        read=(
            "../OnePieceApplications/local/phd_thesis_figures/01_four_alloys/cluster_submission/README.md",
            "docs/source/artifact_policy.md",
        ),
        verify=(
            "cd ../OnePieceApplications && bash local/phd_thesis_figures/01_four_alloys/cluster_submission/<script>.sh --dry-run",
        ),
        implementation_home=("../OnePieceApplications/local/phd_thesis_figures/01_four_alloys/cluster_submission",),
    ),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Print OnePiece agent startup context for a task.")
    parser.add_argument("--task", default="", help="Short natural-language task description.")
    parser.add_argument("--top-scripts", type=int, default=7, help="Number of large workflow scripts to list.")
    args = parser.parse_args()

    print("OnePiece agent context")
    print("======================")
    print(f"repo: {ROOT}")
    print(f"task: {args.task or '(none supplied)'}")
    print()

    print_git_status()
    print()
    print_task_matches(args.task)
    print()
    print_large_scripts(args.top_scripts)
    print()
    print("Style guardrails")
    print("- Workflow scripts should read as pandas recipes: load, inspect, normalize, filter, derive, validate, plot/export, manifest.")
    print("- Extract functions only when used more than three times total, when backend-owned, or when tests/provenance need a named boundary.")
    print("- Keep row accounting visible for scientific filters and derived tables.")
    print("- Do not invent missing scientific data; report exact paths and status.")
    return 0


def print_git_status() -> None:
    print("Git status")
    result = subprocess.run(
        ["git", "status", "--short"],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )
    lines = result.stdout.strip().splitlines()
    if not lines:
        print("- clean")
        return
    for line in lines[:20]:
        print(f"- {line}")
    if len(lines) > 20:
        print(f"- ... {len(lines) - 20} more status lines")


def print_task_matches(task: str) -> None:
    print("Task routing")
    normalized = task.casefold()
    matches = [
        family
        for family in TASK_FAMILIES
        if any(keyword.casefold() in normalized for keyword in family.keywords)
    ]
    if not matches:
        print("- no specific match; read AGENTS.md and docs/source/agent_harness.md")
        return
    for family in matches:
        print(f"- {family.name}")
        print("  read:")
        for path in family.read:
            print(f"    - {path}")
        print("  likely homes:")
        for path in family.implementation_home:
            print(f"    - {path}")
        print("  consider verifying:")
        for command in family.verify:
            print(f"    - {command}")


def print_large_scripts(limit: int) -> None:
    print("Largest workflow scripts")
    rows: list[tuple[int, int, str]] = []
    for root_name in ("scripts", "local", "notebooks"):
        root = ROOT / root_name
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            if any(part in {".venv", "output", "__pycache__", ".ipynb_checkpoints"} for part in path.parts):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            try:
                tree = ast.parse(text)
            except SyntaxError:
                functions = -1
            else:
                functions = sum(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in ast.walk(tree))
            rows.append((text.count("\n") + (0 if text.endswith("\n") else 1), functions, str(path.relative_to(ROOT))))
    for loc, functions, path in sorted(rows, reverse=True)[:limit]:
        print(f"- {loc:5} LOC, {functions:3} functions: {path}")


if __name__ == "__main__":
    raise SystemExit(main())
