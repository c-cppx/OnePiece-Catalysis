from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_agent_harness_documents_exist_and_link_core_sources() -> None:
    agent_harness = ROOT / "docs" / "source" / "agent_harness.md"
    pandas_style = ROOT / "docs" / "source" / "pandas_workflow_style.md"
    matrix = ROOT / "harness" / "task_matrix.yml"

    for path in (agent_harness, pandas_style, matrix):
        assert path.exists(), path

    harness_text = agent_harness.read_text(encoding="utf-8")
    style_text = pandas_style.read_text(encoding="utf-8")
    matrix_text = matrix.read_text(encoding="utf-8")

    for required in (
        "docs/source/onepiece_backend_api.md",
        "docs/source/dataframe_schema.md",
        "docs/source/artifact_policy.md",
        "docs/source/pandas_workflow_style.md",
        "../OnePieceApplications/local/phd_thesis_figures/01_four_alloys/cluster_submission/README.md",
        "../OnePieceApplications/local/phd_thesis_figures/README.md",
    ):
        assert required in harness_text or required in matrix_text
        assert (ROOT / required).exists(), required

    assert "used more than three times" in style_text
    assert "load, inspect, normalize, filter, derive, validate, plot/export, manifest" in style_text


def test_agent_context_routes_thesis_refactor_task() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/agent_context.py",
            "--task",
            "refactor large thesis workflow scripts for readability",
            "--top-scripts",
            "2",
        ],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )

    assert "thesis_workflow" in result.stdout
    assert "docs/source/pandas_workflow_style.md" in result.stdout
    assert "../OnePieceApplications/scripts/thesis_workflow" in result.stdout
    assert "Largest workflow scripts" in result.stdout
