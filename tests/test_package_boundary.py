from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT / "src" / "onepiece"
APPLICATION_PATHS = (
    "local",
    "notebooks",
    "reports",
    "scripts/thesis_workflow",
    "scripts/cluster_submission",
    "docs/reports",
    "docs/presentation",
    "docs/ui_test_artifacts",
    "examples/chapter6_adsorption_streamlit.py",
    "examples/created_frame_streamlit.py",
    "examples/cuga_full_streamlit.py",
    "tests/test_thesis_workflow.py",
    "tests/test_convergence_appendix.py",
    "tests/test_validation_reports.py",
)


def test_thesis_workflows_are_not_installable_package_modules() -> None:
    assert not (PACKAGE_ROOT / "workflows" / "thesis.py").exists()
    assert importlib.util.find_spec("onepiece.workflows.thesis") is None


def test_application_projects_live_outside_package_checkout() -> None:
    offenders = [path for path in APPLICATION_PATHS if (ROOT / path).exists()]

    assert offenders == []


def test_package_sources_do_not_contain_personal_calculation_roots() -> None:
    disallowed = (
        "/Users/dk2994/Desktop/Uni",
        "/home/ka/ka_ikft/ka_dk2994",
    )
    offenders: list[str] = []
    for path in PACKAGE_ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for token in disallowed:
            if token in text:
                offenders.append(f"{path.relative_to(ROOT)}: {token}")

    assert offenders == []
