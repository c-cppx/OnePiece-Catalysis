"""Materialize default and fully edited UI parameter cases in a workspace asset."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from onepiece.workbench_v2 import onepiece_operation_registry

DEFAULT_WORKSPACE = Path("workspaces/ui_v2_operation_conformance.json")
INTERNAL_PARAMETERS = frozenset({"column_schema"})

# These are values a user can select in the operation window.  Keeping the
# alternatives here prevents the custom case from inventing unsupported enum
# spellings merely to differ from the default.
CHOICE_OPTIONS: dict[str, tuple[object, ...]] = {
    "axis": (0, 1, 2),
    "errors": ("raise", "ignore"),
    "engine": ("python", "numexpr"),
    "parser": ("pandas", "python"),
    "method": ("average", "min", "max", "first", "dense"),
    "na_option": ("keep", "top", "bottom"),
    "kind": ("quicksort", "mergesort", "heapsort", "stable"),
    "na_position": ("first", "last"),
    "keep": ("first", "last", False),
    "how": ("inner", "left", "right", "outer"),
    "join": ("outer", "inner"),
    "validate": (None, "one_to_one", "one_to_many", "many_to_one", "many_to_many"),
    "position": ("start", "end"),
    "aggfunc": ("first", "mean", "sum", "min"),
    "missing_entropy_policy": ("nan", "zero", "raise"),
    "kmeans_init": ("k-means++", "random"),
    "kmeans_algorithm": ("lloyd", "elkan"),
    "energy_basis": ("electronic_E", "gibbs_G"),
    "required_source": ("acf", "chgcar"),
    "family": ("Ni", "Ni3Ga"),
}

# Required scientific inputs with no universal scientific default.  These are
# initial form values for the conformance asset, not package-level fallbacks.
INITIAL_REQUIRED_PARAMETERS: dict[str, dict[str, object]] = {
    "adsorbate_workspace.impute_thermochemistry": {
        "surfaces": ["Cu-slabs-111-clean-2x2x4"],
        "values": {"S_vib": 0.001},
        "source_label": "audited conformance fixture",
    }
}


def _different_scalar(key: str, value: object) -> object:
    if key in CHOICE_OPTIONS:
        return deepcopy(next(choice for choice in CHOICE_OPTIONS[key] if choice != value))
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 1.0 if value != -1.0 else 1.0
    if isinstance(value, str):
        return f"{value}_edited" if value else "configured"
    if value is None:
        if key.endswith(("_columns", "_vars")) or key in {
            "keep", "subset", "keys", "levels", "names", "metal_elements", "value_vars"
        }:
            return ["configured"]
        if key in {"axis", "limit", "level", "col_level", "adsorbate_natoms"}:
            return 1
        return "configured"
    raise TypeError(f"Unsupported UI parameter scalar {key}={value!r}")


def _different_value(key: str, value: object) -> object:
    if isinstance(value, dict):
        if not value:
            return {"configured": "value"}
        changed = deepcopy(value)
        first = next(iter(changed))
        changed[first] = _different_value(str(first), changed[first])
        return changed
    if isinstance(value, list):
        if not value:
            return ["configured"]
        if key.endswith("_bounds") or key.endswith("_bounds_k"):
            return [float(item) + 1.0 for item in value]
        if value and isinstance(value[0], dict):
            changed = deepcopy(value)
            first_key = next(iter(changed[0]))
            changed[0][first_key] = _different_value(first_key, changed[0][first_key])
            return changed
        if len(value) > 1:
            return list(reversed(deepcopy(value)))
        return [*_different_list_item(value), "configured"]
    return _different_scalar(key, value)


def _different_list_item(value: list[object]) -> list[object]:
    return deepcopy(value)


def build_ui_parameter_cases(payload: dict[str, Any]) -> list[dict[str, object]]:
    registry = onepiece_operation_registry()
    existing = {
        str(edge["operation_id"]): dict(edge.get("parameters", {}))
        for edge in payload.get("edges", ())
    }
    cases: list[dict[str, object]] = []
    for spec in registry.specs():
        guidance_defaults = dict(spec.guidance.default_parameters)
        initial = deepcopy(guidance_defaults)
        if not initial:
            initial.update(deepcopy(INITIAL_REQUIRED_PARAMETERS.get(spec.id, existing.get(spec.id, {}))))
        editable = tuple(key for key in initial if key not in INTERNAL_PARAMETERS)
        edited = deepcopy(initial)
        for key in editable:
            edited[key] = _different_value(key, edited[key])
        optional = tuple(key for key, value in initial.items() if value is None)
        cases.extend(
            (
                {
                    "operation_id": spec.id,
                    "variant": "default",
                    "parameters": initial,
                    "editable_parameters": list(editable),
                    "optional_parameters": list(optional),
                },
                {
                    "operation_id": spec.id,
                    "variant": "all_editable_parameters_changed",
                    "parameters": edited,
                    "editable_parameters": list(editable),
                    "optional_parameters": list(optional),
                },
            )
        )
    return cases


def update_workspace(path: Path) -> dict[str, int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = build_ui_parameter_cases(payload)
    registered_operations = len(onepiece_operation_registry().specs())
    payload["ui_parameter_cases"] = cases
    summary = dict(payload.get("asset_summary", {}))
    summary.update(
        {
            "registered_operations": registered_operations,
            "ui_parameter_case_operations": len(cases) // 2,
            "ui_parameter_cases": len(cases),
            "ui_parameter_fields_changed": sum(
                len(case["editable_parameters"])
                for case in cases
                if case["variant"] == "all_editable_parameters_changed"
            ),
        }
    )
    payload["asset_summary"] = summary
    metadata = dict(payload.get("asset_metadata", {}))
    metadata["ui_parameter_case_policy"] = (
        "Every registered operation has an initial/default form case and a second case in which "
        "every user-editable field is changed and every optional field is filled. Internal "
        "compatibility parameters are excluded."
    )
    metadata["ui_parameter_case_generator"] = (
        "scripts/update_operation_ui_conformance_cases.py"
    )
    payload["asset_metadata"] = metadata
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    manifest_path = path.parent / "Tables" / path.stem / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["workspace_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["ui_parameter_cases"] = cases
        manifest["all_registered_operations_covered"] = (
            len({edge["operation_id"] for edge in payload.get("edges", ())})
            == registered_operations
        )
        manifest["all_registered_operations_have_ui_parameter_cases"] = True
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "operations": len(cases) // 2,
        "cases": len(cases),
        "changed_fields": summary["ui_parameter_fields_changed"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path, nargs="?", default=DEFAULT_WORKSPACE)
    args = parser.parse_args()
    print(json.dumps(update_workspace(args.workspace.resolve()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
