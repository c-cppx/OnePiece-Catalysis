from __future__ import annotations

import ast
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from onepiece.provenance import dataframe_operation_metadata
from onepiece.row_identity import ROW_UID_COLUMN

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

SURFACE_REFERENCE_EXAMPLE = '''result = df.reset_index(drop=True).copy()

# Example only: adapt the separator and fields to your own Name convention.
parts = result["Name"].astype("string").str.split("-")
result["surface_ref"] = parts.str[:2].str.join("-")
'''

ADSORPTION_ENERGY_EXAMPLE = '''result = df.reset_index(drop=True).copy()

# E_ads = E(adsorbed system) - E(clean surface) - E(gas reference)
result["adsorption_energy"] = (
    result["adsorbed_energy"]
    - result["surface_energy"]
    - result["gas_reference_energy"]
)
'''


@dataclass(frozen=True, slots=True)
class PythonTransformPreview:
    result: pd.DataFrame
    metadata: Mapping[str, Any]


def python_code_sha256(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def validate_python_transform(code: str) -> str:
    if not code.strip():
        raise ValueError("Python transformation code cannot be empty")
    tree = ast.parse(code, filename="<onepiece-python-transform>", mode="exec")
    forbidden = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)
    for node in ast.walk(tree):
        if isinstance(node, forbidden):
            raise ValueError(
                f"{type(node).__name__} is not allowed in a DataFrame transformation; "
                "use the provided pd and np variables"
            )
    assigned = {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (
            node.targets if isinstance(node, ast.Assign) else [node.target]
        )
        if isinstance(target, ast.Name)
    }
    transform_functions = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "transform"
    ]
    if "result" not in assigned and not transform_functions:
        raise ValueError(
            "Transformation must assign the output DataFrame to 'result' or define transform(df)"
        )
    if transform_functions:
        function = transform_functions[0]
        if isinstance(function, ast.AsyncFunctionDef):
            raise ValueError("transform(df) must be a regular function, not async")
        if len(function.args.args) != 1 or function.args.args[0].arg != "df":
            raise ValueError("transform must have exactly one argument named 'df'")
    compile(tree, "<onepiece-python-transform>", "exec")
    return python_code_sha256(code)


def execute_python_transform(
    frame: pd.DataFrame,
    code: str,
    *,
    approved_code_sha256: str,
) -> PythonTransformPreview:
    code_hash = validate_python_transform(code)
    if approved_code_sha256 != code_hash:
        raise PermissionError(
            "Python transformation has not been approved for this session or its code changed"
        )
    namespace: dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS,
        "df": frame.copy(),
        "pd": pd,
        "np": np,
        "sp": sp,
        "T": sp.Symbol("T", positive=True),
    }
    exec(compile(code, "<onepiece-python-transform>", "exec"), namespace, namespace)  # noqa: S102
    transform = namespace.get("transform")
    result = transform(frame.copy()) if transform is not None else namespace.get("result")
    if not isinstance(result, pd.DataFrame):
        raise TypeError("Python transformation variable 'result' must be a pandas DataFrame")
    metadata = dict(dataframe_operation_metadata(frame, result))
    input_columns = [str(column) for column in frame.columns]
    output_columns = [str(column) for column in result.columns]
    metadata.update(
        {
            "code_sha256": code_hash,
            "used_columns": _referenced_columns(code, input_columns),
            "added_columns": [column for column in output_columns if column not in input_columns],
            "removed_columns": [column for column in input_columns if column not in output_columns],
            "row_identity_preserved": _row_identity_preserved(frame, result),
            "execution_policy": "manual_trusted",
        }
    )
    return PythonTransformPreview(result=result, metadata=metadata)


def preview_python_transform(
    frame: pd.DataFrame,
    code: str,
    *,
    row_limit: int = 100,
) -> PythonTransformPreview:
    sample = frame.head(row_limit).copy()
    code_hash = validate_python_transform(code)
    return execute_python_transform(sample, code, approved_code_sha256=code_hash)


def _referenced_columns(code: str, columns: list[str]) -> list[str]:
    return [column for column in columns if repr(column) in code or f'"{column}"' in code]


def _row_identity_preserved(before: pd.DataFrame, after: pd.DataFrame) -> bool:
    if ROW_UID_COLUMN in before.columns:
        if ROW_UID_COLUMN not in after.columns:
            return False
        before_ids = before[ROW_UID_COLUMN].dropna().astype(str)
        after_ids = after[ROW_UID_COLUMN].dropna().astype(str)
        return bool(
            len(after_ids) == len(after)
            and after_ids.is_unique
            and set(after_ids).issubset(set(before_ids))
        )
    return before.index.equals(after.index)
