"""Restricted plotting-snippet parser and interpreter.

This deliberately supports only a tiny Python-shaped plotting language. It
never calls ``eval`` or ``exec`` and cannot import modules or access arbitrary
attributes.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from typing import Any


_PLOTLY_CALLS = {
    "fig.add_annotation",
    "fig.add_hline",
    "fig.add_vline",
    "fig.update_layout",
    "fig.update_xaxes",
    "fig.update_yaxes",
}
_MATPLOTLIB_CALLS = {
    "ax.text",
    "ax.axhline",
    "ax.axvline",
    "ax.set_title",
    "ax.set_xlabel",
    "ax.set_ylabel",
    "ax.set_xlim",
    "ax.set_ylim",
    "plt.text",
    "plt.axhline",
    "plt.axvline",
    "plt.title",
    "plt.xlabel",
    "plt.ylabel",
}
_CONTEXT_NAMES = {"annotations"}
_ANNOTATION_FIELDS = {"x", "y", "text", "showarrow", "font", "xanchor", "yanchor"}


def validate_plot_snippet(code: str, *, backend: str) -> None:
    """Raise ``ValueError`` unless *code* belongs to the plotting subset."""

    tree = _parse(code)
    allowed_calls = _allowed_calls(backend)
    for statement in tree.body:
        _validate_statement(statement, allowed_calls=allowed_calls, loop_names=set())


def apply_plot_snippet(
    code: str,
    *,
    backend: str,
    fig: object | None = None,
    ax: object | None = None,
    plt: object | None = None,
    annotations: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Interpret a validated plotting snippet against explicitly supplied objects."""

    tree = _parse(code)
    allowed_calls = _allowed_calls(backend)
    context: dict[str, Any] = {"annotations": tuple(dict(item) for item in annotations)}
    targets = {"fig": fig, "ax": ax, "plt": plt}
    for statement in tree.body:
        _execute_statement(
            statement,
            allowed_calls=allowed_calls,
            context=context,
            targets=targets,
        )


def _parse(code: str) -> ast.Module:
    if not str(code).strip():
        return ast.Module(body=[], type_ignores=[])
    try:
        return ast.parse(str(code), mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"Incomplete plotting code: {exc.msg} at line {exc.lineno}") from exc


def _allowed_calls(backend: str) -> set[str]:
    if backend == "plotly":
        return set(_PLOTLY_CALLS)
    if backend == "matplotlib":
        return set(_MATPLOTLIB_CALLS)
    raise ValueError(f"Unsupported plotting backend: {backend!r}")


def _call_name(node: ast.Call) -> str:
    if not isinstance(node.func, ast.Attribute) or not isinstance(node.func.value, ast.Name):
        raise ValueError("Only direct fig.*, ax.*, or plt.* plotting calls are allowed")
    if node.func.attr.startswith("_"):
        raise ValueError("Private plotting attributes are not allowed")
    return f"{node.func.value.id}.{node.func.attr}"


def _validate_statement(
    node: ast.stmt, *, allowed_calls: set[str], loop_names: set[str]
) -> None:
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        _validate_call(node.value, allowed_calls=allowed_calls, loop_names=loop_names)
        return
    if isinstance(node, ast.For):
        if not isinstance(node.target, ast.Name) or not isinstance(node.iter, ast.Name):
            raise ValueError("Plotting loops must use 'for name in annotations'")
        if node.iter.id not in _CONTEXT_NAMES or node.orelse:
            raise ValueError("Only loops over annotations without an else block are allowed")
        nested = {*loop_names, node.target.id}
        if not node.body:
            raise ValueError("Plotting loops cannot be empty")
        for statement in node.body:
            _validate_statement(statement, allowed_calls=allowed_calls, loop_names=nested)
        return
    raise ValueError(
        "Only plotting calls and 'for annotation in annotations' loops are allowed"
    )


def _validate_call(node: ast.Call, *, allowed_calls: set[str], loop_names: set[str]) -> None:
    name = _call_name(node)
    if name not in allowed_calls:
        raise ValueError(f"Plotting call {name!r} is not allowed for this backend")
    for value in node.args:
        _validate_value(value, loop_names=loop_names)
    for keyword in node.keywords:
        if keyword.arg is not None and keyword.arg.startswith("_"):
            raise ValueError("Private plotting keyword arguments are not allowed")
        _validate_value(keyword.value, loop_names=loop_names)


def _validate_value(node: ast.AST, *, loop_names: set[str]) -> None:
    if isinstance(node, ast.Constant):
        return
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for value in node.elts:
            _validate_value(value, loop_names=loop_names)
        return
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values, strict=True):
            if key is not None:
                _validate_value(key, loop_names=loop_names)
            _validate_value(value, loop_names=loop_names)
        return
    if isinstance(node, ast.Name) and node.id in loop_names:
        return
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in loop_names
        and node.attr in _ANNOTATION_FIELDS
    ):
        return
    raise ValueError("Plotting arguments may contain only literals or annotation fields")


def _execute_statement(
    node: ast.stmt,
    *,
    allowed_calls: set[str],
    context: dict[str, Any],
    targets: dict[str, object | None],
) -> None:
    if isinstance(node, ast.For):
        assert isinstance(node.target, ast.Name) and isinstance(node.iter, ast.Name)
        for item in context[node.iter.id]:
            nested = {**context, node.target.id: item}
            for statement in node.body:
                _execute_statement(
                    statement,
                    allowed_calls=allowed_calls,
                    context=nested,
                    targets=targets,
                )
        return
    assert isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
    call = node.value
    name = _call_name(call)
    if name not in allowed_calls:
        raise ValueError(f"Plotting call {name!r} is not allowed")
    root, method = name.split(".", 1)
    target = targets[root]
    if target is None:
        raise ValueError(f"Plotting object {root!r} is unavailable")
    args = [_value(value, context) for value in call.args]
    kwargs: dict[str, Any] = {}
    for keyword in call.keywords:
        value = _value(keyword.value, context)
        if keyword.arg is None:
            if not isinstance(value, Mapping):
                raise ValueError("Expanded plotting arguments must be a mapping")
            kwargs.update(value)
        else:
            kwargs[keyword.arg] = value
    getattr(target, method)(*args, **kwargs)


def _value(node: ast.AST, context: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [_value(value, context) for value in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_value(value, context) for value in node.elts)
    if isinstance(node, ast.Set):
        return {_value(value, context) for value in node.elts}
    if isinstance(node, ast.Dict):
        return {
            _value(key, context): _value(value, context)
            for key, value in zip(node.keys, node.values, strict=True)
            if key is not None
        }
    if isinstance(node, ast.Name):
        return context[node.id]
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        value = context[node.value.id]
        if not isinstance(value, Mapping) or node.attr not in value:
            raise ValueError(f"Annotation field {node.attr!r} is unavailable")
        return value[node.attr]
    raise ValueError("Unsupported plotting argument")
