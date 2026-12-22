from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class PortSpec:
    name: str
    result_type: str = "CalculationTable"
    optional: bool = False


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    name: str
    value_type: str
    required: bool = False
    default: Any = None
    choices: tuple[Any, ...] = ()


@dataclass(frozen=True, slots=True)
class SemanticFieldSpec:
    """A scientific input role that can be bound to any dataframe column.

    ``name`` is stable recipe vocabulary (for example ``energy`` or
    ``structure``); it is deliberately not a dataframe column name.
    """

    name: str
    label: str
    value_type: str
    required: bool = True
    unit: str | None = None
    grain: str = "per_row"
    description: str = ""
    allowed_sources: tuple[str, ...] = ("column",)


@dataclass(frozen=True, slots=True)
class TableContractSpec:
    """Semantic requirements for one dataframe input port."""

    port: str
    label: str
    fields: tuple[SemanticFieldSpec, ...]
    description: str = ""


@dataclass(frozen=True, slots=True)
class ColumnBinding:
    """Bind a semantic recipe role to a concrete runtime source."""

    field: str
    source_kind: str
    source: Any
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class NodeDiagnostic:
    severity: str
    code: str
    message: str
    row_uids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class NodeResult:
    outputs: Mapping[str, Any]
    diagnostics: tuple[NodeDiagnostic, ...] = ()
    operation_metadata: Mapping[str, Any] = field(default_factory=dict)


NodeHandler = Callable[[Mapping[str, Any], Mapping[str, Any]], NodeResult]


@dataclass(frozen=True, slots=True)
class NodeSpec:
    kind: str
    version: int
    inputs: tuple[PortSpec, ...]
    outputs: tuple[PortSpec, ...]
    parameters: tuple[ParameterSpec, ...]
    handler: NodeHandler
    table_contracts: tuple[TableContractSpec, ...] = ()

    def input(self, name: str) -> PortSpec:
        return _find_port(self.inputs, name, self.kind)

    def output(self, name: str) -> PortSpec:
        return _find_port(self.outputs, name, self.kind)

    def validate_parameters(self, parameters: Mapping[str, Any]) -> None:
        declared = {parameter.name: parameter for parameter in self.parameters}
        unknown = sorted(set(parameters).difference(declared))
        if unknown:
            raise ValueError(f"Node {self.kind!r} has unknown parameters: {unknown}")
        for parameter in self.parameters:
            value = parameters.get(parameter.name, parameter.default)
            if parameter.required and (value is None or value == ""):
                raise ValueError(f"Node {self.kind!r} requires parameter {parameter.name!r}")
            if parameter.choices and value not in parameter.choices:
                raise ValueError(
                    f"Node {self.kind!r} parameter {parameter.name!r} must be one of {parameter.choices!r}"
                )


def _find_port(ports: tuple[PortSpec, ...], name: str, kind: str) -> PortSpec:
    for port in ports:
        if port.name == name:
            return port
    raise ValueError(f"Node {kind!r} has no port {name!r}")
