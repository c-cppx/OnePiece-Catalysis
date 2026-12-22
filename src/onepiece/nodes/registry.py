from __future__ import annotations

from collections.abc import Iterable, Mapping

from onepiece.nodes.specs import NodeSpec


class NodeRegistry:
    def __init__(self, specs: Iterable[NodeSpec] = ()) -> None:
        self._specs: dict[str, NodeSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: NodeSpec) -> None:
        if spec.kind in self._specs:
            raise ValueError(f"Node kind already registered: {spec.kind}")
        self._specs[spec.kind] = spec

    def get(self, kind: str) -> NodeSpec:
        try:
            return self._specs[kind]
        except KeyError as exc:
            raise ValueError(f"Unknown node kind: {kind}") from exc

    def as_mapping(self) -> Mapping[str, NodeSpec]:
        return dict(self._specs)
