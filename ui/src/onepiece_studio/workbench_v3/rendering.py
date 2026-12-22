"""V3 presentation controller for backend-owned scientific rendering."""

from __future__ import annotations

from dataclasses import dataclass

from onepiece.workbench_v2 import DataFrameGraph, ViewRenderService


@dataclass(slots=True)
class ViewRenderingController:
    """Route every scientific view through the backend render service."""

    renderer: ViewRenderService

    def render(self, graph: DataFrameGraph, view_id: str) -> object:
        if view_id not in graph.views:
            raise KeyError(f"Unknown saved view: {view_id}")
        return self.renderer.render(graph, view_id)


def reject_legacy_scientific_renderer(name: str) -> None:
    """Fail loudly if V3 accidentally reaches a Tk-owned scientific renderer."""

    raise RuntimeError(
        f"Studio V3 cannot call Tk scientific renderer {name!r}; "
        "declare a ViewSpec and use ViewRenderService.render()"
    )
