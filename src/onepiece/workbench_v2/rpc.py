"""Stdio RPC bridge exposing bounded display data to local IDE frontends."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from .materializations import MaterializationStore


class DisplayRpcServer:
    """Serve schemas, bounded slices, and profiles without exposing DataFrames."""

    def __init__(self, workspace: Path) -> None:
        self.store = MaterializationStore(workspace.resolve().with_suffix(".display-cache"))

    def _handle(self, node_id: str):
        handle = self.store.handle(node_id)
        if handle is None:
            raise KeyError(f"No display materialization exists for {node_id!r}")
        return handle

    def dispatch(self, request: dict[str, object]) -> object:
        method = str(request.get("method", ""))
        params = dict(request.get("params", {}))
        node_id = str(params["node_id"])
        if method == "schema":
            handle = self.store.handle(node_id)
            return asdict(handle) if handle is not None else None
        handle = self._handle(node_id)
        if method == "slice":
            return asdict(
                self.store.slice(
                    node_id,
                    revision_id=handle.revision_id,
                    row_start=int(params.get("row_start", 0)),
                    row_count=min(1000, max(0, int(params.get("row_count", 100)))),
                    sort_keys=tuple(
                        (str(item[0]), bool(item[1]))
                        for item in params.get("sort_keys", ())
                    ),
                    contains_filter=(
                        (str(params["filter_column"]), str(params["filter_text"]))
                        if params.get("filter_column") and params.get("filter_text")
                        else None
                    ),
                )
            )
        if method == "profile":
            return asdict(
                self.store.profile(
                    node_id, handle.revision_id, str(params["column"])
                )
            )
        raise ValueError(f"Unknown RPC method {method!r}")


def serve(workspace: Path) -> None:
    server = DisplayRpcServer(workspace)
    for line in sys.stdin:
        request: dict[str, object] = {}
        try:
            request = json.loads(line)
            response = {"id": request.get("id"), "result": server.dispatch(request)}
        except Exception as exc:
            response = {
                "id": request.get("id"),
                "error": f"{type(exc).__name__}: {exc}",
            }
        sys.stdout.write(json.dumps(response, default=str) + "\n")
        sys.stdout.flush()


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m onepiece.workbench_v2.rpc WORKSPACE.json")
    serve(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
