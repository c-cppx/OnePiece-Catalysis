from __future__ import annotations

import ast
import base64
import hashlib
import json
import math
import os
from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp
from ase import Atoms
from ase.constraints import FixConstraint

from onepiece.dftdataframe_import import crawl_ui_root_to_frame
from onepiece.nodes import NodeGraph
from onepiece.sources import read_dataset_path

DESKTOP_PROJECT_VERSION = 2
PROJECT_FORMAT = "onepiece-studio-project"
SNAPSHOT_FORMAT = "onepiece-safe-dataframe-json-v1"


@dataclass(frozen=True, slots=True)
class SourceDescriptor:
    node_id: str
    path: str
    key: str = "df"
    dataset_id: str = ""
    snapshot_key: str = ""

    def resolved_path(self, project_path: Path | None = None) -> Path:
        source = Path(self.path).expanduser()
        if not source.is_absolute() and project_path is not None:
            source = project_path.parent / source
        return source.resolve()


@dataclass(frozen=True, slots=True)
class ManagedTableDescriptor:
    name: str
    kind: str = "derived"
    snapshot_key: str = ""


@dataclass(frozen=True, slots=True)
class DesktopProject:
    graph: NodeGraph
    sources: tuple[SourceDescriptor, ...]
    managed_tables: tuple[ManagedTableDescriptor, ...] = ()
    project_version: int = DESKTOP_PROJECT_VERSION
    data_file: str = ""
    data_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": PROJECT_FORMAT,
            "project_version": self.project_version,
            "graph": self.graph.to_dict(),
            "data_file": self.data_file,
            "data_sha256": self.data_sha256,
            "sources": [
                {
                    "node_id": source.node_id,
                    "path": source.path,
                    "key": source.key,
                    "dataset_id": source.dataset_id,
                    "snapshot_key": source.snapshot_key,
                }
                for source in self.sources
            ],
            "managed_tables": [
                {
                    "name": table.name,
                    "kind": table.kind,
                    "snapshot_key": table.snapshot_key,
                }
                for table in self.managed_tables
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DesktopProject:
        version = int(payload.get("project_version", 0))
        if version != DESKTOP_PROJECT_VERSION:
            raise ValueError(
                f"Unsupported desktop project version: {version}. "
                "Open and resave the project with a compatible OnePiece Studio version."
            )
        if payload.get("format") != PROJECT_FORMAT:
            raise ValueError("This is not a OnePiece Studio project file")
        data_file = str(payload.get("data_file", ""))
        checksum = str(payload.get("data_sha256", ""))
        if not data_file or not checksum:
            raise ValueError("Project does not declare its HDF snapshot and checksum")
        return cls(
            graph=NodeGraph.from_dict(payload["graph"]),
            sources=tuple(SourceDescriptor(**item) for item in payload.get("sources", [])),
            managed_tables=tuple(
                ManagedTableDescriptor(**item) for item in payload.get("managed_tables", [])
            ),
            project_version=version,
            data_file=data_file,
            data_sha256=checksum,
        )


def project_data_path(project_path: str | Path) -> Path:
    target = Path(project_path).expanduser().resolve()
    name = target.name
    if name.endswith(".onepiece.json"):
        name = name[: -len(".onepiece.json")] + ".onepiece.h5"
    else:
        name = target.stem + ".onepiece.h5"
    return target.with_name(name)


def save_desktop_project(
    project: DesktopProject,
    path: str | Path,
    *,
    source_frames: Mapping[str, pd.DataFrame],
    managed_tables: Mapping[str, pd.DataFrame] | None = None,
    managed_table_kinds: Mapping[str, str] | None = None,
) -> Path:
    """Atomically save project metadata and safe HDF source snapshots.

    DataFrames are encoded as tagged JSON held in compressed HDF5 arrays. No
    pandas object block or pickle sidecar is written. Unsupported Python
    objects fail closed instead of being pickled implicitly.
    """
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    data_target = project_data_path(target)
    missing = sorted(set(source.node_id for source in project.sources) - set(source_frames))
    if missing:
        raise ValueError(f"Cannot save project; source DataFrames are missing for: {missing}")

    json_temporary = target.with_suffix(target.suffix + ".tmp")
    hdf_temporary = data_target.with_suffix(data_target.suffix + ".tmp")
    saved_sources = tuple(
        replace(source, snapshot_key=f"source_{index:04d}")
        for index, source in enumerate(project.sources)
    )
    tables = dict(managed_tables or {})
    kinds = dict(managed_table_kinds or {})
    saved_managed_tables = tuple(
        ManagedTableDescriptor(
            name=name,
            kind=kinds.get(name, "derived"),
            snapshot_key=f"managed_{index:04d}",
        )
        for index, name in enumerate(sorted(tables))
    )
    try:
        _write_snapshot_hdf(
            hdf_temporary,
            {source.snapshot_key: source_frames[source.node_id] for source in saved_sources}
            | {
                table.snapshot_key: tables[table.name]
                for table in saved_managed_tables
            },
        )
        checksum = _file_sha256(hdf_temporary)
        saved_project = replace(
            project,
            sources=saved_sources,
            managed_tables=saved_managed_tables,
            project_version=DESKTOP_PROJECT_VERSION,
            data_file=data_target.name,
            data_sha256=checksum,
        )
        json_temporary.write_text(
            json.dumps(saved_project.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        DesktopProject.from_dict(json.loads(json_temporary.read_text(encoding="utf-8")))
        _read_snapshot_hdf(hdf_temporary, saved_project.sources)
        _read_managed_tables_hdf(hdf_temporary, saved_project.managed_tables)
        hdf_temporary.replace(data_target)
        json_temporary.replace(target)
    except Exception:
        json_temporary.unlink(missing_ok=True)
        hdf_temporary.unlink(missing_ok=True)
        raise
    return target


def load_desktop_project(path: str | Path) -> DesktopProject:
    source = Path(path).expanduser().resolve()
    return DesktopProject.from_dict(json.loads(source.read_text(encoding="utf-8")))


def load_project_frames(
    project: DesktopProject, *, project_path: str | Path
) -> dict[str, pd.DataFrame]:
    metadata_path = Path(project_path).expanduser().resolve()
    data_path = (metadata_path.parent / project.data_file).resolve()
    if data_path.parent != metadata_path.parent:
        raise ValueError("Project HDF path must remain beside the project JSON file")
    if not data_path.is_file():
        raise FileNotFoundError(f"Project HDF snapshot not found: {data_path}")
    checksum = _file_sha256(data_path)
    if checksum != project.data_sha256:
        raise ValueError(
            f"Project HDF checksum mismatch for {data_path.name}; expected "
            f"{project.data_sha256}, found {checksum}"
        )
    snapshots = _read_snapshot_hdf(data_path, project.sources)
    return {source.node_id: snapshots[source.snapshot_key] for source in project.sources}


def load_project_managed_tables(
    project: DesktopProject, *, project_path: str | Path
) -> dict[str, pd.DataFrame]:
    metadata_path = Path(project_path).expanduser().resolve()
    data_path = (metadata_path.parent / project.data_file).resolve()
    if data_path.parent != metadata_path.parent:
        raise ValueError("Project HDF path must remain beside the project JSON file")
    if not data_path.is_file():
        raise FileNotFoundError(f"Project HDF snapshot not found: {data_path}")
    if _file_sha256(data_path) != project.data_sha256:
        raise ValueError(f"Project HDF checksum mismatch for {data_path.name}")
    return _read_managed_tables_hdf(data_path, project.managed_tables)


def load_source_frame(
    descriptor: SourceDescriptor,
    *,
    project_path: Path | None = None,
    include_charge_summary: bool = False,
    include_dos_summary: bool = False,
) -> pd.DataFrame:
    """Load a source for initial import, before it is saved into a project."""
    source = descriptor.resolved_path(project_path)
    if source.is_dir():
        return crawl_ui_root_to_frame(
            source,
            include_charge_summary=include_charge_summary,
            include_dos_summary=include_dos_summary,
        )
    return read_dataset_path(source, key=descriptor.key)


def _write_snapshot_hdf(path: Path, frames: Mapping[str, pd.DataFrame]) -> None:
    import tables

    with tables.open_file(path, mode="w", title="OnePiece Studio safe project snapshot") as hdf:
        hdf.root._v_attrs.project_format = PROJECT_FORMAT
        hdf.root._v_attrs.snapshot_format = SNAPSHOT_FORMAT
        group = hdf.create_group("/", "sources")
        filters = tables.Filters(complevel=5, complib="zlib", shuffle=True)
        for key, frame in frames.items():
            payload = json.dumps(
                _encode_frame(frame), ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            array = np.frombuffer(payload, dtype=np.uint8)
            node = hdf.create_carray(
                group,
                key,
                atom=tables.UInt8Atom(),
                shape=(max(1, len(array)),),
                filters=filters,
            )
            if len(array):
                node[: len(array)] = array
            node._v_attrs.payload_bytes = len(array)
            node._v_attrs.frame_rows = len(frame)
            node._v_attrs.frame_columns = len(frame.columns)
            node._v_attrs.frame_fingerprint = hashlib.sha256(payload).hexdigest()


def dataframe_snapshot_fingerprint(frame: pd.DataFrame) -> str:
    """Hash the same safe, deterministic representation persisted in snapshots."""

    payload = json.dumps(
        _encode_frame(frame), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


NODE_DELTA_FORMAT = "onepiece-node-delta-v1"


def write_node_delta(
    cache_directory: Path,
    node_id: str,
    frame: pd.DataFrame,
    root_frame: pd.DataFrame,
    materialization_key: str,
) -> Path:
    """Save one frame as root-column references plus new or modified columns."""

    from onepiece.workbench_v2.frame import ensure_workflow_name_identity

    current = ensure_workflow_name_identity(pd.DataFrame(frame))
    root = ensure_workflow_name_identity(pd.DataFrame(root_frame))
    names = current["Name"].astype(str).tolist()
    root_names = set(root["Name"].astype(str))
    root_columns: list[str] = []
    materialized: dict[str, list[dict[str, Any]]] = {}
    for column in current.columns:
        can_reference = column in root.columns and all(name in root_names for name in names)
        if can_reference:
            can_reference = all(
                _snapshot_values_equal(left, right)
                for left, right in zip(
                    current[column].tolist(),
                    root.loc[names, column].tolist(),
                    strict=True,
                )
            )
        if can_reference:
            root_columns.append(str(column))
        else:
            materialized[str(column)] = [
                _encode_value(value, location=f"node {node_id!r}, column {column!r}")
                for value in current[column].tolist()
            ]
    payload = {
        "format": NODE_DELTA_FORMAT,
        "node_id": node_id,
        "materialization_key": materialization_key,
        "names": names,
        "columns": list(map(str, current.columns)),
        "dtypes": {str(column): str(current[column].dtype) for column in current.columns},
        "root_columns": root_columns,
        "materialized_columns": materialized,
    }
    cache_directory.mkdir(parents=True, exist_ok=True)
    destination = cache_directory / (
        hashlib.sha256(node_id.encode("utf-8")).hexdigest() + ".json"
    )
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, destination)
    return destination


def read_node_delta(path: Path, root_frame: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct a derived frame from its root frame and saved deltas."""

    from onepiece.workbench_v2.frame import ensure_workflow_name_identity

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != NODE_DELTA_FORMAT:
        raise ValueError(f"Unsupported node delta format: {path}")
    root = ensure_workflow_name_identity(pd.DataFrame(root_frame))
    names = list(map(str, payload["names"]))
    result = pd.DataFrame(index=pd.Index(names, name="__onepiece_name__"))
    for column in payload.get("root_columns", ()):
        result[str(column)] = root.loc[names, str(column)].tolist()
    for column, values in dict(payload.get("materialized_columns", {})).items():
        result[str(column)] = [_decode_value(value) for value in values]
    result = result.loc[:, list(map(str, payload["columns"]))]
    for column, dtype in dict(payload.get("dtypes", {})).items():
        if dtype != "object":
            try:
                result[column] = result[column].astype(dtype)
            except (TypeError, ValueError):
                pass
    return ensure_workflow_name_identity(result)


def node_delta_inventory(cache_directory: Path) -> dict[str, tuple[Path, str]]:
    """Read node ids and keys without decoding cached DataFrame values."""

    result: dict[str, tuple[Path, str]] = {}
    if not cache_directory.is_dir():
        return result
    for path in cache_directory.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if payload.get("format") == NODE_DELTA_FORMAT:
            result[str(payload["node_id"])] = (
                path,
                str(payload["materialization_key"]),
            )
    return result


def _snapshot_values_equal(left: object, right: object) -> bool:
    if left is right:
        return True
    try:
        if bool(pd.isna(left)) and bool(pd.isna(right)):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return bool(np.array_equal(left, right, equal_nan=True))
        except (TypeError, ValueError):
            return False
    try:
        equal = left == right
        return bool(equal) if np.isscalar(equal) else False
    except (TypeError, ValueError):
        return False


def _upsert_snapshot_frame(path: Path, key: str, frame: pd.DataFrame) -> None:
    """Synchronously replace one DataFrame in an existing safe snapshot."""
    import tables

    payload = json.dumps(
        _encode_frame(frame), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    array = np.frombuffer(payload, dtype=np.uint8)
    with tables.open_file(path, mode="a") as hdf:
        group = hdf.root.sources
        try:
            existing = hdf.get_node(f"/sources/{key}")
        except tables.NoSuchNodeError:
            existing = None
        if existing is not None:
            hdf.remove_node(existing)
        filters = tables.Filters(complevel=5, complib="zlib", shuffle=True)
        node = hdf.create_carray(
            group,
            key,
            atom=tables.UInt8Atom(),
            shape=(max(1, len(array)),),
            filters=filters,
        )
        if len(array):
            node[: len(array)] = array
        node._v_attrs.payload_bytes = len(array)
        node._v_attrs.frame_rows = len(frame)
        node._v_attrs.frame_columns = len(frame.columns)
        node._v_attrs.frame_fingerprint = hashlib.sha256(payload).hexdigest()


class LazySnapshotFrames(MutableMapping[str, pd.DataFrame]):
    """Load saved DataFrames individually when the UI first needs them."""

    def __init__(self, path: Path, keys: tuple[str, ...]) -> None:
        import tables

        self.path = path
        self._keys = list(keys)
        self._cache: dict[str, pd.DataFrame] = {}
        self._shapes: dict[str, tuple[int, int] | None] = {}
        with tables.open_file(path, mode="r") as hdf:
            if getattr(hdf.root._v_attrs, "project_format", "") != PROJECT_FORMAT:
                raise ValueError(f"Not a OnePiece Studio HDF snapshot: {path}")
            if getattr(hdf.root._v_attrs, "snapshot_format", "") != SNAPSHOT_FORMAT:
                raise ValueError(f"Unsupported OnePiece Studio HDF snapshot format: {path}")
            for key in keys:
                try:
                    node = hdf.get_node(f"/sources/{key}")
                except tables.NoSuchNodeError as exc:
                    raise ValueError(
                        f"HDF snapshot is missing DataFrame {key!r} at /sources/{key}"
                    ) from exc
                rows = getattr(node._v_attrs, "frame_rows", None)
                columns = getattr(node._v_attrs, "frame_columns", None)
                self._shapes[key] = (
                    (int(rows), int(columns))
                    if rows is not None and columns is not None
                    else None
                )

    def __getitem__(self, key: str) -> pd.DataFrame:
        if key not in self._keys:
            raise KeyError(key)
        if key not in self._cache:
            self._cache[key] = _read_snapshot_frame(self.path, key)
            self._shapes[key] = self._cache[key].shape
        return self._cache[key]

    def __setitem__(self, key: str, value: pd.DataFrame) -> None:
        if key not in self._keys:
            self._keys.append(key)
        self._cache[key] = value
        self._shapes[key] = value.shape

    def __delitem__(self, key: str) -> None:
        if key not in self._keys:
            raise KeyError(key)
        self._keys.remove(key)
        self._cache.pop(key, None)
        self._shapes.pop(key, None)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def shape_for(self, key: str) -> tuple[int, int] | None:
        return self._shapes.get(key)

    @property
    def loaded_keys(self) -> tuple[str, ...]:
        """Return keys already decoded in this process."""
        return tuple(self._cache)


def _read_snapshot_frame(path: Path, key: str) -> pd.DataFrame:
    import tables

    with tables.open_file(path, mode="r") as hdf:
        try:
            node = hdf.get_node(f"/sources/{key}")
        except tables.NoSuchNodeError as exc:
            raise ValueError(
                f"HDF snapshot is missing DataFrame {key!r} at /sources/{key}"
            ) from exc
        length = int(node._v_attrs.payload_bytes)
        payload = bytes(node[:length]).decode("utf-8")
    return _decode_frame(json.loads(payload))


def _read_snapshot_hdf(
    path: Path, sources: tuple[SourceDescriptor, ...]
) -> dict[str, pd.DataFrame]:
    import tables

    result: dict[str, pd.DataFrame] = {}
    with tables.open_file(path, mode="r") as hdf:
        if getattr(hdf.root._v_attrs, "project_format", "") != PROJECT_FORMAT:
            raise ValueError(f"Not a OnePiece Studio HDF snapshot: {path}")
        if getattr(hdf.root._v_attrs, "snapshot_format", "") != SNAPSHOT_FORMAT:
            raise ValueError(f"Unsupported OnePiece Studio HDF snapshot format: {path}")
        for source in sources:
            if not source.snapshot_key:
                raise ValueError(f"Source {source.node_id!r} has no HDF snapshot key")
            try:
                node = hdf.get_node(f"/sources/{source.snapshot_key}")
            except tables.NoSuchNodeError as exc:
                raise ValueError(
                    f"HDF snapshot is missing source {source.node_id!r} "
                    f"at /sources/{source.snapshot_key}"
                ) from exc
            length = int(node._v_attrs.payload_bytes)
            payload = bytes(node[:length]).decode("utf-8")
            result[source.snapshot_key] = _decode_frame(json.loads(payload))
    return result


def _read_managed_tables_hdf(
    path: Path, tables_to_read: tuple[ManagedTableDescriptor, ...]
) -> dict[str, pd.DataFrame]:
    import tables

    result: dict[str, pd.DataFrame] = {}
    with tables.open_file(path, mode="r") as hdf:
        for table in tables_to_read:
            try:
                node = hdf.get_node(f"/sources/{table.snapshot_key}")
            except tables.NoSuchNodeError as exc:
                raise ValueError(
                    f"HDF snapshot is missing managed table {table.name!r}"
                ) from exc
            length = int(node._v_attrs.payload_bytes)
            payload = bytes(node[:length]).decode("utf-8")
            result[table.name] = _decode_frame(json.loads(payload))
    return result


def _encode_frame(frame: pd.DataFrame) -> dict[str, Any]:
    if not frame.columns.is_unique:
        raise ValueError("Cannot save a DataFrame with duplicate column names")
    if not all(isinstance(column, str) for column in frame.columns):
        raise TypeError("Project DataFrame column names must be strings")
    if isinstance(frame.index, pd.MultiIndex):
        index_rows = frame.index.tolist()
    else:
        index_rows = [(value,) for value in frame.index.tolist()]
    return {
        "format": SNAPSHOT_FORMAT,
        "columns": list(frame.columns),
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "index_names": list(frame.index.names),
        "index": [[_encode_value(value) for value in values] for values in index_rows],
        "data": [
            [
                _encode_value(value, location=f"row {row_index}, column {column!r}")
                for column, value in row.items()
            ]
            for row_index, (_, row) in enumerate(frame.iterrows())
        ],
    }


def _decode_frame(payload: Mapping[str, Any]) -> pd.DataFrame:
    if payload.get("format") != SNAPSHOT_FORMAT:
        raise ValueError("Unsupported DataFrame snapshot payload")
    columns = list(payload["columns"])
    data = [[_decode_value(value) for value in row] for row in payload["data"]]
    frame = pd.DataFrame(data, columns=columns)
    for column, dtype in zip(columns, payload.get("dtypes", []), strict=True):
        if dtype != "object":
            try:
                frame[column] = frame[column].astype(dtype)
            except (TypeError, ValueError):
                pass
    index_rows = [[_decode_value(value) for value in row] for row in payload["index"]]
    names = list(payload.get("index_names", [None]))
    if len(names) > 1:
        frame.index = pd.MultiIndex.from_tuples([tuple(row) for row in index_rows], names=names)
    else:
        frame.index = pd.Index([row[0] for row in index_rows], name=names[0] if names else None)
    return frame


def _encode_value(value: Any, *, location: str = "value") -> dict[str, Any]:
    if value is None or value is pd.NA or value is pd.NaT:
        return {"type": "null"}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Atoms):
        return {"type": "ase.Atoms", "value": _json_tree(value.todict(), location=location)}
    if isinstance(value, sp.Basic):
        return {"type": "sympy.expression", "value": sp.sstr(value)}
    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, int):
        return {"type": "int", "value": value}
    if isinstance(value, float):
        if math.isnan(value):
            return {"type": "float", "value": "nan"}
        if math.isinf(value):
            return {"type": "float", "value": "inf" if value > 0 else "-inf"}
        return {"type": "float", "value": value}
    if isinstance(value, str):
        return {"type": "str", "value": value}
    if isinstance(value, bytes):
        return {"type": "bytes", "value": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return {"type": "datetime", "value": value.isoformat()}
    if isinstance(value, Path):
        return {"type": "path", "value": str(value)}
    if isinstance(value, dict):
        return {"type": "dict", "value": _json_tree(value, location=location)}
    if isinstance(value, list):
        return {"type": "list", "value": _json_tree(value, location=location)}
    if isinstance(value, tuple):
        return {"type": "tuple", "value": _json_tree(list(value), location=location)}
    raise TypeError(
        f"Cannot safely save {location}: unsupported {type(value).__module__}."
        f"{type(value).__name__}. No pickle fallback is permitted."
    )


def _decode_value(payload: Mapping[str, Any]) -> Any:
    kind = payload["type"]
    value = payload.get("value")
    if kind == "null":
        return None
    if kind in {"bool", "int", "str"}:
        return value
    if kind == "float":
        return {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}.get(value, value)
    if kind == "bytes":
        return base64.b64decode(value)
    if kind == "datetime":
        return pd.Timestamp(value)
    if kind == "path":
        return Path(value)
    if kind in {"dict", "list"}:
        return _from_json_tree(value)
    if kind == "tuple":
        return tuple(_from_json_tree(value))
    if kind == "ase.Atoms":
        return Atoms.fromdict(_from_json_tree(value))
    if kind == "sympy.expression":
        return _safe_sympy_expression(str(value))
    raise ValueError(f"Unknown safe HDF value type: {kind!r}")


def _json_tree(value: Any, *, location: str) -> Any:
    if isinstance(value, np.ndarray):
        return {
            "__onepiece_type__": "ndarray",
            "dtype": str(value.dtype),
            "value": value.tolist(),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, FixConstraint):
        return {
            "__onepiece_type__": "ase.constraint",
            "value": _json_tree(value.todict(), location=location),
        }
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            return {
                "__onepiece_type__": "mapping",
                "items": [
                    [
                        _encode_value(key, location=f"{location} dictionary key"),
                        _json_tree(item, location=location),
                    ]
                    for key, item in value.items()
                ],
            }
        return {key: _json_tree(item, location=location) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_tree(item, location=location) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(
        f"Cannot safely save {location}: nested value has unsupported type "
        f"{type(value).__module__}.{type(value).__name__}"
    )


def _from_json_tree(value: Any) -> Any:
    if isinstance(value, dict) and value.get("__onepiece_type__") == "ndarray":
        return np.asarray(value["value"], dtype=value["dtype"])
    if isinstance(value, dict) and value.get("__onepiece_type__") == "mapping":
        return {
            _decode_value(key): _from_json_tree(item)
            for key, item in value["items"]
        }
    if isinstance(value, dict) and value.get("__onepiece_type__") == "ase.constraint":
        # Atoms.fromdict owns reconstruction and validates the named ASE
        # constraint; keep the declarative dictionary at this layer.
        return _from_json_tree(value["value"])
    if isinstance(value, dict):
        return {key: _from_json_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_from_json_tree(item) for item in value]
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_sympy_expression(text: str) -> sp.Basic:
    """Parse the arithmetic grammar used by saved OnePiece expressions."""
    tree = ast.parse(text, mode="eval")
    symbols: dict[str, sp.Symbol] = {"T": sp.Symbol("T", positive=True)}
    functions = {"log": sp.log, "exp": sp.exp, "sqrt": sp.sqrt}

    def convert(node: ast.AST) -> sp.Basic:
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return sp.Float(node.value)
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise ValueError("Unsafe symbolic name")
            return symbols.setdefault(node.id, sp.Symbol(node.id))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = convert(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left, right = convert(node.left), convert(node.right)
            operations = {
                ast.Add: lambda: left + right,
                ast.Sub: lambda: left - right,
                ast.Mult: lambda: left * right,
                ast.Div: lambda: left / right,
                ast.Pow: lambda: left**right,
            }
            try:
                return operations[type(node.op)]()
            except KeyError as exc:
                raise ValueError("Unsupported symbolic operator") from exc
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in functions
            and len(node.args) == 1
            and not node.keywords
        ):
            return functions[node.func.id](convert(node.args[0]))
        raise ValueError(f"Unsupported symbolic syntax: {type(node).__name__}")

    return sp.simplify(convert(tree.body))
