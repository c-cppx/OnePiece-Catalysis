"""The single workflow data object used by OnePiece Studio V2."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from onepiece.dataframe_normalization import drop_all_missing_columns


@dataclass(frozen=True, slots=True)
class OnePieceFrameMetadata:
    """Small immutable metadata attached to a workflow DataFrame revision."""

    frame_id: str = field(default_factory=lambda: uuid4().hex)
    revision_id: str = field(default_factory=lambda: uuid4().hex)
    parent_revisions: tuple[str, ...] = ()
    source_fingerprints: tuple[str, ...] = ()
    provenance_id: str | None = None
    reference_conventions: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def next_revision(
        self,
        *,
        parents: Sequence[str],
        provenance_id: str,
        source_fingerprints: Sequence[str] = (),
    ) -> OnePieceFrameMetadata:
        return replace(
            self,
            revision_id=uuid4().hex,
            parent_revisions=tuple(parents),
            provenance_id=provenance_id,
            source_fingerprints=tuple(source_fingerprints),
        )


class OnePieceFrame(pd.DataFrame):
    """A pandas DataFrame with versioned OnePiece workflow metadata."""

    _metadata = ["onepiece_meta"]

    def __init__(self, *args: Any, onepiece_meta: OnePieceFrameMetadata | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.onepiece_meta = onepiece_meta or OnePieceFrameMetadata()

    @property
    def _constructor(self):  # type: ignore[override]
        return OnePieceFrame

    @property
    def _constructor_sliced(self):  # type: ignore[override]
        return pd.Series


def as_onepiece_frame(
    frame: pd.DataFrame,
    *,
    metadata: OnePieceFrameMetadata | None = None,
    copy: bool = False,
) -> OnePieceDataFrame:
    """Normalize any pandas DataFrame to the workflow subclass.

    Metadata is supplied by the executor instead of being trusted from an
    arbitrary pandas result.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("A OnePiece workflow operation must return a pandas DataFrame")
    values = frame.copy(deep=True) if copy else frame.copy(deep=False)
    is_atom_frame = (
        isinstance(values.index, pd.MultiIndex)
        and values.index.nlevels == 2
        and values.index.names[1] == "atom_index"
    )
    # Atom Frames have a stable scientific schema. A property such as final
    # magnetic moment may be unavailable for every atom in one dataset, but
    # the explicit all-missing column is still meaningful capability metadata.
    if not is_atom_frame:
        values = drop_all_missing_columns(values)
    values = ensure_workflow_name_identity(values)
    result = OnePieceFrame(values)
    result.index = values.index.copy()
    result.columns = values.columns.copy()
    result.onepiece_meta = metadata or OnePieceFrameMetadata()
    return result


def ensure_workflow_name_identity(frame: pd.DataFrame) -> pd.DataFrame:
    """Use the canonical calculation or atom identity for a V2 frame.

    Calculation Frames use one ``Name`` index. Atom Frames are recognized by
    an existing two-level index whose second level is ``atom_index``; those
    retain the composite ``(Name, atom_index)`` identity through execution.
    """

    result = frame.copy(deep=False)
    if isinstance(result.index, pd.MultiIndex) and result.index.nlevels == 2:
        first_level, second_level = result.index.names
        if second_level == "atom_index" and first_level in {
            "Name",
            "calculation_name",
            "__onepiece_name__",
        }:
            if "Name" not in result.columns:
                if "calculation_name" in result.columns:
                    result.insert(0, "Name", result["calculation_name"])
                else:
                    result.insert(0, "Name", result.index.get_level_values(0))
            if "atom_index" not in result.columns:
                result.insert(1, "atom_index", result.index.get_level_values(1))
            names = result["Name"].astype("string").str.strip()
            if names.isna().any() or names.eq("").any():
                raise ValueError("Every V2 Atom Frame row must have a non-empty Name")
            atom_indices = pd.to_numeric(result["atom_index"], errors="raise")
            if (atom_indices < 0).any() or (atom_indices % 1 != 0).any():
                raise ValueError("Atom Frame atom_index values must be non-negative integers")
            result["Name"] = names.astype(str)
            result["atom_index"] = atom_indices.astype(int)
            if result.duplicated(["Name", "atom_index"]).any():
                raise ValueError("Atom Frame (Name, atom_index) identities must be unique")
            result.index = pd.MultiIndex.from_arrays(
                [result["Name"], result["atom_index"]],
                names=["__onepiece_name__", "atom_index"],
            )
            return result
    if "Name" not in result.columns:
        semantic_columns = tuple(
            column
            for column in ("species", "gas_species", "reference_name", "product")
            if column in result.columns
        )
        names: list[str] = []
        for _, row in result.iterrows():
            if semantic_columns:
                name = ":".join(str(row[column]) for column in semantic_columns)
            else:
                payload = json.dumps(
                    {str(column): str(row[column]) for column in result.columns},
                    sort_keys=True,
                    separators=(",", ":"),
                )
                name = f"generated-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:20]}"
            names.append(name)
        result.insert(0, "Name", names)
    names = result["Name"].astype("string").str.strip()
    if names.isna().any() or names.eq("").any():
        raise ValueError("Every V2 DataFrame row must have a non-empty Name")
    result["Name"] = names.astype(str)
    result.index = pd.Index(result["Name"], name="__onepiece_name__")
    return result


# Transitional descriptive alias. The public V2 object is OnePieceFrame; the
# longer name remains importable for code written during the V2 prototype.
OnePieceDataFrame = OnePieceFrame


_ALIGNED_MISSING_COLUMNS_ATTR = "onepiece_aligned_missing_columns"
INPUT_SCHEMA_ALIGNMENT_VERSION = "2-name-identity"
ROW_LINEAGE_VERSION = "1-hidden-root-uids"


def align_input_columns(
    frames: Sequence[OnePieceDataFrame],
) -> tuple[OnePieceDataFrame, ...]:
    """Return multi-input operation frames with the same ordered columns.

    Columns are ordered by first appearance across the inputs. A column absent
    from an input is added to that input with NaN values. The executor uses
    these temporary copies, so materialized source nodes are never mutated.
    """

    inputs = tuple(frames)
    if len(inputs) < 2:
        return inputs

    columns: list[object] = []
    seen: set[object] = set()
    for frame in inputs:
        for column in frame.columns:
            if column not in seen:
                seen.add(column)
                columns.append(column)

    aligned: list[OnePieceDataFrame] = []
    for frame in inputs:
        result = frame.copy(deep=True)
        missing = tuple(column for column in columns if column not in result.columns)
        for column in missing:
            result[column] = np.nan
        result = result.loc[:, columns]
        result.attrs[_ALIGNED_MISSING_COLUMNS_ATTR] = missing
        aligned.append(result)
    return tuple(aligned)
