from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from onepiece_studio.adapters import HDFSource

from onepiece.dftdataframe_import import write_evaluation_hdf
from onepiece.evaluation import (
    EVALUATION_HDF_SCHEMA_VERSION,
    evaluation_schema_fingerprint,
    read_evaluation_hdf,
    validate_evaluation_frame,
)
from onepiece.sources.core import read_hdf_path


def _write_hdf(path: Path, key: str = "df") -> pd.DataFrame:
    frame = pd.DataFrame({"Name": ["a", "b"], "E": [1.0, 2.0]})
    frame.to_hdf(path, key=key)
    return frame


def test_read_hdf_path_reads_frame(tmp_path: Path) -> None:
    hdf_path = tmp_path / "data.hdf"
    _write_hdf(hdf_path)

    frame = read_hdf_path(hdf_path, key="df")

    assert list(frame["E"]) == [1.0, 2.0]


def test_read_hdf_path_missing_file_names_the_path(tmp_path: Path) -> None:
    missing = tmp_path / "nope.hdf"

    with pytest.raises(FileNotFoundError, match="nope.hdf"):
        read_hdf_path(missing, key="df")


def test_read_hdf_path_wrong_key_lists_available_keys(tmp_path: Path) -> None:
    hdf_path = tmp_path / "data.hdf"
    _write_hdf(hdf_path, key="results")

    with pytest.raises(RuntimeError, match="Available keys: results"):
        read_hdf_path(hdf_path, key="df")


def test_read_hdf_path_unreadable_file_raises_friendly_error(tmp_path: Path) -> None:
    bogus = tmp_path / "not_really.hdf"
    bogus.write_bytes(b"this is not an HDF file")

    with pytest.raises(RuntimeError, match="Could not load HDF file"):
        read_hdf_path(bogus, key="df")


def test_hdf_source_delegates_to_single_read_path(tmp_path: Path) -> None:
    hdf_path = tmp_path / "data.hdf"
    _write_hdf(hdf_path)

    loaded = HDFSource(path=hdf_path).load()

    assert list(loaded["E"]) == [1.0, 2.0]
    assert loaded.index.name == "Name"


def test_hdf_source_propagates_friendly_key_error(tmp_path: Path) -> None:
    hdf_path = tmp_path / "data.hdf"
    _write_hdf(hdf_path, key="results")

    with pytest.raises(RuntimeError, match="Available keys: results"):
        HDFSource(path=hdf_path, key="df").load()


def test_read_evaluation_hdf_reports_missing_capability_columns(tmp_path: Path) -> None:
    hdf_path = tmp_path / "evaluation.hdf"
    frame = pd.DataFrame(
        {
            "Name": ["a"],
            "E": [1.0],
            "Formula": ["H2"],
            "Path": ["/missing/calculation"],
            "relative_path": ["calculation"],
            "source_hdf": [str(hdf_path)],
            "source_row": [0],
            "crawl_label": ["test"],
            "evaluation_status": ["included"],
            "evaluation_filter_reasons": [""],
        }
    )
    write_evaluation_hdf(frame, hdf_path)

    report = validate_evaluation_frame(frame, capabilities=("base", "charges"))

    assert report.loc[report["capability"].eq("base"), "status"].tolist() == ["ok"]
    assert report.loc[report["capability"].eq("charges"), "status"].tolist() == ["missing"]
    with pytest.raises(ValueError, match="atomic_charges"):
        read_evaluation_hdf(hdf_path, capabilities=("base", "charges"))


def test_read_evaluation_hdf_stores_attrs_as_plain_records(tmp_path: Path) -> None:
    hdf_path = tmp_path / "evaluation.hdf"
    frame = pd.DataFrame(
        {
            "Name": ["a"],
            "E": [1.0],
            "Formula": ["H2"],
            "Path": ["/missing/calculation"],
            "relative_path": ["calculation"],
            "source_hdf": [str(hdf_path)],
            "source_row": [0],
            "crawl_label": ["test"],
            "evaluation_status": ["included"],
            "evaluation_filter_reasons": [""],
        }
    )
    write_evaluation_hdf(frame, hdf_path)

    loaded = read_evaluation_hdf(hdf_path)

    assert isinstance(loaded.attrs["onepiece_evaluation_validation"], list)
    assert loaded.attrs["onepiece_evaluation_contract"]["schema_version"] == EVALUATION_HDF_SCHEMA_VERSION
    pd.concat([loaded.iloc[:1].copy(), loaded.iloc[:1].copy()], ignore_index=True)


def test_read_evaluation_hdf_requires_manifest_contract_by_default(tmp_path: Path) -> None:
    hdf_path = tmp_path / "legacy.hdf"
    frame = _base_evaluation_frame(hdf_path)
    frame.to_hdf(hdf_path, key="df")

    with pytest.raises(ValueError, match="has no 'manifest' contract key"):
        read_evaluation_hdf(hdf_path)

    loaded = read_evaluation_hdf(hdf_path, require_contract=False)
    assert loaded.attrs["onepiece_evaluation_contract"] == {}


def test_read_evaluation_hdf_rejects_contract_row_count_mismatch(tmp_path: Path) -> None:
    hdf_path = tmp_path / "evaluation.hdf"
    frame = _base_evaluation_frame(hdf_path)
    write_evaluation_hdf(frame, hdf_path)
    manifest = pd.read_hdf(hdf_path, key="manifest")
    payload = json.loads(manifest.loc[0, "manifest_json"])
    payload["rows"] = 99
    pd.DataFrame([{"manifest_json": json.dumps(payload)}]).to_hdf(
        hdf_path, key="manifest", mode="a", format="fixed"
    )

    with pytest.raises(ValueError, match="declares 99 rows, loaded 1"):
        read_evaluation_hdf(hdf_path)


def test_write_evaluation_hdf_records_reproducible_schema_contract(tmp_path: Path) -> None:
    hdf_path = tmp_path / "evaluation.hdf"
    frame = _base_evaluation_frame(hdf_path)
    write_evaluation_hdf(
        frame,
        hdf_path,
        manifest={"schema_version": "chapter3.evaluation_hdf.v1", "source_stage": "crawl"},
    )

    stored = pd.read_hdf(hdf_path, key="df")
    payload = json.loads(pd.read_hdf(hdf_path, key="manifest").loc[0, "manifest_json"])

    assert payload["schema_version"] == EVALUATION_HDF_SCHEMA_VERSION
    assert payload["application_schema_version"] == "chapter3.evaluation_hdf.v1"
    assert payload["hdf_key"] == "df"
    assert payload["rows"] == 1
    assert payload["columns"] == stored.columns.tolist()
    assert payload["column_dtypes"] == {
        str(column): str(stored[column].dtype) for column in stored.columns
    }
    assert payload["schema_fingerprint"] == evaluation_schema_fingerprint(stored)
    assert "base" in payload["capabilities"]


def _base_evaluation_frame(hdf_path: Path) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Name": ["a"],
            "E": [1.0],
            "Formula": ["H2"],
            "Path": ["/missing/calculation"],
            "relative_path": ["calculation"],
            "source_hdf": [str(hdf_path)],
            "source_row": [0],
            "crawl_label": ["test"],
            "evaluation_status": ["included"],
            "evaluation_filter_reasons": [""],
        }
    )
