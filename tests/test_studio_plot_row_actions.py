from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from ase import Atoms
from onepiece_studio.ui import row_actions


class _FakeStreamlit:
    def __init__(self) -> None:
        self.session_state: dict[str, Any] = {}
        self.successes: list[str] = []
        self.errors: list[str] = []

    def success(self, message: str) -> None:
        self.successes.append(message)

    def error(self, message: str) -> None:
        self.errors.append(message)


def _selection(index: int | str) -> dict[str, Any]:
    return {"selection": {"points": [{"customdata": [index]}]}}


def test_aggregate_plot_mark_has_no_selected_row() -> None:
    assert row_actions.selected_plot_index(_selection("")) is None


def test_plot_selection_opens_materialized_structure_once_per_selection(
    monkeypatch: Any,
) -> None:
    frame = pd.DataFrame(
        {"Name": ["Ni top"], "struc": [Atoms("Ni")]},
        index=[7],
    )
    st = _FakeStreamlit()
    opened: list[tuple[Any, str]] = []

    def fake_open(value: Any, *, label: str) -> Path:
        opened.append((value, label))
        return Path("/tmp/selected.traj")

    monkeypatch.setattr(row_actions, "open_atoms_in_ase", fake_open)

    assert row_actions.open_selected_plot_atoms(
        st, _selection(7), frame, key_prefix="ranking"
    ) == 7
    row_actions.open_selected_plot_atoms(st, _selection(7), frame, key_prefix="ranking")

    assert opened == [(frame.loc[7, "struc"], "Ni top")]
    assert len(st.successes) == 1
    assert st.errors == []

    row_actions.open_selected_plot_atoms(st, {}, frame, key_prefix="ranking")
    row_actions.open_selected_plot_atoms(st, _selection(7), frame, key_prefix="ranking")
    assert len(opened) == 2


def test_plot_selection_without_materialized_structure_does_not_open(
    monkeypatch: Any,
) -> None:
    frame = pd.DataFrame({"Name": ["Ni top"], "Path": ["/not/an/input"]}, index=[7])
    st = _FakeStreamlit()
    opened: list[Any] = []
    monkeypatch.setattr(
        row_actions,
        "open_atoms_in_ase",
        lambda value, *, label: opened.append((value, label)),
    )

    assert row_actions.open_selected_plot_atoms(
        st, _selection(7), frame, key_prefix="ranking"
    ) == 7
    assert opened == []
    assert st.successes == []
    assert st.errors == []
