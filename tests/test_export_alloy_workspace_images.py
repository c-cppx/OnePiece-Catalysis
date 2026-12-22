from __future__ import annotations

import pytest
from onepiece.workbench_v2 import ViewSpec
from scripts.export_alloy_workspace_images import _image_filename


def test_saved_view_export_uses_manually_chosen_png_filename() -> None:
    view = ViewSpec(
        id="internal_saved_view_id",
        source_nodes=("source",),
        view_type="phase_temperature",
        parameters={"config": {"export_name": "CuZn_111_pH2_over_pH2O_vs_T"}},
    )

    assert _image_filename(view) == "CuZn_111_pH2_over_pH2O_vs_T.png"


@pytest.mark.parametrize("name", ("folder/plot.png", "folder\\plot.png", "plot.svg"))
def test_saved_view_export_rejects_paths_and_non_png_names(name: str) -> None:
    view = ViewSpec(
        id="internal_saved_view_id",
        source_nodes=("source",),
        view_type="phase_temperature",
        parameters={"config": {"export_name": name}},
    )

    with pytest.raises(ValueError):
        _image_filename(view)


def test_legacy_saved_view_without_export_name_uses_internal_id() -> None:
    view = ViewSpec(
        id="legacy_saved_view",
        source_nodes=("source",),
        view_type="phase_temperature",
    )

    assert _image_filename(view) == "legacy_saved_view.png"


def test_explicit_pdf_name_uses_same_stem_for_png_preview() -> None:
    view = ViewSpec(
        id="phase",
        source_nodes=("source",),
        view_type="phase_temperature",
        parameters={"config": {"export_name": "NiGa_Ni3Ga_111_T.pdf"}},
    )

    assert _image_filename(view) == "NiGa_Ni3Ga_111_T.png"
