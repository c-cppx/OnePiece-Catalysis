from pathlib import Path

from onepiece.dftdataframe_import import calculation_name_from_relative_path


def test_canonical_calculation_name_matches_crawl_path_convention() -> None:
    assert calculation_name_from_relative_path(Path("Ni/slabs/211_hk/Ga-surface/3x3x4/2")) == (
        "Ni-slabs-211_hk-Ga-surface-3x3x4-2"
    )
    assert calculation_name_from_relative_path("gasphases/H2") == "gasphases-H2"
    assert calculation_name_from_relative_path(Path(".")) == "."
