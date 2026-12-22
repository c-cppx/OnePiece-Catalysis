from __future__ import annotations

import pandas as pd
from onepiece_studio.ui.adsorption import (
    _adsorption_bump_figure,
    _adsorption_waterfall_figure,
)


def test_adsorption_bump_uses_energy_x_axis_and_ascending_rank() -> None:
    frame = pd.DataFrame(
        {
            "row_label": ["weak", "strong", "middle", "middle tie"],
            "energy": [0.2, -0.5, -0.1, -0.1],
            "__onepiece_studio_index": ["4", "2", "3", "8"],
        },
        index=[4, 2, 3, 8],
    )

    figure, ordered = _adsorption_bump_figure(frame, "energy")
    trace = figure.data[0]

    assert ordered["row_label"].tolist() == ["strong", "middle", "middle tie", "weak"]
    assert ordered["adsorption_energy_rank"].tolist() == [1, 2, 2, 4]
    assert list(trace.x) == [-0.5, -0.1, -0.1, 0.2]
    assert list(trace.y) == [1, 2, 2, 4]
    assert [values[0] for values in trace.customdata] == ["2", "3", "8", "4"]
    assert figure.layout.yaxis.autorange == "reversed"
    assert figure.layout.xaxis.title.text == "energy"


def test_adsorption_waterfall_uses_relative_steps_and_total() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["weak", "strong", "middle"],
            "energy": [0.2, -0.5, -0.1],
        },
        index=[4, 2, 3],
    )

    figure, ordered = _adsorption_waterfall_figure(frame, "energy")
    trace = figure.data[0]

    assert ordered["Name"].tolist() == ["strong", "middle", "weak"]
    assert list(trace.measure) == ["relative", "relative", "relative", "total"]
    assert list(trace.x) == ["strong", "middle", "weak", "Total"]
    assert list(trace.y) == [-0.5, -0.1, 0.2, 0.0]
    assert list(map(list, trace.customdata)) == [["2"], ["3"], ["4"], [""]]
    assert figure.layout.yaxis.title.text == "Cumulative energy / eV"
