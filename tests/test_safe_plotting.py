import plotly.graph_objects as go
import pytest

from onepiece.workbench_v2.safe_plotting import apply_plot_snippet, validate_plot_snippet


def test_restricted_plotting_code_adds_declared_annotations() -> None:
    figure = go.Figure()
    code = "for annotation in annotations:\n    fig.add_annotation(**annotation)"
    annotations = (
        {"x": 1, "y": 2, "text": "label", "showarrow": False},
    )

    validate_plot_snippet(code, backend="plotly")
    apply_plot_snippet(
        code,
        backend="plotly",
        fig=figure,
        annotations=annotations,
    )

    assert len(figure.layout.annotations) == 1
    assert figure.layout.annotations[0].text == "label"


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "fig.__class__",
        "open('/tmp/value')",
        "fig.write_html('/tmp/value.html')",
        "for annotation in annotations:\n    __import__('os')",
        "fig.add_annotation(",
    ],
)
def test_restricted_plotting_code_rejects_non_plotting_or_incomplete_input(code: str) -> None:
    with pytest.raises(ValueError):
        validate_plot_snippet(code, backend="plotly")


def test_restricted_plotting_code_accepts_commented_default_example() -> None:
    validate_plot_snippet(
        "# Example: fig.add_annotation(x=0, y=0, text='label')",
        backend="plotly",
    )
