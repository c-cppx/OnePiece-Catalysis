"""Figure adaptation and export without workflow or Tk state."""

from __future__ import annotations

import io
from pathlib import Path


def validated_view_export_name(value: str) -> str:
    name = value.strip()
    if not name:
        raise ValueError("Choose a PDF filename for the saved graph")
    if "/" in name or "\\" in name or name in {".", ".."}:
        raise ValueError("The PDF filename must not contain a folder path")
    if Path(name).suffix and Path(name).suffix.lower() not in {".pdf", ".png"}:
        raise ValueError("The saved graph filename must use the .pdf extension")
    return str(Path(name).with_suffix(".pdf"))


def view_export_name(view: object) -> str:
    parameters = dict(getattr(view, "parameters", {}))
    config = parameters.get("config")
    if isinstance(config, dict) and config.get("export_name"):
        return str(config["export_name"])
    if parameters.get("export_name"):
        return str(parameters["export_name"])
    return f"{getattr(view, 'id', 'saved_view')}.pdf"


def is_plotly_figure(figure: object) -> bool:
    return figure.__class__.__module__.startswith("plotly.") and hasattr(figure, "write_image")


def save_rendered_figure(
    figure: object,
    target: str | Path | io.BytesIO,
    *,
    file_format: str,
    dpi: int | None = None,
    tight: bool = False,
) -> None:
    if is_plotly_figure(figure):
        scale = max(1.0, float(dpi or 100) / 100.0)
        if isinstance(target, io.BytesIO):
            target.write(figure.to_image(format=file_format, scale=scale))
        else:
            figure.write_image(str(target), format=file_format, scale=scale)
        return
    options: dict[str, object] = {"format": file_format}
    if dpi is not None:
        options["dpi"] = dpi
    if tight:
        options["bbox_inches"] = "tight"
    figure.savefig(target, **options)


def plotly_png_snapshot(figure: object) -> bytes | None:
    if not is_plotly_figure(figure):
        return None
    return bytes(figure.to_image(format="png", scale=1))


def matplotlib_display_figure(figure: object, *, plotly_png: bytes | None = None) -> object:
    if not is_plotly_figure(figure):
        return figure
    from matplotlib.figure import Figure
    from PIL import Image

    stream = io.BytesIO(plotly_png or plotly_png_snapshot(figure) or b"")
    with Image.open(stream) as source:
        image = source.convert("RGBA").copy()
    width, height = image.size
    snapshot = Figure(figsize=(width / 100, height / 100), dpi=100)
    axis = snapshot.add_axes((0, 0, 1, 1))
    axis.imshow(image)
    axis.set_axis_off()
    return snapshot
