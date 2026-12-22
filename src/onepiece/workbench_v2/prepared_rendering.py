"""Render materialized phase tables without performing phase calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .graph import DataFrameGraph, ViewSpec
from .rendering import ViewRenderService


class PreparedViewRenderService(ViewRenderService):
    """V3 renderer that requires graph-ready phase DataFrames."""

    def _phase_temperature(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        from matplotlib.colors import ListedColormap
        from matplotlib.figure import Figure
        from matplotlib.patches import Patch

        _node_id, frame = self._frame(graph, view, config)
        displayed_ratio = str(config.get("displayed_ratio", "h2_over_h2o"))
        ratio_column = (
            "p_H2O_over_p_H2"
            if displayed_ratio in {"h2o_over_h2", "inverse_ratio"}
            else "p_H2_over_p_H2O"
        )
        required = {
            "temperature_K",
            ratio_column,
            "stable_phase",
            "stable_phase_id",
        }
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(
                f"V3 phase view {view.id!r} requires a prepared region DataFrame; "
                f"missing columns: {missing}"
            )
        table = frame.loc[:, sorted(required)].copy()
        table["temperature_K"] = pd.to_numeric(table["temperature_K"], errors="raise")
        table[ratio_column] = pd.to_numeric(table[ratio_column], errors="raise")
        table["stable_phase_id"] = pd.to_numeric(table["stable_phase_id"], errors="raise")
        temperatures = np.sort(table["temperature_K"].unique())
        ratios = np.sort(table[ratio_column].unique())
        grid = table.pivot(
            index=ratio_column,
            columns="temperature_K",
            values="stable_phase_id",
        ).reindex(index=ratios, columns=temperatures)
        if grid.isna().any().any():
            raise ValueError("Prepared temperature-phase grid is incomplete")
        phase_rows = (
            table[["stable_phase_id", "stable_phase"]]
            .drop_duplicates()
            .sort_values("stable_phase_id")
        )
        colors = tuple(config.get("colors", ()))
        if not colors:
            from matplotlib import colormaps

            palette = colormaps.get_cmap("tab20")
            colors = tuple(palette(i / max(1, len(phase_rows) - 1)) for i in range(len(phase_rows)))
        cmap = ListedColormap(list(colors[: len(phase_rows)]))
        figure = Figure(
            figsize=(
                float(config.get("figure_width", 9.5)),
                float(config.get("figure_height", 6.2)),
            ),
            dpi=100,
        )
        axis = figure.add_subplot(111)
        axis.pcolormesh(temperatures, ratios, grid.to_numpy(), shading="nearest", cmap=cmap)
        axis.set_yscale("log")
        axis.set_xlabel("Temperature (K)", fontsize=self._font(config, "axis_labels", 10))
        axis.set_ylabel(
            str(
                config.get(
                    "y_axis_label",
                    r"$p(H_2O)/p(H_2)$"
                    if ratio_column == "p_H2O_over_p_H2"
                    else r"$p(H_2)/p(H_2O)$",
                )
            ),
            fontsize=self._font(config, "axis_labels", 10),
        )
        axis.set_title(str(config.get("title", view.title or view.id)))
        axis.legend(
            handles=[
                Patch(color=cmap(position), label=str(row.stable_phase))
                for position, row in enumerate(phase_rows.itertuples(index=False))
            ],
            ncol=int(config.get("legend_ncol", 3)),
            fontsize=self._font(config, "legend", 10),
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
        )
        figure.tight_layout()
        return figure

    def _phase_fixed_temperature(
        self, graph: DataFrameGraph, view: ViewSpec, config: dict[str, object]
    ) -> object:
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        from matplotlib.figure import Figure

        frames = [self.session.frame_for_compute(node_id) for node_id in view.source_nodes]
        frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        required = {"panel", "ratio_start", "ratio_end", "phase_label", "color_value"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(
                f"V3 fixed-temperature view {view.id!r} requires prepared interval DataFrames; "
                f"missing columns: {missing}"
            )
        panels = list(frame.groupby("panel", sort=False, dropna=False))
        figure = Figure(
            figsize=(
                float(config.get("figure_width", 11.0)),
                float(config.get("figure_height", max(4.8, 1.52 * len(panels)))),
            ),
            dpi=100,
        )
        axes = list(figure.subplots(len(panels), 1, sharex=True, squeeze=False).flat)
        values = pd.to_numeric(frame["color_value"], errors="coerce")
        finite = values[np.isfinite(values)]
        lower = float(config.get("color_min", finite.min() if len(finite) else 0.0))
        upper = float(config.get("color_max", finite.max() if len(finite) else 1.0))
        if np.isclose(lower, upper):
            upper = lower + 1.0
        colors = tuple(config.get("colors", ("#0072B2", "#F0F0F0", "#D55E00")))
        cmap = LinearSegmentedColormap.from_list("OnePiecePreparedPhase", colors)
        norm = Normalize(lower, upper, clip=True)
        for axis, (panel, rows) in zip(axes, panels, strict=True):
            for interval in rows.itertuples(index=False):
                left, right = float(interval.ratio_start), float(interval.ratio_end)
                axis.axvspan(left, right, color=cmap(norm(float(interval.color_value))))
                axis.text(
                    np.sqrt(left * right),
                    0.5,
                    str(interval.phase_label),
                    ha="center",
                    va="center",
                    rotation=float(config.get("phase_label_rotation", 90.0)),
                )
            axis.set_xscale("log")
            axis.set_yticks([])
            axis.set_ylabel(str(panel), rotation=0, ha="right", va="center")
            if bool(config.get("invert_x_axis", True)):
                axis.invert_xaxis()
        axes[-1].set_xlabel(str(config.get("x_axis_label", r"$p(H_2O)/p(H_2)$")))
        figure.tight_layout()
        return figure
