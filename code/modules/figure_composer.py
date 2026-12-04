"""JSON-driven multi-panel Matplotlib figure composer for Gmag Filtros."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

CURRENT_FILE_PATH = Path(__file__).resolve()
CODE_ROOT = CURRENT_FILE_PATH.parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import modules.constants as ct
import modules.interpretation as interp


# =========================================================
# SPEC PARSING & VALIDATION HELPERS
# =========================================================


def _parse_point(raw: Any, name: str) -> tuple[float, float]:
    """Validates and converts a 2-element coordinate sequence into a (float, float) tuple."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"'{name}' must be a 2-element [X, Y] coordinate list.")
    return (float(raw[0]), float(raw[1]))


def _parse_transect(
    raw: Any,
) -> tuple[tuple[float, float], tuple[float, float], str, str] | None:
    """Parses a transect dictionary into (point_a, point_b, label_a, label_b)."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("'transect' must be a JSON object with 'point_a' and 'point_b'.")
    point_a = _parse_point(raw.get("point_a"), "transect.point_a")
    point_b = _parse_point(raw.get("point_b"), "transect.point_b")
    label_a = str(raw.get("label_a", "A"))
    label_b = str(raw.get("label_b", "B"))
    return point_a, point_b, label_a, label_b


def _parse_interp_method(raw: Any) -> interp.InterpolationMethod:
    """Validates and narrows an interpolation method string."""
    val = str(raw).lower()
    if val == "linear":
        return "linear"
    if val == "cubic":
        return "cubic"
    if val == "nearest":
        return "nearest"
    raise ValueError(f"Unsupported interpolation method '{raw}'. Expected linear, cubic, or nearest.")


def _parse_normalize_mode(raw: Any) -> interp.NormalizeMode:
    """Validates and narrows a profile normalization mode string."""
    val = str(raw).lower()
    if val == "none":
        return "none"
    if val == "minmax":
        return "minmax"
    if val == "zscore":
        return "zscore"
    raise ValueError(f"Unsupported normalize mode '{raw}'. Expected one of {ct.PROFILE_NORMALIZATION_MODES}.")


def _resolve_layer(
    cfg: dict[str, Any],
    dataset_dir: Path | None,
    data_dir: Path | None,
    in_memory_layers: dict[str, interp.FieldLayer] | None,
) -> interp.FieldLayer:
    """Loads a FieldLayer from either an in-memory registry key or a CSV path specification."""
    mem_key = cfg.get("memory_key")
    if isinstance(mem_key, str) and in_memory_layers is not None and mem_key in in_memory_layers:
        base = in_memory_layers[mem_key]
        return interp.FieldLayer(
            easting=base.easting,
            northing=base.northing,
            values=base.values,
            label=str(cfg["label"]) if cfg.get("label") else base.label,
            unit=str(cfg["unit"]) if cfg.get("unit") else base.unit,
            column=base.column,
            source_path=base.source_path,
            upwards=base.upwards,
        )

    file_spec = cfg.get("file")
    if not file_spec:
        raise ValueError("Layer specification requires a 'file' path (or valid 'memory_key').")

    return interp.load_field_layer(
        filepath=str(file_spec),
        column=str(cfg["column"]) if cfg.get("column") is not None else None,
        label=str(cfg["label"]) if cfg.get("label") is not None else None,
        unit=str(cfg["unit"]) if cfg.get("unit") is not None else None,
        easting_col=str(cfg.get("x_col", "X")),
        northing_col=str(cfg.get("y_col", "Y")),
        dataset_dir=dataset_dir,
        data_dir=data_dir,
    )


def _draw_transect_on_map(
    ax: Axes,
    point_a: tuple[float, float],
    point_b: tuple[float, float],
    label_a: str = "A",
    label_b: str = "B",
    line_color: str = "black",
) -> None:
    """Draws an A-B transect line with white halo and labeled endpoints onto a 2D map Axes."""
    xs = [point_a[0], point_b[0]]
    ys = [point_a[1], point_b[1]]
    ax.plot(xs, ys, color="white", linewidth=3.8, zorder=6)
    ax.plot(xs, ys, color=line_color, linewidth=1.8, linestyle="--", zorder=7)
    ax.scatter(
        xs,
        ys,
        s=48,
        facecolor="white",
        edgecolor=line_color,
        linewidth=1.4,
        zorder=8,
    )
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    x_span = max(abs(x_max - x_min), 1e-9)
    y_span = max(abs(y_max - y_min), 1e-9)
    for tag, pt in ((label_a, point_a), (label_b, point_b)):
        dx_off = -18 if (x_max - pt[0]) / x_span < 0.08 else 6
        dy_off = -18 if (y_max - pt[1]) / y_span < 0.08 else 6
        ax.annotate(
            tag,
            xy=pt,
            xytext=(dx_off, dy_off),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            color="black",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="black", alpha=0.85),
            zorder=9,
        )


def _format_panel_title(base_title: str, panel_index: int, show_panel_labels: bool) -> str:
    """Prefixes a panel title with a lowercase subplot label such as '(a) ' when enabled."""
    if not show_panel_labels:
        return base_title
    letter = chr(ord("a") + (panel_index % 26))
    return f"({letter}) {base_title}"


# =========================================================
# PANEL RENDERERS
# =========================================================


def _render_map_panel(
    fig: Figure,
    ax: Axes,
    panel: dict[str, Any],
    panel_index: int,
    show_panel_labels: bool,
    shared_transect: tuple[tuple[float, float], tuple[float, float], str, str] | None,
    dataset_dir: Path | None,
    data_dir: Path | None,
    in_memory_layers: dict[str, interp.FieldLayer] | None,
) -> None:
    """Renders a 2D geophysical map panel with optional contours, Tilt-Depth, and A-B transect."""
    layer = _resolve_layer(panel, dataset_dir, data_dir, in_memory_layers)

    cmap = str(panel.get("cmap", "jet"))
    raw_levels = panel.get("levels", 21)
    levels: int | list[float] = (
        [float(v) for v in raw_levels] if isinstance(raw_levels, list) else int(raw_levels)
    )
    symmetric = bool(panel.get("symmetric", False))
    vmin = float(panel["vmin"]) if panel.get("vmin") is not None else None
    vmax = float(panel["vmax"]) if panel.get("vmax") is not None else None
    alpha = float(panel.get("alpha", 1.0))
    show_scatter = bool(panel.get("show_scatter_points", True))

    mappable = interp.plot_2d_field(
        ax=ax,
        layer=layer,
        cmap=cmap,
        levels=levels,
        symmetric=symmetric,
        vmin=vmin,
        vmax=vmax,
        alpha=alpha,
        show_scatter_points=show_scatter,
    )

    tilt_depth_cfg = panel.get("tilt_depth_overlay")
    has_tilt_depth = isinstance(tilt_depth_cfg, dict) and bool(tilt_depth_cfg.get("file"))
    default_show_cbar = not has_tilt_depth
    if bool(panel.get("show_colorbar", default_show_cbar)):
        cbar_label = str(panel.get("colorbar_label") or layer.unit)
        fig.colorbar(mappable, ax=ax, label=cbar_label, shrink=0.88)

    # Optional contour overlay (supports single dict or list of dicts)
    raw_contours = panel.get("contour_overlay")
    contour_list: list[dict[str, Any]] = []
    if isinstance(raw_contours, dict):
        contour_list = [raw_contours]
    elif isinstance(raw_contours, list):
        contour_list = [item for item in raw_contours if isinstance(item, dict)]

    for c_cfg in contour_list:
        c_layer = _resolve_layer(c_cfg, dataset_dir, data_dir, in_memory_layers)
        c_levels_raw = c_cfg.get("levels", [0.0])
        c_levels = [float(v) for v in c_levels_raw] if isinstance(c_levels_raw, list) else [float(c_levels_raw)]
        interp.plot_2d_contour_overlay(
            ax=ax,
            layer=c_layer,
            levels=c_levels,
            colors=c_cfg.get("colors", "black"),
            linewidths=float(c_cfg.get("linewidths", 1.6)),
            linestyles=c_cfg.get("linestyles", "-"),
        )

    # Optional Tilt-Depth scatter overlay
    depth_subtitle = ""
    if has_tilt_depth and isinstance(tilt_depth_cfg, dict):
        td_df = interp.load_tilt_depth_csv(
            str(tilt_depth_cfg["file"]),
            dataset_dir=dataset_dir,
            data_dir=data_dir,
        )
        if not td_df.empty:
            depths = td_df["depth_to_top_m"].to_numpy(dtype=np.float64)
            p05, p25, p50, p75, p95 = np.percentile(depths, [5.0, 25.0, 50.0, 75.0, 95.0])
            td_vmin = float(tilt_depth_cfg["vmin"]) if tilt_depth_cfg.get("vmin") is not None else float(p05)
            td_vmax = (
                float(tilt_depth_cfg["vmax"])
                if tilt_depth_cfg.get("vmax") is not None
                else (float(p95) if p95 > td_vmin else float(td_vmin + 1.0))
            )
            sc = ax.scatter(
                td_df["X"].to_numpy(dtype=np.float64),
                td_df["Y"].to_numpy(dtype=np.float64),
                c=depths,
                cmap=str(tilt_depth_cfg.get("cmap", "viridis_r")),
                vmin=td_vmin,
                vmax=td_vmax,
                s=float(tilt_depth_cfg.get("size", 28.0)),
                edgecolors=str(tilt_depth_cfg.get("edgecolors", "black")),
                linewidths=float(tilt_depth_cfg.get("linewidths", 0.35)),
                zorder=5,
            )
            if bool(tilt_depth_cfg.get("show_colorbar", True)):
                fig.colorbar(
                    sc,
                    ax=ax,
                    label=str(tilt_depth_cfg.get("colorbar_label", "Estimated Depth to Top (m)")),
                    shrink=0.88,
                )
            if bool(tilt_depth_cfg.get("show_stats", True)):
                depth_subtitle = f"\nMedian: {p50:.1f} m (IQR: {p25:.1f}–{p75:.1f} m)"

    # Optional A-B transect overlay
    panel_transect = _parse_transect(panel.get("transect")) or shared_transect
    if bool(panel.get("show_transect", False)) and panel_transect is not None:
        pt_a, pt_b, lbl_a, lbl_b = panel_transect
        _draw_transect_on_map(
            ax=ax,
            point_a=pt_a,
            point_b=pt_b,
            label_a=lbl_a,
            label_b=lbl_b,
            line_color=str(panel.get("transect_color", "black")),
        )

    raw_title = str(panel.get("title") or layer.label)
    ax.set_title(f"{_format_panel_title(raw_title, panel_index, show_panel_labels)}{depth_subtitle}")


def _render_profile_panel(
    ax: Axes,
    panel: dict[str, Any],
    panel_index: int,
    show_panel_labels: bool,
    shared_transect: tuple[tuple[float, float], tuple[float, float], str, str] | None,
    dataset_dir: Path | None,
    data_dir: Path | None,
    in_memory_layers: dict[str, interp.FieldLayer] | None,
) -> None:
    """Renders a 1D A-B profile panel supporting overlays, dual y-axes, and normalization."""
    transect = _parse_transect(panel.get("transect")) or shared_transect
    if transect is None:
        raise ValueError(
            f"Profile panel #{panel_index + 1} requires a transect (either figure-level or panel-level)."
        )
    point_a, point_b, label_a, label_b = transect

    series_specs = panel.get("series")
    if not isinstance(series_specs, list) or not series_specs:
        raise ValueError(f"Profile panel #{panel_index + 1} must contain a non-empty 'series' list.")

    n_points = int(panel.get("n_points", 200))
    method = _parse_interp_method(panel.get("method", "linear"))
    normalize = _parse_normalize_mode(panel.get("normalize", "none"))

    layers: list[interp.FieldLayer] = []
    axis_sides: list[Literal["left", "right"]] = []
    colors: list[str | None] = []
    linestyles: list[str | None] = []

    for item in series_specs:
        if not isinstance(item, dict):
            raise ValueError("Each entry in a profile panel's 'series' list must be a JSON object.")
        layers.append(_resolve_layer(item, dataset_dir, data_dir, in_memory_layers))
        raw_axis = str(item.get("axis", "left")).lower()
        axis_sides.append("right" if raw_axis == "right" and normalize == "none" else "left")
        colors.append(str(item["color"]) if item.get("color") else None)
        linestyles.append(str(item["linestyle"]) if item.get("linestyle") else None)

    profile_df, length_m, azimuth_deg = interp.extract_multi_profile(
        layers=layers,
        point_a=point_a,
        point_b=point_b,
        n_points=n_points,
        method=method,
        normalize=normalize,
    )
    distances = profile_df["distance_m"].to_numpy(dtype=np.float64)
    curve_columns = [c for c in profile_df.columns if c not in ("distance_m", "X", "Y")]

    use_dual_axis = "right" in axis_sides
    ax_right: Axes | None = ax.twinx() if use_dual_axis else None

    default_colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    default_styles = ["-", "--", "-.", ":"]

    handles: list[Line2D] = []
    labels: list[str] = []
    left_units: list[str] = []
    right_units: list[str] = []

    for idx, (col_name, layer, side) in enumerate(zip(curve_columns, layers, axis_sides)):
        target_ax = ax_right if (side == "right" and ax_right is not None) else ax
        color = colors[idx] if colors[idx] is not None else default_colors[idx % len(default_colors)]
        style = (
            linestyles[idx]
            if linestyles[idx] is not None
            else (default_styles[idx % len(default_styles)] if len(curve_columns) > 1 else "-")
        )
        line = target_ax.plot(
            distances,
            profile_df[col_name].to_numpy(dtype=np.float64),
            color=color,
            linestyle=style,
            linewidth=2.0,
            label=col_name,
        )[0]
        handles.append(line)
        labels.append(col_name)

        if side == "right":
            if layer.unit not in right_units:
                right_units.append(layer.unit)
        else:
            if layer.unit not in left_units:
                left_units.append(layer.unit)

    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle=":", alpha=0.7)
    ax.set_xlim(float(distances[0]), float(distances[-1]))
    ax.set_xlabel(f"Distance along {label_a}–{label_b} (m)")

    if normalize == "minmax":
        ax.set_ylabel("Normalized [0, 1]")
    elif normalize == "zscore":
        ax.set_ylabel("Standardized (z-score)")
    else:
        left_label = str(panel.get("ylabel_left") or (f"Field ({', '.join(left_units)})" if left_units else "Field"))
        ax.set_ylabel(left_label)
        if ax_right is not None:
            right_label = str(
                panel.get("ylabel_right") or (f"Field ({', '.join(right_units)})" if right_units else "Field")
            )
            ax_right.set_ylabel(right_label)

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(handles, labels, loc="best", frameon=True, fontsize=9)

    ax.text(
        0.015,
        0.025,
        label_a,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="gray", alpha=0.85),
    )
    ax.text(
        0.985,
        0.025,
        label_b,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="gray", alpha=0.85),
    )

    base_title = str(panel.get("title") or f"Profile {label_a}–{label_b}")
    subtitle = (
        f"\nLength: {length_m:.0f} m | Azimuth: {azimuth_deg:.1f}°"
        if bool(panel.get("show_geometry", True))
        else ""
    )
    ax.set_title(f"{_format_panel_title(base_title, panel_index, show_panel_labels)}{subtitle}")


# =========================================================
# PUBLIC COMPOSER API
# =========================================================


def compose_figure_from_spec(
    spec: dict[str, Any],
    dataset_dir: Path | None = None,
    data_dir: Path | None = None,
    output_path: str | Path | None = None,
    in_memory_layers: dict[str, interp.FieldLayer] | None = None,
    close: bool = True,
) -> tuple[Figure, Path | None]:
    """Builds a multi-panel Matplotlib Figure from a JSON-compatible FigureSpec dictionary."""
    panels = spec.get("panels")
    if not isinstance(panels, list) or not panels:
        raise ValueError("FigureSpec must contain a non-empty 'panels' list.")

    n_panels = len(panels)
    ncols = int(spec.get("ncols", min(2, n_panels)))
    nrows = int(spec.get("nrows", int(np.ceil(n_panels / max(ncols, 1)))))
    if nrows * ncols < n_panels:
        raise ValueError(
            f"Layout {nrows}x{ncols} cannot fit {n_panels} panels. Increase nrows or ncols."
        )

    raw_figsize = spec.get("figsize")
    if isinstance(raw_figsize, (list, tuple)) and len(raw_figsize) == 2:
        figsize = (float(raw_figsize[0]), float(raw_figsize[1]))
    else:
        figsize = (6.5 * ncols, 5.2 * nrows)

    dpi = int(spec.get("dpi", 300))
    show_panel_labels = bool(spec.get("show_panel_labels", True))
    shared_transect = _parse_transect(spec.get("transect"))

    fig, axes_grid = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        squeeze=False,
        constrained_layout=True,
    )
    flat_axes: list[Axes] = [axes_grid[r, c] for r in range(nrows) for c in range(ncols)]

    for idx, panel_cfg in enumerate(panels):
        if not isinstance(panel_cfg, dict):
            raise ValueError(f"Panel #{idx + 1} must be a JSON object.")
        ax = flat_axes[idx]
        panel_type = str(panel_cfg.get("type", "map")).lower()
        if panel_type == "map":
            _render_map_panel(
                fig=fig,
                ax=ax,
                panel=panel_cfg,
                panel_index=idx,
                show_panel_labels=show_panel_labels,
                shared_transect=shared_transect,
                dataset_dir=dataset_dir,
                data_dir=data_dir,
                in_memory_layers=in_memory_layers,
            )
        elif panel_type == "profile":
            _render_profile_panel(
                ax=ax,
                panel=panel_cfg,
                panel_index=idx,
                show_panel_labels=show_panel_labels,
                shared_transect=shared_transect,
                dataset_dir=dataset_dir,
                data_dir=data_dir,
                in_memory_layers=in_memory_layers,
            )
        else:
            raise ValueError(
                f"Unsupported panel type '{panel_type}' at index {idx}. Expected 'map' or 'profile'."
            )

    for extra_ax in flat_axes[n_panels:]:
        extra_ax.set_visible(False)

    suptitle = spec.get("title")
    if isinstance(suptitle, str) and suptitle.strip():
        fig.suptitle(suptitle.strip(), fontsize=15, fontweight="bold")

    resolved_output: Path | None = None
    raw_out = output_path if output_path is not None else spec.get("output_path")
    if raw_out is not None:
        out_candidate = Path(raw_out)
        if not out_candidate.is_absolute() and dataset_dir is not None and not out_candidate.parent.exists():
            resolved_output = dataset_dir / out_candidate
        else:
            resolved_output = out_candidate
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(resolved_output, dpi=dpi, bbox_inches="tight")

    if close:
        plt.close(fig)

    return fig, resolved_output


def compose_figure_from_file(
    spec_path: str | Path,
    dataset_dir: Path | None = None,
    data_dir: Path | None = None,
    output_path: str | Path | None = None,
    close: bool = True,
) -> tuple[Figure, Path | None]:
    """Loads a JSON FigureSpec file from disk and renders the corresponding multi-panel Figure."""
    resolved_spec = interp.resolve_product_path(
        spec_path,
        dataset_dir=dataset_dir,
        data_dir=data_dir,
    )
    with resolved_spec.open("r", encoding="utf-8") as fh:
        spec: dict[str, Any] = json.load(fh)

    effective_out = output_path
    if effective_out is None and spec.get("output_path") is None:
        if dataset_dir is not None:
            effective_out = dataset_dir / ct.FIGURES_SUBDIR / f"{resolved_spec.stem}.png"
        else:
            effective_out = resolved_spec.parent / f"{resolved_spec.stem}.png"

    return compose_figure_from_spec(
        spec=spec,
        dataset_dir=dataset_dir,
        data_dir=data_dir,
        output_path=effective_out,
        close=close,
    )


def save_figure_spec(spec: dict[str, Any], filepath: str | Path) -> Path:
    """Writes a FigureSpec dictionary to a formatted JSON recipe file."""
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=4)
    return target
