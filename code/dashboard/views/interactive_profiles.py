"""Interactive A-B Profile extraction view with Plotly click-to-pick and multi-axis overlays."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import dashboard.shared as sh
import modules.constants as ct
import modules.figure_composer as composer
import modules.interpretation as interp


def _extract_clicked_point(event: Any) -> tuple[float, float] | None:
    """Extracts the first clicked (X, Y) coordinate from a Streamlit Plotly selection event."""
    if event is None:
        return None

    selection: Any = None
    if isinstance(event, dict):
        selection = event.get("selection")
    else:
        selection = getattr(event, "selection", None)

    if selection is None:
        return None

    points: Any = (
        selection.get("points")
        if isinstance(selection, dict)
        else getattr(selection, "points", None)
    )
    if not isinstance(points, list) or not points:
        return None

    first = points[0]
    if not isinstance(first, dict):
        return None
    raw_x = first.get("x")
    raw_y = first.get("y")
    if raw_x is None or raw_y is None:
        return None
    return (float(raw_x), float(raw_y))


def _default_transect_for_layer(
    layer: interp.FieldLayer,
    preset: str = "ew",
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Computes a preset transect (ew, ns, diag) spanning a FieldLayer's bounding box."""
    xmin = float(np.nanmin(layer.easting))
    xmax = float(np.nanmax(layer.easting))
    ymin = float(np.nanmin(layer.northing))
    ymax = float(np.nanmax(layer.northing))
    xmid = 0.5 * (xmin + xmax)
    ymid = 0.5 * (ymin + ymax)

    if preset == "ns":
        return (xmid, ymin), (xmid, ymax)
    if preset == "diag":
        return (xmin, ymin), (xmax, ymax)
    return (xmin, ymid), (xmax, ymid)


def _build_plotly_profile_chart(
    profile_df: Any,
    layers: list[interp.FieldLayer],
    axis_sides: list[str],
    normalize: interp.NormalizeMode,
    length_m: float,
    azimuth_deg: float,
) -> go.Figure:
    """Builds an interactive Plotly 1D profile figure supporting dual Y-axes and normalization."""
    use_dual = ("right" in axis_sides) and (normalize == "none")
    fig = make_subplots(specs=[[{"secondary_y": use_dual}]])

    distances = profile_df["distance_m"].to_numpy(dtype=np.float64)
    curve_cols = [str(c) for c in profile_df.columns if c not in ("distance_m", "X", "Y")]
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    dashes = ["solid", "dash", "dashdot", "dot"]

    left_units: list[str] = []
    right_units: list[str] = []

    for idx, (col_name, layer, side) in enumerate(zip(curve_cols, layers, axis_sides)):
        is_right = use_dual and side == "right"
        unit_list = right_units if is_right else left_units
        if layer.unit not in unit_list:
            unit_list.append(layer.unit)

        fig.add_trace(
            go.Scatter(
                x=distances,
                y=profile_df[col_name].to_numpy(dtype=np.float64),
                mode="lines",
                name=f"{col_name} ({'R' if is_right else 'L'})" if use_dual else col_name,
                line=dict(
                    color=palette[idx % len(palette)],
                    width=2.3,
                    dash=dashes[idx % len(dashes)] if len(curve_cols) > 1 else "solid",
                ),
            ),
            secondary_y=is_right,
        )

    fig.add_hline(y=0.0, line_dash="dot", line_color="gray", opacity=0.6)
    fig.update_layout(
        title=f"Profile A–B (Length: {length_m:.1f} m | Azimuth: {azimuth_deg:.1f}°)",
        xaxis_title="Distance along A–B (m)",
        height=440,
        margin=dict(l=55, r=55, t=55, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )

    if normalize == "minmax":
        fig.update_yaxes(title_text="Normalized [0, 1]", secondary_y=False)
    elif normalize == "zscore":
        fig.update_yaxes(title_text="Standardized (z-score)", secondary_y=False)
    else:
        fig.update_yaxes(
            title_text=f"Field ({', '.join(left_units)})" if left_units else "Field",
            secondary_y=False,
        )
        if use_dual:
            fig.update_yaxes(
                title_text=f"Field ({', '.join(right_units)})" if right_units else "Field",
                secondary_y=True,
            )
    return fig


def render_interactive_profiles(
    dataset_name: str | None,
    dataset_dir: Path | None,
    catalog: list[interp.CatalogEntry],
) -> None:
    """Renders the interactive A-B profile picking and multi-field comparison workspace."""
    st.title("Interactive A–B Profiles")
    st.caption(
        "Click directly on the 2D map to set Point A and Point B (or fine-tune coordinates below). "
        "The active A–B transect automatically syncs with the Figure Composer."
    )

    field_entries = sh.filter_field_entries(catalog, include_equivalent_layers=False)
    if not field_entries:
        st.info("No 2D field CSVs available. Select a dataset or load an external CSV in the sidebar.")
        return

    # Build flat list of (entry, column) items for flexible multi-series selection
    series_catalog: list[tuple[str, interp.CatalogEntry, str]] = []
    for entry in field_entries:
        for col in entry.columns:
            tag = "external" if entry.dataset == "external" else entry.category
            label = f"[{tag}] {entry.path.name} :: {col}"
            series_catalog.append((label, entry, col))

    all_labels = [item[0] for item in series_catalog]
    label_to_item = {item[0]: (item[1], item[2]) for item in series_catalog}

    # Smart default selection (e.g., residual & HGM if available, otherwise first item)
    default_picks: list[str] = []
    for kw in ("sep_1_results.csv :: residual", "magnetic_horizontal_gradient_magnitude.csv :: residual_hgm"):
        match = next((lbl for lbl in all_labels if kw in lbl), None)
        if match is not None:
            default_picks.append(match)
    if not default_picks and all_labels:
        default_picks = [all_labels[0]]

    chosen_series = st.multiselect(
        "Select Field(s) to Profile Along A–B",
        options=all_labels,
        default=default_picks,
        key="prof_selected_series",
    )
    if not chosen_series:
        st.warning("Select at least one field above to extract a profile.")
        return

    loaded_layers: list[interp.FieldLayer] = []
    loaded_entries: list[tuple[interp.CatalogEntry, str]] = []
    for lbl in chosen_series:
        entry, col = label_to_item[lbl]
        layer = sh.cached_load_layer(str(entry.path), col)
        loaded_layers.append(layer)
        loaded_entries.append((entry, col))

    # Map background & picking controls
    top_c1, top_c2, top_c3 = st.columns([2, 1, 1])
    with top_c1:
        bg_idx = st.selectbox(
            "Reference 2D Map (for picking A & B)",
            options=list(range(len(loaded_layers))),
            index=0,
            format_func=lambda idx: chosen_series[idx],
            key="prof_bg_idx",
        )
        bg_layer = loaded_layers[int(bg_idx)]
    with top_c2:
        bg_cmap = st.selectbox("Map Colormap", sh.COMMON_COLORMAPS, index=0, key="prof_bg_cmap")
    with top_c3:
        bg_sym = st.checkbox("Zero-centered map", value=False, key="prof_bg_sym")

    # Initialize active transect if unset
    pt_a, pt_b = sh.get_active_transect()
    if pt_a is None or pt_b is None:
        pt_a, pt_b = _default_transect_for_layer(bg_layer, preset="ew")
        sh.set_active_transect(pt_a, pt_b)

    # Transect picking controls & presets
    ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4, ctrl_c5 = st.columns([1.4, 1, 1, 1, 1])
    with ctrl_c1:
        pick_target = st.radio(
            "Next map click sets:",
            options=["A", "B"],
            index=0 if st.session_state.get("pick_target", "A") == "A" else 1,
            horizontal=True,
            key="prof_pick_radio",
        )
        st.session_state["pick_target"] = pick_target
    with ctrl_c2:
        if st.button("Preset: E–W Center", width="stretch"):
            na, nb = _default_transect_for_layer(bg_layer, "ew")
            sh.set_active_transect(na, nb)
            st.rerun()
    with ctrl_c3:
        if st.button("Preset: N–S Center", width="stretch"):
            na, nb = _default_transect_for_layer(bg_layer, "ns")
            sh.set_active_transect(na, nb)
            st.rerun()
    with ctrl_c4:
        if st.button("Preset: SW–NE Diag", width="stretch"):
            na, nb = _default_transect_for_layer(bg_layer, "diag")
            sh.set_active_transect(na, nb)
            st.rerun()
    with ctrl_c5:
        if st.button("Swap A ↔ B", width="stretch"):
            sh.set_active_transect(pt_b, pt_a)
            st.rerun()

    # Interactive 2D Map + Coordinate Fine-Tuning
    map_col, coord_col = st.columns([1.65, 1.0])
    with map_col:
        plotly_map = sh.build_plotly_2d_map(
            layer=bg_layer,
            title=f"Click on map to set Point {st.session_state['pick_target']} — {bg_layer.label} ({bg_layer.unit})",
            cmap=str(bg_cmap),
            symmetric=bg_sym,
            point_a=pt_a,
            point_b=pt_b,
            enable_point_picking=True,
            height=500,
        )
        event = st.plotly_chart(
            plotly_map,
            width="stretch",
            on_select="rerun",
            selection_mode="points",
            key="profile_map_picker",
        )
        clicked = _extract_clicked_point(event)
        if clicked is not None:
            click_token = (round(clicked[0], 4), round(clicked[1], 4))
            if click_token != st.session_state.get("last_click_token"):
                st.session_state["last_click_token"] = click_token
                if st.session_state.get("pick_target", "A") == "A":
                    sh.set_active_transect(clicked, pt_b)
                    st.session_state["pick_target"] = "B"
                else:
                    sh.set_active_transect(pt_a, clicked)
                    st.session_state["pick_target"] = "A"
                st.rerun()

    with coord_col:
        st.subheader("Exact Transect Coordinates")
        ax_val = st.number_input("Point A — Easting X (m)", value=float(pt_a[0]), step=50.0)
        ay_val = st.number_input("Point A — Northing Y (m)", value=float(pt_a[1]), step=50.0)
        bx_val = st.number_input("Point B — Easting X (m)", value=float(pt_b[0]), step=50.0)
        by_val = st.number_input("Point B — Northing Y (m)", value=float(pt_b[1]), step=50.0)

        new_a = (float(ax_val), float(ay_val))
        new_b = (float(bx_val), float(by_val))
        if new_a != pt_a or new_b != pt_b:
            pt_a, pt_b = new_a, new_b
            sh.set_active_transect(pt_a, pt_b)

        st.divider()
        st.subheader("Sampling & Y-Axis Options")
        n_points = int(st.slider("Samples along A–B", min_value=50, max_value=1000, value=200, step=50))
        method_str = st.selectbox("Interpolation", options=["linear", "cubic", "nearest"], index=0)
        method: interp.InterpolationMethod = (
            "cubic" if method_str == "cubic" else ("nearest" if method_str == "nearest" else "linear")
        )
        norm_str = st.selectbox(
            "Y-Axis Scaling",
            options=["none", "minmax", "zscore"],
            index=0,
            format_func=lambda m: {
                "none": "Physical Units (supports Dual Y-Axis)",
                "minmax": "Normalized [0, 1] (peak alignment)",
                "zscore": "Standardized (z-score)",
            }[m],
        )
        normalize: interp.NormalizeMode = (
            "minmax" if norm_str == "minmax" else ("zscore" if norm_str == "zscore" else "none")
        )

        axis_sides: list[str] = []
        if normalize == "none" and len(loaded_layers) > 1:
            st.markdown("**Y-Axis Assignment (Left / Right)**")
            first_unit = loaded_layers[0].unit
            for idx, layer in enumerate(loaded_layers):
                default_side = 0 if (idx == 0 or layer.unit == first_unit) else 1
                side = st.radio(
                    f"{layer.label} ({layer.unit})",
                    options=["left", "right"],
                    index=default_side,
                    horizontal=True,
                    key=f"prof_axis_{idx}_{layer.column}",
                )
                axis_sides.append(str(side))
        else:
            axis_sides = ["left"] * len(loaded_layers)

    # Extract and display 1D profile
    if pt_a == pt_b:
        st.warning("Point A and Point B must have distinct coordinates.")
        return

    profile_df, length_m, azimuth_deg = interp.extract_multi_profile(
        layers=loaded_layers,
        point_a=pt_a,
        point_b=pt_b,
        n_points=n_points,
        method=method,
        normalize=normalize,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Transect Length", f"{length_m:.1f} m")
    m2.metric("Azimuth (cw from N)", f"{azimuth_deg:.1f}°")
    m3.metric("Series Overlaid", f"{len(loaded_layers)}")

    prof_fig = _build_plotly_profile_chart(
        profile_df=profile_df,
        layers=loaded_layers,
        axis_sides=axis_sides,
        normalize=normalize,
        length_m=length_m,
        azimuth_deg=azimuth_deg,
    )
    st.plotly_chart(prof_fig, width="stretch")

    # Export & Reproducible CLI command
    st.divider()
    exp_c1, exp_c2, exp_c3 = st.columns([1.2, 1.0, 1.0])
    with exp_c1:
        prof_name = st.text_input(
            "Profile Save Name",
            value=f"profile_{bg_layer.column}_A{int(round(pt_a[0]))}_{int(round(pt_a[1]))}",
            key="prof_save_name",
        )
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", prof_name.strip()).strip("_") or "profile"
    with exp_c2:
        st.download_button(
            "Download Profile CSV",
            data=profile_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{safe_name}.csv",
            mime="text/csv",
            width="stretch",
        )
    with exp_c3:
        if st.button("Save PNG + CSV to profiles/", type="primary", width="stretch"):
            out_dir = (
                dataset_dir / ct.PROFILES_SUBDIR
                if dataset_dir is not None
                else Path.cwd() / ct.PROFILES_SUBDIR
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            csv_out = out_dir / f"{safe_name}.csv"
            png_out = out_dir / f"{safe_name}.png"
            profile_df.to_csv(csv_out, index=False)

            bg_entry, bg_col = loaded_entries[int(bg_idx)]
            series_spec: list[dict[str, Any]] = []
            for (ent, col), lyr, side in zip(loaded_entries, loaded_layers, axis_sides):
                series_spec.append(
                    {
                        "file": sh.entry_to_spec_path(ent, dataset_dir),
                        "column": col,
                        "label": f"{lyr.label} ({lyr.unit})",
                        "unit": lyr.unit,
                        "axis": side,
                    }
                )
            quick_spec: dict[str, Any] = {
                "title": f"Profile Analysis: {safe_name}",
                "nrows": 1,
                "ncols": 2,
                "figsize": [14.0, 5.5],
                "dpi": 300,
                "show_panel_labels": False,
                "transect": {"point_a": list(pt_a), "point_b": list(pt_b)},
                "panels": [
                    {
                        "type": "map",
                        "title": f"Map: {bg_layer.label}",
                        "file": sh.entry_to_spec_path(bg_entry, dataset_dir),
                        "column": bg_col,
                        "cmap": str(bg_cmap),
                        "symmetric": bg_sym,
                        "show_transect": True,
                    },
                    {
                        "type": "profile",
                        "title": "A–B Profile",
                        "n_points": n_points,
                        "method": method,
                        "normalize": normalize,
                        "series": series_spec,
                    },
                ],
            }
            fig_mpl, _ = composer.compose_figure_from_spec(
                quick_spec,
                dataset_dir=dataset_dir,
                output_path=png_out,
                close=True,
            )
            plt.close(fig_mpl)
            st.success(f"Saved `{png_out.name}` and `{csv_out.name}` to `{out_dir}`.")

    # Print reproducible CLI command for profile_analysis.py
    cli_specs = [
        f"{ent.path.as_posix()}:{col}" if dataset_dir is None else f"data/{dataset_name}/{sh.entry_to_spec_path(ent, dataset_dir)}:{col}"
        for ent, col in loaded_entries
    ]
    cli_cmd = (
        "python code/tools/profile_analysis.py "
        + " ".join(cli_specs)
        + f" --point-a {pt_a[0]:.2f} {pt_a[1]:.2f}"
        + f" --point-b {pt_b[0]:.2f} {pt_b[1]:.2f}"
        + f" --n-points {n_points} --method {method} --name {safe_name}"
    )
    with st.expander("Reproducible CLI Command (`profile_analysis.py`)", expanded=False):
        st.code(cli_cmd, language="bash")
