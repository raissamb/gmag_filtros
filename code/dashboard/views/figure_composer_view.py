"""Visual Multi-Panel Matplotlib Figure Composer view for the Gmag Filtros Streamlit app."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import streamlit as st

import dashboard.shared as sh
import modules.constants as ct
import modules.figure_composer as composer
import modules.interpretation as interp


def _discover_figure_recipes(dataset_dir: Path | None) -> list[Path]:
    """Finds JSON files in data/<dataset>/config/ that contain a FigureSpec 'panels' list."""
    if dataset_dir is None:
        return []
    cfg_dir = dataset_dir / "config"
    if not cfg_dir.is_dir():
        return []

    found: list[Path] = []
    for path in sorted(cfg_dir.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get("panels"), list):
                found.append(path)
        except Exception:
            continue
    return found


def _default_map_panel(
    entries: list[interp.CatalogEntry],
    dataset_dir: Path | None,
    idx: int = 0,
    show_transect: bool = False,
) -> dict[str, Any]:
    """Creates a sensible default 2D map panel spec from available catalog entries."""
    entry = entries[min(idx, len(entries) - 1)]
    col = entry.columns[-1]
    return {
        "type": "map",
        "title": col,
        "file": sh.entry_to_spec_path(entry, dataset_dir),
        "column": col,
        "cmap": "jet",
        "levels": 21,
        "symmetric": False,
        "alpha": 1.0,
        "show_colorbar": True,
        "show_transect": show_transect,
    }


def _default_profile_panel(
    entries: list[interp.CatalogEntry],
    dataset_dir: Path | None,
) -> dict[str, Any]:
    """Creates a sensible default 1D profile panel spec from available catalog entries."""
    first = entries[0]
    return {
        "type": "profile",
        "title": "A–B Profile",
        "n_points": 200,
        "method": "linear",
        "normalize": "none",
        "show_geometry": True,
        "series": [
            {
                "file": sh.entry_to_spec_path(first, dataset_dir),
                "column": first.columns[-1],
                "label": first.columns[-1],
                "axis": "left",
            }
        ],
    }


def _build_preset_spec(
    preset: str,
    entries: list[interp.CatalogEntry],
    dataset_name: str | None,
    dataset_dir: Path | None,
) -> dict[str, Any]:
    """Constructs a starter FigureSpec dictionary for a chosen preset layout."""
    pt_a, pt_b = sh.get_active_transect()
    if pt_a is None or pt_b is None:
        sample_layer = sh.cached_load_layer(str(entries[0].path), entries[0].columns[-1])
        xmin = float(sample_layer.easting.min())
        xmax = float(sample_layer.easting.max())
        ymid = 0.5 * (float(sample_layer.northing.min()) + float(sample_layer.northing.max()))
        pt_a, pt_b = (xmin, ymid), (xmax, ymid)

    transect = {
        "point_a": [round(pt_a[0], 2), round(pt_a[1], 2)],
        "point_b": [round(pt_b[0], 2), round(pt_b[1], 2)],
        "label_a": "A",
        "label_b": "B",
    }
    title = f"{dataset_name or 'Survey'} — Multi-View Interpretation"

    if preset == "1x2_map_profile":
        return {
            "title": title,
            "nrows": 1,
            "ncols": 2,
            "figsize": [14.0, 5.5],
            "dpi": 300,
            "show_panel_labels": True,
            "transect": transect,
            "panels": [
                _default_map_panel(entries, dataset_dir, idx=0, show_transect=True),
                _default_profile_panel(entries, dataset_dir),
            ],
        }

    if preset == "2x2_3maps_1profile":
        return {
            "title": title,
            "nrows": 2,
            "ncols": 2,
            "figsize": [14.0, 11.0],
            "dpi": 300,
            "show_panel_labels": True,
            "transect": transect,
            "panels": [
                _default_map_panel(entries, dataset_dir, idx=0, show_transect=True),
                _default_map_panel(entries, dataset_dir, idx=1, show_transect=True),
                _default_map_panel(entries, dataset_dir, idx=2, show_transect=False),
                _default_profile_panel(entries, dataset_dir),
            ],
        }

    return {
        "title": title,
        "nrows": 2,
        "ncols": 2,
        "figsize": [14.0, 11.0],
        "dpi": 300,
        "show_panel_labels": True,
        "transect": transect,
        "panels": [
            _default_map_panel(entries, dataset_dir, idx=i, show_transect=False)
            for i in range(4)
        ],
    }


def _find_entry_index(
    entries: list[interp.CatalogEntry],
    file_spec: str | None,
    dataset_dir: Path | None,
) -> int:
    """Matches a FigureSpec file path string back to its index in the catalog entries list."""
    if not file_spec:
        return 0
    norm_spec = Path(file_spec).as_posix()
    for idx, entry in enumerate(entries):
        rel = sh.entry_to_spec_path(entry, dataset_dir)
        if rel == norm_spec or entry.relative_path == norm_spec or entry.path.as_posix() == norm_spec:
            return idx
    return 0


def _parse_contour_levels_text(raw: str) -> list[float]:
    """Parses a comma-separated string of numeric contour levels."""
    levels: list[float] = []
    for token in raw.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        try:
            levels.append(float(cleaned))
        except ValueError:
            continue
    return levels or [0.0]


def _edit_map_panel(
    panel: dict[str, Any],
    panel_idx: int,
    field_entries: list[interp.CatalogEntry],
    tilt_depth_entries: list[interp.CatalogEntry],
    dataset_dir: Path | None,
    rev: int,
) -> dict[str, Any]:
    """Renders interactive Streamlit widgets for configuring a single 2D map panel."""
    key_base = f"cmp_r{rev}_p{panel_idx}"
    c1, c2 = st.columns(2)
    with c1:
        default_file_idx = _find_entry_index(field_entries, panel.get("file"), dataset_dir)
        sel = sh.select_field_from_catalog(
            field_entries,
            key_prefix=f"{key_base}_base",
            file_label="Base Field CSV",
            col_label="Base Column",
            default_file_index=default_file_idx,
            default_col=panel.get("column"),
        )
        assert sel is not None
        base_entry, base_col = sel
        panel_title = st.text_input(
            "Panel Title",
            value=str(panel.get("title") or base_col),
            key=f"{key_base}_title",
        )
    with c2:
        cur_cmap = str(panel.get("cmap", "jet"))
        cmap_idx = sh.COMMON_COLORMAPS.index(cur_cmap) if cur_cmap in sh.COMMON_COLORMAPS else 0
        cmap = st.selectbox("Colormap", sh.COMMON_COLORMAPS, index=cmap_idx, key=f"{key_base}_cmap")
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            levels = int(
                st.number_input(
                    "Levels",
                    min_value=5,
                    max_value=60,
                    value=int(panel.get("levels", 21)) if isinstance(panel.get("levels", 21), int) else 21,
                    step=2,
                    key=f"{key_base}_levels",
                )
            )
        with sc2:
            alpha = float(
                st.slider(
                    "Opacity",
                    min_value=0.1,
                    max_value=1.0,
                    value=float(panel.get("alpha", 1.0)),
                    step=0.05,
                    key=f"{key_base}_alpha",
                )
            )
        with sc3:
            symmetric = st.checkbox(
                "Zero-centered",
                value=bool(panel.get("symmetric", False)),
                key=f"{key_base}_sym",
            )
            show_transect = st.checkbox(
                "Show A–B line",
                value=bool(panel.get("show_transect", False)),
                key=f"{key_base}_ab",
            )

    updated: dict[str, Any] = {
        "type": "map",
        "title": panel_title,
        "file": sh.entry_to_spec_path(base_entry, dataset_dir),
        "column": base_col,
        "cmap": str(cmap),
        "levels": levels,
        "symmetric": symmetric,
        "alpha": alpha,
        "show_transect": show_transect,
    }

    # Optional Contour Overlay
    existing_contour = panel.get("contour_overlay")
    contour_dict = existing_contour[0] if isinstance(existing_contour, list) and existing_contour else (
        existing_contour if isinstance(existing_contour, dict) else None
    )
    use_contour = st.checkbox(
        "Add Contour Line Overlay (e.g., Tilt 0° contour)",
        value=(contour_dict is not None),
        key=f"{key_base}_use_contour",
    )
    if use_contour:
        cc1, cc2 = st.columns(2)
        with cc1:
            c_idx = _find_entry_index(
                field_entries,
                contour_dict.get("file") if contour_dict else None,
                dataset_dir,
            )
            c_sel = sh.select_field_from_catalog(
                field_entries,
                key_prefix=f"{key_base}_contour",
                file_label="Contour Field CSV",
                col_label="Contour Column",
                default_file_index=c_idx,
                default_col=contour_dict.get("column") if contour_dict else None,
            )
        with cc2:
            raw_c_levels = contour_dict.get("levels", [0.0]) if contour_dict else [0.0]
            default_lv_str = ", ".join(str(v) for v in raw_c_levels) if isinstance(raw_c_levels, list) else str(raw_c_levels)
            lv_str = st.text_input(
                "Contour Levels (comma-separated)",
                value=default_lv_str,
                key=f"{key_base}_c_levels",
            )
            co1, co2 = st.columns(2)
            with co1:
                c_color = st.selectbox(
                    "Line Color",
                    options=["black", "white", "red", "yellow", "cyan"],
                    index=0
                    if (contour_dict is None or contour_dict.get("colors", "black") not in ["black", "white", "red", "yellow", "cyan"])
                    else ["black", "white", "red", "yellow", "cyan"].index(str(contour_dict.get("colors", "black"))),
                    key=f"{key_base}_c_color",
                )
            with co2:
                c_lw = float(
                    st.number_input(
                        "Line Width",
                        min_value=0.5,
                        max_value=4.0,
                        value=float(contour_dict.get("linewidths", 1.6)) if contour_dict else 1.6,
                        step=0.2,
                        key=f"{key_base}_c_lw",
                    )
                )
        if c_sel is not None:
            updated["contour_overlay"] = {
                "file": sh.entry_to_spec_path(c_sel[0], dataset_dir),
                "column": c_sel[1],
                "levels": _parse_contour_levels_text(lv_str),
                "colors": str(c_color),
                "linewidths": c_lw,
                "linestyles": "-",
            }

    # Optional Tilt-Depth Overlay
    existing_td = panel.get("tilt_depth_overlay")
    td_dict = existing_td if isinstance(existing_td, dict) else None
    use_td = st.checkbox(
        "Add Tilt-Depth Estimate Overlay",
        value=(td_dict is not None and bool(tilt_depth_entries)),
        disabled=not bool(tilt_depth_entries),
        help="Requires a *_tilt_depth_estimates.csv product in the active dataset or external CSVs.",
        key=f"{key_base}_use_td",
    )
    if use_td and tilt_depth_entries:
        tc1, tc2, tc3 = st.columns([2, 1, 1])
        with tc1:
            td_idx = _find_entry_index(
                tilt_depth_entries,
                td_dict.get("file") if td_dict else None,
                dataset_dir,
            )
            td_labels = [sh.format_entry_option(e) for e in tilt_depth_entries]
            chosen_td_idx = st.selectbox(
                "Tilt-Depth CSV",
                options=list(range(len(tilt_depth_entries))),
                index=td_idx,
                format_func=lambda idx: td_labels[idx],
                key=f"{key_base}_td_file",
            )
            td_entry = tilt_depth_entries[int(chosen_td_idx)]
        with tc2:
            td_cmap_default = str(td_dict.get("cmap", "viridis_r")) if td_dict else "viridis_r"
            td_cmap_idx = sh.COMMON_COLORMAPS.index(td_cmap_default) if td_cmap_default in sh.COMMON_COLORMAPS else 2
            td_cmap = st.selectbox(
                "Depth Colormap",
                sh.COMMON_COLORMAPS,
                index=td_cmap_idx,
                key=f"{key_base}_td_cmap",
            )
        with tc3:
            td_size = float(
                st.number_input(
                    "Marker Size",
                    min_value=8.0,
                    max_value=80.0,
                    value=float(td_dict.get("size", 28.0)) if td_dict else 28.0,
                    step=4.0,
                    key=f"{key_base}_td_size",
                )
            )
            td_stats = st.checkbox(
                "Show Median/IQR",
                value=bool(td_dict.get("show_stats", True)) if td_dict else True,
                key=f"{key_base}_td_stats",
            )

        updated["show_colorbar"] = st.checkbox(
            "Show base-map colorbar alongside Tilt-Depth colorbar",
            value=bool(panel.get("show_colorbar", False)),
            key=f"{key_base}_base_cbar",
        )
        updated["tilt_depth_overlay"] = {
            "file": sh.entry_to_spec_path(td_entry, dataset_dir),
            "cmap": str(td_cmap),
            "size": td_size,
            "show_stats": td_stats,
        }
    else:
        updated["show_colorbar"] = bool(panel.get("show_colorbar", True))

    return updated


def _edit_profile_panel(
    panel: dict[str, Any],
    panel_idx: int,
    field_entries: list[interp.CatalogEntry],
    dataset_dir: Path | None,
    rev: int,
) -> dict[str, Any]:
    """Renders interactive Streamlit widgets for configuring a single 1D profile panel."""
    key_base = f"cmp_r{rev}_p{panel_idx}"
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        panel_title = st.text_input(
            "Panel Title",
            value=str(panel.get("title") or "A–B Profile"),
            key=f"{key_base}_ptitle",
        )
    with c2:
        cur_norm = str(panel.get("normalize", "none"))
        norm_opts = ["none", "minmax", "zscore"]
        norm_idx = norm_opts.index(cur_norm) if cur_norm in norm_opts else 0
        normalize = st.selectbox("Y-Axis Scaling", options=norm_opts, index=norm_idx, key=f"{key_base}_pnorm")
    with c3:
        cur_method = str(panel.get("method", "linear"))
        meth_opts = ["linear", "cubic", "nearest"]
        meth_idx = meth_opts.index(cur_method) if cur_method in meth_opts else 0
        method = st.selectbox("Interpolation", options=meth_opts, index=meth_idx, key=f"{key_base}_pmeth")

    existing_series = panel.get("series") if isinstance(panel.get("series"), list) else []
    default_n = max(1, min(len(existing_series), 4))
    n_series = int(
        st.number_input(
            "Number of Profile Curves",
            min_value=1,
            max_value=4,
            value=default_n,
            step=1,
            key=f"{key_base}_nseries",
        )
    )

    series_list: list[dict[str, Any]] = []
    for s_idx in range(n_series):
        s_prev = existing_series[s_idx] if s_idx < len(existing_series) and isinstance(existing_series[s_idx], dict) else {}
        sc1, sc2, sc3 = st.columns([2.2, 1.2, 0.9])
        with sc1:
            f_idx = _find_entry_index(field_entries, s_prev.get("file"), dataset_dir)
            sel = sh.select_field_from_catalog(
                field_entries,
                key_prefix=f"{key_base}_s{s_idx}",
                file_label=f"Curve {s_idx + 1} CSV",
                col_label=f"Curve {s_idx + 1} Column",
                default_file_index=f_idx,
                default_col=s_prev.get("column"),
            )
            assert sel is not None
            s_entry, s_col = sel
        with sc2:
            s_label = st.text_input(
                f"Curve {s_idx + 1} Label",
                value=str(s_prev.get("label") or s_col),
                key=f"{key_base}_s{s_idx}_lbl",
            )
        with sc3:
            s_axis_default = 1 if str(s_prev.get("axis", "left")).lower() == "right" else 0
            s_axis = st.selectbox(
                "Y-Axis",
                options=["left", "right"],
                index=s_axis_default,
                disabled=(normalize != "none"),
                key=f"{key_base}_s{s_idx}_axis",
            )
        series_list.append(
            {
                "file": sh.entry_to_spec_path(s_entry, dataset_dir),
                "column": s_col,
                "label": s_label,
                "axis": "left" if normalize != "none" else str(s_axis),
            }
        )

    return {
        "type": "profile",
        "title": panel_title,
        "n_points": int(panel.get("n_points", 200)),
        "method": str(method),
        "normalize": str(normalize),
        "show_geometry": bool(panel.get("show_geometry", True)),
        "series": series_list,
    }


def render_figure_composer(
    dataset_name: str | None,
    dataset_dir: Path | None,
    catalog: list[interp.CatalogEntry],
) -> None:
    """Renders the visual multi-panel Matplotlib Figure Composer workspace."""
    st.title("Multi-Panel Figure Composer")
    st.caption(
        "Compose 2×2 (or custom rows × cols) comparison figures mixing 2D maps, contour overlays, "
        "Tilt-Depth estimates, and 1D A–B profiles. Export publication PNG/PDF and reproducible JSON recipes."
    )

    field_entries = sh.filter_field_entries(catalog, include_equivalent_layers=False)
    tilt_depth_entries = [e for e in catalog if e.category == "tilt_depth"]
    if not field_entries:
        st.info("No 2D field CSVs available. Select a dataset or load an external CSV in the sidebar.")
        return

    st.session_state.setdefault("composer_rev", 0)

    # Reset composer state when active dataset changes
    if (
        st.session_state.get("composer_spec") is None
        or st.session_state.get("composer_dataset") != dataset_name
    ):
        existing_recipes = _discover_figure_recipes(dataset_dir)
        if existing_recipes:
            with existing_recipes[0].open("r", encoding="utf-8") as fh:
                st.session_state["composer_spec"] = json.load(fh)
        else:
            st.session_state["composer_spec"] = _build_preset_spec(
                "2x2_4maps", field_entries, dataset_name, dataset_dir
            )
        st.session_state["composer_dataset"] = dataset_name
        st.session_state["composer_rev"] = int(st.session_state["composer_rev"]) + 1

    # --- Top Loader / Preset Toolbar ---
    recipes = _discover_figure_recipes(dataset_dir)
    tb1, tb2, tb3 = st.columns([1.4, 1.4, 1.0])
    with tb1:
        preset_map = {
            "2x2_4maps": "Preset: 2×2 (4 Maps)",
            "2x2_3maps_1profile": "Preset: 2×2 (3 Maps + 1 Profile)",
            "1x2_map_profile": "Preset: 1×2 (Map + Profile)",
        }
        chosen_preset = st.selectbox(
            "Start From Preset",
            options=list(preset_map.keys()),
            format_func=lambda k: preset_map[k],
            key="cmp_preset_sel",
        )
        if st.button("Apply Preset", width="stretch"):
            st.session_state["composer_spec"] = _build_preset_spec(
                str(chosen_preset), field_entries, dataset_name, dataset_dir
            )
            st.session_state["composer_rev"] = int(st.session_state["composer_rev"]) + 1
            st.rerun()
    with tb2:
        if recipes:
            chosen_recipe = st.selectbox(
                "Load Saved JSON Recipe",
                options=recipes,
                format_func=lambda p: p.name,
                key="cmp_recipe_sel",
            )
            if st.button("Load Selected Recipe", width="stretch"):
                with Path(chosen_recipe).open("r", encoding="utf-8") as fh:
                    st.session_state["composer_spec"] = json.load(fh)
                st.session_state["composer_rev"] = int(st.session_state["composer_rev"]) + 1
                st.rerun()
        else:
            st.caption("No saved figure recipes in `config/` yet.")
    with tb3:
        active_a, active_b = sh.get_active_transect()
        st.markdown("**Active A–B Sync**")
        if st.button(
            "Import A–B from Profiles",
            disabled=(active_a is None or active_b is None),
            width="stretch",
        ):
            if active_a is not None and active_b is not None:
                cur_spec = copy.deepcopy(st.session_state["composer_spec"])
                cur_spec["transect"] = {
                    "point_a": [round(active_a[0], 2), round(active_a[1], 2)],
                    "point_b": [round(active_b[0], 2), round(active_b[1], 2)],
                    "label_a": "A",
                    "label_b": "B",
                }
                st.session_state["composer_spec"] = cur_spec
                st.session_state["composer_rev"] = int(st.session_state["composer_rev"]) + 1
                st.rerun()

    spec_in: dict[str, Any] = copy.deepcopy(st.session_state["composer_spec"])
    rev = int(st.session_state["composer_rev"])

    st.divider()

    # --- Global Figure Layout & Transect Settings ---
    st.subheader("1. Figure Layout & Shared Transect")
    g1, g2, g3, g4, g5 = st.columns([2.2, 0.8, 0.8, 0.9, 0.9])
    with g1:
        fig_title = st.text_input(
            "Figure Suptitle",
            value=str(spec_in.get("title", "Multi-View Geophysical Interpretation")),
            key=f"cmp_r{rev}_title",
        )
    with g2:
        nrows = int(
            st.number_input("Rows", min_value=1, max_value=3, value=int(spec_in.get("nrows", 2)), step=1, key=f"cmp_r{rev}_rows")
        )
    with g3:
        ncols = int(
            st.number_input("Cols", min_value=1, max_value=3, value=int(spec_in.get("ncols", 2)), step=1, key=f"cmp_r{rev}_cols")
        )
    raw_fs = spec_in.get("figsize", [14.0, 11.0])
    with g4:
        fig_w = float(
            st.number_input("Width (in)", min_value=6.0, max_value=24.0, value=float(raw_fs[0]), step=0.5, key=f"cmp_r{rev}_fw")
        )
    with g5:
        fig_h = float(
            st.number_input("Height (in)", min_value=4.0, max_value=20.0, value=float(raw_fs[1]), step=0.5, key=f"cmp_r{rev}_fh")
        )

    opt1, opt2 = st.columns([1, 2])
    with opt1:
        show_panel_labels = st.checkbox(
            "Show (a), (b), (c)... labels",
            value=bool(spec_in.get("show_panel_labels", True)),
            key=f"cmp_r{rev}_plabels",
        )
    with opt2:
        dpi = int(st.select_slider("Export DPI", options=[150, 200, 300, 450], value=int(spec_in.get("dpi", 300)), key=f"cmp_r{rev}_dpi"))

    raw_tr = spec_in.get("transect") or {}
    raw_pa = raw_tr.get("point_a", [0.0, 2000.0])
    raw_pb = raw_tr.get("point_b", [4000.0, 2000.0])
    tr1, tr2, tr3, tr4 = st.columns(4)
    with tr1:
        tr_ax = float(st.number_input("Shared A — X (m)", value=float(raw_pa[0]), step=50.0, key=f"cmp_r{rev}_ax"))
    with tr2:
        tr_ay = float(st.number_input("Shared A — Y (m)", value=float(raw_pa[1]), step=50.0, key=f"cmp_r{rev}_ay"))
    with tr3:
        tr_bx = float(st.number_input("Shared B — X (m)", value=float(raw_pb[0]), step=50.0, key=f"cmp_r{rev}_bx"))
    with tr4:
        tr_by = float(st.number_input("Shared B — Y (m)", value=float(raw_pb[1]), step=50.0, key=f"cmp_r{rev}_by"))

    # --- Per-Panel Editors ---
    st.subheader("2. Configure Panels")
    n_slots = nrows * ncols
    existing_panels: list[dict[str, Any]] = list(spec_in.get("panels", []))
    while len(existing_panels) < n_slots:
        existing_panels.append(
            _default_map_panel(field_entries, dataset_dir, idx=len(existing_panels))
        )
    existing_panels = existing_panels[:n_slots]

    tab_names = [f"Panel {i + 1} ({chr(ord('a') + i)})" for i in range(n_slots)]
    panel_tabs = st.tabs(tab_names)
    updated_panels: list[dict[str, Any]] = []

    for idx, tab in enumerate(panel_tabs):
        with tab:
            cur_panel = existing_panels[idx]
            cur_type = str(cur_panel.get("type", "map")).lower()
            panel_type = st.radio(
                "Panel Type",
                options=["map", "profile"],
                index=0 if cur_type == "map" else 1,
                format_func=lambda t: "2D Map" if t == "map" else "1D A–B Profile",
                horizontal=True,
                key=f"cmp_r{rev}_p{idx}_type",
            )
            if panel_type == "map":
                updated_panels.append(
                    _edit_map_panel(cur_panel, idx, field_entries, tilt_depth_entries, dataset_dir, rev)
                )
            else:
                updated_panels.append(
                    _edit_profile_panel(cur_panel, idx, field_entries, dataset_dir, rev)
                )

    composed_spec: dict[str, Any] = {
        "title": fig_title,
        "nrows": nrows,
        "ncols": ncols,
        "figsize": [fig_w, fig_h],
        "dpi": dpi,
        "show_panel_labels": show_panel_labels,
        "transect": {
            "point_a": [tr_ax, tr_ay],
            "point_b": [tr_bx, tr_by],
            "label_a": "A",
            "label_b": "B",
        },
        "panels": updated_panels,
    }
    st.session_state["composer_spec"] = composed_spec

    # --- Render Matplotlib Preview & Export ---
    st.divider()
    st.subheader("3. Publication Figure Preview & Export")

    try:
        fig, _ = composer.compose_figure_from_spec(
            spec=composed_spec,
            dataset_dir=dataset_dir,
            close=False,
        )
    except Exception as exc:
        st.error(f"Could not render composed figure: {exc}")
        return

    st.pyplot(fig, width="stretch")
    png_bytes = sh.figure_to_bytes(fig, fmt="png", dpi=dpi)
    pdf_bytes = sh.figure_to_bytes(fig, fmt="pdf", dpi=dpi)
    sh.close_figure(fig)

    save_name_raw = st.text_input(
        "Output Base Name (for PNG and JSON recipe)",
        value=f"fig_{dataset_name or 'survey'}_comparison",
        key=f"cmp_r{rev}_savename",
    )
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", save_name_raw.strip()).strip("_") or "composed_figure"

    ex1, ex2, ex3, ex4 = st.columns(4)
    with ex1:
        st.download_button(
            "Download PNG",
            data=png_bytes,
            file_name=f"{safe_stem}.png",
            mime="image/png",
            width="stretch",
        )
    with ex2:
        st.download_button(
            "Download PDF",
            data=pdf_bytes,
            file_name=f"{safe_stem}.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with ex3:
        if st.button("Save PNG to figures/", width="stretch"):
            fig_dir = (
                dataset_dir / ct.FIGURES_SUBDIR
                if dataset_dir is not None
                else Path.cwd() / ct.FIGURES_SUBDIR
            )
            fig_dir.mkdir(parents=True, exist_ok=True)
            out_png = fig_dir / f"{safe_stem}.png"
            out_png.write_bytes(png_bytes)
            st.success(f"Saved figure to `{out_png}`.")
    with ex4:
        if st.button("Save JSON Recipe to config/", type="primary", width="stretch"):
            cfg_dir = (
                dataset_dir / "config"
                if dataset_dir is not None
                else Path.cwd() / "config"
            )
            out_json = composer.save_figure_spec(composed_spec, cfg_dir / f"{safe_stem}.json")
            st.success(f"Saved recipe to `{out_json}`.")

    with st.expander("JSON Figure Recipe & Reproducible CLI Command", expanded=False):
        st.json(composed_spec)
        ds_flag = f" --dataset {dataset_name}" if dataset_name else ""
        st.code(
            f"python code/tools/compose_figure.py --spec {safe_stem}.json{ds_flag}",
            language="bash",
        )
