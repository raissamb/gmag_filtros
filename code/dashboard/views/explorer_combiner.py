"""Field Explorer & Derived Map Combiner view for the Gmag Filtros Streamlit app."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

import dashboard.shared as sh
import modules.constants as ct
import modules.interpretation as interp


def _sanitize_name(raw: str) -> str:
    """Sanitizes a user-entered output filename stem."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.strip()).strip("_")
    return cleaned or "derived_field"


def _render_field_stats(layer: interp.FieldLayer) -> None:
    """Displays summary KPI metrics for a FieldLayer."""
    finite = layer.values[np.isfinite(layer.values)]
    total = int(layer.values.size)
    valid_cnt = int(finite.size)
    pct_valid = 100.0 * valid_cnt / max(total, 1)
    is_regular = interp.try_reshape_regular_grid(layer.easting, layer.northing, layer.values) is not None

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Geometry", "Regular Grid" if is_regular else "Scattered", f"N = {total:,}")
    c2.metric("Valid Points", f"{valid_cnt:,}", f"{pct_valid:.1f}%")
    if valid_cnt > 0:
        c3.metric("Min", f"{float(np.min(finite)):.4g} {layer.unit}")
        c4.metric("Max", f"{float(np.max(finite)):.4g} {layer.unit}")
        c5.metric("Std Dev", f"{float(np.std(finite)):.4g} {layer.unit}")
    else:
        c3.metric("Min", "NaN")
        c4.metric("Max", "NaN")
        c5.metric("Std Dev", "NaN")


def render_explorer_combiner(
    dataset_name: str | None,
    dataset_dir: Path | None,
    catalog: list[interp.CatalogEntry],
) -> None:
    """Renders the Field Explorer and Map Algebra / Derived Map Combiner workspace."""
    st.title("Field Explorer & Combiner")
    st.caption(
        "Inspect any dataset or external field interactively, or combine transformations "
        "(e.g., ASA-masked Tilt, map differences, ratios) into reproducible CSV + JSON products."
    )

    field_entries = sh.filter_field_entries(catalog, include_equivalent_layers=True)
    if not field_entries:
        st.info("No spatial CSV files discovered yet. Choose a dataset or load an external CSV in the sidebar.")
        return

    tab_explore, tab_combine = st.tabs(["Quick 2D Explorer", "Derived Map Combiner (Map Algebra)"])

    # ---------------------------------------------------------
    # TAB 1: QUICK 2D EXPLORER
    # ---------------------------------------------------------
    with tab_explore:
        col_sel, col_opt = st.columns([2, 1])
        with col_sel:
            selection = sh.select_field_from_catalog(
                field_entries,
                key_prefix="explore",
                file_label="Field CSV",
                col_label="Field Column",
            )
        with col_opt:
            cmap = st.selectbox("Colormap", sh.COMMON_COLORMAPS, index=0, key="explore_cmap")
            symmetric = st.checkbox("Zero-centered color scale", value=False, key="explore_sym")

        if selection is not None:
            entry, col_name = selection
            layer = sh.cached_load_layer(str(entry.path), col_name)
            _render_field_stats(layer)
            pt_a, pt_b = sh.get_active_transect()
            show_ab = st.checkbox(
                "Overlay active A–B transect",
                value=(pt_a is not None and pt_b is not None),
                disabled=(pt_a is None or pt_b is None),
                key="explore_show_ab",
            )
            fig = sh.build_plotly_2d_map(
                layer=layer,
                title=f"{entry.relative_path} — {col_name} ({layer.unit})",
                cmap=str(cmap),
                symmetric=symmetric,
                point_a=pt_a if show_ab else None,
                point_b=pt_b if show_ab else None,
                enable_point_picking=False,
                height=580,
            )
            st.plotly_chart(fig, width="stretch")

    # ---------------------------------------------------------
    # TAB 2: DERIVED MAP COMBINER
    # ---------------------------------------------------------
    with tab_combine:
        map_entries = sh.filter_field_entries(catalog, include_equivalent_layers=False)
        if not map_entries:
            st.info("No 2D field CSVs available to combine.")
            return

        left_col, right_col = st.columns([1.05, 1.45])
        with left_col:
            st.subheader("1. Select Operation & Inputs")
            op_labels: dict[interp.CombineOperation, str] = {
                "mask_by_threshold": "Mask Primary by Secondary Threshold (e.g., ASA-masked Tilt)",
                "difference": "Difference (Primary − Secondary)",
                "sum": "Sum (Primary + Secondary)",
                "ratio": "Ratio (Primary / Secondary)",
                "product": "Product (Primary × Secondary)",
                "normalize": "Normalize Primary (Min-Max or Z-Score)",
            }
            op_options: list[interp.CombineOperation] = list(op_labels.keys())
            operation = st.selectbox(
                "Combination Operation",
                options=op_options,
                index=0,
                format_func=lambda k: op_labels[k],
                key="comb_op",
            )

            # Helpful default indices for ASA-masked Tilt on datasets that contain them
            default_prim_idx = next(
                (i for i, e in enumerate(map_entries) if "tilt" in e.relative_path.lower()), 0
            )
            default_prim_col = "residual_tilt" if "tilt" in map_entries[default_prim_idx].relative_path.lower() else None
            prim_sel = sh.select_field_from_catalog(
                map_entries,
                key_prefix="comb_prim",
                file_label="Primary Field CSV",
                col_label="Primary Column",
                default_file_index=default_prim_idx,
                default_col=default_prim_col,
            )

            sec_sel: tuple[interp.CatalogEntry, str] | None = None
            params: dict[str, Any] = {}
            if operation != "normalize":
                default_sec_idx = next(
                    (i for i, e in enumerate(map_entries) if "asa" in e.relative_path.lower()), 0
                )
                sec_sel = sh.select_field_from_catalog(
                    map_entries,
                    key_prefix="comb_sec",
                    file_label="Secondary Field CSV",
                    col_label="Secondary Column",
                    default_file_index=default_sec_idx,
                )

            if operation == "mask_by_threshold":
                threshold_pct = st.slider(
                    "Threshold (% of Secondary Peak)",
                    min_value=0.0,
                    max_value=80.0,
                    value=25.0,
                    step=1.0,
                    key="comb_mask_pct",
                )
                params["mask_threshold_pct"] = float(threshold_pct)
            elif operation == "normalize":
                norm_mode = st.radio(
                    "Normalization Mode",
                    options=["minmax", "zscore"],
                    horizontal=True,
                    key="comb_norm_mode",
                )
                params["mode"] = str(norm_mode)
            elif operation == "ratio":
                eps = st.number_input(
                    "Zero-division guard (|secondary| <= eps → NaN)",
                    value=1e-6,
                    format="%.1e",
                    key="comb_ratio_eps",
                )
                params["eps"] = float(eps)

            st.divider()
            st.subheader("2. Display & Output Metadata")
            default_cmap_idx = (
                sh.COMMON_COLORMAPS.index("seismic")
                if operation in ("mask_by_threshold", "difference")
                else 0
            )
            preview_cmap = st.selectbox(
                "Preview Colormap",
                sh.COMMON_COLORMAPS,
                index=default_cmap_idx,
                key="comb_cmap",
            )
            preview_sym = st.checkbox(
                "Zero-centered scale",
                value=(operation in ("mask_by_threshold", "difference")),
                key="comb_sym",
            )

            default_out_name = f"{prim_sel[1]}_{operation}" if prim_sel is not None else "derived_map"
            out_name = st.text_input("Output Name (file stem)", value=default_out_name, key="comb_out_name")
            out_col = st.text_input("Output Column Name", value=_sanitize_name(out_name), key="comb_out_col")

        with right_col:
            if prim_sel is None:
                return
            prim_entry, prim_col = prim_sel
            prim_layer = sh.cached_load_layer(str(prim_entry.path), prim_col)

            sec_layer: interp.FieldLayer | None = None
            sec_spec: dict[str, Any] | None = None
            if operation != "normalize" and sec_sel is not None:
                sec_entry, sec_col = sec_sel
                sec_layer = sh.cached_load_layer(str(sec_entry.path), sec_col)
                sec_spec = {
                    "file": sh.entry_to_spec_path(sec_entry, dataset_dir),
                    "column": sec_col,
                }

            try:
                derived = interp.combine_fields(
                    primary=prim_layer,
                    secondary=sec_layer,
                    operation=operation,
                    params=params,
                    output_column=_sanitize_name(out_col),
                )
            except Exception as exc:
                st.error(f"Could not combine fields: {exc}")
                return

            _render_field_stats(derived)

            fig_comb = sh.build_plotly_2d_map(
                layer=derived,
                title=f"Derived Preview: {derived.column} ({derived.unit})",
                cmap=str(preview_cmap),
                symmetric=preview_sym,
                enable_point_picking=False,
                height=520,
            )
            st.plotly_chart(fig_comb, width="stretch")

            safe_stem = _sanitize_name(out_name)
            recipe: dict[str, Any] = {
                "name": safe_stem,
                "operation": operation,
                "primary": {
                    "file": sh.entry_to_spec_path(prim_entry, dataset_dir),
                    "column": prim_col,
                },
                "secondary": sec_spec,
                "parameters": params,
                "output_column": derived.column,
                "unit": derived.unit,
            }

            save_dir = (
                dataset_dir / ct.INTERPRETATION_SUBDIR
                if dataset_dir is not None
                else Path.cwd() / ct.INTERPRETATION_SUBDIR
            )

            btn_c1, btn_c2 = st.columns(2)
            with btn_c1:
                if st.button("Save Derived CSV + JSON Recipe", type="primary", width="stretch"):
                    csv_path, recipe_path = interp.save_derived_field(derived, recipe, save_dir, safe_stem)
                    sh.clear_all_caches()
                    st.success(f"Saved `{csv_path.name}` and `{recipe_path.name}` in `{save_dir}`.")
                    st.rerun()
            with btn_c2:
                st.download_button(
                    "Download Recipe JSON",
                    data=json.dumps(recipe, indent=4).encode("utf-8"),
                    file_name=f"{safe_stem}_recipe.json",
                    mime="application/json",
                    width="stretch",
                )

            with st.expander("JSON Recipe & Reproducible CLI Command", expanded=False):
                st.json(recipe)
                ds_flag = f" --dataset {dataset_name}" if dataset_name else ""
                st.code(
                    f"python code/tools/compose_figure.py{ds_flag} "
                    f"--derived interpretation/{safe_stem}_recipe.json",
                    language="bash",
                )
