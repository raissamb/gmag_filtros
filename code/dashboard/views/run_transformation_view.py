"""JSON-backed on-the-fly equivalent-layer transformation runner for Gmag Filtros."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import streamlit as st

CURRENT_FILE_PATH = Path(__file__).resolve()
CODE_ROOT = CURRENT_FILE_PATH.parent.parent.parent
EQ_DIR = CODE_ROOT / "equivalent_layer"
for path_str in (str(CODE_ROOT), str(EQ_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

import dashboard.shared as sh
import equivalent_layer.transformation_stage as trans_stage
import modules.constants as ct
import modules.interpretation as interp

SUPPORTED_TRANS_TYPES: tuple[str, ...] = (
    "upward_continuation",
    "downward_continuation",
    "reduction_to_pole",
    "horizontal_gradient_magnitude",
    "vertical_derivative",
    "analytical_signal",
    "tilt_angle",
)


def _discover_eq_layers(
    dataset_dir: Path,
    catalog: list[interp.CatalogEntry],
) -> list[dict[str, Any]]:
    """Lists available inverted equivalent layers along with point count N and parent config metadata."""
    layers: list[dict[str, Any]] = []
    for entry in catalog:
        if entry.category != "equivalent_layer":
            continue
        eq_dir = entry.path.parent
        eq_name = eq_dir.name
        data_type = "gravity" if entry.path.name.lower().startswith("grav") else "magnetic"
        cfg_path = dataset_dir / "config" / f"{eq_name}.json"
        cfg_data: dict[str, Any] | None = None
        if cfg_path.exists():
            try:
                with cfg_path.open("r", encoding="utf-8") as fh:
                    cfg_data = json.load(fh)
            except Exception:
                cfg_data = None
        layers.append(
            {
                "eq_layer_name": eq_name,
                "data_type": data_type,
                "n_points": entry.n_points,
                "csv_path": entry.path,
                "config_path": cfg_path if cfg_path.exists() else None,
                "config": cfg_data,
            }
        )
    return layers


def _find_latest_png_in_dir(target_dir: Path) -> Path | None:
    """Returns the most recently modified PNG file inside a transformation output directory."""
    if not target_dir.is_dir():
        return None
    pngs = sorted(target_dir.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    return pngs[0] if pngs else None


def render_run_transformation(
    dataset_name: str | None,
    dataset_dir: Path | None,
    catalog: list[interp.CatalogEntry],
) -> None:
    """Renders the JSON-backed on-the-fly transformation generator and runner."""
    st.title("Run Equivalent-Layer Transformation (JSON-Backed)")
    st.caption(
        "Configure a field transformation over an existing inverted equivalent layer. "
        "Every run writes a standard JSON config to `config/` so results remain 100% reproducible via CLI."
    )

    if dataset_name is None or dataset_dir is None:
        st.info("Select a project dataset in the sidebar to run equivalent-layer transformations.")
        return

    eq_layers = _discover_eq_layers(dataset_dir, catalog)
    if not eq_layers:
        st.warning(
            f"No inverted equivalent layers (`*_standard_equivalent_sources_parameters.csv`) found in `{dataset_dir}`. "
            "Run an inversion first via `python code/equivalent_layer/run_ceq.py`."
        )
        return

    # 1. Select Equivalent Layer
    layer_labels = [
        f"{item['eq_layer_name']} ({item['data_type']}, N={item['n_points']:,})"
        for item in eq_layers
    ]
    selected_idx = st.selectbox(
        "Target Equivalent Layer",
        options=list(range(len(eq_layers))),
        format_func=lambda idx: layer_labels[idx],
        key="tr_eq_layer",
    )
    selected_layer = eq_layers[int(selected_idx)]
    eq_name = str(selected_layer["eq_layer_name"])
    data_type = str(selected_layer["data_type"])
    n_points = int(selected_layer["n_points"])
    eq_cfg: dict[str, Any] | None = selected_layer["config"]

    if eq_cfg is None:
        st.error(
            f"Parent config `config/{eq_name}.json` was not found. "
            "Transformation stage requires the parent equivalent-layer JSON config."
        )
        return

    # Display layer summary metrics
    inv_params = eq_cfg.get("inversion_parameters", {})
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Data Type", data_type.capitalize())
    k2.metric("Grid Points (N)", f"{n_points:,}")
    k3.metric("Layer Depth (m)", f"{inv_params.get('z_top', 'N/A')} to {inv_params.get('z_bottom', 'N/A')}")
    k4.metric("Solver", str(inv_params.get("solver", "cholesky")))
    k5.metric("Source Inc / Dec", f"{inv_params.get('incs', 'N/A')}° / {inv_params.get('decs', 'N/A')}°")

    # Large-dataset CLI advisory
    if n_points > ct.LARGE_DATASET_THRESHOLD:
        st.warning(
            f"Large dataset detected (**N = {n_points:,} > {ct.LARGE_DATASET_THRESHOLD:,}**). "
            "Running equivalent-layer transformations on the fly in the browser may take several minutes. "
            "For better stability on large surveys, use **Save JSON Config Only** below and execute it via the CLI."
        )
    else:
        st.info(
            f"Dataset size (**N = {n_points:,}**) is within the interactive threshold "
            f"(≤ {ct.LARGE_DATASET_THRESHOLD:,} points). On-the-fly execution is safe, "
            "or you can save the JSON config and run it from the terminal."
        )

    st.divider()

    # 2. Configure Transformation Type & Parameters
    left_col, right_col = st.columns([1.15, 1.0])
    with left_col:
        st.subheader("Transformation Parameters")
        trans_type = st.selectbox(
            "Transformation Type",
            options=list(SUPPORTED_TRANS_TYPES),
            format_func=lambda t: t.replace("_", " ").title(),
            key="tr_type",
        )

        params: dict[str, Any] = {}
        if trans_type == "upward_continuation":
            dz = float(st.number_input("Upward Continuation Distance dz (m)", value=500.0, step=50.0))
            params["dz"] = dz
        elif trans_type == "downward_continuation":
            dz = float(st.number_input("Downward Continuation Distance dz (m, negative)", value=-50.0, step=10.0))
            params["dz"] = dz
        elif trans_type == "reduction_to_pole":
            inc_new = float(st.number_input("Target Inclination (deg)", value=90.0, step=5.0))
            dec_new = float(st.number_input("Target Declination (deg)", value=0.0, step=5.0))
            params["inc_new"] = inc_new
            params["dec_new"] = dec_new
            if str(inv_params.get("solver", "cholesky")).lower() not in ("bvls", "trf"):
                st.caption("Note: At low magnetic latitudes, RTP is most stable on a positivity-constrained (`bvls`) layer.")
        elif trans_type in ("horizontal_gradient_magnitude", "analytical_signal"):
            delta = float(st.number_input("Finite-Difference Step delta (m)", min_value=0.01, value=1.0, step=0.5))
            params["delta"] = delta
        elif trans_type == "vertical_derivative":
            order = int(st.selectbox("Derivative Order", options=[1, 2], index=0))
            delta = float(st.number_input("Finite-Difference Step delta (m)", min_value=0.01, value=1.0, step=0.5))
            params["order"] = order
            params["delta"] = delta
        elif trans_type == "tilt_angle":
            delta = float(st.number_input("Finite-Difference Step delta (m)", min_value=0.01, value=1.0, step=0.5))
            degrees = st.checkbox("Output in degrees (instead of radians)", value=True)
            mask_pct = float(
                st.slider("ASA Low-Gradient Mask Threshold (% of peak)", min_value=0.0, max_value=80.0, value=25.0, step=1.0)
            )
            compute_td = st.checkbox("Compute Tilt-Depth along 0° contour (Salem et al., 2008)", value=True)
            params["delta"] = delta
            params["degrees"] = degrees
            params["mask_threshold_pct"] = mask_pct if mask_pct > 0.0 else None
            params["compute_tilt_depth"] = compute_td

        custom_out_field = st.text_input(
            "Custom Output Field Name (leave blank for automatic suffix)",
            value="",
            key="tr_custom_field",
        )
        params["output_field"] = custom_out_field.strip() or None

        default_cfg_stem = f"{trans_type}_{eq_name.removeprefix('eq_')}"
        cfg_stem_raw = st.text_input(
            "JSON Config Name (saved under config/)",
            value=default_cfg_stem,
            key="tr_cfg_name",
        )
        safe_cfg_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", cfg_stem_raw.strip()).strip("_") or trans_type
        cfg_filename = f"{safe_cfg_stem}.json"

    trans_config: dict[str, Any] = {
        "eq_layer_config": eq_name,
        "transformation_type": trans_type,
        "data_type": data_type,
        "execute": True,
        "parameters": params,
    }

    with right_col:
        st.subheader("Generated JSON Config")
        st.json(trans_config)

        cli_cmd = (
            f"python code/equivalent_layer/run_ceq.py "
            f"--dataset {dataset_name} --trans-config {cfg_filename}"
        )
        st.markdown("**Equivalent CLI Command**")
        st.code(cli_cmd, language="bash")

        cfg_target = dataset_dir / "config" / cfg_filename
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Save JSON Config Only", width="stretch"):
                cfg_target.parent.mkdir(parents=True, exist_ok=True)
                with cfg_target.open("w", encoding="utf-8") as fh:
                    json.dump(trans_config, fh, indent=4)
                st.success(f"Saved `{cfg_target}` — ready to run via CLI.")

        with b2:
            if st.button("Save JSON & Run Now", type="primary", width="stretch"):
                cfg_target.parent.mkdir(parents=True, exist_ok=True)
                with cfg_target.open("w", encoding="utf-8") as fh:
                    json.dump(trans_config, fh, indent=4)
                try:
                    with st.spinner(f"Running `{trans_type}` on `{eq_name}` (N={n_points:,})..."):
                        trans_stage.run_transformations(dataset_name, cfg_filename)
                    sh.clear_all_caches()
                    st.success(f"Completed `{trans_type}`! Output added to catalog.")
                    out_dir = dataset_dir / eq_name / "transformations" / safe_cfg_stem
                    latest_png = _find_latest_png_in_dir(out_dir)
                    if latest_png is not None:
                        st.image(str(latest_png), caption=latest_png.name, width="stretch")
                except Exception as exc:
                    st.error(f"Transformation failed: {exc}")
