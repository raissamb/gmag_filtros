"""Shared helpers, cached loaders, and Plotly/Matplotlib utilities for the Gmag Filtros Streamlit app."""

from __future__ import annotations

import io
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from matplotlib.figure import Figure

CURRENT_FILE_PATH = Path(__file__).resolve()
CODE_ROOT = CURRENT_FILE_PATH.parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

PROJECT_HOME = CODE_ROOT.parent
DEFAULT_DATA_DIR = PROJECT_HOME / "data"

import modules.constants as ct
import modules.interpretation as interp

COMMON_COLORMAPS: tuple[str, ...] = (
    "jet",
    "viridis",
    "viridis_r",
    "seismic",
    "RdBu_r",
    "coolwarm",
    "plasma",
    "inferno",
    "cividis",
    "Greys",
    "terrain",
)

_MPL_TO_PLOTLY_CMAP: dict[str, str] = {
    "jet": "Jet",
    "viridis": "Viridis",
    "viridis_r": "Viridis_r",
    "seismic": "RdBu_r",
    "RdBu_r": "RdBu_r",
    "coolwarm": "RdBu_r",
    "plasma": "Plasma",
    "inferno": "Inferno",
    "cividis": "Cividis",
    "Greys": "Greys",
    "terrain": "Earth",
}

MAX_PICKER_POINTS = 5000


def mpl_to_plotly_colorscale(cmap: str) -> str:
    """Maps a Matplotlib colormap name to a matching Plotly colorscale name."""
    return _MPL_TO_PLOTLY_CMAP.get(cmap, "Jet")


def get_session_upload_dir() -> Path:
    """Returns a persistent temporary directory for CSV files uploaded during the Streamlit session."""
    if "gmag_upload_dir" not in st.session_state:
        st.session_state["gmag_upload_dir"] = tempfile.mkdtemp(prefix="gmag_uploads_")
    upload_dir = Path(str(st.session_state["gmag_upload_dir"]))
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def init_session_state() -> None:
    """Initializes shared session-state keys used across dashboard views."""
    st.session_state.setdefault("external_entries", [])
    st.session_state.setdefault("active_point_a", None)
    st.session_state.setdefault("active_point_b", None)
    st.session_state.setdefault("pick_target", "A")
    st.session_state.setdefault("last_click_token", None)
    st.session_state.setdefault("composer_spec", None)
    st.session_state.setdefault("composer_dataset", None)


def get_active_transect() -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Reads the currently selected A and B transect endpoints from session state."""
    raw_a = st.session_state.get("active_point_a")
    raw_b = st.session_state.get("active_point_b")
    pt_a = (float(raw_a[0]), float(raw_a[1])) if isinstance(raw_a, (list, tuple)) and len(raw_a) == 2 else None
    pt_b = (float(raw_b[0]), float(raw_b[1])) if isinstance(raw_b, (list, tuple)) and len(raw_b) == 2 else None
    return pt_a, pt_b


def set_active_transect(
    point_a: tuple[float, float] | None,
    point_b: tuple[float, float] | None,
) -> None:
    """Updates the shared A and B transect endpoints in session state."""
    st.session_state["active_point_a"] = list(point_a) if point_a is not None else None
    st.session_state["active_point_b"] = list(point_b) if point_b is not None else None


@st.cache_data(show_spinner=False)
def cached_discover_products(dataset_dir_str: str) -> list[interp.CatalogEntry]:
    """Discovers and caches spatial CSV products inside a dataset directory."""
    return interp.discover_dataset_products(Path(dataset_dir_str))


@st.cache_data(show_spinner=False)
def cached_load_layer(
    filepath_str: str,
    column: str,
    unit: str | None = None,
) -> interp.FieldLayer:
    """Loads and caches a FieldLayer from disk."""
    return interp.load_field_layer(filepath=Path(filepath_str), column=column, unit=unit)


def clear_all_caches() -> None:
    """Clears cached catalog and layer data so newly saved files appear immediately."""
    cached_discover_products.clear()
    cached_load_layer.clear()


def build_external_catalog_entry(csv_path: Path) -> interp.CatalogEntry:
    """Validates an external CSV file and constructs a CatalogEntry for it."""
    df, resolved = interp.load_survey_dataframe(csv_path)
    excluded = set(ct.COORDINATE_COLUMNS)
    numeric_cols = [str(c) for c in df.select_dtypes(include="number").columns.tolist()]
    field_cols = [c for c in numeric_cols if c not in excluded]
    if not field_cols:
        raise ValueError(f"No numeric field columns found in '{resolved.name}'.")

    category: interp.ProductCategory = (
        "tilt_depth"
        if resolved.name.lower().endswith("tilt_depth_estimates.csv") or "depth_to_top_m" in df.columns
        else "other"
    )
    return interp.CatalogEntry(
        dataset="external",
        category=category,
        path=resolved,
        relative_path=f"external/{resolved.name}",
        columns=field_cols,
        n_points=int(len(df)),
    )


def register_external_entry(entry: interp.CatalogEntry) -> None:
    """Adds or replaces an external CatalogEntry in session state."""
    existing: list[interp.CatalogEntry] = list(st.session_state.get("external_entries", []))
    filtered = [item for item in existing if item.path != entry.path]
    filtered.append(entry)
    st.session_state["external_entries"] = filtered


def get_merged_catalog(dataset_dir: Path | None) -> list[interp.CatalogEntry]:
    """Combines dataset-discovered products with any user-loaded external CSV entries."""
    entries: list[interp.CatalogEntry] = []
    if dataset_dir is not None and dataset_dir.is_dir():
        entries.extend(cached_discover_products(str(dataset_dir.resolve())))
    ext_entries: list[interp.CatalogEntry] = list(st.session_state.get("external_entries", []))
    entries.extend(ext_entries)
    return entries


def filter_field_entries(
    entries: Sequence[interp.CatalogEntry],
    include_equivalent_layers: bool = False,
) -> list[interp.CatalogEntry]:
    """Filters catalog entries to 2D map/profile-compatible CSV products."""
    excluded: set[str] = {"tilt_depth"}
    if not include_equivalent_layers:
        excluded.add("equivalent_layer")
    return [e for e in entries if e.category not in excluded]


def format_entry_option(entry: interp.CatalogEntry) -> str:
    """Formats a CatalogEntry concisely for dropdown menus."""
    tag = "external" if entry.dataset == "external" else entry.category
    return f"[{tag}] {entry.relative_path} (N={entry.n_points})"


def entry_to_spec_path(entry: interp.CatalogEntry, dataset_dir: Path | None) -> str:
    """Converts a CatalogEntry path into a clean relative JSON path when inside dataset_dir."""
    if dataset_dir is not None:
        try:
            return entry.path.resolve().relative_to(dataset_dir.resolve()).as_posix()
        except ValueError:
            pass
    return entry.path.resolve().as_posix()


def select_field_from_catalog(
    entries: Sequence[interp.CatalogEntry],
    key_prefix: str,
    file_label: str = "Data File",
    col_label: str = "Field Column",
    default_file_index: int = 0,
    default_col: str | None = None,
) -> tuple[interp.CatalogEntry, str] | None:
    """Renders paired file and column selectboxes from a catalog list."""
    if not entries:
        st.info("No spatial CSV products available. Select a dataset or load an external CSV in the sidebar.")
        return None

    option_labels = [format_entry_option(e) for e in entries]
    safe_idx = min(max(default_file_index, 0), len(entries) - 1)
    chosen_idx = st.selectbox(
        file_label,
        options=list(range(len(entries))),
        index=safe_idx,
        format_func=lambda idx: option_labels[idx],
        key=f"{key_prefix}_file",
    )
    entry = entries[int(chosen_idx)]

    col_idx = len(entry.columns) - 1
    if default_col is not None and default_col in entry.columns:
        col_idx = entry.columns.index(default_col)

    chosen_col = st.selectbox(
        col_label,
        options=entry.columns,
        index=col_idx,
        key=f"{key_prefix}_col",
    )
    return entry, str(chosen_col)


def build_plotly_2d_map(
    layer: interp.FieldLayer,
    title: str | None = None,
    cmap: str = "jet",
    symmetric: bool = False,
    point_a: tuple[float, float] | None = None,
    point_b: tuple[float, float] | None = None,
    enable_point_picking: bool = False,
    height: int = 560,
) -> go.Figure:
    """Builds an interactive Plotly 2D geophysical map supporting grids, scattered data, and A-B picking."""
    fig = go.Figure()
    colorscale = mpl_to_plotly_colorscale(cmap)

    finite = layer.values[np.isfinite(layer.values)]
    zmin: float | None = None
    zmax: float | None = None
    if symmetric and finite.size > 0:
        vabs = float(np.max(np.abs(finite)))
        if vabs > 0.0:
            zmin, zmax = -vabs, vabs

    regular = interp.try_reshape_regular_grid(layer.easting, layer.northing, layer.values)
    if regular is not None:
        ux, uy, z_grid = regular
        fig.add_trace(
            go.Heatmap(
                x=ux,
                y=uy,
                z=z_grid,
                colorscale=colorscale,
                zmin=zmin,
                zmax=zmax,
                colorbar=dict(title=layer.unit),
                hoverinfo="skip" if enable_point_picking else "x+y+z",
                hovertemplate=(
                    None
                    if enable_point_picking
                    else f"X: %{{x:.1f}} m<br>Y: %{{y:.1f}} m<br>{layer.label}: %{{z:.4g}} {layer.unit}<extra></extra>"
                ),
                name=layer.label,
            )
        )
        if enable_point_picking:
            stride = max(1, int(np.ceil(np.sqrt(layer.values.size / MAX_PICKER_POINTS))))
            sub_x = ux[::stride]
            sub_y = uy[::stride]
            sub_z = z_grid[::stride, ::stride]
            gx, gy = np.meshgrid(sub_x, sub_y)
            fig.add_trace(
                go.Scatter(
                    x=gx.ravel(),
                    y=gy.ravel(),
                    mode="markers",
                    marker=dict(size=9, color="rgba(0,0,0,0.01)"),
                    customdata=sub_z.ravel(),
                    hovertemplate=(
                        f"X: %{{x:.1f}} m<br>Y: %{{y:.1f}} m<br>"
                        f"{layer.label}: %{{customdata:.4g}} {layer.unit}<extra></extra>"
                    ),
                    showlegend=False,
                    name="picker_grid",
                )
            )
    else:
        valid = np.isfinite(layer.easting) & np.isfinite(layer.northing) & np.isfinite(layer.values)
        fig.add_trace(
            go.Scatter(
                x=layer.easting[valid],
                y=layer.northing[valid],
                mode="markers",
                marker=dict(
                    size=7,
                    color=layer.values[valid],
                    colorscale=colorscale,
                    cmin=zmin,
                    cmax=zmax,
                    colorbar=dict(title=layer.unit),
                ),
                hovertemplate=(
                    f"X: %{{x:.1f}} m<br>Y: %{{y:.1f}} m<br>"
                    f"{layer.label}: %{{marker.color:.4g}} {layer.unit}<extra></extra>"
                ),
                showlegend=False,
                name=layer.label,
            )
        )

    # Overlay active A / B endpoints and connecting transect line
    if point_a is not None and point_b is not None:
        fig.add_trace(
            go.Scatter(
                x=[point_a[0], point_b[0]],
                y=[point_a[1], point_b[1]],
                mode="lines",
                line=dict(color="white", width=5),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[point_a[0], point_b[0]],
                y=[point_a[1], point_b[1]],
                mode="lines",
                line=dict(color="black", width=2.5, dash="dash"),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    marker_pts: list[tuple[str, tuple[float, float]]] = []
    if point_a is not None:
        marker_pts.append(("A", point_a))
    if point_b is not None:
        marker_pts.append(("B", point_b))
    if marker_pts:
        fig.add_trace(
            go.Scatter(
                x=[pt[1][0] for pt in marker_pts],
                y=[pt[1][1] for pt in marker_pts],
                mode="markers+text",
                text=[pt[0] for pt in marker_pts],
                textposition="top center",
                textfont=dict(size=14, color="black"),
                marker=dict(
                    size=12,
                    color="white",
                    line=dict(color="black", width=2),
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.update_layout(
        title=title or f"{layer.label} ({layer.unit})",
        xaxis_title="Easting (m)",
        yaxis_title="Northing (m)",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        height=height,
        margin=dict(l=55, r=25, t=50, b=50),
        clickmode="event+select" if enable_point_picking else "event",
    )
    return fig


def figure_to_bytes(
    fig: Figure,
    fmt: Literal["png", "pdf", "svg"] = "png",
    dpi: int = 300,
) -> bytes:
    """Serializes a Matplotlib Figure into in-memory bytes for Streamlit download buttons."""
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def close_figure(fig: Figure) -> None:
    """Explicitly closes a Matplotlib Figure to prevent memory leaks across Streamlit reruns."""
    plt.close(fig)
