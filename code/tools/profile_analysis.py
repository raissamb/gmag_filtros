"""
Interactive and scripted A-B profile extraction and plotting tool for Gmag Filtros.

Supports:
- Single CSV with one or multiple field columns overlaid on the same A-B transect
  (e.g., obs, obs_rtp, regional, residual).
- Multiple CSV files overlaid on the same A-B transect (e.g., comparing raw input,
  RTP, upward/downward continuation, or separation products).
- Interactive click-to-pick mode (when --point-a / --point-b are omitted) that
  displays the 2D map, lets the user click A and B, and prints exact reproducible
  coordinates to the terminal.
- Explicit coordinate mode (--point-a X1 Y1 --point-b X2 Y2) for repeatable
  comparisons and scripted workflows.
- Both regular Cartesian grids and scattered observation surveys.
- Automatic output placement under data/<dataset>/profiles/ (with --output-dir
  override and <input_dir>/profiles/ fallback for external files).

Examples
--------
Interactive picking on a single file (auto-overlays all field columns):
    python code/tools/profile_analysis.py data/model5/separation/sep_1/sep_1_results.csv

Interactive picking with specific columns:
    python code/tools/profile_analysis.py data/model5/separation/sep_1/sep_1_results.csv \\
        --fields obs_rtp regional residual

Reproducible profile with explicit coordinates:
    python code/tools/profile_analysis.py data/model5/separation/sep_1/sep_1_results.csv \\
        --fields obs_rtp regional residual \\
        --point-a 0 2000 --point-b 4000 2000 \\
        --name ew_center

Overlay across multiple CSV files (using file:column syntax or --fields):
    python code/tools/profile_analysis.py \\
        data/model5/input/model5_mag.csv:obs \\
        data/model5/eq_equator/transformations/rtp_equator/magnetic_reduction_to_pole.csv:obs_rtp \\
        data/model5/eq_deep/transformations/dc_regional/magnetic_downward_continuation_-1500.0m.csv:obs_dc \\
        --point-a 0 2000 --point-b 4000 2000 --name rtp_vs_regional
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pandas as pd
import verde as vd
from scipy.interpolate import RegularGridInterpolator, griddata

# =========================================================
# PATH SETUP
# =========================================================

CURRENT_FILE_PATH = Path(__file__).resolve()
CODE_ROOT = CURRENT_FILE_PATH.parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

PROJECT_HOME = CODE_ROOT.parent
DATA_FOLDER = PROJECT_HOME / "data"

COORDINATE_COLUMNS = {
    "X",
    "Y",
    "Z",
    "West",
    "East",
    "South",
    "North",
    "Bottom",
    "Top",
}

PRISM_BOUND_COLUMNS = ("West", "East", "South", "North")


# =========================================================
# DATA STRUCTURES & I/O HELPERS
# =========================================================

@dataclass
class ProfileSeries:
    """Single 2D field dataset to be sampled along an A-B transect."""

    filepath: Path
    column: str
    label: str
    easting: np.ndarray
    northing: np.ndarray
    values: np.ndarray


def _resolve_input_path(path_str: str | Path) -> Path:
    """Resolves a CSV path relative to CWD, project root, or data folder."""
    raw = Path(path_str)
    if raw.exists():
        return raw.resolve()

    for base in (PROJECT_HOME, DATA_FOLDER):
        candidate = base / raw
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Input CSV not found: '{path_str}' "
        f"(checked CWD, '{PROJECT_HOME}', and '{DATA_FOLDER}')."
    )


def _parse_file_spec(spec: str | Path) -> tuple[Path, list[str] | None]:
    """
    Parses either 'path/to/file.csv' or 'path/to/file.csv:col1,col2'.
    Handles Windows drive letters safely by checking file existence first.
    """
    if isinstance(spec, Path):
        return _resolve_input_path(spec), None

    # If the entire string resolves to an existing file, no column spec was attached
    try:
        return _resolve_input_path(spec), None
    except FileNotFoundError:
        pass

    # Otherwise try splitting on the last ':' for file:col1,col2 syntax
    if ":" in spec:
        path_part, cols_part = spec.rsplit(":", 1)
        if path_part and cols_part and "/" not in cols_part and "\\" not in cols_part:
            resolved = _resolve_input_path(path_part)
            cols = [c.strip() for c in cols_part.split(",") if c.strip()]
            if not cols:
                raise ValueError(f"Empty column specification in '{spec}'.")
            return resolved, cols

    # Re-raise the standard FileNotFoundError
    return _resolve_input_path(spec), None


def load_survey_csv(
    filepath: str | Path,
    easting_col: str = "X",
    northing_col: str = "Y",
) -> pd.DataFrame:
    """
    Loads a Gmag Filtros CSV and ensures easting/northing columns exist.
    For prism-parameter / Poisson CSVs that store (West, East, South, North)
    without explicit X/Y columns, prism centers are computed automatically.
    """
    resolved = _resolve_input_path(filepath)
    df = pd.read_csv(resolved)

    if easting_col not in df.columns or northing_col not in df.columns:
        if all(col in df.columns for col in PRISM_BOUND_COLUMNS):
            df = df.copy()
            if easting_col not in df.columns:
                df[easting_col] = 0.5 * (df["West"] + df["East"])
            if northing_col not in df.columns:
                df[northing_col] = 0.5 * (df["South"] + df["North"])
        else:
            missing = [c for c in (easting_col, northing_col) if c not in df.columns]
            raise ValueError(
                f"Coordinate column(s) {missing} not found in '{resolved}'. "
                f"Available columns: {list(df.columns)}"
            )

    return df


def _detect_field_columns(
    df: pd.DataFrame,
    easting_col: str,
    northing_col: str,
) -> list[str]:
    """Returns numeric non-coordinate columns suitable for profile plotting."""
    excluded = COORDINATE_COLUMNS | {easting_col, northing_col}
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [col for col in numeric_cols if col not in excluded]


def resolve_series(
    file_paths: str | Path | Sequence[str | Path],
    fields: Sequence[str] | None = None,
    labels: Sequence[str] | None = None,
    easting_col: str = "X",
    northing_col: str = "Y",
) -> list[ProfileSeries]:
    """
    Loads one or more CSV files and resolves which field column(s) to overlay.

    Resolution rules:
    - File specs may include explicit columns via 'path/to/file.csv:col1,col2'.
    - Single file + fields=None -> all numeric non-coordinate columns are overlaid.
    - Single file + fields=[...] -> specified columns from that file are overlaid.
    - Multiple files + fields=None -> the last numeric non-coordinate column
      (typically the derived product, e.g., obs_rtp, obs_uc, residual) is taken
      from each file unless overridden with ':col'.
    - Multiple files + len(fields) == len(files) -> 1-to-1 field per file.
    - Multiple files + other fields -> applies all listed fields to each file
      that contains them.
    """
    if isinstance(file_paths, (str, Path)):
        raw_specs: list[str | Path] = [file_paths]
    else:
        raw_specs = list(file_paths)

    if not raw_specs:
        raise ValueError("At least one input CSV path must be provided.")

    parsed_specs = [_parse_file_spec(spec) for spec in raw_specs]
    field_list = list(fields) if fields is not None else None
    multi_file = len(parsed_specs) > 1

    series_list: list[ProfileSeries] = []
    for idx, (filepath, spec_cols) in enumerate(parsed_specs):
        df = load_survey_csv(filepath, easting_col=easting_col, northing_col=northing_col)
        available_fields = _detect_field_columns(df, easting_col, northing_col)

        if spec_cols is not None:
            chosen_cols = spec_cols
        elif field_list is not None:
            if multi_file and len(field_list) == len(parsed_specs):
                chosen_cols = [field_list[idx]]
            else:
                chosen_cols = field_list
        else:
            if not available_fields:
                raise ValueError(
                    f"No numeric field columns found in '{filepath}'. "
                    f"Columns present: {list(df.columns)}"
                )
            # Single file: overlay all data columns; multi-file: pick each file's primary product
            chosen_cols = [available_fields[-1]] if multi_file else available_fields

        for col in chosen_cols:
            if col not in df.columns:
                raise ValueError(
                    f"Field column '{col}' not found in '{filepath}'. "
                    f"Available columns: {list(df.columns)}"
                )

            default_label = f"{filepath.stem} ({col})" if multi_file else col
            series_list.append(
                ProfileSeries(
                    filepath=filepath,
                    column=col,
                    label=default_label,
                    easting=df[easting_col].to_numpy(dtype=float),
                    northing=df[northing_col].to_numpy(dtype=float),
                    values=df[col].to_numpy(dtype=float),
                )
            )

    # Disambiguate duplicate labels if any exist
    if labels is not None:
        if len(labels) != len(series_list):
            raise ValueError(
                f"Number of labels ({len(labels)}) must match number of "
                f"profile curves ({len(series_list)})."
            )
        for s, lbl in zip(series_list, labels):
            s.label = lbl
    else:
        seen: dict[str, int] = {}
        for s in series_list:
            count = seen.get(s.label, 0) + 1
            seen[s.label] = count
            if count > 1:
                s.label = f"{s.label} [{count}]"

    return series_list


def resolve_output_dir(
    first_file_path: Path,
    output_dir: str | Path | None = None,
) -> Path:
    """
    Determines where to save profile outputs:
    1. Explicit output_dir if provided.
    2. data/<dataset>/profiles/ if the input CSV resides inside DATA_FOLDER.
    3. <input_file_parent>/profiles/ for files outside DATA_FOLDER.
    """
    if output_dir is not None:
        resolved = Path(output_dir)
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    file_resolved = first_file_path.resolve()
    data_resolved = DATA_FOLDER.resolve()
    try:
        rel = file_resolved.relative_to(data_resolved)
        if len(rel.parts) >= 2:
            dataset_name = rel.parts[0]
            target = data_resolved / dataset_name / "profiles"
            target.mkdir(parents=True, exist_ok=True)
            return target
    except ValueError:
        pass

    target = file_resolved.parent / "profiles"
    target.mkdir(parents=True, exist_ok=True)
    return target


# =========================================================
# GRID DETECTION, INTERPOLATION & EXTRACTION
# =========================================================

def _try_reshape_regular_grid(
    easting: np.ndarray,
    northing: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Checks whether (easting, northing, values) forms a complete rectilinear grid.
    Returns (ux, uy, Z_2d) with Z_2d shaped (len(uy), len(ux)) if regular, else None.
    """
    ux = np.unique(easting)
    uy = np.unique(northing)
    if ux.size < 2 or uy.size < 2 or ux.size * uy.size != values.size:
        return None

    # Sort by (northing, easting) to guarantee row-major (ny, nx) order
    order = np.lexsort((easting, northing))
    x_sorted = easting[order].reshape(uy.size, ux.size)
    y_sorted = northing[order].reshape(uy.size, ux.size)
    z_sorted = values[order].reshape(uy.size, ux.size)

    if not (
        np.allclose(x_sorted, ux[None, :], rtol=0.0, atol=1e-9)
        and np.allclose(y_sorted, uy[:, None], rtol=0.0, atol=1e-9)
    ):
        return None

    return ux, uy, z_sorted


def compute_transect_geometry(
    point_a: tuple[float, float],
    point_b: tuple[float, float],
) -> tuple[float, float]:
    """
    Returns (length_m, azimuth_deg) for segment A -> B in ENU coordinates,
    where azimuth is measured clockwise from North (0 deg = N, 90 deg = E).
    """
    dx = float(point_b[0]) - float(point_a[0])
    dy = float(point_b[1]) - float(point_a[1])
    length = float(np.hypot(dx, dy))
    if length == 0.0:
        raise ValueError("Point A and Point B must be distinct coordinates.")
    azimuth = float(np.degrees(np.arctan2(dx, dy)) % 360.0)
    return length, azimuth


def extract_profile(
    easting: np.ndarray,
    northing: np.ndarray,
    values: np.ndarray,
    point_a: tuple[float, float],
    point_b: tuple[float, float],
    n_points: int = 200,
    method: Literal["linear", "cubic", "nearest"] = "linear",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Samples a 2D field along the straight-line transect from point_a to point_b.

    Uses RegularGridInterpolator on rectilinear grids and scipy.interpolate.griddata
    on scattered surveys.

    Returns
    -------
    distances, prof_x, prof_y, prof_values : tuple[np.ndarray, ...]
    """
    compute_transect_geometry(point_a, point_b)
    (prof_x, prof_y), distances = vd.profile_coordinates(
        point_a, point_b, size=int(n_points)
    )

    regular = _try_reshape_regular_grid(easting, northing, values)
    if regular is not None:
        ux, uy, z_grid = regular
        interp = RegularGridInterpolator(
            (uy, ux),
            z_grid,
            method=method,
            bounds_error=False,
            fill_value=np.nan,
        )
        query_pts = np.column_stack((prof_y, prof_x))
        prof_values = interp(query_pts)
    else:
        valid = np.isfinite(easting) & np.isfinite(northing) & np.isfinite(values)
        prof_values = griddata(
            points=np.column_stack((easting[valid], northing[valid])),
            values=values[valid],
            xi=np.column_stack((prof_x, prof_y)),
            method=method,
            fill_value=np.nan,
        )

    return (
        np.asarray(distances, dtype=float),
        np.asarray(prof_x, dtype=float),
        np.asarray(prof_y, dtype=float),
        np.asarray(prof_values, dtype=float),
    )


# =========================================================
# 2D MAP RENDERING & INTERACTIVE POINT PICKER
# =========================================================

NON_INTERACTIVE_BACKENDS = {
    "agg",
    "cairo",
    "pdf",
    "pgf",
    "ps",
    "svg",
    "template",
}

INTERACTIVE_BACKEND_CANDIDATES = (
    "QtAgg",
    "TkAgg",
    "GTK4Agg",
    "GTK3Agg",
    "WXAgg",
    "MacOSX",
    "WebAgg",
)


def _ensure_interactive_backend() -> str:
    """
    Ensures Matplotlib is using an interactive GUI backend before opening a
    picker window. Attempts to switch from non-interactive backends (e.g. 'agg')
    to an installed interactive backend, raising a clear error if none exist.
    """
    current = matplotlib.get_backend()
    if current.lower() not in NON_INTERACTIVE_BACKENDS:
        return current

    for candidate in INTERACTIVE_BACKEND_CANDIDATES:
        try:
            plt.switch_backend(candidate)
            active = matplotlib.get_backend()
            if active.lower() not in NON_INTERACTIVE_BACKENDS:
                print(f"Switched Matplotlib backend from '{current}' to '{active}'.")
                return active
        except Exception:
            continue

    raise RuntimeError(
        f"Cannot open interactive picker: Matplotlib is using non-interactive "
        f"backend '{current}' and no GUI toolkit is available in this Python environment.\n"
        "To enable interactive plot windows, install one of:\n"
        "  - PyQt6 (recommended, native window, no sudo): pip install PyQt6\n"
        "  - Tkinter (system package on Ubuntu/Debian):   sudo apt install python3-tk\n"
        "  - WebAgg (browser-based interactive plots):    pip install tornado\n"
        "Or run non-interactively by passing explicit coordinates:\n"
        "  --point-a X1 Y1 --point-b X2 Y2 --no-show"
    )


def _plot_2d_field(
    ax: Axes,
    easting: np.ndarray,
    northing: np.ndarray,
    values: np.ndarray,
    cmap: str = "jet",
    levels: int = 21,
):
    """Renders a 2D map onto ax, supporting both regular grids and scattered data."""
    regular = _try_reshape_regular_grid(easting, northing, values)
    if regular is not None:
        ux, uy, z_grid = regular
        X, Y = np.meshgrid(ux, uy)
        artist = ax.contourf(X, Y, z_grid, levels=levels, cmap=cmap)
    else:
        valid = np.isfinite(easting) & np.isfinite(northing) & np.isfinite(values)
        artist = ax.tricontourf(
            easting[valid], northing[valid], values[valid], levels=levels, cmap=cmap
        )
        ax.scatter(
            easting[valid],
            northing[valid],
            c="k",
            s=4,
            alpha=0.25,
            linewidths=0,
            zorder=2,
        )

    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_aspect("equal")
    return artist


def pick_profile_points_interactive(
    easting: np.ndarray,
    northing: np.ndarray,
    values: np.ndarray,
    field_label: str,
    unit: str = "nT",
    cmap: str = "jet",
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Opens an interactive Matplotlib map window to select Point A and Point B.

    Controls:
    - Left-click: pick Point A, then Point B (draws transect immediately).
    - Right-click: reset selection to re-pick A and B.
    - Enter / Space or close window after both points are picked: confirm.
    """
    _ensure_interactive_backend()

    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    mappable = _plot_2d_field(ax, easting, northing, values, cmap=cmap)
    fig.colorbar(mappable, ax=ax, label=unit)

    base_title = f"Select Profile A -> B ({field_label})"
    ax.set_title(f"{base_title}\nLeft-click Point A (zoom/pan toolbar supported)")

    picked: list[tuple[float, float]] = []
    artists: list[Any] = []

    def _clear_markers() -> None:
        for art in artists:
            art.remove()
        artists.clear()

    def _redraw_markers() -> None:
        _clear_markers()
        if len(picked) >= 1:
            ax_pt = ax.plot(
                picked[0][0],
                picked[0][1],
                marker="o",
                markersize=8,
                color="white",
                markeredgecolor="black",
                markeredgewidth=1.5,
                zorder=5,
            )[0]
            txt_a = ax.annotate(
                "A",
                xy=picked[0],
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=11,
                fontweight="bold",
                color="black",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", alpha=0.85),
                zorder=6,
            )
            artists.extend([ax_pt, txt_a])

        if len(picked) == 2:
            xs = [picked[0][0], picked[1][0]]
            ys = [picked[0][1], picked[1][1]]
            halo = ax.plot(xs, ys, color="white", linewidth=4.0, zorder=4)[0]
            line = ax.plot(xs, ys, color="black", linewidth=2.0, linestyle="--", zorder=5)[0]
            bx_pt = ax.plot(
                picked[1][0],
                picked[1][1],
                marker="o",
                markersize=8,
                color="white",
                markeredgecolor="black",
                markeredgewidth=1.5,
                zorder=5,
            )[0]
            txt_b = ax.annotate(
                "B",
                xy=picked[1],
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=11,
                fontweight="bold",
                color="black",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", alpha=0.85),
                zorder=6,
            )
            artists.extend([halo, line, bx_pt, txt_b])
            ax.set_title(
                f"{base_title}\n"
                f"A=({picked[0][0]:.1f}, {picked[0][1]:.1f}) -> "
                f"B=({picked[1][0]:.1f}, {picked[1][1]:.1f}) | "
                "Enter/Close to confirm, Right-click to reset"
            )
        elif len(picked) == 1:
            ax.set_title(
                f"{base_title}\n"
                f"A=({picked[0][0]:.1f}, {picked[0][1]:.1f}) | "
                "Left-click Point B (Right-click to reset)"
            )
        else:
            ax.set_title(f"{base_title}\nLeft-click Point A (zoom/pan toolbar supported)")

        fig.canvas.draw_idle()

    def _on_click(event: Any) -> None:
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        # Ignore clicks when Matplotlib zoom/pan mode is active
        toolbar = getattr(fig.canvas, "toolbar", None)
        if toolbar is not None and getattr(toolbar, "mode", ""):
            return

        if event.button == 3:  # Right-click resets
            picked.clear()
            _redraw_markers()
            return

        if event.button == 1:  # Left-click picks A then B
            pt = (float(event.xdata), float(event.ydata))
            if len(picked) < 2:
                picked.append(pt)
            else:
                picked[:] = [pt]
            _redraw_markers()

    def _on_key(event: Any) -> None:
        if event.key in ("enter", " ") and len(picked) == 2:
            plt.close(fig)
        elif event.key in ("escape", "backspace"):
            picked.clear()
            _redraw_markers()

    fig.canvas.mpl_connect("button_press_event", _on_click)
    fig.canvas.mpl_connect("key_press_event", _on_key)

    print("\nInteractive profile picker open:")
    print("  - Left-click Point A, then Point B on the map.")
    print("  - Right-click (or Backspace/Esc) to reset and re-pick.")
    print("  - Press Enter/Space or close the window to confirm.\n")
    plt.show()

    if len(picked) != 2:
        raise RuntimeError(
            "Profile selection cancelled before both Point A and Point B were chosen."
        )

    point_a, point_b = picked[0], picked[1]
    print(f"Selected Point A: ({point_a[0]:.2f}, {point_a[1]:.2f})")
    print(f"Selected Point B: ({point_b[0]:.2f}, {point_b[1]:.2f})")
    print(
        "Reproducible CLI coordinates: "
        f"--point-a {point_a[0]:.2f} {point_a[1]:.2f} "
        f"--point-b {point_b[0]:.2f} {point_b[1]:.2f}"
    )
    return point_a, point_b


# =========================================================
# NAMING & MAIN PLOTTING PIPELINE
# =========================================================

def _fmt_coord_token(value: float) -> str:
    """Formats a coordinate compactly for default output filenames."""
    if np.isclose(value, round(value), atol=1e-3):
        return str(int(round(value)))
    return f"{value:.1f}".replace(".", "p")


def _build_default_profile_name(
    series_list: Sequence[ProfileSeries],
    point_a: tuple[float, float],
    point_b: tuple[float, float],
) -> str:
    unique_stems = list(dict.fromkeys(s.filepath.stem for s in series_list))
    base = unique_stems[0] if len(unique_stems) == 1 else f"{unique_stems[0]}_overlay"
    base_clean = re.sub(r"[^A-Za-z0-9_-]+", "_", base).strip("_")
    a_tok = f"{_fmt_coord_token(point_a[0])}_{_fmt_coord_token(point_a[1])}"
    b_tok = f"{_fmt_coord_token(point_b[0])}_{_fmt_coord_token(point_b[1])}"
    return f"profile_{base_clean}_A{a_tok}_B{b_tok}"


def plot_profile_from_file(
    file_paths: str | Path | Sequence[str | Path],
    point_a: tuple[float, float] | None = None,
    point_b: tuple[float, float] | None = None,
    fields: Sequence[str] | None = None,
    labels: Sequence[str] | None = None,
    easting_col: str = "X",
    northing_col: str = "Y",
    map_field: str | None = None,
    n_points: int = 200,
    method: Literal["linear", "cubic", "nearest"] = "linear",
    unit: str = "nT",
    cmap: str = "jet",
    title: str | None = None,
    profile_name: str | None = None,
    output_dir: str | Path | None = None,
    save: bool = True,
    show: bool = True,
) -> dict[str, Any]:
    """
    Loads one or more geophysical CSV files, optionally opens an interactive
    picker to select Point A and Point B, extracts the A-B profile for every
    requested field column, plots a 2-panel (Map + Profile) figure, and saves
    both the PNG figure and sampled profile CSV.

    Returns
    -------
    dict with keys: 'point_a', 'point_b', 'length_m', 'azimuth_deg',
    'profile_df', 'figure_path', 'csv_path'.
    """
    series_list = resolve_series(
        file_paths=file_paths,
        fields=fields,
        labels=labels,
        easting_col=easting_col,
        northing_col=northing_col,
    )

    # Select which series backs the 2D reference map
    if map_field is not None:
        matches = [s for s in series_list if s.column == map_field or s.label == map_field]
        if matches:
            map_series = matches[0]
        else:
            # Allow plotting any column from the first CSV as map background
            first_df = load_survey_csv(
                series_list[0].filepath, easting_col=easting_col, northing_col=northing_col
            )
            if map_field not in first_df.columns:
                raise ValueError(
                    f"map_field '{map_field}' not found in selected series or "
                    f"in '{series_list[0].filepath}'."
                )
            map_series = ProfileSeries(
                filepath=series_list[0].filepath,
                column=map_field,
                label=map_field,
                easting=first_df[easting_col].to_numpy(dtype=float),
                northing=first_df[northing_col].to_numpy(dtype=float),
                values=first_df[map_field].to_numpy(dtype=float),
            )
    else:
        map_series = series_list[0]

    # Pick points interactively if either endpoint is omitted
    if point_a is None or point_b is None:
        if (point_a is None) != (point_b is None):
            raise ValueError("Provide both point_a and point_b, or omit both for interactive picking.")
        point_a, point_b = pick_profile_points_interactive(
            easting=map_series.easting,
            northing=map_series.northing,
            values=map_series.values,
            field_label=map_series.label,
            unit=unit,
            cmap=cmap,
        )

    length_m, azimuth_deg = compute_transect_geometry(point_a, point_b)

    # Extract profile for every series along the identical A-B coordinates
    profile_data: dict[str, np.ndarray] = {}
    distances: np.ndarray | None = None
    prof_x: np.ndarray | None = None
    prof_y: np.ndarray | None = None

    for s in series_list:
        dist, px, py, pvals = extract_profile(
            easting=s.easting,
            northing=s.northing,
            values=s.values,
            point_a=point_a,
            point_b=point_b,
            n_points=n_points,
            method=method,
        )
        if distances is None:
            distances, prof_x, prof_y = dist, px, py
        profile_data[s.label] = pvals

    assert distances is not None and prof_x is not None and prof_y is not None

    profile_df = pd.DataFrame(
        {
            "distance_m": distances,
            easting_col: prof_x,
            northing_col: prof_y,
            **profile_data,
        }
    )

    # Build 2-panel figure: 2D map with A-B transect | 1D overlaid profile
    fig, (ax_map, ax_prof) = plt.subplots(
        1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.0, 1.3]}, constrained_layout=True
    )

    # Left panel: 2D map + A-B line
    mappable = _plot_2d_field(
        ax_map, map_series.easting, map_series.northing, map_series.values, cmap=cmap
    )
    fig.colorbar(mappable, ax=ax_map, label=unit)

    xs = [point_a[0], point_b[0]]
    ys = [point_a[1], point_b[1]]
    ax_map.plot(xs, ys, color="white", linewidth=4.0, zorder=4)
    ax_map.plot(xs, ys, color="black", linewidth=2.0, linestyle="--", zorder=5)
    ax_map.scatter(
        xs, ys, s=55, facecolor="white", edgecolor="black", linewidth=1.5, zorder=6
    )
    for tag, pt in (("A", point_a), ("B", point_b)):
        ax_map.annotate(
            tag,
            xy=pt,
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=11,
            fontweight="bold",
            color="black",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", alpha=0.85),
            zorder=7,
        )
    ax_map.set_title(
        f"Map: {map_series.label}\n"
        f"A({point_a[0]:.1f}, {point_a[1]:.1f}) -> B({point_b[0]:.1f}, {point_b[1]:.1f})"
    )

    # Right panel: 1D profile curves
    linestyles = ["-", "--", "-.", ":"]
    for idx, (label, vals) in enumerate(profile_data.items()):
        ls = linestyles[idx % len(linestyles)] if len(profile_data) > 1 else "-"
        ax_prof.plot(
            distances,
            vals,
            linewidth=2.0,
            linestyle=ls,
            label=label,
        )

    ax_prof.axhline(0.0, color="gray", linewidth=0.8, linestyle=":", alpha=0.7)
    ax_prof.set_xlim(float(distances[0]), float(distances[-1]))
    ax_prof.set_xlabel("Distance along A–B (m)")
    ax_prof.set_ylabel(f"Field ({unit})")
    ax_prof.set_title(
        f"Profile A–B (Length: {length_m:.1f} m, Azimuth: {azimuth_deg:.1f}°)"
    )
    ax_prof.grid(True, linestyle="--", alpha=0.4)
    ax_prof.legend(loc="best", frameon=True)

    # Annotate A and B ends on the profile axis
    ax_prof.text(
        0.01,
        0.02,
        "A",
        transform=ax_prof.transAxes,
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.85),
    )
    ax_prof.text(
        0.99,
        0.02,
        "B",
        transform=ax_prof.transAxes,
        fontsize=11,
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.85),
    )

    suptitle = title or f"Profile Analysis: {series_list[0].filepath.name}"
    fig.suptitle(suptitle, fontsize=14, fontweight="bold")

    figure_path: Path | None = None
    csv_path: Path | None = None
    if save:
        out_dir = resolve_output_dir(series_list[0].filepath, output_dir=output_dir)
        stem = profile_name or _build_default_profile_name(series_list, point_a, point_b)
        figure_path = out_dir / f"{stem}.png"
        csv_path = out_dir / f"{stem}.csv"

        fig.savefig(figure_path, dpi=300, bbox_inches="tight")
        profile_df.to_csv(csv_path, index=False)
        print(f"Profile figure saved to: {figure_path}")
        print(f"Profile data saved to:   {csv_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "point_a": point_a,
        "point_b": point_b,
        "length_m": length_m,
        "azimuth_deg": azimuth_deg,
        "profile_df": profile_df,
        "figure_path": figure_path,
        "csv_path": csv_path,
    }


# =========================================================
# CLI ENTRYPOINT
# =========================================================

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract and plot A-B geophysical profiles (interactive or explicit coordinates)."
    )
    parser.add_argument(
        "files",
        nargs="+",
        help=(
            "One or more input CSV file paths. Optionally append ':col1,col2' "
            "to select specific columns per file."
        ),
    )
    parser.add_argument(
        "--fields",
        nargs="+",
        default=None,
        help="Field column(s) to overlay (e.g., --fields obs_rtp regional residual).",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Custom legend label(s) matching the selected curves.",
    )
    parser.add_argument(
        "--map-field",
        type=str,
        default=None,
        help="Field column/label to display on the 2D reference map (defaults to first curve).",
    )
    parser.add_argument(
        "--point-a",
        nargs=2,
        type=float,
        metavar=("X1", "Y1"),
        default=None,
        help="Start point A (Easting Northing). Omit both --point-a and --point-b for interactive clicking.",
    )
    parser.add_argument(
        "--point-b",
        nargs=2,
        type=float,
        metavar=("X2", "Y2"),
        default=None,
        help="End point B (Easting Northing).",
    )
    parser.add_argument(
        "--x-col",
        type=str,
        default="X",
        help="Easting column name (default: X).",
    )
    parser.add_argument(
        "--y-col",
        type=str,
        default="Y",
        help="Northing column name (default: Y).",
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=200,
        help="Number of sample points along A-B (default: 200).",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["linear", "cubic", "nearest"],
        default="linear",
        help="Interpolation method along A-B (default: linear).",
    )
    parser.add_argument(
        "--unit",
        type=str,
        default="nT",
        help="Field unit label for colorbar and y-axis (default: nT).",
    )
    parser.add_argument(
        "--cmap",
        type=str,
        default="jet",
        help="Colormap for the 2D map (default: jet).",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Custom overall figure title.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Base filename for saved .png and .csv outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Custom output directory (defaults to data/<dataset>/profiles/).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save PNG/CSV outputs to disk.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save/extract without opening the final plot window (requires --point-a and --point-b).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    point_a = tuple(args.point_a) if args.point_a is not None else None
    point_b = tuple(args.point_b) if args.point_b is not None else None

    plot_profile_from_file(
        file_paths=args.files,
        point_a=point_a,
        point_b=point_b,
        fields=args.fields,
        labels=args.labels,
        easting_col=args.x_col,
        northing_col=args.y_col,
        map_field=args.map_field,
        n_points=args.n_points,
        method=args.method,
        unit=args.unit,
        cmap=args.cmap,
        title=args.title,
        profile_name=args.name,
        output_dir=args.output_dir,
        save=not args.no_save,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
