"""Shared interpretation engine for Gmag Filtros (catalog, field algebra, profiles, 2D rendering)."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import verde as vd
from matplotlib.axes import Axes
from matplotlib.contour import ContourSet
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator, griddata

CURRENT_FILE_PATH = Path(__file__).resolve()
CODE_ROOT = CURRENT_FILE_PATH.parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

PROJECT_HOME = CODE_ROOT.parent
DEFAULT_DATA_DIR = PROJECT_HOME / "data"

import modules.constants as ct
import modules.kernel as kn

InterpolationMethod = Literal["linear", "cubic", "nearest"]
CombineOperation = Literal[
    "mask_by_threshold",
    "difference",
    "sum",
    "ratio",
    "product",
    "normalize",
]
NormalizeMode = Literal["none", "minmax", "zscore"]
ProductCategory = Literal[
    "input",
    "equivalent_layer",
    "transformation",
    "separation",
    "interpretation",
    "tilt_depth",
    "other",
]


@dataclass
class FieldLayer:
    """Single 2D geophysical field ready for algebra, profiling, or plotting."""

    easting: NDArray[np.float64]
    northing: NDArray[np.float64]
    values: NDArray[np.float64]
    label: str
    unit: str
    column: str
    source_path: Path | None = None
    upwards: NDArray[np.float64] | None = None


@dataclass
class CatalogEntry:
    """Metadata describing a discovered CSV product inside a dataset directory."""

    dataset: str
    category: ProductCategory
    path: Path
    relative_path: str
    columns: list[str]
    n_points: int


# =========================================================
# PATH RESOLUTION & UNIT INFERENCE
# =========================================================


def resolve_product_path(
    path_spec: str | Path,
    dataset_dir: Path | None = None,
    data_dir: Path | None = None,
) -> Path:
    """Resolves a CSV or JSON path against direct path, dataset_dir, data_dir, or project root."""
    raw = Path(path_spec)
    if raw.exists():
        return raw.resolve()

    search_roots: list[Path] = []
    if dataset_dir is not None:
        search_roots.append(dataset_dir)
    if data_dir is not None:
        search_roots.append(data_dir)
    search_roots.extend([PROJECT_HOME, DEFAULT_DATA_DIR])

    for root in search_roots:
        candidate = root / raw
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        f"File not found: '{path_spec}' "
        f"(checked direct path and {[str(r) for r in search_roots]})."
    )


def infer_data_type_from_path(filepath: Path | None) -> Literal["magnetic", "gravity"]:
    """Infers whether a dataset product is magnetic or gravity from its filename."""
    if filepath is None:
        return "magnetic"
    name = filepath.name.lower()
    if "grav" in name or "_gz" in name:
        return "gravity"
    return "magnetic"


def infer_field_unit(column: str, data_type: str = "magnetic") -> str:
    """Infers the physical display unit for a field column name."""
    dtype_key = "gravity" if data_type.lower() in ("grav", "gravity") else "magnetic"
    unit_map = ct.FIELD_UNIT_BY_SUFFIX[dtype_key]

    if column in unit_map:
        return unit_map[column]

    col_lower = column.lower()
    for suffix, unit in unit_map.items():
        if suffix == "_default":
            continue
        if col_lower.endswith(suffix.lower()):
            return unit
    return unit_map["_default"]


# =========================================================
# DATASET CATALOG DISCOVERY & DATA LOADING
# =========================================================


def _detect_numeric_field_columns(
    df: pd.DataFrame,
    easting_col: str = "X",
    northing_col: str = "Y",
) -> list[str]:
    """Returns numeric non-coordinate columns available in a survey DataFrame."""
    excluded = set(ct.COORDINATE_COLUMNS) | {easting_col, northing_col}
    numeric_cols = [str(c) for c in df.select_dtypes(include="number").columns.tolist()]
    return [col for col in numeric_cols if col not in excluded]


def _classify_product_category(csv_path: Path, dataset_dir: Path, columns: Sequence[str]) -> ProductCategory:
    """Classifies a discovered CSV into its geophysical pipeline category."""
    name_lower = csv_path.name.lower()
    if name_lower.endswith("tilt_depth_estimates.csv") or "depth_to_top_m" in columns:
        return "tilt_depth"
    if "equivalent_sources_parameters" in name_lower:
        return "equivalent_layer"

    rel_parts = [p.lower() for p in csv_path.relative_to(dataset_dir).parts]
    if "input" in rel_parts:
        return "input"
    if "transformations" in rel_parts:
        return "transformation"
    if "separation" in rel_parts:
        return "separation"
    if ct.INTERPRETATION_SUBDIR in rel_parts:
        return "interpretation"
    return "other"


def discover_datasets(data_dir: Path | None = None) -> list[str]:
    """Lists sorted dataset folder names under the target data directory."""
    root = data_dir if data_dir is not None else DEFAULT_DATA_DIR
    if not root.is_dir():
        return []

    datasets: list[str] = []
    for item in sorted(root.iterdir()):
        if not item.is_dir() or item.name.startswith("."):
            continue
        has_content = (
            (item / "input").is_dir()
            or (item / "config").is_dir()
            or any(item.glob("*.csv"))
        )
        if has_content:
            datasets.append(item.name)
    return datasets


def discover_dataset_products(dataset_dir: Path) -> list[CatalogEntry]:
    """Scans a dataset directory and indexes spatial CSV products, equivalent layers, and Tilt-Depth files."""
    resolved_dir = dataset_dir.resolve()
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: '{resolved_dir}'.")

    skip_dirs = {ct.PROFILES_SUBDIR, ct.FIGURES_SUBDIR, "old", "__pycache__"}
    category_order: dict[ProductCategory, int] = {
        "input": 0,
        "separation": 1,
        "transformation": 2,
        "interpretation": 3,
        "tilt_depth": 4,
        "equivalent_layer": 5,
        "other": 6,
    }

    entries: list[CatalogEntry] = []
    for csv_path in sorted(resolved_dir.rglob("*.csv")):
        rel_path = csv_path.relative_to(resolved_dir)
        if any(part.lower() in skip_dirs for part in rel_path.parts[:-1]):
            continue
        if csv_path.name.lower().endswith("_l_curve_metrics.csv"):
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue

        col_names = [str(c) for c in df.columns.tolist()]
        has_xy = "X" in col_names and "Y" in col_names
        has_prism_bounds = all(c in col_names for c in ct.PRISM_BOUND_COLUMNS)
        if not (has_xy or has_prism_bounds):
            continue

        field_cols = _detect_numeric_field_columns(df)
        if not field_cols:
            continue

        category = _classify_product_category(csv_path, resolved_dir, col_names)
        entries.append(
            CatalogEntry(
                dataset=resolved_dir.name,
                category=category,
                path=csv_path,
                relative_path=rel_path.as_posix(),
                columns=field_cols,
                n_points=int(len(df)),
            )
        )

    entries.sort(key=lambda e: (category_order[e.category], e.relative_path))
    return entries


def load_survey_dataframe(
    filepath: str | Path,
    easting_col: str = "X",
    northing_col: str = "Y",
    dataset_dir: Path | None = None,
    data_dir: Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Loads a geophysical CSV and synthesizes center X/Y coordinates for prism-parameter files."""
    resolved = resolve_product_path(filepath, dataset_dir=dataset_dir, data_dir=data_dir)
    df = pd.read_csv(resolved)

    if easting_col not in df.columns or northing_col not in df.columns:
        if all(col in df.columns for col in ct.PRISM_BOUND_COLUMNS):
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

    return df, resolved


def load_field_layer(
    filepath: str | Path,
    column: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    easting_col: str = "X",
    northing_col: str = "Y",
    upwards_col: str = "Z",
    dataset_dir: Path | None = None,
    data_dir: Path | None = None,
) -> FieldLayer:
    """Loads a single numeric field column from a CSV into a FieldLayer."""
    df, resolved = load_survey_dataframe(
        filepath,
        easting_col=easting_col,
        northing_col=northing_col,
        dataset_dir=dataset_dir,
        data_dir=data_dir,
    )

    available = _detect_numeric_field_columns(df, easting_col=easting_col, northing_col=northing_col)
    if column is None:
        if not available:
            raise ValueError(
                f"No numeric field columns found in '{resolved}'. Columns: {list(df.columns)}"
            )
        chosen_col = available[-1]
    else:
        if column not in df.columns:
            raise ValueError(
                f"Column '{column}' not found in '{resolved}'. Available: {list(df.columns)}"
            )
        chosen_col = column

    data_type = infer_data_type_from_path(resolved)
    resolved_unit = unit if unit is not None else infer_field_unit(chosen_col, data_type=data_type)
    resolved_label = label if label is not None else chosen_col

    upwards: NDArray[np.float64] | None = None
    if upwards_col in df.columns:
        upwards = df[upwards_col].to_numpy(dtype=np.float64)

    return FieldLayer(
        easting=df[easting_col].to_numpy(dtype=np.float64),
        northing=df[northing_col].to_numpy(dtype=np.float64),
        values=df[chosen_col].to_numpy(dtype=np.float64),
        label=resolved_label,
        unit=resolved_unit,
        column=chosen_col,
        source_path=resolved,
        upwards=upwards,
    )


def load_tilt_depth_csv(
    filepath: str | Path,
    dataset_dir: Path | None = None,
    data_dir: Path | None = None,
) -> pd.DataFrame:
    """Loads and validates a Tilt-Depth estimate CSV containing X, Y, and depth_to_top_m."""
    resolved = resolve_product_path(filepath, dataset_dir=dataset_dir, data_dir=data_dir)
    df = pd.read_csv(resolved)
    missing = [col for col in ct.TILT_DEPTH_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Tilt-Depth CSV '{resolved}' is missing required column(s): {missing}."
        )

    valid = (
        np.isfinite(df["X"].to_numpy(dtype=np.float64))
        & np.isfinite(df["Y"].to_numpy(dtype=np.float64))
        & np.isfinite(df["depth_to_top_m"].to_numpy(dtype=np.float64))
    )
    return df.loc[valid].reset_index(drop=True)


# =========================================================
# GRID DETECTION, ALIGNMENT & FIELD COMBINATION
# =========================================================


def try_reshape_regular_grid(
    easting: NDArray[np.float64],
    northing: NDArray[np.float64],
    values: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None:
    """Reshapes 1D coordinates and values into (ux, uy, Z_2d) if they form a complete rectilinear grid."""
    ux = np.unique(easting)
    uy = np.unique(northing)
    if ux.size < 2 or uy.size < 2 or ux.size * uy.size != values.size:
        return None

    order = np.lexsort((easting, northing))
    x_sorted = easting[order].reshape(uy.size, ux.size)
    y_sorted = northing[order].reshape(uy.size, ux.size)
    z_sorted = values[order].reshape(uy.size, ux.size)

    if not (
        np.allclose(x_sorted, ux[None, :], rtol=0.0, atol=1e-9)
        and np.allclose(y_sorted, uy[:, None], rtol=0.0, atol=1e-9)
    ):
        return None

    return (
        np.asarray(ux, dtype=np.float64),
        np.asarray(uy, dtype=np.float64),
        np.asarray(z_sorted, dtype=np.float64),
    )


def align_field_to_target(
    source: FieldLayer,
    target_easting: NDArray[np.float64],
    target_northing: NDArray[np.float64],
    method: InterpolationMethod = "linear",
) -> NDArray[np.float64]:
    """Evaluates source field values at target (X, Y) coordinates, avoiding interpolation if already aligned."""
    if (
        source.easting.size == target_easting.size
        and np.allclose(source.easting, target_easting, rtol=0.0, atol=1e-6)
        and np.allclose(source.northing, target_northing, rtol=0.0, atol=1e-6)
    ):
        return source.values.copy()

    regular = try_reshape_regular_grid(source.easting, source.northing, source.values)
    if regular is not None:
        ux, uy, z_grid = regular
        interp = RegularGridInterpolator(
            (uy, ux),
            z_grid,
            method=method,
            bounds_error=False,
            fill_value=np.nan,
        )
        query = np.column_stack((target_northing, target_easting))
        return np.asarray(interp(query), dtype=np.float64)

    valid = np.isfinite(source.easting) & np.isfinite(source.northing) & np.isfinite(source.values)
    interpolated = griddata(
        points=np.column_stack((source.easting[valid], source.northing[valid])),
        values=source.values[valid],
        xi=np.column_stack((target_easting, target_northing)),
        method=method,
        fill_value=np.nan,
    )
    return np.asarray(interpolated, dtype=np.float64)


def normalize_array(
    values: NDArray[np.float64],
    mode: NormalizeMode = "none",
) -> NDArray[np.float64]:
    """Normalizes a numeric array using minmax [0, 1] or z-score scaling while preserving NaNs."""
    if mode == "none":
        return values.copy()

    finite = np.isfinite(values)
    if not np.any(finite):
        return values.copy()

    out = np.full_like(values, np.nan, dtype=np.float64)
    vals = values[finite]

    if mode == "minmax":
        vmin = float(np.min(vals))
        vmax = float(np.max(vals))
        span = vmax - vmin
        out[finite] = (vals - vmin) / span if span > 0.0 else 0.0
        return out

    if mode == "zscore":
        mean = float(np.mean(vals))
        std = float(np.std(vals))
        out[finite] = (vals - mean) / std if std > 0.0 else 0.0
        return out

    raise ValueError(f"Unsupported normalization mode: '{mode}'.")


def combine_fields(
    primary: FieldLayer,
    secondary: FieldLayer | None,
    operation: CombineOperation,
    params: dict[str, Any] | None = None,
    output_column: str | None = None,
    label: str | None = None,
    unit: str | None = None,
) -> FieldLayer:
    """Combines one or two FieldLayers into a derived FieldLayer using map algebra or threshold masking."""
    cfg = params if params is not None else {}

    if operation == "normalize":
        raw_mode = str(cfg.get("mode", "minmax")).lower()
        if raw_mode not in ("minmax", "zscore"):
            raise ValueError(f"Invalid normalize mode '{raw_mode}'. Expected 'minmax' or 'zscore'.")
        mode_lit: Literal["minmax", "zscore"] = "minmax" if raw_mode == "minmax" else "zscore"
        result_vals = normalize_array(primary.values, mode=mode_lit)
        default_col = f"{primary.column}_{mode_lit}"
        default_unit = "normalized"
    else:
        if secondary is None:
            raise ValueError(f"Operation '{operation}' requires a secondary FieldLayer.")

        aligned_sec = align_field_to_target(secondary, primary.easting, primary.northing)

        if operation == "mask_by_threshold":
            raw_pct = cfg.get("mask_threshold_pct", 10.0)
            threshold_pct = float(raw_pct) if raw_pct is not None else None
            result_vals, _ = kn.apply_tilt_low_gradient_mask(
                primary.values,
                aligned_sec,
                mask_threshold_pct=threshold_pct,
            )
            default_col = f"{primary.column}_masked"
            default_unit = primary.unit
        elif operation == "difference":
            result_vals = primary.values - aligned_sec
            default_col = f"{primary.column}_minus_{secondary.column}"
            default_unit = primary.unit
        elif operation == "sum":
            result_vals = primary.values + aligned_sec
            default_col = f"{primary.column}_plus_{secondary.column}"
            default_unit = primary.unit
        elif operation == "product":
            result_vals = primary.values * aligned_sec
            default_col = f"{primary.column}_times_{secondary.column}"
            default_unit = f"({primary.unit})·({secondary.unit})"
        elif operation == "ratio":
            eps = float(cfg.get("eps", 1e-12))
            safe_denom = np.where(np.abs(aligned_sec) > eps, aligned_sec, np.nan)
            result_vals = primary.values / safe_denom
            default_col = f"{primary.column}_over_{secondary.column}"
            default_unit = (
                "ratio"
                if primary.unit == secondary.unit
                else f"({primary.unit})/({secondary.unit})"
            )
        else:
            raise ValueError(f"Unsupported combine operation: '{operation}'.")

    out_col = output_column if output_column else default_col
    out_unit = unit if unit is not None else default_unit
    out_label = label if label is not None else out_col

    return FieldLayer(
        easting=primary.easting.copy(),
        northing=primary.northing.copy(),
        values=np.asarray(result_vals, dtype=np.float64),
        label=out_label,
        unit=out_unit,
        column=out_col,
        source_path=None,
        upwards=primary.upwards.copy() if primary.upwards is not None else None,
    )


def save_derived_field(
    layer: FieldLayer,
    recipe: dict[str, Any],
    output_dir: Path,
    name: str,
) -> tuple[Path, Path]:
    """Saves a derived FieldLayer CSV and its reproducible JSON provenance recipe."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{name}.csv"
    recipe_path = output_dir / f"{name}_recipe.json"

    data: dict[str, NDArray[np.float64]] = {
        "X": layer.easting,
        "Y": layer.northing,
    }
    if layer.upwards is not None:
        data["Z"] = layer.upwards
    data[layer.column] = layer.values

    pd.DataFrame(data).to_csv(csv_path, index=False)
    with recipe_path.open("w", encoding="utf-8") as fh:
        json.dump(recipe, fh, indent=4)

    layer.source_path = csv_path.resolve()
    return csv_path, recipe_path


def _parse_combine_operation(op_raw: str) -> CombineOperation:
    """Validates and narrows a string to a supported CombineOperation literal."""
    if op_raw == "mask_by_threshold":
        return "mask_by_threshold"
    if op_raw == "difference":
        return "difference"
    if op_raw == "sum":
        return "sum"
    if op_raw == "ratio":
        return "ratio"
    if op_raw == "product":
        return "product"
    if op_raw == "normalize":
        return "normalize"
    raise ValueError(
        f"Invalid operation '{op_raw}'. Expected one of {ct.DERIVED_OPERATIONS}."
    )


def run_derived_map_recipe(
    recipe_or_path: dict[str, Any] | str | Path,
    dataset_dir: Path | None = None,
    data_dir: Path | None = None,
    save: bool = True,
    output_dir: Path | None = None,
) -> tuple[FieldLayer, Path | None, Path | None]:
    """Executes a JSON derived-map recipe and optionally saves the resulting CSV and recipe."""
    if isinstance(recipe_or_path, (str, Path)):
        recipe_file = resolve_product_path(
            recipe_or_path, dataset_dir=dataset_dir, data_dir=data_dir
        )
        with recipe_file.open("r", encoding="utf-8") as fh:
            recipe: dict[str, Any] = json.load(fh)
    else:
        recipe = dict(recipe_or_path)

    operation = _parse_combine_operation(str(recipe["operation"]))

    prim_cfg = recipe["primary"]
    primary = load_field_layer(
        prim_cfg["file"],
        column=prim_cfg.get("column"),
        unit=prim_cfg.get("unit"),
        dataset_dir=dataset_dir,
        data_dir=data_dir,
    )

    secondary: FieldLayer | None = None
    sec_cfg = recipe.get("secondary")
    if isinstance(sec_cfg, dict) and sec_cfg.get("file"):
        secondary = load_field_layer(
            sec_cfg["file"],
            column=sec_cfg.get("column"),
            unit=sec_cfg.get("unit"),
            dataset_dir=dataset_dir,
            data_dir=data_dir,
        )

    derived = combine_fields(
        primary=primary,
        secondary=secondary,
        operation=operation,
        params=recipe.get("parameters"),
        output_column=recipe.get("output_column"),
        label=recipe.get("label"),
        unit=recipe.get("unit"),
    )

    if not save:
        return derived, None, None

    target_dir = (
        output_dir
        if output_dir is not None
        else (
            dataset_dir / ct.INTERPRETATION_SUBDIR
            if dataset_dir is not None
            else Path.cwd() / ct.INTERPRETATION_SUBDIR
        )
    )
    name = str(recipe.get("name") or derived.column)
    csv_path, recipe_path = save_derived_field(derived, recipe, target_dir, name)
    return derived, csv_path, recipe_path


# =========================================================
# PROFILE EXTRACTION
# =========================================================


def compute_transect_geometry(
    point_a: tuple[float, float],
    point_b: tuple[float, float],
) -> tuple[float, float]:
    """Computes transect length (m) and azimuth (degrees clockwise from North) for A -> B."""
    dx = float(point_b[0]) - float(point_a[0])
    dy = float(point_b[1]) - float(point_a[1])
    length = float(np.hypot(dx, dy))
    if length == 0.0:
        raise ValueError("Point A and Point B must be distinct coordinates.")
    azimuth = float(np.degrees(np.arctan2(dx, dy)) % 360.0)
    return length, azimuth


def extract_field_profile(
    layer: FieldLayer,
    point_a: tuple[float, float],
    point_b: tuple[float, float],
    n_points: int = 200,
    method: InterpolationMethod = "linear",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Samples a FieldLayer along the straight-line transect from point_a to point_b."""
    compute_transect_geometry(point_a, point_b)
    coords, distances = vd.profile_coordinates(point_a, point_b, size=int(n_points))
    prof_x = np.asarray(coords[0], dtype=np.float64)
    prof_y = np.asarray(coords[1], dtype=np.float64)
    dist_arr = np.asarray(distances, dtype=np.float64)

    regular = try_reshape_regular_grid(layer.easting, layer.northing, layer.values)
    if regular is not None:
        ux, uy, z_grid = regular
        interp = RegularGridInterpolator(
            (uy, ux),
            z_grid,
            method=method,
            bounds_error=False,
            fill_value=np.nan,
        )
        prof_vals = np.asarray(interp(np.column_stack((prof_y, prof_x))), dtype=np.float64)
    else:
        valid = np.isfinite(layer.easting) & np.isfinite(layer.northing) & np.isfinite(layer.values)
        prof_vals = np.asarray(
            griddata(
                points=np.column_stack((layer.easting[valid], layer.northing[valid])),
                values=layer.values[valid],
                xi=np.column_stack((prof_x, prof_y)),
                method=method,
                fill_value=np.nan,
            ),
            dtype=np.float64,
        )

    return dist_arr, prof_x, prof_y, prof_vals


def extract_multi_profile(
    layers: Sequence[FieldLayer],
    point_a: tuple[float, float],
    point_b: tuple[float, float],
    n_points: int = 200,
    method: InterpolationMethod = "linear",
    normalize: NormalizeMode = "none",
) -> tuple[pd.DataFrame, float, float]:
    """Samples one or more FieldLayers along the same A-B transect into a single DataFrame."""
    if not layers:
        raise ValueError("At least one FieldLayer is required for profile extraction.")

    length_m, azimuth_deg = compute_transect_geometry(point_a, point_b)
    columns_data: dict[str, NDArray[np.float64]] = {}
    distances: NDArray[np.float64] | None = None
    prof_x: NDArray[np.float64] | None = None
    prof_y: NDArray[np.float64] | None = None

    seen_labels: dict[str, int] = {}
    for layer in layers:
        dist, px, py, vals = extract_field_profile(
            layer=layer,
            point_a=point_a,
            point_b=point_b,
            n_points=n_points,
            method=method,
        )
        if distances is None:
            distances, prof_x, prof_y = dist, px, py

        count = seen_labels.get(layer.label, 0) + 1
        seen_labels[layer.label] = count
        col_key = layer.label if count == 1 else f"{layer.label} [{count}]"
        columns_data[col_key] = normalize_array(vals, mode=normalize)

    assert distances is not None and prof_x is not None and prof_y is not None
    df = pd.DataFrame(
        {
            "distance_m": distances,
            "X": prof_x,
            "Y": prof_y,
            **columns_data,
        }
    )
    return df, length_m, azimuth_deg


# =========================================================
# 2D MATPLOTLIB RENDERING HELPERS
# =========================================================


def _resolve_contour_levels(
    values: NDArray[np.float64],
    levels: int | Sequence[float] = 21,
    symmetric: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
) -> int | NDArray[np.float64]:
    """Computes contourf levels honoring explicit bounds or zero-centered symmetric scaling."""
    if not isinstance(levels, int):
        return np.asarray(levels, dtype=np.float64)

    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return levels

    if vmin is not None or vmax is not None:
        lo = float(vmin) if vmin is not None else float(np.min(finite))
        hi = float(vmax) if vmax is not None else float(np.max(finite))
        if hi > lo:
            return np.linspace(lo, hi, max(levels, 2), dtype=np.float64)
        return levels

    if symmetric:
        vabs = float(np.max(np.abs(finite)))
        if vabs > 0.0:
            return np.linspace(-vabs, vabs, max(levels, 3), dtype=np.float64)
    return levels


def plot_2d_field(
    ax: Axes,
    layer: FieldLayer,
    cmap: str = "jet",
    levels: int | Sequence[float] = 21,
    symmetric: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    alpha: float = 1.0,
    show_scatter_points: bool = True,
) -> ContourSet:
    """Renders a 2D FieldLayer onto a Matplotlib Axes for either regular grids or scattered surveys."""
    resolved_levels = _resolve_contour_levels(
        layer.values,
        levels=levels,
        symmetric=symmetric,
        vmin=vmin,
        vmax=vmax,
    )
    extend_mode: Literal["neither", "both"] = (
        "both" if (vmin is not None or vmax is not None or symmetric) else "neither"
    )

    regular = try_reshape_regular_grid(layer.easting, layer.northing, layer.values)
    if regular is not None:
        ux, uy, z_grid = regular
        grid_x, grid_y = np.meshgrid(ux, uy)
        artist: ContourSet = ax.contourf(
            grid_x,
            grid_y,
            z_grid,
            levels=resolved_levels,
            cmap=cmap,
            alpha=alpha,
            extend=extend_mode,
        )
    else:
        valid = np.isfinite(layer.easting) & np.isfinite(layer.northing) & np.isfinite(layer.values)
        artist = ax.tricontourf(
            layer.easting[valid],
            layer.northing[valid],
            layer.values[valid],
            levels=resolved_levels,
            cmap=cmap,
            alpha=alpha,
            extend=extend_mode,
        )
        if show_scatter_points:
            ax.scatter(
                layer.easting[valid],
                layer.northing[valid],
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


def plot_2d_contour_overlay(
    ax: Axes,
    layer: FieldLayer,
    levels: Sequence[float] = (0.0,),
    colors: str | Sequence[str] = "black",
    linewidths: float = 1.6,
    linestyles: str | Sequence[str] = "-",
) -> ContourSet | None:
    """Overlays contour lines from a FieldLayer onto an existing 2D Matplotlib Axes."""
    finite = layer.values[np.isfinite(layer.values)]
    if finite.size == 0:
        return None

    fmin = float(np.min(finite))
    fmax = float(np.max(finite))
    valid_levels = [float(lv) for lv in levels if fmin <= float(lv) <= fmax]
    if not valid_levels:
        return None

    regular = try_reshape_regular_grid(layer.easting, layer.northing, layer.values)
    if regular is not None:
        ux, uy, z_grid = regular
        grid_x, grid_y = np.meshgrid(ux, uy)
        return ax.contour(
            grid_x,
            grid_y,
            z_grid,
            levels=valid_levels,
            colors=colors,
            linewidths=linewidths,
            linestyles=linestyles,
            zorder=4,
        )

    valid = np.isfinite(layer.easting) & np.isfinite(layer.northing) & np.isfinite(layer.values)
    return ax.tricontour(
        layer.easting[valid],
        layer.northing[valid],
        layer.values[valid],
        levels=valid_levels,
        colors=colors,
        linewidths=linewidths,
        linestyles=linestyles,
        zorder=4,
    )
