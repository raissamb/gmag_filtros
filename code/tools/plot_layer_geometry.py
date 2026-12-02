"""
Visualizes the vertical geometry of a Gmag Filtros dataset in a single E-Z cross-section:
observation surface, equivalent layer depth intervals, upward/downward continuation
planes, and (when available) true synthetic source prisms.

Examples
--------
Visualize all configs in model5:
    python code/tools/plot_layer_geometry.py --dataset model5

Filter to a specific JSON pipeline recipe:
    python code/tools/plot_layer_geometry.py --dataset model5 \\
        --pipeline pipeline_separation_derivatives.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

# =========================================================
# PATH SETUP
# =========================================================

CURRENT_FILE_PATH = Path(__file__).resolve()
CODE_ROOT = CURRENT_FILE_PATH.parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

PROJECT_HOME = CODE_ROOT.parent
DATA_FOLDER = PROJECT_HOME / "data"


# =========================================================
# DATA STRUCTURES
# =========================================================

@dataclass
class SurveyGeometry:
    """Horizontal bounds and observation elevation statistics for a dataset."""

    x_min: float
    x_max: float
    z_min: float
    z_max: float
    z_mean: float
    spacing: float | None
    survey_type: str


@dataclass
class EquivalentLayerSpec:
    """Vertical depth bounds and metadata for one equivalent-layer JSON config."""

    name: str
    z_bottom: float
    z_top: float
    solver: str
    incs: float | None
    input_file: str | None
    upwards_col: str


@dataclass
class ContinuationSpec:
    """Continuation transformation metadata and resolved start/target elevations."""

    name: str
    trans_type: str
    eq_layer_name: str
    dz: float
    z_start: float
    z_target: float


@dataclass
class PrismSpec:
    """True synthetic prism bounds [West, East, South, North, Bottom, Top]."""

    label: str
    west: float
    east: float
    south: float
    north: float
    bottom: float
    top: float


# =========================================================
# CONFIG LOADING & HEIGHT RESOLUTION
# =========================================================

def _read_json(filepath: Path) -> dict[str, Any]:
    """Reads and parses a JSON file as a dictionary."""
    data = json.loads(filepath.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in '{filepath}'.")
    return data


def _extract_pipeline_config_names(dataset_dir: Path, pipeline_name: str) -> set[str]:
    """Collects all eq_config and trans_config filenames referenced in a pipeline JSON."""
    matches = list(dataset_dir.rglob(pipeline_name))
    if not matches:
        raise FileNotFoundError(f"Pipeline config '{pipeline_name}' not found under '{dataset_dir}'.")

    recipe = _read_json(matches[0])
    steps = recipe.get("steps")
    if not isinstance(steps, list):
        raise ValueError(f"Pipeline '{pipeline_name}' does not define a valid 'steps' list.")

    names: set[str] = set()
    for step in steps:
        if not isinstance(step, dict) or not step.get("execute", True):
            continue
        eq_cfg = step.get("eq_config")
        if isinstance(eq_cfg, str):
            names.add(Path(eq_cfg).name)
        trans_cfg = step.get("trans_config")
        if isinstance(trans_cfg, str):
            names.add(Path(trans_cfg).name)
        elif isinstance(trans_cfg, list):
            for item in trans_cfg:
                if isinstance(item, str):
                    names.add(Path(item).name)
    return names


def _resolve_input_csv(dataset_dir: Path, filename: str | None) -> Path | None:
    """Resolves a relative dataset CSV path if it exists on disk."""
    if not filename:
        return None
    direct = dataset_dir / filename
    if direct.exists():
        return direct
    in_input = dataset_dir / "input" / filename
    if in_input.exists():
        return in_input
    return None


def load_survey_geometry(
    dataset_dir: Path,
    layers: Sequence[EquivalentLayerSpec],
) -> SurveyGeometry:
    """Loads survey extent and observation elevation from survey_parameters.json or an input CSV."""
    survey_json = dataset_dir / "input" / "survey_parameters.json"
    if survey_json.exists():
        meta = _read_json(survey_json)
        region = meta.get("region", [0.0, 1000.0, 0.0, 1000.0])
        spacing_raw = meta.get("spacing")
        return SurveyGeometry(
            x_min=float(region[0]),
            x_max=float(region[1]),
            z_min=float(meta.get("z_min", 0.0)),
            z_max=float(meta.get("z_max", 0.0)),
            z_mean=float(meta.get("z_mean", 0.0)),
            spacing=float(spacing_raw) if spacing_raw is not None else None,
            survey_type=str(meta.get("survey_type", "grid")),
        )

    # Fallback: read bounds from the first available input CSV
    candidate_csvs: list[Path] = []
    for layer in layers:
        resolved = _resolve_input_csv(dataset_dir, layer.input_file)
        if resolved is not None:
            candidate_csvs.append(resolved)
    input_dir = dataset_dir / "input"
    if input_dir.is_dir():
        candidate_csvs.extend(sorted(input_dir.glob("*.csv")))

    for csv_path in candidate_csvs:
        df = pd.read_csv(csv_path)
        if {"X", "Z"}.issubset(df.columns):
            x_vals = df["X"].to_numpy(dtype=np.float64)
            z_vals = df["Z"].to_numpy(dtype=np.float64)
            ux = np.unique(x_vals)
            spacing = float(np.diff(ux)[0]) if ux.size > 1 else None
            return SurveyGeometry(
                x_min=float(np.min(x_vals)),
                x_max=float(np.max(x_vals)),
                z_min=float(np.min(z_vals)),
                z_max=float(np.max(z_vals)),
                z_mean=float(np.mean(z_vals)),
                spacing=spacing,
                survey_type="grid",
            )

    return SurveyGeometry(
        x_min=0.0,
        x_max=4000.0,
        z_min=0.0,
        z_max=0.0,
        z_mean=0.0,
        spacing=None,
        survey_type="unknown",
    )


def load_true_prisms(dataset_dir: Path) -> list[PrismSpec]:
    """Loads true synthetic prisms from input/true_source_config.json when present."""
    src_json = dataset_dir / "input" / "true_source_config.json"
    if not src_json.exists():
        return []
    data = _read_json(src_json)
    raw_prisms = data.get("prisms", [])
    prisms: list[PrismSpec] = []
    if isinstance(raw_prisms, list):
        for idx, p in enumerate(raw_prisms, start=1):
            if isinstance(p, list) and len(p) == 6:
                prisms.append(
                    PrismSpec(
                        label=f"P{idx}",
                        west=float(p[0]),
                        east=float(p[1]),
                        south=float(p[2]),
                        north=float(p[3]),
                        bottom=float(p[4]),
                        top=float(p[5]),
                    )
                )
    return prisms


def discover_dataset_configs(
    dataset_dir: Path,
    pipeline_name: str | None = None,
) -> tuple[SurveyGeometry, list[EquivalentLayerSpec], list[ContinuationSpec]]:
    """Scans data/<dataset>/config/*.json and resolves layers and chained continuation heights."""
    config_dir = dataset_dir / "config"
    if not config_dir.is_dir():
        raise FileNotFoundError(f"Config directory not found: '{config_dir}'.")

    allowed_files: set[str] | None = (
        _extract_pipeline_config_names(dataset_dir, pipeline_name)
        if pipeline_name is not None
        else None
    )

    layers_by_name: dict[str, EquivalentLayerSpec] = {}
    raw_continuations: list[tuple[str, str, str, float]] = []

    for json_path in sorted(config_dir.glob("*.json")):
        if allowed_files is not None and json_path.name not in allowed_files:
            continue
        cfg = _read_json(json_path)

        # Equivalent layer config detection
        inv = cfg.get("inversion_parameters")
        if isinstance(inv, dict) and "z_top" in inv and "z_bottom" in inv:
            proj = cfg.get("project_settings", {})
            cols = cfg.get("data_columns", {})
            input_file = None
            if isinstance(proj, dict):
                mag_file = proj.get("magnetic_file")
                grav_file = proj.get("gravity_file")
                if isinstance(mag_file, str) and mag_file:
                    input_file = mag_file
                elif isinstance(grav_file, str) and grav_file:
                    input_file = grav_file
            raw_incs = inv.get("incs")
            upwards_col = str(cols.get("upwards_col", "Z")) if isinstance(cols, dict) else "Z"
            layers_by_name[json_path.stem] = EquivalentLayerSpec(
                name=json_path.stem,
                z_bottom=float(inv["z_bottom"]),
                z_top=float(inv["z_top"]),
                solver=str(inv.get("solver", "cholesky")),
                incs=float(raw_incs) if raw_incs is not None else None,
                input_file=input_file,
                upwards_col=upwards_col,
            )

        # Continuation config detection
        trans_type = cfg.get("transformation_type")
        if trans_type in ("upward_continuation", "downward_continuation"):
            if not cfg.get("execute", True):
                continue
            eq_name = str(cfg.get("eq_layer_config", ""))
            params = cfg.get("parameters", {})
            dz = float(params.get("dz", 0.0)) if isinstance(params, dict) else 0.0
            raw_continuations.append((json_path.stem, str(trans_type), eq_name, dz))

    layers = list(layers_by_name.values())
    survey = load_survey_geometry(dataset_dir, layers)

    # Resolve starting elevation for each continuation (from CSV if present, or upstream chain)
    cont_meta = {name: (ttype, eq_name, dz) for name, ttype, eq_name, dz in raw_continuations}
    resolved_targets: dict[str, float] = {}

    def _resolve_layer_input_z(eq_name: str, visited: set[str]) -> float:
        layer = layers_by_name.get(eq_name)
        if layer is None or not layer.input_file:
            return survey.z_mean

        # 1. Try reading Z directly from the referenced CSV if it exists
        csv_path = _resolve_input_csv(dataset_dir, layer.input_file)
        if csv_path is not None:
            df = pd.read_csv(csv_path, usecols=lambda c: c == layer.upwards_col)
            if layer.upwards_col in df.columns and not df.empty:
                return float(df[layer.upwards_col].to_numpy(dtype=np.float64).mean())

        # 2. Trace upstream continuation name in path: .../transformations/<trans_name>/...
        parts = Path(layer.input_file).parts
        if "transformations" in parts:
            t_idx = parts.index("transformations")
            if t_idx + 1 < len(parts):
                upstream_name = parts[t_idx + 1]
                if upstream_name in cont_meta and upstream_name not in visited:
                    return _resolve_cont_target(upstream_name, visited | {upstream_name})

        return survey.z_mean

    def _resolve_cont_target(cont_name: str, visited: set[str]) -> float:
        if cont_name in resolved_targets:
            return resolved_targets[cont_name]
        _, eq_name, dz = cont_meta[cont_name]
        z_start = _resolve_layer_input_z(eq_name, visited)
        z_target = z_start + dz
        resolved_targets[cont_name] = z_target
        return z_target

    continuations: list[ContinuationSpec] = []
    for name, ttype, eq_name, dz in raw_continuations:
        z_start = _resolve_layer_input_z(eq_name, {name})
        z_target = z_start + dz
        resolved_targets[name] = z_target
        continuations.append(
            ContinuationSpec(
                name=name,
                trans_type=ttype,
                eq_layer_name=eq_name,
                dz=dz,
                z_start=z_start,
                z_target=z_target,
            )
        )

    return survey, layers, continuations


# =========================================================
# PLOTTING
# =========================================================

def plot_dataset_layer_geometry(
    dataset_name: str,
    pipeline_name: str | None = None,
    show_true_sources: bool = True,
    output_path: str | Path | None = None,
    show: bool = False,
) -> Path:
    """Generates a unified E-Z cross-section of observation surface, equivalent layers, continuations, and optional true prisms."""
    dataset_dir = DATA_FOLDER / dataset_name
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: '{dataset_dir}'.")

    survey, layers, continuations = discover_dataset_configs(dataset_dir, pipeline_name=pipeline_name)
    prisms = load_true_prisms(dataset_dir) if show_true_sources else []

    fig, (ax, ax_info) = plt.subplots(
        1,
        2,
        figsize=(14.5, 7.5),
        gridspec_kw={"width_ratios": [2.2, 1.0]},
        constrained_layout=True,
    )
    ax_main: Axes = ax
    ax_side: Axes = ax_info

    x_span = max(survey.x_max - survey.x_min, 1.0)
    x_pad = 0.04 * x_span
    x_left = survey.x_min - x_pad
    x_right = survey.x_max + x_pad

    # 1. Ground/datum reference line (Z = 0)
    ax_main.axhline(0.0, color="gray", linewidth=0.9, linestyle=":", alpha=0.6, zorder=1)

    # 2. Equivalent layers (grouped by identical (z_bottom, z_top) to avoid overlapping labels)
    grouped_layers: dict[tuple[float, float], list[EquivalentLayerSpec]] = {}
    for layer in layers:
        key = (round(layer.z_bottom, 3), round(layer.z_top, 3))
        grouped_layers.setdefault(key, []).append(layer)

    layer_colors = ["#ff7f0e", "#9467bd", "#2ca02c", "#8c564b", "#e377c2", "#17becf"]
    sorted_groups = sorted(grouped_layers.items(), key=lambda kv: kv[0][1], reverse=True)
    for g_idx, ((z_bot, z_top), group) in enumerate(sorted_groups):
        color = layer_colors[g_idx % len(layer_colors)]
        height = z_top - z_bot
        rect = Rectangle(
            (survey.x_min, z_bot),
            x_span,
            height,
            facecolor=color,
            edgecolor=color,
            alpha=0.28,
            linewidth=1.6,
            zorder=2,
        )
        ax_main.add_patch(rect)
        ax_main.hlines(
            [z_bot, z_top],
            survey.x_min,
            survey.x_max,
            colors=color,
            linewidths=1.4,
            zorder=3,
        )
        names_str = ", ".join(item.name for item in group)
        label_text = f"{names_str}\n[{z_bot:.0f}, {z_top:.0f}] m"
        ax_main.text(
            survey.x_min + 0.02 * x_span,
            0.5 * (z_bot + z_top),
            label_text,
            fontsize=8.5,
            fontweight="bold",
            color="black",
            va="center",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, alpha=0.88),
            zorder=6,
        )

    # 3. True synthetic sources (when present)
    for prism in prisms:
        p_rect = Rectangle(
            (prism.west, prism.bottom),
            prism.east - prism.west,
            prism.top - prism.bottom,
            facecolor="none",
            edgecolor="crimson",
            linewidth=2.0,
            hatch="///",
            alpha=0.85,
            zorder=4,
        )
        ax_main.add_patch(p_rect)
        ax_main.text(
            0.5 * (prism.west + prism.east),
            0.5 * (prism.bottom + prism.top),
            f"{prism.label}\n[{prism.bottom:.0f}, {prism.top:.0f}] m",
            fontsize=8.5,
            fontweight="bold",
            color="darkred",
            va="center",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="crimson", alpha=0.85),
            zorder=7,
        )

    # 4. Observation surface
    if (survey.z_max - survey.z_min) > 1e-3:
        ax_main.axhspan(
            survey.z_min,
            survey.z_max,
            color="navy",
            alpha=0.14,
            zorder=4,
        )
        obs_label = f"Observation Surface (mean {survey.z_mean:.1f} m, [{survey.z_min:.1f}, {survey.z_max:.1f}] m)"
    else:
        obs_label = f"Observation Surface (z = {survey.z_mean:.1f} m)"

    ax_main.hlines(
        survey.z_mean,
        survey.x_min,
        survey.x_max,
        colors="navy",
        linewidths=2.6,
        label=obs_label,
        zorder=5,
    )

    # 5. Continuation planes & projection arrows
    cont_colors = {"upward_continuation": "#008080", "downward_continuation": "#d62728"}
    # Order upward continuations before downward continuations for natural left-to-right flow
    ordered_continuations = sorted(
        continuations,
        key=lambda c: (0 if c.trans_type == "upward_continuation" else 1, c.name),
    )
    drawn_planes: set[float] = set()
    n_cont = len(ordered_continuations)
    for c_idx, cont in enumerate(ordered_continuations):
        color = cont_colors.get(cont.trans_type, "black")
        z_key = round(cont.z_target, 3)
        if z_key not in drawn_planes and abs(cont.z_target - survey.z_mean) > 1e-3:
            ax_main.hlines(
                cont.z_target,
                survey.x_min,
                survey.x_max,
                colors=color,
                linestyles="--",
                linewidths=2.0,
                label=f"{cont.name} target (z = {cont.z_target:+.0f} m)",
                zorder=5,
            )
            drawn_planes.add(z_key)

        # Space arrows generously and alternate label sides/heights so boxes never overlap
        if n_cont == 1:
            arrow_frac = 0.72
            label_on_right = True
            z_frac = 0.50
        else:
            arrow_frac = 0.58 + 0.24 * (c_idx / (n_cont - 1))
            label_on_right = (c_idx % 2 == 1)
            z_frac = 0.58 if (c_idx % 2 == 0) else 0.42

        arrow_x = survey.x_min + arrow_frac * x_span
        label_x = arrow_x + (0.02 * x_span if label_on_right else -0.02 * x_span)
        label_ha = "left" if label_on_right else "right"
        label_z = cont.z_start + z_frac * (cont.z_target - cont.z_start)

        ax_main.annotate(
            "",
            xy=(arrow_x, cont.z_target),
            xytext=(arrow_x, cont.z_start),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=2.0, mutation_scale=15),
            zorder=6,
        )
        ax_main.text(
            label_x,
            label_z,
            f"{cont.name}\n(dz = {cont.dz:+.0f} m)",
            fontsize=8.5,
            fontweight="bold",
            color=color,
            va="center",
            ha=label_ha,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, alpha=0.92),
            zorder=7,
        )

    # Compute clean Z-axis limits with padding
    z_values = [survey.z_min, survey.z_max, 0.0]
    for layer in layers:
        z_values.extend([layer.z_bottom, layer.z_top])
    for cont in continuations:
        z_values.extend([cont.z_start, cont.z_target])
    for prism in prisms:
        z_values.extend([prism.bottom, prism.top])

    z_lo = min(z_values)
    z_hi = max(z_values)
    z_pad = max(0.10 * (z_hi - z_lo), 150.0)

    ax_main.set_xlim(x_left, x_right)
    ax_main.set_ylim(z_lo - z_pad, z_hi + z_pad)
    ax_main.set_xlabel("Easting X (m)")
    ax_main.set_ylabel("Elevation / Depth Z (m, positive UP)")
    title_suffix = f" ({Path(pipeline_name).stem})" if pipeline_name else " (All Configs)"
    ax_main.set_title(f"Vertical Geometry Overview: {dataset_name}{title_suffix}", fontweight="bold")
    ax_main.grid(True, linestyle="--", alpha=0.35)
    ax_main.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    # 6. Right summary panel with exact numeric clearances
    ax_side.axis("off")
    lines: list[str] = [
        f"DATASET: {dataset_name}",
        "-" * 38,
        f"Easting range : [{survey.x_min:.0f}, {survey.x_max:.0f}] m",
        f"Obs. surface  : {survey.z_mean:.1f} m",
    ]
    if survey.spacing is not None:
        lines.append(f"Grid spacing  : {survey.spacing:.1f} m")

    lines.append("")
    lines.append("EQUIVALENT LAYERS")
    lines.append("-" * 38)
    if layers:
        for layer in layers:
            thickness = layer.z_top - layer.z_bottom
            clearance = survey.z_mean - layer.z_top
            ratio_str = (
                f", dz/dx={clearance / survey.spacing:.1f}"
                if survey.spacing is not None and survey.spacing > 0.0
                else ""
            )
            lines.append(f"• {layer.name} ({layer.solver})")
            lines.append(
                f"  Z: [{layer.z_bottom:.0f}, {layer.z_top:.0f}] m "
                f"(thick {thickness:.0f} m)"
            )
            lines.append(f"  Clearance from obs: {clearance:.0f} m{ratio_str}")
    else:
        lines.append("  (none found)")

    lines.append("")
    lines.append("CONTINUATION PLANES")
    lines.append("-" * 38)
    if continuations:
        for cont in continuations:
            lines.append(f"• {cont.name} (on {cont.eq_layer_name})")
            lines.append(
                f"  {cont.z_start:+.0f} m -> {cont.z_target:+.0f} m (dz = {cont.dz:+.0f} m)"
            )
    else:
        lines.append("  (none found)")

    if prisms:
        lines.append("")
        lines.append("TRUE SYNTHETIC SOURCES")
        lines.append("-" * 38)
        for prism in prisms:
            lines.append(
                f"• {prism.label}: X=[{prism.west:.0f}, {prism.east:.0f}] m, "
                f"Z=[{prism.bottom:.0f}, {prism.top:.0f}] m"
            )

    ax_side.text(
        0.02,
        0.98,
        "\n".join(lines),
        transform=ax_side.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.6", fc="#f8f9fa", ec="#cccccc"),
    )

    out_file = Path(output_path) if output_path is not None else dataset_dir / "layer_geometry.png"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    print(f"Layer geometry figure saved to: {out_file}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return out_file


# =========================================================
# CLI ENTRYPOINT
# =========================================================

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot observation surface, equivalent layers, continuation planes, and true prisms in one E-Z cross-section."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Target dataset folder name under data/ (e.g., model5).",
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        default=None,
        help="Optional pipeline JSON recipe to filter displayed layers and continuations.",
    )
    parser.add_argument(
        "--no-true-sources",
        action="store_true",
        help="Do not overlay synthetic prisms from input/true_source_config.json.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Custom output PNG path (defaults to data/<dataset>/layer_geometry.png).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure interactively after saving.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    plot_dataset_layer_geometry(
        dataset_name=args.dataset,
        pipeline_name=args.pipeline,
        show_true_sources=not args.no_true_sources,
        output_path=args.output,
        show=args.show,
    )


if __name__ == "__main__":
    main()
