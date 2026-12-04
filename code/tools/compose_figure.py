"""CLI tool to render multi-panel geophysical figures or derived-map recipes from JSON."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

CURRENT_FILE_PATH = Path(__file__).resolve()
CODE_ROOT = CURRENT_FILE_PATH.parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

PROJECT_HOME = CODE_ROOT.parent
DEFAULT_DATA_DIR = PROJECT_HOME / "data"

import modules.constants as ct
import modules.figure_composer as composer
import modules.interpretation as interp


def _resolve_dataset_dir(dataset: str | None, data_dir: str | None) -> tuple[Path | None, Path]:
    """Resolves the optional dataset directory and base data directory from CLI arguments."""
    base_data_dir = Path(data_dir).resolve() if data_dir is not None else DEFAULT_DATA_DIR
    dataset_dir = (base_data_dir / dataset).resolve() if dataset is not None else None
    return dataset_dir, base_data_dir


def _build_arg_parser() -> argparse.ArgumentParser:
    """Constructs the command-line argument parser for compose_figure."""
    parser = argparse.ArgumentParser(
        description="Render multi-panel comparison figures or derived maps from JSON recipes."
    )
    parser.add_argument(
        "--spec",
        type=str,
        default=None,
        help="Path to a FigureSpec JSON file (relative to dataset/config, dataset, or CWD).",
    )
    parser.add_argument(
        "--derived",
        type=str,
        default=None,
        help="Path to a DerivedMapSpec JSON recipe to compute and save before composing.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset folder name under data/ (e.g., model5) for resolving relative paths.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Optional custom data root directory (defaults to <project>/data).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output image path override (defaults to data/<dataset>/figures/<spec>.png).",
    )
    parser.add_argument(
        "--write-template",
        type=str,
        default=None,
        help="Write a starter FigureSpec JSON template to the given path and exit.",
    )
    return parser


def _resolve_config_path(spec_arg: str, dataset_dir: Path | None, data_dir: Path) -> Path:
    """Resolves a JSON recipe path, also checking data/<dataset>/config/ automatically."""
    if dataset_dir is not None:
        cfg_candidate = dataset_dir / "config" / spec_arg
        if cfg_candidate.exists():
            return cfg_candidate.resolve()
    return interp.resolve_product_path(spec_arg, dataset_dir=dataset_dir, data_dir=data_dir)


def main(argv: Sequence[str] | None = None) -> None:
    """Entrypoint for batch-rendering JSON figure specs and derived-map recipes."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.write_template is not None:
        out_tpl = composer.save_figure_spec(ct.FIGURE_SPEC_TEMPLATE, Path(args.write_template))
        print(f"FigureSpec template written to: {out_tpl}")
        return

    if args.spec is None and args.derived is None:
        parser.error("Provide at least one of --spec, --derived, or --write-template.")

    dataset_dir, data_dir = _resolve_dataset_dir(args.dataset, args.data_dir)

    if args.derived is not None:
        derived_path = _resolve_config_path(args.derived, dataset_dir, data_dir)
        layer, csv_path, recipe_path = interp.run_derived_map_recipe(
            derived_path,
            dataset_dir=dataset_dir,
            data_dir=data_dir,
            save=True,
        )
        print(f"Derived field '{layer.column}' saved to: {csv_path}")
        print(f"Derived recipe saved to: {recipe_path}")

    if args.spec is not None:
        spec_path = _resolve_config_path(args.spec, dataset_dir, data_dir)
        _, saved_path = composer.compose_figure_from_file(
            spec_path=spec_path,
            dataset_dir=dataset_dir,
            data_dir=data_dir,
            output_path=args.output,
            close=True,
        )
        if saved_path is not None:
            print(f"Composed figure saved to: {saved_path}")


if __name__ == "__main__":
    main()
