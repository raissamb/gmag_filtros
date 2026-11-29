import argparse
import sys
from pathlib import Path
from typing import Any

CURRENT_FILE_PATH = Path(__file__).resolve()
CODE_ROOT = CURRENT_FILE_PATH.parent.parent

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

PROJECT_HOME = CODE_ROOT.parent
DATA_FOLDER = PROJECT_HOME / "data"

import inversion_stage as inv_stage
import modules.utils as ut
import poisson_stage
import separation_stage
import transformation_stage as trans_stage


def _normalize_data_type(data_type: str | None) -> str | None:
    """Normalizes CLI or JSON data_type shorthand ('mag'/'grav') to canonical names."""
    if data_type is None:
        return None
    normalized = data_type.strip().lower()
    if normalized in ("mag", "magnetic"):
        return "magnetic"
    if normalized in ("grav", "gravity"):
        return "gravity"
    raise ValueError(
        f"Invalid data type '{data_type}'. Expected 'mag', 'magnetic', 'grav', or 'gravity'."
    )


def _optional_str(mapping: dict[Any, Any], key: str) -> str | None:
    """Extracts an optional string field from a pipeline step dictionary."""
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Pipeline step key '{key}' must be a string or null, got {type(value).__name__}.")
    return value


def _optional_str_or_list(mapping: dict[Any, Any], key: str) -> list[str]:
    """Extracts an optional string or list of strings from a pipeline step dictionary."""
    value = mapping.get(key)
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    raise ValueError(
        f"Pipeline step key '{key}' must be a string, list of strings, or null."
    )


def run_step(
    dataset_name: str,
    eq_config: str | None,
    trans_config: str | list[str] | None,
    poisson_config: str | None,
    sep_config: str | None,
    data_type: str | None,
) -> None:
    """Executes one equivalent-layer pipeline step from the provided config filenames."""
    resolved_type = _normalize_data_type(data_type)

    if eq_config:
        inv_stage.run_inversion(dataset_name, resolved_type, eq_config, None, None)

    if isinstance(trans_config, str):
        trans_configs = [trans_config]
    elif isinstance(trans_config, list):
        trans_configs = trans_config
    else:
        trans_configs = []

    for cfg_name in trans_configs:
        trans_stage.run_transformations(dataset_name, cfg_name)

    if poisson_config:
        poisson_stage.run_poisson_ratio(dataset_name, poisson_config)
    if sep_config:
        separation_stage.run_separation(dataset_name, sep_config)


def run_pipeline(dataset_name: str, pipeline_config_name: str) -> None:
    """Executes an ordered sequence of pipeline steps defined in a JSON recipe file."""
    recipe = ut.find_read_json_file(DATA_FOLDER / dataset_name, pipeline_config_name)
    description = recipe.get("description")
    if isinstance(description, str) and description.strip():
        print(f"Pipeline: {description}")

    steps = recipe.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(
            f"Pipeline recipe '{pipeline_config_name}' must contain a non-empty 'steps' list."
        )

    total_steps = len(steps)
    for idx, raw_step in enumerate(steps, start=1):
        if not isinstance(raw_step, dict):
            raise ValueError(f"Step {idx} in '{pipeline_config_name}' must be a JSON object.")

        step_name = raw_step.get("name", f"Step {idx}")
        if not raw_step.get("execute", True):
            print(f"\n[Step {idx}/{total_steps}] Skipping '{step_name}' (execute=False)")
            continue

        print(f"\n[Step {idx}/{total_steps}] Running '{step_name}'...")
        trans_configs = _optional_str_or_list(raw_step, "trans_config")
        run_step(
            dataset_name=dataset_name,
            eq_config=_optional_str(raw_step, "eq_config"),
            trans_config=trans_configs if trans_configs else None,
            poisson_config=_optional_str(raw_step, "poisson_config"),
            sep_config=_optional_str(raw_step, "sep_config"),
            data_type=_optional_str(raw_step, "type"),
        )


def main(
    dataset_name: str,
    eq_config: str | None,
    trans_config: str | None,
    poisson_config: str | None,
    sep_config: str | None,
    data_type: str | None,
    pipeline_config: str | None = None,
) -> None:
    """Entrypoint for running single stages or a chained JSON pipeline recipe."""
    print(f"==== Processing Dataset: {dataset_name} ====\n")

    if pipeline_config:
        run_pipeline(dataset_name, pipeline_config)

    if any((eq_config, trans_config, poisson_config, sep_config)):
        run_step(dataset_name, eq_config, trans_config, poisson_config, sep_config, data_type)

    print("\n==== Pipeline Complete ====")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Equivalent Layer Pipeline")
    parser.add_argument("--dataset", type=str, required=True, help="Target dataset folder name (e.g., model2)")
    parser.add_argument("--type", type=str, choices=["mag", "magnetic", "grav", "gravity"], help="Data type to process")
    parser.add_argument("--eq-config", type=str, help="Equivalent layer config file (e.g., eq_layer1.json)")
    parser.add_argument("--trans-config", type=str, help="Transformation config file (e.g., rtp1.json)")
    parser.add_argument("--poisson-config", type=str, help="Poisson ratio config file")
    parser.add_argument("--sep-config", type=str, help="Regional-residual separation config file")
    parser.add_argument(
        "--pipeline",
        type=str,
        help="JSON pipeline recipe file chaining multiple steps (e.g., pipeline_separation.json)",
    )

    args = parser.parse_args()
    main(
        args.dataset,
        args.eq_config,
        args.trans_config,
        args.poisson_config,
        args.sep_config,
        args.type,
        args.pipeline,
    )

