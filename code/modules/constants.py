"""
Module that contains the constants and configuration templates
used across the Gmag Filtros modules and scripts.
"""

from typing import Any

# Add noise to synthetic model
# Gaussian noise: zero mean value hard coded into the function
# Std value depends on a given percentage of the maximum absolute value of the data
noise_percentage = 3
seeds = [12, 21, 56, 78, 80]  # number of submodels


# =========================================================
# EQUIVALENT LAYER CONFIG TEMPLATE
# =========================================================

eq_layer_config: dict[str, Any] = {
    "project_settings": {
        "gravity_file": "NOME_DO_ARQUIVO_GRAV.csv",
        "magnetic_file": "NOME_DO_ARQUIVO_MAG.csv",
    },
    "data_columns": {
        "easting_col": "X",
        "northing_col": "Y",
        "upwards_col": "Z",
        "field": "obs",
    },
    "inversion_parameters": {
        "z_top": -200.0,
        "z_bottom": -1000.0,
        "incf": 45.0,
        "decf": 12.0,
        "incs": 45.0,
        "decs": 12.0,
        "solver": "cholesky",
        "reg_selector": "l_curve",
        "noise_sigma": None,
        "reg_min": 1e-6,
        "reg_max": 1e2,
        "steps": 20,
    },
}


# =========================================================
# TRANSFORMATION OUTPUT SUFFIXES & CONFIG TEMPLATES
# =========================================================
# Set "output_field" to a custom string (e.g. "tfa_up500") to override
# the default output column suffix, or leave as None for default naming.

TRANS_SUFFIXES: dict[str, str] = {
    "upward_continuation": "_uc",
    "downward_continuation": "_dc",
    "reduction_to_pole": "_rtp",
    "horizontal_gradient_magnitude": "_hgm",
    "vertical_derivative": "_vd",
    "analytical_signal": "_asa",
    "tilt_angle": "_tilt",
}

TRANSFORMATION_TEMPLATES: dict[str, dict[str, Any]] = {
    "upward_continuation": {
        "eq_layer_config": "eq_layer1",
        "transformation_type": "upward_continuation",
        "data_type": "magnetic",
        "execute": True,
        "parameters": {
            "dz": 500.0,
            "output_field": None,
        },
    },
    "downward_continuation": {
        "eq_layer_config": "eq_layer1",
        "transformation_type": "downward_continuation",
        "data_type": "magnetic",
        "execute": False,
        "parameters": {
            "dz": -50.0,
            "output_field": None,
        },
    },
    "reduction_to_pole": {
        "eq_layer_config": "eq_layer1",
        "transformation_type": "reduction_to_pole",
        "data_type": "magnetic",
        "execute": True,
        "parameters": {
            "inc_new": 90.0,
            "dec_new": 0.0,
            "output_field": None,
        },
    },
    "horizontal_gradient_magnitude": {
        "eq_layer_config": "eq_layer1",
        "transformation_type": "horizontal_gradient_magnitude",
        "data_type": "magnetic",
        "execute": True,
        "parameters": {
            "delta": 1.0,
            "output_field": None,
        },
    },
    "vertical_derivative": {
        "eq_layer_config": "eq_layer1",
        "transformation_type": "vertical_derivative",
        "data_type": "magnetic",
        "execute": True,
        "parameters": {
            "order": 1,
            "delta": 1.0,
            "output_field": None,
        },
    },
    "analytical_signal": {
        "eq_layer_config": "eq_layer1",
        "transformation_type": "analytical_signal",
        "data_type": "magnetic",
        "execute": True,
        "parameters": {
            "delta": 1.0,
            "output_field": None,
        },
    },
    "tilt_angle": {
        "eq_layer_config": "eq_layer1",
        "transformation_type": "tilt_angle",
        "data_type": "magnetic",
        "execute": True,
        "parameters": {
            "delta": 1.0,
            "degrees": True,
            "mask_threshold_pct": 10.0,
            "compute_tilt_depth": False,
            "output_field": None,
        },
    },
    "poisson": {
        "eq_layer_config": "eq_layer1",
        "transformation_type": "poisson",
        "data_type": "both",
        "execute": True,
        "parameters": {
            "output_field": None,
        },
    },
    # --- Planned transformations (uncomment as colleagues implement them) ---
    # "euler_deconvolution": {
    #     "eq_layer_config": "eq_layer1",
    #     "transformation_type": "euler_deconvolution",
    #     "data_type": "magnetic",
    #     "execute": True,
    #     "parameters": {
    #         "structural_index": 1.0,
    #         "window_size": 5,
    #         "output_field": None,
    #     },
    # },
}


# =========================================================
# PIPELINE RECIPE TEMPLATES
# =========================================================
# Ordered sequences of run_ceq.py steps saved under data/<dataset>/config/
# and executed via: python code/equivalent_layer/run_ceq.py --dataset <name> --pipeline <file.json>

PIPELINE_TEMPLATES: dict[str, dict[str, Any]] = {
    "regional_residual_separation": {
        "description": "Low-latitude RTP followed by shallow/deep equivalent-layer regional-residual separation.",
        "steps": [
            {
                "name": "Low-latitude RTP",
                "execute": True,
                "type": "mag",
                "eq_config": "eq_equator.json",
                "trans_config": "rtp_equator.json",
            },
            {
                "name": "Shallow layer and Upward Continuation",
                "execute": True,
                "type": "mag",
                "eq_config": "eq_shallow.json",
                "trans_config": "uc_regional.json",
            },
            {
                "name": "Deep layer and Downward Continuation",
                "execute": True,
                "type": "mag",
                "eq_config": "eq_deep.json",
                "trans_config": "dc_regional.json",
            },
            {
                "name": "Regional-Residual Separation",
                "execute": True,
                "sep_config": "sep_1.json",
            },
        ],
    },
    "regional_residual_separation_derivatives": {
        "description": "Low-latitude RTP, shallow/deep regional-residual separation, and residual derivative filters (1VD, HGM, ASA, Tilt).",
        "steps": [
            {
                "name": "Low-latitude RTP",
                "execute": True,
                "type": "mag",
                "eq_config": "eq_equator.json",
                "trans_config": "rtp_equator.json",
            },
            {
                "name": "Shallow layer and Upward Continuation",
                "execute": True,
                "type": "mag",
                "eq_config": "eq_shallow.json",
                "trans_config": "uc_regional.json",
            },
            {
                "name": "Deep layer and Downward Continuation",
                "execute": True,
                "type": "mag",
                "eq_config": "eq_deep.json",
                "trans_config": "dc_regional.json",
            },
            {
                "name": "Regional-Residual Separation",
                "execute": True,
                "sep_config": "sep_1.json",
            },
            {
                "name": "Residual layer and Derivative Transformations (1VD, HGM, ASA, Tilt)",
                "execute": True,
                "type": "mag",
                "eq_config": "eq_residual.json",
                "trans_config": [
                    "vd_residual.json",
                    "hgm_residual.json",
                    "asa_residual.json",
                    "tilt_residual.json",
                ],
            },
        ],
    },
}


# =========================================================
# INTERPRETATION & MULTI-PANEL FIGURE COMPOSER CONSTANTS
# =========================================================

INTERPRETATION_SUBDIR = "interpretation"
FIGURES_SUBDIR = "figures"
PROFILES_SUBDIR = "profiles"

# Point-count threshold above which interactive UI advises running transforms via CLI
LARGE_DATASET_THRESHOLD = 2500

COORDINATE_COLUMNS: frozenset[str] = frozenset(
    {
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
)

PRISM_BOUND_COLUMNS: tuple[str, str, str, str] = ("West", "East", "South", "North")

TILT_DEPTH_COLUMNS: tuple[str, str, str] = ("X", "Y", "depth_to_top_m")

DERIVED_OPERATIONS: tuple[str, ...] = (
    "mask_by_threshold",
    "difference",
    "sum",
    "ratio",
    "product",
    "normalize",
)

PROFILE_NORMALIZATION_MODES: tuple[str, ...] = (
    "none",
    "minmax",
    "zscore",
)

FIELD_UNIT_BY_SUFFIX: dict[str, dict[str, str]] = {
    "magnetic": {
        "_hgm": "nT/m",
        "_asa": "nT/m",
        "_vd2": "nT/m²",
        "_vd": "nT/m",
        "_tilt_masked": "deg",
        "_tilt": "deg",
        "depth_to_top_m": "m",
        "P_est": "A/m",
        "_default": "nT",
    },
    "gravity": {
        "_hgm": "mGal/m",
        "_asa": "mGal/m",
        "_vd2": "mGal/m²",
        "_vd": "mGal/m",
        "_tilt_masked": "deg",
        "_tilt": "deg",
        "depth_to_top_m": "m",
        "P_est": "kg/m³",
        "_default": "mGal",
    },
}

DERIVED_MAP_SPEC_TEMPLATE: dict[str, Any] = {
    "name": "tilt_masked_custom",
    "operation": "mask_by_threshold",
    "primary": {
        "file": "eq_residual/transformations/tilt_residual/magnetic_tilt_angle.csv",
        "column": "residual_tilt",
    },
    "secondary": {
        "file": "eq_residual/transformations/asa_residual/magnetic_analytical_signal.csv",
        "column": "residual_asa",
    },
    "parameters": {
        "mask_threshold_pct": 25.0,
    },
    "output_column": "residual_tilt_masked_custom",
    "unit": "deg",
}

FIGURE_SPEC_TEMPLATE: dict[str, Any] = {
    "title": "Multi-View Geophysical Interpretation",
    "nrows": 2,
    "ncols": 2,
    "figsize": [14.0, 11.0],
    "dpi": 300,
    "transect": {
        "point_a": [0.0, 2000.0],
        "point_b": [4000.0, 2000.0],
        "label_a": "A",
        "label_b": "B",
    },
    "panels": [
        {
            "type": "map",
            "title": "Observed TFA",
            "file": "input/model5_mag.csv",
            "column": "obs",
            "unit": "nT",
            "cmap": "jet",
            "levels": 21,
            "symmetric": False,
            "show_transect": True,
        },
        {
            "type": "map",
            "title": "RTP + Tilt 0° Contour",
            "file": "eq_equator/transformations/rtp_equator/magnetic_reduction_to_pole.csv",
            "column": "obs_rtp",
            "unit": "nT",
            "cmap": "jet",
            "levels": 21,
            "symmetric": False,
            "show_transect": True,
            "contour_overlay": {
                "file": "eq_residual/transformations/tilt_residual/magnetic_tilt_angle.csv",
                "column": "residual_tilt_masked",
                "levels": [0.0],
                "colors": "black",
                "linewidths": 1.6,
                "linestyles": "-",
            },
        },
        {
            "type": "map",
            "title": "Residual ASA + Tilt-Depth",
            "file": "eq_residual/transformations/asa_residual/magnetic_analytical_signal.csv",
            "column": "residual_asa",
            "unit": "nT/m",
            "cmap": "Greys",
            "levels": 21,
            "alpha": 0.45,
            "show_colorbar": False,
            "show_transect": False,
            "tilt_depth_overlay": {
                "file": "eq_residual/transformations/tilt_residual/magnetic_tilt_depth_estimates.csv",
                "cmap": "viridis_r",
                "size": 28.0,
                "show_stats": True,
            },
        },
        {
            "type": "profile",
            "title": "A–B Profile: Residual vs. HGM",
            "n_points": 200,
            "method": "linear",
            "normalize": "none",
            "series": [
                {
                    "file": "separation/sep_1/sep_1_results.csv",
                    "column": "residual",
                    "label": "Residual (nT)",
                    "unit": "nT",
                    "axis": "left",
                },
                {
                    "file": "eq_residual/transformations/hgm_residual/magnetic_horizontal_gradient_magnitude.csv",
                    "column": "residual_hgm",
                    "label": "HGM (nT/m)",
                    "unit": "nT/m",
                    "axis": "right",
                },
            ],
        },
    ],
}
