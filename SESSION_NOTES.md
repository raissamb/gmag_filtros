# Session Notes — gmag_filtros

- **Last updated:** 2026-12-02
- **Branch:** `dev`
- **Active dataset / configs:** `data/model5/config/pipeline_separation_derivatives.json`, `data/model5/config/tilt_residual.json`

## Completed This Session
- **Tools (`code/tools/`):** Created `code/tools/`, moved `setup_dataset_configs.py` from `code/equivalent_layer/`, and added `profile_analysis.py` (interactive/explicit A–B profiles, multi-column/multi-file overlays, saved to `data/<dataset>/profiles/`) and `plot_layer_geometry.py` (unified E–Z cross-section of obs surface, layers, continuations, true prisms + side metadata box).
- **Environment:** Installed `PyQt6==6.12.1` into `.venv` and updated `requirements.txt` (Ubuntu X11 needs `sudo apt install libxcb-cursor0` for Qt6 GUI windows).
- **Kernel optimizations & new filters (`code/modules/kernel.py`):** Added `_evaluate_layer_field` (direct vectorized Harmonica/Choclo forward pass, O(N) memory) and switched continuation, RTP, horizontal derivatives (4N batch), and new 1st/2nd vertical derivatives (2N/3N batch, positive downward in ENU) to use it; added `compute_asa_transformation`, `compute_tilt_angle_components`, `apply_tilt_low_gradient_mask` (ASA threshold), and `compute_tilt_depth_from_grid` (Salem et al., 2008).
- **Pipeline & Templates (`constants.py`, `run_ceq.py`, `transformation_stage.py`, `utils.py`):** Centralized `TRANS_SUFFIXES`, updated `TRANSFORMATION_TEMPLATES` (`vertical_derivative`, `analytical_signal`, `tilt_angle` with `mask_threshold_pct` & `compute_tilt_depth`), added `PIPELINE_TEMPLATES` + `--pipeline` JSON recipe runner (supporting list `trans_config`), wired 1VD/2VD/ASA/Tilt into `transformation_stage.py`, and added 4-panel `plot_tilt_analysis`.
- **Verified on `model4` & `model5`:** Created `data/model4/config/pipeline_separation.json` and `data/model5/config/` residual/derivative/pipeline configs; verified full `model5` 5-step run (`mask_threshold_pct=25.0` cleanly isolated the central prism; Tilt-Depth median `155.2 m`, IQR `130.5–180.3 m`) and `data/model5/layer_geometry.png`.
- **Documentation:** Streamlined `readme.md` in English as a pure project reference and moved `model4`/`model5` tutorials to `docs/tutorials.md`.

## Open Issues & Pylance Warnings
- None reported (all edited modules pass Pylance cleanly after saving).
- Note for another Ubuntu/Debian machine: run `sudo apt install libxcb-cursor0` if using `PyQt6` interactive mode in `profile_analysis.py`.

## Immediate Next Step
- Integrate colleague's **Euler Deconvolution** implementation and compare its depth solutions (across Structural Indices) against `model5` Tilt-Depth (`magnetic_tilt_depth_estimates.csv`).
- Design next-phase **complex multi-source and undulating-topography** synthetic benchmarks for validation.
