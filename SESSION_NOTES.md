# Session Notes — gmag_filtros

- **Last updated:** 2026-12-04
- **Branch:** `dev`
- **Active dataset / configs:** `data/model5/config/fig_model5_comparison.json`, `data/model5/interpretation/tilt_masked_custom_recipe.json`

## Completed This Session
- **Phase 1 — Shared Interpretation & Figure Composer (`code/modules/`, `code/tools/`):**
  - Updated `code/modules/constants.py` with interpretation/figures folder names, `LARGE_DATASET_THRESHOLD = 2500`, suffix-based unit inference, and `DERIVED_MAP_SPEC_TEMPLATE` / `FIGURE_SPEC_TEMPLATE`.
  - Created `code/modules/interpretation.py` (dataset catalog discovery, regular/scattered `FieldLayer` loader, Tilt-Depth loader, map algebra & `mask_by_threshold` combiner with JSON provenance recipes, multi-field normalized profile extraction, 2D Matplotlib helpers).
  - Created `code/modules/figure_composer.py` (JSON-driven `nrows × ncols` Matplotlib composer supporting 2D maps, contour overlays, Tilt-Depth overlays, shared A–B transects, and single/dual-axis/normalized 1D profiles) and CLI runner `code/tools/compose_figure.py`.
- **Phase 2 — Multi-Page Streamlit Workspace (`code/dashboard/`):**
  - Created `code/dashboard/gmag_app.py`, `shared.py`, and 4 interactive views under `code/dashboard/views/`: `explorer_combiner.py`, `interactive_profiles.py` (Plotly click-to-pick A–B), `figure_composer_view.py`, and `run_transformation_view.py` (JSON-backed transformations with large-dataset CLI advisory).
  - Refactored `code/dashboard/experiment_setup_dashboard.py` to embed cleanly in `gmag_app.py` while remaining standalone-runnable.
- **Environment:** Installed `plotly==7.2.0` into `.venv` and pinned `plotly==7.2.0` + `streamlit==1.67.0` in `requirements.txt`.
- **Verified on `model5`:** Rendered `data/model5/figures/fig_model5_comparison.png`, verified derived map algebra (`tilt_masked_custom.csv`), and tested all 5 `gmag_app.py` pages + interactive flows via Streamlit `AppTest`.

## Open Issues & Pylance Warnings
- None reported (verify Pylance cleanly in editor after opening new dashboard/module files).
- Note for another Ubuntu/Debian machine: run `sudo apt install libxcb-cursor0` if using `PyQt6` interactive mode in `profile_analysis.py`.

## Immediate Next Steps
1. Integrate colleagues' **Euler Deconvolution** code and compare depth solutions against `model5` Tilt-Depth (`magnetic_tilt_depth_estimates.csv`), adding Euler overlay support to `figure_composer.py` & `gmag_app.py`.
2. **Phase 3 — Python Packaging:** Restructure into an installable `gmag-filtros` package (`pyproject.toml`, decoupled `--data-dir`, CLI entry points `gmag-app`, `gmag-run`, `gmag-profile`, `gmag-compose`, and bundled student demo dataset) plus update `readme.md` / `docs/` with large-dataset CLI guidance.
