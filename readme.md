# Gmag Filtros

A Python scientific toolkit for gravity and magnetic potential-field processing using classical prismatic equivalent layers, developed by the GMAG group at UFPA.

It supports synthetic survey generation (regular grids and scattered/draped surfaces), regularized linear inversion (Cholesky, BVLS, and TRF with positivity constraints; L-curve and Morozov discrepancy parameter selection), equivalent-layer field transformations (continuation, RTP, HGM, vertical derivatives, ASA, Tilt Angle + Tilt-Depth, and Poisson ratio), multi-layer regional–residual separation, JSON-driven pipeline chaining, vertical geometry visualization, and interactive/scripted A–B profile analysis.

---

## Development Environment Setup

Development uses **Python 3.12+** (compatible with both Ubuntu Linux and Windows). Recommended VS Code extensions: *Pylance*, *Python*, *Python Debugger*, *Python Environments*, and *Rainbow CSV*.

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution due to execution policy, allow it for the current terminal session and retry:
```powershell
Set-ExecutionPolicy Unrestricted -Scope Process
.\.venv\Scripts\Activate.ps1
```

**Linux (Bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Once activated, your prompt will display `(.venv)`.

### 2. Install Dependencies

Install the pinned dependencies from `requirements.txt` (including `harmonica`, `verde`, `numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn`, and `PyQt6`):

```bash
pip install -r requirements.txt
```

> **Ubuntu/Debian Linux note (interactive Matplotlib windows):** Qt 6.5+ (`PyQt6`) requires the system `libxcb-cursor0` library to open native GUI windows on X11 (e.g., for interactive profile picking):
> ```bash
> sudo apt install libxcb-cursor0
> ```

---

## Project Structure

```text
gmag_filtros/
├── requirements.txt
├── readme.md
├── docs/
│   └── tutorials.md               # Step-by-step processing tutorials (model4, model5)
├── code/
│   ├── equivalent_layer/          # Core equivalent-layer pipeline stages
│   │   ├── run_ceq.py             # Main CLI runner (single stages or JSON --pipeline recipes)
│   │   ├── inversion_stage.py     # Builds and solves the prismatic equivalent layer
│   │   ├── transformation_stage.py# Runs single-layer field transformations
│   │   ├── poisson_stage.py       # Dual-layer trace-scaled Poisson ratio (M / rho)
│   │   └── separation_stage.py    # Regional-residual field subtraction
│   ├── modules/                   # Shared mathematical, I/O, and config modules
│   │   ├── constants.py           # Centralized config templates, suffixes, and pipeline recipes
│   │   ├── kernel.py              # Jacobian assembly, solvers, and vectorized Harmonica transforms
│   │   └── utils.py               # File resolution, synthetic helpers, and plotting utilities
│   ├── tools/                     # Standalone productivity & interpretation utilities
│   │   ├── setup_dataset_configs.py # Generates starter JSON configs from constants.py templates
│   │   ├── profile_analysis.py    # Interactive & scripted A-B profile extraction/overlay tool
│   │   └── plot_layer_geometry.py # Unified E-Z vertical geometry & clearance visualizer
│   ├── dashboard/
│   │   └── experiment_setup_dashboard.py # Streamlit dashboard to inspect datasets & sources
│   ├── synthetic_data/            # Synthetic survey generators (regular grids & scattered data)
│   ├── validation/                # Analytical validation scripts for each transformation
│   └── frequency/                 # Reference frequency-domain processing workflow
├── data/                          # Per-dataset inputs, configs, layers, transforms, profiles
└── output/                        # Outputs from standalone validation scripts
```

> **Developing a new transformation:** Prototype and validate it first as a standalone script under `code/validation/` (see `code/validation/transf_name_validation.py` as a template) before integrating it into `kernel.py`, `constants.py`, and `transformation_stage.py`.

---

## Coordinate System & Input Data Convention

The equivalent-layer pipeline expects **ENU (East–North–Up)** Cartesian coordinates in meters:
- **`X`**: Easting (m)
- **`Y`**: Northing (m)
- **`Z`**: Upward elevation (m, **positive upward**; buried sources have $z < 0$)
- **`obs`**: Observed field (`nT` for magnetic TFA, `mGal` for gravity $g_z$)

Input CSV files live under `data/<dataset>/input/` (for example, `model2_mag.csv` and `model2_grav.csv`) with columns `X,Y,Z,obs`.

---

## Equivalent Layer Solvers & Regularization

Configured inside `"inversion_parameters"` of each equivalent-layer JSON file:

| Solver | Constraint | Scaling / Speed | When to Use |
| :--- | :--- | :--- | :--- |
| **`cholesky`** *(default)* | Unconstrained ($p \in \mathbb{R}$) | Very fast ($G^T G$ precomputed once) | Gravity data, Poisson ratio, pole-reduced continuations/derivatives, and high-latitude magnetic data. |
| **`bvls`** | Positivity ($p \ge 0$) | Slow for $N > 1000$ (dense active-set solver) | Low-latitude magnetic RTP on small grids ($N \lesssim 1000$) under strictly induced magnetization. |
| **`trf`** | Positivity ($p \ge 0$) | Much faster than `bvls` on medium/large grids | Low-latitude magnetic RTP on larger grids ($N > 1000$) under strictly induced magnetization. |

> **Note on Positivity Constraints (`bvls` and `trf`):** Imposing $p \ge 0$ eliminates neighbor sign oscillations that cause striation artifacts in low-latitude Reduction to the Pole (RTP). It assumes strictly induced magnetization with positive susceptibility contrast and is **not** valid for gravity inversions or bodies with strong remanence.

**Regularization selectors (`"reg_selector"`):**
- **`l_curve`** *(default)*: Selects $\mu$ via maximum curvature on the log–log L-curve across `reg_min` to `reg_max` (`steps` log-spaced points).
- **`discrepancy`**: Morozov's discrepancy principle—selects the largest (smoothest) $\mu$ whose data misfit satisfies $\text{RMSE} \le \text{noise\_sigma}$ (requires `"noise_sigma"` to be set).

---

## Supported Transformations

All single-layer transformations in `kernel.py` evaluate the recovered layer directly via vectorized, multi-threaded Harmonica/Choclo forward passes ($O(N)$ memory) without re-assembling dense $N \times N$ Jacobians. Derivative filters batch all shifted observation coordinates into a single Harmonica call.

| `transformation_type` | Stage / Flag | Key JSON Parameters | Default Column Suffix | Units (Mag / Grav) | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `upward_continuation` | `--trans-config` | `dz` (> 0) | `_uc` | `nT` / `mGal` | Attenuates shallow short-wavelength anomalies |
| `downward_continuation` | `--trans-config` | `dz` (< 0) | `_dc` | `nT` / `mGal` | Projects a higher-level field downward |
| `reduction_to_pole` | `--trans-config` | `inc_new`, `dec_new` | `_rtp` | `nT` (mag only) | Centers magnetic anomalies over induced sources |
| `horizontal_gradient_magnitude` | `--trans-config` | `delta` | `_hgm` | `nT/m` / `mGal/m` | Peaks along lateral source contacts / edges |
| `vertical_derivative` | `--trans-config` | `order` (1 or 2), `delta` | `_vd` / `_vd2` | `nT/m`, `nT/m²` / `mGal/m`, `mGal/m²` | Sharpens anomalies (positive downward: $\partial f/\partial z_{\text{down}}$) |
| `analytical_signal` | `--trans-config` | `delta` | `_asa` | `nT/m` / `mGal/m` | Total gradient magnitude; peaks over bodies/edges |
| `tilt_angle` | `--trans-config` | `delta`, `degrees`, `mask_threshold_pct`, `compute_tilt_depth` | `_tilt`, `_tilt_masked` | `deg` / `rad` (+ `m` depth CSV) | ASA-masked Tilt Angle, $0^\circ$ contour overlays, and optional magnetic Tilt-Depth |
| `poisson` | `--poisson-config` | `density_threshold`, `mu0_min`, `mu0_max`, `steps` | `M_rho` | `A m²/kg` | Estimates $M/\rho$ from trace-scaled grav & mag layers |
| *Regional–Residual Separation* | `--sep-config` | `original_file`, `original_field`, `regional_file`, `regional_field`, `unit` | `regional`, `residual` | `nT` / `mGal` | Subtracts regional field from total/RTP field |

All transformation configs also support `"output_field": "<custom_name>"` inside `"parameters"` to override the default column suffix.

---

## Using `run_ceq.py`

### Generating Starter Configs
Edit `DATASET_NAME`, `EQ_LAYER_NAMES`, and `TRANSFORMATIONS` in `code/tools/setup_dataset_configs.py` and run it to populate `data/<dataset>/config/` from the centralized templates in `code/modules/constants.py`:

```bash
python code/tools/setup_dataset_configs.py
```

### Running Individual Stages

```bash
python code/equivalent_layer/run_ceq.py \
    --dataset DATASET_NAME \
    --type mag \
    --eq-config eq_layer1.json \
    --trans-config upward_continuation.json
```

All stage flags (`--eq-config`, `--trans-config`, `--poisson-config`, `--sep-config`) are optional and can be run independently or combined. Each equivalent-layer JSON produces an isolated output folder under `data/<dataset>/<eq_layer_name>/`, allowing multiple layers and multiple transformations per layer:

```text
data/<dataset>/
├── input/
│   ├── <dataset>_grav.csv
│   ├── <dataset>_mag.csv
│   ├── survey_parameters.json
│   └── true_source_config.json
├── config/
│   ├── eq_layer1.json
│   ├── upward_continuation.json
│   └── pipeline_*.json
├── eq_layer1/
│   ├── magnetic_standard_equivalent_sources_parameters.csv
│   ├── magnetic_standard_l_curve_metrics.csv
│   ├── magnetic_standard_obs_predicted.png
│   └── transformations/
│       └── upward_continuation/
│           ├── magnetic_upward_continuation_500.0m.csv
│           └── magnetic_upward_continuation_500.0m.png
├── separation/
│   └── sep_1/
│       ├── sep_1_results.csv
│       └── sep_1_comparison.png
├── profiles/
│   ├── <profile_name>.png
│   └── <profile_name>.csv
└── layer_geometry.png
```

> **Caching behavior:** `inversion_stage.py` skips re-running an inversion if `<data_type>_standard_equivalent_sources_parameters.csv` already exists in the layer folder. Delete or rename that folder if you change inversion parameters and want a fresh run.

### Chaining Workflows with JSON Pipeline Recipes (`--pipeline`)

Instead of typing multiple CLI commands (or maintaining OS-specific `.sh`/`.ps1` scripts), define an ordered sequence of steps in a JSON recipe inside `data/<dataset>/config/` and run it in a **single cross-platform Python process**:

```bash
python code/equivalent_layer/run_ceq.py \
    --dataset model4 \
    --pipeline pipeline_separation.json
```

Each entry in `"steps"` maps directly to `run_ceq.py` options (`type`, `eq_config`, `trans_config`, `poisson_config`, `sep_config`), supports `"execute": true/false` to skip steps while iterating, and allows `"trans_config"` to be either a single filename string or a **list of transformation configs** applied to the same equivalent layer. Reusable templates live in `PIPELINE_TEMPLATES` inside `code/modules/constants.py`.

---

## Utility Tools (`code/tools/`)

### Profile Analysis (`code/tools/profile_analysis.py`)

Extract and overlay A–B geophysical profiles from one or more CSVs (supporting regular grids, scattered surveys, and prism-parameter CSVs). Outputs are saved by default to `data/<dataset>/profiles/` as both a 2-panel figure (`.png`) and sampled table (`.csv`).

**Interactive picking** (omit `--point-a` and `--point-b` to click Point A and Point B on the 2D map; exact CLI coordinates are printed to the terminal for reproducibility):
```bash
python code/tools/profile_analysis.py \
    data/model5/separation/sep_1/sep_1_results.csv \
    --fields obs_rtp regional residual
```

**Reproducible multi-file overlay across stages** (using `file.csv:column` syntax):
```bash
python code/tools/profile_analysis.py \
    data/model5/input/model5_mag.csv:obs \
    data/model5/eq_equator/transformations/rtp_equator/magnetic_reduction_to_pole.csv:obs_rtp \
    data/model5/eq_deep/transformations/dc_regional/magnetic_downward_continuation_-1500.0m.csv:obs_dc \
    --labels "Observed" "RTP" "Regional (DC)" \
    --point-a 0 2000 --point-b 4000 2000 \
    --name ew_center
```

### Vertical Geometry Visualizer (`code/tools/plot_layer_geometry.py`)

Reads a dataset's config files (or a specific `--pipeline` recipe), observation surface metadata, and optional synthetic prisms (`input/true_source_config.json`) to render all layer depths, continuation heights, and clearances in one E–Z cross-section (`data/<dataset>/layer_geometry.png`):

```bash
python code/tools/plot_layer_geometry.py \
    --dataset model5 \
    --pipeline pipeline_separation_derivatives.json
```

---

## Tutorials

Full step-by-step processing tutorials with workflow diagrams, configuration examples, validation metrics, and physical interpretation are maintained in **[`docs/tutorials.md`](docs/tutorials.md)**:

- **Tutorial 1 (`model4`):** Low-latitude RTP (`trf` + discrepancy) and shallow/deep equivalent-layer regional–residual separation with analytical validation.
- **Tutorial 2 (`model5`):** Fine-grid ($100\text{ m}$) separation, vertical geometry visualization, residual derivative filters (1VD, HGM, ASA, Tilt Angle), ASA low-gradient masking, $0^\circ$ contour overlays, and Tilt-Depth estimation.

---

## Roadmap

- [x] Upward & downward continuation
- [x] Reduction to the Pole (unconstrained & positivity-constrained `bvls`/`trf`)
- [x] Dual-layer Poisson ratio ($M/\rho$)
- [x] Multi-layer regional–residual separation
- [x] Horizontal Gradient Magnitude (HGM), 1st/2nd Vertical Derivatives (1VD/2VD), Analytic Signal Amplitude (ASA), and Tilt Angle (TDR)
- [x] ASA low-gradient masking, $0^\circ$ contour overlays, and magnetic Tilt-Depth estimation
- [x] JSON-driven chained pipelines (`--pipeline`), interactive/scripted A–B profile analysis, and vertical geometry visualization
- [ ] Euler Deconvolution
- [ ] Complex multi-source and undulating-topography validation benchmarks
