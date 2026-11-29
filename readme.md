# Gmag Filtros

A Python scientific toolkit for gravity and magnetic potential-field processing using classical prismatic equivalent layers, developed by the GMAG group at UFPA.

It supports synthetic survey generation (regular grids and scattered/draped surfaces), regularized linear inversion (Cholesky, BVLS, and TRF with positivity constraints; L-curve and Morozov discrepancy parameter selection), equivalent-layer field transformations (continuation, RTP, HGM, vertical derivatives, ASA, Tilt Angle, and Poisson ratio), multi-layer regional-residual separation, JSON-driven pipeline chaining, and interactive/scripted A–B profile analysis.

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
>
> ```bash
> sudo apt install libxcb-cursor0
> ```

---

## Project Structure

```text
gmag_filtros/
├── requirements.txt
├── readme.md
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
│   │   └── profile_analysis.py    # Interactive & scripted A-B profile extraction/overlay tool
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
| `tilt_angle` | `--trans-config` | `delta`, `degrees` | `_tilt` | `deg` / `rad` | Amplitude-normalized edge detector ($0^\circ$ over edges) |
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
└── profiles/
    ├── <profile_name>.png
    └── <profile_name>.csv
```

> **Caching behavior:** `inversion_stage.py` skips re-running an inversion if `<data_type>_standard_equivalent_sources_parameters.csv` already exists in the layer folder. Delete or rename that folder if you change inversion parameters and want a fresh run.

### Chaining Workflows with JSON Pipeline Recipes (`--pipeline`)

Instead of typing multiple CLI commands (or maintaining OS-specific `.sh`/`.ps1` scripts), you can define an ordered sequence of steps in a JSON recipe inside `data/<dataset>/config/` and run it in a **single cross-platform Python process**:

```bash
python code/equivalent_layer/run_ceq.py \
    --dataset model4 \
    --pipeline pipeline_separation.json
```

Each entry in `"steps"` maps directly to `run_ceq.py` options (`type`, `eq_config`, `trans_config`, `poisson_config`, `sep_config`), supports `"execute": true/false` to skip steps while iterating, and allows `"trans_config"` to be either a single filename string or a **list of transformation configs** applied to the same equivalent layer. Reusable templates live in `PIPELINE_TEMPLATES` inside `code/modules/constants.py`.

---

## Profile Analysis (`code/tools/profile_analysis.py`)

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

---

## Tutorial 1: Low-Latitude RTP and Regional–Residual Separation (`model4`)

This walkthrough demonstrates how to chain equivalent-layer inversions and transformations in `gmag_filtros` to solve a complete magnetic processing workflow:

1. Invert noisy low-latitude magnetic data ($I = 10^\circ, D = 12^\circ$) using a **positivity-constrained solver (`trf`)** and **Morozov's discrepancy principle** to avoid striation artifacts.
2. Apply **Reduction to the Pole (RTP)** to project the field to $I = 90^\circ, D = 0^\circ$.
3. Chain a **shallow-to-deep equivalent layer separation** using upward and downward continuation ($H = 1500\text{ m}$) to isolate the regional (deep) and residual (shallow) anomalies.
4. Validate all three stages quantitatively against the analytical prism fields.

```mermaid
flowchart TD
    RAW["Input Data<br/>input/model4_mag.csv<br/>(I = 10°, D = 12°, z = 0 m)"]

    subgraph S1 ["1. Low-Latitude RTP"]
        EQ1["Inversion: config/eq_equator.json<br/>Solver: TRF (p ≥ 0) | Selector: Discrepancy<br/>Layer: z = -200 to -300 m"]
        RTP["Transformation: config/rtp_equator.json<br/>Reduction to the Pole (I = 90°, D = 0°)<br/>Output: obs_rtp"]
        EQ1 --> RTP
    end

    subgraph S2 ["2. Upward Continuation"]
        EQ2["Inversion: config/eq_shallow.json<br/>Solver: Cholesky | Selector: L-curve<br/>Layer: z = -200 to -300 m"]
        UC["Transformation: config/uc_regional.json<br/>Upward Continuation (dz = +1500 m)<br/>Output: obs_uc (z = +1500 m)"]
        EQ2 --> UC
    end

    subgraph S3 ["3. Deep Layer & Downward Continuation"]
        EQ3["Inversion: config/eq_deep.json<br/>Solver: Cholesky | Selector: L-curve<br/>Layer: z = -1800 to -2200 m"]
        DC["Transformation: config/dc_regional.json<br/>Downward Continuation (dz = -1500 m)<br/>Output: obs_dc (Regional at z = 0 m)"]
        EQ3 --> DC
    end

    subgraph S4 ["4. Separation & Validation"]
        SEP["Separation: config/sep_1.json<br/>Residual = obs_rtp − obs_dc<br/>Output: sep_1_results.csv"]
        TRUE["Analytical Reference<br/>true_source_config.json"]
        VAL["Validation: separation_validation.py<br/>3×3 Comparison Plot & Metrics CSV"]
        SEP --> VAL
        TRUE --> VAL
    end

    RAW --> EQ1
    RTP --> EQ2
    RTP --> SEP
    UC --> EQ3
    DC --> SEP
```

Conceptual overview of continuation-based regional–residual separation:

```mermaid
flowchart LR
    OBS["Observed Field at z₀<br/>(Shallow + Deep Sources)"]
    SHALLOW["Shallow Equivalent Layer<br/>(Fits total field at z₀)"]
    UC["Upward Continuation (+H)<br/>Field projected to z₀ + H<br/>Shallow signal attenuated"]
    DEEP["Deep Equivalent Layer<br/>(Fits regional field at z₀ + H)"]
    DC["Downward Continuation (−H)<br/>Regional field projected back to z₀"]
    SUB(("−"))
    RES["Estimated Residual Field<br/>(Shallow Source at z₀)"]

    OBS --> SHALLOW --> UC --> DEEP --> DC --> SUB
    OBS --> SUB
    SUB --> RES
```

### 1. Synthetic Benchmark Setup

The `model4` dataset represents two superimposed magnetic prisms with strictly induced magnetization near the magnetic equator, observed on a flat surface ($z = 0\text{ m}$) over a $4000 \times 4000\text{ m}$ grid ($200\text{ m}$ spacing, $21 \times 21$, $N = 441$):

| Parameter | Shallow Source (Residual) | Deep Source (Regional) |
| :--- | :--- | :--- |
| **Horizontal Bounds ($X, Y$)** | $[1800, 2200]\text{ m} \times [1800, 2200]\text{ m}$ | $[1600, 2400]\text{ m} \times [1600, 2400]\text{ m}$ |
| **Depth Bounds ($z_{\text{bottom}}, z_{\text{top}}$)** | $-600\text{ m}$ to $-300\text{ m}$ | $-3200\text{ m}$ to $-2000\text{ m}$ |
| **Magnetization Intensity ($M$)** | $2.0\text{ A/m}$ | $2.5\text{ A/m}$ |
| **Ambient Field ($I, D$)** | $I = 10.0^\circ, D = 12.0^\circ$ | $I = 10.0^\circ, D = 12.0^\circ$ |

- **Noise:** $3\%$ Gaussian noise (seed `32`) added to the total anomaly ($\max\vert\text{obs}\vert = 90.69\text{ nT} \Rightarrow \sigma \approx 2.72\text{ nT}$).
- **Window padding:** Centering the bodies at $(2000, 2000)\text{ m}$ leaves a $1600\text{ m}$ buffer to all four grid edges, preventing dipole-lobe truncation at low inclination.

### 2. Running the Pipeline and Validation

Execute the full 4-stage chain with a single `--pipeline` command (or run each stage individually), then validate against the analytical prism fields:

```bash
# Run all 4 chained stages via the JSON pipeline recipe
python code/equivalent_layer/run_ceq.py --dataset model4 --pipeline pipeline_separation.json

# Validate Total (RTP), Regional, and Residual against analytical prism fields
python code/validation/separation_validation.py --dataset model4 --sep-name sep_1
```

Outputs are saved under `data/model4/separation/sep_1/` (`sep_1_results.csv` and `sep_1_comparison.png`) and `data/model4/separation/sep_1/validation/` (`validation_metrics.csv`, `validation_fields.csv`, and `separation_validation_comparison.png`).

### 3. Results & Physical Interpretation

Comparing each pipeline stage against the exact analytical pole fields ($I = 90^\circ, D = 0^\circ$) from `true_source_config.json` yields:

| Component | RMSE (nT) | Rel. Error | Max \|Err\| (nT) | Bias (nT) | Corr (r) | True Range (nT) | Est. Range (nT) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Total (RTP) | 9.69 | 5.04% | 70.33 | 0.06 | 0.8612 | 0.8 to 193.2 | -9.5 to 122.8 |
| Regional (Deep) | 6.50 | 29.70% | 16.31 | -0.33 | 0.9313 | 1.2 to 23.1 | -7.8 to 38.4 |
| Residual (Shallow) | 11.43 | 6.58% | 84.97 | 0.39 | 0.6994 | -3.6 to 170.1 | -30.1 to 85.1 |

*Error convention:* $\text{Error} = \text{Estimated} - \text{Analytical}$ (positive = overestimation).

1. **Total Field (RTP) — Resolution vs. Smoothing Trade-off:** Positivity + discrepancy eliminates low-latitude striations ($5.04\%$ relative error, near-zero bias of $0.06\text{ nT}$), while peak damping ($122.8\text{ nT}$ vs. $193.2\text{ nT}$) stems from coarse $200\text{ m}$ spatial sampling (only 3 nodes span the $400\text{ m}$-wide shallow prism).
2. **Regional Field (Deep) — High Structural Fidelity with Minor Shallow Leakage:** Tracks the deep-source geometry closely ($r = 0.9313$), with a small fraction of the $7\times$-stronger shallow anomaly surviving at $H = 1500\text{ m}$.
3. **Residual Field (Shallow) — Clean Localization:** Isolates the shallow body cleanly inside its footprint ($6.58\%$ relative error) with no border blow-up.

---

## Tutorial 2: Fine-Grid Separation & Residual Derivative Filters (`model5`)

The `model5` dataset uses the **exact same two-prism source geometry** as `model4`, but increases spatial resolution from $200\text{ m}$ ($21 \times 21$, $N = 441$) to **$100\text{ m}$ spacing ($41 \times 41$, $N = 1681$)**. This finer sampling dramatically reduces peak damping over the shallow body (recovering a residual peak of $\sim 146\text{ nT}$ vs. $\sim 85\text{ nT}$ in `model4`) and enables crisp derivative-based edge-detection filters on the isolated residual anomaly.

### Workflow Overview

```mermaid
flowchart TD
    RAW["Input Data<br/>input/model5_mag.csv<br/>(41×41 grid, 100 m spacing, I = 10°, D = 12°)"]

    S1["1. Low-Latitude RTP<br/>eq_equator.json (TRF, discrepancy) → rtp_equator.json"]
    S2["2. Shallow Layer & Upward Continuation<br/>eq_shallow.json → uc_regional.json (dz = +1500 m)"]
    S3["3. Deep Layer & Downward Continuation<br/>eq_deep.json → dc_regional.json (dz = -1500 m)"]
    S4["4. Regional–Residual Separation<br/>sep_1.json (Residual = obs_rtp − obs_dc)"]
    S5["5. Residual Equivalent Layer<br/>eq_residual.json (z = -200 to -300 m, pole)"]

    VD["1st Vertical Derivative<br/>vd_residual.json (residual_vd)"]
    HGM["Horizontal Gradient Mag.<br/>hgm_residual.json (residual_hgm)"]
    ASA["Analytic Signal Amplitude<br/>asa_residual.json (residual_asa)"]
    TILT["Tilt Angle (TDR)<br/>tilt_residual.json (residual_tilt)"]

    RAW --> S1 --> S2 --> S3 --> S4 --> S5
    S1 --> S4
    S5 --> VD
    S5 --> HGM
    S5 --> ASA
    S5 --> TILT
```

### 1. Pipeline Recipe (`data/model5/config/pipeline_separation_derivatives.json`)

All five stages—including fitting `eq_residual.json` to `separation/sep_1/sep_1_results.csv` (`field = "residual"`) and running all four derivative filters on it—are defined in one JSON recipe:

```json
{
    "description": "Low-latitude RTP, shallow/deep regional-residual separation, and residual derivative filters (1VD, HGM, ASA, Tilt) for model5.",
    "steps": [
        {
            "name": "Low-latitude RTP",
            "execute": true,
            "type": "mag",
            "eq_config": "eq_equator.json",
            "trans_config": "rtp_equator.json"
        },
        {
            "name": "Shallow layer and Upward Continuation (H = +1500 m)",
            "execute": true,
            "type": "mag",
            "eq_config": "eq_shallow.json",
            "trans_config": "uc_regional.json"
        },
        {
            "name": "Deep layer and Downward Continuation (H = 0 m)",
            "execute": true,
            "type": "mag",
            "eq_config": "eq_deep.json",
            "trans_config": "dc_regional.json"
        },
        {
            "name": "Regional-Residual Separation",
            "execute": true,
            "sep_config": "sep_1.json"
        },
        {
            "name": "Residual layer and Derivative Transformations (1VD, HGM, ASA, Tilt)",
            "execute": true,
            "type": "mag",
            "eq_config": "eq_residual.json",
            "trans_config": [
                "vd_residual.json",
                "hgm_residual.json",
                "asa_residual.json",
                "tilt_residual.json"
            ]
        }
    ]
}
```

### 2. Running the Full `model5` Workflow

```bash
# Execute all 5 chained stages (RTP -> UC -> DC -> Separation -> 1VD, HGM, ASA, Tilt)
python code/equivalent_layer/run_ceq.py \
    --dataset model5 \
    --pipeline pipeline_separation_derivatives.json
```

Outputs for Step 5 are saved under `data/model5/eq_residual/transformations/` (`vd_residual/`, `hgm_residual/`, `asa_residual/`, `tilt_residual/`).

You can also inspect all four derivative products along an East–West transect crossing the source center (`Y = 2000 m`) with `profile_analysis.py`:

```bash
python code/tools/profile_analysis.py \
    data/model5/eq_residual/transformations/vd_residual/magnetic_vertical_derivative_order1.csv:residual_vd \
    data/model5/eq_residual/transformations/hgm_residual/magnetic_horizontal_gradient_magnitude.csv:residual_hgm \
    data/model5/eq_residual/transformations/asa_residual/magnetic_analytical_signal.csv:residual_asa \
    --labels "1VD (nT/m)" "HGM (nT/m)" "ASA (nT/m)" \
    --point-a 0 2000 --point-b 4000 2000 \
    --unit "nT/m" \
    --name model5_residual_derivatives_ew
```

### 3. Interpreting the Residual Derivative Maps

- **1st Vertical Derivative (1VD, `residual_vd`):** Produces a sharp positive peak ($\sim +1.0\text{ nT/m}$) centered directly over `[1800, 2200] × [1800, 2200] m` flanked by negative side lobes, sharpening the shallow body relative to the background.
- **Horizontal Gradient Magnitude (HGM, `residual_hgm`):** Displays a classic local minimum at the body center `(2000, 2000) m` surrounded by a high-gradient ring ($\sim 0.5\text{–}0.68\text{ nT/m}$) directly tracing the prism walls.
- **Analytic Signal Amplitude (ASA, `residual_asa`):** Strictly positive ($\sim 1.0\text{ nT/m}$ peak) tightly localized over the shallow prism with strong suppression of background variations.
- **Tilt Angle (TDR, `residual_tilt`):** Reaches $+70^\circ\text{ to }+90^\circ$ over the shallow prism core, crosses $0^\circ$ along its horizontal edges, and turns negative outside. Because Tilt Angle is a self-normalizing ratio ($\operatorname{atan2}(\text{VDR}, \text{HGM})$), it acts as an automatic gain control (AGC): in quiet, low-gradient background regions far from the prism, tiny residual noise ripples are amplified to $\pm 90^\circ$. In practice, interpret Tilt Angle together with amplitude-preserving filters (1VD, HGM, ASA) or increase regularization on `eq_residual` when background noise is present.

---

## Practical Guidelines for Your Own Datasets

- **Grid spacing vs. target depth:** Keep grid spacing $\Delta x \lesssim z_{\text{top}} / 2$ over shallow targets to avoid peak damping under Tikhonov smoothing (compare `model4` at $200\text{ m}$ vs. `model5` at $100\text{ m}$).
- **Window padding:** Pad the survey area well beyond the expected deep-source footprint, especially near the magnetic equator where dipole lobes extend far laterally.
- **Solver selection:** Use `trf` (or `bvls` for $N \lesssim 1000$) with `discrepancy` for low-latitude RTP under induced magnetization; switch to `cholesky` + `l_curve` for pole-reduced continuations/derivatives, gravity data, or surveys with remanence.

---

## Roadmap

- [x] Upward & downward continuation
- [x] Reduction to the Pole (unconstrained & positivity-constrained `bvls`/`trf`)
- [x] Dual-layer Poisson ratio ($M/\rho$)
- [x] Multi-layer regional–residual separation
- [x] Horizontal Gradient Magnitude (HGM), 1st/2nd Vertical Derivatives (1VD/2VD), Analytic Signal Amplitude (ASA), and Tilt Angle (TDR)
- [x] JSON-driven chained pipelines (`--pipeline`) and interactive/scripted A–B profile analysis
- [ ] Euler Deconvolution
- [ ] Complex multi-source and undulating-topography validation benchmarks
- [ ] Optional low-gradient masking and $0^\circ$ contour overlays for Tilt Angle plots
