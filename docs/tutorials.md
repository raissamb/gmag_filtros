# Gmag Filtros — Tutorials

End-to-end walkthroughs demonstrating how to combine equivalent-layer inversions, transformations, regional–residual separation, vertical geometry visualization, and profile analysis in `gmag_filtros`.

- [Tutorial 1: Low-Latitude RTP and Regional–Residual Separation (`model4`)](#tutorial-1-low-latitude-rtp-and-regionalresidual-separation-model4)
- [Tutorial 2: Fine-Grid Separation, Residual Derivative Filters & Tilt Analysis (`model5`)](#tutorial-2-fine-grid-separation-residual-derivative-filters--tilt-analysis-model5)
- [Practical Guidelines for Your Own Datasets](#practical-guidelines-for-your-own-datasets)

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

Execute all four chained stages in one command via the JSON pipeline recipe, then validate against the analytical prism fields:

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

## Tutorial 2: Fine-Grid Separation, Residual Derivative Filters & Tilt Analysis (`model5`)

The `model5` dataset uses the **exact same two-prism source geometry** as `model4`, but increases spatial resolution from $200\text{ m}$ ($21 \times 21$, $N = 441$) to **$100\text{ m}$ spacing ($41 \times 41$, $N = 1681$)**. This finer sampling sharply reduces peak damping over the shallow body (recovering a residual peak of $\sim 146\text{ nT}$ vs. $\sim 85\text{ nT}$ in `model4`) and enables clean derivative-based edge detection and Tilt-Depth analysis on the isolated residual anomaly.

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
    TILT["Tilt Angle & Tilt-Depth<br/>tilt_residual.json (residual_tilt)"]

    RAW --> S1 --> S2 --> S3 --> S4 --> S5
    S1 --> S4
    S5 --> VD
    S5 --> HGM
    S5 --> ASA
    S5 --> TILT
```

### 1. Inspect the Vertical Geometry First (Optional)

Before or after running the pipeline, visualize the observation surface, equivalent-layer depth bands, continuation planes, and synthetic prisms in a single E–Z cross-section:

```bash
python code/tools/plot_layer_geometry.py \
    --dataset model5 \
    --pipeline pipeline_separation_derivatives.json
```

This generates `data/model5/layer_geometry.png` showing the observation plane ($z = 0\text{ m}$), the upward/downward continuation planes ($0 \leftrightarrow +1500\text{ m}$), the shallow equivalent layers (`[-300, -200] m`, clearance $200\text{ m} = 2\Delta x$), the deep layer (`[-2200, -1800] m`), and the true prisms (`P1`, `P2`) alongside a right-hand metadata summary.

### 2. Pipeline Recipe & Tilt Angle Configuration

All five stages are defined in `data/model5/config/pipeline_separation_derivatives.json`:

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

The Tilt Angle config (`data/model5/config/tilt_residual.json`) enables ASA low-gradient masking and magnetic Tilt-Depth estimation:

```json
{
    "execute": true,
    "eq_layer_config": "eq_residual",
    "transformation_type": "tilt_angle",
    "data_type": "magnetic",
    "parameters": {
        "delta": 1.0,
        "degrees": true,
        "mask_threshold_pct": 25.0,
        "compute_tilt_depth": true,
        "output_field": null
    }
}
```

- **`mask_threshold_pct`**: Masks cells where $\text{ASA} < \text{mask\_threshold\_pct}\% \times \max(\text{ASA})$ to `NaN` in `residual_tilt_masked` (while preserving raw values in `residual_tilt`). Using ASA instead of HGM suppresses noisy background regions without punching a hole at the anomaly peak where $\text{HGM} \to 0$. Set to `null` or `0.0` to disable masking.
- **`compute_tilt_depth`**: Extracts the $0^\circ$ contour inside the unmasked region and estimates depth-to-top via $z_c = 1 / |\nabla_h \theta_{\text{rad}}|$ (Salem et al., 2008), saving per-vertex estimates to `magnetic_tilt_depth_estimates.csv` and adding a fourth Tilt-Depth panel to the output figure. Only valid for pole-reduced magnetic data (`|incs| ≈ 90°`).

### 3. Running the Workflow & Profile Overlays

```bash
# Run all 5 chained stages (RTP -> UC -> DC -> Separation -> 1VD, HGM, ASA, Tilt)
python code/equivalent_layer/run_ceq.py \
    --dataset model5 \
    --pipeline pipeline_separation_derivatives.json

# Re-run only Tilt Angle after tuning mask_threshold_pct (reuses cached eq_residual layer)
python code/equivalent_layer/run_ceq.py \
    --dataset model5 --type mag --trans-config tilt_residual.json
```

Outputs for Step 5 are saved under `data/model5/eq_residual/transformations/` (`vd_residual/`, `hgm_residual/`, `asa_residual/`, `tilt_residual/`).

To compare the derivative filters along an East–West transect crossing the source center (`Y = 2000 m`):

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

### 4. Interpreting the Residual Derivative & Tilt Analysis Results

- **1st Vertical Derivative (1VD, `residual_vd`):** Produces a sharp positive peak ($\sim +1.0\text{ nT/m}$) centered directly over `[1800, 2200] × [1800, 2200] m` flanked by subtle negative lobes.
- **Horizontal Gradient Magnitude (HGM, `residual_hgm`):** Shows a local minimum right at the body center `(2000, 2000) m` surrounded by a high-gradient ring ($\sim 0.5\text{–}0.68\text{ nT/m}$) tracing the lateral prism walls.
- **Analytic Signal Amplitude (ASA, `residual_asa`):** Strictly positive ($\sim 1.0\text{ nT/m}$ peak) tightly centered over the shallow prism. Because ASA uses first spatial derivatives (high-pass filters), it exhibits slightly more background roughness than the undifferentiated residual field.
- **4-Panel Tilt Angle Analysis (`magnetic_tilt_angle.png`):**
  1. **Masked Tilt Angle (`ASA ≥ 25% peak`):** Unmasked Tilt Angle acts as an automatic gain control (AGC) ratio ($\operatorname{atan2}(\text{VDR}, \text{HGM})$), which amplifies low-amplitude background noise ripples to $\pm 90^\circ$. Setting `mask_threshold_pct = 25.0` strips away dispersed background noise streaks and cleanly isolates the central prism core ($+70^\circ\text{ to }+90^\circ$) bounded by the solid $0^\circ$ contour and dashed $\pm 45^\circ$ contours.
  2. **`residual + Tilt 0° Contour` & `ASA + Tilt 0° Contour`:** Both overlays confirm that the $0^\circ$ contour tightly wraps the central anomaly peak. On pole-reduced data (`residual`), both maps center over the body; on future datasets with remanence or non-RTP fields, ASA remains centered even when the raw anomaly shifts laterally.
  3. **Tilt-Depth along the $0^\circ$ Contour:** At `mask_threshold_pct = 25.0`, the isolated central $0^\circ$ ring yields a median depth-to-top of **$155.2\text{ m}$ (IQR: $130.5\text{–}180.3\text{ m}$, range $\sim 120\text{–}240\text{ m}$)** compared to the true prism top at $300\text{ m}$. This systematic underestimation is physically expected: the Tilt-Depth formula ($z_c = 1/|\nabla_h \theta_{\text{rad}}|$) assumes an idealized **2D semi-infinite vertical contact** (Structural Index $N = 0$), whereas `model5`'s shallow source is a **compact, finite-thickness 3D prism** ($400 \times 400 \times 300\text{ m}$) whose steeper horizontal Tilt gradient compresses the estimated depth. Comparing Tilt-Depth against **Euler Deconvolution** across different Structural Indices provides a direct check on source geometry.

---

## Practical Guidelines for Your Own Datasets

- **Grid spacing vs. target depth:** Keep grid spacing $\Delta x \lesssim z_{\text{top}} / 2$ over shallow targets to avoid peak damping under Tikhonov smoothing (compare `model4` at $200\text{ m}$ vs. `model5` at $100\text{ m}$).
- **Window padding:** Pad the survey area well beyond the expected deep-source footprint, especially near the magnetic equator where dipole lobes extend far laterally.
- **Solver selection:** Use `trf` (or `bvls` for $N \lesssim 1000$) with `discrepancy` for low-latitude RTP under induced magnetization; switch to `cholesky` + `l_curve` for pole-reduced continuations/derivatives, gravity data, or surveys with remanence.
- **Tuning Tilt masking:** Start around `mask_threshold_pct = 10.0` on multi-source surveys (to preserve weaker anomalies) and raise it to `20.0–25.0` when isolating strong targets in noisy backgrounds so Tilt-Depth medians are not biased by shallow noise ripples.
