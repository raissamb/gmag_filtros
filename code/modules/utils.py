"""
This module contains utility functions like plotting.
"""


# Imports
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from typing import Optional, Union, Any, Literal, List
import json
import verde as vd
import harmonica as hm
import modules.kernel as kn
from matplotlib.patches import Rectangle


############ I/O Functions

def resolve_dataset_file(dataset_dir: Path, filename: str) -> Path:
    """
    Resolves a file path relative to the dataset directory.
    Falls back to dataset_dir / 'input' / filename for backward compatibility.
    """
    direct_path = dataset_dir / filename
    if direct_path.exists():
        return direct_path
    input_path = dataset_dir / "input" / filename
    if input_path.exists():
        return input_path
    raise FileNotFoundError(
        f"Could not find '{filename}' in '{dataset_dir}' or '{dataset_dir / 'input'}'."
    )

def export_synthetic_data(
    model_name: str, 
    coords: tuple, 
    gz_noisy: np.ndarray, 
    tfa_noisy: np.ndarray,
    prisms: List[list], 
    densities: List[float], 
    intensities: List[float], 
    inc: float, 
    dec: float,
    DATA_FOLDER: Path,
):
    """Saves arrays to CSV files and generates the metadata and true source configs."""
    datapath = DATA_FOLDER / model_name / "input"
    datapath.mkdir(exist_ok=True, parents=True)
    
    easting, northing, upwards = coords
    header = "X,Y,Z,obs"
    
    print(f"Exporting data to {datapath}...")
    
    # Gravity export
    grav_array = np.column_stack((easting.ravel(), northing.ravel(), upwards.ravel(), gz_noisy.ravel()))
    np.savetxt(datapath / f"{model_name}_grav.csv", grav_array, delimiter=",", header=header, comments="", fmt="%.6f")
    
    # Magnetic export
    mag_array = np.column_stack((easting.ravel(), northing.ravel(), upwards.ravel(), tfa_noisy.ravel()))
    np.savetxt(datapath / f"{model_name}_mag.csv", mag_array, delimiter=",", header=header, comments="", fmt="%.6f")
    
    # Create True Source Config
    true_source_config = {
        "prisms": prisms,
        "densities": densities,
        "intensities": intensities,
        "inc": inc,
        "dec": dec
    }
    
    source_filepath = datapath / "true_source_config.json"
    with open(source_filepath, "w", encoding="utf-8") as f:
        json.dump(true_source_config, f, indent=4)
    print(f"True source config successfully saved to: {source_filepath}")
        
    return datapath


def export_survey_parameters(
    model_name: str,
    survey_type: Literal["grid", "scattered"],
    coords: tuple[np.ndarray, np.ndarray, np.ndarray],
    region: tuple[float, float, float, float],
    prisms: List[list],
    noise_percentage: float,
    seed: int,
    output_dir: Path,
    spacing: Optional[float] = None,
    base_clearance: Optional[float] = None,
    topography_type: Optional[str] = None,
) -> Path:
    """
    Saves survey geometry, noise, and source-coverage metrics to survey_parameters.json.
    """
    easting, northing, upwards = coords
    z_flat = np.asarray(upwards).ravel()

    nx: Optional[int] = None
    ny: Optional[int] = None
    if survey_type == "grid":
        if easting.ndim == 2:
            ny, nx = int(easting.shape[0]), int(easting.shape[1])
        else:
            nx = int(len(np.unique(easting)))
            ny = int(len(np.unique(northing)))

    coverage_metrics = count_points_over_sources(coords, prisms)

    survey_params: dict[str, Any] = {
        "model_name": model_name,
        "survey_type": survey_type,
        "region": list(region),
        "total_points": int(z_flat.size),
        "nx": nx,
        "ny": ny,
        "spacing": spacing,
        "base_clearance": base_clearance,
        "topography_type": topography_type,
        "z_min": round(float(np.min(z_flat)), 4),
        "z_max": round(float(np.max(z_flat)), 4),
        "z_mean": round(float(np.mean(z_flat)), 4),
        "noise_percentage": noise_percentage,
        "seed": seed,
        **coverage_metrics,
    }

    filepath = output_dir / "survey_parameters.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(survey_params, f, indent=4)

    print(f"Survey parameters saved to: {filepath}")
    return filepath


def find_read_json_file(main_dir: Path, pattern: str) -> dict:
    """
    Searches for a JSON file matching the pattern and returns its contents as a dictionary.
    Raises FileNotFoundError or ValueError if it fails, ensuring it never returns None.
    """
    matching_files = list(main_dir.rglob(pattern))

    if not matching_files:
        raise FileNotFoundError(f"No matching JSON file found for pattern: '{pattern}' in {main_dir}")
    
    # Take the first matching file found
    target_file = matching_files[0]
    print(f"Found file: {target_file}")
    
    # Open and read the JSON content
    try:
        data = json.loads(target_file.read_text(encoding='utf-8'))
        print("Successfully read JSON data")
        return data
        
    except json.JSONDecodeError as e:
        raise ValueError(f"Error: The file {target_file} is not a valid JSON document.\n{e}")
    except Exception as e:
        raise RuntimeError(f"An unexpected error occurred while reading {target_file}: {e}")




####### Synthetic data creation

def build_observation_grid(region: tuple, spacing: float, height: float):
    """Generates the 3D coordinate arrays for the survey using Verde."""
    print(f"Building grid over region {region} with spacing {spacing}m...")
    coordinates = vd.grid_coordinates(region, spacing=spacing, extra_coords=height)
    return coordinates


def build_scattered_observation_surface(region: tuple, n_points: int, base_height: float, seed: int):
    """Generates true random scattered coordinates and a draped observation surface."""
    print(f"Generating {n_points} scattered observation points...")
    rng = np.random.default_rng(seed)
    
    # 1. Generate continuous random X and Y coordinates
    easting = rng.uniform(region[0], region[1], size=n_points)
    northing = rng.uniform(region[2], region[3], size=n_points)
    
    # 2. Create a draped observation surface (simulating varying topography)
    # Adds a synthetic rolling hill effect to the base clearance height
    topo_variation = 50.0 * np.sin(easting / 600.0) + 30.0 * np.cos(northing / 400.0)
    upwards = base_height + topo_variation
    
    return (easting, northing, upwards)


def generate_synthetic_fields(
    coords: tuple, 
    prisms: List[list], 
    densities: List[float], 
    intensities: List[float], 
    inc: float, 
    dec: float
):
    """Computes gravity and magnetic fields for N prisms using Harmonica."""
    print(f"Computing forward models for {len(prisms)} prisms...")
    
    # Calculate Gravity (g_z)
    # Harmonica accepts lists of prisms and lists of densities directly
    gz = hm.prism_gravity(coords, prisms, density=densities, field="g_z")
    
    # Calculate Magnetic (TFA)
    mag_e = []
    mag_n = []
    mag_u = []
    
    # Build component arrays across all prisms
    for intensity in intensities:
        cosine_dir = kn.get_direction_cosines_enu(inc, dec)
        vector = kn.get_magnetization_vector_enu(intensity, cosine_dir)
        mag_e.append(vector[0])
        mag_n.append(vector[1])
        mag_u.append(vector[2])
    
    # Harmonica expects a tuple of 1D arrays for multiple varying magnetizations
    mag_vectors = (np.array(mag_e), np.array(mag_n), np.array(mag_u))
    
    b_e, b_n, b_u = hm.prism_magnetic(coords, prisms, magnetization=mag_vectors, field="b")
    tfa = hm.total_field_anomaly([b_e, b_n, b_u], inc, dec)
    
    return gz, tfa



def add_gaussian_noise(field: np.ndarray,
                       noise_percentage: float,
                       seed: int) -> np.ndarray:
    """
    Function to create and add noise to a given field.

    Parameters
    ----------
    field : np.ndarray
        Input field.
    noise_percentage : float
        Noise percentage to setup noise amplitude in relation to maximum value of input field.
    seed : int
        Integer to start seed.

    Returns
    -------
    noisy_field : np.ndarray
        Field with noise.
    noise : np.ndarray
        Noise sequence.
    sigma : float
        Parameter to define noise scale.

    """
    rng = np.random.default_rng(seed)
    max_amplitude = np.max(np.abs(field))
    sigma = (noise_percentage / 100.0) * max_amplitude
    noise = rng.normal(loc=0.0, scale=sigma, size=field.shape)
    noisy_field = field + noise

    return noisy_field


########### PLOTS


def plot_field_contourf(xcoords: np.ndarray, 
                        ycoords: np.ndarray,
                        field: np.ndarray,
                        title: str,
                        xlabel: str,
                        ylabel: str,
                        unit: str,
                        figname: Union[str, Path],
                        levels: Optional[Union[list, np.ndarray, int]] = None,
                        cmap: str = "viridis",
                        show: bool = False) -> None:
    """
    Function to plot field data.

    Parameters
    ----------
    xcoords : np.ndarray
        2D array containing the coordinates in the X axis, Cartesian System.
    ycoords : np.ndarray
        2D array containing the coordinates in the Y axis, Cartesian System.
    field : np.ndarray
        2D array of the field data to be plotted.
    title : str
        Plot title.
    xlabel : str
        Label for the X axis.
    ylabel : str
        Label for the Y axis.
    unit : str
        Unit label for the colorbar.
    figname : str | Path
        Filename or Path object to save the figure.
    levels : list | np.ndarray | int | None, optional
        Determines the number and positions of the contour lines / regions.
        If None, matplotlib automatically determines the levels.
    cmap : str, optional
        Colormap to use (default is 'viridis').
    show : bool, optional
        If True, displays the figure. If False, closes the figure to save memory (default is False).
    """

    fig = plt.figure()    
    # Explicitly type the dictionary to accept mixed value types
    contour_kwargs: dict[str, Any] = {"cmap": cmap}
    
    # Bundle keyword arguments to handle optional custom levels
    if levels is not None:
        contour_kwargs["levels"] = levels
        contour_kwargs["extend"] = "both"
        
    plt.contourf(xcoords, ycoords, field, **contour_kwargs)
    
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.gca().set_aspect("equal")
    plt.colorbar(label=unit)
    
    fig.savefig(figname, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)



def plot_scattered_data(
    xcoords: np.ndarray, 
    ycoords: np.ndarray, 
    data: np.ndarray, 
    title: str, 
    xlabel: str, 
    ylabel: str, 
    unit: str, 
    figname: Union[str, Path], 
    cmap: str = "viridis", 
    point_size: float = 15.0,
    show: bool = False
) -> None:
    """
    Plots irregularly spaced (scattered) field data.

    Parameters
    ----------
    xcoords, ycoords : np.ndarray
        1D arrays of observation coordinates.
    data : np.ndarray
        1D array of the field data (e.g., TFA, gz, or elevation).
    title, xlabel, ylabel, unit : str
        Plot labels.
    figname : str | Path
        Output file path.
    cmap : str, optional
        Colormap (default is "viridis").
    point_size : float, optional
        Size of the scatter markers (default is 15.0).
    show : bool, optional
        Whether to display the plot interactively.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Use scatter instead of contourf for unstructured 1D data
    sc = ax.scatter(xcoords, ycoords, c=data, cmap=cmap, s=point_size, edgecolor='none')
    
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    
    # Lock aspect ratio to map coordinates correctly
    ax.set_aspect("equal")
    
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(unit)
    
    fig.savefig(figname, dpi=300, bbox_inches="tight")
    print(f"Scatter plot saved to: {figname}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)



def plot_scattered_surface_3d(
    xcoords: np.ndarray,
    ycoords: np.ndarray,
    zcoords: np.ndarray,
    title: str,
    figname: Union[str, Path],
    cmap: str = "terrain",
    elev: float = 30.0,
    azim: float = -60.0,
    show: bool = False
) -> None:
    """
    Plots a 3D topographic surface from scattered (x, y, z) coordinates 
    using Delaunay triangulation.

    Parameters
    ----------
    xcoords, ycoords, zcoords : np.ndarray
        1D arrays of the scattered observation coordinates.
    title : str
        Plot title.
    figname : str | Path
        Output file path.
    cmap : str, optional
        Colormap (default is "terrain").
    elev, azim : float, optional
        Camera elevation and azimuth angles.
    show : bool, optional
        Whether to display the plot interactively.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # plot_trisurf automatically triangulates the scattered 1D arrays into a 3D surface
    surf = ax.plot_trisurf(
        xcoords, ycoords, zcoords, 
        cmap=cmap, 
        linewidth=0.2, 
        edgecolor='grey',
        alpha=0.9
    )
    
    ax.set_title(title)
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_zlabel("Observation Height (m)")
    
    # Add a colorbar scaled to the surface heights
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=12, label="Height (m)")
    
    ax.view_init(elev=elev, azim=azim)
    
    fig.savefig(figname, dpi=300, bbox_inches="tight")
    print(f"3D Surface plot saved to: {figname}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_transformation_results(
    xcoord: np.ndarray, 
    ycoord: np.ndarray,
    original: np.ndarray, 
    transformed: np.ndarray,
    transformation_name: str, 
    figname: str | Path, 
    transformation_label: str,
    show: bool = False
):
    """
    Plots Original vs. Transformed data and their difference with consistent scaling.

    Parameters
    ----------
    xcoord, ycoord : np.ndarray
        Coordinates for the grid (usually meshgrid or 2D reshaped array).
    original : np.ndarray
        Original observed data grid.
    transformed : np.ndarray
        Transformed (e.g., Upward Continued) data grid.
    modelname : str
        Name of the model for the overarching title.
    figname : str or Path
        Path to save the figure.
    transformation_label : str
        Label for the transformation plot (e.g., 'Upward Cont. (500m)').
    show : bool
        Whether to display the plot window.
    """

    # 1. Calculate Difference
    difference = original - transformed

    # 2. Determine Global Scales for Original/Transformed
    # Sharing the scale accurately visualizes signal attenuation or amplification
    global_min = min(np.min(original), np.min(transformed))
    global_max = max(np.max(original), np.max(transformed))
    levels = np.linspace(global_min, global_max, 21)

    # 3. Setup Figure (1 row, 3 columns)
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(16, 5), constrained_layout=True)

    # --- Plot 1: Original Data ---
    c1 = ax1.contourf(xcoord, ycoord, original, levels=levels, cmap='jet',
                      vmin=global_min, vmax=global_max)
    fig.colorbar(c1, ax=ax1, label='nT', orientation='vertical')
    ax1.set_title('Original Data')
    ax1.set_xlabel('Easting (m)')
    ax1.set_ylabel('Northing (m)')

    # --- Plot 2: Transformed Data ---
    c2 = ax2.contourf(xcoord, ycoord, transformed, levels=levels, cmap='jet',
                      vmin=global_min, vmax=global_max)
    fig.colorbar(c2, ax=ax2, label='nT', orientation='vertical')
    ax2.set_title(f'Transformed\n{transformation_label}')
    ax2.set_xlabel('Easting (m)')

    # --- Plot 3: Difference (Original - Transformed) ---
    # Diverging colormap centered on 0
    diff_abs_max = np.max(np.abs(difference))
    c3 = ax3.contourf(xcoord, ycoord, difference, cmap='seismic',
                      levels=21, vmin=-diff_abs_max, vmax=diff_abs_max)
    fig.colorbar(c3, ax=ax3, label='Difference (nT)', orientation='vertical')
    ax3.set_title('Difference (Original - Transformed)')
    ax3.set_xlabel('Easting (m)')

    # Main Title
    fig.suptitle(f'Transformation Results: {transformation_name}', fontsize=16, fontweight='bold')

    # Save
    fig.savefig(figname, dpi=300, bbox_inches="tight")
    print(f"Transformation plot saved to: {figname}")

    # Memory Management
    if show:
        plt.show()
    else:
        plt.close(fig)


def compare_eq_layer_results(
    xcoord, ycoord,
    obs, predicted,
    modelname, figname, reg,
    show=False
):
    """
    Plots Target vs. Predicted data and the Residuals with consistent scaling.

    Parameters
    ----------
    xcoord, ycoord : np.ndarray
        Coordinates for the grid (usually meshgrid).
    obs : np.ndarray
        Observed data grid.
    predicted : np.ndarray
        Predicted (Calculated) data grid.
    modelname : str
        Name of the model for the title.
    rmse : float
        Root Mean Square Error value.
    figname : str or Path
        Path to save the figure.
    reg : float or str
        Regularization parameter value.
    show : bool
        Whether to display the plot window.
    """

    # 1. Calculate Residuals
    residual = obs - predicted
    rmse = calculate_rmse(obs, predicted)

    # 2. Determine Global Scales for Obs/Pred
    # This ensures "Yellow" means the same nT value in both plots.
    global_min = min(np.min(obs), np.min(predicted))
    global_max = max(np.max(obs), np.max(predicted))
    # 21 levels for smooth contour
    levels = np.linspace(global_min, global_max, 21)

    # 3. Setup Figure (1 row, 3 columns)
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(16, 5), constrained_layout=True)

    # --- Plot 1: Observed ---
    # We use 'vmin' and 'vmax' to lock the scale
    c1 = ax1.contourf(xcoord, ycoord, obs, levels=levels, cmap='jet',
                      vmin=global_min, vmax=global_max)
    fig.colorbar(c1, ax=ax1, label='nT', orientation='vertical')
    ax1.set_title('Input Data')
    ax1.set_xlabel('Easting (m)')
    ax1.set_ylabel('Northing (m)')

    # --- Plot 2: Predicted ---
    # Must use same levels and cmap as Observed!
    c2 = ax2.contourf(xcoord, ycoord, predicted, levels=levels, cmap='jet',
                      vmin=global_min, vmax=global_max)
    fig.colorbar(c2, ax=ax2, label='nT', orientation='vertical')
    ax2.set_title(f'Predicted \nReg: {reg}')
    ax2.set_xlabel('Easting (m)')
    # Y-label optional here to save space

    # --- Plot 3: Residuals (Obs - Pred) ---
    #
    # Residuals usually center on 0, so we use a DIVERGING colormap (blue-white-red).
    # We create a symmetric scale centered on 0.
    res_abs_max = np.max(np.abs(residual))
    c3 = ax3.contourf(xcoord, ycoord, residual, cmap='seismic',
                      levels=21, vmin=-res_abs_max, vmax=res_abs_max)
    fig.colorbar(c3, ax=ax3, label='Residual (nT)', orientation='vertical')
    ax3.set_title(f'Residuals (Obs - Pred)\nRMSE: {rmse:.4f}')
    ax3.set_xlabel('Easting (m)')

    # Main Title
    fig.suptitle(f'Inversion Results: {
                 modelname}', fontsize=16, fontweight='bold')

    # Save
    fig.savefig(figname, dpi=300, bbox_inches="tight")
    print(f"Comparison plot saved to: {figname}")

    # Memory Management
    if show:
        plt.show()
    else:
        plt.close(fig)


def calculate_rmse(targets, predictions):
    """
    Calculates RMSE using NumPy.

    Args:
        predictions (np.array): Array of predicted values.
        targets (np.array): Array of actual (observed) values.

    Returns:
        float: The Root Mean Square Error.
    """
    return np.sqrt(np.mean((predictions - targets) ** 2))



def plot_matrix(
    matrix: np.ndarray,
    title: str,
    figname: Union[str, Path],
    show: bool = False,
    origin: Literal['upper', 'lower'] = 'lower',  # FIXED: Restricts strings to exact valid types
    cmap: str = 'viridis'
) -> None:
    """
    Plots a matrix as a heatmap and saves it to a file.

    This function uses the Object-Oriented Matplotlib API for better control
    and memory management.

    Parameters
    ----------
    matrix : np.ndarray
        Input matrix to be plotted.
    title : str
        Title for the figure.
    figname : str or Path
        Output path for the saved figure.
    show : bool, optional
        If True, displays the plot. If False, just saves it. Default is False.
    origin : {'lower', 'upper'}, optional
        'lower' (default) places (0,0) at bottom-left (Cartesian/Map).
        'upper' places (0,0) at top-left (Matrix standard).
    cmap : str, optional
        Colormap to use. Default is 'viridis'.

    Returns
    -------
    None
    """
    # 1. Use Object-Oriented API (Safer)
    fig, ax = plt.subplots(figsize=(8, 6))

    # 2. Plot data - Pylance is completely happy now because the literal sets match perfectly!
    im = ax.imshow(matrix, cmap=cmap, origin=origin, aspect='auto')

    # 3. Add Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Value')

    # 4. Labels and Title
    ax.set_title(f'{title}\nShape: {matrix.shape}')
    ax.set_xlabel('Column Index')
    ax.set_ylabel('Row Index')

    # 5. Save the figure
    save_path = Path(figname)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Figure saved to: {save_path}")

    # 6. Handling Display vs. Memory
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_physical_property_distribution_matrix(easting: np.ndarray, 
                              northing: np.ndarray, 
                              p_est: np.ndarray, 
                              title: str,
                              figname: Union[str, Path],
                              cmap: str = "turbo") -> None:
    """
    Reshapes a 1D estimated parameter vector into a 2D matrix and plots 
    the discrete physical property distribution of the equivalent layer.
    """
    # 1. Determine the grid dimensions dynamically
    nx = len(np.unique(easting))
    ny = len(np.unique(northing))
    
    # 2. Reshape the 1D arrays into 2D spatial matrices
    X = easting.reshape((ny, nx))
    Y = northing.reshape((ny, nx))
    P = p_est.reshape((ny, nx))
    
    # 3. Generate the plot
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # pcolormesh visually represents the discrete blocks (prisms) perfectly
    pc = ax.pcolormesh(X, Y, P, cmap=cmap, shading="nearest")
    
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    fig.colorbar(pc, label="Magnetization (A/m)")
    
    fig.savefig(figname, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_prisms_3d(
    prisms: Union[list, tuple, np.ndarray],
    figname: Union[str, Path],
    title: str = "Synthetic Source Model",
    region_bounds: Optional[tuple] = None,
    z_bounds: Optional[tuple] = None,
    elev: float = 20,
    azim: float = -60,  # Changed default to -60 for a better standard view
    show: bool = False
) -> None:
    """
    Plots one or multiple 3D rectangular prisms.

    Parameters
    ----------
    prisms : list, tuple, or np.ndarray
        A single prism defined as [west, east, south, north, bottom, top]
        OR a list of prisms e.g., [[W, E, S, N, B, T], [W, E, S, N, B, T]].
    figname : str | Path
        Filename or Path object to save the figure.
    title : str
        Plot title.
    region_bounds : tuple, optional
        Tuple defining the lateral limits of the plot (West, East, South, North). 
        If None, the plot focuses tightly around the source.
    z_bounds : tuple, optional
        Tuple defining the vertical limits (Bottom, Top).
        If None, auto-scales to the source.
    show : bool, optional
        If True, displays the figure. If False, closes the figure to save memory (default is False).
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Check if the input is a single prism (1D) or a list of prisms (2D)
    prisms_array = np.atleast_2d(prisms)

    for p in prisms_array:
        west, east, south, north, bottom, top = p
        
        # Define the 8 vertices of the prism
        x = [west, east, east, west, west, east, east, west]
        y = [south, south, north, north, south, south, north, north]
        z = [bottom, bottom, bottom, bottom, top, top, top, top]
        
        # Define the edges that connect the vertices to form a box
        edges = [
            [0, 1], [1, 2], [2, 3], [3, 0], # Bottom face
            [4, 5], [5, 6], [6, 7], [7, 4], # Top face
            [0, 4], [1, 5], [2, 6], [3, 7]  # Vertical pillars
        ]
        
        # Plot each edge
        for edge in edges:
            ax.plot(
                [x[edge[0]], x[edge[1]]], 
                [y[edge[0]], y[edge[1]]], 
                [z[edge[0]], z[edge[1]]], 
                color='red', linewidth=1.5
            )

    ax.set_title(title)
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_zlabel("Depth / Upwards (m)")
    
    # Apply optional axis limits if provided
    if region_bounds is not None:
        ax.set_xlim(region_bounds[0], region_bounds[1])
        ax.set_ylim(region_bounds[2], region_bounds[3])
        
    if z_bounds is not None:
        ax.set_zlim(z_bounds[0], z_bounds[1])
    
    # Adjust viewing angle for better 3D perspective
    ax.view_init(elev=elev, azim=azim)
    
    # Save and handle display
    fig.savefig(figname, dpi=300, bbox_inches="tight")
    print(f"3D Prism plot saved to: {figname}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)


def count_points_over_sources(
    coords: tuple[np.ndarray, np.ndarray, np.ndarray],
    prisms: List[list]
) -> dict[str, Any]:
    """
    Counts how many observation points fall within the horizontal footprint
    [west, east, south, north] of each prism and across all prisms combined.
    """
    x = np.asarray(coords[0]).ravel()
    y = np.asarray(coords[1]).ravel()
    total_points = int(x.size)

    points_per_prism: List[int] = []
    any_source_mask = np.zeros(total_points, dtype=bool)

    for prism in prisms:
        west, east, south, north = prism[0], prism[1], prism[2], prism[3]
        mask = (x >= west) & (x <= east) & (y >= south) & (y <= north)
        points_per_prism.append(int(np.sum(mask)))
        any_source_mask |= mask

    unique_over_sources = int(np.sum(any_source_mask))
    pct_over_sources = round((unique_over_sources / total_points) * 100.0, 2) if total_points > 0 else 0.0

    return {
        "points_over_each_prism": points_per_prism,
        "total_unique_points_over_sources": unique_over_sources,
        "percentage_points_over_sources": pct_over_sources,
    }





def plot_source_footprint_and_points(
    coords: tuple[np.ndarray, np.ndarray, np.ndarray],
    prisms: List[list],
    figname: Union[str, Path],
    title: str = "Observation Points Over Source Footprints",
    region_bounds: Optional[tuple[float, float, float, float]] = None,
    point_size: float = 12.0,
    show: bool = False,
) -> None:
    """
    2D plan view showing observation points colored by whether they fall over
    any prism footprint, with dashed rectangles outlining each prism.
    """
    x = np.asarray(coords[0]).ravel()
    y = np.asarray(coords[1]).ravel()

    any_source_mask = np.zeros(x.size, dtype=bool)
    for prism in prisms:
        west, east, south, north = prism[0], prism[1], prism[2], prism[3]
        any_source_mask |= (x >= west) & (x <= east) & (y >= south) & (y <= north)

    fig, ax = plt.subplots(figsize=(8, 7))

    # Points outside sources
    ax.scatter(
        x[~any_source_mask], y[~any_source_mask],
        s=point_size, color="steelblue", alpha=0.45, edgecolor="none",
        label=f"Outside sources ({int(np.sum(~any_source_mask))})"
    )
    # Points over sources
    ax.scatter(
        x[any_source_mask], y[any_source_mask],
        s=point_size * 1.3, color="crimson", alpha=0.9, edgecolor="none",
        label=f"Over sources ({int(np.sum(any_source_mask))})"
    )

    # Draw prism footprints
    for idx, prism in enumerate(prisms, start=1):
        west, east, south, north = prism[0], prism[1], prism[2], prism[3]
        rect = Rectangle(
            (west, south), east - west, north - south,
            linewidth=2.0, edgecolor="black", facecolor="none", linestyle="--"
        )
        ax.add_patch(rect)
        ax.text(
            west + 0.02 * (east - west), north - 0.05 * (north - south),
            f"P{idx}", color="black", fontsize=9, fontweight="bold",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7, edgecolor="none")
        )

    if region_bounds is not None:
        ax.set_xlim(region_bounds[0], region_bounds[1])
        ax.set_ylim(region_bounds[2], region_bounds[3])

    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.legend(loc="upper right", framealpha=0.9)

    fig.savefig(figname, dpi=300, bbox_inches="tight")
    print(f"Source footprint plot saved to: {figname}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_prisms_and_surface_3d(
    coords: tuple[np.ndarray, np.ndarray, np.ndarray],
    prisms: Union[list, tuple, np.ndarray],
    figname: Union[str, Path],
    title: str = "3D Sources and Observation Surface",
    region_bounds: Optional[tuple[float, float, float, float]] = None,
    z_bounds: Optional[tuple[float, float]] = None,
    cmap: str = "terrain",
    elev: float = 20.0,
    azim: float = -60.0,
    show: bool = False,
) -> None:
    """
    Plots 3D rectangular prisms together with the observation surface (grid or scattered).
    """
    easting, northing, upwards = coords
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # 1. Plot observation surface (translucent so prisms remain visible underneath)
    if easting.ndim == 2:
        surf = ax.plot_surface(
            easting, northing, upwards,
            cmap=cmap, alpha=0.45, linewidth=0.2, edgecolor="grey"
        )
    else:
        surf = ax.plot_trisurf(
            easting, northing, upwards,
            cmap=cmap, alpha=0.45, linewidth=0.2, edgecolor="grey"
        )
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=12, label="Obs. Height (m)")

    # 2. Plot prism wireframes
    prisms_array = np.atleast_2d(prisms)
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ]
    for p in prisms_array:
        west, east, south, north, bottom, top = p
        x = [west, east, east, west, west, east, east, west]
        y = [south, south, north, north, south, south, north, north]
        z = [bottom, bottom, bottom, bottom, top, top, top, top]
        for edge in edges:
            ax.plot(
                [x[edge[0]], x[edge[1]]],
                [y[edge[0]], y[edge[1]]],
                [z[edge[0]], z[edge[1]]],
                color="red", linewidth=1.5
            )

    ax.set_title(title)
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_zlabel("Elevation / Depth (m)")

    if region_bounds is not None:
        ax.set_xlim(region_bounds[0], region_bounds[1])
        ax.set_ylim(region_bounds[2], region_bounds[3])
    if z_bounds is not None:
        ax.set_zlim(z_bounds[0], z_bounds[1])

    ax.view_init(elev=elev, azim=azim)

    fig.savefig(figname, dpi=300, bbox_inches="tight")
    print(f"Combined 3D plot saved to: {figname}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_experiment_summary_slide(
    model_name: str,
    survey_type: Literal["grid", "scattered"],
    coords: tuple[np.ndarray, np.ndarray, np.ndarray],
    tfa: np.ndarray,
    gz: np.ndarray,
    prisms: List[list],
    inc: float,
    dec: float,
    noise_percentage: float,
    figname: Union[str, Path],
    region_bounds: Optional[tuple[float, float, float, float]] = None,
    z_bounds: Optional[tuple[float, float]] = None,
    elev: float = 20.0,
    azim: float = -60.0,
    point_size: float = 10.0,
    show: bool = False,
) -> None:
    """
    Generates a 16:9 2x2 summary figure of the synthetic experiment setup
    suitable for presentation slides.
    """
    easting, northing, upwards = coords
    is_grid = easting.ndim == 2

    coverage = count_points_over_sources(coords, prisms)
    total_pts = int(np.asarray(easting).size)
    over_pts = coverage["total_unique_points_over_sources"]
    over_pct = coverage["percentage_points_over_sources"]

    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)

    ax_tfa = fig.add_subplot(gs[0, 0])
    ax_gz = fig.add_subplot(gs[0, 1])
    ax_fp = fig.add_subplot(gs[1, 0])
    ax_3d = fig.add_subplot(gs[1, 1], projection="3d")

    # --- Panel 1: TFA ---
    if is_grid:
        im_tfa = ax_tfa.contourf(easting, northing, tfa, cmap="viridis")
    else:
        im_tfa = ax_tfa.scatter(
            easting, northing, c=tfa, cmap="viridis", s=point_size, edgecolor="none"
        )
    ax_tfa.set_title("Total Field Anomaly (TFA)")
    ax_tfa.set_xlabel("Easting (m)")
    ax_tfa.set_ylabel("Northing (m)")
    ax_tfa.set_aspect("equal")
    fig.colorbar(im_tfa, ax=ax_tfa, label="nT")

    # --- Panel 2: g_z ---
    if is_grid:
        im_gz = ax_gz.contourf(easting, northing, gz, cmap="viridis")
    else:
        im_gz = ax_gz.scatter(
            easting, northing, c=gz, cmap="viridis", s=point_size, edgecolor="none"
        )
    ax_gz.set_title("Vertical Gravity Component ($g_z$)")
    ax_gz.set_xlabel("Easting (m)")
    ax_gz.set_ylabel("Northing (m)")
    ax_gz.set_aspect("equal")
    fig.colorbar(im_gz, ax=ax_gz, label="mGal")

    # --- Panel 3: 2D Source Footprints & Sampling ---
    x_flat = np.asarray(easting).ravel()
    y_flat = np.asarray(northing).ravel()
    any_source_mask = np.zeros(x_flat.size, dtype=bool)
    for prism in prisms:
        west, east, south, north = prism[0], prism[1], prism[2], prism[3]
        any_source_mask |= (x_flat >= west) & (x_flat <= east) & (y_flat >= south) & (y_flat <= north)

    ax_fp.scatter(
        x_flat[~any_source_mask], y_flat[~any_source_mask],
        s=point_size * 0.8, color="steelblue", alpha=0.4, edgecolor="none",
        label=f"Outside ({int(np.sum(~any_source_mask))})"
    )
    ax_fp.scatter(
        x_flat[any_source_mask], y_flat[any_source_mask],
        s=point_size * 1.1, color="crimson", alpha=0.9, edgecolor="none",
        label=f"Over sources ({over_pts})"
    )

    for idx, prism in enumerate(prisms, start=1):
        west, east, south, north = prism[0], prism[1], prism[2], prism[3]
        rect = Rectangle(
            (west, south), east - west, north - south,
            linewidth=1.8, edgecolor="black", facecolor="none", linestyle="--"
        )
        ax_fp.add_patch(rect)
        ax_fp.text(
            west + 0.02 * (east - west), north - 0.05 * (north - south),
            f"P{idx}", color="black", fontsize=8, fontweight="bold",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, edgecolor="none")
        )

    if region_bounds is not None:
        ax_fp.set_xlim(region_bounds[0], region_bounds[1])
        ax_fp.set_ylim(region_bounds[2], region_bounds[3])
    ax_fp.set_aspect("equal")
    ax_fp.set_title("Source Footprints & Observation Coverage")
    ax_fp.set_xlabel("Easting (m)")
    ax_fp.set_ylabel("Northing (m)")
    ax_fp.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # --- Panel 4: 3D Sources & Observation Surface ---
    if is_grid:
        surf = ax_3d.plot_surface(
            easting, northing, upwards,
            cmap="terrain", alpha=0.45, linewidth=0.2, edgecolor="grey"
        )
    else:
        surf = ax_3d.plot_trisurf(
            easting, northing, upwards,
            cmap="terrain", alpha=0.45, linewidth=0.2, edgecolor="grey"
        )
    fig.colorbar(surf, ax=ax_3d, shrink=0.6, aspect=12, label="Obs. Height (m)")

    prisms_array = np.atleast_2d(prisms)
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ]
    for p in prisms_array:
        west, east, south, north, bottom, top = p
        x = [west, east, east, west, west, east, east, west]
        y = [south, south, north, north, south, south, north, north]
        z = [bottom, bottom, bottom, bottom, top, top, top, top]
        for edge in edges:
            ax_3d.plot(
                [x[edge[0]], x[edge[1]]],
                [y[edge[0]], y[edge[1]]],
                [z[edge[0]], z[edge[1]]],
                color="red", linewidth=1.4
            )

    ax_3d.set_title("3D Sources & Observation Surface")
    ax_3d.set_xlabel("Easting (m)")
    ax_3d.set_ylabel("Northing (m)")
    ax_3d.set_zlabel("Elevation / Depth (m)")
    if region_bounds is not None:
        ax_3d.set_xlim(region_bounds[0], region_bounds[1])
        ax_3d.set_ylim(region_bounds[2], region_bounds[3])
    if z_bounds is not None:
        ax_3d.set_zlim(z_bounds[0], z_bounds[1])
    ax_3d.view_init(elev=elev, azim=azim)

    # --- Slide Header ---
    fig.suptitle(
        f"Synthetic Experiment Setup: {model_name}  |  "
        f"{survey_type.capitalize()} ({total_pts:,} pts, {over_pts:,} over sources / {over_pct:.1f}%)  |  "
        f"Noise: {noise_percentage:.1f}%  |  Inc: {inc:.1f}°, Dec: {dec:.1f}°",
        fontsize=13,
        fontweight="bold",
    )

    fig.savefig(figname, dpi=300, bbox_inches="tight")
    print(f"Slide summary figure saved to: {figname}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_tilt_analysis(
    xcoords: NDArray[np.float64],
    ycoords: NDArray[np.float64],
    input_field: NDArray[np.float64],
    asa_field: NDArray[np.float64],
    tilt_masked: NDArray[np.float64],
    degrees: bool,
    input_label: str,
    input_unit: str,
    asa_unit: str,
    figname: str | Path,
    mask_threshold_pct: float | None = None,
    tilt_depth_df: pd.DataFrame | None = None,
    show: bool = False,
) -> None:
    """Plots masked Tilt Angle, 0-deg contour overlays on input and ASA, and optional Tilt-Depth estimates."""
    tilt_unit = "deg" if degrees else "rad"
    limit = 90.0 if degrees else float(np.pi / 2.0)
    tilt_levels = np.linspace(-limit, limit, 19)
    quarter_angle = 45.0 if degrees else float(np.pi / 4.0)

    has_depth = tilt_depth_df is not None and not tilt_depth_df.empty
    finite_tilt = tilt_masked[np.isfinite(tilt_masked)]
    has_zero_crossing = (
        finite_tilt.size > 0
        and float(np.min(finite_tilt)) < 0.0
        and float(np.max(finite_tilt)) > 0.0
    )

    if has_depth:
        fig, axes_grid = plt.subplots(2, 2, figsize=(13, 11), constrained_layout=True)
        ax_tilt: Axes = axes_grid[0, 0]
        ax_in: Axes = axes_grid[0, 1]
        ax_asa: Axes = axes_grid[1, 0]
        ax_depth: Axes | None = axes_grid[1, 1]
    else:
        fig, axes_row = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
        ax_tilt = axes_row[0]
        ax_in = axes_row[1]
        ax_asa = axes_row[2]
        ax_depth = None

    # Panel 1: Masked Tilt Angle with 0-deg (and optional +/-45-deg) contours
    c_tilt = ax_tilt.contourf(
        xcoords, ycoords, tilt_masked, levels=tilt_levels, cmap="seismic", extend="both"
    )
    if has_zero_crossing:
        ax_tilt.contour(
            xcoords, ycoords, tilt_masked, levels=[0.0], colors="black", linewidths=1.8
        )
        if has_depth:
            ax_tilt.contour(
                xcoords,
                ycoords,
                tilt_masked,
                levels=[-quarter_angle, quarter_angle],
                colors="black",
                linewidths=1.0,
                linestyles="--",
            )
    fig.colorbar(c_tilt, ax=ax_tilt, label=tilt_unit)
    mask_note = (
        f" (ASA ≥ {mask_threshold_pct:.0f}% peak)"
        if mask_threshold_pct is not None and mask_threshold_pct > 0.0
        else ""
    )
    ax_tilt.set_title(f"Tilt Angle (TDR){mask_note}")
    ax_tilt.set_xlabel("Easting (m)")
    ax_tilt.set_ylabel("Northing (m)")
    ax_tilt.set_aspect("equal")

    # Panel 2: Input field + 0-deg Tilt contour overlay
    c_in = ax_in.contourf(xcoords, ycoords, input_field, levels=21, cmap="jet")
    if has_zero_crossing:
        ax_in.contour(
            xcoords, ycoords, tilt_masked, levels=[0.0], colors="black", linewidths=1.8
        )
    fig.colorbar(c_in, ax=ax_in, label=input_unit)
    ax_in.set_title(f"{input_label} + Tilt 0° Contour")
    ax_in.set_xlabel("Easting (m)")
    ax_in.set_ylabel("Northing (m)")
    ax_in.set_aspect("equal")

    # Panel 3: ASA + 0-deg Tilt contour overlay
    c_asa = ax_asa.contourf(xcoords, ycoords, asa_field, levels=21, cmap="jet")
    if has_zero_crossing:
        ax_asa.contour(
            xcoords, ycoords, tilt_masked, levels=[0.0], colors="white", linewidths=1.8
        )
    fig.colorbar(c_asa, ax=ax_asa, label=asa_unit)
    ax_asa.set_title("ASA + Tilt 0° Contour")
    ax_asa.set_xlabel("Easting (m)")
    ax_asa.set_ylabel("Northing (m)")
    ax_asa.set_aspect("equal")

    # Panel 4 (optional): Tilt-Depth estimates along 0-deg contour
    if ax_depth is not None and tilt_depth_df is not None:
        ax_depth.contourf(
            xcoords, ycoords, asa_field, levels=21, cmap="Greys", alpha=0.45
        )
        depths = tilt_depth_df["depth_to_top_m"].to_numpy(dtype=np.float64)
        p05, p50, p95 = np.percentile(depths, [5.0, 50.0, 95.0])
        p25, p75 = np.percentile(depths, [25.0, 75.0])
        sc = ax_depth.scatter(
            tilt_depth_df["X"].to_numpy(dtype=np.float64),
            tilt_depth_df["Y"].to_numpy(dtype=np.float64),
            c=depths,
            cmap="viridis_r",
            vmin=float(p05),
            vmax=float(p95) if p95 > p05 else float(p05 + 1.0),
            s=28,
            edgecolors="black",
            linewidths=0.3,
            zorder=5,
        )
        fig.colorbar(sc, ax=ax_depth, label="Estimated Depth to Top (m)")
        ax_depth.set_title(
            f"Tilt-Depth along 0° Contour\nMedian: {p50:.1f} m (IQR: {p25:.1f}–{p75:.1f} m)"
        )
        ax_depth.set_xlabel("Easting (m)")
        ax_depth.set_ylabel("Northing (m)")
        ax_depth.set_aspect("equal")

    fig.suptitle("Tilt Angle Analysis", fontsize=15, fontweight="bold")
    fig.savefig(Path(figname), dpi=300, bbox_inches="tight")
    print(f"Tilt analysis plot saved to: {figname}")

    if show:
        plt.show()
    else:
        plt.close(fig)