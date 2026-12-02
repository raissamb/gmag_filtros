"""
Module containing functions for forward calculation, inversion and transforming operations.

"""

# Import packages
import verde as vd
import harmonica as hm
import numpy as np
from numpy.typing import NDArray
import time
import scipy.sparse as sp
import pandas as pd
import tracemalloc
import time
from contourpy import LineType, contour_generator
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import lsq_linear
from typing import Optional


# Model Construction & Jacobian Assembly

def build_prism_layer(N:int, 
                      dx:float, 
                      dy:float, 
                      easting:np.ndarray, 
                      northing:np.ndarray, 
                      z_bottom: float, 
                      z_top:float) -> np.ndarray:
    """
    Constructs the boundaries of a layer of 3D prisms located directly 
    below each observation point.

    Parameters
    ----------
    N : int
        Number of prisms..
    dx : float
        Dimensions of the prisms in the East-West directions.
    dy : float
        Dimensions of the prisms in the North-South directions.
    easting : np.ndarray
        Coordinates of the observation points.
    northing : np.ndarray
        DCoordinates of the observation points.
    z_bottom : float
        The bottom depth boundaries for all prisms in the layer.
    z_top : float
        The top depth boundaries for all prisms in the layer.

    Returns
    -------
    np.ndarray
        An array of shape (N, 6) containing the bounds for each prism in the format [West, East, South, North, Bottom, Top].
    """

    # Construct the prism boundaries directly below each observation point
    prisms = np.zeros((N, 6))
    prisms[:, 0] = easting - dx / 2  # West
    prisms[:, 1] = easting + dx / 2  # East
    prisms[:, 2] = northing - dy / 2 # South
    prisms[:, 3] = northing + dy / 2 # North
    prisms[:, 4] = z_bottom          # Bottom
    prisms[:, 5] = z_top             # Top
    
    return prisms


def build_magnetic_jacobian_with_profiling(N: int, 
                                  easting: np.ndarray, 
                                  northing: np.ndarray, 
                                  upwards:np.ndarray, 
                                  prisms_layer: np.ndarray, 
                                  inc:float, 
                                  dec: float):
    """
    Assembles the dense sensitivity matrix (Jacobian) for magnetic 
    equivalent layer modeling and tracks the execution time and 
    peak memory consumption.

    Parameters
    ----------
    N : int
        Number of observation points and equivalent sources.
    easting : np.ndarray
        Observation coordinates.
    northing : np.ndarray
        Observation coordinates.
    upwards : np.ndarray
        Observation coordinates.
    prisms_layer : np.ndarray
        The boundaries of the equivalent layer prisms.
    inc : float
        Geomagnetic inclination.
    dec : float
        Geomagnetic  declination.

    Returns
    -------
    G : np.ndarray
        The dense N x N magnetic Jacobian matrix.
    assembly_time : float
        Time taken to build the matrix, in seconds.
    peak_ram_mb : float
        Peak memory allocated during assembly, in megabytes.
    """

    # # ---------------------------------------------------------
    # Assemble Jacobian Matrix G and Track Computational Cost
    # ---------------------------------------------------------
    tracemalloc.start()
    t0 = time.perf_counter()
    
    # Allocate the dense N x N Jacobian matrix
    G = np.empty((N, N), dtype=np.float64)
    obs_coords = (easting, northing, upwards)
    
    # Define unit magnetization (1 A/m) aligned with regional induction
    mag_e, mag_n, mag_u = hm.magnetic_angles_to_vec(1.0, inc, dec)
    unit_mag = (np.array([mag_e]), np.array([mag_n]), np.array([mag_u]))
    
    # Assemble G column-by-column:
    # Column j contains the TFA produced by the j-th prism at all observation points
    for j in range(N):
        # Compute the analytical field of the single j-th prism
        b_e, b_n, b_u = hm.prism_magnetic(
            obs_coords, 
            [prisms_layer[j]], 
            magnetization=unit_mag, 
            field="b"
        )
        # Project B-components to Total Field Anomaly (TFA)
        G[:, j] = hm.total_field_anomaly([b_e, b_n, b_u], inc, dec)
    
    t1 = time.perf_counter()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    assembly_time = t1 - t0
    peak_ram_mb = peak_mem / (1024 ** 2)
    
    print(f"Magnetic Jacobian G shape: {G.shape}")
    print(f"G Assembly Time: {assembly_time:.2f} s")
    print(f"Peak Memory Allocated: {peak_ram_mb:.2f} MB")
    
    return G, assembly_time, peak_ram_mb


def build_gravity_jacobian_with_profiling(N: int, 
                                          easting: np.ndarray, 
                                          northing: np.ndarray, 
                                          upwards: np.ndarray, 
                                          prisms_layer: np.ndarray):

    # ---------------------------------------------------------
    # Assemble Gravity Jacobian Matrix G and Track Computational Cost
    # ---------------------------------------------------------
    tracemalloc.start()
    t0 = time.perf_counter()
    
    # Allocate the dense N x N Jacobian matrix
    G = np.empty((N, N), dtype=np.float64)
    obs_coords = (easting, northing, upwards)
    
    # Assemble G column-by-column:
    # Column j contains the vertical gravitational acceleration (g_z) 
    # produced by the j-th prism at all observation points
    for j in range(N):
        # Compute the analytical gravity field of the single j-th prism
        # Using a unit density of 1.0 kg/m^3. The result is in mGal.
        g_z = hm.prism_gravity(
            obs_coords, 
            [prisms_layer[j]], 
            density=[1.0], 
            field="g_z"
        )
        G[:, j] = g_z
    
    t1 = time.perf_counter()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    assembly_time = t1 - t0
    peak_ram_mb = peak_mem / (1024 ** 2)
    
    print(f"Gravity Jacobian G shape: {G.shape}")
    print(f"G Assembly Time: {assembly_time:.2f} s")
    print(f"Peak Memory Allocated: {peak_ram_mb:.2f} MB")
    
    return G, assembly_time, peak_ram_mb


def find_all_connections(grid):
    """
    Loops through a grid and finds all unique, canonical neighbor pairs.

    A canonical pair is [smaller_value, larger_value, direction].
    This function depends on get_neighbors_with_directions().

    Args:
        grid (list of lists): The input grid of values.

    Returns:
        list: A list of all connection pairs, e.g., [[1, 2, 'LX'], [1, 4, 'LY'], ...]
    """
    all_connections = []
    n_rows, n_cols = len(grid), len(grid[0])

    for r in range(n_rows):
        for c in range(n_cols):
            # Get the VALUE of the source cell
            source_value = grid[r][c]

            # Get its neighbors (coordinates and directions)
            neighbor_coords, neighbor_dirs = get_neighbors_with_directions(
                grid, r, c)

            # Create a connection for each neighbor
            for (neighbor_r, neighbor_c), direction in zip(neighbor_coords, neighbor_dirs):

                # Get the VALUE of the neighbor cell
                neighbor_value = grid[neighbor_r][neighbor_c]

                # Create the canonical connection
                if source_value < neighbor_value:
                    connection = [source_value, neighbor_value, direction]
                else:
                    connection = [neighbor_value, source_value, direction]

                all_connections.append(connection)

    # We can even put the de-duplication step right in here!
    final_connections = remove_duplicate_sublists(all_connections)

    return final_connections



def get_neighbors_with_directions(grid, row, col, include_diagonals=False):
    """
    Finds the valid neighbors of a cell (row, col) in a grid and their directions.

    Args:
        grid (list of lists): The 2D grid.
        row (int): The row index of the cell.
        col (int): The column index of the cell.
        include_diagonals (bool): If True, includes diagonal neighbors.

    Returns:
        tuple: A tuple containing two lists:
            neighbors (list): A list of (row, col) tuples for each valid neighbor.
            neighbor_dirs (list): A list of strings (e.g., 'LX', 'LY') 
                                  corresponding to each neighbor.
    """
    rows, cols = len(grid), len(grid[0])
    neighbors = []
    neighbor_dirs = []

    # Define the directional offsets AND their string names
    # Suggestion: Consider more descriptive names like 'vertical' and 'horizontal'
    cardinal_dirs = [
        ((-1, 0), 'LY'),
        ((1, 0), 'LY'),
        ((0, -1), 'LX'),
        ((0, 1), 'LX')
    ]

    diagonal_dirs = [
        ((-1, -1), 'up-left'),
        ((-1, 1), 'up-right'),
        ((1, -1), 'down-left'),
        ((1, 1), 'down-right')
    ]

    directions = cardinal_dirs
    if include_diagonals:
        directions += diagonal_dirs

    for (d_row, d_col), direction_name in directions:
        new_row, new_col = row + d_row, col + d_col

        if 0 <= new_row < rows and 0 <= new_col < cols:
            neighbors.append((new_row, new_col))
            neighbor_dirs.append(direction_name)

    return neighbors, neighbor_dirs



def remove_duplicate_sublists(list_of_lists):
    """
    Removes duplicate sublists from a list of lists.
    This function is efficient and correct.
    """
    unique_sublists = []
    seen_tuples = set()

    for sublist in list_of_lists:
        # Convert to tuple to make it hashable for the set
        sublist_as_tuple = tuple(sublist)

        if sublist_as_tuple not in seen_tuples:
            seen_tuples.add(sublist_as_tuple)
            unique_sublists.append(sublist)

    return unique_sublists





def build_rtr_with_profiling(df_sub: pd.DataFrame, N: int, kn_module) -> tuple:
    """
    Builds the First-Order Tikhonov regularization matrix (RTR) 
    using neighbor connections, tracking time and peak memory.
    """
    tracemalloc.start()
    t0 = time.perf_counter()
    
    # 1. Sort to guarantee a strict spatial grid order (Row-major: Y then X)
    df_sorted = df_sub.sort_values(by=["Y", "X"]).reset_index(drop=True)
    nx = len(np.unique(df_sorted["X"].to_numpy()))
    ny = len(np.unique(df_sorted["Y"].to_numpy()))
    
    # 2. Map the 1D tags to the 2D grid
    tags_grid = np.arange(N).reshape((ny, nx)).tolist()
    connections = kn_module.find_all_connections(tags_grid)
    
    # 3. Assemble the sparse Graph Laplacian
    RTR = sp.lil_matrix((N, N), dtype=np.float64)
    for src, nbr, direction in connections:
        RTR[src, nbr] = -1.0
        RTR[nbr, src] = -1.0
        RTR[src, src] += 1.0
        RTR[nbr, nbr] += 1.0
        
    RTR = RTR.tocsr()
    
    t1 = time.perf_counter()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    assembly_time = t1 - t0
    peak_ram_mb = peak_mem / (1024 ** 2)
    
    print(f"RTR Assembly Time: {assembly_time:.4f} s")
    print(f"RTR Peak Memory: {peak_ram_mb:.2f} MB")
    
    return RTR, assembly_time, peak_ram_mb


def solve_system_cholesky(G: np.ndarray, RTR: sp.csr_matrix, d_obs: np.ndarray, mu: float) -> tuple:
    """
    Solves the regularized normal equations using Cholesky decomposition,
    tracking time and peak memory.
    """
    tracemalloc.start()
    t0 = time.perf_counter()
    
    # 1. Set up the Normal Equations: A * p = b
    # G.T @ G creates a dense matrix. We convert RTR to dense to sum them.
    A = (G.T @ G) + (mu * RTR.toarray())
    b = G.T @ d_obs
    
    # 2. Perform Cholesky Factorization and Solve
    # cho_factor returns the lower/upper triangular matrix, cho_solve computes the final vector
    c, lower = cho_factor(A, lower=True)
    p_tilde = cho_solve((c, lower), b)
    
    t1 = time.perf_counter()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    solve_time = t1 - t0
    peak_ram_mb = peak_mem / (1024 ** 2)
    
    print(f"Cholesky Solver Time: {solve_time:.2f} s")
    print(f"Solver Peak Memory: {peak_ram_mb:.2f} MB")
    
    return p_tilde, solve_time, peak_ram_mb



def run_tikhonov_l_curve_scan_ces(mat_g: np.ndarray, d: np.ndarray, mat_rtr, 
                                 reg_min: float, reg_max: float, steps: int) -> tuple[pd.DataFrame, dict, float, float]:
    """
    Sweeps a logarithmic range of regularization values to find the best parameter 
    via a fast vectorized L-curve maximum curvature sweep, tracking time and peak memory.
    """
    tracemalloc.start()
    t0 = time.perf_counter()

    reg_range = np.logspace(np.log10(reg_min), np.log10(reg_max), int(steps))
    
    # Pre-calculate normal equations products once
    mat_gtg = mat_g.T @ mat_g
    mat_gtd = mat_g.T @ d
    mat_rtr_dense = mat_rtr.toarray() if hasattr(mat_rtr, 'toarray') else mat_rtr
    
    records = []
    print(f"📐 Scanning CES L-curve across {len(reg_range)} regularization steps...")
    
    for mu in reg_range:
        mat_a = mat_gtg + (mu * mat_rtr_dense)
    
        try:
            c, lower = cho_factor(mat_a, lower=True)
            p_est = cho_solve((c, lower), mat_gtd)
        except np.linalg.LinAlgError:
            p_est = np.linalg.solve(mat_a, mat_gtd)
            
        pred_d = mat_g @ p_est
        residual_norm = np.linalg.norm(pred_d - d)
        model_norm = np.sqrt(float(p_est.T @ mat_rtr @ p_est))
        rmse = np.sqrt(np.mean((pred_d - d) ** 2))
        
        records.append({
            "reg_value": mu,
            "residual_norm": float(residual_norm),
            "model_norm": float(model_norm),
            "rmse": float(rmse),
            "p_est": p_est
        })
        
    df_metrics = pd.DataFrame(records)
    
    # Vectorized geometric maximum curvature extraction
    x = np.log10(df_metrics["residual_norm"].to_numpy())
    y = np.log10(df_metrics["model_norm"].to_numpy())
    p1 = np.array([x[0], y[0]])
    p2 = np.array([x[-1], y[-1]])
    
    coords = np.column_stack((x, y))
    vec_line = p2 - p1
    vec_points = p1 - coords
    
    cross_2d = (vec_line[0] * vec_points[:, 1]) - (vec_line[1] * vec_points[:, 0])
    distances = np.abs(cross_2d) / np.linalg.norm(vec_line)

    best_idx = np.argmax(distances)
    best_run = df_metrics.iloc[best_idx].to_dict()
    
    t1 = time.perf_counter()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    sweep_time = t1 - t0
    peak_ram_mb = peak_mem / (1024 ** 2)
    
    print(f"L-Curve Sweep Time: {sweep_time:.2f} s")
    print(f"L-Curve Peak Memory: {peak_ram_mb:.2f} MB")
    
    return df_metrics, best_run, sweep_time, peak_ram_mb



def get_direction_cosines_enu(inc: float, dec: float) -> np.ndarray:
    """
    Calculates direction cosines for an East-North-Up (ENU) coordinate system.

    Parameters
    ----------
    inc : float
        Inclination in degrees (positive DOWN towards the Earth's center).
    dec : float
        Declination in degrees (angle measured clockwise from true NORTH).

    Returns
    -------
    np.ndarray
        A 1D array of shape (3,) containing the unit vector components: 
        [u_east, u_north, u_up].
        
    Harmonica ENU orientation:
        Harmonica X is Easting, East component = cos(I) * sin(D)
        Harmonica Y is Northing, North component = cos(I) * cos(D)
        Harmonica Z is Up, Vertical component = -sin(I) (because I is positive down)
    """
    rinc = np.deg2rad(inc)
    rdec = np.deg2rad(dec)

    # Harmonica ENU system mapping alignment
    ux = np.cos(rinc) * np.sin(rdec)  # Easting component
    uy = np.cos(rinc) * np.cos(rdec)  # Northing component
    uz = -np.sin(rinc)                # Upward component (negative due to positive down inc)

    return np.array([ux, uy, uz])


def get_magnetization_vector_enu(intensity: float, cosine_dir: np.ndarray):
    # Conversion to Cartesian (ENU)
    # Z is Up, Inc is positive Down -> Mz = -sin(I)
    # cosine_dir[2] (get_direction_cosines_enu) is already -sin(I): it must
    # not be negated again, or the magnetization points up (sign fixed).
    mag_e = intensity * cosine_dir[0]
    mag_n = intensity * cosine_dir[1]
    mag_u = intensity * cosine_dir[2]
    magnetization = (mag_e, mag_n, mag_u)

    return magnetization



### TRANSFORMATIONS HERE

def _evaluate_layer_field(
    easting: NDArray[np.float64],
    northing: NDArray[np.float64],
    upwards: NDArray[np.float64],
    prisms_layer: NDArray[np.float64],
    p_est: NDArray[np.float64],
    data_type: str,
    incs: float | None = None,
    decs: float | None = None,
) -> NDArray[np.float64]:
    """Evaluates the equivalent layer forward field directly via Harmonica without assembling a dense Jacobian."""
    obs_coords = (easting, northing, upwards)
    if data_type in ["magnetic", "mag"]:
        if incs is None or decs is None:
            raise ValueError("Inclination and declination must be provided for magnetic data.")
        valid_incs = float(incs)
        valid_decs = float(decs)
        mag_vec = hm.magnetic_angles_to_vec(p_est, valid_incs, valid_decs)
        b_e, b_n, b_u = hm.prism_magnetic(
            obs_coords, prisms_layer, magnetization=mag_vec, field="b"
        )
        field = hm.total_field_anomaly([b_e, b_n, b_u], valid_incs, valid_decs)
    elif data_type in ["gravity", "grav"]:
        field = hm.prism_gravity(
            obs_coords, prisms_layer, density=p_est, field="g_z"
        )
    else:
        raise ValueError("Invalid data_type for transformation.")

    return np.asarray(field, dtype=np.float64)


def compute_continuation_transformation(
    N: int,
    easting: NDArray[np.float64],
    northing: NDArray[np.float64],
    upwards: NDArray[np.float64],
    prisms_layer: NDArray[np.float64],
    p_est: NDArray[np.float64],
    data_type: str,
    dz: float,
    incs: float | None = None,
    decs: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Computes the upward or downward continuation of the field directly from the equivalent layer."""
    tracemalloc.start()
    t0 = time.perf_counter()

    # Calculate the new observation heights
    new_upwards = np.asarray(upwards + dz, dtype=np.float64)

    print(f"Computing continuation (dz={dz}m)...")

    d_transformed = _evaluate_layer_field(
        easting, northing, new_upwards, prisms_layer, p_est, data_type, incs, decs
    )

    t1 = time.perf_counter()
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    trans_time = t1 - t0
    peak_ram_mb = peak_mem / (1024 ** 2)

    print(f"Transformation Time: {trans_time:.2f} s")
    print(f"Transformation Peak Memory: {peak_ram_mb:.2f} MB")

    return d_transformed, new_upwards


def compute_rtp_transformation(
    N: int,
    easting: NDArray[np.float64],
    northing: NDArray[np.float64],
    upwards: NDArray[np.float64],
    prisms_layer: NDArray[np.float64],
    p_est: NDArray[np.float64],
    data_type: str,
    inc_new: float,
    dec_new: float,
) -> NDArray[np.float64]:
    """Computes Reduction to the Pole (RTP) or directional transformation directly from the equivalent layer."""
    if data_type not in ["magnetic", "mag"]:
        raise ValueError("Reduction to the Pole is only applicable to magnetic data.")

    tracemalloc.start()
    t0 = time.perf_counter()

    print(f"Computing RTP (Inc={inc_new}, Dec={dec_new})...")

    # Evaluate the layer with the target angles at the original observation heights
    d_transformed = _evaluate_layer_field(
        easting, northing, upwards, prisms_layer, p_est, data_type, inc_new, dec_new
    )

    t1 = time.perf_counter()
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    trans_time = t1 - t0
    peak_ram_mb = peak_mem / (1024 ** 2)

    print(f"RTP Transformation Time: {trans_time:.2f} s")
    print(f"RTP Transformation Peak Memory: {peak_ram_mb:.2f} MB")

    return d_transformed



def compute_layer_ratio(
    p_mag: np.ndarray,
    p_grav: np.ndarray,
    prisms_mag: np.ndarray,
    prisms_grav: np.ndarray,
    threshold: float = 0.05
) -> np.ndarray:
    """
    Poisson ratio M/rho prism by prism, from two equivalent layers with the
    same prisms (Santos, 2019): one estimated from gravity data (density,
    kg/m^3) and one from magnetic data (magnetization, A/m).

    Poisson relation: T_pole = C (M/rho) dg_z/dz, with C = 1/(G * 1e3)
    in the units nT, mGal/m and A m^2/kg. If the sources are the same and
    M/rho is constant, the magnetic layer is the gravity layer times M/rho.

    Parameters
    ----------
    p_mag : np.ndarray
        Magnetization of each prism (A/m), magnetic layer.
    p_grav : np.ndarray
        Density of each prism (kg/m^3), gravity layer.
    prisms_mag, prisms_grav : np.ndarray
        Prism boundaries (N x 6) of each layer; they must be the same.
    threshold : float, optional
        The ratio is NaN where |p_grav| <= threshold * max(|p_grav|): where
        the density contrast is (almost) zero, the division has no meaning.
        Negative density contrasts are kept; with a negative magnetization
        contrast they give a positive M/rho, with a positive one a negative
        M/rho (a sign that the sources are not the same).

    Returns
    -------
    ratio : np.ndarray
        M/rho of each prism (A m^2/kg), NaN where undefined.
    """
    p_mag = np.asarray(p_mag, dtype=float)
    p_grav = np.asarray(p_grav, dtype=float)

    if p_mag.shape != p_grav.shape:
        raise ValueError("The two layers must have the same number of prisms.")
    if not np.allclose(prisms_mag, prisms_grav): # If the magnetic and gravity prisms are not approximately equal, execute the code block below.
        raise ValueError("The gravity and magnetic layers must have the same prisms "
                         "(same grid, z_top and z_bottom).")
    
    max_abs_grav = np.max(np.abs(p_grav))
    if max_abs_grav == 0.0:
        raise ValueError("The gravity layer is zero everywhere.")

    ratio = np.full(p_mag.shape, np.nan)
    # Divide only where |density| is not close to zero
    valid = np.abs(p_grav) > threshold * max_abs_grav
    ratio[valid] = p_mag[valid] / p_grav[valid]

    return ratio


def compute_horizontal_derivatives_transformation(
    N: int,
    easting: NDArray[np.float64],
    northing: NDArray[np.float64],
    upwards: NDArray[np.float64],
    prisms_layer: NDArray[np.float64],
    p_est: NDArray[np.float64],
    data_type: str,
    delta: float = 1.0,
    incs: float | None = None,
    decs: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Computes horizontal derivatives (df/dx, df/dy) using central finite differences
    evaluated directly from the equivalent layer.

    Parameters
    ----------
    N : int
        Number of observation points / equivalent sources.
    easting, northing, upwards : NDArray[np.float64]
        1D observation coordinates in meters (ENU system, upwards positive up).
    prisms_layer : NDArray[np.float64]
        Prism boundaries of shape (N, 6) as [West, East, South, North, Bottom, Top].
    p_est : NDArray[np.float64]
        Estimated equivalent-layer physical property vector (A/m or kg/m^3).
    data_type : str
        Field type: "magnetic"/"mag" or "gravity"/"grav".
    delta : float, optional
        Finite-difference step in meters (default is 1.0). Must be strictly positive.
    incs, decs : float | None, optional
        Geomagnetic inclination and declination in degrees (required for magnetic data).

    Returns
    -------
    d_dx, d_dy : tuple[NDArray[np.float64], NDArray[np.float64]]
        First horizontal derivatives along Easting and Northing (nT/m or mGal/m).

    Notes
    -----
    **Batched forward-evaluation optimization:**
    Because ``p_est`` is already known from the inversion stage, evaluating the
    derivatives does not require assembling dense ``N x N`` Jacobians. Instead,
    the four shifted observation coordinate sets—``(x + delta, y, z)``,
    ``(x - delta, y, z)``, ``(x, y + delta, z)``, and ``(x, y - delta, z)``—are
    concatenated into a single length-``4N`` coordinate batch while keeping the
    ``N`` prisms and ``p_est`` untouched. Harmonica evaluates all ``4N`` points
    in one parallel Numba/Choclo pass, avoiding ``O(N^2)`` Jacobian allocations
    and paying prism validation, null-prism filtering, and thread-launch overhead
    only once instead of four times. The resulting vector is then sliced into
    four length-``N`` blocks to compute ``(d_x+ - d_x-) / (2 * delta)`` and
    ``(d_y+ - d_y-) / (2 * delta)``.
    """
    if delta <= 0.0:
        raise ValueError("delta must be strictly positive.")

    tracemalloc.start()
    t0 = time.perf_counter()

    print(f"Computing Horizontal Derivatives (delta={delta}m)...")

    easting_batch = np.asarray(
        np.concatenate((easting + delta, easting - delta, easting, easting)),
        dtype=np.float64,
    )
    northing_batch = np.asarray(
        np.concatenate((northing, northing, northing + delta, northing - delta)),
        dtype=np.float64,
    )
    upwards_batch = np.asarray(np.tile(upwards, 4), dtype=np.float64)

    d_batch = _evaluate_layer_field(
        easting_batch,
        northing_batch,
        upwards_batch,
        prisms_layer,
        p_est,
        data_type,
        incs,
        decs,
    )

    n_obs = easting.size
    d_x_plus = d_batch[0:n_obs]
    d_x_minus = d_batch[n_obs : 2 * n_obs]
    d_y_plus = d_batch[2 * n_obs : 3 * n_obs]
    d_y_minus = d_batch[3 * n_obs : 4 * n_obs]

    d_dx = np.asarray((d_x_plus - d_x_minus) / (2.0 * delta), dtype=np.float64)
    d_dy = np.asarray((d_y_plus - d_y_minus) / (2.0 * delta), dtype=np.float64)

    t1 = time.perf_counter()
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"Derivatives Transformation Time: {t1 - t0:.2f} s")
    print(f"Derivatives Transformation Peak Memory: {peak_mem / (1024 ** 2):.2f} MB")

    return d_dx, d_dy


def compute_hgm_transformation(
    N: int, 
    easting: np.ndarray, 
    northing: np.ndarray, 
    upwards: np.ndarray, 
    prisms_layer: np.ndarray, 
    p_est: np.ndarray,
    data_type: str,
    delta: float = 1.0,
    incs: Optional[float] = None, 
    decs: Optional[float] = None
) -> np.ndarray:
    """
    Computes the Horizontal Gradient Magnitude (HGM) using the equivalent layer parameters.
    """
    d_dx, d_dy = compute_horizontal_derivatives_transformation(
        N, easting, northing, upwards, prisms_layer, p_est, data_type, delta, incs, decs
    )
    
    # Calculate magnitude
    hgm = np.sqrt(d_dx**2 + d_dy**2)
    
    return hgm


def compute_vertical_derivative_transformation(
    N: int,
    easting: NDArray[np.float64],
    northing: NDArray[np.float64],
    upwards: NDArray[np.float64],
    prisms_layer: NDArray[np.float64],
    p_est: NDArray[np.float64],
    data_type: str,
    delta: float = 1.0,
    order: int = 1,
    incs: float | None = None,
    decs: float | None = None,
) -> NDArray[np.float64]:
    """
    Computes the 1st or 2nd vertical derivative (positive downward) using central
    finite differences evaluated directly from the equivalent layer.

    Parameters
    ----------
    N : int
        Number of observation points / equivalent sources.
    easting, northing, upwards : NDArray[np.float64]
        1D observation coordinates in meters (ENU system, upwards positive up).
    prisms_layer : NDArray[np.float64]
        Prism boundaries of shape (N, 6) as [West, East, South, North, Bottom, Top].
    p_est : NDArray[np.float64]
        Estimated equivalent-layer physical property vector (A/m or kg/m^3).
    data_type : str
        Field type: "magnetic"/"mag" or "gravity"/"grav".
    delta : float, optional
        Vertical finite-difference step in meters (default is 1.0). Must be strictly
        positive and keep ``upwards - delta`` strictly above the prism layer top.
    order : int, optional
        Derivative order: 1 (1VD) or 2 (2VD). Default is 1.
    incs, decs : float | None, optional
        Geomagnetic inclination and declination in degrees (required for magnetic data).

    Returns
    -------
    d_dz : NDArray[np.float64]
        Vertical derivative along downward depth (nT/m or mGal/m for order=1;
        nT/m^2 or mGal/m^2 for order=2).

    Notes
    -----
    **Sign convention (ENU to geophysical depth):**
    Observation heights ``upwards`` are positive upward, whereas standard
    geophysical vertical derivatives (1VD/2VD, Fourier ``+k`` / ``+k^2``, and
    Tilt Angle) are defined with respect to downward depth ``z_down = -z_up``:
    ``df/dz_down = (d(z - delta) - d(z + delta)) / (2 * delta)`` for ``order=1``
    and ``d^2f/dz_down^2 = (d(z + delta) - 2*d(z) + d(z - delta)) / delta^2``
    for ``order=2`` (both positive over positive anomaly peaks).

    **Batched forward-evaluation optimization:**
    Instead of building dense ``N x N`` Jacobians or issuing separate Harmonica
    calls per elevation level, the shifted observation levels—``(z + delta, z - delta)``
    for ``order=1`` (length ``2N``) or ``(z + delta, z, z - delta)`` for ``order=2``
    (length ``3N``)—are concatenated into a single observation batch while passing
    the ``N`` prisms and ``p_est`` once. This keeps memory ``O(N)`` and amortizes
    Harmonica's prism validation, null-prism filtering, and Numba parallel thread
    launch into a single compiled forward pass.
    """
    if delta <= 0.0:
        raise ValueError("delta must be strictly positive.")
    if order not in (1, 2):
        raise ValueError("Unsupported derivative order. Expected 1 or 2.")

    max_prism_top = float(np.max(prisms_layer[:, 5]))
    upwards_minus = np.asarray(upwards - delta, dtype=np.float64)
    if bool(np.any(upwards_minus <= max_prism_top)):
        raise ValueError(
            f"delta={delta} places perturbed observation points at or below the "
            f"equivalent layer top ({max_prism_top} m)."
        )

    tracemalloc.start()
    t0 = time.perf_counter()

    print(f"Computing Vertical Derivative (order={order}, delta={delta}m)...")

    upwards_plus = np.asarray(upwards + delta, dtype=np.float64)
    n_shifts = 2 if order == 1 else 3
    easting_batch = np.asarray(np.tile(easting, n_shifts), dtype=np.float64)
    northing_batch = np.asarray(np.tile(northing, n_shifts), dtype=np.float64)

    if order == 1:
        upwards_batch = np.asarray(
            np.concatenate((upwards_plus, upwards_minus)), dtype=np.float64
        )
    else:
        upwards_batch = np.asarray(
            np.concatenate((upwards_plus, upwards, upwards_minus)), dtype=np.float64
        )

    d_batch = _evaluate_layer_field(
        easting_batch,
        northing_batch,
        upwards_batch,
        prisms_layer,
        p_est,
        data_type,
        incs,
        decs,
    )

    n_obs = easting.size
    if order == 1:
        d_plus = d_batch[0:n_obs]
        d_minus = d_batch[n_obs : 2 * n_obs]
        # ENU upwards is positive up; geophysical 1VD is positive downward: df/dz_down = -df/dz_up
        d_dz = np.asarray((d_minus - d_plus) / (2.0 * delta), dtype=np.float64)
    else:
        d_plus = d_batch[0:n_obs]
        d_zero = d_batch[n_obs : 2 * n_obs]
        d_minus = d_batch[2 * n_obs : 3 * n_obs]
        d_dz = np.asarray((d_plus - 2.0 * d_zero + d_minus) / (delta**2), dtype=np.float64)

    t1 = time.perf_counter()
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"Vertical Derivative Transformation Time: {t1 - t0:.2f} s")
    print(f"Vertical Derivative Peak Memory: {peak_mem / (1024 ** 2):.2f} MB")

    return d_dz


def compute_asa_transformation(
    N: int,
    easting: NDArray[np.float64],
    northing: NDArray[np.float64],
    upwards: NDArray[np.float64],
    prisms_layer: NDArray[np.float64],
    p_est: NDArray[np.float64],
    data_type: str,
    delta: float = 1.0,
    incs: float | None = None,
    decs: float | None = None,
) -> NDArray[np.float64]:
    """Computes the Analytic Signal Amplitude (ASA) from the equivalent layer horizontal and vertical derivatives."""
    d_dx, d_dy = compute_horizontal_derivatives_transformation(
        N, easting, northing, upwards, prisms_layer, p_est, data_type, delta, incs, decs
    )
    d_dz = compute_vertical_derivative_transformation(
        N, easting, northing, upwards, prisms_layer, p_est, data_type, delta=delta, order=1, incs=incs, decs=decs
    )
    return np.asarray(np.sqrt(d_dx**2 + d_dy**2 + d_dz**2), dtype=np.float64)


def compute_tilt_angle_components(
    N: int,
    easting: NDArray[np.float64],
    northing: NDArray[np.float64],
    upwards: NDArray[np.float64],
    prisms_layer: NDArray[np.float64],
    p_est: NDArray[np.float64],
    data_type: str,
    delta: float = 1.0,
    degrees: bool = True,
    incs: float | None = None,
    decs: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Computes Tilt Angle along with ASA, HGM, and Tilt in radians from one set of equivalent-layer derivatives."""
    d_dx, d_dy = compute_horizontal_derivatives_transformation(
        N, easting, northing, upwards, prisms_layer, p_est, data_type, delta, incs, decs
    )
    d_dz = compute_vertical_derivative_transformation(
        N, easting, northing, upwards, prisms_layer, p_est, data_type, delta=delta, order=1, incs=incs, decs=decs
    )
    hgm = np.asarray(np.hypot(d_dx, d_dy), dtype=np.float64)
    asa = np.asarray(np.sqrt(d_dx**2 + d_dy**2 + d_dz**2), dtype=np.float64)
    tilt_rad = np.asarray(np.arctan2(d_dz, hgm), dtype=np.float64)
    tilt = np.asarray(np.degrees(tilt_rad), dtype=np.float64) if degrees else tilt_rad
    return tilt, asa, hgm, tilt_rad


def compute_tilt_angle_transformation(
    N: int,
    easting: NDArray[np.float64],
    northing: NDArray[np.float64],
    upwards: NDArray[np.float64],
    prisms_layer: NDArray[np.float64],
    p_est: NDArray[np.float64],
    data_type: str,
    delta: float = 1.0,
    degrees: bool = True,
    incs: float | None = None,
    decs: float | None = None,
) -> NDArray[np.float64]:
    """Computes the Tilt Angle (TDR) from the equivalent layer horizontal and vertical derivatives."""
    tilt, _, _, _ = compute_tilt_angle_components(
        N=N,
        easting=easting,
        northing=northing,
        upwards=upwards,
        prisms_layer=prisms_layer,
        p_est=p_est,
        data_type=data_type,
        delta=delta,
        degrees=degrees,
        incs=incs,
        decs=decs,
    )
    return tilt


def apply_tilt_low_gradient_mask(
    tilt: NDArray[np.float64],
    asa: NDArray[np.float64],
    mask_threshold_pct: float | None = 10.0,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Masks Tilt Angle cells where ASA is below mask_threshold_pct percent of peak ASA."""
    if mask_threshold_pct is None or mask_threshold_pct <= 0.0:
        valid_mask = np.ones(tilt.shape, dtype=np.bool_)
        return np.asarray(tilt.copy(), dtype=np.float64), valid_mask
    if mask_threshold_pct >= 100.0:
        raise ValueError("mask_threshold_pct must be strictly less than 100.")

    asa_max = float(np.nanmax(asa))
    if not np.isfinite(asa_max) or asa_max <= 0.0:
        valid_mask = np.zeros(tilt.shape, dtype=np.bool_)
        return np.full(tilt.shape, np.nan, dtype=np.float64), valid_mask

    threshold = (mask_threshold_pct / 100.0) * asa_max
    valid_mask = np.asarray(asa >= threshold, dtype=np.bool_)
    tilt_masked = np.where(valid_mask, tilt, np.nan)
    return np.asarray(tilt_masked, dtype=np.float64), valid_mask


def compute_tilt_depth_from_grid(
    easting_2d: NDArray[np.float64],
    northing_2d: NDArray[np.float64],
    tilt_rad_2d: NDArray[np.float64],
    valid_mask_2d: NDArray[np.bool_] | None = None,
) -> pd.DataFrame:
    """Estimates magnetic source depth-to-top along the 0-radian Tilt contour via z_c = 1 / |grad_h(tilt_rad)| (Salem et al., 2008)."""
    ux = np.asarray(easting_2d[0, :], dtype=np.float64)
    uy = np.asarray(northing_2d[:, 0], dtype=np.float64)

    # Compute horizontal gradient of unmasked tilt (rad/m) to avoid NaN edge distortion
    dtilt_dy, dtilt_dx = np.gradient(tilt_rad_2d, uy, ux)
    hd_tilt = np.asarray(np.hypot(dtilt_dx, dtilt_dy), dtype=np.float64)

    tilt_for_contour = (
        np.where(valid_mask_2d, tilt_rad_2d, np.nan)
        if valid_mask_2d is not None
        else tilt_rad_2d
    )

    cg = contour_generator(
        x=ux, y=uy, z=tilt_for_contour, line_type=LineType.Separate
    )
    raw_lines = cg.lines(0.0)
    segments: list[NDArray[np.float64]] = []
    if isinstance(raw_lines, list):
        for seg in raw_lines:
            arr = np.asarray(seg, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] == 2:
                segments.append(arr)

    empty_df = pd.DataFrame(columns=["X", "Y", "hd_tilt_rad_m", "depth_to_top_m"])
    if not segments:
        return empty_df

    contour_pts = np.vstack(segments)
    interp_hd = RegularGridInterpolator(
        (uy, ux),
        hd_tilt,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    query_pts = np.column_stack((contour_pts[:, 1], contour_pts[:, 0]))
    hd_vals = np.asarray(interp_hd(query_pts), dtype=np.float64)

    valid = np.isfinite(hd_vals) & (hd_vals > 1e-12)
    if not bool(np.any(valid)):
        return empty_df

    valid_pts = contour_pts[valid]
    valid_hd = hd_vals[valid]
    depths = np.asarray(1.0 / valid_hd, dtype=np.float64)

    return pd.DataFrame(
        {
            "X": valid_pts[:, 0],
            "Y": valid_pts[:, 1],
            "hd_tilt_rad_m": valid_hd,
            "depth_to_top_m": depths,
        }
    )



def build_difference_matrix(df_sub: pd.DataFrame, N: int) -> sp.csr_array:
    """
    Builds the first-order neighbor difference matrix R such that R^T R == RTR.
    Uses the exact same row-major (Y, X) grid ordering as build_rtr_with_profiling.
    """
    df_sorted = df_sub.sort_values(by=["Y", "X"]).reset_index(drop=True)
    nx = len(np.unique(df_sorted["X"].to_numpy()))
    ny = len(np.unique(df_sorted["Y"].to_numpy()))

    tags_grid = np.arange(N).reshape((ny, nx)).tolist()
    connections = find_all_connections(tags_grid)

    R = sp.lil_matrix((len(connections), N), dtype=np.float64)
    for k, (src_id, nbr_id, _) in enumerate(connections):
        R[k, src_id] = 1.0
        R[k, nbr_id] = -1.0
    return R.tocsr()


def solve_positive_layer(
    G: np.ndarray, d: np.ndarray, R_dense: np.ndarray, mu: float, method: str = "bvls",
) -> np.ndarray:
    """
    Solves min ||G p - d||^2 + mu ||R p||^2 subject to p >= 0 using scipy.optimize.lsq_linear ('bvls' or 'trf').
    """
    A = np.vstack([G, np.sqrt(mu) * R_dense])
    b = np.concatenate([d, np.zeros(R_dense.shape[0])])
    result = lsq_linear(A, b, bounds=(0.0, np.inf), method=method)
    return np.maximum(result.x, 0.0)


def scan_positive_layer(
    G: np.ndarray,
    d: np.ndarray,
    R_dense: np.ndarray,
    reg_min: float,
    reg_max: float,
    steps: int,
    method: str = "bvls",
) -> tuple[pd.DataFrame, float, float]:
    """
    Sweeps a logarithmic range of mu values with p >= 0 ('bvls' or 'trf'),
    tracking execution time and peak memory.
    """
    tracemalloc.start()
    t0 = time.perf_counter()

    reg_range = np.logspace(np.log10(reg_min), np.log10(reg_max), int(steps))
    records = []
    print(f"Scanning {method.upper()} (p >= 0) across {len(reg_range)} regularization steps...")

    for mu in reg_range:
        p_est = solve_positive_layer(G, d, R_dense, float(mu), method=method)
        pred_d = G @ p_est
        residual_norm = float(np.linalg.norm(pred_d - d))
        model_norm = float(np.linalg.norm(R_dense @ p_est))
        rmse = float(np.sqrt(np.mean((pred_d - d) ** 2)))

        records.append({
            "reg_value": float(mu),
            "residual_norm": residual_norm,
            "model_norm": model_norm,
            "rmse": rmse,
            "p_est": p_est,
        })

    t1 = time.perf_counter()
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sweep_time = t1 - t0
    peak_ram_mb = peak_mem / (1024 ** 2)
    print(f"{method.upper()} Sweep Time: {sweep_time:.2f} s | Peak Memory: {peak_ram_mb:.2f} MB")

    return pd.DataFrame(records), sweep_time, peak_ram_mb


def select_by_l_curve(df_metrics: pd.DataFrame) -> dict:
    """
    Selects the optimal regularization parameter via geometric maximum curvature
    on the log-log L-curve.
    """
    x = np.log10(df_metrics["residual_norm"].to_numpy())
    y = np.log10(df_metrics["model_norm"].to_numpy())
    p1 = np.array([x[0], y[0]])
    p2 = np.array([x[-1], y[-1]])

    coords = np.column_stack((x, y))
    vec_line = p2 - p1
    vec_points = p1 - coords

    cross_2d = (vec_line[0] * vec_points[:, 1]) - (vec_line[1] * vec_points[:, 0])
    distances = np.abs(cross_2d) / np.linalg.norm(vec_line)

    best_idx = int(np.argmax(distances))
    return df_metrics.iloc[best_idx].to_dict()


def select_by_discrepancy(df_metrics: pd.DataFrame, sigma: float) -> dict:
    """
    Morozov's discrepancy principle: selects the largest mu whose data misfit
    RMSE remains within the noise floor (rmse <= sigma).
    """
    within = df_metrics[df_metrics["rmse"] <= sigma]
    if within.empty:
        print("WARNING: No mu reached the noise level; falling back to lowest RMSE.")
        return df_metrics.iloc[int(df_metrics["rmse"].argmin())].to_dict()
    return within.iloc[int(within["reg_value"].argmax())].to_dict()



#######################################################

# def _dircos(incl, decl, azim):
#     """
#     Compute the direction cosines from inclination,
#     declination, and azimuth.
    
#     Parameters
#     ----------
#     incl : float
#         Inclination in degrees, positive downward from the horizontal.
    
#     decl : float
#         Declination in degrees, positive east of true north.
    
#     azim : float
#         Azimuth of the x-axis in degrees, positive east of true north.
    
#     Returns
#     -------
#     a, b, c : float
#         Direction cosines.
#     """

#     d2rad = np.pi / 180.0
#     xincl = incl * d2rad
#     xdecl = decl * d2rad
#     xazim = azim * d2rad

#     a = np.cos(xincl) * np.cos(xdecl - xazim)
#     b = np.cos(xincl) * np.sin(xdecl - xazim)
#     c = np.sin(xincl)

#     return a, b, c



# def _infinity_z_box(x0, y0, z0, x1, y1, z1, x2, y2, mi, md, fi, fd, theta):
#     """
#     Compute the total-field magnetic anomaly produced by
#     a rectangular prism that extends infinitely downward.

#     MODIFICADA (REMOVEU m) PARA USO COM DMBOX PARA CALCULO DA JACOBIANA.
    
#     Parameters
#     ----------
#     x0, y0, z0 : float
#         Coordinates of the observation point.
    
#     x1, x2 : float
#         Prism limits along the x-direction.
    
#     y1, y2 : float
#         Prism limits along the y-direction.
    
#     z1 : float
#         Coordinate of the top of the prism.
    
#     mi, md : float
#         Inclination and declination of the magnetization, in degrees.
    
#     fi, fd : float
#         Inclination and declination of the ambient magnetic field,
#         in degrees.
    
#     theta : float
#         Azimuth of the x-axis, in degrees.
    
#     Returns
#     -------
#     t : float
#         Total-field magnetic anomaly in nT.
#     """

#     cm = 1.0e-7
#     t2nt = 1.0e9

#     # Cossenos diretores da magnetização
#     ma, mb, mc = _dircos(mi, md, theta)

#     # Cossenos diretores do campo magnético ambiente
#     fa, fb, fc = _dircos(fi, fd, theta)

#     # Combinações dos cossenos diretores
#     fm1 = ma * fb + mb * fa
#     fm2 = ma * fc + mc * fa
#     fm3 = mb * fc + mc * fb

#     fm4 = ma * fa
#     fm5 = mb * fb
#     fm6 = mc * fc

#     # Distâncias horizontais entre os limites do prisma
#     # e o ponto de observação
#     alpha = np.array([
#         x1 - x0,
#         x2 - x0
#     ], dtype=float)

#     beta = np.array([
#         y1 - y0,
#         y2 - y0
#     ], dtype=float)

#     # Distância vertical
#     h = z1 - z0

#     hsq = h**2

#     t = 0.0

#     for i in range(2):

#         alphasq = alpha[i]**2

#         for j in range(2):

#             if i == j:
#                 sign = 1.0
#             else:
#                 sign = -1.0

#             r0sq = alphasq + beta[j]**2 + hsq

#             r0 = np.sqrt(r0sq)

#             r0h = r0 * h

#             alphabeta = alpha[i] * beta[j]

#             arg1 = (r0 - alpha[i]) / (r0 + alpha[i])

#             arg2 = (r0 - beta[j]) / (r0 + beta[j])

#             arg3 = alphasq + r0h + hsq

#             arg4 = r0sq + r0h - alphasq

#             # Termos logarítmicos
#             tlog = (
#                 0.5 * fm3 * np.log(arg1)
#                 + 0.5 * fm2 * np.log(arg2)
#                 - fm1 * np.log(r0 + h)
#             )

#             # Termos arco-tangente
#             tatan = (
#                 -fm4 * np.arctan2(alphabeta, arg3)
#                 -fm5 * np.arctan2(alphabeta, arg4)
#                 +fm6 * np.arctan2(alphabeta, r0h)
#             )

#             t += sign * (tlog + tatan)

#     # Conversão para nT
#     t *= cm * t2nt

#     return t

# def mbox(x0, y0, z0, x1, y1, z1, x2, y2, z2, mi, md, fi, fd, m, theta):
#     """
#     Compute the total-field magnetic anomaly produced by a finite
#     rectangular prism.

#     The prism is bounded by x1 and x2 along the x-direction, by y1
#     and y2 along the y-direction, and by z_top and z_bottom along the
#     vertical direction. The z-axis is assumed positive downward.
    
#     The total-field magnetic anomaly of a finite rectangular prism is
#     computed by calling _infinity_z_box twice. The first call evaluates
#     the anomaly produced by a semi-infinite prism extending downward
#     from the top of the finite prism, while the second call evaluates
#     the anomaly produced by a semi-infinite prism extending downward
#     from its bottom. The response of the finite prism is then obtained
#     by subtracting:
#         t = t_top - t_bottom
#     where 
#         t_top       = _infinity_z_box(..., z_top=z1, ...) and
#         t_bottom = _infinity_z_box(..., z_bottom=z2, ...).

#     Parameters
#     ----------
#     x0, y0, z0 : float
#         Coordinates of the observation point.

#     x1, x2 : float
#         Minimum and maximum x-coordinates of the prism.

#     y1, y2 : float
#         Minimum and maximum y-coordinates of the prism.

#     z_top : float
#         Depth of the top surface of the prism.

#     z_bottom : float
#         Depth of the bottom surface of the prism.

#     mi : float
#         Inclination of the prism magnetization, in degrees.

#     md : float
#         Declination of the prism magnetization, in degrees.

#     fi : float
#         Inclination of the ambient magnetic field, in degrees.

#     fd : float
#         Declination of the ambient magnetic field, in degrees.

#     m : float
#         Magnetization intensity, in A/m.

#     theta : float
#         Azimuth of the x-axis, in degrees.

#     Returns
#     -------
#     t : float
#         Total-field magnetic anomaly produced by the finite prism,
#         in nT.
#     """
    
#     if z2 <= z1:
#         raise ValueError(
#             "z_bottom must be greater than z_top "
#             "because the z-axis is positive downward." )
    
#     t_top      =_infinity_z_box(x0, y0, z0, x1, y1, z1, x2, y2, mi, md, fi, fd, theta)
#     t_bottom=_infinity_z_box(x0, y0, z0, x1, y1, z2, x2, y2, mi, md, fi, fd, theta)
#     return m*(t_top-t_bottom)

# def dmbox(x0, y0, z0, x1, y1, z1, x2, y2, z2, mi, md, fi, fd, theta):
#     """
#     Compute the total-field magnetic anomaly produced by a finite
#     rectangular prism.

#     USAR PARA CALCULAR JACOBIANA.

#     The prism is bounded by x1 and x2 along the x-direction, by y1
#     and y2 along the y-direction, and by z_top and z_bottom along the
#     vertical direction. The z-axis is assumed positive downward.
    
#     The total-field magnetic anomaly of a finite rectangular prism is
#     computed by calling _infinity_z_box twice. The first call evaluates
#     the anomaly produced by a semi-infinite prism extending downward
#     from the top of the finite prism, while the second call evaluates
#     the anomaly produced by a semi-infinite prism extending downward
#     from its bottom. The response of the finite prism is then obtained
#     by subtracting:
#         t = t_top - t_bottom
#     where 
#         t_top       = _infinity_z_box(..., z_top=z1, ...) and
#         t_bottom = _infinity_z_box(..., z_bottom=z2, ...).

#     Parameters
#     ----------
#     x0, y0, z0 : float
#         Coordinates of the observation point.

#     x1, x2 : float
#         Minimum and maximum x-coordinates of the prism.

#     y1, y2 : float
#         Minimum and maximum y-coordinates of the prism.

#     z_top : float
#         Depth of the top surface of the prism.

#     z_bottom : float
#         Depth of the bottom surface of the prism.

#     mi : float
#         Inclination of the prism magnetization, in degrees.

#     md : float
#         Declination of the prism magnetization, in degrees.

#     fi : float
#         Inclination of the ambient magnetic field, in degrees.

#     fd : float
#         Declination of the ambient magnetic field, in degrees.

#     theta : float
#         Azimuth of the x-axis, in degrees.

#     Returns
#     -------
#     t : float
#         Total-field magnetic anomaly produced by the finite prism,
#         in nT.
#     """
    
#     if z2 <= z1:
#         raise ValueError(
#             "z_bottom must be greater than z_top "
#             "because the z-axis is positive downward." )
    
#     t_top      =_infinity_z_box(x0, y0, z0, x1, y1, z1, x2, y2, mi, md, fi, fd, theta)
#     t_bottom=_infinity_z_box(x0, y0, z0, x1, y1, z2, x2, y2, mi, md, fi, fd, theta)
#     return (t_top-t_bottom)