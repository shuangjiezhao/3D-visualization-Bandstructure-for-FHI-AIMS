#!/usr/bin/python
# -*- coding:utf-8 -*-
import os
import numpy as np
import matplotlib as mpl
# GUI mode selection - MUST BE SET BEFORE IMPORTING pyplot
GUI_MODE = True  # Set to True for interactive GUI, False for saving figures

if GUI_MODE:
    # Without a display (for example on a cluster) save the figures instead of stopping
    try:
        import tkinter as tk
        tk.Tk().destroy()
    except Exception as e:
        print(f"Cannot open a window ({e}). Saving the figures instead, as with GUI_MODE = False.")
        GUI_MODE = False

if not GUI_MODE:
    mpl.use('Agg')  # Silent mode for saving
else:
    mpl.use('TkAgg')  # or 'Qt5Agg' for interactive mode

from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.ticker import MaxNLocator, FixedLocator
from scipy.ndimage import gaussian_filter, median_filter, binary_dilation
from scipy.interpolate import RegularGridInterpolator, griddata
from scipy.spatial.distance import cdist
from scipy.spatial import ConvexHull
import warnings

# For GUI mode
if GUI_MODE:
    from matplotlib.widgets import Button
    from tkinter import filedialog, messagebox, simpledialog

# ============= USER CONTROL PARAMETERS =============
# GUI Mode - Interactive plot vs. saving figures
# GUI_MODE = False  # Set to True for interactive GUI, False for saving figures
# Note: GUI mode allows rotation, zoom, and custom saving with DPI selection
# Non-GUI mode saves two views (front and perspective) automatically

# Projection settings
SHOW_FERMI_PROJECTION = False  # Set to True to show contour projections on Fermi level

# K-space range control (set to None to use full data range)
# Always in fractional coordinates, as in KX.grd and KY.grd, also when the axes are in 1/Å
KX_RANGE = None  # Example: (0.28, 0.38) to limit kx from 0.28 to 0.38
KY_RANGE = None  # Example: (0.28, 0.38) to limit ky from 0.28 to 0.38

# Z-axis (Energy) range control (set to None to use full data range)
Z_RANGE = (-0.8,0.8)  # Example: (-0.5, 0.7) to limit energy from -0.5 to 0.7 eV
Z_TICK_STEP = 0.3  # Example: 0.2 for ticks every 0.2 eV (None for automatic)
Z_TICK_DECIMALS = 1  # Number of decimal places for energy tick labels
# Note: ticks are multiples of Z_TICK_STEP, so 0 is always a tick when it is in range.
#       Z_TICK_STEP of 0.2 gives -0.4, -0.2, 0.0, 0.2, 0.4, 0.6 if Z_RANGE=(-0.5, 0.7)

# Units of the k-axes
#   'angstrom':   true k-vectors in 1/Å (including the factor 2*pi), with equal scales along kx and ky,
#                 so that cones have their true shape. Needs the lattice of the calculation: a POSCAR
#                 (VASP) or geometry.in (FHI-aims) in this folder. Without it, 'fractional' is used.
#   'fractional': the numbers in KX.grd and KY.grd, that is, multiples of the reciprocal lattice
#                 vectors b1 and b2, drawn at a right angle whatever the real angle is.
K_UNITS = 'angstrom'
K_LABELS = {
    'angstrom': (r'$k_x$ (Å$^{-1}$)', r'$k_y$ (Å$^{-1}$)'),
    'fractional': (r'$k_1$ (units of $b_1$)', r'$k_2$ (units of $b_2$)'),
}

# ============= MODIFIED SETTINGS FOR SHARP DIRAC CONES =============
SMOOTHING_METHOD = 1  # Sharp-preserving bilateral filter

# Interpolation settings - different for GUI vs save mode
if GUI_MODE:
    INTERPOLATION_FACTOR = 8  # Lower for faster GUI interaction (try 2-8)
    GUI_QUALITY = 'medium'  # 'low', 'medium', or 'high' - affects rendering quality
else:
    INTERPOLATION_FACTOR = 24  # High quality for saved figures
    GUI_QUALITY = None  # Not used in save mode

# Advanced options for Dirac cone preservation
PROTECT_CONE_TIPS = True  
CONE_PROTECTION_RADIUS = 2  # Large protection zone
BILATERAL_SIGMA_SPATIAL = 1.0  
BILATERAL_SIGMA_INTENSITY = 0.00001  # Small for preserving sharp features

# Load data files
try:
    kx_mesh = np.loadtxt('KX.grd')      
    ky_mesh = np.loadtxt('KY.grd')   
    CBM_mesh = np.loadtxt('BAND_LUMO.grd')        
    VBM_mesh = np.loadtxt('BAND_HOMO.grd')
    print("Successfully loaded data files")
except Exception as e:
    print(f"Failed to open grds: {e}")
    raise SystemExit(1)

print(f"\nInitial data shapes:")
print(f"kx: {kx_mesh.shape}, ky: {ky_mesh.shape}")
print(f"VBM: {VBM_mesh.shape}, CBM: {CBM_mesh.shape}")

def read_lattice():
    """Lattice vectors in Å (one per row) from POSCAR or geometry.in, and the name of the file"""
    if os.path.exists('POSCAR'):
        with open('POSCAR') as f:
            lines = f.read().splitlines()
        lattice = np.array([line.split()[:3] for line in lines[2:5]], dtype=float)
        scale = np.array(lines[1].split()[:3] if len(lines[1].split()) >= 3 else lines[1].split()[:1], dtype=float)
        if scale[0] < 0:  # a negative number is the volume of the cell
            scale = (-scale / abs(np.linalg.det(lattice))) ** (1 / 3)
        return lattice * scale, 'POSCAR'
    if os.path.exists('geometry.in'):
        with open('geometry.in') as f:
            rows = [line.split() for line in f]
        lattice = np.array([row[1:4] for row in rows if row and row[0] == 'lattice_vector'], dtype=float)
        if lattice.shape != (3, 3):
            raise ValueError("geometry.in does not contain three lattice vectors")
        return lattice, 'geometry.in'
    raise ValueError("there is no POSCAR or geometry.in in this folder")

def in_plane_reciprocal_vectors(lattice):
    """x and y components of b1 and b2 (one per row) in 1/Å, including the factor 2*pi"""
    reciprocal = 2 * np.pi * np.linalg.inv(lattice).T
    if np.abs(reciprocal[:2, 2]).max() > 0.01 * np.abs(reciprocal[:2]).max():
        raise ValueError("b1 and b2 do not lie in the xy plane")
    return reciprocal[:2, :2]

# b1 and b2 for the k-axes, or None for fractional axes
if K_UNITS not in K_LABELS:
    raise SystemExit(f"K_UNITS must be one of {list(K_LABELS)}, not {K_UNITS!r}")
B_VECTORS = None
if K_UNITS == 'angstrom':
    try:
        lattice, lattice_file = read_lattice()
        B_VECTORS = in_plane_reciprocal_vectors(lattice)
        b_lengths = np.linalg.norm(B_VECTORS, axis=1)
        b_angle = np.degrees(np.arccos(B_VECTORS[0] @ B_VECTORS[1] / b_lengths.prod()))
        print(f"k-axes in 1/Å, with the lattice from {lattice_file}: "
              f"|b1| = {b_lengths[0]:.4f}, |b2| = {b_lengths[1]:.4f} 1/Å, {b_angle:.1f} degrees apart")
    except (OSError, ValueError, IndexError, np.linalg.LinAlgError) as e:
        print(f"NOTE: the k-axes are drawn in fractional coordinates, not in 1/Å, because {e}.")
        K_UNITS = 'fractional'

def to_axis_units(k1, k2):
    """Convert fractional coordinates to the units of the k-axes"""
    if B_VECTORS is None:
        return k1, k2
    return k1 * B_VECTORS[0, 0] + k2 * B_VECTORS[1, 0], k1 * B_VECTORS[0, 1] + k2 * B_VECTORS[1, 1]

def is_mesh_along_axes(kx, ky):
    """True for a 2D mesh with kx increasing along the columns and ky along the rows"""
    return (kx.ndim == 2 and min(kx.shape) > 1
            and np.allclose(kx, kx[:1], atol=1e-6) and np.allclose(ky, ky[:, :1], atol=1e-6)
            and np.all(np.diff(kx[0]) > 0) and np.all(np.diff(ky[:, 0]) > 0))

def find_mesh_order(kx, ky):
    """Find how a 1D list of k-points fits on a 2D mesh.

    Returns (order, shape) so that kx[order].reshape(shape) is a proper mesh, or None when
    the points are not one mesh, for example a coarse mesh plus a refined region.
    """
    n = len(kx)

    # Mesh along the two axes, in any order and with any spacing
    kx_lines, col = np.unique(np.round(kx, 6), return_inverse=True)
    ky_lines, row = np.unique(np.round(ky, 6), return_inverse=True)
    if min(len(kx_lines), len(ky_lines)) > 1 and len(kx_lines) * len(ky_lines) == n:
        cell = row * len(kx_lines) + col
        if len(np.unique(cell)) == n:
            return np.argsort(cell), (len(ky_lines), len(kx_lines))

    # Evenly spaced but skewed mesh, listed row by row
    tolerance = 1e-3 * max(np.ptp(kx), np.ptp(ky))
    for rows in range(2, n // 2 + 1):
        if n % rows:
            continue
        shape = (rows, n // rows)
        even = True
        for k in (kx.reshape(shape), ky.reshape(shape)):
            plane = (k[0, 0] + np.arange(shape[0])[:, None] * (k[1, 0] - k[0, 0])
                     + np.arange(shape[1]) * (k[0, 1] - k[0, 0]))
            even = even and np.abs(k - plane).max() < tolerance
        if even:
            return np.arange(n), shape

    return None

# If data is 1D, arrange it on its mesh
SCATTERED = False  # True when the k-points do not form one mesh
if kx_mesh.ndim == 1:
    n_points = len(kx_mesh)
    mesh_order = find_mesh_order(kx_mesh, ky_mesh)
    if mesh_order is not None:
        order, mesh_shape = mesh_order
        print(f"Arranging 1D data ({n_points} points) on its {mesh_shape[0]}x{mesh_shape[1]} grid")
        kx_mesh, ky_mesh, VBM_mesh, CBM_mesh = (
            data[order].reshape(mesh_shape) for data in (kx_mesh, ky_mesh, VBM_mesh, CBM_mesh))
    else:
        SCATTERED = True
        print(f"The {n_points} k-points do not form a single mesh (for example, a refined region was added).")
        print("The surfaces are interpolated from the individual points.")
        if SMOOTHING_METHOD != 0:
            print("Smoothing is skipped, because it needs neighbors on a mesh.")
            SMOOTHING_METHOD = 0
        if INTERPOLATION_FACTOR <= 1:
            INTERPOLATION_FACTOR = 8
            print(f"Using INTERPOLATION_FACTOR = {INTERPOLATION_FACTOR}, because these points cannot be drawn directly.")

print(f"\nFinal data shapes:")
print(f"kx: {kx_mesh.shape}, ky: {ky_mesh.shape}")
print(f"VBM: {VBM_mesh.shape}, CBM: {CBM_mesh.shape}")

# Print energy ranges
print(f"\nEnergy ranges:")
print(f"VBM: [{VBM_mesh.min():.6f}, {VBM_mesh.max():.6f}] eV")
print(f"CBM: [{CBM_mesh.min():.6f}, {CBM_mesh.max():.6f}] eV")

# Save original data
VBM_original = VBM_mesh.copy()
CBM_original = CBM_mesh.copy()
kx_original = kx_mesh.copy()
ky_original = ky_mesh.copy()

# Calculate original band gap
original_vbm_max = VBM_original.max()
original_cbm_min = CBM_original.min()
original_gap = original_cbm_min - original_vbm_max

# k-points of the band edges. The drawn surfaces pass exactly through these points.
vbm_edge_k = (kx_original.flat[np.argmax(VBM_original)], ky_original.flat[np.argmax(VBM_original)])
cbm_edge_k = (kx_original.flat[np.argmin(CBM_original)], ky_original.flat[np.argmin(CBM_original)])

print(f"\nOriginal band gap: {original_gap:.6f} eV ({original_gap*1000:.3f} meV)")
print(f"  VBM at k=({vbm_edge_k[0]:.4f}, {vbm_edge_k[1]:.4f}), CBM at k=({cbm_edge_k[0]:.4f}, {cbm_edge_k[1]:.4f})")

def detect_cone_tips(data, is_maximum=True):
    """Detect exact Dirac cone tips (extrema) and their immediate neighborhood"""
    if is_maximum:
        extremum_idx = np.unravel_index(np.argmax(data), data.shape)
    else:
        extremum_idx = np.unravel_index(np.argmin(data), data.shape)
    
    # Create protection mask around the tip
    protection_mask = np.zeros_like(data, dtype=bool)
    rows, cols = data.shape
    
    # Protect the tip and its neighborhood
    for di in range(-CONE_PROTECTION_RADIUS, CONE_PROTECTION_RADIUS + 1):
        for dj in range(-CONE_PROTECTION_RADIUS, CONE_PROTECTION_RADIUS + 1):
            ni, nj = extremum_idx[0] + di, extremum_idx[1] + dj
            if 0 <= ni < rows and 0 <= nj < cols:
                # Use circular protection region
                if di*di + dj*dj <= CONE_PROTECTION_RADIUS*CONE_PROTECTION_RADIUS:
                    protection_mask[ni, nj] = True
    
    return protection_mask, extremum_idx

def detect_sharp_features(data, threshold=0.85):
    """Detect sharp features using improved gradient analysis"""
    # Calculate gradients with better edge handling
    gy, gx = np.gradient(data)
    gradient_magnitude = np.sqrt(gx**2 + gy**2)
    
    # Calculate second derivatives (curvature)
    gyy, gyx = np.gradient(gy)
    gxy, gxx = np.gradient(gx)
    
    # Gaussian curvature (detects saddle points - Dirac cones)
    gaussian_curvature = gxx * gyy - gxy**2
    
    # Mean curvature (detects general sharp features)  
    mean_curvature = 0.5 * (gxx + gyy)
    
    # Laplacian (detects local extrema)
    laplacian = gxx + gyy
    
    # Multi-criteria feature detection
    high_gradient = gradient_magnitude > np.percentile(gradient_magnitude, 88)
    high_curvature = np.abs(gaussian_curvature) > np.percentile(np.abs(gaussian_curvature), 92)
    sharp_peaks = np.abs(laplacian) > np.percentile(np.abs(laplacian), 90)
    
    # Combine criteria - be more selective
    feature_mask = high_gradient & (high_curvature | sharp_peaks)
    
    # Dilate slightly to protect feature neighborhoods
    feature_mask = binary_dilation(feature_mask, structure=np.ones((3,3)))
    
    return feature_mask

def sharp_preserving_bilateral_filter(data, protection_mask, sigma_spatial=1.0, sigma_intensity=0.001):
    """Enhanced bilateral filter that absolutely preserves protected regions"""
    filtered = np.copy(data)
    rows, cols = data.shape
    
    # Create spatial weights template
    window_size = int(3 * sigma_spatial)
    if window_size % 2 == 0:
        window_size += 1
    
    half_window = window_size // 2
    
    # Pre-compute spatial weight template
    yy, xx = np.mgrid[-half_window:half_window+1, -half_window:half_window+1]
    spatial_template = np.exp(-(xx**2 + yy**2) / (2 * sigma_spatial**2))
    
    for i in range(half_window, rows - half_window):
        for j in range(half_window, cols - half_window):
            # Skip if this point is protected
            if protection_mask[i, j]:
                continue
                
            # Extract neighborhood
            neighborhood = data[i-half_window:i+half_window+1, 
                             j-half_window:j+half_window+1]
            protection_neighborhood = protection_mask[i-half_window:i+half_window+1,
                                                    j-half_window:j+half_window+1]
            
            # Exclude protected points from filtering
            valid_mask = ~protection_neighborhood
            if not np.any(valid_mask):
                continue  # Skip if all neighbors are protected
            
            # Intensity differences (only for valid points)
            center_intensity = data[i, j]
            intensity_diff = np.abs(neighborhood - center_intensity)
            intensity_weights = np.exp(-intensity_diff**2 / (2 * sigma_intensity**2))
            
            # Combined weights (spatial * intensity, only for valid points)
            weights = spatial_template * intensity_weights * valid_mask
            
            if np.sum(weights) > 0:
                weights = weights / np.sum(weights)
                filtered[i, j] = np.sum(weights * neighborhood)
    
    return filtered

def adaptive_smoothing_with_protection(data, protection_mask, feature_mask, 
                                     sigma_smooth=0.6, sigma_preserve=0.15):
    """Apply adaptive smoothing while absolutely protecting cone tips"""
    result = np.copy(data)
    
    # Never modify protected regions
    modifiable_mask = ~protection_mask
    
    # Strong smoothing for non-feature, non-protected regions
    smooth_regions = modifiable_mask & ~feature_mask
    if np.any(smooth_regions):
        smoothed = gaussian_filter(data, sigma=sigma_smooth)
        result[smooth_regions] = smoothed[smooth_regions]
    
    # Light smoothing for feature regions (excluding protected)
    light_smooth_regions = modifiable_mask & feature_mask
    if np.any(light_smooth_regions):
        lightly_smoothed = gaussian_filter(data, sigma=sigma_preserve)
        result[light_smooth_regions] = lightly_smoothed[light_smooth_regions]
    
    return result

def anisotropic_diffusion_with_protection(data, protection_mask, iterations=4, kappa=0.05, gamma=0.2):
    """Anisotropic diffusion that absolutely preserves protected regions"""
    result = data.astype(np.float64)
    
    for iteration in range(iterations):
        # Calculate gradients
        gy, gx = np.gradient(result)
        
        # Calculate diffusion coefficients (Perona-Malik)
        gradient_mag = np.sqrt(gx**2 + gy**2)
        c = np.exp(-(gradient_mag / kappa)**2)
        
        # Calculate divergence of diffusion
        cgy = c * gy
        cgx = c * gx
        
        div_y, _ = np.gradient(cgy)
        _, div_x = np.gradient(cgx)
        
        # Update only non-protected regions
        update = gamma * (div_x + div_y)
        modifiable_mask = ~protection_mask
        result[modifiable_mask] += update[modifiable_mask]
    
    return result

def refine_lines(lines, factor):
    """Split every interval between the sorted grid lines into factor parts"""
    fine = np.interp(np.arange((len(lines) - 1) * factor + 1) / factor, np.arange(len(lines)), lines)
    fine[::factor] = lines
    return fine

def add_grid_lines(lines, values):
    """Move the nearest inner grid line onto each value inside the range, or add a line for it"""
    lines = lines.copy()
    placed = {0, len(lines) - 1}
    added = []
    for value in values:
        nearest = int(np.argmin(np.abs(lines - value)))
        if not lines[0] < value < lines[-1] or np.abs(lines[nearest] - value) < 1e-9:
            placed.add(nearest)
        elif nearest in placed:
            added.append(value)
        else:
            lines[nearest] = value
            placed.add(nearest)
    return np.unique(np.concatenate((lines, added)))

def edge_aware_interpolation(kx_old, ky_old, data_old, new_shape, method='cubic', keep_k=()):
    """Interpolate a band onto a fine grid that covers the full k-range.

    A mesh along the axes is refined interval by interval, so all computed points stay on the
    fine grid. Otherwise the grid is evenly spaced. It always gets lines through the k-points in
    keep_k and through 0, so that the surface reaches the computed values there. Points outside
    the sampled region are NaN.
    """
    if is_mesh_along_axes(kx_old, ky_old):
        # The computed points are on these lines already; only 0 can be missing
        kx_fine = refine_lines(kx_old[0], new_shape[1] // kx_old.shape[1])
        ky_fine = refine_lines(ky_old[:, 0], new_shape[0] // ky_old.shape[0])
        if kx_fine[0] < 0 < kx_fine[-1]:
            kx_fine = np.union1d(kx_fine, [0.0])
        if ky_fine[0] < 0 < ky_fine[-1]:
            ky_fine = np.union1d(ky_fine, [0.0])
    else:
        kx_fine = np.linspace(kx_old.min(), kx_old.max(), new_shape[1])
        ky_fine = np.linspace(ky_old.min(), ky_old.max(), new_shape[0])
        kx_fine = add_grid_lines(kx_fine, [0.0] + [k[0] for k in keep_k])
        ky_fine = add_grid_lines(ky_fine, [0.0] + [k[1] for k in keep_k])
    kx_mesh_fine, ky_mesh_fine = np.meshgrid(kx_fine, ky_fine)
    
    points_old = np.column_stack((kx_old.ravel(), ky_old.ravel()))
    data_fine = griddata(points_old, data_old.ravel(), (kx_mesh_fine, ky_mesh_fine),
                         method=method, fill_value=np.nan)
    
    validity_mask = ~np.isnan(data_fine)
    
    return kx_mesh_fine, ky_mesh_fine, data_fine, validity_mask

# Apply chosen smoothing method
print(f"\nApplying smoothing method: {SMOOTHING_METHOD}")

if SMOOTHING_METHOD == 0:
    print("No smoothing applied - using original data")
    
elif SMOOTHING_METHOD == 1:
    print(f"Applying sharp-preserving bilateral filter")
    print(f"  Spatial sigma: {BILATERAL_SIGMA_SPATIAL}")
    print(f"  Intensity sigma: {BILATERAL_SIGMA_INTENSITY} eV ({BILATERAL_SIGMA_INTENSITY*1000:.3f} meV)")
    
    if PROTECT_CONE_TIPS:
        # Detect and protect cone tips
        vbm_protection, vbm_tip = detect_cone_tips(VBM_mesh, is_maximum=True)
        cbm_protection, cbm_tip = detect_cone_tips(CBM_mesh, is_maximum=False)
        
        print(f"  VBM tip protected at {vbm_tip} (value: {VBM_mesh[vbm_tip]:.6f} eV)")
        print(f"  CBM tip protected at {cbm_tip} (value: {CBM_mesh[cbm_tip]:.6f} eV)")
        print(f"  Protection radius: {CONE_PROTECTION_RADIUS} points")
        
        VBM_mesh = sharp_preserving_bilateral_filter(VBM_mesh, vbm_protection,
                                                   BILATERAL_SIGMA_SPATIAL, 
                                                   BILATERAL_SIGMA_INTENSITY)
        CBM_mesh = sharp_preserving_bilateral_filter(CBM_mesh, cbm_protection,
                                                   BILATERAL_SIGMA_SPATIAL, 
                                                   BILATERAL_SIGMA_INTENSITY)
        
        print(f"  Post-filter VBM tip: {VBM_mesh[vbm_tip]:.6f} eV (preserved)")
        print(f"  Post-filter CBM tip: {CBM_mesh[cbm_tip]:.6f} eV (preserved)")
        
    else:
        VBM_mesh = sharp_preserving_bilateral_filter(VBM_mesh, np.zeros_like(VBM_mesh, dtype=bool),
                                                   BILATERAL_SIGMA_SPATIAL, 
                                                   BILATERAL_SIGMA_INTENSITY)
        CBM_mesh = sharp_preserving_bilateral_filter(CBM_mesh, np.zeros_like(CBM_mesh, dtype=bool),
                                                   BILATERAL_SIGMA_SPATIAL, 
                                                   BILATERAL_SIGMA_INTENSITY)
    
elif SMOOTHING_METHOD == 2:
    print(f"Applying adaptive smoothing with cone tip protection")
    
    # Detect features and cone tips
    vbm_features = detect_sharp_features(VBM_mesh, threshold=0.85)
    cbm_features = detect_sharp_features(CBM_mesh, threshold=0.85)
    
    vbm_protection, vbm_tip = detect_cone_tips(VBM_mesh, is_maximum=True)
    cbm_protection, cbm_tip = detect_cone_tips(CBM_mesh, is_maximum=False)
    
    print(f"  VBM features: {np.sum(vbm_features)} points")
    print(f"  CBM features: {np.sum(cbm_features)} points")
    print(f"  VBM tip protected at {vbm_tip}")
    print(f"  CBM tip protected at {cbm_tip}")
    
    VBM_mesh = adaptive_smoothing_with_protection(VBM_mesh, vbm_protection, vbm_features)
    CBM_mesh = adaptive_smoothing_with_protection(CBM_mesh, cbm_protection, cbm_features)
    
elif SMOOTHING_METHOD == 3:
    print(f"Applying anisotropic diffusion with protection")
    
    vbm_protection, vbm_tip = detect_cone_tips(VBM_mesh, is_maximum=True)
    cbm_protection, cbm_tip = detect_cone_tips(CBM_mesh, is_maximum=False)
    
    print(f"  VBM tip protected at {vbm_tip}")
    print(f"  CBM tip protected at {cbm_tip}")
    
    VBM_mesh = anisotropic_diffusion_with_protection(VBM_mesh, vbm_protection)
    CBM_mesh = anisotropic_diffusion_with_protection(CBM_mesh, cbm_protection)

# High-quality interpolation for smooth surfaces
if INTERPOLATION_FACTOR > 1:
    print(f"\nInterpolating to {INTERPOLATION_FACTOR}x higher k-point density")
    
    # Warn about diminishing returns for very high factors
    if INTERPOLATION_FACTOR > 32:
        print(f"  WARNING: {INTERPOLATION_FACTOR}x is very high!")
        print("     Visual quality plateaus around 16-32x. Higher values just slow computation.")
        print("     Recommended: Use 8-16x for final plots, 2-4x for testing.")
    
    original_shape = kx_mesh.shape
    if SCATTERED:
        side = int(np.ceil(np.sqrt(kx_mesh.size)))
        original_shape = (side, side)
    new_shape = (original_shape[0] * INTERPOLATION_FACTOR,
                 original_shape[1] * INTERPOLATION_FACTOR)
    
    if SCATTERED:
        print(f"  {kx_mesh.size} separate k-points → New grid: {new_shape}")
    else:
        print(f"  Original grid: {original_shape} → New grid: {new_shape}")
    
    # Interpolate both bands with advanced edge-aware method
    kx_mesh, ky_mesh, VBM_mesh, vbm_validity = edge_aware_interpolation(
        kx_mesh, ky_mesh, VBM_mesh, new_shape, method='cubic', keep_k=(vbm_edge_k, cbm_edge_k))
    
    _, _, CBM_mesh, cbm_validity = edge_aware_interpolation(
        kx_original, ky_original, CBM_mesh, new_shape, method='cubic', keep_k=(vbm_edge_k, cbm_edge_k))
    
    # Combine validity masks - only show regions that are valid for both bands
    combined_validity = vbm_validity & cbm_validity
    
    # Mask invalid regions with NaN to prevent surface artifacts
    VBM_mesh[~combined_validity] = np.nan
    CBM_mesh[~combined_validity] = np.nan
    
    print(f"  Valid interpolation region: {np.sum(combined_validity)}/{combined_validity.size} points ({100*np.sum(combined_validity)/combined_validity.size:.1f}%)")
    
    print(f"  Final grid size: {kx_mesh.shape}")

# Compare the drawn surfaces with the computed energies
final_vbm_max = np.nanmax(VBM_mesh)
final_cbm_min = np.nanmin(CBM_mesh)
final_gap = final_cbm_min - final_vbm_max
gap_change = (final_gap - original_gap) * 1000  # in meV

print(f"\nBand gap at the computed k-points: {original_gap:.6f} eV ({original_gap*1000:.3f} meV)")
print(f"Band gap of the drawn surfaces:    {final_gap:.6f} eV ({final_gap*1000:.3f} meV), {gap_change:+.3f} meV")

# Check for data validity
vbm_valid_points = np.sum(~np.isnan(VBM_mesh))
cbm_valid_points = np.sum(~np.isnan(CBM_mesh))
total_points = VBM_mesh.size

if vbm_valid_points < total_points or cbm_valid_points < total_points:
    print(f"Data validity: VBM {vbm_valid_points}/{total_points} ({100*vbm_valid_points/total_points:.1f}%), CBM {cbm_valid_points}/{total_points} ({100*cbm_valid_points/total_points:.1f}%)")

if abs(gap_change) > 0.05:
    print("The surfaces peak between the computed k-points. Report the gap at the computed k-points,")
    print("and add k-points near the band edge if the difference matters.")

# Enhanced plotting for PUBLICATION QUALITY
fermi_level = 0.0

# Publication-quality font settings
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 20,
    'axes.labelsize': 20,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'legend.fontsize': 12,
    'figure.titlesize': 18,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
    'mathtext.default': 'regular'
})

font = {'family': 'sans-serif', 'color': 'black', 'weight': 'normal', 'size': 14}

# Publication-quality colormap settings
cmap_vbm = plt.cm.Blues_r
cmap_cbm = plt.cm.Reds

def create_ticks(data_min, data_max, step=None):
    """Ticks at multiples of step, or at round values if step is None or does not give 3 to 16 ticks"""
    if step is not None:
        first = int(np.ceil(data_min / step - 1e-6))
        last = int(np.floor(data_max / step + 1e-6))
        if 2 <= last - first <= 15:
            return np.arange(first, last + 1) * step
    tolerance = 1e-6 * (data_max - data_min)
    ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(data_min, data_max)
    return ticks[(ticks >= data_min - tolerance) & (ticks <= data_max + tolerance)]

def format_ticks(ticks, decimals):
    """Tick labels with at least the given decimals, and more where rounding would change a value"""
    while decimals < 6 and np.any(np.abs(np.round(ticks, decimals) - ticks) > 1e-6):
        decimals += 1
    return [f'{round(tick, decimals) + 0.0:.{decimals}f}' for tick in ticks]

def set_ticks(ax, kx_limits, ky_limits, z_limits):
    """Set the ticks and labels of all three axes for the given ranges"""
    kx_ticks = create_ticks(*kx_limits, 0.1)
    ky_ticks = create_ticks(*ky_limits, 0.1)
    z_ticks = create_ticks(*z_limits, Z_TICK_STEP)
    ax.set_xticks(kx_ticks, format_ticks(kx_ticks, 1))
    ax.set_yticks(ky_ticks, format_ticks(ky_ticks, 1))
    ax.set_zticks(z_ticks, format_ticks(z_ticks, Z_TICK_DECIMALS))

def color_range(band):
    """Spread the colors over the energies inside Z_RANGE, not over those that are cut off"""
    low, high = np.nanmin(band), np.nanmax(band)
    if Z_RANGE is not None and low < Z_RANGE[1] and high > Z_RANGE[0]:
        low, high = max(low, Z_RANGE[0]), min(high, Z_RANGE[1])
    return mpl.colors.Normalize(low, high)

def cut_polygon(corners, limits):
    """Cut a polygon at the (low, high) limits along each axis. Returns fewer than 3 corners if nothing is left"""
    for axis, axis_limits in enumerate(limits):
        for sign, limit in zip((1, -1), axis_limits):
            kept = []
            for start, end in zip(corners, corners[1:] + corners[:1]):
                d_start, d_end = sign * (start[axis] - limit), sign * (end[axis] - limit)
                if d_start >= 0:
                    kept.append(start)
                if d_start * d_end < 0:
                    # This edge crosses the limit: add the crossing point
                    crossing = start + (end - start) * d_start / (d_start - d_end)
                    crossing[axis] = limit
                    kept.append(crossing)
            corners = kept
            if len(corners) < 3:
                return []
    return corners

def make_surface(kx, ky, band, limits, cmap, norm, alpha, **style):
    """Surface of a band that ends exactly at the limits ((kx, kx), (ky, ky), (energy, energy)).

    Matplotlib does not cut 3D surfaces at the axes: they are drawn over the axes and labels.
    Leaving out the points beyond the limits gives a jagged edge. Here the mesh cells at the
    limits are cut instead. Returns None if nothing is inside the limits.
    """
    points = np.stack((kx, ky, band), axis=-1)
    cells = np.stack((points[:-1, :-1], points[:-1, 1:], points[1:, 1:], points[1:, :-1]), axis=2)
    cells = cells.reshape(-1, 4, 3)
    cells = cells[np.isfinite(cells).all(axis=(1, 2))]
    
    low, high = np.array(limits, dtype=float).T
    touching = ((cells.max(axis=1) >= low) & (cells.min(axis=1) <= high)).all(axis=1)
    cells = cells[touching]
    inside = ((cells >= low) & (cells <= high)).all(axis=(1, 2))
    
    polygons = list(cells[inside])
    for cell in cells[~inside]:
        corners = cut_polygon(list(cell), limits)
        if len(corners) >= 3:
            polygons.append(np.array(corners))
    if not polygons:
        return None
    
    colors = cmap(norm(np.array([polygon[:, 2].mean() for polygon in polygons])))
    colors[:, 3] = alpha
    
    return Poly3DCollection(polygons, facecolors=colors, **style)

def draw_surfaces(ax, limits):
    """Draw both bands inside the axis limits, in place of the surfaces drawn before"""
    for surface in ax.band_surfaces:
        surface.remove()
    if Z_RANGE is not None:
        limits = (*limits[:2], (max(limits[2][0], Z_RANGE[0]), min(limits[2][1], Z_RANGE[1])))
    surfaces = [make_surface(limits=limits, **band) for band in ax.band_data]
    ax.band_surfaces = [surface for surface in surfaces if surface is not None]
    for surface in ax.band_surfaces:
        ax.add_collection3d(surface)
    ax.drawn_limits = get_limits(ax)
    
    # Labels of points in k-space are not cut off by matplotlib either
    for artist, position in ax.k_labels:
        artist.set_visible(all(low <= value <= high for value, (low, high) in zip(position, get_limits(ax))))

def set_box_shape(ax, width, height):
    """Set the shape of the box. In 1/Å, kx and ky get the same scale, so that angles are true"""
    spans = np.array([1.0, 1.0])
    if B_VECTORS is not None:
        spans = np.array([np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim())])
    ax.set_box_aspect((*(width * spans / spans.max()), height))

def get_limits(ax):
    """Current limits of the three axes"""
    return ax.get_xlim(), ax.get_ylim(), ax.get_zlim()

def select_drawn_lines(lines, limits, stride, keep):
    """Indices of the grid lines to draw: every stride-th line in range, the last one, and those in keep"""
    inside = np.where((lines >= limits[0] - 1e-9) & (lines <= limits[1] + 1e-9))[0]
    if len(inside) < 2:
        raise ValueError(f"No k-points between {limits[0]} and {limits[1]}. The data covers "
                         f"{lines[0]:.3f} to {lines[-1]:.3f}. Check KX_RANGE and KY_RANGE.")
    kept = [i for i in inside if np.abs(np.asarray(keep) - lines[i]).min() < 1e-9]
    return np.unique(np.concatenate((inside[::stride], inside[-1:], np.array(kept, dtype=int))))

def setup_publication_subplot(ax, elev, azim, show_xlabel=True, view_name=""):
    """Create publication-quality 3D subplot with proper tick alignment and gamma point"""
    
    # Professional surface rendering parameters - optimize for mode
    if GUI_MODE:
        # Optimized parameters for interactive performance
        if GUI_QUALITY == 'low':
            plot_params = {
                'alpha': 0.8,
                'rstride': max(2, kx_mesh.shape[0] // 50),
                'cstride': max(2, kx_mesh.shape[1] // 50),
                'linewidth': 0,
                'antialiased': False,  # Faster without antialiasing
                'rasterized': True,
            }
        elif GUI_QUALITY == 'medium':
            plot_params = {
                'alpha': 0.85,
                'rstride': max(1, kx_mesh.shape[0] // 100),
                'cstride': max(1, kx_mesh.shape[1] // 100),
                'linewidth': 0,
                'antialiased': True,
                'rasterized': True,
            }
        else:  # high
            plot_params = {
                'alpha': 0.9,
                'rstride': max(1, kx_mesh.shape[0] // 150),
                'cstride': max(1, kx_mesh.shape[1] // 150),
                'linewidth': 0,
                'antialiased': True,
                'rasterized': False,
            }
    else:
        # High quality for saved figures
        plot_params = {
            'alpha': 0.9,
            'rstride': max(1, min(kx_mesh.shape[0] // 200, 4)),
            'cstride': max(1, min(kx_mesh.shape[1] // 200, 4)),
            'linewidth': 0,
            'antialiased': True,
            'rasterized': False,
        }
    
    # Apply k-space range limits if specified
    kx_min_plot, kx_max_plot = KX_RANGE if KX_RANGE is not None else (kx_mesh.min(), kx_mesh.max())
    ky_min_plot, ky_max_plot = KY_RANGE if KY_RANGE is not None else (ky_mesh.min(), ky_mesh.max())
    if KX_RANGE is not None:
        print(f"  Limiting kx range to [{kx_min_plot:.3f}, {kx_max_plot:.3f}]")
    if KY_RANGE is not None:
        print(f"  Limiting ky range to [{ky_min_plot:.3f}, {ky_max_plot:.3f}]")
    
    if is_mesh_along_axes(kx_mesh, ky_mesh):
        # Choose the grid lines to draw here instead of with rstride and cstride, which could
        # skip the lines through the band edges and cut off the tips of the cones
        vbm_tip = np.unravel_index(np.nanargmax(VBM_mesh), VBM_mesh.shape)
        cbm_tip = np.unravel_index(np.nanargmin(CBM_mesh), CBM_mesh.shape)
        keep_kx = [0.0, vbm_edge_k[0], cbm_edge_k[0], kx_mesh[vbm_tip], kx_mesh[cbm_tip]]
        keep_ky = [0.0, vbm_edge_k[1], cbm_edge_k[1], ky_mesh[vbm_tip], ky_mesh[cbm_tip]]
        drawn = np.ix_(
            select_drawn_lines(ky_mesh[:, 0], (ky_min_plot, ky_max_plot), plot_params['rstride'], keep_ky),
            select_drawn_lines(kx_mesh[0], (kx_min_plot, kx_max_plot), plot_params['cstride'], keep_kx))
        kx_plot, ky_plot = kx_mesh[drawn], ky_mesh[drawn]
        VBM_plot, CBM_plot = VBM_mesh[drawn], CBM_mesh[drawn]
    else:
        # Skewed mesh drawn without interpolation
        in_range = ((kx_mesh >= kx_min_plot) & (kx_mesh <= kx_max_plot) & 
                    (ky_mesh >= ky_min_plot) & (ky_mesh <= ky_max_plot))
        kx_plot, ky_plot = kx_mesh, ky_mesh
        VBM_plot = np.where(in_range, VBM_mesh, np.nan)
        CBM_plot = np.where(in_range, CBM_mesh, np.nan)
    del plot_params['rstride'], plot_params['cstride']
    
    # From here on, kx_plot, ky_plot and the axis ranges are in the units of the axes
    show_gamma = kx_min_plot <= 0 <= kx_max_plot and ky_min_plot <= 0 <= ky_max_plot
    kx_plot, ky_plot = to_axis_units(kx_plot, ky_plot)
    if B_VECTORS is not None:
        shown = ~np.isnan(VBM_plot)
        kx_min_plot, kx_max_plot = kx_plot[shown].min(), kx_plot[shown].max()
        ky_min_plot, ky_max_plot = ky_plot[shown].min(), ky_plot[shown].max()
    
    # Check for NaN values
    vbm_has_nan = np.any(np.isnan(VBM_plot))
    cbm_has_nan = np.any(np.isnan(CBM_plot))
    
    if vbm_has_nan or cbm_has_nan:
        print(f"  Note: Masking invalid regions (VBM: {np.sum(np.isnan(VBM_plot))} NaN, CBM: {np.sum(np.isnan(CBM_plot))} NaN)")
    
    if Z_RANGE is not None:
        for name, band in (('VBM', VBM_plot), ('CBM', CBM_plot)):
            if np.nanmin(band) > Z_RANGE[1] or np.nanmax(band) < Z_RANGE[0]:
                print(f"  WARNING: the {name} surface lies completely outside Z_RANGE = {Z_RANGE} and is not drawn.")
                print("           Check Z_RANGE, and that the energies are relative to the Fermi level.")
    
    # The surfaces themselves are drawn at the end, when the axis limits are known
    ax.band_data = [dict(kx=kx_plot, ky=ky_plot, band=band, cmap=cmap, norm=color_range(band), **plot_params)
                    for band, cmap in ((VBM_plot, cmap_vbm), (CBM_plot, cmap_cbm))]
    ax.band_surfaces = []
    ax.k_labels = []
    
    # Enhanced contour projections (only if enabled)
    if SHOW_FERMI_PROJECTION:
        vbm_valid_fraction = np.sum(~np.isnan(VBM_plot)) / VBM_plot.size
        cbm_valid_fraction = np.sum(~np.isnan(CBM_plot)) / CBM_plot.size
        
        if vbm_valid_fraction > 0.5 and cbm_valid_fraction > 0.5:
            n_levels = min(40, max(20, kx_plot.shape[0] // 10))
            
            try:
                vbm_valid = VBM_plot[~np.isnan(VBM_plot)]
                cbm_valid = CBM_plot[~np.isnan(CBM_plot)]
                
                if len(vbm_valid) > 0:
                    levels_vbm = np.linspace(vbm_valid.min(), vbm_valid.max(), n_levels)
                    ax.contourf(kx_plot, ky_plot, VBM_plot, levels=levels_vbm, 
                               cmap=cmap_vbm, alpha=0.4, zdir='z', offset=fermi_level)
                    ax.contour(kx_plot, ky_plot, VBM_plot, levels=n_levels//3, 
                              colors='darkblue', linewidths=0.3, alpha=0.6,
                              zdir='z', offset=fermi_level)
                
                if len(cbm_valid) > 0:
                    levels_cbm = np.linspace(cbm_valid.min(), cbm_valid.max(), n_levels)
                    ax.contourf(kx_plot, ky_plot, CBM_plot, levels=levels_cbm, 
                               cmap=cmap_cbm, alpha=0.4, zdir='z', offset=fermi_level)
                    ax.contour(kx_plot, ky_plot, CBM_plot, levels=n_levels//3, 
                              colors='darkred', linewidths=0.3, alpha=0.6,
                              zdir='z', offset=fermi_level)
                    
            except Exception as e:
                print(f"    Warning: Contour projection failed: {e}")
    
    # FIXED: Always show x-label, improved axis labels
    ax.set_xlabel(K_LABELS[K_UNITS][0], fontdict=font, labelpad=18)
    ax.set_ylabel(K_LABELS[K_UNITS][1], fontdict=font, labelpad=18)  
    ax.set_zlabel(r'Energy (eV)', fontdict=font, labelpad=20)  # Increased labelpad to avoid overlap
    
    # Get data ranges for proper tick spacing
    z_min_val = min(np.nanmin(VBM_plot), np.nanmin(CBM_plot))
    z_max_val = max(np.nanmax(VBM_plot), np.nanmax(CBM_plot))
    
    # Z-axis ticks with user control
    z_range = z_max_val - z_min_val
    
    # Apply user-specified z-range if provided
    if Z_RANGE is not None:
        z_min_plot, z_max_plot = Z_RANGE
        print(f"  Limiting energy range to [{z_min_plot:.3f}, {z_max_plot:.3f}] eV")
        # Update the actual min/max values for setting limits
        z_min_val = z_min_plot
        z_max_val = z_max_plot
        z_range = z_max_val - z_min_val
    
    if Z_TICK_STEP is not None:
        print(f"  Using energy tick spacing: {Z_TICK_STEP} eV")
    set_ticks(ax, (kx_min_plot, kx_max_plot), (ky_min_plot, ky_max_plot), (z_min_val, z_max_val))
    
    # FIXED: Proper axis limits with small margins
    kx_margin = (kx_max_plot - kx_min_plot) * 0.02
    ky_margin = (ky_max_plot - ky_min_plot) * 0.02
    z_margin = z_range * 0.1 if z_range > 0 else 0.1
    
    ax.set_xlim(kx_min_plot - kx_margin, kx_max_plot + kx_margin)
    ax.set_ylim(ky_min_plot - ky_margin, ky_max_plot + ky_margin)
    ax.set_zlim(z_min_val - z_margin, z_max_val + z_margin)
    if not GUI_MODE:
        set_box_shape(ax, 4, 3)
    
    # FIXED: Better tick parameters for proper alignment
    # Adjust pad values for better spacing
    ax.tick_params(axis='x', pad=5, direction='out', length=4)
    ax.tick_params(axis='y', pad=5, direction='out', length=4)
    ax.tick_params(axis='z', pad=12, direction='out', length=4)  # Increased z-axis pad
    
    # Set viewing angle
    ax.view_init(elev=elev, azim=azim)
    
    # ADDED: Mark Gamma point (0,0) if it exists in the data range
    if show_gamma:
        # Find the closest point to (0,0) in the mesh
        gamma_distances = np.sqrt(kx_mesh**2 + ky_mesh**2)
        gamma_idx = np.unravel_index(np.argmin(gamma_distances), gamma_distances.shape)
        
        gamma_kx = kx_mesh[gamma_idx]
        gamma_ky = ky_mesh[gamma_idx]
        
        # Get energy values at gamma point
        if not (np.isnan(VBM_mesh[gamma_idx]) or np.isnan(CBM_mesh[gamma_idx])):
            gamma_vbm = VBM_mesh[gamma_idx]
            gamma_cbm = CBM_mesh[gamma_idx]
            
            # Mark gamma point on the projection plane
            gamma_marker = ax.scatter([gamma_kx], [gamma_ky], [fermi_level], 
                      color='black', s=100, marker='x', linewidth=3,
                      zorder=20, alpha=1.0)
            
            # Add gamma label with better positioning
            offset = 0.02 if B_VECTORS is None else 0.03 * max(np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim()))
            gamma_label = ax.text(gamma_kx + offset, gamma_ky + offset, fermi_level,
                   r'$\Gamma$', fontsize=14, ha='left', va='bottom', 
                   weight='bold', color='black')
            ax.k_labels = [(gamma_marker, (gamma_kx, gamma_ky, fermi_level)),
                           (gamma_label, (gamma_kx, gamma_ky, fermi_level))]
            
            print(f"  Gamma point marked at k=({gamma_kx:.3f}, {gamma_ky:.3f})")
            print(f"  Gamma energies: VBM={gamma_vbm:.6f} eV, CBM={gamma_cbm:.6f} eV")
    
    # Professional grid and pane settings
    ax.grid(True, alpha=0.2, linewidth=0.5, linestyle='-')
    
    # Clean pane appearance
    ax.xaxis.pane.set_edgecolor('lightgray')
    ax.yaxis.pane.set_edgecolor('lightgray')
    ax.zaxis.pane.set_edgecolor('lightgray')
    ax.xaxis.pane.set_facecolor('white')
    ax.yaxis.pane.set_facecolor('white')
    ax.zaxis.pane.set_facecolor('white')
    ax.xaxis.pane.set_alpha(0.02)
    ax.yaxis.pane.set_alpha(0.02)
    ax.zaxis.pane.set_alpha(0.02)
    
    # In a saved view along one k-axis, the numbers of that axis would lie on top of each other
    if not GUI_MODE:
        for axis, angle in ((ax.xaxis, azim), (ax.yaxis, azim + 90)):
            seen_length = np.hypot(np.sin(np.radians(angle)), np.cos(np.radians(angle)) * np.sin(np.radians(elev)))
            if seen_length < 0.2:
                axis.set_ticklabels([])
    
    draw_surfaces(ax, get_limits(ax))
    return ax

# Create separate publication-quality figures
figure_size = (10, 8)  # Single subplot - larger for better detail

method_names = ['No smoothing', 'Sharp-preserving bilateral', 'Adaptive with protection', 
                'Anisotropic diffusion']

if GUI_MODE:
    print(f"\n" + "="*70)
    print("INTERACTIVE GUI MODE")
    print("="*70)

# Usage examples for z-axis control
    print("\n📝 Z-AXIS CONTROL EXAMPLES:")
    print("To limit energy range and control ticks, set:")
    print("  Z_RANGE = (-0.5, 0.7)   # Show only -0.5 to 0.7 eV")
    print("  Z_TICK_STEP = 0.2       # Ticks at -0.4, -0.2, 0.0, 0.2, 0.4, 0.6")
    print("  Z_TICK_DECIMALS = 1     # Show as -0.4, -0.2, 0.0, etc.")
    print("Or for finer control:")
    print("  Z_RANGE = (-0.3, 0.4)   # Zoom to band gap region")
    print("  Z_TICK_STEP = 0.1       # Ticks every 0.1 eV")
    print("  Z_TICK_DECIMALS = 3     # Show as -0.300, -0.200, etc.")
    print("Mouse Controls:")
    print("  • Left mouse: Rotate view")
    print("  • Scroll wheel: Zoom in/out (changes view range, not plot size)")
    print("  • Middle mouse: Pan")
    print("  • Right mouse: Context menu")
    print("\nKeyboard Controls:")
    print("  • 'r': Reset view and zoom to initial state")
    print("  • 'a': Auto-fit axes to data bounds (respects Z_RANGE if set)")
    print("  • 'v': Toggle between wide/narrow view modes")
    print("  • '+'/'-': Zoom in/out with keyboard")
    print("  • 'q': Toggle quality mode (low/medium/high)")
    print("  • 's': Save figure (matplotlib default)")
    print("\nToolbar:")
    print("  • Use toolbar buttons for additional controls")
    print("  • Click 'Save High-Res' button to save with custom DPI")
    print(f"\nCurrent settings:")
    print(f"  • Quality mode: {GUI_QUALITY}")
    
    quality_modes = ['low', 'medium', 'high']
    state = {
        'current_quality_idx': quality_modes.index(GUI_QUALITY),
        'current_view_mode': 'wide'  # Start with wide view
    }
    print(f"  • View mode: {state['current_view_mode']}")
    print(f"  • Interpolation factor: {INTERPOLATION_FACTOR}x")
    print(f"  • Grid size: {kx_mesh.shape}")
    print("="*70)
    
    # Matplotlib uses some of these keys itself: 'q' would close the window
    for shortcut in [name for name in plt.rcParams if name.startswith('keymap.')]:
        plt.rcParams[shortcut] = [key for key in plt.rcParams[shortcut]
                                  if key not in ('q', 'r', 'a', 'v', '+', '=', '-', '_')]
    
    # Create interactive figure
    fig = plt.figure(figsize=figure_size)
    ax = fig.add_subplot(111, projection='3d')
    
    # Store state in a mutable container to avoid Python scope issues
    # This allows nested functions to modify these values without 'nonlocal'

    
    # View mode control
    view_modes = ['wide', 'narrow']
    
    # Start with perspective view
    setup_publication_subplot(ax, elev=25, azim=45, show_xlabel=True, view_name="Interactive")
    
    # Store current view for reset
    initial_elev = 25
    initial_azim = 45
    
    # Store initial axis limits and data ranges
    initial_xlim = ax.get_xlim()
    initial_ylim = ax.get_ylim()
    # Use user-defined Z_RANGE if provided, otherwise use current limits
    if Z_RANGE is not None:
        initial_zlim = Z_RANGE
        ax.set_zlim(Z_RANGE)
    else:
        initial_zlim = ax.get_zlim()
    
    # Function to apply view mode
    def apply_view_mode(mode):
        """Apply wide or narrow view mode"""
        if mode == 'wide':
            # Wide view - equal aspect ratio
            set_box_shape(ax, 1, 1)
            # Standard subplot margins
            plt.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95)
        else:  # narrow
            # Narrow view - emphasize vertical (z) dimension
            set_box_shape(ax, 0.8, 1.2)
            # Tighter margins for narrow view
            plt.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
        
        fig.canvas.draw_idle()
    
    # Function to update tick formatting based on view mode
    def update_tick_format():
        """Adjust tick formatting based on current view mode"""
        # Access view mode from state dictionary
        if state['current_view_mode'] == 'narrow':
            # More compact formatting for narrow view
            ax.tick_params(axis='z', pad=15)  # Even more pad for narrow
        else:
            # Standard formatting for wide view
            ax.tick_params(axis='z', pad=12)
        
        # Match the ticks to the visible range
        set_ticks(ax, ax.get_xlim(), ax.get_ylim(), ax.get_zlim())
        
        fig.canvas.draw_idle()
    
    # Apply initial view mode
    apply_view_mode(state['current_view_mode'])
    update_tick_format()
    
    # Store current view for reset
    initial_elev = 25
    initial_azim = 45
    
    # Store initial axis limits and data ranges
    initial_xlim = ax.get_xlim()
    initial_ylim = ax.get_ylim()
    initial_zlim = ax.get_zlim()
    
    # The energy limits have changed since the surfaces were drawn
    draw_surfaces(ax, get_limits(ax))
    
    # Get actual data ranges for boundary checking
    kx_shown, ky_shown = to_axis_units(kx_mesh, ky_mesh)
    data_xlim = (kx_shown.min(), kx_shown.max())
    data_ylim = (ky_shown.min(), ky_shown.max())
    data_zlim = (min(np.nanmin(VBM_mesh), np.nanmin(CBM_mesh)), 
                 max(np.nanmax(VBM_mesh), np.nanmax(CBM_mesh)))
    
    # Custom save function
    def save_custom():
        """Save with custom filename and DPI"""
        root = tk.Tk()
        root.withdraw()  # Hide main window
        
        # Ask for DPI
        dpi = simpledialog.askinteger("Save Options", "Enter DPI (e.g., 300, 600, 1200):", 
                                      initialvalue=600, minvalue=72, maxvalue=2400)
        if dpi is None:
            root.destroy()
            return
        
        # Ask for filename
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[
                ("PNG files", "*.png"),
                ("PDF files", "*.pdf"),
                ("SVG files", "*.svg"),
                ("All files", "*.*")
            ],
            initialfile="band_structure"
        )
        
        if file_path:
            try:
                # Get current view angles
                elev = ax.elev
                azim = ax.azim
                
                # Save with specified DPI
                fig.savefig(file_path, 
                           dpi=dpi,
                           bbox_inches='tight', 
                           pad_inches=0.1,
                           facecolor='white', 
                           edgecolor='none')
                
                messagebox.showinfo("Success", f"Saved to:\n{file_path}\nDPI: {dpi}\nView: elev={elev:.1f}°, azim={azim:.1f}°")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save:\n{str(e)}")
        
        root.destroy()
    
    # Function to update axis visibility based on zoom
    def update_axis_visibility():
        """Update axis ticks after zoom without trying to resize the box"""
        set_ticks(ax, *get_limits(ax))
        # Cut the surfaces at the new limits, or they are drawn over the axes
        draw_surfaces(ax, get_limits(ax))
        fig.canvas.draw_idle()
    
    def redraw_surfaces():
        """Draw the plot again, for example in another quality, and keep the current view"""
        limits = get_limits(ax)
        elev, azim, roll = ax.elev, ax.azim, ax.roll
        ax.clear()
        setup_publication_subplot(ax, elev=elev, azim=azim, show_xlabel=True, view_name="Interactive")
        ax.view_init(elev=elev, azim=azim, roll=roll)
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
        ax.set_zlim(limits[2])
        update_tick_format()
        update_axis_visibility()
    
    # Key press handler
    def on_key(event):
        global GUI_QUALITY
        # No scope issues - we're modifying a mutable dictionary
        
        if event.key == 'r':  # Reset
            # Reset view and axis limits
            ax.view_init(elev=initial_elev, azim=initial_azim)
            ax.set_xlim(initial_xlim)
            ax.set_ylim(initial_ylim)
            ax.set_zlim(initial_zlim)
            # Reset to wide view
            state['current_view_mode'] = 'wide'
            apply_view_mode(state['current_view_mode'])
            update_tick_format()
            update_axis_visibility()
            print("View reset to initial state")
            
        elif event.key == 'q':
            # Toggle quality
            state['current_quality_idx'] = (state['current_quality_idx'] + 1) % len(quality_modes)
            new_quality = quality_modes[state['current_quality_idx']]
            print(f"\nSwitching to {new_quality} quality mode")
            GUI_QUALITY = new_quality
            redraw_surfaces()
            
        elif event.key == 'a':
            # Auto-fit axis to data (without changing view mode)
            margin = 0.05  # 5% margin
            x_range = data_xlim[1] - data_xlim[0]
            y_range = data_ylim[1] - data_ylim[0]
            z_range = data_zlim[1] - data_zlim[0]
            
            ax.set_xlim(data_xlim[0] - margin * x_range, data_xlim[1] + margin * x_range)
            ax.set_ylim(data_ylim[0] - margin * y_range, data_ylim[1] + margin * y_range)
            if Z_RANGE is not None:
                ax.set_zlim(Z_RANGE)
            else:
                ax.set_zlim(data_zlim[0] - margin * z_range, data_zlim[1] + margin * z_range)
            update_axis_visibility()
            print("Auto-fitted to data bounds")
            
        elif event.key == 'v':
            # Toggle view mode
            state['current_view_mode'] = 'narrow' if state['current_view_mode'] == 'wide' else 'wide'
            apply_view_mode(state['current_view_mode'])
            update_tick_format()
            print(f"Switched to {state['current_view_mode']} view mode")
        elif event.key == '+' or event.key == '=':
            # Zoom in
            zoom_factor = 0.8
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            zlim = ax.get_zlim()
            
            x_center = (xlim[0] + xlim[1]) / 2
            y_center = (ylim[0] + ylim[1]) / 2
            z_center = (zlim[0] + zlim[1]) / 2
            
            x_half_range = (xlim[1] - xlim[0]) * zoom_factor / 2
            y_half_range = (ylim[1] - ylim[0]) * zoom_factor / 2
            z_half_range = (zlim[1] - zlim[0]) * zoom_factor / 2
            
            ax.set_xlim(x_center - x_half_range, x_center + x_half_range)
            ax.set_ylim(y_center - y_half_range, y_center + y_half_range)
            ax.set_zlim(z_center - z_half_range, z_center + z_half_range)
            update_axis_visibility()
            
        elif event.key == '-' or event.key == '_':
            # Zoom out
            zoom_factor = 1.25
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            zlim = ax.get_zlim()
            
            x_center = (xlim[0] + xlim[1]) / 2
            y_center = (ylim[0] + ylim[1]) / 2
            z_center = (zlim[0] + zlim[1]) / 2
            
            x_half_range = (xlim[1] - xlim[0]) * zoom_factor / 2
            y_half_range = (ylim[1] - ylim[0]) * zoom_factor / 2
            z_half_range = (zlim[1] - zlim[0]) * zoom_factor / 2
            
            # Limit zoom out to data bounds with margin
            margin = 0.2
            x_max_range = (data_xlim[1] - data_xlim[0]) * (1 + margin)
            y_max_range = (data_ylim[1] - data_ylim[0]) * (1 + margin)
            z_max_range = (data_zlim[1] - data_zlim[0]) * (1 + margin)
            
            x_half_range = min(x_half_range, x_max_range / 2)
            y_half_range = min(y_half_range, y_max_range / 2)
            z_half_range = min(z_half_range, z_max_range / 2)
            
            ax.set_xlim(x_center - x_half_range, x_center + x_half_range)
            ax.set_ylim(y_center - y_half_range, y_center + y_half_range)
            ax.set_zlim(z_center - z_half_range, z_center + z_half_range)
            update_axis_visibility()
    
    # Simple zoom implementation for 3D plots
    def on_scroll(event):
        """Handle mouse scroll for zoom - just change the view limits"""
        # Get current view limits
        xlim = list(ax.get_xlim())
        ylim = list(ax.get_ylim())
        zlim = list(ax.get_zlim())
        
        # Determine zoom direction
        if event.button == 'up':
            scale_factor = 0.9  # Zoom in - make view smaller
        else:
            scale_factor = 1.1  # Zoom out - make view larger
        
        # Get the center of current view
        x_center = (xlim[0] + xlim[1]) / 2
        y_center = (ylim[0] + ylim[1]) / 2
        z_center = (zlim[0] + zlim[1]) / 2
        
        # Calculate new ranges from center
        x_half_range = (xlim[1] - xlim[0]) * scale_factor / 2
        y_half_range = (ylim[1] - ylim[0]) * scale_factor / 2
        z_half_range = (zlim[1] - zlim[0]) * scale_factor / 2
        
        # Calculate new limits
        new_xlim = [x_center - x_half_range, x_center + x_half_range]
        new_ylim = [y_center - y_half_range, y_center + y_half_range]
        new_zlim = [z_center - z_half_range, z_center + z_half_range]
        
        # Prevent over-zooming out
        if scale_factor > 1:  # Zooming out
            x_range = new_xlim[1] - new_xlim[0]
            y_range = new_ylim[1] - new_ylim[0]
            z_range = new_zlim[1] - new_zlim[0]
            
            # Check against data bounds with margin
            max_x_range = (data_xlim[1] - data_xlim[0]) * 1.5
            max_y_range = (data_ylim[1] - data_ylim[0]) * 1.5
            max_z_range = (data_zlim[1] - data_zlim[0]) * 1.5
            
            if x_range > max_x_range or y_range > max_y_range or z_range > max_z_range:
                return  # Don't zoom out further
        
        # Apply the new limits
        ax.set_xlim(new_xlim)
        ax.set_ylim(new_ylim)
        ax.set_zlim(new_zlim)
        
        # Update the display
        update_axis_visibility()
    
    def on_release(event):
        """Zooming or panning with the mouse buttons changes the limits too"""
        if ax.drawn_limits != get_limits(ax):
            update_axis_visibility()
    
    # Connect event handlers
    fig.canvas.mpl_connect('key_press_event', on_key)
    fig.canvas.mpl_connect('scroll_event', on_scroll)
    fig.canvas.mpl_connect('button_release_event', on_release)
    
    # Add custom save button to toolbar
    # Position the button
    ax_button = plt.axes([0.81, 0.02, 0.15, 0.04])
    btn_save = Button(ax_button, 'Save High-Res', color='lightblue', hovercolor='skyblue')
    btn_save.on_clicked(lambda x: save_custom())
    
    # Leave the button out of saved figures, also when saving with 's' or from the toolbar
    savefig_with_button = fig.savefig
    def savefig_without_button(*args, **kwargs):
        ax_button.set_visible(False)
        try:
            return savefig_with_button(*args, **kwargs)
        finally:
            ax_button.set_visible(True)
    fig.savefig = savefig_without_button
    
    # Adjust main plot to make room for button
    plt.subplots_adjust(top=0.95, bottom=0.10, right=0.95, left=0.05)
    
    # Show interactive plot
    plt.show()
    
    print(f"\nMethod used: {method_names[SMOOTHING_METHOD]}")
    if INTERPOLATION_FACTOR > 1:
        print(f"K-point density increased by factor of {INTERPOLATION_FACTOR}")
    
    print(f"\n📌 KEY FEATURES:")
    print("   • View modes: Press 'v' to toggle wide/narrow views")
    print("   • Zoom: Changes view range, plot stays within axis boundaries")
    print("   • Z-axis label positioning adjusted to avoid overlap")
    print("   • Z-axis range and tick spacing can be controlled via Z_RANGE and Z_TICK_STEP")
    print("   • State stored in dictionary to avoid Python scope issues")
    
    print(f"\nPerformance tip: If interaction is slow, try:")
    print(f"  • Reducing INTERPOLATION_FACTOR (currently {INTERPOLATION_FACTOR})")
    print(f"  • Setting GUI_QUALITY to 'low' (currently '{GUI_QUALITY}')")
    print(f"  • Limiting k-space range with KX_RANGE/KY_RANGE")
    print(f"\nEstimated speedup factors:")
    print(f"  • INTERPOLATION_FACTOR 2 vs 4: ~4x faster")
    print(f"  • Quality 'low' vs 'medium': ~2-3x faster")
    print(f"  • Limiting k-range to 50%: ~4x faster")

else:
    print(f"\nCreating separate high-quality figures...")
    
    # ===== FRONT VIEW =====
    fig_front = plt.figure(figsize=figure_size)
    ax_front = fig_front.add_subplot(111, projection='3d')
    
    print("  Creating Front View...")
    setup_publication_subplot(ax_front, elev=5, azim=0, show_xlabel=True, view_name="Front")
    
    # Minimal clean layout for Front View
    plt.subplots_adjust(top=0.95, bottom=0.05, right=0.95, left=0.05)
    
    # Save Front View
    front_filename = 'front_view_bands.png'
    fig_front.savefig(front_filename, 
                      dpi=600,
                      bbox_inches='tight', 
                      pad_inches=0.1,
                      facecolor='white', 
                      edgecolor='none')
    
    # Also save as PDF
    front_pdf = 'front_view_bands.pdf'
    fig_front.savefig(front_pdf,
                      format='pdf',
                      bbox_inches='tight',
                      pad_inches=0.1,
                      facecolor='white',
                      edgecolor='none')
    
    plt.close(fig_front)
    
    # ===== PERSPECTIVE VIEW 1 =====
    fig_persp = plt.figure(figsize=figure_size)
    ax_persp = fig_persp.add_subplot(111, projection='3d')
    
    print("  Creating Perspective View...")
    setup_publication_subplot(ax_persp, elev=25, azim=45, show_xlabel=True, view_name="Perspective")
    
    # Minimal clean layout for Perspective View
    plt.subplots_adjust(top=0.95, bottom=0.05, right=0.95, left=0.05)
    
    # Save Perspective View
    persp_filename = 'perspective_view_bands.png'
    fig_persp.savefig(persp_filename, 
                      dpi=600,
                      bbox_inches='tight', 
                      pad_inches=0.1,
                      facecolor='white', 
                      edgecolor='none')
    
    # Also save as PDF
    persp_pdf = 'perspective_view_bands.pdf'
    fig_persp.savefig(persp_pdf,
                      format='pdf',
                      bbox_inches='tight',
                      pad_inches=0.1,
                      facecolor='white',
                      edgecolor='none')
    
    plt.close(fig_persp)
    
    print(f"\nCLEAN PUBLICATION FIGURES SAVED:")
    print(f"   Front View PNG: '{front_filename}' (600 DPI)")
    print(f"   Front View PDF: '{front_pdf}' (vector)")
    print(f"   Perspective PNG: '{persp_filename}' (600 DPI)")  
    print(f"   Perspective PDF: '{persp_pdf}' (vector)")
    
    print(f"Method used: {method_names[SMOOTHING_METHOD]}")
    if INTERPOLATION_FACTOR > 1:
        print(f"K-point density increased by factor of {INTERPOLATION_FACTOR} for publication quality")

print("\n" + "="*70)
print("SUMMARY OF SETTINGS:")
print("="*70)
print(f"Mode: {'INTERACTIVE GUI' if GUI_MODE else 'SAVE FIGURES'}")
if GUI_MODE:
    print(f"GUI Quality: {GUI_QUALITY}")
    print(f"GUI Interpolation: {INTERPOLATION_FACTOR}x (lower = faster interaction)")
else:
    print(f"Save Interpolation: {INTERPOLATION_FACTOR}x (high quality)")
print(f"Units of the k-axes: {'1/Å' if B_VECTORS is not None else 'fractional'} (KX and KY ranges below are fractional)")
print(f"Fermi projection: {'ENABLED' if SHOW_FERMI_PROJECTION else 'DISABLED'}")
if KX_RANGE is not None:
    print(f"KX range limited to: [{KX_RANGE[0]:.3f}, {KX_RANGE[1]:.3f}]")
else:
    print(f"KX range: Full data range [{kx_mesh.min():.3f}, {kx_mesh.max():.3f}]")
if KY_RANGE is not None:
    print(f"KY range limited to: [{KY_RANGE[0]:.3f}, {KY_RANGE[1]:.3f}]")
else:
    print(f"KY range: Full data range [{ky_mesh.min():.3f}, {ky_mesh.max():.3f}]")

# Show energy range information
energy_min = min(np.nanmin(VBM_mesh), np.nanmin(CBM_mesh))
energy_max = max(np.nanmax(VBM_mesh), np.nanmax(CBM_mesh))
if Z_RANGE is not None:
    print(f"Energy range limited to: [{Z_RANGE[0]:.3f}, {Z_RANGE[1]:.3f}] eV")
else:
    print(f"Energy range: Full data range [{energy_min:.3f}, {energy_max:.3f}] eV")
if Z_TICK_STEP is not None:
    print(f"Energy tick spacing: {Z_TICK_STEP} eV")
else:
    print(f"Energy tick spacing: Automatic")

if GUI_MODE:
    total_points = kx_mesh.shape[0] * kx_mesh.shape[1]
    print(f"Total grid points: {total_points:,}")
    if total_points > 100000:
        print("⚠️  High point count may cause slow interaction!")
print("="*70)
