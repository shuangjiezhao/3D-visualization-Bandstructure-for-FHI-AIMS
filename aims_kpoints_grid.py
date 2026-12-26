#!/usr/bin/env python3
"""
FHI-aims version: Extracts k-points and HOMO/LUMO eigenvalues from band files.
Creates KX.grd, KY.grd, BAND_HOMO.grd, BAND_LUMO.grd for visualization.
"""

import numpy as np
import glob
import re
import sys
from pathlib import Path

def detect_soc(directory="."):
    """Check if SOC calculation based on presence of .no_soc files."""
    no_soc_files = glob.glob(f"{directory}/band*.out.no_soc")
    return len(no_soc_files) > 0

def list_band_files(directory=".", spin=1):
    """Band files of one spin channel as {segment number: filename}.

    FHI-aims names them band<spin><segment>.out, with the segment padded to
    three digits, so band1002.out is spin 1, segment 2. Sorting by segment number
    keeps the k-point order right beyond 999 segments, where names get longer.
    """
    files = {}
    for path in Path(directory).glob(f"band{spin}*.out"):
        match = re.fullmatch(rf"band{spin}(\d{{3,}})\.out", path.name)
        if match:
            files[int(match.group(1))] = str(path)
    return dict(sorted(files.items()))

def parse_band_files(directory=".", soc=False):
    """Parse all band files and extract k-points and eigenvalues.

    In a spin-polarized calculation without SOC, both spin channels are read and
    the states of each k-point are merged in order of energy, so every k-point
    appears once.
    """
    spin_up = list_band_files(directory, 1)
    spin_down = list_band_files(directory, 2)
    
    if not spin_up:
        raise ValueError("No band files found in directory")
    
    print(f"Found {len(spin_up) + len(spin_down)} band files")
    print(f"SOC calculation: {soc}")
    
    if soc and spin_down:
        # With SOC, band1*.out already holds all states
        print("Ignoring band2*.out: with SOC, band1*.out contains all states")
        spin_down = {}
    if spin_down:
        print("Spin-polarized calculation: merging both spin channels")
        if spin_up.keys() != spin_down.keys():
            missing = sorted(spin_up.keys() ^ spin_down.keys())
            raise ValueError(f"Band segments {missing} exist for one spin channel only")
    
    all_kpoints = []
    all_eigenvalues = []
    all_occupations = []
    
    for segment, band_file in spin_up.items():
        kpoints, eigenvalues, occupations = parse_single_band_file(band_file)
        if spin_down:
            kpoints2, eigenvalues2, occupations2 = parse_single_band_file(spin_down[segment])
            if kpoints != kpoints2:
                raise ValueError(f"{band_file} and {spin_down[segment]} have different k-points")
            eigenvalues = [a + b for a, b in zip(eigenvalues, eigenvalues2)]
            occupations = [a + b for a, b in zip(occupations, occupations2)]
        all_kpoints.extend(kpoints)
        all_eigenvalues.extend(eigenvalues)
        all_occupations.extend(occupations)
    
    if not all_kpoints:
        raise ValueError("The band files contain no k-points")
    if len({len(e) for e in all_eigenvalues}) > 1:
        raise ValueError("The band files have different numbers of bands. "
                         "Are files from another calculation in this directory?")
    
    kpoints = np.array(all_kpoints)
    eigenvalues = np.array(all_eigenvalues)
    occupations = np.array(all_occupations)
    
    if spin_down:
        order = np.argsort(eigenvalues, axis=1, kind="stable")
        eigenvalues = np.take_along_axis(eigenvalues, order, axis=1)
        occupations = np.take_along_axis(occupations, order, axis=1)
    
    return kpoints, eigenvalues, occupations

def parse_single_band_file(filename):
    """Parse a single band file and return k-points, eigenvalues, and occupations."""
    kpoints = []
    eigenvalues = []
    occupations = []
    
    with open(filename, 'r') as f:
        for number, line in enumerate(f, start=1):
            parts = line.split()
            if len(parts) < 4:
                continue
            
            try:
                values = [float(p) for p in parts]
            except ValueError as e:
                raise ValueError(f"{filename}, line {number}: {e}") from None
            
            # Columns: index, kx, ky, kz, then pairs of (occupation, eigenvalue)
            if len(values) % 2:
                raise ValueError(f"{filename}, line {number}: incomplete line")
            kpoints.append(values[1:4])
            occupations.append(values[4::2])
            eigenvalues.append(values[5::2])
    
    return kpoints, eigenvalues, occupations

def find_homo_lumo_indices(occupations, electrons=None):
    """Find HOMO and LUMO band indices based on occupations.

    The filled bands are counted at every k-point from the sum of the occupations.
    That also works at a Dirac point, where the two touching bands are both half
    filled. If the count is the same everywhere, the HOMO is the last filled band
    and the LUMO the next one.

    If a band crosses the Fermi level, as in doped graphene, the count depends on
    the k-point. Then electrons, the number of electrons in the cell, decides: the
    HOMO is the band that they fill in the undoped material, so that both cones are
    found wherever the Fermi level is. Without electrons, the HOMO is the highest
    band that is filled at any k-point.

    Returns -1 for a band that does not exist.
    """
    occupations = np.array(occupations)
    n_bands = occupations.shape[1]
    
    # A full state holds 2 electrons, or 1 if spin channels are separate or with SOC
    full = 2.0 if occupations.max() > 1.5 else 1.0
    n_filled = np.rint(occupations.sum(axis=1) / full).astype(int)
    lowest, highest = n_filled.min(), n_filled.max()
    
    # Small k-regions can lie completely inside a doped pocket, which holds one band (two
    # states if spins are separate). A larger difference means that the band files do not
    # contain all states, for example no core states, and the electrons cannot be used.
    pocket = 1 if full == 2.0 else 2
    n_expected = None if electrons is None else int(electrons / full + 1e-6)
    if n_expected is not None and not lowest - pocket <= n_expected <= highest + pocket:
        print(f"Note: {electrons:g} electrons do not fit the {lowest} to {highest} filled bands in "
              "the band files, so only the occupations are used.")
        n_expected = None
    
    if lowest == highest and n_expected in (None, lowest):
        homo_idx = lowest - 1
    else:
        print(f"WARNING: between {lowest} and {highest} bands are filled, depending on the k-point.")
        print("  A band crosses the Fermi level, so there is no gap between occupied and empty states.")
        if n_expected is not None:
            homo_idx = n_expected - 1
            print(f"  HOMO = band {n_expected}, the last one that {electrons:g} electrons fill, LUMO = the band above it.")
        else:
            homo_idx = np.flatnonzero(np.any(occupations > full / 2, axis=0)).max(initial=-1)
            print("  HOMO = highest band filled at any k-point, LUMO = the band above it.")
            print("  In n-doped graphene this misses the lower cone. With the main FHI-aims output in this folder,")
            print("  the electrons can be counted and both cones are found.")
    
    lumo_idx = homo_idx + 1
    if lumo_idx >= n_bands:
        lumo_idx = -1
    return int(homo_idx), int(lumo_idx)

def check_fermi_reference(eigenvalues, occupations, tolerance=0.05):
    """True if filled states lie below zero and empty states above it."""
    full = 2.0 if occupations.max() > 1.5 else 1.0
    filled = occupations > 0.9 * full
    empty = occupations < 0.1 * full
    return not (np.any(eigenvalues[filled] > tolerance) or np.any(eigenvalues[empty] < -tolerance))

def find_output_file(preferred="aims.out"):
    """Return the main FHI-aims output file, or None if there is none."""
    if Path(preferred).exists():
        return preferred
    for f in sorted(glob.glob("*.out")):
        if "band" not in f:
            return f
    return None

def read_vbm_cbm_from_output(output_file="aims.out", soc=False):
    """Read VBM and CBM values from FHI-aims output file."""
    vbm, cbm = None, None
    # Example: "Highest occupied state (VBM) at     -8.19345940 eV (relative to internal zero)"
    value_pattern = re.compile(r"\bat\s+(\S+)\s+eV")
    
    try:
        with open(output_file, 'r') as f:
            lines = f.readlines()
        
        # If SOC, we need to find the SOC-specific values
        in_soc_section = False
        
        for line in lines:
            if "STARTING SECOND VARIATIONAL SOC CALCULATION" in line:
                in_soc_section = True
            
            if soc and in_soc_section:
                if "Highest occupied state (VBM)" in line:
                    vbm = float(value_pattern.search(line).group(1))
                if "Lowest unoccupied state (CBM)" in line:
                    cbm = float(value_pattern.search(line).group(1))
            elif not soc and not in_soc_section:
                if "Highest occupied state (VBM)" in line:
                    vbm = float(value_pattern.search(line).group(1))
                if "Lowest unoccupied state (CBM)" in line:
                    cbm = float(value_pattern.search(line).group(1))
        
        return vbm, cbm
    except (OSError, AttributeError, ValueError):
        print("Warning: Could not read VBM/CBM from output file")
        return None, None

def read_fermi_energy(output_file="aims.out", soc=False):
    """Read Fermi energy from FHI-aims output file."""
    found = find_output_file(output_file)
    if found is None:
        print("Warning: No output file found")
        return None
    if found != output_file:
        output_file = found
        print(f"Using output file: {output_file}")
    
    fermi_energy = None
    value_pattern = re.compile(r"[-]?(\d+)?\.\d+([E,e][-,+]?\d+)?")
    
    try:
        with open(output_file, 'r') as f:
            lines = f.readlines()
        
        in_soc_section = False
        
        for line in lines:
            if "STARTING SECOND VARIATIONAL SOC CALCULATION" in line:
                in_soc_section = True
            
            # The value is printed in every SCF cycle; the last one is converged
            if soc and in_soc_section:
                if "Chemical potential (Fermi level)" in line:
                    match = value_pattern.search(line)
                    if match:
                        fermi_energy = float(match.group())
            elif not soc and not in_soc_section:
                if "Chemical potential (Fermi level)" in line:
                    match = value_pattern.search(line)
                    if match:
                        fermi_energy = float(match.group())
                # Handle MD_light format
                elif "| Chemical Potential                          :" in line:
                    match = value_pattern.search(line)
                    if match:
                        fermi_energy = float(match.group())
        
        if fermi_energy is not None:
            print(f"Found Fermi energy: {fermi_energy} eV")
        else:
            print("Warning: Fermi energy not found in output")
            
        return fermi_energy
    except Exception as e:
        print(f"Warning: Could not read Fermi energy from output file: {e}")
        return None

def read_electron_count(output_file="aims.out"):
    """Read the number of electrons in the cell from the FHI-aims output, or return None."""
    found = find_output_file(output_file)
    if found is None:
        return None
    # The first line is the number that FHI-aims normalizes the density to
    patterns = (r"Formal number of electrons \(from input files\)\s*:\s*([\d.]+)",
                r"and a total of\s+([\d.]+)\s+electrons")
    try:
        with open(found, 'r', errors='replace') as f:
            text = f.read()
    except OSError:
        return None
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return float(match.group(1))
    return None

def save_grid_file(data, filename):
    """Save data to grid file format."""
    with open(filename, 'w') as f:
        for value in data:
            f.write(f"{value:16.8f}\n")

def main(output_file="aims.out"):
    # Detect if SOC calculation
    soc = detect_soc()
    
    print("Parsing FHI-aims band files...")
    kpoints, eigenvalues, occupations = parse_band_files(".", soc)
    print(f"Total k-points: {len(kpoints)}")
    
    # Lines that overlap give the same k-point twice; keep the first
    _, first = np.unique(np.round(kpoints, 7), axis=0, return_index=True)
    if len(first) < len(kpoints):
        print(f"Removed {len(kpoints) - len(first)} duplicate k-points")
        first.sort()
        kpoints, eigenvalues, occupations = kpoints[first], eigenvalues[first], occupations[first]
    if np.ptp(kpoints[:, 2]) > 1e-6:
        print("WARNING: kz is not constant, but only kx and ky are saved")
    
    # Extract kx, ky (fractional, in units of the reciprocal lattice vectors)
    kx = kpoints[:, 0]
    ky = kpoints[:, 1]
    
    # Find HOMO and LUMO
    homo_idx, lumo_idx = find_homo_lumo_indices(occupations, read_electron_count(output_file))
    print(f"HOMO band index: {homo_idx}")
    print(f"LUMO band index: {lumo_idx}")
    
    if homo_idx >= 0 and lumo_idx >= 0:
        # Extract HOMO and LUMO eigenvalues
        homo_energies = eigenvalues[:, homo_idx]
        lumo_energies = eigenvalues[:, lumo_idx]
        
        # Note: FHI-aims band files already have eigenvalues referenced to Fermi level
        # So we do NOT need to subtract Fermi energy again!
        fermi_energy = read_fermi_energy(output_file, soc)
        if fermi_energy is not None:
            print(f"Fermi energy from output: {fermi_energy} eV")
            print("Note: Band files already reference eigenvalues to Fermi level")
        if not check_fermi_reference(eigenvalues, occupations):
            print("WARNING: filled states above 0 eV or empty states below 0 eV found.")
            print("  The band energies do not seem to be relative to the Fermi level.")
        
        # Save k-point grids together with the bands, so that they always match
        save_grid_file(kx, "KX.grd")
        save_grid_file(ky, "KY.grd")
        print("Saved KX.grd and KY.grd")
        
        # Save band grids (already Fermi-referenced)
        save_grid_file(homo_energies, "BAND_HOMO.grd")
        save_grid_file(lumo_energies, "BAND_LUMO.grd")
        print("Saved BAND_HOMO.grd and BAND_LUMO.grd")
        
        # Print some statistics
        print(f"\nHOMO energy range: [{np.min(homo_energies):.4f}, {np.max(homo_energies):.4f}] eV")
        print(f"LUMO energy range: [{np.min(lumo_energies):.4f}, {np.max(lumo_energies):.4f}] eV")
        print(f"Band gap (lowest LUMO - highest HOMO): {np.min(lumo_energies) - np.max(homo_energies):.4f} eV")
        print(f"Direct gap range: [{np.min(lumo_energies - homo_energies):.4f}, {np.max(lumo_energies - homo_energies):.4f}] eV")
    else:
        sys.exit("Error: Could not determine HOMO/LUMO bands. No .grd files were written.")

if __name__ == "__main__":
    # The output file can be given as argument
    if len(sys.argv) > 1:
        output_file = sys.argv[1]
    else:
        output_file = find_output_file() or "aims.out"
    
    try:
        main(output_file)
    except ValueError as e:
        sys.exit(f"Error: {e}")
