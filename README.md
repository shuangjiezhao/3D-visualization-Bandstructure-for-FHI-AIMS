
# 3D Band Structure Workflow for FHI-aims

This repository provides a Python-based toolkit for generating and visualizing **3D band structure surfaces** from **FHI-aims** simulations. It is ideal for exploring fine band features like Dirac cones and small band gaps in 2D or layered systems.

---

## 📁 Contents

| File | Description |
|------|-------------|
| `kpoints_gui_weighted.py` | GUI tool to generate two-tier FHI-aims `output band` lines around a symmetry point (e.g., Γ, K, M). |
| `aims_kpoints_grid.py`    | Parses FHI-aims `band*.out` files, extracts k-points and eigenvalues, and creates `.grd` files for visualization. |
| `visualization.py`        | Visualizes HOMO/LUMO surfaces over reciprocal space from `.grd` data. |

---

## 🧪 Workflow Overview

1. Generate `output band` lines using the GUI.
2. Run the FHI-aims calculation to obtain `band*.out` files.
3. Extract k-points and band energies using `aims_kpoints_grid.py`.
4. Visualize the 3D band surfaces using `visualization.py`.

---

## 🔹 Step 1: Generate Band Lines with GUI

Run:

```bash
python3 kpoints_gui_weighted.py
```

### 🎛️ GUI Features:

- Define the symmetry center point (G, K, or M).
- Set `sparse` and `dense` x-ranges for a two-tier k-point scan.
- Automatically ensures that the high-symmetry point is included, both in the lines and in the points along them. If needed, a few points per line are added or the Y range is moved by less than half a step. The tool tells you when it does this.
- `K` is (1/3, 1/3), which holds for hexagonal cells with 120° between `a1` and `a2`. With 60°, K is at (1/3, 2/3) instead.
- Removes duplicate lines and highlights the center line.
- Visual preview available.
- Saves formatted `output band ...` lines for inclusion in FHI-aims control files.

📄 **Output:** A `.txt` file with all `output band` lines, ready to be copied into your FHI-aims input file.

---

## 🔹 Step 2: Run FHI-aims with Band Line Output

- Place the generated band lines into your `control.in` file.
- Run the FHI-aims calculation as usual.
- Ensure that `band*.out` files are generated in the directory.

---

## 🔹 Step 3: Extract HOMO/LUMO from Band Files

Run:

```bash
python3 aims_kpoints_grid.py
```

This will:

- Auto-detect SOC vs non-SOC calculations.
- Read `band*.out` files and the main `aims.out`.
- Merge both spin channels of a spin-polarized calculation, so that HOMO and LUMO are the highest filled and lowest empty state of either spin.
- Identify HOMO and LUMO band indices, also where the two bands touch (Dirac point).
- Warn if a band crosses the Fermi level, as in doped graphene. There is no gap in that case. HOMO and LUMO are then chosen by the number of electrons in `aims.out`, so that both cones are plotted. Without `aims.out`, HOMO is the highest band that is filled at any k-point, which misses the lower cone if graphene is n-doped.
- Save:

| File | Content |
|------|---------|
| `KX.grd`, `KY.grd` | k-point coordinates, in units of the reciprocal lattice vectors (as in `control.in`), not Å⁻¹ |
| `BAND_HOMO.grd` | HOMO energies |
| `BAND_LUMO.grd` | LUMO energies |

> Energies are already referenced to the Fermi level by FHI-aims.

---

## 🔹 Step 4: Visualize 3D Band Surfaces

Run:

```bash
python3 visualization.py
```

Features:

- 3D surface plots of HOMO and LUMO over k-space.
- Detect band gaps, crossings, and curvature.
- Ideal for visualizing Dirac cones or flat bands.
- Without a display (for example on a cluster), the figures are saved to files instead.

The surfaces are interpolated between the computed k-points. The script prints the band gap at the computed k-points and the gap of the drawn surfaces. Report the first one.

### Units of the k-axes

By default the axes show true k-vectors in Å⁻¹ (including the factor 2π), with equal scales along kx and ky, so cones have their true shape. The lattice is read from `geometry.in` in the same folder, so run the script in the folder of the calculation or copy that file next to the `.grd` files. Without it, the script says so and uses fractional axes.

Set `K_UNITS = 'fractional'` at the top of the script for axes in multiples of b1 and b2. For a hexagonal cell this draws the 60° between b1 and b2 as 90°, which stretches a round cone by up to 1.7 times in one direction. `KX_RANGE` and `KY_RANGE` are always fractional.

Settings such as the energy range (`Z_RANGE`, ±0.8 eV by default) are at the top of the script. Energies outside `Z_RANGE` are not drawn; set it to `None` to see the full bands.

---

## 📥 Requirements

Install dependencies with:

```bash
pip install numpy scipy matplotlib
```

Also requires `tkinter` (for the GUI).

Run the tests with `python3 -m pytest tests` (needs `pytest`).

---

## 📄 License

MIT License — Free to use, modify, and share.

---
