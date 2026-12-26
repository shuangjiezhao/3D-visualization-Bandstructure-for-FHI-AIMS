"""Tests with an analytic graphene model, whose bands touch exactly at K.

Run with: python3 -m pytest tests
"""
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import tkinter  # noqa: F401
except ImportError:  # the line generator itself does not need a window
    stub = types.ModuleType("tkinter")
    stub.filedialog = stub.messagebox = None
    sys.modules["tkinter"] = stub

import aims_kpoints_grid as grid
import kpoints_gui_weighted as lines

K = 1 / 3
XS = [0.28, 0.31, K, 0.35, 0.38]
YS = np.linspace(0, 0.5, 43)  # contains K


def cone(k1, k2, gap=0.0, t=2.7):
    f = 1 + np.exp(2j * np.pi * k1) + np.exp(-2j * np.pi * k2)
    return np.sqrt((t * abs(f)) ** 2 + (gap / 2) ** 2)


def occupation(energy, width=0.01):
    return 1 / (1 + np.exp(np.clip(energy / width, -500, 500)))


def write_bands(path, gap=0.0, shift=0.0, spin=1, full=2, copies=1, xs=XS, start=1):
    for i, x in enumerate(xs):
        with open(path / f"band{spin}{i + start:03d}.out", "w") as f:
            for j, y in enumerate(YS):
                e = cone(x, y, gap)
                energies = np.repeat(np.array([-15, -8, -e, e, 9, 12]) + shift, copies)
                f.write(f"{j + 1:5d} {x:12.7f} {y:12.7f} {0:12.7f}")
                for energy in energies:
                    f.write(f" {full * occupation(energy):9.5f} {energy:14.5f}")
                f.write("\n")


def run(path):
    result = subprocess.run([sys.executable, str(ROOT / "aims_kpoints_grid.py")],
                            cwd=path, capture_output=True, text=True)
    names = ("KX", "KY", "BAND_HOMO", "BAND_LUMO")
    data = [np.loadtxt(path / f"{n}.grd") if (path / f"{n}.grd").exists() else None for n in names]
    return result, data


@pytest.mark.parametrize("gap", [0.0, 0.02, 0.5])
def test_homo_lumo_are_the_two_cones(tmp_path, gap):
    write_bands(tmp_path, gap=gap)
    _, (kx, ky, homo, lumo) = run(tmp_path)
    np.testing.assert_allclose(homo, -cone(kx, ky, gap), atol=2e-5)
    np.testing.assert_allclose(lumo, cone(kx, ky, gap), atol=2e-5)


def test_spin_channels_are_merged(tmp_path):
    write_bands(tmp_path, gap=1.0, shift=0.1, spin=1, full=1)
    write_bands(tmp_path, gap=1.0, shift=-0.1, spin=2, full=1)
    _, (kx, ky, homo, lumo) = run(tmp_path)
    assert len(kx) == len(XS) * len(YS)
    np.testing.assert_allclose(homo, 0.1 - cone(kx, ky, 1.0), atol=2e-5)
    np.testing.assert_allclose(lumo, cone(kx, ky, 1.0) - 0.1, atol=2e-5)


def test_soc_uses_only_the_first_set_of_files(tmp_path):
    write_bands(tmp_path, gap=0.02, full=1, copies=2)
    write_bands(tmp_path, gap=5.0, spin=2, full=1, copies=2)
    (tmp_path / "band1001.out.no_soc").touch()
    _, (kx, ky, homo, lumo) = run(tmp_path)
    assert len(kx) == len(XS) * len(YS)
    np.testing.assert_allclose(homo, -cone(kx, ky, 0.02), atol=2e-5)
    np.testing.assert_allclose(lumo, cone(kx, ky, 0.02), atol=2e-5)


def test_band_crossing_the_fermi_level_gives_a_warning(tmp_path):
    write_bands(tmp_path, shift=-0.15)
    result, _ = run(tmp_path)
    assert "crosses the Fermi level" in result.stdout


@pytest.mark.parametrize("shift", [-0.15, 0.15])
@pytest.mark.parametrize("full, copies, electrons", [(2, 1, 6), (1, 2, 6)])  # without and with SOC
def test_both_cones_are_found_in_doped_graphene(tmp_path, shift, full, copies, electrons):
    write_bands(tmp_path, shift=shift, full=full, copies=copies)
    if copies == 2:
        (tmp_path / "band1001.out.no_soc").touch()
    (tmp_path / "aims.out").write_text(
        f"  | Formal number of electrons (from input files) :      {electrons:.10f}\n")
    result, (kx, ky, homo, lumo) = run(tmp_path)
    assert "crosses the Fermi level" in result.stdout
    np.testing.assert_allclose(homo, shift - cone(kx, ky), atol=2e-5)
    np.testing.assert_allclose(lumo, shift + cone(kx, ky), atol=2e-5)


def test_region_inside_the_doped_pocket():
    occupations = np.array([[2.0, 2.0, 2.0, 0.0]] * 3)
    assert grid.find_homo_lumo_indices(occupations) == (2, 3)
    assert grid.find_homo_lumo_indices(occupations, electrons=4) == (1, 2)


def test_electrons_are_ignored_if_core_states_are_missing():
    occupations = np.array([[2.0, 2.0, 0.0, 0.0]] * 3)
    assert grid.find_homo_lumo_indices(occupations, electrons=12) == (1, 2)


def test_electron_count_from_the_main_output(tmp_path):
    out = tmp_path / "aims.out"
    out.write_text("  The structure contains        2 atoms,  and a total of         64.000 electrons.\n")
    assert grid.read_electron_count(out) == 64
    out.write_text(out.read_text() + "  | Formal number of electrons (from input files) :      63.9000000000\n")
    assert grid.read_electron_count(out) == 63.9
    out.write_text("nothing\n")
    assert grid.read_electron_count(out) is None


def test_energies_without_fermi_reference_give_a_warning():
    energies = np.array([[-9.0, -5.0, -4.0, 1.0]])
    occupations = np.array([[2.0, 2.0, 0.0, 0.0]])
    assert not grid.check_fermi_reference(energies, occupations)
    assert grid.check_fermi_reference(energies + 4.5, occupations)


def test_more_than_999_lines_stay_in_order(tmp_path):
    for name in ("band1001.out", "band1100.out", "band1999.out", "band11000.out", "band11001.out"):
        (tmp_path / name).touch()
    assert list(grid.list_band_files(tmp_path)) == [1, 100, 999, 1000, 1001]


def test_overlapping_lines_are_removed(tmp_path):
    write_bands(tmp_path, xs=XS + [K])
    _, (kx, *_) = run(tmp_path)
    assert len(kx) == len(XS) * len(YS)


def test_failure_leaves_no_half_written_results(tmp_path):
    write_bands(tmp_path)
    (tmp_path / "band1002.out").write_text("1 0.1 0.1 0.0 2.0 *********\n")
    result, data = run(tmp_path)
    assert result.returncode != 0
    assert "band1002.out, line 1" in result.stderr
    assert data == [None] * 4


def test_values_from_the_main_output(tmp_path):
    out = tmp_path / "aims.out"
    out.write_text(
        "  | Chemical potential (Fermi level):    -5.00000000 eV\n"
        "  Highest occupied state (VBM) at     -8.19345940 eV (relative to internal zero)\n"
        "  Lowest unoccupied state (CBM) at    -3.62542909 eV (relative to internal zero)\n"
        "  | Chemical potential (Fermi level):    -5.90347327 eV\n")
    assert grid.read_vbm_cbm_from_output(out) == (-8.1934594, -3.62542909)
    assert grid.read_fermi_energy(out) == -5.90347327


@pytest.mark.parametrize("center, x_range, y_range, points", [
    ("G", "-0.05,0.05", "0.0,0.5", 41),
    ("K", "0.283,0.383", "0.0,0.5", 41),
    ("K", "0.283,0.383", "0.283,0.383", 41),
    ("K", "0.283,0.383", "0.5,0.0", 20),
    ("M", "0.45,0.55", "-0.2,0.2", 40),
])
def test_center_point_is_calculated(tmp_path, center, x_range, y_range, points):
    result, _ = lines.generate_band_lines(center, "-0.2,0.6", 10, x_range, 10, y_range, points,
                                          tmp_path / "lines.txt")
    distance = np.inf
    for line in result:
        fields = line.split()
        start, end = np.array(fields[2:5], float), np.array(fields[5:8], float)
        k = start + np.linspace(0, 1, int(fields[8]))[:, None] * (end - start)
        distance = min(distance, np.abs(k - lines.CENTERS[center]).max(axis=1).min())
    assert distance < 1e-9


def test_dense_range_must_contain_the_center_point(tmp_path):
    with pytest.raises(ValueError, match="does not contain K"):
        lines.generate_band_lines("K", "-0.2,0.2", 10, "-0.05,0.05", 10, "0.0,0.5", 41,
                                  tmp_path / "lines.txt")


def test_whole_workflow_ends_in_correct_surfaces_and_figures(tmp_path):
    """Extract an uneven set of lines, then compare the drawn surfaces with the model."""
    write_bands(tmp_path, gap=0.1)
    run(tmp_path)
    check = (
        "import runpy, numpy as np, sys\n"
        "v = runpy.run_path(sys.argv[1])\n"
        "surfaces = v['ax_persp'].band_data\n"
        "corners = []\n"
        "v['make_surface'].__globals__['Poly3DCollection'] = lambda polygons, **k: corners.extend(polygons)\n"
        "[v['make_surface'](limits=((0.3, 0.36), (0.2, 0.5), (-0.8, 0.8)), **s) for s in surfaces]\n"
        "np.savez('drawn.npz', corners=np.concatenate(corners), kx=v['kx_mesh'], ky=v['ky_mesh'], homo=v['VBM_mesh'], lumo=v['CBM_mesh'])\n")
    script = (ROOT / "visualization.py").read_text(encoding="utf-8")
    for name, old, new in (("GUI_MODE", "True", "False"), ("INTERPOLATION_FACTOR", "24", "4")):
        assert f"{name} = {old}" in script
        script = script.replace(f"{name} = {old}", f"{name} = {new}")
    (tmp_path / "plot.py").write_text(script.replace("dpi=600", "dpi=50"), encoding="utf-8")
    subprocess.run([sys.executable, "-c", check, "plot.py"], cwd=tmp_path, check=True, capture_output=True)
    
    drawn = np.load(tmp_path / "drawn.npz")
    kx, ky, homo, lumo = (drawn[n] for n in ("kx", "ky", "homo", "lumo"))
    exact = cone(kx, ky, 0.1)
    computed = (np.isclose(kx[..., None], XS, atol=1e-6).any(-1)
                & np.isclose(ky[..., None], YS, atol=1e-6).any(-1))
    assert computed.sum() == len(XS) * len(YS)
    np.testing.assert_allclose(homo[computed], -exact[computed], atol=5e-5)
    np.testing.assert_allclose(lumo[computed], exact[computed], atol=5e-5)
    assert abs(np.mean(homo + exact)) < 0.005
    assert (tmp_path / "perspective_view_bands.png").exists()
    
    # The surfaces end exactly at the limits instead of running over the axes
    low, high = drawn["corners"].min(axis=0), drawn["corners"].max(axis=0)
    np.testing.assert_allclose([low[0], low[2], high[0], high[2]], [0.3, -0.8, 0.36, 0.8], atol=1e-12)
    assert low[1] >= 0.2 and high[1] <= 0.5
