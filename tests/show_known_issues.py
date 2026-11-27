"""
Show the two behaviours kept from the legacy codes that can change a result
(README.md, "Kept as they were", items 1 and 2).

    python tests/show_known_issues.py

Nothing is asserted: the script prints what it finds on this machine.

1. A replaced input mesh is ignored.  A mesh is analysed, the file is replaced
   by a different mesh of the same name, and the analysis is run again.

2. The dipolar modes depend on the sign ARPACK gives the eigenvectors.
   (a) The dipolar program is run four times on the same mesh and the results
       for the third direction are listed.
   (b) The third dipolar mode is selected twice from the same eigenvectors,
       the second time with the sign of e4 reversed.
"""

import contextlib
import csv
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from check_against_legacy import folded_ellipsoid          # the test surface
from meshtools import dipolar, spectrum


def copy_programs(folder: Path):
    folder.mkdir(parents=True)
    shutil.copy2(REPO / "spectralmesh.py", folder)
    shutil.copy2(REPO / "spectralmesh_dipolar_modes.py", folder)
    shutil.copytree(REPO / "meshtools", folder / "meshtools", ignore=shutil.ignore_patterns("__pycache__"))


def run(folder: Path, *arguments):
    done = subprocess.run([sys.executable, *arguments], cwd=folder, capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if done.returncode != 0:
        raise RuntimeError(done.stderr[-2000:])


def eigenvalues_of(mesh_file: Path) -> np.ndarray:
    mesh = trimesh.load(mesh_file)
    return spectrum.compute_spectrum_LB(np.asarray(mesh.vertices), np.asarray(mesh.faces), 4)[0]


def replaced_input(work: Path, first: Path, second: Path):
    print("1. A replaced input mesh is ignored")
    folder = work / "replaced"
    copy_programs(folder)
    shutil.copy2(first, folder / "x.stl")
    run(folder, "spectralmesh.py", "x.stl", "--no-visualize", "--modes", "3")
    before = np.load(folder / "x" / "x_spectrum.npz")["evals"]

    shutil.copy2(second, folder / "x.stl")            # same name, different mesh
    run(folder, "spectralmesh.py", "x.stl", "--no-visualize", "--modes", "3")
    after = np.load(folder / "x" / "x_spectrum.npz")["evals"]

    print(f"   eigenvalues reported for the first mesh:       {np.round(before, 4)}")
    print(f"   eigenvalues reported after replacing the file: {np.round(after, 4)}")
    print(f"   eigenvalues of the mesh now in the file:       {np.round(eigenvalues_of(folder / 'x.stl'), 4)}")


def repeated_runs(work: Path, mesh_file: Path, n_runs: int = 4):
    print(f"\n2a. The dipolar program, run {n_runs} times on the same mesh")
    print("   run   signs of surface modes 1, 2, 3   lambda_surface (3)   lambda_hull (3)   g_dir (3)")
    first_modes = None
    for number in range(1, n_runs + 1):
        folder = work / f"run_{number}"
        copy_programs(folder)
        run(folder, "spectralmesh_dipolar_modes.py", str(mesh_file), "--no-visualize")
        out = folder / mesh_file.stem
        modes = np.loadtxt(out / f"{mesh_file.stem}_dipolar.csv", delimiter=",", skiprows=1)[:, 1:]
        with (out / f"{mesh_file.stem}_gyrification.csv").open() as f:
            third = list(csv.DictReader(f))[2]
        if first_modes is None:
            first_modes = modes
        signs = "  ".join("+" if first_modes[:, j] @ modes[:, j] > 0 else "-" for j in range(modes.shape[1]))
        print(f"   {number}     {signs:<31}  {float(third['lambda_surface']):<18.9f}   "
              f"{float(third['lambda_hull']):<15.9f}   {float(third['g_dir']):.9f}")
    print("   (signs are relative to run 1)")


def reversed_e4(mesh_file: Path):
    print("\n2b. The third dipolar mode, selected with e4 as computed and with e4 reversed")
    mesh = trimesh.load(mesh_file)
    verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    evals, modes = spectrum.compute_spectrum_LB(verts, faces, 6, align_sign=False)

    original = dipolar.compute_spectrum_LB
    results = []
    try:
        for sign in (+1.0, -1.0):
            flipped = modes.copy()
            flipped[:, 3] *= sign
            dipolar.compute_spectrum_LB = lambda *args, **kwargs: (evals, flipped)   # same eigenvectors both times
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                triplet = dipolar.compute_dipolar_triplet(verts, faces)
            theta = re.search(r"Selected θ\* = ([\d.]+)°", text.getvalue()).group(1)
            width = re.search(r"arc 1: width = +([\d.]+)°", text.getvalue()).group(1)
            results.append((float(theta), float(triplet["lam_ed3"]), float(width)))
    finally:
        dipolar.compute_spectrum_LB = original

    (theta_a, lam_a, width), (theta_b, lam_b, _) = results
    wavelength_a, wavelength_b = dipolar.mode_wavelength(lam_a), dipolar.mode_wavelength(lam_b)
    print(f"   dipolar arc: {width}°, that is {round(width / 0.5)} samples of 0.5°")
    print(f"   e4 as computed: θ* = {theta_a:5.1f}°, λ3 = {lam_a:.9f}")
    print(f"   e4 reversed:    θ* = {theta_b:5.1f}°, λ3 = {lam_b:.9f}   (mirror image of {theta_a}° is {180 - theta_a}°)")
    print(f"   relative difference: λ3 {abs(lam_b - lam_a) / lam_a:.1e}, wavelength {abs(wavelength_b - wavelength_a) / wavelength_a:.1e}")


def main():
    work = Path(tempfile.mkdtemp(prefix="meshtools_issues_")).resolve()
    try:
        ellipsoid = trimesh.creation.icosphere(subdivisions=3)
        ellipsoid.vertices = ellipsoid.vertices * np.array([1.0, 0.7, 0.5])
        ellipsoid.export(work / "ellipsoid.stl")
        folded = work / "folded.stl"
        folded_ellipsoid(4, (1.0, 0.8, 0.6), 0.12, 14.0, seed=1).export(folded)

        replaced_input(work, work / "ellipsoid.stl", folded)
        repeated_runs(work, folded)
        reversed_e4(folded)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
