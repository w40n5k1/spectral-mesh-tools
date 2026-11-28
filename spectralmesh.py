# Mesh spectral decomposer
# Bruno Mota – metaBIO lab

"""
Compute Laplace–Beltrami eigenmodes on a closed mesh, visualize them
with PyVista, detect dipolarity, and save main component mesh, L and M matrices, eigenvalues &
eigenvectors to directory.

Usage
-----
    python spectralmesh.py mesh.stl
    python spectralmesh.py mesh.stl --modes 20
    python spectralmesh.py mesh.stl --no-visualize
    python spectralmesh.py mesh.stl --dipolar-modes
    python spectralmesh.py                           # batch

Without a mesh argument, every .stl, .ply and .obj in the folder _Input_Meshes
is processed.

    --modes N         number of nontrivial eigenmodes (default 12).
    --no-visualize    compute and cache the modes, do not open the PyVista
                      window.
    --dipolar-modes   overrides --modes: extract three dipolar modes from the
                      first four eigenmodes (meshtools.dipolar.process_dipolar_modes).

Output
------
A folder named after the mesh, created next to this script, containing:

    <mesh>.<ext>                  copy of the input mesh; replaced when the
                                  input is replaced by another of the same name.
    <mesh>_clean.ply              cleaned mesh: largest component, merged vertices.
                                  Stored in double precision.
    mesh.version                  stamp of the cache: SHA-256 of the input it was
                                  built from, and the number of the cache layout.
    L.npz, M.npz                  stiffness and mass matrices.
    <mesh>_spectrum.npz           'evals' and 'modes', trivial mode dropped.
    <mesh>_spectrum_dipolar.npz   with --dipolar-modes: the three dipolar modes.

A later run reuses what is already in the folder; see
meshtools.files.load_mesh_and_spectrum_with_version for the rules.

Each mode panel of the figure has a green bar of length 2*sqrt(2/lambda): the
wavelength of the mode, 2*pi*sqrt(2/lambda), divided by pi. For a dipolar mode
on a sphere of radius R the wavelength is the circumference, 2*pi*R, and the
bar is the diameter, 2R.

This file is the command-line program. The functions it calls are in the
meshtools package. It comes from spectralmesh_v12.py, kept under legacy/.
Version 1.0 of the package reproduces that code; README.md lists what has
changed since.
"""

import argparse
from pathlib import Path

import numpy as np

from meshtools import dipolar, files, visualization

n_modes_default = 12

# Result folders are created next to this script.
OUTPUT_ROOT = Path(__file__).resolve().parent

# Folder processed when no mesh is given on the command line.
INPUT_FOLDER = "_Input_Meshes"


def load_mesh_and_modes(mesh_file, n_modes: int = n_modes_default):
    """
    Copy the mesh into its result folder and return the cleaned mesh with its
    first n_modes nontrivial eigenpairs, from the cache where it is valid:
    (verts, faces, eigenvalues, modes).
    """
    mesh_path = Path(mesh_file).resolve()
    out_dir   = files.prepare_output_folder(mesh_path, OUTPUT_ROOT)

    # copy + version stamp
    dest_mesh       = files.copy_mesh_to_folder(mesh_path, out_dir)
    current_version = files.mesh_version(dest_mesh)
    print(f"Processing: {dest_mesh.name} (version: {current_version[:12]})")

    # Cleaned mesh, L, M and the first n_modes nontrivial eigenpairs, from the
    # cache where it is valid.  The loader also owns <stem>_spectrum.npz, so
    # nothing is written here.
    mesh, L, M, evals_full, modes_full = \
        files.load_mesh_and_spectrum_with_version(
            raw_path        = dest_mesh,
            cache_dir       = out_dir,
            version_file    = out_dir / 'mesh.version',
            current_version = current_version,
            mode_count      = n_modes
        )

    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)

    return verts, faces, evals_full, modes_full


def process_mesh(mesh_file, n_modes: int = n_modes_default,
                 dipolar_modes: bool = False, visualize: bool = True):
    """
    One mesh, start to finish: load or compute its modes, optionally extract
    the three dipolar modes and save them, optionally show the figure.
    """
    # decide how many modes to compute
    n_req = 4 if dipolar_modes else n_modes

    verts, faces, evals, modes = load_mesh_and_modes(mesh_file, n_modes=n_req)

    if dipolar_modes:
        # extract and optionally mix dipolar modes
        d_evs, d_mods = dipolar.process_dipolar_modes(verts, faces, evals, modes)

        # save to <stem>_spectrum_dipolar.npz
        out_dir  = files.prepare_output_folder(Path(mesh_file).resolve(), OUTPUT_ROOT)
        stem     = Path(mesh_file).stem
        dip_path = out_dir / f"{stem}_spectrum_dipolar.npz"
        files.save_cached_spectrum(dip_path, d_evs, d_mods)

        if visualize:
            visualization.visualize_modes(verts, faces, d_evs, d_mods, n_modes=len(d_evs))
    else:
        if visualize:
            visualization.visualize_modes(verts, faces, evals, modes, n_modes)


def batch_process_meshes(folder, n_modes: int = n_modes_default,
                         dipolar_modes: bool = False, visualize: bool = True):
    """Process every mesh in `folder` (see meshtools.files.list_mesh_files)."""
    for mesh_file in files.list_mesh_files(folder):
        process_mesh(mesh_file, n_modes=n_modes,
                     dipolar_modes=dipolar_modes, visualize=visualize)


def main():
    parser = argparse.ArgumentParser(
        description="Spectral Laplacian: compute & visualize LB eigenmodes"
    )
    parser.add_argument(
        "mesh",
        nargs="?",
        help="path to mesh file (.stl, .obj, ...)"
    )
    parser.add_argument(
        "--modes",
        type=int,
        default=n_modes_default,
        help="number of nontrivial eigenmodes to process"
    )
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="compute/cache modes but do not launch the visualization"
    )
    parser.add_argument(
        "--dipolar-modes",
        action="store_true",
        help="override --modes: extract exactly three dipolar modes"
    )
    args      = parser.parse_args()
    visualize = not args.no_visualize

    if args.mesh:
        process_mesh(args.mesh, n_modes=args.modes,
                     dipolar_modes=args.dipolar_modes, visualize=visualize)
    else:
        batch_process_meshes(INPUT_FOLDER, n_modes=args.modes,
                             dipolar_modes=args.dipolar_modes, visualize=visualize)


if __name__ == "__main__":
    main()
