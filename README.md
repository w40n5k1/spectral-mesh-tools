# spectral-mesh-tools

Laplace–Beltrami spectral tools for closed triangle meshes: eigenmodes, dipolar
modes, and directional gyrification indices against the convex hull.

Bruno Mota, metaBIO lab, Instituto de Física, UFRJ.

## Layout

| Path | Content |
| --- | --- |
| `spectralmesh.py` | Command line: eigenmodes of a mesh, with cache and figure. |
| `spectralmesh_dipolar_modes.py` | Command line: the three dipolar modes of a surface and of its convex hull, and the directional gyrification indices. |
| `meshtools/` | The module both programs are built from, version 1.0. |
| `meshtools/spectrum.py` | Stiffness and mass matrices, eigenvalues and eigenmodes. |
| `meshtools/dipolar.py` | Dipolarity test; search for the three dipolar modes. |
| `meshtools/gyrification.py` | Convex hull, its remeshing, directional gyrification indices. |
| `meshtools/files.py` | File management: result folders, mesh loading, cache, result tables, list of meshes for a batch run. |
| `meshtools/visualization.py` | PyVista figures. |
| `legacy/` | `spectralmesh_v12.py` and `spectralmesh_dipolar_modes_v2_19.py`, byte for byte. |
| `tests/check_against_legacy.py` | Compares the module with the legacy codes. |
| `tests/show_known_issues.py` | Demonstrates items 1 and 2 of "Kept as they were". |

`spectrum`, `dipolar` and `gyrification` do the numerics: they read and write no
files and open no windows. `files` and `visualization` call the numerics where
they need a number. The cache loader in `files` computes what the cache lacks.
The mode panels in `visualization` run the dipolarity test for their label, and
the dipolar panel computes the dipole axis for its bar with its own copy of the
formula in `dipolar.dipole_axis`, as v2.19 did.

## Command line

```
python spectralmesh.py mesh.stl [--modes N] [--no-visualize] [--dipolar-modes]
python spectralmesh_dipolar_modes.py mesh.stl [--no-visualize] [--spectral-gap] [--verbose]
```

The options and the output files are described at the top of each script (the
second one in Portuguese). They are those of v12 and v2.19.

Batch: run either program without a mesh and it processes every `.stl`, `.ply`
and `.obj` in a folder named `_Input_Meshes` in the current directory.

Each mesh gets a result folder named after it, created next to the script.

## From Python

Run from this folder, or with this folder on the Python path.

```python
import numpy as np
from meshtools import files, spectrum, dipolar

mesh = files.load_largest_component("brain.stl")
verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)

# 13 eigenpairs requested, the trivial one dropped: 12 modes
evals, modes = spectrum.compute_spectrum_LB(verts, faces, n_modes=13)

adjacency, _, _ = dipolar.build_adjacency_csr_and_edge_lists(len(verts), faces)
print([dipolar.is_dipolar_mode(modes[:, i], adjacency) for i in range(4)])

triplet = dipolar.compute_dipolar_triplet(verts, faces)
print(triplet["eigs"])
```

## What changed from the legacy codes

The functions were moved, not rewritten. Of the 51 functions and classes now in
the module and the two scripts, `tests/check_against_legacy.py` finds

| | |
| --- | --- |
| 18 | identical text: moved character for character |
| 11 | identical code: same statements, with a docstring added, a new name, or a renamed function called |
| 12 | changed: listed below |
| 10 | new: each one made from a block of a longer legacy function |

The 12 changed functions:

| Function | What differs |
| --- | --- |
| `spectrum.compute_spectrum_LB` | v12's function with one more argument, `align_sign`. `True` (default) is what v12 did; `False` is what v2.19's own copy did. Its docstring, which read "omitted for brevity", is now written. |
| `dipolar.compute_dipolar_triplet` | Passes `align_sign=False`. Nothing else. |
| `files.prepare_output_folder` | Takes the root folder as an argument instead of using the location of its own file. The scripts pass their own folder, so results land where they did. |
| `files.save_gyrification_csv` | Only writes. The numbers it used to compute are computed by `gyrification.directional_gyrification`. |
| `visualization.plot_eigenmodes`, `show_plot` | The v12 and v2.19 versions merged: the adjacency is optional (v12 built it, v2.19 received it) and the function that draws one panel is an argument. `show_plot` lost v12's `clim` argument, which it never used. |
| `visualization.visualize_modes` | No longer computes a colour limit that `show_plot` ignored. |
| `spectralmesh.py`: `load_mesh_and_modes`, `main` | v12's `process_mesh` and `main`, the same steps written with the functions of `files`. The single-mesh and batch branches of `main` repeated one block; it is now `process_mesh`. |
| `spectralmesh_dipolar_modes.py`: `process_mesh`, `batch_process_meshes`, `main` | The same steps in the same order, written with the functions of the module. |

Renamed: `_mode_scale_bar_length` is `dipolar.mode_wavelength`; v2.19's
`save_cached_spectrum` is `files.save_dipolar_modes_csv` (v12's keeps the
name); v2.19's `add_eigenmode_subplot` is
`visualization.add_dipolar_mode_subplot` (v12's keeps the name); v12's
`process_mesh` is `load_mesh_and_modes` in `spectralmesh.py`.

Not carried over: v12's `batch_process_meshes`. Its `main` never called it, and
it deleted each input mesh after processing it. It remains in `legacy/`.

Differences in behaviour, all in batch mode:

- `spectralmesh.py` now processes `_Input_Meshes` in alphabetical order. v12
  took the files in the order the system listed them.
- `spectralmesh_dipolar_modes.py` now matches the extension without regard to
  case on every system. v2.19 did so only where the file system does (Windows).
- With `_Input_Meshes` missing, both programs stop with the message "Folder
  not found". v12 stopped with the system's own message.

## Verification

```
python tests/check_against_legacy.py --figures
```

The script compares the source function by function (the counts above), then
runs the legacy scripts and the new ones on generated test meshes and compares
everything they produce. On Linux without a display, run it under `xvfb-run`.

Result on 27 November 2026 (Python 3.13.18, numpy 2.5.3, scipy 1.18.1, trimesh
5.2.2, robust_laplacian 1.1.0, pymeshlab 2025.7.post1, pyvista 0.49.3):

| Scenario | Output files | Console lines |
| --- | --- | --- |
| `spectralmesh`: first run, fewer modes (cache), more modes (recompute) | 6 identical | 18 identical |
| `spectralmesh`: `--dipolar-modes`; `.ply` and `.obj` input; two components | 20 identical | 21 identical |
| `spectralmesh`: batch | 18 identical | 17 identical, in any order |
| `spectralmesh_dipolar_modes`: default, `--spectral-gap`, `--verbose` | 9 identical | 95 identical |
| `spectralmesh_dipolar_modes`: batch | 9 identical | 61 identical |
| figures of `spectralmesh` (2 windows) | 15 identical | 13 identical |
| figures of `spectralmesh_dipolar_modes` (2 windows) | 8 identical | 38 identical |

Identical means equal bytes for tables, meshes and figures, and equal arrays
for `.npz` files. The four figures came out as equal PNG files.

One thing is altered in both codes for the comparison: ARPACK's start vector is
fixed. The reason is the second item of the next section.

## Kept as they were

Version 1.0 reproduces the legacy codes, including the points below. Each is a
candidate for a later version, not a change made here. Items 1 and 2 can change
a result; `python tests/show_known_issues.py` demonstrates them, and the numbers
quoted for them are from that script.

1. **A replaced input mesh is ignored.** Both programs copy the input into its
   result folder only if no file of that name is there, then read the copy.
   Replace `x.stl` by a different mesh of the same name and the old copy is
   analysed again, silently: `spectralmesh.py` reported 2.7508, 4.2163, 4.8265
   before and after the replacement, while the eigenvalues of the mesh then in
   the file were 2.3260, 3.0082, 3.5099. The dipolar program copies the same
   way.

2. **The dipolar program is not reproducible from run to run.** It keeps the
   sign ARPACK gives each mode, and that sign depends on a random start vector
   (with scipy 1.18 a fresh one at every call). So the modes it saves change
   sign between runs, and the sign reaches the numbers: reversing e4 mirrors
   θ, and for an arc with an even number of samples the "midpoint" is then one
   grid step (0.5°) away from the mirror image of the old one. On the test
   surface, whose arc has 112 samples, the two signs of e4 give θ* = 1.0° and
   θ* = 179.5° (the mirror image of 1.0° is 179.0°), and λ3 = 3.511011 and
   3.510148: a relative difference of 2.5e-4, and of 1.2e-4 in the wavelength.
   Its hull behaves the same way (λ3 = 3.536150 or 3.537024). In eight plain
   runs of the program on that surface g3 took four values: 1.0035736,
   1.0036971, 1.0036976 and 1.0038211.

3. **The colour bar is not the colour scale of the panels.** The bar runs from
   -limit to +limit, but every mode panel is coloured on its own range. In one
   test the bar showed ±0.8 while a panel used (-0.553, 0.763), so zero was not
   at the centre of its colour map.

4. **The mesh scale bar is mislabelled for small meshes.** Below a width of 10
   the bar is rounded to 0.1 but its label to an integer: a bar of length 1.6
   is labelled 2.

5. **Two lengths for one eigenvalue.** The green bar of `spectralmesh.py` has
   length π/√λ; the green bar and the tables of the dipolar program use
   2√(2/λ).

6. **"wavelength(λ^-2)".** `compute_dipolar_triplet` prints λ⁻² under that
   label, and `select_dipolar_angle` breaks ties between arcs by λ⁻². The order
   is the same as for 2√(2/λ), so no choice is affected; only the printed
   number is not a length.

7. **Two ways of cleaning a mesh.** `spectralmesh.py` loads without processing,
   merges vertices, keeps the largest component and caches the result. The
   dipolar program lets trimesh process the mesh on loading, keeps the largest
   component, and caches nothing. On the four test meshes the two give the
   same vertices and faces, but they are not the same recipe.

8. **The earlier three-mode method can return fewer than three, or a
   non-dipolar third.** `dipolar.process_dipolar_modes` (`spectralmesh.py
   --dipolar-modes`) takes the dipolar modes among the first four and mixes two
   of the others at a few angles. If no mixture passes it appends one of the
   unmixed modes with a warning.

9. **A count in the user guide.** The text at the top of
   `spectralmesh_dipolar_modes.py` says the last four columns of the
   gyrification table repeat on every row. The last five do: `area_surface`
   is the fifth.

## Requirements

Python 3 with the packages in `requirements.txt`. `spectralmesh.py` does not
need `pymeshlab`; the dipolar program uses it to remesh the convex hull.

## License

MIT. See `LICENSE`.
