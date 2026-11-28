# spectral-mesh-tools

Laplace–Beltrami spectral tools for closed triangle meshes: eigenmodes, dipolar
modes, and directional gyrification indices against the convex hull.

Bruno Mota, metaBIO lab, Instituto de Física, UFRJ.

## Layout

| Path | Content |
| --- | --- |
| `spectralmesh.py` | Command line: eigenmodes of a mesh, with cache and figure. |
| `spectralmesh_dipolar_modes.py` | Command line: the three dipolar modes of a surface and of its convex hull, and the directional gyrification indices. |
| `meshtools/` | The module both programs are built from, version 1.2. |
| `meshtools/spectrum.py` | Stiffness and mass matrices, eigenvalues and eigenmodes. |
| `meshtools/dipolar.py` | Dipolarity test; search for the three dipolar modes. |
| `meshtools/gyrification.py` | Convex hull, its remeshing, directional gyrification indices. |
| `meshtools/files.py` | File management: result folders, mesh loading and cleaning, cache, result tables, list of meshes for a batch run. |
| `meshtools/visualization.py` | PyVista figures. |
| `legacy/` | `spectralmesh_v12.py` and `spectralmesh_dipolar_modes_v2_19.py`, byte for byte. |
| `scripts/` | Eight standalone mesh scripts, byte for byte; not built on the module. See "Other scripts". |
| `tests/check_against_legacy.py` | Compares the module with the legacy codes. |
| `tests/check_properties.py` | Checks the properties the module is meant to have. |

`spectrum`, `dipolar` and `gyrification` do the numerics: they read and write no
files and open no windows. `files` and `visualization` call the numerics where
they need a number.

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
print(triplet["eigs"], [dipolar.mode_wavelength(lam) for lam in triplet["eigs"]])
```

## Conventions

**Wavelength of a mode.** A mode of eigenvalue λ is assigned the wavelength
2π√(2/λ) (`dipolar.mode_wavelength`). On a sphere of radius R the dipolar modes
have λ = 2/R², and the wavelength is 2πR, the circumference; on the unit
sphere it is 2π. It is the `wavelength` of the tables. The directional
gyrification index is a ratio of two wavelengths, g = √(λ_hull / λ_surface),
and does not depend on the constant.

**Bar of a mode.** In both figures a mode is drawn with a green bar of length
wavelength/π = 2√(2/λ) (`dipolar.mode_scale_bar_length`). For a dipolar mode on
a sphere that is the diameter.

**The third dipolar mode.** θ* is the centre of the dipolar arc of
cos θ · e3 + sin θ · e4. The arc is found on a grid of 0.5°, and each of its
two ends is then located by bisection to 0.0005° (`dipolar.locate_arc_ends`).

**Signs.** The sign of an eigenmode is arbitrary. `spectrum.compute_spectrum_LB`
returns every mode non-negative at the vertex of largest x. The three dipolar
modes are given the sign that makes the largest component of their dipole axis
positive (`dipolar.orient_mode`). No eigenvalue, wavelength or index depends on
a sign.

**Repeated runs.** ARPACK starts from a fixed vector (`spectrum.ARPACK_SEED`).
A repeated run writes identical files.

**Mesh cleaning.** Both programs clean a mesh the same way
(`files.load_largest_component`): triangles as the file stores them; vertices
at the same position merged, by position alone; the largest connected
component; unused vertices dropped.

**Input and cache.** The input mesh is copied into its result folder and the
copy is what is analysed. The copy is replaced when the input has changed. The
cache carries the SHA-256 of the mesh it was computed from, and holds the
cleaned mesh in double precision.

## Versions

### 1.0: the legacy codes, reorganised

Commit `e9acba3`. The functions of v12 and v2.19 were moved into the module,
not rewritten, and nothing they compute, write or draw was changed. That
commit's `tests/check_against_legacy.py` shows it: with ARPACK's start vector
fixed in both, every output file, the console text and the figures of the
legacy codes and of the module are identical. Its README lists what differs
in the code, and nine defects of the legacy codes that 1.0 kept on purpose.

Three differences from the legacy codes date from 1.0, all in batch mode:
`_Input_Meshes` is processed in alphabetical order; extensions are matched
without regard to case on every system; a missing `_Input_Meshes` stops both
programs with "Folder not found". v12's `batch_process_meshes`, which its
`main` never called and which deleted each input mesh, is not in the module.

Renamed: v2.19's `_mode_scale_bar_length` is `dipolar.mode_scale_bar_length`;
its `save_cached_spectrum` is `files.save_dipolar_modes_csv`; its
`add_eigenmode_subplot` is `visualization.add_dipolar_mode_subplot`; v12's
`process_mesh` is `load_mesh_and_modes` in `spectralmesh.py`.

### 1.1 and 1.2: corrections

What the module now does differently from the legacy codes. 1.1 is commit
`b04c585`; what is marked 1.2 was added or changed after it.

| | What changed | Where |
| --- | --- | --- |
| 1 | A replaced input mesh is analysed, not the old copy. The copy in the result folder is replaced when the input's content differs, and the stamp that ties the cache to its input is the SHA-256 of the mesh instead of its modification time. | `files.copy_mesh_to_folder`, `files.mesh_version` |
| 2 | The third dipolar mode depends neither on the signs of e3 and e4 nor on the scan grid. θ* is the centre of the dipolar arc, whose two ends are located by bisection (1.2). v2.19 took sample `len(arc)//2` of the grid, which for an even number of samples is not symmetric under θ → π − θ. The mode at θ* is tested for dipolarity, with a warning if it fails. | `dipolar.locate_arc_ends`, `dipolar.criterion_arc_midpoint`, `dipolar.compute_dipolar_triplet` |
| 3 | The dipolar modes saved, and their dipole axes, have a defined sign. | `dipolar.orient_mode` |
| 4 | ARPACK's start vector is fixed. Every spectrum carries the same sign rule. | `spectrum.compute_spectrum_LB` |
| 5 | One wavelength for one eigenvalue, 2π√(2/λ), and one bar, 2√(2/λ) (1.2). v12 drew a bar of π/√λ; v2.19 drew 2√(2/λ) and tabulated that same number as the wavelength. | `dipolar.mode_wavelength`, `dipolar.mode_scale_bar_length` |
| 6 | One mesh-cleaning recipe, with every step explicit. It is v12's, except that vertices are merged by position alone. | `files.load_largest_component` |
| 7 | The cleaned mesh is cached in double precision, so a later run reads back exactly the mesh L and M were computed from (1.2). The stamp also carries the number of the cache layout. | `files.save_mesh_ply`, `files.load_mesh_and_spectrum_with_version` |
| 8 | Figures: every mode panel is coloured on the range of the colour bar; the scale bar is labelled with its length; eigenvalues are written with three significant digits in both figures (1.2); the view zooms out when a green bar or its label would not fit in its panel. | `visualization` |
| 9 | Text: the "wavelength" printed for an arc is a wavelength, not λ⁻² (the tie between arcs of equal length is broken by it, which orders them as before); θ* is printed with three decimals; the user guide counts five repeated columns. | `dipolar`, `spectralmesh_dipolar_modes.py` |

Between 1.1 and 1.2 the convention of entry 5 changed: 1.1 used π√(2/λ) for
both the tables and the bars.

What this does to numbers obtained with the legacy codes:

- `spectralmesh.py`: nothing. On the test meshes every array it writes is
  identical to v12's; the cleaned mesh differs only in being stored in double
  precision.
- `spectralmesh_dipolar_modes.py`, directions 1 and 2: eigenvalues, g and
  axis alignment are unchanged.
- Direction 3 with `--spectral-gap`: unchanged.
- Direction 3 otherwise: θ* moves by at most half a grid step, 0.25°, from the
  centre of the arc as the grid shows it. For an arc with an odd number of
  samples that centre is where v2.19 put θ*. For an even number v2.19 returned
  one of two eigenvalues, according to the sign ARPACK happened to give e4;
  the two differ, in relative wavelength and to first order in Δθ = 0.5°, by
  ½(λ4/λ3 − 1)·|sin 2θ*|·Δθ, and the new value lies between them. On the test
  surface `folded_small` the two were 3.510148 and 3.511011, and 1.2 gives
  3.510450; its g3 was one of 1.0035736, 1.0036971, 1.0036976, 1.0038211 from
  run to run, and is now 1.0037032.
- The `wavelength` columns are π times those of v2.19.
- A saved mode or a dipole axis can have the opposite sign.
- Caches written by v12, 1.0 or 1.1 are rebuilt once.
- A surface stored with one normal per face corner (a flat-shaded `.obj`) is
  read as the closed surface it is. Both legacy recipes left it in loose
  triangles and kept one of them.

## Verification

```
python tests/check_against_legacy.py
python tests/check_properties.py --figures
```

On Linux without a display, run the second under `xvfb-run`. Results on
28 November 2026 (Python 3.13.18, numpy 2.5.3, scipy 1.18.1, trimesh 5.2.2,
robust_laplacian 1.1.0, pymeshlab 2025.7.post1, pyvista 0.49.3), on generated
test meshes of 642 to 10,242 vertices, not on cortical surfaces, and on Linux
only.

`check_against_legacy.py` shows that the module departs from the legacy codes
only where the table above says.

| Part | Result |
| --- | --- |
| Source | 56 functions and classes: 14 identical text, 7 identical code, 21 changed, 14 new. |
| `spectralmesh.py` against v12, three scenarios (cache, `--dipolar-modes`, `.ply` and `.obj` input, two components, batch) | 30 output files identical, the stamp aside; the 7 cleaned meshes equal to v12's once rounded to single precision, which is how v12 stored them; 56 console lines identical, the stamp aside. |
| `spectralmesh_dipolar_modes.py` against v2.19, five meshes (default, `--spectral-gap`, `--verbose`, batch) | Areas and g_global equal. Directions 1 and 2: eigenvalues, g and axis alignment equal; modes equal up to sign. Direction 3: equal with `--spectral-gap`; on the two meshes whose arcs have an odd number of samples θ* moved by 0.000° to 0.163°; on the two with an even number the eigenvalue lies between the two v2.19 gives for the two signs of e4. Surface and hull alike. |

One of the five meshes is an exact ellipsoid. It is symmetric under
reflection, so its dipolar arc must be symmetric about e3, and its centre is
found at θ* = 0.000°.

`check_properties.py`:

| Part | Result |
| --- | --- |
| Signs | e1 to e4 handed over with each of the 16 sign combinations, for both criteria, on a surface whose arc has 112 samples and one whose arc has 107: eigenvalues identical, modes equal to 4e-16. With v2.19's middle sample, on the 112-sample arc: eigenvalues differ by 2.5e-4, modes by 6e-3. |
| Ends of an arc | On both surfaces dipolarity changes at each located end; 20 halvings instead of 10 move the centre by at most 0.00012°; the centre is 0.034° and 0.163° from the centre on the grid. |
| Replaced input, repeated runs | Both programs run, the mesh replaced by another of the same name, both run again: the 8 files in the result folder are identical to those of a first run on the second mesh. |
| Sphere of radius 3 | First 9 eigenvalues within 0.36% of l(l+1)/R². For λ = 2, `mode_wavelength` is 2π and `mode_scale_bar_length` is 2. Three dipolar modes of wavelength 18.8496 = 2πR and bar 6.0000 = 2R. g against its own hull 1.0001 in the three directions. |
| Mesh cleaning and cache | A sphere stored as loose triangles (`.stl`) and one stored with a normal per face corner (`.obj`) both come out closed, 642 vertices, Euler number 2. The cleaned mesh read back from the cache is identical to the one stored; the writer v12 used changes coordinates by up to 5.9e-8. |
| Figures | On a surface in millimetres: mode panels on the range of the colour bar; scale bar of length 140 labelled 140; green bars of length 2√(2/λ), labelled with it; eigenvalues written as 0.000363, 0.00047, 0.000548. For a surface elongated along the line of sight no green bar is cut by its panel (without the zoom, one is in the figure of `spectralmesh.py`). |

## Open points

Not changed; each needs a decision.

1. **The earlier three-mode method.** `dipolar.process_dipolar_modes`
   (`spectralmesh.py --dipolar-modes`) keeps the dipolar modes among the first
   four and mixes two of the others at a few angles. If no mixture passes it
   appends an unmixed mode with a warning, and with fewer than two dipolar
   modes among the four it returns fewer than three. Replacing it by
   `compute_dipolar_triplet` would change the file other scripts read.

2. **What is still on the 0.5° grid.** With `--spectral-gap`, θ* is the grid
   sample of largest gap. And when several arcs exist the longest is chosen by
   its number of samples.

3. **Bars of modes that are not dipolar.** 2√(2/λ) is the straight distance
   from maximum to minimum for l = 1 on a sphere. For degree l that distance
   is about 2R·sin(π/2l), and the bar of `spectralmesh.py` is shorter than it:
   by 18% for l = 2 and l = 3, tending to 10%.

4. **One colour scale for all panels** makes the colour bar true, at the price
   of contrast: the scale is set by the largest |value| among all the modes
   shown, and one mode with a sharp peak leaves the others pale. Alternatives:
   a symmetric range per panel with the bar in relative units, or a limit
   taken at a percentile of |value|.

5. **Figure framing.** The view zooms out when a green bar or its label would
   not fit in its panel, and the meshes are then drawn smaller. With bars of
   2√(2/λ) that happens when a bar is much longer than the mesh is wide on
   screen: a strongly folded surface, or one elongated along the line of
   sight.

6. **Fallback picture.** When span{e3, e4} holds no dipolar arc, the dipolar
   figure shows e3 + e4, which does depend on the signs of the two. It is a
   picture only; no number is derived from it.

## Other scripts

`scripts/` holds eight standalone mesh scripts, byte for byte as they are in
Dropbox (`PortableDocs/Projetos/Spectral Embedding LB`) on 28 November 2026.
Nothing in them was changed, and they are not built on `meshtools`. All eight
compile under Python 3.13. Two were run here: `H_integrator.py --selftest`,
which passes, and `hemisphere_gen_v2.py`.

| Script | What it does | Notes |
| --- | --- | --- |
| `spectralmesh_Power_Specrtrum_Plot.py` | Laplace–Beltrami power spectrum of a field on a surface, computed in spectral windows, cached, and plotted. Batch over `_Input_Meshes`. Its user guide, in Portuguese, is at its top. | Needs `matplotlib`. Carries its own copies of four functions the module has: `remesh_regular`, `_meshlab_absolute`, `load_largest_component`, `prepare_output_folder`. |
| `H_integrator.py` | Integrated mean curvature ∫H dA of a closed surface, and the shape factor η = ∫H dA / √A. `--pair` takes a pial and an exposed surface; `--selftest` checks a sphere and a torus. | |
| `mesh_spectral_align_v2.py` | Aligns a target mesh to a reference, by translation and rotation, from the extrema of their dipolar modes. | Needs `networkx` and `pandas`. Reads `<mesh>_spectrum_dipolar.npz`. When that file is missing it runs `py spectralmesh_v11.py`, which is not in this repository (in Dropbox it has the content of v12), and passes `--no-visualize --dipolar-modes` as one argument. |
| `mesh_spectral_align_HKS_full_FEM.py` | Aligns a target mesh to a reference through heat-kernel signatures, a functional map and ICP. | Needs `networkx`. Has its own `compute_spectrum_LB` and `load_largest_component`. |
| `hemisphere_gen_v2.py` | Generates a closed unit hemisphere, dome and flat base, as binary STL. | |
| `mesh_mirror.py` | Mirrors a mesh across the YZ plane. | |
| `stretcher.py` | Scales an STL by three factors, along x, y and z. | |
| `sphereLenghtScale.py` | Numerical experiment on the unit sphere: distance from a maximum to the nearest minimum of random spherical harmonics up to l = 30, against π/√(l(l+1)) and π/l. Writes a figure. | Needs `matplotlib`. |

## Requirements

Python 3 with the packages in `requirements.txt`. `spectralmesh.py` does not
need `pymeshlab`; the dipolar program uses it to remesh the convex hull. The
scripts in `scripts/` need, between them, `matplotlib`, `networkx` and
`pandas` as well.

## License

MIT. See `LICENSE`.
