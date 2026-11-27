"""
meshtools: spectral tools for closed triangle meshes.

Bruno Mota -- metaBIO lab, Instituto de Fisica / UFRJ

Modules
-------
    spectrum        Laplace-Beltrami eigenvalues and eigenmodes of a mesh.
    dipolar         Dipolarity test; the three dipolar modes of a surface.
    gyrification    Convex hull and directional gyrification indices.
    files           File management: result folders, mesh loading, cache,
                    result tables, list of meshes for a batch run.
    visualization   PyVista figures.

Each module is imported on its own, for example

    from meshtools import spectrum, dipolar

The command-line programs that use them, spectralmesh.py and
spectralmesh_dipolar_modes.py, sit in the folder above this one.

Version 1.0 was refactored from spectralmesh_v12.py and
spectralmesh_dipolar_modes_v2_19.py, both kept under legacy/. The functions
were moved, not rewritten; tests/check_against_legacy.py compares the two.
"""

__version__ = "1.0"
