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
spectralmesh_dipolar_modes_v2_19.py, both kept under legacy/, and reproduces
them. Versions 1.1 and 1.2 correct defects those codes had; README.md lists
each change and tests/ checks it.
"""

__version__ = "1.2"
