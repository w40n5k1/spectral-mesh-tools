"""
Directional gyrification indices: a surface compared with its convex hull.

The same three dipolar modes are found on the surface and on its convex hull
(dipolar.compute_dipolar_triplet). The directional gyrification index along
direction i is the ratio of their wavelengths,

    g_i = wavelength of mode i on the surface
          -----------------------------------
          wavelength of mode i on the hull

with the wavelength of a mode of eigenvalue λ taken as 2π√(2/λ)
(dipolar.mode_wavelength); the constant cancels in the ratio, so
g_i = √(λ_hull / λ_surface). The modes are paired by the order in which they
appear; the |cos| of the angle between their dipole axes (axis_alignment) is
the check that the pairing is meaningful.

The hull returned by qhull has very elongated triangles, so its spectrum is
computed on an isotropically remeshed copy (remesh_regular, through MeshLab).
Areas are taken from the exact hull.
"""

from typing import Optional

import numpy as np
import trimesh
import pymeshlab

from .dipolar import mode_wavelength, dipole_axis


# -------------------- Convex hull --------------------

def _meshlab_absolute(x: float):
    """
    MeshLab's absolute-length wrapper. The class was renamed from
    AbsoluteValue to PureValue across pymeshlab versions; try both, and fall
    back to a bare float for very old ones.
    """
    for name in ("PureValue", "AbsoluteValue"):
        cls = getattr(pymeshlab, name, None)
        if cls is not None:
            return cls(float(x))
    return float(x)


def remesh_regular(mesh: "trimesh.Trimesh",
                   target_edge: Optional[float] = None,
                   iterations: int = 10) -> "trimesh.Trimesh":
    """
    Isotropic explicit remeshing through MeshLab (pymeshlab), used to replace
    the sliver-rich triangulation qhull returns for a convex hull with one of
    roughly uniform, roughly equilateral triangles.

    `target_edge` is the target edge length in mesh units; pass the mean edge
    length of the surface being compared against, so both meshes carry a
    comparable O(h^2) discretisation error and it largely cancels in the ratio
    g_i. If None, MeshLab's default (1% of the bounding-box diagonal) is used.

    Vertices are reprojected onto the input surface, so the remeshed mesh is
    inscribed in the original and its area comes out marginally smaller. Use
    the original hull for areas and the remeshed one for the spectrum.
    """
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(mesh.vertices, dtype=float),
                               np.asarray(mesh.faces, dtype=np.int32)))
    kwargs = {} if target_edge is None else dict(targetlen=_meshlab_absolute(target_edge))
    ms.meshing_isotropic_explicit_remeshing(iterations=iterations, **kwargs)
    out = ms.current_mesh()
    return trimesh.Trimesh(out.vertex_matrix(), out.face_matrix(), process=False)


def convex_hull_remeshed(mesh: "trimesh.Trimesh"):
    """
    Convex hull of `mesh` and an isotropically remeshed copy of it, with the
    mean edge length of `mesh` as target edge length.

    The hull gets exactly the same treatment as the surface itself, and
    supplies the denominator of every g_i. Areas are taken from the exact
    hull, the spectrum from the remeshed one (see remesh_regular).

    Returns (hull_mesh, hull_remesh, target_edge).
    """
    hull_mesh   = mesh.convex_hull
    target_edge = float(mesh.edges_unique_length.mean())
    hull_remesh = remesh_regular(hull_mesh, target_edge=target_edge)
    return hull_mesh, hull_remesh, target_edge


# -------------------- Directional gyrification indices --------------------

def directional_gyrification(surf: dict, hull: dict,
                             area_surface: float, area_hull: float) -> dict:
    """
    Compare the dipolar modes of a surface with those of its convex hull.

    `surf` and `hull` are the dicts returned by dipolar.compute_dipolar_triplet.
    For each of the three directions the result holds the eigenvalues, the
    wavelengths, the directional gyrification index
    g_i = wavelength_surface / wavelength_hull, the dipole axes of both modes
    and |cos| between them (modes are paired by order, so that number is the
    check that the pairing is meaningful). A direction for which the surface or
    the hull has no dipolar mode gets None in the entries that need it.

    Returns a dict with
        directions        list of three dicts with keys lambda_surface,
                          lambda_hull, wavelength_surface, wavelength_hull,
                          g_dir, axis_alignment, axis_surface, axis_hull
        area_surface      At
        area_hull         Ae
        g_global          At / Ae, the usual gyrification index
        g_dir_product     g_1 * g_2 * g_3, or None if any is missing
        g_global_pow_1p5  g_global to the power 3/2, to compare with the product
    """
    g_global = area_surface / area_hull if area_hull > 0 else float("nan")

    directions = []
    for i in range(3):
        has_s = i < len(surf["eigs"])
        has_h = i < len(hull["eigs"])
        lam_s = float(surf["eigs"][i]) if has_s else None
        lam_h = float(hull["eigs"][i]) if has_h else None
        wl_s = mode_wavelength(lam_s) if has_s else None
        wl_h = mode_wavelength(lam_h) if has_h else None
        g_dir = (wl_s / wl_h) if (has_s and has_h and wl_h > 0) else None
        ax_s = (dipole_axis(surf["verts"], surf["faces"], surf["modes"][i])
                if has_s else np.zeros(3))
        ax_h = (dipole_axis(hull["verts"], hull["faces"], hull["modes"][i])
                if has_h else np.zeros(3))
        align = abs(float(np.dot(ax_s, ax_h))) if (has_s and has_h) else None
        directions.append(dict(
            lambda_surface=lam_s, lambda_hull=lam_h,
            wavelength_surface=wl_s, wavelength_hull=wl_h,
            g_dir=g_dir, axis_alignment=align,
            axis_surface=ax_s, axis_hull=ax_h,
        ))

    g_list = [d["g_dir"] for d in directions]
    g_prod = (g_list[0] * g_list[1] * g_list[2]
              if all(g is not None for g in g_list) else None)

    return dict(
        directions=directions,
        area_surface=area_surface, area_hull=area_hull,
        g_global=g_global, g_dir_product=g_prod,
        g_global_pow_1p5=g_global ** 1.5,
    )
