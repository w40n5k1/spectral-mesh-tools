"""
PyVista figures of eigenmodes on a mesh.

One window: the mesh, a scale bar and a colour bar on the first row, then one
panel per mode. Two kinds of mode panel exist. They differ in the label and in
the green reference bar:

    add_eigenmode_subplot      used by spectralmesh.py. Bar of length π/√λ,
                               drawn along y below the mesh.
    add_dipolar_mode_subplot   used by spectralmesh_dipolar_modes.py. Bar of
                               length 2√2/√λ (dipolar.mode_wavelength), drawn
                               along the dipole axis of the mode, beside the
                               mesh.

Entry points: visualize_modes (any set of modes) and show_dipolar_triplet (the
result of dipolar.compute_dipolar_triplet).
"""

import math

import numpy as np
import pyvista as pv

from .dipolar import (build_adjacency_csr_and_edge_lists, is_dipolar_mode,
                      mode_wavelength)

PLOT_PARAMS = {
    'edge_color': 'lightgray',
    'font_size': {'title': 14, 'mode': 9},
    'cmap': 'coolwarm',
    'line_width': 4,
}


# -------------------- Plotting Setup --------------------

def pyvista_surface(verts: np.ndarray, faces: np.ndarray) -> pv.PolyData:
    """PyVista surface of a triangle mesh; each face is stored as [3, i, j, k]."""
    faces_pv = np.column_stack([np.full(len(faces), 3), faces]).ravel().astype(np.int32)
    return pv.PolyData(verts, faces_pv)


def compute_color_limit(modes: np.ndarray) -> float:
    """
    Symmetric colour limit for a set of modes: the largest |value|, rounded up
    to a multiple of its own leading decimal place (0.73 becomes 0.8).
    """
    abs_max = np.max(np.abs(modes))
    exp     = np.floor(np.log10(abs_max))
    step    = 10 ** exp
    return np.ceil(abs_max / step) * step


def setup_plotter(surface, shape=(3, 3), size=(1200, 900)):
    """
    Window with a grid of panels. The camera sits on the +x side of the mesh
    centre, looking at it, with z up and parallel projection.
    """
    plotter = pv.Plotter(shape=shape, window_size=size, border=False)
    center = surface.center
    plotter.camera_position = [
        (center[0] + 2 * surface.length, center[1], center[2]),
        center,
        (0, 0, 1),
    ]
    plotter.enable_parallel_projection()
    return plotter


def add_original_mesh(plotter, surface):
    """First row, first panel: the mesh in plain grey."""
    plotter.subplot(0, 0)
    plotter.add_mesh(surface, color=PLOT_PARAMS['edge_color'], show_edges=False)
    plotter.add_text('Original Mesh',
                     font_size=PLOT_PARAMS['font_size']['title'],
                     position=(0.4, 0.01), viewport=True)


def add_mesh_scale_bar(plotter, surface):
    """
    First row, second panel: a black bar along y. Its length is the y extent
    of the mesh rounded up to a multiple of 10, or to a multiple of 0.1 for a
    mesh narrower than 10. The label is that length rounded to an integer.
    """
    plotter.subplot(0, 1)
    xmin, _, ymin, ymax, zmin, _ = surface.bounds
    mesh_width = ymax - ymin

    if mesh_width >= 10:
        bar_length = np.ceil(mesh_width / 10) * 10
        label = f"{int(bar_length)}"
    else:
        bar_length = np.ceil(mesh_width * 10) / 10
        label = f"{int(round(bar_length))}"

    start = (xmin, ymin, zmin)
    end   = (xmin, ymin + bar_length, zmin)
    bar   = pv.Line(start, end)

    plotter.add_mesh(bar, color='black', line_width=PLOT_PARAMS['line_width'])
    plotter.add_point_labels(
        points=np.array([end]),
        labels=[label],
        font_size=12,
        text_color="black",
        shape_opacity=0.0,
        always_visible=True,
    )


def add_shared_colorbar(plotter, limit):
    """
    First row, third panel: a horizontal colour bar from -limit to +limit.
    The mode panels are each coloured on their own range of values, not on
    this one.
    """
    plotter.subplot(0, 2)
    dummy = pv.PolyData(np.zeros((1, 3)))
    dummy["eigenmode"] = np.array([0.0])

    plotter.add_mesh(
        dummy,
        scalars="eigenmode",
        cmap=PLOT_PARAMS['cmap'],
        opacity=0.0,
        clim=[-limit, limit],
        show_edges=False,
        show_scalar_bar=True,
        scalar_bar_args=dict(
            vertical=False,
            position_x=0.2,
            position_y=0.25,
            width=0.60,
            height=0.2,
            title=None,
            label_font_size=15,
            fmt="%.2g",
        ),
    )
    plotter.hide_axes()


# -------------------- Mode panel of spectralmesh.py --------------------

def add_eigenmode_subplot(plotter, surface, modes, eigenvalues, faces, index, row, col, text_position, adj_csr, tol=1e-8):
    """
    Panel of one mode, as drawn by spectralmesh.py: the field on the mesh, the
    eigenvalue and the dipolarity verdict as label, and a green bar of length
    π/√λ along y, below the mesh.
    """
    # copy mesh and attach this mode as a scalar field
    mcopy = surface.copy()
    mcopy["eigenmode"] = modes[:, index]

    # test for dipolarity
    dipolar = is_dipolar_mode(modes[:, index], adj_csr, tol)
    eigen_label = f"k{index+1} = {eigenvalues[index]:.4f}"
    dip_label   = "dipolar" if dipolar else "multipolar"
    label       = eigen_label + "\n" + dip_label

    # draw the mesh and label
    plotter.subplot(row, col)
    plotter.add_mesh(
        mcopy,
        scalars="eigenmode",
        cmap=PLOT_PARAMS['cmap'],
        show_edges=False,
        show_scalar_bar=False
    )
    plotter.add_text(
        label,
        font_size=PLOT_PARAMS['font_size']['mode'],
        position=text_position,
        viewport=True
    )

    # clamp tiny/negative eigenvalues to avoid NaN in sqrt
    eig      = eigenvalues[index]
    safe_eig = max(eig, tol)
    EM_typ_length = np.pi / np.sqrt(safe_eig)
    green_label   = f"{EM_typ_length:.1f}"

    # determine where to draw the green bar
    x_min, x_max, y_min, y_max, z_min, z_max = mcopy.bounds
    z_extent = z_max - z_min
    delta_z  = 0.05 * z_extent if z_extent > 0 else 1.0
    bar_z    = z_min - delta_z

    bar_start = (x_min, y_min,           bar_z)
    bar_end   = (x_min, y_min + EM_typ_length, bar_z)
    green_bar = pv.Line(bar_start, bar_end)

    # draw the bar and its label
    plotter.add_mesh(
        green_bar,
        color='green',
        line_width=PLOT_PARAMS['line_width']
    )
    plotter.add_point_labels(
        points=np.array([[x_min, y_min + EM_typ_length, bar_z]]),
        labels=[green_label],
        font_size=12,
        text_color="green",
        shape_opacity=0.0
    )


# -------------------- Mode panel of spectralmesh_dipolar_modes.py --------------------

def add_mode_dipole_scale_bar(plotter, surface, values, lam,
                              view_dir=(1.0, 0.0, 0.0), margin_frac=0.03):
    """
    Draw a green scale bar of length mode_wavelength(lam), oriented along
    the mode's φ-weighted dipole axis — the first moment of the field,

        d = Σ_i A_i φ_i (p_i − c),   c = Σ_i A_i p_i / Σ_i A_i  (area centroid),

    which points from the negative lobe toward the positive lobe and uses every
    vertex (unlike a max–min segment). The bar is offset perpendicular to d,
    within the view plane, so it sits beside the mesh rather than through it,
    and is labelled with its length.

    Assumes the caller has already selected the target subplot.
    """
    pts = np.asarray(surface.points)

    # Per-vertex (lumped) areas from the triangle faces: each face area is split
    # equally among its three vertices.
    tri = np.asarray(surface.faces).reshape(-1, 4)[:, 1:]
    face_area = 0.5 * np.linalg.norm(
        np.cross(pts[tri[:, 1]] - pts[tri[:, 0]],
                 pts[tri[:, 2]] - pts[tri[:, 0]]), axis=1)
    vert_area = np.zeros(len(pts))
    np.add.at(vert_area, tri.ravel(), np.repeat(face_area, 3) / 3.0)

    # φ-weighted first moment about the area-weighted centroid → dipole axis.
    c = (vert_area[:, None] * pts).sum(0) / vert_area.sum()
    d = ((vert_area * values)[:, None] * (pts - c)).sum(0)
    d_norm = np.linalg.norm(d)
    if d_norm < 1e-12:
        return
    axis = d / d_norm

    bar_len = mode_wavelength(lam)

    # Offset direction: perpendicular to the axis AND lying in the view plane
    # (axis × view_dir is ⟂ view_dir), so the shift shows on screen.
    vd = np.asarray(view_dir, dtype=float)
    vd /= np.linalg.norm(vd)
    perp = np.cross(axis, vd)
    if np.linalg.norm(perp) < 1e-8:          # axis ∥ view direction: fall back
        perp = np.cross(axis, np.array([0.0, 0.0, 1.0]))
    perp /= np.linalg.norm(perp)

    # Push out just past the silhouette edge on the +perp side, plus a margin.
    halfwidth = float(((pts - c) @ perp).max())
    offset = perp * (halfwidth + margin_frac * float(surface.length))

    half = 0.5 * bar_len * axis
    start = c + offset - half
    end   = c + offset + half

    bar = pv.Line(start, end)
    plotter.add_mesh(bar, color='green', line_width=PLOT_PARAMS['line_width'])
    plotter.add_point_labels(
        points=np.array([end]),
        labels=[f"{bar_len:.1f}"],
        font_size=12,
        text_color="green",
        shape_opacity=0.0,
        always_visible=True,
    )


def add_dipolar_mode_subplot(plotter, surface, modes, eigenvalues,
                             faces, index, row, col, text_position,
                             adj_csr, tol):
    """
    Panel of one mode, as drawn by spectralmesh_dipolar_modes.py: the field on
    the mesh, the eigenvalue and the dipolarity verdict as label, and a green
    bar of length 2√2/√λ along the dipole axis (add_mode_dipole_scale_bar).
    """
    mode_values = modes[:, index]
    dip = is_dipolar_mode(mode_values, adj_csr, tol)
    plotter.subplot(row, col)
    mcopy = surface.copy()
    mcopy["eigenmode"] = mode_values
    plotter.add_mesh(
        mcopy,
        scalars="eigenmode",
        cmap=PLOT_PARAMS['cmap'],
        show_edges=False,
        show_scalar_bar=False
    )

    eigen_label = f"k{index+1} = {eigenvalues[index]:.3g}"
    dip_label   = "dipolar" if dip else "multipolar"
    plotter.add_text(
        eigen_label + "\n" + dip_label,
        font_size=PLOT_PARAMS['font_size']['mode'],
        position=text_position,
        viewport=True
    )

    # Green reference bar: length 2√2/√λ (the sphere diameter for a dipole),
    # along this mode's φ-weighted dipole axis, offset to sit beside the mesh.
    add_mode_dipole_scale_bar(plotter, mcopy, mode_values, eigenvalues[index])


# -------------------- The figure --------------------

def plot_eigenmodes(plotter, surface, faces, eigenvalues, modes, n_modes=6, n_columns=3,
                    adj_csr=None, mode_subplot=add_eigenmode_subplot):
    """
    Draw one panel per mode, row by row, below the first row of the window.

    adj_csr : mesh adjacency for the dipolarity label; built here if not given.
    mode_subplot : the function that draws one panel, add_eigenmode_subplot
        (default) or add_dipolar_mode_subplot.
    """
    if adj_csr is None:
        adj_csr, _, _ = build_adjacency_csr_and_edge_lists(len(surface.points), faces)
    for i in range(n_modes):
        row = (i // n_columns) + 1
        col = i % n_columns
        mode_subplot(
            plotter, surface, modes, eigenvalues,
            faces, i, row, col, (0.4, -0.01),
            adj_csr, tol=1e-8
        )


def show_plot(surface, faces, eigenvalues, modes, n_modes, n_columns,
              adj_csr=None, mode_subplot=add_eigenmode_subplot):
    """
    Open the window: mesh, scale bar and colour bar on the first row, the
    modes below (see plot_eigenmodes for adj_csr and mode_subplot).
    """
    n_rows_modes = math.ceil(n_modes / n_columns)
    total_rows   = 1 + n_rows_modes
    plotter = setup_plotter(
        surface,
        shape=(total_rows, n_columns),
        size=(min(300 * n_columns, 1800),
              min(275 * total_rows, 1100))
    )

    add_original_mesh(plotter, surface)
    add_mesh_scale_bar(plotter, surface)
    limit = compute_color_limit(modes)
    add_shared_colorbar(plotter, limit)
    plot_eigenmodes(plotter, surface, faces,
                    eigenvalues, modes, n_modes, n_columns,
                    adj_csr, mode_subplot)

    plotter.link_views()
    plotter.show()


def visualize_modes(verts: np.ndarray,
                    faces: np.ndarray,
                    eigenvalues: np.ndarray,
                    modes: np.ndarray,
                    n_modes: int):
    """
    Render the first n_modes eigenfunctions on the mesh using PyVista.
    """
    surface = pyvista_surface(verts, faces)

    # arrange grid
    n_cols = max(n_modes // min(math.isqrt(n_modes - 1) + 1, 3), 3)

    show_plot(surface,
              faces,
              eigenvalues,
              modes,
              n_modes,
              n_cols)


def show_dipolar_triplet(verts: np.ndarray, faces: np.ndarray, surf: dict):
    """
    Show the dipolar modes of a surface: e1, e2 and the third mode selected in
    span{e3, e4}. `surf` is the dict returned by dipolar.compute_dipolar_triplet.
    """
    λ1, λ2, λ3, λ4 = surf['lam']
    if surf['ed3'] is not None:
        edview = surf['ed3']
        lam_edview = surf['lam_ed3']
    else:
        # Fallback view when no synthetic dipole was found: show e3+e4. Its
        # Rayleigh quotient is (λ3+λ4)/2 (e3, e4 are M-orthonormal), which is
        # the correct eigenvalue to label — a 0.0 sentinel here would make
        # the 1/√λ scale bar blow up.
        edview = surf['e3'] + surf['e4']
        lam_edview = 0.5 * (λ3 + λ4)

    modes_to_show = [surf['e1'], surf['e2'], edview]
    eigs_to_show  = [λ1, λ2, lam_edview]

    n_show    = 3
    n_columns = max(n_show // min(math.isqrt(n_show - 1) + 1, 3), 3)
    surface   = pyvista_surface(verts, faces)

    show_plot(
        surface,
        faces,
        eigs_to_show,
        np.column_stack(modes_to_show),
        n_show,
        n_columns,
        surf['adj_csr'],
        mode_subplot=add_dipolar_mode_subplot
    )
