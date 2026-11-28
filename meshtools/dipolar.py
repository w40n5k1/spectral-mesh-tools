"""
Dipolar modes of a closed surface.

A scalar field on a mesh is called dipolar when it has a single maximum and a
single minimum. The test used here (is_dipolar_mode) works on level sets: at
every threshold tried, the vertices above it must form one connected patch and
the vertices below it another.

Two procedures build the three dipolar modes of a surface from its lowest
Laplace–Beltrami eigenmodes e1, e2, e3, e4:

    compute_dipolar_triplet   The current one, used by
                              spectralmesh_dipolar_modes.py. e1 and e2 are
                              tested as they are. The third mode is sought in
                              span{e3, e4}, as φ(θ) = cos θ · e3 + sin θ · e4:
                              θ is scanned for the arcs where φ is dipolar
                              (find_dipolar_arcs) and an angle is chosen
                              inside the longest arc (select_dipolar_angle).

    process_dipolar_modes     The earlier one, used by
                              spectralmesh.py --dipolar-modes. It keeps the
                              dipolar modes among the first four and, if only
                              two are dipolar, tries a few mixing angles of
                              the other two.

Signs. The sign of an eigenmode is arbitrary, and the dipolar modes and
eigenvalues compute_dipolar_triplet returns do not depend on it. Reversing e3
or e4 maps θ to π − θ; the scan and the choice of θ are symmetric under that
reflection; and each dipolar mode is finally given the sign that makes the
largest component of its dipole axis positive (orient_mode).

Lengths. A mode of eigenvalue λ is assigned the wavelength 2π√(2/λ)
(mode_wavelength): for the dipolar modes of a sphere of radius R, where
λ = 2/R², that is 2πR, the circumference. In the figures the mode is drawn
with a bar of length wavelength/π = 2√(2/λ) (mode_scale_bar_length): on that
sphere, the diameter.
"""

import math
from math import cos, sin, pi
import sys
import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .spectrum import compute_spectrum_LB

# Eigenmodes considered for the triplet of compute_dipolar_triplet: e1 ... e4.
n_modes_default = 4


# -------------------- Utility: simple console progress --------------------

def _print_progress(prefix: str, current: int, total: int, width: int = 40, force_newline: bool = False):
    if total <= 0:
        return
    frac = current / total
    filled = int(round(width * frac))
    bar = '█' * filled + '-' * (width - filled)
    pct = frac * 100
    if sys.stdout.isatty():
        sys.stdout.write(f"\r{prefix} |{bar}| {pct:6.2f}% ({current}/{total})")
        sys.stdout.flush()
        if current == total or force_newline:
            sys.stdout.write("\n")
            sys.stdout.flush()
    else:
        if current == total or (total >= 10 and current % max(1, total // 10) == 0):
            print(f"{prefix}: {current}/{total} ({pct:.1f}%)")


# -------------------- Utility: connectivity counting --------------------

def count_components_masked(adj_csr: sp.csr_matrix, nodes: np.ndarray) -> int:
    """
    Number of connected components in the subgraph of `adj_csr` induced by
    `nodes`. Isolated nodes count as their own component.

    Uses the induced submatrix adj_csr[nodes][:, nodes] and scipy's compiled
    csgraph routine. (An internal-edge variant — select internal edges, relabel,
    rebuild a small k×k graph per call — was tried as a speedup but profiled
    ~5-10% *slower* than this slice from ~7k to ~290k vertices, because scipy's
    CSR slicing is already C-optimized and the per-call rebuild costs more. The
    slice is kept as the simpler and faster option.)
    """
    if nodes.size == 0:
        return 0
    sub = adj_csr[nodes][:, nodes]
    return connected_components(sub, directed=False, return_labels=False)


def build_adjacency_csr_and_edge_lists(n_vertices: int, faces: np.ndarray) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """
    Build symmetric adjacency CSR and unique undirected edge lists (u < v).
    Vectorized construction for speed.
    """
    a = faces[:, 0].astype(np.int64)
    b = faces[:, 1].astype(np.int64)
    c = faces[:, 2].astype(np.int64)
    rows = np.concatenate([a, b, b, c, c, a])
    cols = np.concatenate([b, a, c, b, a, c])
    data = np.ones(rows.shape[0], dtype=np.int8)
    A = sp.coo_matrix((data, (rows, cols)), shape=(n_vertices, n_vertices))
    A.sum_duplicates()
    A.data[:] = 1
    A = A.tocsr()
    A_triu = sp.triu(A, k=1).tocoo()
    edges_u = A_triu.row.astype(np.int32)
    edges_v = A_triu.col.astype(np.int32)
    return A, edges_u, edges_v


# -------------------- Dipolarity test --------------------

def is_dipolar_mode(
    values: np.ndarray,
    adj_csr: sp.csr_matrix,
    tol: float = 1e-8,
    max_order: int = 4,
) -> bool:
    """
    Strict dipolarity test via connected-components on the mesh adjacency.
    For each dyadic threshold x, the super-level set {values >= x+tol} and the
    sub-level set {values <= x-tol} must each form a single connected
    component. Early exit on the first failure.

    Thresholds are generated coarse-first: level 0 is the absolute level 0.0,
    then levels 1..max_order place thresholds at successively finer dyadic
    fractions of [min, max]. Because multipolar modes typically fail at a
    coarse level, the per-threshold early exit means most rejected modes never
    pay for the finest levels. The full set of thresholds — and therefore the
    True/False verdict for any mode — is identical to testing them all at once.
    """
    vmin, vmax = float(values.min()), float(values.max())
    span = vmax - vmin

    def component_check(x: float) -> bool:
        pos = np.nonzero(values >= tol + x)[0]
        neg = np.nonzero(values <= -tol + x)[0]
        if pos.size == 0 or neg.size == 0:
            return False
        if count_components_masked(adj_csr, pos) != 1:
            return False
        if count_components_masked(adj_csr, neg) != 1:
            return False
        return True

    # Level 0: absolute threshold at 0.0 (preserves original behavior).
    if not component_check(0.0):
        return False
    # Levels 1..max_order: finer dyadic fractions of [vmin, vmax], coarse first.
    for lvl in range(1, max_order + 1):
        step = 1 << lvl
        for k in range(1, step, 2):
            x = vmin + span * (k / step)
            if not component_check(x):
                return False
    return True


# -------------------- Wavelength and axis of a mode --------------------

def mode_wavelength(lam: float, tol: float = 1e-12) -> float:
    """
    Wavelength assigned to a mode of eigenvalue `lam`: 2π√(2/λ), a length
    (λ has units 1/length²).

    On a sphere of radius R the l=1 (dipole) eigenvalue is λ = 2/R², so
    2π√(2/λ) = 2πR: one full oscillation of a dipolar mode goes once round a
    great circle. On the unit sphere it is 2π.

    Used for the directional gyrification indices and for the tables.
    """
    safe = max(float(lam), tol)
    return 2.0 * math.pi * math.sqrt(2.0 / safe)


def mode_scale_bar_length(lam: float, tol: float = 1e-12) -> float:
    """
    Length of the bar drawn for a mode of eigenvalue `lam` in the figures:
    the wavelength divided by π, 2√(2/λ).

    On a sphere of radius R a dipolar mode has λ = 2/R², and the bar is 2R
    long: the diameter, which is the straight distance between the maximum
    and the minimum of the mode. A straight bar beside the mesh can be
    compared with the mesh; the wavelength, which is measured along the
    surface, cannot.
    """
    return mode_wavelength(lam, tol) / math.pi


def dipole_axis(verts: np.ndarray, faces: np.ndarray, values: np.ndarray) -> np.ndarray:
    """
    Unit dipole axis of a mode: the phi-weighted first moment about the
    area-weighted centroid,

        d = sum_i A_i phi_i (p_i - c),   c = sum_i A_i p_i / sum_i A_i,

    normalised. Points from the negative lobe toward the positive one. Same
    definition used by the green scale bar in add_mode_dipole_scale_bar; kept
    standalone here so it can be called without a plotter.
    Returns a zero vector if the moment is degenerate.
    """
    pts = np.asarray(verts, dtype=float)
    tri = np.asarray(faces)
    face_area = 0.5 * np.linalg.norm(
        np.cross(pts[tri[:, 1]] - pts[tri[:, 0]],
                 pts[tri[:, 2]] - pts[tri[:, 0]]), axis=1)
    vert_area = np.zeros(len(pts))
    np.add.at(vert_area, tri.ravel(), np.repeat(face_area, 3) / 3.0)
    c = (vert_area[:, None] * pts).sum(0) / vert_area.sum()
    d = ((vert_area * values)[:, None] * (pts - c)).sum(0)
    n = np.linalg.norm(d)
    return d / n if n > 1e-12 else np.zeros(3)


def orient_mode(verts: np.ndarray, faces: np.ndarray, values: np.ndarray) -> np.ndarray:
    """
    Sign convention for a dipolar mode. The sign of an eigenmode is arbitrary;
    this returns `values` or -`values`, whichever has the largest component of
    its dipole axis (dipole_axis) positive. A mode that runs mainly along x
    then has its positive lobe on the +x side, and likewise for y and z.
    """
    axis = dipole_axis(verts, faces, values)
    return -values if axis[np.argmax(np.abs(axis))] < 0 else values


# -------------------- Dipolar Arc Search (half-range) --------------------

def _extract_circular_runs(mask: np.ndarray, min_steps: int = 1) -> List[np.ndarray]:
    """
    Return contiguous runs of True in a *circular* boolean array, each as an
    array of indices in natural circular order. Runs shorter than `min_steps`
    are discarded. The domain [0, π) is circular here because θ and θ+π give
    the same mode (up to sign), so a run may legitimately wrap the boundary.
    """
    n = mask.size
    if mask.all():
        return [np.arange(n)]
    if not mask.any():
        return []

    # Rotate so index 0 is False; no True run can then be split at the seam.
    first_false = int(np.argmax(~mask))
    rolled = np.roll(mask, -first_false)

    runs = []
    i = 0
    while i < n:
        if rolled[i]:
            j = i
            while j < n and rolled[j]:
                j += 1
            if (j - i) >= min_steps:
                runs.append((np.arange(i, j) + first_false) % n)
            i = j
        else:
            i += 1
    return runs


def per_face_gradients(verts: np.ndarray, faces: np.ndarray, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gradient of the piecewise-linear field `phi` on every face, and the face
    areas. Returns (grad (n_faces, 3), area (n_faces,)); degenerate faces get
    zero gradient and zero area.
    """
    v0 = verts[faces[:, 0]];  v1 = verts[faces[:, 1]];  v2 = verts[faces[:, 2]]
    p0 =  phi[faces[:, 0]];   p1 =  phi[faces[:, 1]];   p2 =  phi[faces[:, 2]]

    e1 = v1 - v0
    e2 = v2 - v0
    nv = np.cross(e1, e2)
    nn = np.einsum('fi,fi->f', nv, nv)

    mask = nn > 1e-28
    area = np.zeros_like(nn)
    grad = np.zeros((faces.shape[0], 3), dtype=float)

    if np.any(mask):
        e1m = e1[mask]; e2m = e2[mask]; nvm = nv[mask]; nnm = nn[mask]
        p0m = p0[mask]; p1m = p1[mask]; p2m = p2[mask]
        area_mask = 0.5 * np.sqrt(nnm)
        dp1  = (p1m - p0m)[:, None]
        dp2  = (p2m - p0m)[:, None]
        grad_mask = (dp1 * np.cross(e2m, nvm)
                   + dp2 * np.cross(nvm, e1m)) / nnm[:, None]
        grad[mask] = grad_mask
        area[mask] = area_mask
    return grad, area


def _gradient_covariance_spectral_gap_from_precomputed(
    grad_e3: np.ndarray,
    grad_e4: np.ndarray,
    area: np.ndarray,
    c: float,
    s: float
) -> float:
    grad_phi = c * grad_e3 + s * grad_e4
    G = np.einsum('f,fi,fj->ij', area, grad_phi, grad_phi)
    evals = np.sort(np.linalg.eigvalsh(G))[::-1]
    return float(evals[0] - evals[1])


def find_dipolar_arcs(
    e3: np.ndarray,
    e4: np.ndarray,
    faces: np.ndarray,
    adj_csr: sp.csr_matrix,
    n_scan: int = 360,
    tol: float = 1e-8,
    min_arc_frac: float = 0.05,
    coarse_factor: int = 10,
    verbose: bool = False,
) -> List[np.ndarray]:
    """
    Find every angular arc on [0, π) where φ(θ) = cos θ · e3 + sin θ · e4 is
    dipolar. Returns a list of index arrays (into the fine θ grid), sorted by
    decreasing length; arcs shorter than min_arc_frac · n_scan are discarded.

    Strategy — coarse→fine, no approximation for retained arcs:
      1. Test dipolarity on a coarse grid of n_scan/coarse_factor angles.
      2. Dilate the coarse hits by ±1 bin (circularly) and refine every fine
         angle that falls inside a dilated coarse bin.

    Guarantee: any arc we keep contains at least one coarse sample, so the
    coarse pass cannot miss it. This holds when the coarse spacing
    (n_scan / n_coarse fine steps) is no larger than the smallest kept arc
    (min_steps fine steps). If the requested coarse_factor would violate this,
    n_coarse is automatically tightened (with a warning) so the guarantee always
    holds; correctness is never traded for the coarse speedup.
    """
    thetas = np.linspace(0, math.pi, n_scan, endpoint=False)

    # ---- Coarse grid, sized to guarantee no arc is missed ----
    # The no-missed-arc property needs the coarse spacing (n_scan / n_coarse
    # fine steps) to be no larger than the smallest kept arc (min_steps fine
    # steps): then any retained arc spans at least one coarse sample. We honour
    # the requested coarse_factor but tighten n_coarse upward if it would
    # violate the guarantee, warning rather than failing or silently missing.
    min_steps = max(1, int(np.ceil(min_arc_frac * n_scan)))
    required_n_coarse = int(math.ceil(n_scan / min_steps))
    requested_n_coarse = max(8, n_scan // coarse_factor)
    n_coarse = max(requested_n_coarse, required_n_coarse)
    if requested_n_coarse < required_n_coarse:
        warnings.warn(
            f"coarse_factor={coarse_factor} gives n_coarse={requested_n_coarse}, "
            f"too sparse to guarantee detection of arcs >= {min_steps} steps; "
            f"tightened to n_coarse={required_n_coarse}.",
            stacklevel=2,
        )

    coarse_thetas = np.linspace(0, math.pi, n_coarse, endpoint=False)
    coarse_dipolar = np.zeros(n_coarse, dtype=bool)

    show_progress = verbose or sys.stdout.isatty()
    if show_progress:
        print(f"Coarse scan (half-range): {n_coarse} angles")

    for i, t in enumerate(coarse_thetas):
        if show_progress:
            _print_progress("Coarse scan", i + 1, n_coarse)
        phi = math.cos(t) * e3 + math.sin(t) * e4
        coarse_dipolar[i] = is_dipolar_mode(phi, adj_csr, tol)

    if show_progress:
        _print_progress("Coarse scan", n_coarse, n_coarse, force_newline=True)
        print(f"Coarse positives: {int(coarse_dipolar.sum())}/{n_coarse}")

    if not coarse_dipolar.any():
        if show_progress:
            print("No coarse positives found.")
        return []

    # ---- Circular ±1-bin dilation, then map dilated coarse bins to fine angles ----
    dilated = (coarse_dipolar
               | np.roll(coarse_dipolar, 1)
               | np.roll(coarse_dipolar, -1))

    refine_fine = np.zeros(n_scan, dtype=bool)
    for b in np.nonzero(dilated)[0]:
        a0 = math.pi * b / n_coarse
        a1 = math.pi * (b + 1) / n_coarse
        refine_fine |= (thetas >= a0) & (thetas < a1)
    fine_indices = np.nonzero(refine_fine)[0]

    if show_progress:
        print(f"Refining {fine_indices.size} fine angles inside dilated coarse arcs")

    # ---- Fine refinement: authoritative test on every candidate fine angle ----
    dipolar_mask = np.zeros(n_scan, dtype=bool)
    for pos, k in enumerate(fine_indices):
        if show_progress and (pos % max(1, fine_indices.size // 10) == 0):
            _print_progress("Fine refine", pos + 1, fine_indices.size)
        t = float(thetas[k])
        phi = math.cos(t) * e3 + math.sin(t) * e4
        dipolar_mask[k] = is_dipolar_mode(phi, adj_csr, tol)
    if show_progress:
        _print_progress("Fine refine", fine_indices.size, fine_indices.size, force_newline=True)
        print(f"Refined dipolar samples: {int(dipolar_mask.sum())}/{n_scan}")

    # ---- Extract arcs, discard short ones (min_steps computed above) ----
    arcs = _extract_circular_runs(dipolar_mask, min_steps=min_steps)
    arcs.sort(key=len, reverse=True)
    return arcs


# -------------------- Quasi-mode selection criteria --------------------
#
# A "criterion" chooses θ* within a single, already-identified dipolar arc.
# Every criterion shares the signature
#
#     criterion(arc, thetas, ctx) -> float        # θ* in radians
#
# so new ones can be added below and registered in CRITERIA without touching
# the caller. Planned future additions (each fits this same signature):
#   - proto-saddle gradient minimum  (Criterion 2: max over the arc of the
#     smallest |∇φ| away from the true extrema)
#   - nodal-area balance             (Criterion 4: |Area(φ>0) − Area(φ<0)| min)
#   - gradient-axis orthogonality    (Criterion 5: ∇φ most orthogonal to
#     ∇e1, ∇e2 as direction fields)
# A criterion reads only the ctx fields it needs.


@dataclass
class CriterionContext:
    """Everything any selection criterion might need; criteria use a subset."""
    e3: np.ndarray
    e4: np.ndarray
    verts: np.ndarray
    faces: np.ndarray
    adj_csr: sp.csr_matrix
    grad_e3: Optional[np.ndarray] = None
    grad_e4: Optional[np.ndarray] = None
    area_faces: Optional[np.ndarray] = None
    lam3: Optional[float] = None
    lam4: Optional[float] = None


def _arc_midpoint_theta(arc: np.ndarray, thetas: np.ndarray) -> float:
    """
    Centre of an arc as the scan grid shows it: the angle midway between its
    first and its last sample. Used to list arcs and to compare them; the
    angle finally selected comes from locate_arc_ends.

    With an odd number of samples that is the middle sample. With an even
    number it lies half a grid step above the lower of the two middle samples,
    between grid points. Taking one of those two samples instead would make
    the result depend on the direction in which θ runs, and that direction is
    set by the arbitrary signs of e3 and e4: reversing one of them maps θ to
    π − θ. The centre has no such dependence: the centre of the reflected arc
    is the reflection of the centre.

    An arc that covers the whole circle has no ends and no centre. For it the
    sample v2.19 took is kept, θ = π/2, which is its own reflection.
    """
    n = len(arc)
    if n == len(thetas):
        return float(thetas[n // 2])
    step   = math.pi / len(thetas)
    centre = float(thetas[arc[(n - 1) // 2]])
    return centre if n % 2 else centre + 0.5 * step


# Number of halvings used to locate each end of a dipolar arc. Ten of them
# bring the grid step of 0.5° down to 0.0005°.
ARC_END_BISECTIONS = 10


def locate_arc_ends(arc: np.ndarray,
                    e3: np.ndarray,
                    e4: np.ndarray,
                    adj_csr: sp.csr_matrix,
                    n_scan: int = 360,
                    tol: float = 1e-8,
                    n_bisections: int = ARC_END_BISECTIONS) -> Tuple[float, float]:
    """
    Where a dipolar arc begins and where it ends, in radians.

    The scan places each end only within one grid step: somewhere between the
    outermost sample of the arc, where φ(θ) = cos θ · e3 + sin θ · e4 is
    dipolar, and the next grid angle, where the scan found it is not. That
    interval is halved `n_bisections` times, keeping each time the half across
    which dipolarity changes, and the middle of what is left is returned.

    Returns (start, end) with start < end. The arc is not reduced to [0, π):
    one that runs across θ = π has end > π (θ and θ + π give the same mode up
    to sign). An arc that covers the whole circle has no ends; (0, π) is
    returned for it.

    Reversing e3 or e4 reflects θ to π − θ, and with it every angle tested
    here, so the two ends of the reflected arc are the reflections of these.
    """
    if len(arc) == n_scan:
        return 0.0, math.pi
    step = math.pi / n_scan

    def boundary(inside: float, outside: float) -> float:
        for _ in range(n_bisections):
            middle = 0.5 * (inside + outside)
            phi = math.cos(middle) * e3 + math.sin(middle) * e4
            if is_dipolar_mode(phi, adj_csr, tol):
                inside = middle
            else:
                outside = middle
        return 0.5 * (inside + outside)

    first = step * int(arc[0])
    last  = first + step * (len(arc) - 1)
    return boundary(first, first - step), boundary(last, last + step)


def criterion_arc_midpoint(arc: np.ndarray, thetas: np.ndarray,
                           ctx: CriterionContext) -> float:
    """
    Criterion 1 — arc midpoint.
    The centre of the arc maximises the angular margin to both bifurcation
    boundaries (where a new max/min pair is about to nucleate). Cheap, robust;
    the default. The two boundaries are located by bisection (locate_arc_ends),
    so the centre is not tied to the scan grid.
    """
    start, end = locate_arc_ends(arc, ctx.e3, ctx.e4, ctx.adj_csr, n_scan=len(thetas))
    return (0.5 * (start + end)) % math.pi


def criterion_spectral_gap(arc: np.ndarray, thetas: np.ndarray,
                           ctx: CriterionContext) -> float:
    """
    Criterion 3 — gradient-covariance spectral gap.
    Returns the angle in the arc maximising λ1 − λ2 of
    G = Σ_f area_f (∇φ_f ⊗ ∇φ_f): the representative whose gradient energy is
    most concentrated on a single surface axis, i.e. furthest (in function
    space) from acquiring a second gradient axis at a bifurcation.
    Uses ctx's precomputed per-face gradients/areas, recomputing if absent.
    """
    grad_e3, grad_e4, area = ctx.grad_e3, ctx.grad_e4, ctx.area_faces
    if grad_e3 is None or grad_e4 is None or area is None:
        grad_e3, area = per_face_gradients(ctx.verts, ctx.faces, ctx.e3)
        grad_e4, _ = per_face_gradients(ctx.verts, ctx.faces, ctx.e4)

    valid = area > 0
    if not np.any(valid):
        return _arc_midpoint_theta(arc, thetas)
    g3, g4, a = grad_e3[valid], grad_e4[valid], area[valid]

    best_theta = _arc_midpoint_theta(arc, thetas)
    best_gap = -np.inf
    for idx in arc:
        t = float(thetas[idx])
        c, s = math.cos(t), math.sin(t)
        gap = _gradient_covariance_spectral_gap_from_precomputed(g3, g4, a, c, s)
        if gap > best_gap:
            best_gap, best_theta = gap, t
    return best_theta

# Registry of within-arc criteria. Add new criteria here by name.
CRITERIA = {
    "arc_midpoint": criterion_arc_midpoint,   # Criterion 1 (default)
    "spectral_gap": criterion_spectral_gap,   # Criterion 3
}


def select_dipolar_angle(
    e3: np.ndarray,
    e4: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    arc_indices: List[np.ndarray],
    adj_csr: sp.csr_matrix,
    grad_e3: Optional[np.ndarray] = None,
    grad_e4: Optional[np.ndarray] = None,
    area_faces: Optional[np.ndarray] = None,
    lam3: Optional[float] = None,
    lam4: Optional[float] = None,
    use_spectral_gap: bool = False,
    criterion: Optional[str] = None,
    n_scan: int = 360,
    verbose: bool = False,
) -> Optional[float]:
    """
    Select θ* from the dipolar arcs (θ on [0, π)), in two stages.

    Stage 1 — choose the arc: take the longest arc, by its number of samples
    on the scan grid; if several tie for longest and lam3, lam4 are supplied,
    break the tie by the largest wavelength (mode_wavelength) at the midpoint,
    with λ(θ) = cos²θ · lam3 + sin²θ · lam4 (equivalently, the
    smallest-eigenvalue arc).

    Stage 2 — choose the angle within that arc: delegate to a named criterion
    from CRITERIA. Default "arc_midpoint" (Criterion 1); "spectral_gap" is
    Criterion 3. `use_spectral_gap=True` is shorthand for criterion=
    "spectral_gap", kept for backward compatibility; an explicit `criterion`
    name takes precedence.
    """
    if not arc_indices:
        return None

    thetas = np.linspace(0, math.pi, n_scan, endpoint=False)

    # Resolve the criterion (explicit name wins over the legacy boolean).
    if criterion is None:
        criterion = "spectral_gap" if use_spectral_gap else "arc_midpoint"
    if criterion not in CRITERIA:
        raise ValueError(f"Unknown criterion '{criterion}'. "
                         f"Available: {sorted(CRITERIA)}")

    # ---- Stage 1: choose the arc ----
    max_len = len(arc_indices[0])  # arc_indices is sorted by decreasing length
    longest = [a for a in arc_indices if len(a) == max_len]
    if len(longest) == 1 or lam3 is None or lam4 is None:
        best_arc = longest[0]
    else:
        def midpoint_wavelength(arc: np.ndarray) -> float:
            th = _arc_midpoint_theta(arc, thetas)
            c, s = math.cos(th), math.sin(th)
            return mode_wavelength(c * c * lam3 + s * s * lam4)
        best_arc = max(longest, key=midpoint_wavelength)
        if verbose:
            print(f"Tie among {len(longest)} equal-length arcs; "
                  f"chose largest-wavelength midpoint.")

    # ---- Stage 2: choose the angle within the arc ----
    if verbose:
        print(f"Selecting θ* in arc of {len(best_arc)} samples via '{criterion}'.")
    ctx = CriterionContext(
        e3=e3, e4=e4, verts=verts, faces=faces, adj_csr=adj_csr,
        grad_e3=grad_e3, grad_e4=grad_e4, area_faces=area_faces,
        lam3=lam3, lam4=lam4,
    )
    return CRITERIA[criterion](best_arc, thetas, ctx)


# -------------------- The three dipolar modes of a surface --------------------

def compute_dipolar_triplet(verts: np.ndarray,
                            faces: np.ndarray,
                            n_modes: int = n_modes_default,
                            use_spectral_gap: bool = False,
                            verbose: bool = False,
                            label: str = ""):
    """
    The three dipolar modes of a surface: spectrum, dipolarity test on e1 and
    e2, arc search in span{e3, e4}, and selection of theta*. The identical
    procedure is run on a surface and on its convex hull. `label` prefixes
    console output.

    Returns a dict with
        modes, eigs      the dipolar modes found (three at most) and their
                         eigenvalues
        e1, e2, e3, e4   the first four eigenmodes, and `lam` their eigenvalues
        ed3, lam_ed3     the third dipolar mode, cos θ* · e3 + sin θ* · e4, and
                         its Rayleigh quotient cos²θ* · λ3 + sin²θ* · λ4; both
                         None when span{e3, e4} holds no dipolar arc
        verts, faces, adj_csr
    e1, e2 and ed3 carry the sign convention of orient_mode.
    """
    nv = verts.shape[0]

    total_required = n_modes + 2
    print(f"{label}Computing {n_modes} candidate modes (requesting {total_required} eigs)…")
    eigenvalues_full, modes_full = compute_spectrum_LB(verts, faces, total_required)

    # Extract first four nontrivial modes
    e1, e2, e3, e4 = (modes_full[:, i] for i in (0, 1, 2, 3))
    λ1, λ2, λ3, λ4 = (eigenvalues_full[i] for i in (0, 1, 2, 3))

    # e1 and e2 are used as they are, so their sign is settled here. e3 and e4
    # only span the plane that is scanned: their signs do not matter.
    e1 = orient_mode(verts, faces, e1)
    e2 = orient_mode(verts, faces, e2)

    # Build adjacency CSR for the connectivity tests (masked component counts).
    adj_csr, _, _ = build_adjacency_csr_and_edge_lists(nv, faces)

    # Precompute per-face gradients for e3 and e4 (used for spectral-gap)
    grad_e3, area_faces = per_face_gradients(verts, faces, e3)
    grad_e4, _ = per_face_gradients(verts, faces, e4)

    # Test e1, e2 for dipolarity
    dipolar_modes = []
    dipolar_eigs  = []
    if is_dipolar_mode(e1, adj_csr, tol=1e-8):
        dipolar_modes.append(e1)
        dipolar_eigs.append(λ1)
    if is_dipolar_mode(e2, adj_csr, tol=1e-8):
        dipolar_modes.append(e2)
        dipolar_eigs.append(λ2)

    # Search for dipolar quasi-mode in span{e3, e4}
    N_SCAN = 360
    ed3    = None
    λ_ed3  = None

    print(f"{label}Scanning span{{e3, e4}} for dipolar arcs (coarse-to-fine)...")
    arcs = find_dipolar_arcs(
        e3, e4, faces, adj_csr,
        n_scan=N_SCAN, tol=1e-8, min_arc_frac=0.05,
        coarse_factor=10, verbose=verbose
    )

    if arcs:
        # Report each arc's angular width and its midpoint angle/wavelength.
        # Half-range: each fine step spans 180 / N_SCAN degrees.
        deg_per_step = 180.0 / N_SCAN
        thetas = np.linspace(0, math.pi, N_SCAN, endpoint=False)
        print(f"{label}Found {len(arcs)} dipolar arc(s) on the {deg_per_step:g}° grid:")
        for ai, a in enumerate(arcs):
            width_deg = len(a) * deg_per_step
            th_mid = _arc_midpoint_theta(a, thetas)
            c, s = math.cos(th_mid), math.sin(th_mid)
            lam_mid = c * c * λ3 + s * s * λ4
            print(f"{label}  arc {ai+1}: width = {width_deg:5.1f}°, "
                  f"midpoint θ = {math.degrees(th_mid):7.2f}°, "
                  f"λ_mid = {lam_mid:.4g}, wavelength = {mode_wavelength(lam_mid):.4g}")

        theta_star = select_dipolar_angle(
            e3, e4, verts, faces, arcs, adj_csr,
            grad_e3=grad_e3, grad_e4=grad_e4, area_faces=area_faces,
            lam3=λ3, lam4=λ4,
            use_spectral_gap=use_spectral_gap,
            n_scan=N_SCAN, verbose=verbose
        )
        method_name = ("spectral-gap (Criterion 3)" if use_spectral_gap else "arc-midpoint (Criterion 1)")
        print(f"{label}Selected θ* = {np.degrees(theta_star):.3f}°  [{method_name}]")

        c, s = math.cos(theta_star), math.sin(theta_star)
        ed3 = orient_mode(verts, faces, c * e3 + s * e4)
        λ_ed3 = c**2 * λ3 + s**2 * λ4
        # The centre of an arc is not one of the angles the scan tested, so
        # the mode there is tested as well.
        if not is_dipolar_mode(ed3, adj_csr, tol=1e-8):
            print(f"{label}Warning: the mode at θ* fails the dipolarity test, "
                  f"although θ* lies inside a dipolar arc.")
        dipolar_modes.append(ed3)
        dipolar_eigs.append(λ_ed3)
    else:
        print(f"{label}No dipolar arc found in span{{e3, e4}}.")

    print(f"{label}Found {len(dipolar_modes)} dipolar mode(s).")

    return dict(
        verts=verts, faces=faces,
        modes=dipolar_modes, eigs=dipolar_eigs,
        e1=e1, e2=e2, e3=e3, e4=e4,
        lam=(λ1, λ2, λ3, λ4),
        adj_csr=adj_csr, ed3=ed3, lam_ed3=λ_ed3,
    )


# -------------------- Earlier method (spectralmesh.py --dipolar-modes) --------------------

def process_dipolar_modes(
    verts: np.ndarray,
    faces: np.ndarray,
    evals: np.ndarray,
    modes: np.ndarray,
    max_iter: int = 3
) -> Tuple[np.ndarray, np.ndarray]:
    """
    From the first 4 modes extract all dipolar ones (d1,d2).
    If only two are dipolar, mix the two non-dipolar to find a third (d3)
    by enumerating x = ±(2n+1)/2^k for k=1..max_iter.
    Prints status messages along the way.
    Returns:
      - d_evs  : array of length 3
      - d_mods : ndarray of shape (n_vertices, 3)
    """
    # 1) build the mesh adjacency for the dipolar test
    n_verts = verts.shape[0]
    adj_csr, _, _ = build_adjacency_csr_and_edge_lists(n_verts, faces)

    # 2) identify true dipolar among the first four
    dip_idxs = []
    for i in range(min(4, evals.shape[0])):
        if is_dipolar_mode(modes[:, i], adj_csr):
            dip_idxs.append(i)

    print(f"Found {len(dip_idxs)} dipolar modes among the first 4")

    # collect d1, d2
    d_evs, d_mods = [], []
    for idx in dip_idxs:
        d_evs.append(evals[idx])
        d_mods.append(modes[:, idx])

    # if already have 3 or more, just truncate to three
    if len(d_evs) >= 3:
        d_evs  = np.array(d_evs[:3])
        d_mods = np.stack(d_mods[:3], axis=1)
        return d_evs, d_mods

    # only two dipolar → mix the two nondipolar to find a third
    nondip = [i for i in range(4) if i not in dip_idxs]
    if len(nondip) < 2:
        raise RuntimeError("Not enough modes to mix for a third dipolar")

    print("Searching for non-eigenmodal dipolar modes")
    i1, i2   = nondip[:2]
    ev1, ev2 = evals[i1], evals[i2]
    m1, m2   = modes[:, i1], modes[:, i2]

    found = False
    # enumerate x = ±(2n+1)/2^k
    for k in range(1, max_iter + 1):
        denom = 2 ** k
        for n in range(2 ** (k - 1)):
            x_base = (2*n + 1) / denom
            for x in ( x_base, -x_base ):
                print(f"Testing dip_candidate = {cos(pi*(x)/2):.3f}*m1 + {sin(pi*(x)/2):.3f}*m2")
                dc = cos(pi*(x)/2) * m1 + sin(pi*(x)/2) * m2
                if is_dipolar_mode(dc, adj_csr):
                    xd    = x
                    d3_ev = cos(pi*(xd)/2)**2 *ev1  + sin(pi*(xd)/2)**2 *ev2
                    d3_md = dc
                    print(f"Found dipolar mode d3 = {cos(pi*(xd)/2):.3f}*m1 + {sin(pi*(xd)/2):.3f}*m2")
                    found = True
                    break
            if found:
                break
        if found:
            break

    if found:
        d_evs.append(d3_ev)
        d_mods.append(d3_md)
    else:
        print("Warning: no mixed dipolar found; using fallback mode")
        d_evs.append(ev2)
        d_mods.append(m2)

    # now we have exactly three dipolar modes
    d_evs  = np.array(d_evs)
    d_mods = np.stack(d_mods, axis=1)
    return d_evs, d_mods
