"""
hemisphere.py
-------------
Generate a closed, watertight triangular mesh of a unit hemisphere
(spherical dome + flat disk base) in binary STL format.

Vertices are distributed as uniformly as possible via Fibonacci / golden-angle
spirals, giving well-conditioned triangles suitable for Laplace-Beltrami
eigenmode computation.

Usage
-----
    python hemisphere.py [--nvertex N] [--output FILE]

    --nvertex   Target vertex count (default: 2000)
    --output    Output STL path    (default: hemisphere.stl)

Vertex layout
-------------
    Index range [0,         M)          – equatorial ring  (z = 0, r = 1)
    Index range [M,         M+N_d)      – dome interior    (z > 0, r = 1)
    Index range [M+N_d,     M+N_d+N_k)  – disk interior   (z = 0, r < 1)

A single vertex array is built once and shared by both triangulations, so
equatorial vertices have exactly one index each and the two sub-meshes are
topologically connected along the shared boundary.

Triangulation strategy
----------------------
    Dome surface  : 3-D convex hull of verts[0 : M+N_d].
                    Because every vertex lies on the unit sphere (which is
                    convex), the hull gives the exact surface triangulation.
    Flat disk     : 2-D Delaunay triangulation of
                    verts[0:M]  ∪  verts[M+N_d : M+N_d+N_k].
                    Disk-interior indices are remapped to global indices
                    before the triangles are stored.

Dependencies: numpy, scipy
"""

import argparse
import struct
import sys

import numpy as np
from scipy.spatial import ConvexHull, Delaunay


# ---------------------------------------------------------------------------
# 1.  Vertex allocation
# ---------------------------------------------------------------------------

def compute_allocation(N: int):
    """
    Return (M, N_d, N_k) with M + N_d + N_k == N, chosen so that the
    mean edge length is as uniform as possible across both surfaces.

    For equilateral triangles of edge length  e = 2π/M  the vertex counts
    that give equal edge density are:

        N_d  ≈  4π / (√3 e²) − M       [dome area 2π]
        N_k  ≈  2π / (√3 e²) − M       [disk area  π]
        N    ≈  M² √3 / (2π) − M       [total]

    Inverting the last relation (a quadratic in M) gives M; N_d and N_k
    are then scaled so that their sum exactly fills N − M.
    """
    a = np.sqrt(3.0) / (2.0 * np.pi)          # N ≈ a M² − M
    M = max(20, int(round((-1.0 + np.sqrt(1.0 + 4.0 * a * N)) / (2.0 * a))))

    e2      = (2.0 * np.pi / M) ** 2
    rt3     = np.sqrt(3.0)
    N_d_raw = max(1.0, 4.0 * np.pi / (rt3 * e2) - M)   # dome  (area 2π)
    N_k_raw = max(1.0, 2.0 * np.pi / (rt3 * e2) - M)   # disk  (area  π)

    remaining = N - M
    frac_d    = N_d_raw / (N_d_raw + N_k_raw)
    N_d       = max(10, int(round(frac_d * remaining)))
    N_k       = max(10, remaining - N_d)
    return M, N_d, N_k


# ---------------------------------------------------------------------------
# 2.  Point generation
# ---------------------------------------------------------------------------

def fibonacci_hemisphere(n: int) -> np.ndarray:
    """
    n points on the open upper hemisphere via the equal-area golden-angle
    spiral.  Sampling z uniformly in (0, 1) is equivalent to sampling the
    area element sin θ dθ uniformly, giving an asymptotically uniform
    surface density.
    """
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    i      = np.arange(n, dtype=float)
    z      = (i + 0.5) / n                    # uniform in (0, 1)
    theta  = np.arccos(z)                     # polar angle ∈ (0, π/2)
    phi    = 2.0 * np.pi * i / golden
    sin_t  = np.sin(theta)
    return np.column_stack([sin_t * np.cos(phi),
                            sin_t * np.sin(phi),
                            z])


def equatorial_ring(m: int) -> np.ndarray:
    """m equally-spaced points on the unit circle at z = 0."""
    phi = 2.0 * np.pi * np.arange(m) / m
    return np.column_stack([np.cos(phi), np.sin(phi), np.zeros(m)])


def disk_interior(k: int) -> np.ndarray:
    """
    k interior points of the open unit disk at z = 0 via the Fibonacci
    sunflower.  Radial spacing  r_i = √((i + 0.5) / k)  gives a uniform
    area density (equal number of points per annulus of equal area).
    """
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    i      = np.arange(k, dtype=float)
    r      = np.sqrt((i + 0.5) / k)           # uniform area element
    phi    = 2.0 * np.pi * i / golden
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), np.zeros(k)])


# ---------------------------------------------------------------------------
# 3.  Unified vertex array
# ---------------------------------------------------------------------------

def build_vertices(M: int, N_d: int, N_k: int) -> np.ndarray:
    """
    Return the single vertex array used by both triangulations:

        verts[0        : M       ]  –  equatorial ring
        verts[M        : M+N_d   ]  –  dome interior
        verts[M+N_d    : M+N_d+N_k] –  disk interior
    """
    return np.vstack([equatorial_ring(M),
                      fibonacci_hemisphere(N_d),
                      disk_interior(N_k)])


# ---------------------------------------------------------------------------
# 4.  Triangulation  (both work on slices of the shared vertex array)
# ---------------------------------------------------------------------------

def triangulate_dome(verts: np.ndarray, M: int, N_d: int) -> np.ndarray:
    """
    Convex hull of verts[0 : M+N_d]  (equatorial ring + dome interior).
    Every point lies on the unit sphere so the hull recovers the surface
    exactly.  Returns (F_dome, 3) triangle index array into `verts`.
    """
    sub  = verts[:M + N_d]
    hull = ConvexHull(sub)

    tris = []
    for k, simplex in enumerate(hull.simplices):
        # Discard flat base facets (all three vertices at z ≈ 0)
        if sub[simplex, 2].max() < 1e-9:
            continue
        # Re-orient winding to match the outward hull normal
        outward = hull.equations[k, :3]
        a, b, c = sub[simplex]
        if np.dot(np.cross(b - a, c - a), outward) < 0.0:
            simplex = simplex[[0, 2, 1]]
        tris.append(simplex.tolist())   # indices already global (sub starts at 0)

    return np.asarray(tris, dtype=int)


def triangulate_disk(verts: np.ndarray, M: int, N_d: int, N_k: int) -> np.ndarray:
    """
    2-D Delaunay of the equatorial ring + disk interior.

    A local sub-array [ verts[0:M] | verts[M+N_d:] ] is assembled for
    Delaunay; local indices >= M are then shifted by N_d to recover the
    correct global indices into `verts`.

    Returns (F_disk, 3) triangle index array into `verts`.
    """
    eq_block   = verts[:M]                         # global indices 0 … M-1
    disk_block = verts[M + N_d : M + N_d + N_k]   # global indices M+N_d … end
    sub        = np.vstack([eq_block, disk_block])

    tri = Delaunay(sub[:, :2])
    # Local indices 0…M-1 are equatorial (global = local, no shift needed).
    # Local indices M…M+N_k-1 are disk interior (global = local + N_d).
    local_tris          = tri.simplices.copy()
    local_tris[local_tris >= M] += N_d             # → global indices

    # 2-D Delaunay is CCW → face normal +z.
    # Flip winding so outward normal points −z (away from solid interior).
    return local_tris[:, [0, 2, 1]]


# ---------------------------------------------------------------------------
# 5.  STL output  (single vertex array)
# ---------------------------------------------------------------------------

def write_binary_stl(path: str,
                     verts: np.ndarray,
                     dome_tris: np.ndarray,
                     disk_tris: np.ndarray) -> int:
    """
    Write a binary STL file.  Both triangle sets index into the same
    `verts` array.  Returns the total number of triangles written.
    """
    all_tris = np.vstack([dome_tris, disk_tris])
    n_tri    = len(all_tris)

    hdr = b'Hemisphere mesh - Laplace-Beltrami eigenmode mesh'
    hdr = hdr[:80].ljust(80, b'\x00')

    fmt_n = struct.Struct('<3f')
    fmt_v = struct.Struct('<3f')
    fmt_a = struct.Struct('<H')

    with open(path, 'wb') as f:
        f.write(hdr)
        f.write(struct.pack('<I', n_tri))
        for t in all_tris:
            a, b, c = verts[t[0]], verts[t[1]], verts[t[2]]
            n  = np.cross(b - a, c - a).astype(float)
            nn = np.linalg.norm(n)
            if nn:
                n /= nn
            f.write(fmt_n.pack(*n))
            f.write(fmt_v.pack(*a.astype(float)))
            f.write(fmt_v.pack(*b.astype(float)))
            f.write(fmt_v.pack(*c.astype(float)))
            f.write(fmt_a.pack(0))

    return n_tri


# ---------------------------------------------------------------------------
# 6.  Mesh quality diagnostics
# ---------------------------------------------------------------------------

def edge_stats(verts: np.ndarray, tris: np.ndarray):
    """Return (mean, std, min, max) of all triangle edge lengths."""
    a = verts[tris[:, 0]]
    b = verts[tris[:, 1]]
    c = verts[tris[:, 2]]
    L = np.concatenate([np.linalg.norm(b - a, axis=1),
                        np.linalg.norm(c - b, axis=1),
                        np.linalg.norm(a - c, axis=1)])
    return L.mean(), L.std(), L.min(), L.max()


# ---------------------------------------------------------------------------
# 7.  Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nvertex', type=int, default=2000, metavar='N',
                        help='Target vertex count (default: %(default)s)')
    parser.add_argument('--output', default='hemisphere.stl', metavar='FILE',
                        help='Output STL path (default: %(default)s)')
    args = parser.parse_args()

    if args.nvertex < 50:
        sys.exit('error: --nvertex must be at least 50')

    N = args.nvertex

    # --- allocation ---
    M, N_d, N_k = compute_allocation(N)
    actual_N    = M + N_d + N_k
    e_mean      = 2.0 * np.pi / M

    print(f'\nVertex allocation  (target {N})')
    print(f'  Equatorial ring : {M:6d}   indices [0, {M})')
    print(f'  Dome interior   : {N_d:6d}   indices [{M}, {M+N_d})')
    print(f'  Disk interior   : {N_k:6d}   indices [{M+N_d}, {M+N_d+N_k})')
    print(f'  Total vertices  : {actual_N:6d}')
    print(f'  Design edge len : {e_mean:.4f}  (= 2π / M)')

    # --- single unified vertex array ---
    verts = build_vertices(M, N_d, N_k)

    # --- triangulate (both index into verts) ---
    print('\nTriangulating dome  (convex hull) …', end=' ', flush=True)
    dome_tris = triangulate_dome(verts, M, N_d)
    print(f'{len(dome_tris)} triangles')

    print('Triangulating disk  (Delaunay 2D)  …', end=' ', flush=True)
    disk_tris = triangulate_disk(verts, M, N_d, N_k)
    print(f'{len(disk_tris)} triangles')

    # --- quality ---
    d_mean, d_std, d_min, d_max = edge_stats(verts, dome_tris)
    k_mean, k_std, k_min, k_max = edge_stats(verts, disk_tris)
    print(f'\nEdge-length statistics')
    print(f'  Dome  mean={d_mean:.4f}  std={d_std:.4f}'
          f'  min={d_min:.4f}  max={d_max:.4f}')
    print(f'  Disk  mean={k_mean:.4f}  std={k_std:.4f}'
          f'  min={k_min:.4f}  max={k_max:.4f}')

    # --- write ---
    print(f'\nWriting {args.output} …', end=' ', flush=True)
    n_tri = write_binary_stl(args.output, verts, dome_tris, disk_tris)
    sz_kb = n_tri * 50 / 1024
    print(f'{n_tri} triangles  (~{sz_kb:.0f} KB)')
    print(f'\nDone → {args.output}')


if __name__ == '__main__':
    main()