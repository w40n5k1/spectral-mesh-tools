"""
mesh_spectral_align_WKS.py
by Bruno Mota
metaBIO lab



Usage:
    python mesh_spectral_align_v2.py <reference>.stl <target>.stl

Produces:
 - <target>_aligned_reference.stl
 - R_target_reference.csv  (3x3 rotation matrix mapping target -> reference)
 
 
Requires: numpy, scipy, trimesh, networkx, itertools
"""

import csv
import itertools
import os
import sys
from typing import Optional, Tuple

import networkx as nx
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.sparse import spmatrix
from scipy.spatial import cKDTree
import trimesh

from pathlib import Path

import robust_laplacian


# --------- Pre-existing helper functions ---------

def build_connectivity_graph(n_vertices, faces):
    G = nx.Graph()
    G.add_nodes_from(range(n_vertices))
    for face in faces:
        for i, j in itertools.combinations(face, 2):
            G.add_edge(i, j)
            G.add_edge(j, i)
    return 
    
def load_largest_component(filename):
    mesh = trimesh.load(filename)
    if not mesh.is_watertight:
        components = mesh.split(only_watertight=False)
        largest_comp = max(components, key=lambda m: m.vertices.shape[0])
        print(f"Loaded '{filename}' with {len(components)} components; using largest with {largest_comp.vertices.shape[0]} vertices.")
        return largest_comp
    else:
        print(f"Loaded '{filename}' as a single watertight mesh with {mesh.vertices.shape[0]} vertices.")
        return mesh 

def compute_spectrum_LB(
    verts: np.ndarray,
    faces: np.ndarray,
    n_modes: int,
    sigma: float = 1e-8,
    discard_trivial: bool = True,
    which: str = 'LM',
    tol: Optional[float] = None,
    maxiter: Optional[int] = None,
    L: Optional[spmatrix] = None,
    M_mat: Optional[spmatrix] = None,
    use_full_mass: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute eigenpairs of the Laplace–Beltrami operator on a triangular mesh.

    Parameters
    ----------
    discard_trivial : bool
        Whether to drop the first trivial eigenpair (constant function, eigenvalue ~ 0).
    use_full_mass : bool
        If True, build the full FEM mass matrix with off-diagonals.
        If False, use lumped diagonal mass matrix.
    """

    # Build L and M if not provided
    if L is None or M_mat is None:
        # Cotangent Laplacian
        L, M_mat = robust_laplacian.mesh_laplacian(verts, faces)

        if use_full_mass:
            # Vectorized FEM mass matrix
            tri_verts = verts[faces]  # (n_faces, 3, 3)
            v01 = tri_verts[:, 1] - tri_verts[:, 0]
            v02 = tri_verts[:, 2] - tri_verts[:, 0]
            tri_area = 0.5 * np.linalg.norm(np.cross(v01, v02), axis=1)

            M_loc = (tri_area / 12.0)[:, None] * np.array(
                [[2, 1, 1],
                 [1, 2, 1],
                 [1, 1, 2]]
            )

            rows = np.repeat(faces, 3, axis=1).ravel()
            cols = np.tile(faces, (1, 3)).ravel()
            data = np.repeat(M_loc, 3, axis=1).ravel()

            M_mat = sp.coo_matrix((data, (rows, cols)), shape=(verts.shape[0], verts.shape[0]))
            M_mat = (M_mat + M_mat.T) * 0.5  # ensure symmetry


    # ARPACK kwargs
    arpack_kwargs = {}
    if tol is not None:
        arpack_kwargs['tol'] = tol
    if maxiter is not None:
        arpack_kwargs['maxiter'] = maxiter

    # Solve generalized eigenproblem
    evals, evecs = sla.eigsh(
        A=L,
        k=n_modes,
        M=M_mat,
        sigma=sigma,
        which=which,
        **arpack_kwargs
    )

    # Sort and optionally discard trivial mode
    idx = np.argsort(evals)
    if discard_trivial:
        evals = evals[idx][1:]
        evecs = evecs[:, idx][:, 1:]
    else:
        evals = evals[idx]
        evecs = evecs[:, idx]

    # Align signs
    i_max = np.argmax(verts[:, 0])
    for j in range(evecs.shape[1]):
        if evecs[i_max, j] < 0:
            evecs[:, j] *= -1

    return evals, evecs


# --------- WKS descriptor ---------
# https://imagine.enpc.fr/~aubrym/projects/wks/texts/2011-wave-kernel-signature.pdf

def compute_WKS(evals, evecs, nWKS=10, sigma_factor=1.0):
    evals = np.maximum(evals, 1e-8)  # clamp to avoid log(0)
    log_eval = np.log(evals)

    e_min, e_max = log_eval[0], log_eval[-1]
    energies = np.linspace(e_min, e_max, nWKS)

    W = np.exp(-((energies[:, None] - log_eval[None, :]) ** 2) / (2.0 * sigma_factor ** 2))
    W /= W.sum(axis=1, keepdims=True)

    descriptors = W @ evecs.T  # (nWKS, n_vertices)
    return descriptors.T       # (n_vertices, nWKS)
    
    
# --------- HKS descriptor ---------
def compute_HKS(evals, evecs, nTimes=10, t_min_factor=0.7, t_max_factor=0.02):
    """
    Compute Heat Kernel Signature (HKS) descriptors.
    https://www.lix.polytechnique.fr/~maks/papers/hks.pdf

    Parameters:
        evals: array of eigenvalues (n_modes,)
        evecs: array of eigenvectors (n_vertices, n_modes)
        nTimes: number of time scales (similar to nWKS)
        t_min_factor, t_max_factor: control range of times relative to inverse eigenvalues

    Returns:
        descriptors: (n_vertices, nTimes) HKS matrix
    """
    evals = np.maximum(evals, 1e-8)  # avoid zero eigenvalues
    n_modes = len(evals)

    # Time scales logarithmically spaced between:
    # t_max ~ 1 / lambda_2, t_min ~ 1 / lambda_n_modes, scaled by factors
    t_min = t_min_factor / evals[-1]
    t_max = t_max_factor / evals[0]
    times = np.logspace(np.log10(t_min), np.log10(t_max), nTimes)

    descriptors = np.zeros((evecs.shape[0], nTimes))

    for i, t in enumerate(times):
        # Compute exp(-lambda * t)
        e = np.exp(-evals * t)  # (n_modes,)
        # Compute HKS: sum_k e^{-lambda_k t} * phi_k(v)^2
        descriptors[:, i] = np.sum((evecs ** 2) * e[None, :], axis=1)

    # Normalize descriptors per time scale
    descriptors /= np.max(descriptors, axis=0, keepdims=True) + 1e-12

    return descriptors


# --------- Solve functional map ---------

def solve_functional_map(coeffsA, coeffsB, reg=1e-5):
    ATA = coeffsA.T @ coeffsA
    ATB = coeffsA.T @ coeffsB
    ATA_reg = ATA + reg * np.eye(ATA.shape[0])

    # Use least squares for stability
    C, _, _, _ = np.linalg.lstsq(ATA_reg, ATB, rcond=None)
    return C

# --------- Recover pointwise map efficiently ---------

def recover_pointwise_map_from_C(PhiA, PhiB, C, M_ref=None):
    n_ref = PhiA.shape[0]
    n_target = PhiB.shape[0]

    PhiB_norm_sq = np.sum(PhiB**2, axis=1)
    p2p = np.empty(n_ref, dtype=int)

    for i in range(n_ref):
        mapped = C @ PhiA[i, :]
        dots = PhiB @ mapped
        dist_sq = PhiB_norm_sq - 2 * dots + np.dot(mapped, mapped)
        p2p[i] = np.argmin(dist_sq)

    return p2p

# --------- Kabsch rotation ---------

def kabsch_rotation(P, Q):
    """
    Compute optimal rotation R that minimizes ||R P - Q||_F
    P, Q are (n_points x 3) numpy arrays, centered.
    Returns rotation matrix R (3x3).
    """
    H = P.T @ Q
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return R
    
    
# --------- ICP refine ---------

def icp_refine(src_points, dst_points, max_iters=20, tol=1e-6):
    """
    Iterative Closest Point (rigid) refinement using Kabsch for rotation.

    Parameters
    ----------
    src_points : (N, 3) ndarray
        Source point cloud to align.
    dst_points : (M, 3) ndarray
        Target point cloud.
    max_iters : int
        Maximum ICP iterations.
    tol : float
        Convergence threshold on mean nearest-neighbor distance change.

    Returns
    -------
    R_total : (3, 3) ndarray
        Accumulated rotation bringing src_points toward dst_points.
    t_total : (3,) ndarray
        Accumulated translation.
    """
    src = src_points.copy()
    prev_error = np.inf
    R_total = np.eye(3)
    t_total = np.zeros(3)

    for _ in range(max_iters):
        # Nearest neighbors in the target for current source positions
        tree = cKDTree(dst_points)
        dists, indices = tree.query(src)
        dst_corr = dst_points[indices]

        # Compute centroids
        centroid_src = np.mean(src, axis=0)
        centroid_dst = np.mean(dst_corr, axis=0)

        # Center both sets
        src_centered = src - centroid_src
        dst_centered = dst_corr - centroid_dst

        # Use Kabsch to get optimal rotation between centered sets
        R = kabsch_rotation(src_centered, dst_centered)

        # Translation aligns rotated source centroid to destination centroid
        t = centroid_dst - R @ centroid_src

        # Apply the rigid transform to the source points
        src = (R @ src.T).T + t

        # Convergence check on mean NN distance
        mean_error = np.mean(dists)
        if abs(prev_error - mean_error) < tol:
            break
        prev_error = mean_error

        # Accumulate total transform (compose new with previous)
        R_total = R @ R_total
        t_total = R @ t_total + t

    return R_total, t_total


# Center and normalize meshes
def center_and_normalize(verts):
    centroid = verts.mean(axis=0)
    verts_centered = verts - centroid
    rms = np.sqrt(np.mean(np.sum(verts_centered**2, axis=1)))
    verts_normalized = verts_centered / rms
    return verts_normalized, centroid, rms

# --------- Main ---------


def main():
    if len(sys.argv) != 3:
        print("Usage: python mesh_spectral_align_v2.py <reference>.stl <target>.stl")
        sys.exit(1)

    ref_path = sys.argv[1]
    target_path = sys.argv[2]

    print("Loading meshes...")
    ref_mesh = load_largest_component(ref_path)
    target_mesh = load_largest_component(target_path)

    ref_verts = ref_mesh.vertices.copy()
    target_verts = target_mesh.vertices.copy()

    ref_verts_norm, ref_centroid, ref_rms = center_and_normalize(ref_verts)
    target_verts_norm, target_centroid, target_rms = center_and_normalize(target_verts)

    print(f"Reference centroid {ref_centroid}, RMS {ref_rms:.6f}")
    print(f"Target    centroid {target_centroid}, RMS {target_rms:.6f}")

    # Build Laplacian + mass matrices
    print("Building Laplacian + mass matrices for reference...")
    L_ref, M_ref = robust_laplacian.mesh_laplacian(np.asarray(ref_verts_norm), np.asarray(ref_mesh.faces))
    print("Building Laplacian + mass matrices for target...")
    L_target, M_target = robust_laplacian.mesh_laplacian(np.asarray(target_verts_norm), np.asarray(target_mesh.faces))

    n_modes = 8
    n_descriptors = 50
    sigma = 2.0     # WKS only

    print(f"Computing first {n_modes-1} nontrivial eigenmodes (requesting {n_modes}) ...")
    evals_ref, evecs_ref = compute_spectrum_LB(ref_verts_norm, ref_mesh.faces, n_modes, L=L_ref, M_mat=M_ref)
    evals_target, evecs_target = compute_spectrum_LB(target_verts_norm, target_mesh.faces, n_modes, L=L_target, M_mat=M_target)
    print("Eigenpairs computed.")

    print("Building HKS descriptors...")
    D_ref = compute_HKS(evals_ref, evecs_ref, nTimes=n_descriptors)
    D_target = compute_HKS(evals_target, evecs_target, nTimes=n_descriptors)

    # Project descriptors into spectral basis coefficients
    coeffs_ref = evecs_ref.T @ (M_ref @ D_ref)      # (n_modes, n_descriptors)
    coeffs_target = evecs_target.T @ (M_target @ D_target)  # (n_modes, n_descriptors)

    print("Solving for functional map C...")
    C = solve_functional_map(coeffs_ref.T, coeffs_target.T, reg=1e-3)

    print("Recovering pointwise correspondences by delta-mapping (argmin)...")
    p2p = recover_pointwise_map_from_C(evecs_ref, evecs_target, C, M_ref)

    matched_target_pts = target_verts_norm[p2p, :]
    ref_pts = ref_verts_norm

    print("Computing initial Kabsch rotation (target -> reference)...")
    R_init = kabsch_rotation(matched_target_pts, ref_pts)
    print("Initial rotation matrix:\n", R_init)
    print(f"θ = {np.degrees(np.arccos((np.trace(R_init) - 1) / 2)):.6f} degrees")

    # Apply initial rotation
    target_verts_norm_rotated = (R_init @ target_verts_norm.T).T

    # ICP refinement
    print("Refining alignment with ICP...")
    R_icp, t_icp = icp_refine(target_verts_norm_rotated, ref_verts_norm, max_iters=150, tol=1e-8)
    R_final = R_icp @ R_init
    print("ICP refinement done.")
    print("Rotation matrix correction:\n", R_icp)
    print(f"θ = {np.degrees(np.arccos((np.trace(R_icp) - 1) / 2)):.6f} degrees")
    print(f"Length = {np.linalg.norm(t_icp):.6f}")

    # Save rotation matrix CSV
    ref_name = Path(ref_path).stem
    target_name = Path(target_path).stem
    rot_filename = f"R_{target_name}_to_{ref_name}.csv"
    np.savetxt(rot_filename, R_final, delimiter=",")
    print(f"Wrote rotation matrix to {rot_filename}")

    # Apply refined rotation and translation to normalized target verts
    target_verts_norm_aligned = (R_icp @ target_verts_norm_rotated.T).T

    # Rescale to original scale and translate
    target_verts_aligned = (target_verts_norm_aligned + t_icp) * target_rms + ref_centroid

    # Write aligned mesh to file
    output_name = target_path.replace(".stl", f"_aligned_{ref_name}.stl")
    aligned_mesh = trimesh.Trimesh(vertices=target_verts_aligned, faces=target_mesh.faces, process=False)
    aligned_mesh.export(output_name)
    print(f"Wrote aligned target mesh to {output_name}")


if __name__ == "__main__":
    main()
