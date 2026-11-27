"""
Laplace–Beltrami spectrum of a triangle mesh.

The eigenmodes φ and eigenvalues λ solve the generalised problem

    L φ = λ M φ,

where L is the stiffness matrix and M the mass matrix of the mesh, both built
by robust_laplacian.mesh_laplacian. λ has units of 1/length². The first
eigenpair is the trivial one: λ = 0, φ constant.

The problem does not fix the sign of φ, and what ARPACK returns depends, in
that sign and in the last digits, on the vector its iteration starts from.
Both are settled here, so that a repeated run returns the same numbers to the
last digit:

    sign            each mode is returned non-negative at the vertex of
                    largest x;
    start vector    scipy draws a new random one at every call; here it is
                    always the same vector (seed ARPACK_SEED).
"""

from typing import Optional, Tuple

import numpy as np
import scipy.sparse.linalg as sla
from scipy.sparse import spmatrix

import robust_laplacian

# Seed of the start vector handed to ARPACK.
ARPACK_SEED = 0


def compute_spectrum_LB(verts: np.ndarray, faces: np.ndarray, n_modes: int,
    sigma: float = 1e-8,
    discard_trivial: bool = True,
    which: str = 'LM',
    tol: Optional[float] = None,
    maxiter: Optional[int] = None,
    L: Optional[spmatrix] = None,
    M_mat: Optional[spmatrix] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Lowest eigenpairs of the Laplace–Beltrami operator on a triangular mesh,
    from ARPACK in shift-invert mode about `sigma` (scipy's eigsh).

    Parameters
    ----------
    verts, faces : (n, 3) float array and (m, 3) int array.
    n_modes : number of eigenpairs requested from ARPACK, the trivial one
        included. With discard_trivial=True, n_modes - 1 pairs are returned.
    sigma : the shift. The eigenvalues closest to it are the ones found.
    discard_trivial : drop the first eigenpair (λ ≈ 0, constant mode).
    which, tol, maxiter : passed to eigsh (tol and maxiter only when given).
    L, M_mat : precomputed stiffness and mass matrices. If either is missing,
        both are computed with robust_laplacian.mesh_laplacian.

    Returns
    -------
    evals : eigenvalues in ascending order.
    evecs : (n, k) array, one mode per column, in the same order. Each mode
        is non-negative at the vertex of largest x.
    """
    if L is None or M_mat is None:
        L, M_mat = robust_laplacian.mesh_laplacian(verts, faces)

    # build ARPACK kwargs
    arpack_kwargs = {}
    if tol is not None:
        arpack_kwargs['tol'] = tol
    if maxiter is not None:
        arpack_kwargs['maxiter'] = maxiter

    # the same start vector at every call (see the top of this file)
    start_vector = np.random.default_rng(ARPACK_SEED).standard_normal(L.shape[0])

    # call eigsh without any None
    evals, evecs = sla.eigsh(
        A=L,
        k=n_modes,
        M=M_mat,
        sigma=sigma,
        which=which,
        v0=start_vector,
        **arpack_kwargs
    )

    idx = np.argsort(evals)
    if discard_trivial:
        evals = evals[idx][1:]
        evecs = evecs[:, idx][:, 1:]
    else:
        evals = evals[idx]
        evecs = evecs[:, idx]

    i_max = np.argmax(verts[:, 0])    # --- Align sign at the vertex with highest x
    for j in range(evecs.shape[1]):
        if evecs[i_max, j] < 0:
            evecs[:, j] *= -1

    return evals, evecs
