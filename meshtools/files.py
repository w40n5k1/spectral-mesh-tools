"""
File management for the mesh tools: result folders, mesh loading and cleaning,
the spectrum cache, result tables, and the list of meshes for a batch run.

Every mesh gets a result folder named after it. The input mesh is copied there,
and everything computed from it is written beside the copy. The copy is
replaced when the input no longer has the same content, and the cache is tied
to that content (mesh_version), so a replaced input is never analysed as the
old one.
"""

import csv
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz, save_npz
import trimesh

import robust_laplacian

from .spectrum import compute_spectrum_LB

# Extensions picked up in batch mode. trimesh.load_mesh reads all of these.
MESH_EXTENSIONS = (".stl", ".ply", ".obj")


# -------------------- Result folder and input mesh --------------------

def prepare_output_folder(mesh_path: Path, root: Path) -> Path:
    """
    Create, if needed, and return the result folder of a mesh:
    <root>/<mesh file name without extension>.
    """
    out_dir = Path(root) / mesh_path.stem
    out_dir.mkdir(exist_ok=True)
    return out_dir


def mesh_version(mesh_file: Path) -> str:
    """
    Version stamp of a mesh file: the SHA-256 of its content. The cache of
    load_mesh_and_spectrum_with_version is tied to it.
    """
    return hashlib.sha256(Path(mesh_file).read_bytes()).hexdigest()


def copy_mesh_to_folder(mesh_path: Path, out_dir: Path) -> Path:
    """
    Copy the input mesh into its result folder and return the path of the
    copy. Everything downstream reads the copy.

    A file of that name already in the folder is kept if it has the same
    content as the input, and replaced if it has not: the input was changed
    since the run that left the copy there.
    """
    dest_mesh = out_dir / mesh_path.name
    if not dest_mesh.exists():
        shutil.copy2(mesh_path, dest_mesh)
    elif mesh_version(dest_mesh) != mesh_version(mesh_path):
        shutil.copy2(mesh_path, dest_mesh)
        print(f"{mesh_path.name} is not the mesh of the previous run: copy replaced.")
    return dest_mesh


def list_mesh_files(folder) -> list:
    """
    The meshes of a batch run: every file in `folder` with one of
    MESH_EXTENSIONS, in alphabetical order.
    """
    mesh_dir = Path(folder)
    if not mesh_dir.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    return sorted(f for f in mesh_dir.iterdir()
                  if f.suffix.lower() in MESH_EXTENSIONS)


# -------------------- Mesh loading --------------------

def load_largest_component(mesh_file) -> "trimesh.Trimesh":
    """
    Read a mesh file and return the surface the tools work on. Every step is
    explicit; trimesh's own processing on loading is switched off.

    1. The triangles are read as the file stores them.
    2. Vertices at the same position are merged, so that triangles meeting at
       a point share a vertex. Position alone decides (to 8 decimals, trimesh's
       tol.merge): normals or texture coordinates stored with the vertices
       cannot split the surface.
    3. If several connected components remain, the one with most vertices is
       kept.
    4. Vertices that belong to no triangle are dropped.
    """
    mesh = trimesh.load_mesh(mesh_file, process=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    submeshes = mesh.split(only_watertight=False)
    if len(submeshes) > 1:
        mesh = max(submeshes, key=lambda m: len(m.vertices))
        print(f"Kept largest component ({len(mesh.faces)} faces), "
              f"dropped {len(submeshes)-1} parts")
    mesh.remove_unreferenced_vertices()
    return mesh


def save_mesh_ply(mesh, path) -> None:
    """
    Write a triangle mesh as a binary PLY with double-precision coordinates:
    reading the file back returns the same vertices, to the last bit.
    (The PLY writer of trimesh stores single precision.)
    """
    vertices = np.ascontiguousarray(mesh.vertices, dtype="<f8")
    faces = np.empty(len(mesh.faces), dtype=[("count", "u1"), ("index", "<i4", (3,))])
    faces["count"] = 3
    faces["index"] = mesh.faces
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property double x\n"
        "property double y\n"
        "property double z\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(vertices.tobytes())
        f.write(faces.tobytes())


# -------------------- Spectrum Cache Logic --------------------

# Number of the cache layout. It is part of the stamp kept in mesh.version, so
# raising it makes every cache written under an earlier layout be rebuilt.
#   2: the cleaned mesh is stored in double precision.
CACHE_LAYOUT = 2


def load_mesh_and_spectrum_with_version(
    raw_path,
    cache_dir,
    version_file,
    current_version,
    mode_count
):
    """
    Load the cleaned mesh, its Laplacian matrices and its spectrum from
    `cache_dir`, computing and caching whatever is missing.

    Cache files, all in cache_dir:
        <stem>_clean.ply      cleaned mesh (load_largest_component), in double
                              precision: a later run reads back exactly the
                              mesh L and M were computed from
        mesh.version          stamp of the cache: the version string of the
                              input it was built from, and CACHE_LAYOUT
        L.npz, M.npz          robust-Laplacian stiffness and mass matrices
        <stem>_spectrum.npz   'evals' and 'modes', trivial mode already dropped.
                              Also the output file read by other tools.

    Invalidation: when the stamp differs from the stored one, or the cleaned
    mesh is missing, the mesh is rebuilt and L, M and the spectrum are
    deleted, so everything downstream is recomputed from the new mesh.  When
    the spectrum file holds fewer than `mode_count` modes it is recomputed in
    full and replaced (ARPACK has to be rerun anyway, so there is nothing to
    reuse); when it holds more, the first `mode_count` are returned and the
    file is left as it is.
    """
    raw_path     = Path(raw_path)
    cache_dir    = Path(cache_dir)
    version_file = Path(version_file)
    cache_dir.mkdir(parents=True, exist_ok=True)

    mesh_cache     = cache_dir / f"{raw_path.stem}_clean.ply"
    L_cache        = cache_dir / "L.npz"
    M_cache        = cache_dir / "M.npz"
    spectrum_cache = cache_dir / f"{raw_path.stem}_spectrum.npz"

    # 1. Mesh caching + version check
    stamp       = f"{current_version} layout {CACHE_LAYOUT}"
    saved_stamp = version_file.read_text().strip() if version_file.exists() else ""

    if not mesh_cache.exists() or saved_stamp != stamp:
        mesh = load_largest_component(raw_path)
        save_mesh_ply(mesh, mesh_cache)
        version_file.write_text(stamp)
        print(f"Exported cleaned mesh to {mesh_cache}")
        # Everything derived from the previous mesh is now stale
        for stale in (L_cache, M_cache, spectrum_cache):
            stale.unlink(missing_ok=True)
    else:
        mesh = trimesh.load_mesh(mesh_cache, process=False)
        print(f"Loaded cleaned mesh from {mesh_cache}")

    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    n_verts = len(verts)

    # 2. L and M caching
    if L_cache.exists() and M_cache.exists():
        L = load_npz(str(L_cache))
        M = load_npz(str(M_cache))
        print(f"Loaded L and M matrices from {cache_dir}")
    else:
        L, M = robust_laplacian.mesh_laplacian(verts, faces)
        save_npz(str(L_cache), L)
        save_npz(str(M_cache), M)
        print(f"Saved new L and M matrices to {cache_dir}")

    # 3. Spectrum caching
    if spectrum_cache.exists():
        data  = np.load(str(spectrum_cache))
        evals = data['evals']
        evecs = data['modes']
        if len(evals) >= mode_count:
            print(f"Loaded {mode_count} eigenmodes from cache ({len(evals)} available).")
            return mesh, L, M, evals[:mode_count], evecs[:, :mode_count]
        print(f"Cache has {len(evals)} modes, {mode_count} requested; recomputing.")

    # +1 for the trivial mode, which compute_spectrum_LB drops; ARPACK needs k < N
    k = min(mode_count + 1, n_verts - 1)
    if k < mode_count + 1:
        print(f"Adjusted k to {k} (n_verts={n_verts}) to avoid k>=N")

    print(f"Computing {k - 1} eigenmodes (k={k})…")
    start = time.time()
    evals, evecs = compute_spectrum_LB(verts, faces, k, L=L, M_mat=M)
    print(f"Computed {len(evals)} modes in {time.time() - start:.2f} s")

    save_cached_spectrum(spectrum_cache, evals, evecs)
    return mesh, L, M, evals, evecs


def save_cached_spectrum(path: Path, eigenvalues: np.ndarray, eigenvectors: np.ndarray) -> None:
    """
    Save computed non-trivial eigenpairs into a compressed .npz.

    Parameters
    ----------
    path : Path
        Filepath to write (.npz will be appended if missing).
    eigenvalues : (k,) ndarray
    eigenvectors : (n, k) ndarray
    """
    # ensure suffix
    if path.suffix.lower() != ".npz":
        path = path.with_suffix(path.suffix + ".npz")
    np.savez_compressed(path, evals=eigenvalues, modes=eigenvectors)


# -------------------- Result tables --------------------

def save_dipolar_modes_csv(csv_path: Path, eigenvalues, modes):
    """
    Write dipolar modes as a table: the first row holds the eigenvalues, each
    following row one vertex, with the value of every mode at that vertex.
    """
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index"] + [f"{lam:.6g}" for lam in eigenvalues])
        for idx, row in enumerate(modes):
            writer.writerow([idx] + row.tolist())


GYRIFICATION_COLUMNS = [
    "direction",
    "lambda_surface", "lambda_hull",
    "wavelength_surface", "wavelength_hull",
    "g_dir", "axis_alignment",
    "axis_surface_x", "axis_surface_y", "axis_surface_z",
    "axis_hull_x", "axis_hull_y", "axis_hull_z",
    "area_surface", "area_hull",
    "g_global", "g_dir_product", "g_global_pow_1p5",
]


def save_gyrification_csv(csv_path: Path, table: dict):
    """
    Write the table of gyrification.directional_gyrification: one row per
    dipolar direction. The last five columns are whole-mesh summaries and
    repeat on every row. Missing entries are left blank.
    """
    def fmt(x):
        return "" if x is None else f"{x:.10g}"

    g_global = table["g_global"]
    g_prod   = table["g_dir_product"]
    g_pow    = table["g_global_pow_1p5"]

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(GYRIFICATION_COLUMNS)
        for i, d in enumerate(table["directions"]):
            ax_s, ax_h = d["axis_surface"], d["axis_hull"]
            writer.writerow([
                i + 1,
                fmt(d["lambda_surface"]), fmt(d["lambda_hull"]),
                fmt(d["wavelength_surface"]), fmt(d["wavelength_hull"]),
                fmt(d["g_dir"]), fmt(d["axis_alignment"]),
                fmt(ax_s[0]), fmt(ax_s[1]), fmt(ax_s[2]),
                fmt(ax_h[0]), fmt(ax_h[1]), fmt(ax_h[2]),
                fmt(table["area_surface"]), fmt(table["area_hull"]),
                fmt(g_global), fmt(g_prod), fmt(g_pow),
            ])
    print(f"Wrote {csv_path.name}: g_global = {g_global:.4f}, "
          f"g_global^1.5 = {g_pow:.4f}, "
          f"g_dir product = {'n/a' if g_prod is None else f'{g_prod:.4f}'}")
