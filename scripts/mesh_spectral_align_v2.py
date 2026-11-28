"""
mesh_spectral_align_v2.py

Compute dipolar-mode extrema on a reference mesh, extract two orientation
vectors (u,v) and two centroids (v1c,v2c), then align a target mesh to
that reference by translation + rotation.

Usage:
    python mesh_spectral_align_v2.py <reference_dir> <target_dir>
"""

import os
import sys
import subprocess
import itertools

import numpy as np
import pandas as pd
import networkx as nx
import trimesh


def build_connectivity_graph(n_vertices, faces):
    G = nx.Graph()
    G.add_nodes_from(range(n_vertices))
    for face in faces:
        for i, j in itertools.combinations(face, 2):
            G.add_edge(i, j)
            G.add_edge(j, i)
    return G


def ensure_spectrum_exists(dir_path):
    """
    Ensure <stem>_spectrum_dipolar.npz exists.

    1) Look in cwd for any *_spectrum_dipolar.npz.
    2) Look inside dir_path for *_spectrum_dipolar.npz.
    3) Otherwise, find a mesh file named <stem>.(stl|ply|obj) in cwd first,
       then in dir_path.  If no exact match, error.  Otherwise generate via
       spectralmesh_v11.py --dipolar-modes and then locate the .npz.
    """
    cwd = os.getcwd()

    # strip trailing slashes so basename() works
    clean = os.path.normpath(dir_path)
    stem  = os.path.basename(clean)
    exts  = (".stl", ".ply", ".obj")

    # 1) existing spectrum in cwd?
    for fn in os.listdir(cwd):
        if fn.endswith("_spectrum_dipolar.npz"):
            p = os.path.join(cwd, fn)
            print(f"Found existing spectrum in cwd: '{p}'")
            return p

    # 2) existing spectrum in mesh directory?
    if os.path.isdir(dir_path):
        for fn in os.listdir(dir_path):
            if fn.endswith("_spectrum_dipolar.npz"):
                p = os.path.join(dir_path, fn)
                print(f"Found existing spectrum in '{dir_path}': '{p}'")
                return p

    # 3) need to generate: look for mesh named exactly stem+ext
    mesh_folder = None
    mesh_name   = None

    # search cwd first
    for ext in exts:
        cand = stem + ext
        if os.path.isfile(os.path.join(cwd, cand)):
            mesh_folder = cwd
            mesh_name   = cand
            break

    # then search inside dir_path
    if mesh_name is None and os.path.isdir(dir_path):
        for ext in exts:
            cand = stem + ext
            if os.path.isfile(os.path.join(dir_path, cand)):
                mesh_folder = dir_path
                mesh_name   = cand
                break

    if mesh_name is None:
        raise FileNotFoundError(
            f"No mesh file named '{stem}' with extensions {exts} found "
            f"in cwd or in '{dir_path}'."
        )

    print(f"No spectrum found. Generating on '{mesh_name}' in '{mesh_folder}' …")
    subprocess.run(
        ["py", "spectralmesh_v11.py", mesh_name, "--no-visualize --dipolar-modes"],
        cwd=mesh_folder,
        check=True
    )

    # look for the generated .npz in all plausible places
    spec_fn = f"{stem}_spectrum_dipolar.npz"
    candidates = [
        os.path.join(mesh_folder, spec_fn),
        os.path.join(dir_path,    spec_fn),
        os.path.join(cwd,         spec_fn),
    ]
    for p in candidates:
        if os.path.exists(p):
            print(f"  → Found generated spectrum at '{p}'")
            return p

    raise FileNotFoundError(
        f"Failed to locate generated spectrum '{spec_fn}' in:\n" +
        "\n".join("  " + c for c in candidates)
    )


def load_mesh(dir_path):
    """
    Load the first .ply/.stl/.obj in dir_path via trimesh.
    """
    exts = (".ply", ".stl", ".obj")
    for f in os.listdir(dir_path):
        if os.path.splitext(f.lower())[1] in exts:
            return trimesh.load(os.path.join(dir_path, f), process=False)
    raise FileNotFoundError(f"No mesh (.ply/.stl/.obj) in '{dir_path}'")


def compute_extrema_vectors(mesh, dip_modes):
    """
    From dip_modes[:,0:2] on `mesh`, return:
      v1, v2, v1c, v2c, u, v
    """
    n = len(mesh.vertices)
    G = build_connectivity_graph(n, mesh.faces)

    def two_hop_mean(vals):
        out = np.zeros(n)
        for i in range(n):
            one = set(G[i])
            two = set(one)
            for nb in one:
                two.update(G[nb])
            patch = two | {i}
            out[i] = vals[list(patch)].mean()
        return out

    a1 = two_hop_mean(np.abs(dip_modes[:, 0]))
    a2 = two_hop_mean(np.abs(dip_modes[:, 1]))

    i1_max, i1_min = np.argmax(a1), np.argmin(a1)
    i2_max, i2_min = np.argmax(a2), np.argmin(a2)

    v1_max = mesh.vertices[i1_max]
    v1_min = mesh.vertices[i1_min]
    v2_max = mesh.vertices[i2_max]
    v2_min = mesh.vertices[i2_min]

    v1c = 0.5 * (v1_max + v1_min)
    v2c = 0.5 * (v2_max + v2_min)

    u = np.cross(v1_max, v2_max)
    u /= np.linalg.norm(u)

    v1n = v1_max / np.linalg.norm(v1_max)
    v2n = v2_max / np.linalg.norm(v2_max)
    v   = (v1n + v2n)
    v  /= np.linalg.norm(v)

    return v1_max, v2_max, v1c, v2c, u, v


def compute_and_save_align_vectors(dir_path):
    """
    Returns DataFrame indexed by ['v1','v2','v1c','v2c','u','v'].
    If CSV exists and is valid, load it. Otherwise compute & overwrite CSV.
    """
    labels = ["v1", "v2", "v1c", "v2c", "u", "v"]

    # normalize before basename
    clean = os.path.normpath(dir_path)
    stem  = os.path.basename(clean)
    csv_p = os.path.join(dir_path, f"{stem}_align_vectors.csv")

    if os.path.exists(csv_p):
        df = pd.read_csv(csv_p, index_col=0)
        if set(labels).issubset(df.index):
            print(f"Loaded existing alignment vectors from '{csv_p}'")
            return df
        print(f"CSV '{csv_p}' missing labels, recomputing…")

    spec = ensure_spectrum_exists(dir_path)
    data = np.load(spec)
    for key in ("dipolar_modes", "d_mods", "modes", "eigenvectors", "evecs"):
        if key in data.files:
            M = data[key][:, :2]
            break
    else:
        raise KeyError(f"No dipolar-mode array in '{spec}' (keys={data.files})")

    mesh = load_mesh(dir_path)
    v1, v2, v1c, v2c, u, v = compute_extrema_vectors(mesh, M)

    df = pd.DataFrame(
        [v1, v2, v1c, v2c, u, v],
        index=labels,
        columns=["x", "y", "z"]
    )
    df.to_csv(csv_p, index_label="label")
    print(f"Saved new alignment vectors to '{csv_p}'")
    return df


def compute_displacement(v1c_ref, v1c_tgt):
    return v1c_ref - v1c_tgt


def apply_displacement(verts, D):
    return verts + D


def compute_rotation_matrix(u1, v1, u2, v2):
    w1 = np.cross(u1, v1); w1 /= np.linalg.norm(w1)
    w2 = np.cross(u2, v2); w2 /= np.linalg.norm(w2)
    B1 = np.stack([u1, v1, w1], axis=1)
    B2 = np.stack([u2, v2, w2], axis=1)
    return B1 @ np.linalg.inv(B2)


def apply_rotation(verts, R):
    return verts.dot(R.T)


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    ref_dir, tgt_dir = sys.argv[1], sys.argv[2]

    df_r = compute_and_save_align_vectors(ref_dir)
    df_t = compute_and_save_align_vectors(tgt_dir)

    v1c_r, u_r, v_r = df_r.loc["v1c"].values, df_r.loc["u"].values, df_r.loc["v"].values
    v1c_t, u_t, v_t = df_t.loc["v1c"].values, df_t.loc["u"].values, df_t.loc["v"].values

    mesh_t = load_mesh(tgt_dir)
    verts  = mesh_t.vertices.copy()

    # 1) translate
    D     = compute_displacement(v1c_r, v1c_t)
    verts = apply_displacement(verts, D)

    # 2) rotate
    R     = compute_rotation_matrix(u1=u_r, v1=v_r, u2=u_t, v2=v_t)
    verts = apply_rotation(verts, R)

    # 3) export aligned mesh
    stem_r = os.path.basename(os.path.normpath(ref_dir))
    stem_t = os.path.basename(os.path.normpath(tgt_dir))
    out_p  = os.path.join(tgt_dir, f"{stem_t}_aligned_{stem_r}.ply")

    aligned = trimesh.Trimesh(vertices=verts,
                              faces=mesh_t.faces,
                              process=False)
    aligned.export(out_p)
    print(f"Saved aligned mesh to '{out_p}'")


if __name__ == "__main__":
    main()
