# Mean curvature integrator
# Bruno Mota – metaBIO lab v2

"""Integrated mean curvature of a closed triangulated surface. 
Usage
-----
    python H_integrator.py <mesh.stl> [<mesh2.stl> ...] [options]
    python H_integrator.py --pair <pial.stl> <exposed.stl>
    python H_integrator.py --selftest
 
For each surface, reports the total area A, the area-weighted integral of the
mean curvature, and the shape factor
 
    eta = int H dA / sqrt(A),
 
which is dimensionless and scale invariant. Results are printed and written to
<stem>_integrated_H.csv with columns: file, A, int_H, eta.
 
Which area normalises eta
-------------------------
The shape factor of the linear Helfrich term is defined against the *exposed*
area,
 
    int H dA = eta sqrt(A_e),
 
with the integral taken over the folded surface. Run on a single mesh this
script divides by the area of that same mesh, so the eta it reports is the
intended one only when the mesh given is the exposed surface. Run on a pial
surface it reports int H dA / sqrt(A_pial), a different quantity.
 
Use --pair pial exposed to get it right. That mode takes the numerator from
the pial surface and the denominator from the exposed one, and additionally
reports how nearly the two integrals agree, which is a direct measurement of
the envelope invariance of int H dA: folds contribute nothing to it, so the
two should match to within discretisation and the departures listed below.
 
Method
------
The mean curvature vector satisfies
 
    Delta_g x = -2 H n
 
with Delta_g the Laplace-Beltrami operator acting componentwise on the
embedding x, n the outward unit normal, and H = (k1 + k2)/2. In the discrete
weak form, with L the positive semi-definite stiffness matrix and M the mass
matrix of a standard FEM discretisation, L x carries the integration already:
 
    (L x)_i = int_{dual cell of i} 2 H n dA.
 
Contracting with the vertex normal and summing over vertices,
 
    int H dA = (1/2) sum_i (L x)_i . n_i.
 
No per-vertex curvature is formed and no convexity is assumed: regions of
negative H enter with their sign. Convergence is second order in edge length,
verified against the sphere (int H dA = 4 pi R) and against a torus carrying a
negative-H band (int H dA = 2 pi^2 R, independent of tube radius).
 
Two independent cross-checks are reported by default.
 
    Gauss-Bonnet   sum of angle defects = 4 pi (1 - genus). Confirms that the
                   mesh is closed, consistently oriented, and of the expected
                   topology. This tests the mesh, not the curvature estimate,
                   since the two integrals are unrelated: int K dA is a pure
                   number, int H dA has the dimension of a length.
 
    Steiner        A(t) = A + 2 t int H dA + t^2 int K dA for the offset
                   surface. A central difference in t recovers int H dA
                   without using the Laplacian at all.
 
Note on sharp features
----------------------
eta integrates a curvature and is therefore dominated by wherever curvature
concentrates. On a smooth pial surface it is well behaved. On an exposed or
hull surface it is not: creases where the surface bridges between gyral crowns
carry finite turning over vanishing area, and their contribution is real but
resolution dependent. The reported concentration diagnostic gives the fraction
of |int H dA| supplied by the most extreme one percent of vertices; a large
value means eta is being set by edges and must be quoted with the mesh.
"""
 
from __future__ import annotations
 
import argparse
import csv
import sys
from pathlib import Path
 
import numpy as np
 
try:
    import trimesh
except ImportError:  # pragma: no cover
    sys.exit("requires trimesh:  pip install trimesh")
 
try:
    import robust_laplacian
except ImportError:  # pragma: no cover
    sys.exit("requires robust_laplacian:  pip install robust_laplacian")
 
 
# --------------------------------------------------------------------------
# mesh handling
# --------------------------------------------------------------------------
def load_surface(path: str | Path) -> trimesh.Trimesh:
    """Load a triangulated surface, merge duplicate vertices, orient outward.
 
    Vertex merging is not optional for face-soup formats such as STL, which
    store each triangle independently and carry no connectivity; a Laplacian
    built on unmerged vertices is meaningless. Orientation is fixed by the sign
    of the enclosed volume, so that normals point outward and H is positive on
    a convex region.
    """
    mesh = trimesh.load(str(path), process=True, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{path}: not a single triangulated surface")
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices()
    if mesh.volume < 0:
        mesh.invert()
    return mesh
 
 
def surface_report(mesh: trimesh.Trimesh) -> dict:
    """Topological and quality facts needed to interpret the result."""
    ang = mesh.face_angles
    defect = 2 * np.pi - np.bincount(
        mesh.faces.ravel(), weights=ang.ravel(), minlength=len(mesh.vertices)
    )
    int_K = defect.sum()
    genus = 1.0 - int_K / (4 * np.pi)
    edges = mesh.vertices[mesh.edges_unique[:, 0]] - mesh.vertices[mesh.edges_unique[:, 1]]
    return {
        "n_vertices": len(mesh.vertices),
        "n_faces": len(mesh.faces),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "int_K": float(int_K),
        "genus": float(genus),
        "mean_edge": float(np.linalg.norm(edges, axis=1).mean()),
    }
 
 
# --------------------------------------------------------------------------
# the measurement
# --------------------------------------------------------------------------
def integrate_H(mesh: trimesh.Trimesh) -> dict:
    """Return A, int_H, eta and a concentration diagnostic.
 
    int_H is computed as (1/2) sum_i (L x)_i . n_i with L the robust (intrinsic
    Delaunay, mollified) stiffness matrix. Contributions are per vertex, so the
    same array yields the concentration of the integral over vertices.
    """
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int32)
    L, _M = robust_laplacian.mesh_laplacian(V, F)
 
    n = np.asarray(mesh.vertex_normals, dtype=np.float64)
    contrib = 0.5 * np.einsum("ij,ij->i", L @ V, n)   # int 2H n dA . n / 2
 
    int_H = float(contrib.sum())
    A = float(mesh.area)
 
    mag = np.abs(contrib)
    k = max(1, int(round(0.01 * len(mag))))
    top = np.sort(mag)[-k:].sum()
    concentration = float(top / mag.sum()) if mag.sum() > 0 else float("nan")
 
    return {
        "A": A,
        "int_H": int_H,
        "eta": int_H / np.sqrt(A),
        "concentration_top1pct": concentration,
        "frac_negative_H": float((contrib < 0).mean()),
    }
 
 
def steiner_check(mesh: trimesh.Trimesh, rel_step: float = 1e-3) -> float:
    """Independent estimate of int H dA from the offset-surface area.
 
    Uses A(t) = A + 2 t int H dA + t^2 int K dA. The central difference in t
    cancels the quadratic term exactly, so this returns int H dA without any
    Gauss-Bonnet correction and without the Laplacian.
    """
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int32)
    n = np.asarray(mesh.vertex_normals, dtype=np.float64)
    t = rel_step * float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))
    A_p = trimesh.Trimesh(V + t * n, F, process=False).area
    A_m = trimesh.Trimesh(V - t * n, F, process=False).area
    return float((A_p - A_m) / (4.0 * t))
 
 
# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def process(path: str | Path, do_checks: bool = True, csv_dir: Path | None = None) -> dict:
    path = Path(path)
    mesh = load_surface(path)
    info = surface_report(mesh)
    res = integrate_H(mesh)
 
    print(f"\n{path.name}")
    print(f"  vertices {info['n_vertices']:,}   faces {info['n_faces']:,}"
          f"   mean edge {info['mean_edge']:.4g}")
    if not info["watertight"]:
        print("  WARNING: not watertight; int H dA assumes a closed surface")
    if not info["winding_consistent"]:
        print("  WARNING: inconsistent winding; normals may be unreliable")
 
    print(f"  A          = {res['A']:.6g}")
    print(f"  int H dA   = {res['int_H']:.6g}")
    print(f"  eta        = {res['eta']:.6f}"
          f"      [sphere {np.sqrt(4*np.pi):.4f}, "
          f"ideal flat-base hemisphere {2*np.sqrt(np.pi/3):.4f}]")
 
    if do_checks:
        gb = info["int_K"] / (4 * np.pi)
        print(f"  check  Gauss-Bonnet: int K dA / 4pi = {gb:.4f}"
              f"  (genus {info['genus']:.3f}; expect 1.000 / genus 0)")
        st = steiner_check(mesh)
        rel = abs(st / res["int_H"] - 1.0) if res["int_H"] != 0 else float("nan")
        print(f"  check  Steiner offset: int H dA = {st:.6g}"
              f"   (rel. difference {rel:.2e})")
        print(f"  diagnostic  top 1% of vertices carry"
              f" {100*res['concentration_top1pct']:.1f}% of |int H dA|"
              f";  {100*res['frac_negative_H']:.1f}% of vertices have H < 0")
 
    row = {"file": path.name, "A": res["A"], "int_H": res["int_H"], "eta": res["eta"]}
    out_dir = csv_dir if csv_dir is not None else path.parent
    out = out_dir / f"{path.stem}_integrated_H.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "A", "int_H", "eta"])
        w.writeheader()
        w.writerow(row)
    print(f"  written    {out}")
    return row
 
 
def process_pair(pial: str | Path, exposed: str | Path,
                 csv_dir: Path | None = None) -> dict:
    """Compute eta as defined against the exposed area.
 
    eta = int H dA (over the pial surface) / sqrt(A_e). Also reports the ratio
    of the two mean-curvature integrals, which tests the envelope invariance
    directly: folds cancel in int H dA, so the pial and exposed values should
    agree. A departure is informative rather than an error, and is set by
    thickness-curvature covariance, self-contact at deep sulci, and the
    resolution of the hull.
    """
    pial, exposed = Path(pial), Path(exposed)
    mp, me = load_surface(pial), load_surface(exposed)
    rp, re_ = integrate_H(mp), integrate_H(me)
 
    eta = rp["int_H"] / np.sqrt(re_["A"])
    ratio = rp["int_H"] / re_["int_H"] if re_["int_H"] != 0 else float("nan")
 
    print(f"\npair  {pial.name}  /  {exposed.name}")
    print(f"  pial      A = {rp['A']:.6g}     int H dA = {rp['int_H']:.6g}")
    print(f"  exposed   A = {re_['A']:.6g}     int H dA = {re_['int_H']:.6g}")
    print(f"  gyrification  g = A_t/A_e = {rp['A']/re_['A']:.4f}")
    print(f"  envelope invariance: int H dA (pial) / int H dA (exposed)"
          f" = {ratio:.4f}")
    print(f"  ETA = int H dA (pial) / sqrt(A_e) = {eta:.6f}")
    print(f"        [sphere {np.sqrt(4*np.pi):.4f},"
          f" ideal flat-base hemisphere {2*np.sqrt(np.pi/3):.4f}]")
    print(f"  diagnostic  top 1% of pial vertices carry"
          f" {100*rp['concentration_top1pct']:.1f}% of |int H dA|;"
          f" exposed {100*re_['concentration_top1pct']:.1f}%")
 
    sp, se = steiner_check(mp), steiner_check(me)
    print(f"  check  Steiner: pial {sp:.6g} (rel. diff "
          f"{abs(sp/rp['int_H']-1):.1e}),  exposed {se:.6g} (rel. diff "
          f"{abs(se/re_['int_H']-1):.1e})")
    ip = surface_report(mp); ie = surface_report(me)
    print(f"  check  Gauss-Bonnet: pial genus {ip['genus']:.3f},"
          f" exposed genus {ie['genus']:.3f}   (expect 0)")
    for nm, inf in (("pial", ip), ("exposed", ie)):
        if not inf["watertight"]:
            print(f"  WARNING: {nm} not watertight")
        if not inf["winding_consistent"]:
            print(f"  WARNING: {nm} winding inconsistent")
 
    out_dir = csv_dir if csv_dir is not None else pial.parent
    out = out_dir / f"{pial.stem}_integrated_H.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "A", "int_H", "eta"])
        w.writerow([pial.name, rp["A"], rp["int_H"], eta])
        w.writerow([exposed.name, re_["A"], re_["int_H"],
                    re_["int_H"] / np.sqrt(re_["A"])])
    print(f"  written    {out}")
    return {"eta": eta, "ratio": ratio}
 
 
def selftest() -> None:
    """Validate against surfaces with known int H dA."""
    print("self-test\n" + "-" * 66)
    print(f"{'case':<34}{'int H dA':>12}{'exact':>12}{'rel err':>10}")
 
    R = 2.0
    m = trimesh.creation.icosphere(subdivisions=5, radius=R)
    r = integrate_H(m)
    ex = 4 * np.pi * R
    print(f"{'sphere R=2':<34}{r['int_H']:12.5f}{ex:12.5f}"
          f"{abs(r['int_H']/ex-1):10.1e}")
    print(f"{'  eta':<34}{r['eta']:12.5f}{np.sqrt(4*np.pi):12.5f}"
          f"{abs(r['eta']/np.sqrt(4*np.pi)-1):10.1e}")
 
    # torus: carries a band of negative H, and int H dA = 2 pi^2 R exactly
    Rm, rm = 1.0, 0.6
    m = trimesh.creation.torus(major_radius=Rm, minor_radius=rm,
                               major_sections=320, minor_sections=220)
    r = integrate_H(m)
    ex = 2 * np.pi**2 * Rm
    print(f"{'torus (negative-H band)':<34}{r['int_H']:12.5f}{ex:12.5f}"
          f"{abs(r['int_H']/ex-1):10.1e}")
    print(f"    {100*r['frac_negative_H']:.0f}% of vertices have H < 0, as they should")
 
    # scale invariance of eta
    m1 = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    m2 = trimesh.creation.icosphere(subdivisions=4, radius=17.0)
    e1, e2 = integrate_H(m1)["eta"], integrate_H(m2)["eta"]
    print(f"{'eta scale invariance (R=1 vs 17)':<34}{e1:12.5f}{e2:12.5f}"
          f"{abs(e1/e2-1):10.1e}")
    print("-" * 66)
 
 
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meshes", nargs="*", help="closed triangulated surfaces")
    ap.add_argument("--csv-dir", type=Path, default=None,
                    help="directory for the CSV (default: alongside the mesh)")
    ap.add_argument("--no-checks", action="store_true",
                    help="skip the Gauss-Bonnet and Steiner cross-checks")
    ap.add_argument("--pair", nargs=2, metavar=("PIAL", "EXPOSED"), default=None,
                    help="compute eta = int H dA (pial) / sqrt(A_exposed)")
    ap.add_argument("--selftest", action="store_true",
                    help="validate against analytic surfaces and exit")
    a = ap.parse_args()
 
    if a.selftest:
        selftest()
        return
    if a.pair:
        process_pair(a.pair[0], a.pair[1], csv_dir=a.csv_dir)
        return
    if not a.meshes:
        ap.error("give at least one mesh, or --pair, or --selftest")
    for m in a.meshes:
        try:
            process(m, do_checks=not a.no_checks, csv_dir=a.csv_dir)
        except Exception as exc:
            print(f"\n{m}: FAILED -- {exc}", file=sys.stderr)
 
 
if __name__ == "__main__":
    main()