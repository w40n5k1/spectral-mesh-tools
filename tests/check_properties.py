"""
Check the properties meshtools 1.2 is meant to have.

    python tests/check_properties.py
    python tests/check_properties.py --figures    also check the figures

Part 1, signs.  The sign of an eigenmode is arbitrary.  Reversing e3 or e4
maps θ to π − θ, so the centre of an arc must be reflected with the arc: this
is checked, for the centre on the scan grid, on every arc the scan can return,
360 starting samples by 360 lengths.  Then the first four modes of a surface
are handed to dipolar.compute_dipolar_triplet with each of the 16 combinations
of signs; the three eigenvalues and the three modes it returns must be the
same every time.  Two surfaces are used: on one the dipolar arc has an even
number of samples, on the other an odd number.  For comparison the same is
done with the rule of v2.19 for the middle of an arc.

Part 2, ends of a dipolar arc.  Each end located by bisection must be a place
where dipolarity changes: dipolar just inside, not dipolar just outside.  More
halvings must not move the centre of the arc by more than the resolution
claimed.  The centre must lie within half a grid step of the centre the scan
grid shows.

Part 3, replaced input and repeated runs.  Both programs are run on a mesh;
the mesh file is replaced by a different mesh of the same name; both are run
again.  Every file they then leave must be identical to what a first run on
the second mesh leaves in an empty folder.

Part 4, a sphere.  Eigenvalues l(l+1)/R²; wavelength 2π√(2/λ) = 2πR and bar
length 2√(2/λ) = 2R for the three dipolar modes; directional gyrification
indices of 1.

Part 5, mesh cleaning and its cache.  A closed surface must come out closed
and in one piece whether the file stores it as loose triangles (.stl) or with
one normal per face corner (.obj).  The cleaned mesh read back from the cache
must be, to the last bit, the one that was stored.

Part 6, figures (--figures).  Both figures are built off screen and what goes
into them is inspected: every mode panel is coloured on the range of the
colour bar; the scale bar is labelled with its length; each green bar has
length 2√(2/λ) and is labelled with it; each eigenvalue is written with three
significant digits.  The figures of a surface elongated along the line of
sight are then rendered, and the image is searched for a green bar that
reaches the edge of its panel, which is what a bar cut by the panel looks
like.  On Linux without a display, run under xvfb-run.
"""

import argparse
import contextlib
import io
import itertools
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from check_against_legacy import copy_programs, folded_ellipsoid, produced, same_file
from meshtools import dipolar, files, gyrification, spectrum


def verdict(ok: bool) -> str:
    return "ok  " if ok else "FAIL"


def quietly(function, *args, **kwargs):
    """Call a function with its console output discarded."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# =============================================================================
# Part 1: signs
# =============================================================================

def legacy_arc_middle(arc, thetas, ctx=None):
    """The middle of an arc as v2.19 took it: one sample of the scan grid."""
    return float(thetas[arc[len(arc) // 2]])


def spread_over_signs(verts, faces, evals, modes, use_spectral_gap: bool):
    """
    Run compute_dipolar_triplet with every combination of signs of e1 ... e4.
    Returns the largest relative difference between the eigenvalues obtained,
    and the largest difference between the modes.
    """
    results  = []
    original = dipolar.compute_spectrum_LB
    try:
        for signs in itertools.product((1.0, -1.0), repeat=4):
            signed = modes.copy()
            signed[:, :4] *= signs
            dipolar.compute_spectrum_LB = lambda *args, **kwargs: (evals, signed)
            triplet = quietly(dipolar.compute_dipolar_triplet, verts, faces,
                              use_spectral_gap=use_spectral_gap)
            results.append((np.array(triplet["eigs"]), np.column_stack(triplet["modes"])))
    finally:
        dipolar.compute_spectrum_LB = original
    eigs_0, modes_0 = results[0]
    return (max(float(np.max(np.abs(e - eigs_0) / eigs_0)) for e, _ in results),
            max(float(np.max(np.abs(m - modes_0))) for _, m in results))


def arcs_whose_centre_is_not_reflected(arc_middle, n_scan: int = 360) -> int:
    """
    For every arc on the θ grid (any first sample, any length), compare the
    middle of the arc with the middle of its reflection θ → π − θ. Returns the
    number of arcs for which the second is not the reflection of the first.
    """
    thetas = np.linspace(0.0, math.pi, n_scan, endpoint=False)
    wrong  = 0
    for length in range(1, n_scan + 1):
        for first in range(n_scan if length < n_scan else 1):       # the whole circle is one arc
            arc       = (first + np.arange(length)) % n_scan
            reflected = ((n_scan - first - length + 1) + np.arange(length)) % n_scan if length < n_scan else arc
            total     = (arc_middle(arc, thetas) + arc_middle(reflected, thetas)) % math.pi
            wrong    += min(total, math.pi - total) > 1e-12                  # the two must add up to π
    return wrong


def check_signs() -> bool:
    print("PART 1: SIGNS")
    wrong = arcs_whose_centre_is_not_reflected(dipolar._arc_midpoint_theta)
    ok    = wrong == 0
    print(f"  {verdict(ok)}  every arc on the grid, {359 * 360 + 1} in all: grid centre of the reflected arc = "
          f"reflection of the grid centre, {wrong} exceptions (with the middle sample of v2.19: "
          f"{arcs_whose_centre_is_not_reflected(legacy_arc_middle)} exceptions)")
    for seed in (1, 2):
        mesh = folded_ellipsoid(4, (1.0, 0.8, 0.6), 0.12, 14.0, seed=seed)
        verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        evals, modes = spectrum.compute_spectrum_LB(verts, faces, dipolar.n_modes_default + 2)
        adjacency, _, _ = dipolar.build_adjacency_csr_and_edge_lists(len(verts), faces)
        arcs = quietly(dipolar.find_dipolar_arcs, modes[:, 2], modes[:, 3], faces, adjacency)
        n = len(arcs[0])
        print(f"  surface {seed}: dipolar arc of {n} samples ({'even' if n % 2 == 0 else 'odd'})")

        for use_gap, criterion in ((False, "arc midpoint"), (True, "spectral gap")):
            d_eig, d_mode = spread_over_signs(verts, faces, evals, modes, use_gap)
            good = d_eig < 1e-12 and d_mode < 1e-12
            ok &= good
            print(f"    {verdict(good)}  {criterion:<13} 16 sign combinations: eigenvalues agree to "
                  f"{d_eig:.1e} (relative), modes to {d_mode:.1e}")

        current = dipolar.CRITERIA["arc_midpoint"]
        dipolar.CRITERIA["arc_midpoint"] = legacy_arc_middle
        try:
            d_eig, d_mode = spread_over_signs(verts, faces, evals, modes, False)
        finally:
            dipolar.CRITERIA["arc_midpoint"] = current
        print(f"          with the middle sample of v2.19 instead: eigenvalues agree to "
              f"{d_eig:.1e} (relative), modes to {d_mode:.1e}")
    return ok


# =============================================================================
# Part 2: ends of a dipolar arc
# =============================================================================

def check_arc_ends() -> bool:
    print("\nPART 2: ENDS OF A DIPOLAR ARC")
    n_scan     = 360
    step       = math.pi / n_scan
    resolution = step / 2 ** dipolar.ARC_END_BISECTIONS
    print(f"  grid step {math.degrees(step):g}°, {dipolar.ARC_END_BISECTIONS} halvings: "
          f"each end located to {math.degrees(resolution):.5f}°")
    ok = True
    for seed in (1, 2):
        mesh = folded_ellipsoid(4, (1.0, 0.8, 0.6), 0.12, 14.0, seed=seed)
        verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        _, modes = spectrum.compute_spectrum_LB(verts, faces, dipolar.n_modes_default + 2)
        e3, e4 = modes[:, 2], modes[:, 3]
        adjacency, _, _ = dipolar.build_adjacency_csr_and_edge_lists(len(verts), faces)
        arc = quietly(dipolar.find_dipolar_arcs, e3, e4, faces, adjacency, n_scan=n_scan)[0]
        is_dipolar = lambda theta: dipolar.is_dipolar_mode(math.cos(theta) * e3 + math.sin(theta) * e4, adjacency, 1e-8)

        start, end = dipolar.locate_arc_ends(arc, e3, e4, adjacency, n_scan=n_scan)
        changes = (is_dipolar(start + resolution) and not is_dipolar(start - resolution)
                   and is_dipolar(end - resolution) and not is_dipolar(end + resolution))

        finer  = dipolar.locate_arc_ends(arc, e3, e4, adjacency, n_scan=n_scan, n_bisections=20)
        centre = 0.5 * (start + end)
        moved  = abs(centre - 0.5 * sum(finer))
        on_grid = step * (int(arc[0]) + 0.5 * (len(arc) - 1))
        off     = abs(centre - on_grid)

        good = changes and moved <= resolution and off <= 0.5 * step
        ok &= good
        print(f"  {verdict(good)}  surface {seed}: arc from {math.degrees(start):.4f}° to {math.degrees(end):.4f}°; "
              f"dipolarity changes at both ends: {changes}; centre {math.degrees(centre):.4f}°, "
              f"moved by {math.degrees(moved):.5f}° with 20 halvings, {math.degrees(off):.3f}° from the grid centre")
    return ok


# =============================================================================
# Part 3: replaced input and repeated runs
# =============================================================================

def run_both_programs(folder: Path, mesh_file: Path):
    for script, options in (("spectralmesh.py", ["--no-visualize", "--modes", "4"]),
                            ("spectralmesh_dipolar_modes.py", ["--no-visualize"])):
        done = subprocess.run([sys.executable, script, str(mesh_file), *options], cwd=folder,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode != 0:
            raise RuntimeError(f"{script} failed:\n{done.stderr[-2000:]}")


def check_replaced_input(work: Path) -> bool:
    print("\nPART 3: REPLACED INPUT AND REPEATED RUNS")
    first = trimesh.creation.icosphere(subdivisions=3)
    first.vertices = first.vertices * np.array([1.0, 0.7, 0.5])
    second = folded_ellipsoid(4, (1.0, 0.8, 0.6), 0.12, 14.0, seed=1)

    reused, fresh = work / "reused", work / "fresh"
    for folder in (reused, fresh):
        copy_programs(folder, legacy=False)
        (folder / "input").mkdir()

    # reused: first mesh, then a different mesh under the same name
    first.export(reused / "input" / "x.stl")
    run_both_programs(reused, reused / "input" / "x.stl")
    evals_first = np.load(reused / "x" / "x_spectrum.npz")["evals"]
    second.export(reused / "input" / "x.stl")
    run_both_programs(reused, reused / "input" / "x.stl")

    # fresh: the second mesh alone
    second.export(fresh / "input" / "x.stl")
    run_both_programs(fresh, fresh / "input" / "x.stl")

    a = {n: p for n, p in produced(reused).items() if n.startswith("x/")}
    b = {n: p for n, p in produced(fresh).items() if n.startswith("x/")}
    different   = sorted(n for n in a.keys() & b.keys() if not same_file(a[n], b[n]))
    evals_after = np.load(reused / "x" / "x_spectrum.npz")["evals"]
    replaced    = not np.allclose(evals_first, evals_after, rtol=1e-3)
    identical   = a.keys() == b.keys() and not different

    print(f"  {verdict(replaced)}  eigenvalues before the replacement {np.round(evals_first[:3], 4)}, "
          f"after it {np.round(evals_after[:3], 4)}")
    print(f"  {verdict(identical)}  after the replacement, {len(a)} files, each identical to the one a first run "
          f"on the second mesh leaves" + ("" if identical else f"; different: {different}"))
    return replaced and identical


# =============================================================================
# Part 4: a sphere
# =============================================================================

def check_sphere() -> bool:
    print("\nPART 4: A SPHERE")
    radius = 3.0
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    verts, faces = np.asarray(sphere.vertices), np.asarray(sphere.faces)

    evals, _ = spectrum.compute_spectrum_LB(verts, faces, 10)
    exact    = np.array([2.0] * 3 + [6.0] * 5 + [12.0]) / radius ** 2
    worst    = float(np.max(np.abs(evals - exact) / exact))
    ok_eigs  = worst < 0.01
    print(f"  {verdict(ok_eigs)}  radius {radius:g}, {len(verts)} vertices: first 9 eigenvalues within "
          f"{100 * worst:.2f}% of l(l+1)/R²")

    ok_exact = dipolar.mode_wavelength(2.0) == 2.0 * math.pi and dipolar.mode_scale_bar_length(2.0) == 2.0
    print(f"  {verdict(ok_exact)}  dipolar modes of the unit sphere (λ = 2): mode_wavelength is 2π, "
          f"mode_scale_bar_length is 2")

    surf    = quietly(dipolar.compute_dipolar_triplet, verts, faces)
    lengths = [dipolar.mode_wavelength(lam) for lam in surf["eigs"]]
    bars    = [dipolar.mode_scale_bar_length(lam) for lam in surf["eigs"]]
    worst   = max(abs(x - 2.0 * math.pi * radius) for x in lengths) / (2.0 * math.pi * radius)
    ok_len  = len(lengths) == 3 and worst < 0.005 and all(abs(b - 2.0 * radius) < 0.01 * radius for b in bars)
    print(f"  {verdict(ok_len)}  three dipolar modes: wavelengths {', '.join(f'{x:.4f}' for x in lengths)}, "
          f"2πR = {2.0 * math.pi * radius:.4f} (within {100 * worst:.3f}%); "
          f"bars {', '.join(f'{b:.4f}' for b in bars)}, 2R = {2.0 * radius:g}")

    hull_mesh, hull_remesh, _ = gyrification.convex_hull_remeshed(sphere)
    hull  = quietly(dipolar.compute_dipolar_triplet, np.asarray(hull_remesh.vertices), np.asarray(hull_remesh.faces))
    table = gyrification.directional_gyrification(surf, hull, sphere.area, hull_mesh.area)
    g     = [d["g_dir"] for d in table["directions"]]
    ok_g  = all(x is not None and abs(x - 1.0) < 0.005 for x in g)
    print(f"  {verdict(ok_g)}  directional gyrification indices against its own hull: "
          f"{', '.join('none' if x is None else f'{x:.4f}' for x in g)}")

    # A table of no modes is its header row alone.
    with tempfile.TemporaryDirectory() as tmp:
        files.save_dipolar_modes_csv(Path(tmp) / "empty.csv", [], [])
        ok_empty = (Path(tmp) / "empty.csv").read_bytes() == b"index\r\n"
    print(f"  {verdict(ok_empty)}  table of zero dipolar modes is the header row alone")
    return ok_eigs and ok_exact and ok_len and ok_g and ok_empty


# =============================================================================
# Part 5: mesh cleaning and its cache
# =============================================================================

def write_flat_shaded_obj(mesh, path: Path):
    """An .obj in which every corner of a face carries the normal of that face."""
    lines  = [f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in mesh.vertices]
    lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in mesh.face_normals]
    lines += [f"f {a + 1}//{i + 1} {b + 1}//{i + 1} {c + 1}//{i + 1}" for i, (a, b, c) in enumerate(mesh.faces)]
    path.write_text("\n".join(lines) + "\n")


def check_cleaning(work: Path) -> bool:
    print("\nPART 5: MESH CLEANING AND ITS CACHE")
    folder = work / "cleaning"
    folder.mkdir()
    sphere = trimesh.creation.icosphere(subdivisions=3)
    sphere.export(folder / "loose_triangles.stl")
    write_flat_shaded_obj(sphere, folder / "flat_shaded.obj")

    ok = True
    for name in ("loose_triangles.stl", "flat_shaded.obj"):
        raw   = trimesh.load_mesh(folder / name, process=False)
        clean = files.load_largest_component(folder / name)
        good  = (len(clean.vertices) == len(sphere.vertices) and len(clean.faces) == len(sphere.faces)
                 and clean.is_watertight and clean.euler_number == 2)
        ok &= good
        print(f"  {verdict(good)}  {name}: {len(raw.vertices)} vertices in the file; cleaned: {len(clean.vertices)} vertices, "
              f"{len(clean.faces)} faces, closed, Euler number {clean.euler_number}")

    # What the two legacy recipes make of the second file
    largest = lambda mesh: max(mesh.split(only_watertight=False), key=lambda m: len(m.vertices))
    v2_19   = largest(trimesh.load_mesh(folder / "flat_shaded.obj"))
    v12     = trimesh.load(folder / "flat_shaded.obj", process=False)
    v12.merge_vertices()
    v12     = largest(v12)
    print(f"          flat_shaded.obj through the recipe of v2.19: largest component of {len(v2_19.faces)} face; "
          f"through that of v12: of {len(v12.faces)} face")

    # The cache: a mesh whose coordinates need double precision, loaded twice.
    surface = folded_ellipsoid(4, (1.0, 0.8, 0.6), 0.12, 14.0, seed=1)
    surface.export(folder / "double.obj", digits=17)
    cache, stamp = folder / "double", files.mesh_version(folder / "double.obj")
    first  = quietly(files.load_mesh_and_spectrum_with_version, folder / "double.obj", cache, cache / "mesh.version", stamp, 3)[0]
    second = quietly(files.load_mesh_and_spectrum_with_version, folder / "double.obj", cache, cache / "mesh.version", stamp, 5)[0]
    same   = np.array_equal(first.vertices, second.vertices) and np.array_equal(first.faces, second.faces)

    surface.export(folder / "single.ply")                # the PLY writer of trimesh, which v12 used for the cache
    lost = np.abs(np.asarray(trimesh.load_mesh(folder / "single.ply", process=False).vertices) - surface.vertices).max()
    ok &= same
    print(f"  {verdict(same)}  cleaned mesh of the first run and the one read back from the cache by the second: "
          f"identical (the PLY writer v12 used changes the coordinates by up to {lost:.1e})")
    return ok


# =============================================================================
# Part 6: figures
# =============================================================================

def record_figure(draw):
    """
    Build a figure off screen and return what was put into it: a list of
    ("mesh", mesh, keyword arguments), ("labels", points, labels) and
    ("text", text, None).
    """
    import pyvista as pv
    pv.OFF_SCREEN = True
    added = []
    add_mesh, add_point_labels, show = pv.Plotter.add_mesh, pv.Plotter.add_point_labels, pv.Plotter.show
    add_text = pv.Plotter.add_text

    def recording_add_text(self, text, *args, **kwargs):
        added.append(("text", text, None))
        return add_text(self, text, *args, **kwargs)

    def recording_add_mesh(self, mesh, *args, **kwargs):
        added.append(("mesh", mesh, kwargs))
        return add_mesh(self, mesh, *args, **kwargs)

    def recording_add_point_labels(self, *args, **kwargs):
        added.append(("labels", kwargs["points"], kwargs["labels"]))
        return add_point_labels(self, *args, **kwargs)

    pv.Plotter.add_mesh, pv.Plotter.add_point_labels = recording_add_mesh, recording_add_point_labels
    pv.Plotter.add_text = recording_add_text
    pv.Plotter.show = lambda self, *args, **kwargs: self.close()
    try:
        draw()
    finally:
        pv.Plotter.add_mesh, pv.Plotter.add_point_labels, pv.Plotter.show = add_mesh, add_point_labels, show
        pv.Plotter.add_text = add_text
    return added


def inspect_figure(title: str, added, eigenvalues, modes) -> bool:
    """Colour range of the mode panels, label of the scale bar, length and label of the green bars, eigenvalue labels."""
    import pyvista as pv
    length = lambda line: float(np.linalg.norm(np.asarray(line.points)[-1] - np.asarray(line.points)[0]))

    coloured = [kw for kind, _, kw in added if kind == "mesh" and kw.get("scalars") == "eigenmode"]
    limits   = {tuple(kw["clim"]) if kw.get("clim") is not None else None for kw in coloured}
    limit    = next(iter(limits))[1] if len(limits) == 1 and None not in limits else None
    ok_colour = limit is not None and next(iter(limits))[0] == -limit and limit >= np.abs(modes).max()
    print(f"  {verdict(ok_colour)}  {title}: colour bar and {len(coloured) - 1} mode panels on the range "
          f"{'-' if limit is None else f'±{limit:g}'} (largest |value| {np.abs(modes).max():.3f})")

    ok_bars, green = True, []
    for position, (kind, mesh, kw) in enumerate(added):
        if kind != "mesh" or kw.get("color") not in ("black", "green") or not isinstance(mesh, pv.PolyData):
            continue
        label = added[position + 1][2][0]
        if kw["color"] == "black":
            good = label == f"{length(mesh):g}"
            ok_bars &= good
            print(f"  {verdict(good)}  {title}: scale bar of length {length(mesh):g}, labelled {label}")
        else:
            green.append((length(mesh), label))
    expected  = [dipolar.mode_scale_bar_length(lam) for lam in eigenvalues]
    # PyVista stores the end points of a line in single precision
    ok_green  = (len(green) == len(expected)
                 and all(abs(l - e) < 1e-6 * e and label == f"{e:.1f}" for (l, label), e in zip(green, expected)))
    print(f"  {verdict(ok_green)}  {title}: {len(green)} green bars of length 2√(2/λ), labelled "
          f"{', '.join(label for _, label in green)}")

    written  = [text.split("\n")[0] for kind, text, _ in added if kind == "text" and text.startswith("k")]
    ok_text  = written == [f"k{i + 1} = {lam:.3g}" for i, lam in enumerate(eigenvalues)]
    print(f"  {verdict(ok_text)}  {title}: eigenvalues written as {', '.join(written)}")
    return ok_colour and ok_bars and ok_green and ok_text


def render_figure(draw):
    """Render a figure off screen. Returns the image and the grid of panels, (rows, columns)."""
    import pyvista as pv
    pv.OFF_SCREEN = True
    show, captured = pv.Plotter.show, {}

    def show_and_capture(self, *args, **kwargs):
        show(self, auto_close=False)
        captured["image"], captured["shape"] = self.screenshot(return_img=True), self.shape
        self.close()

    pv.Plotter.show = show_and_capture
    try:
        draw()
    finally:
        pv.Plotter.show = show
    return captured["image"], captured["shape"]


def panels_with_cut_bar(image, shape, border: int = 3) -> int:
    """Number of mode panels in which green pixels lie on the edge of the panel."""
    green = (image[:, :, 0] < 60) & (image[:, :, 1] > 100) & (image[:, :, 2] < 60)
    rows, columns = shape
    height, width = image.shape[0] // rows, image.shape[1] // columns
    count = 0
    for row in range(1, rows):                       # row 0 holds no mode
        for column in range(columns):
            panel = green[row * height:(row + 1) * height, column * width:(column + 1) * width].copy()
            panel[border:-border, border:-border] = False
            count += bool(panel.any())
    return count


def check_figures() -> bool:
    from meshtools import visualization
    print("\nPART 6: FIGURES")
    # A surface the size of a cortex in millimetres, away from the origin: eigenvalues of order 1e-4.
    mesh = folded_ellipsoid(4, (1.0, 0.8, 0.6), 0.12, 14.0, seed=1)
    verts, faces = np.asarray(mesh.vertices) * 80.0 + 128.0, np.asarray(mesh.faces)

    evals, modes = spectrum.compute_spectrum_LB(verts, faces, 7)
    added = record_figure(lambda: visualization.visualize_modes(verts, faces, evals, modes, 6))
    ok = inspect_figure("spectralmesh.py", added, evals, modes)

    surf  = quietly(dipolar.compute_dipolar_triplet, verts, faces)
    shown = np.column_stack([surf["e1"], surf["e2"], surf["ed3"]])
    eigs  = [surf["lam"][0], surf["lam"][1], surf["lam_ed3"]]
    added = record_figure(lambda: visualization.show_dipolar_triplet(verts, faces, surf))
    ok &= inspect_figure("spectralmesh_dipolar_modes.py", added, eigs, shown)

    # A surface elongated along x, the line of sight. Its longest bar is about
    # as long as the surface is deep, and spectralmesh.py draws every bar
    # along y, where the surface is narrow.
    mesh = folded_ellipsoid(4, (2.0, 0.6, 0.8), 0.12, 14.0, seed=1)
    verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    evals, modes = spectrum.compute_spectrum_LB(verts, faces, 13)
    surf = quietly(dipolar.compute_dipolar_triplet, verts, faces)
    figures = (("spectralmesh.py", lambda: visualization.visualize_modes(verts, faces, evals, modes, 12)),
               ("spectralmesh_dipolar_modes.py", lambda: visualization.show_dipolar_triplet(verts, faces, surf)))
    widen = visualization.widen_view_to_fit
    for title, draw in figures:
        cut = panels_with_cut_bar(*render_figure(draw))
        visualization.widen_view_to_fit = lambda *args, **kwargs: None
        try:
            cut_without = panels_with_cut_bar(*render_figure(draw))
        finally:
            visualization.widen_view_to_fit = widen
        ok &= cut == 0
        print(f"  {verdict(cut == 0)}  {title}, surface elongated along the line of sight: green bar cut by its "
              f"panel in {cut} panels (with the view left framed on the mesh: in {cut_without})")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Check the properties of meshtools 1.2")
    parser.add_argument("--figures", action="store_true", help="also build and inspect the PyVista figures")
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="meshtools_properties_")).resolve()
    try:
        results = [check_signs(), check_arc_ends(), check_replaced_input(work), check_sphere(), check_cleaning(work)]
        if args.figures:
            results.append(check_figures())
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print("\nALL CHECKS PASSED" if all(results) else "\nSOME CHECKS FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
