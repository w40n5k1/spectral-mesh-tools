"""
Check the meshtools package against the two legacy codes it was built from.

    python tests/check_against_legacy.py
    python tests/check_against_legacy.py --figures    also compare the figures
    python tests/check_against_legacy.py --keep       keep the working folder

Part 1, source.  Every function of the package and of the two command-line
scripts is compared with the legacy function it came from, and classed as

    identical text   moved character for character
    identical code   same statements; only the name, the docstring, or the
                     name of a function it calls differs
    changed          the statements differ (the reasons are in README.md)
    new              made from part of a legacy function

The run fails if a function expected to be identical is not.

Part 2, results.  Test meshes are generated, the legacy scripts and the new
ones are run on them in separate folders, and everything they produce is
compared: every output file, and the console text.  With --figures the PyVista
windows are rendered off screen to PNG and compared pixel by pixel as well.

Part 3, known answer.  The eigenvalues of a unit sphere are l(l+1).

About the start vector.  ARPACK starts its iteration from a random vector, and
recent SciPy draws a fresh one at every call.  Two runs of the very same code
therefore differ in the sign of the modes they return.  To compare the legacy
and the new code, both are run with the same fixed start vector (see
RUNNER below).  Nothing else in either code is altered.
"""

import argparse
import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

LEGACY = {
    "v12":   REPO / "legacy" / "spectralmesh_v12.py",
    "v2_19": REPO / "legacy" / "spectralmesh_dipolar_modes_v2_19.py",
}
NEW = {
    "spectrum":      REPO / "meshtools" / "spectrum.py",
    "dipolar":       REPO / "meshtools" / "dipolar.py",
    "gyrification":  REPO / "meshtools" / "gyrification.py",
    "files":         REPO / "meshtools" / "files.py",
    "visualization": REPO / "meshtools" / "visualization.py",
    "spectralmesh.py":               REPO / "spectralmesh.py",
    "spectralmesh_dipolar_modes.py": REPO / "spectralmesh_dipolar_modes.py",
}

# =============================================================================
# Part 1: source
# =============================================================================

# (where it is now, its name, [(legacy file, legacy name), ...], expected class)
# For "identical code" entries a dict of renamed identifiers may follow.
MAP = [
    ("spectrum", "compute_spectrum_LB", [("v12", "compute_spectrum_LB"), ("v2_19", "compute_spectrum_LB")], "changed"),

    ("dipolar", "_print_progress",                    [("v2_19", "_print_progress")], "identical text"),
    ("dipolar", "count_components_masked",            [("v12", "count_components_masked"), ("v2_19", "count_components_masked")], "identical text"),
    ("dipolar", "build_adjacency_csr_and_edge_lists", [("v12", "build_adjacency_csr_and_edge_lists"), ("v2_19", "build_adjacency_csr_and_edge_lists")], "identical text"),
    ("dipolar", "is_dipolar_mode",                    [("v12", "is_dipolar_mode"), ("v2_19", "is_dipolar_mode")], "identical text"),
    ("dipolar", "mode_wavelength",                    [("v2_19", "_mode_scale_bar_length")], "identical code"),
    ("dipolar", "dipole_axis",                        [("v2_19", "dipole_axis")], "identical text"),
    ("dipolar", "_extract_circular_runs",             [("v2_19", "_extract_circular_runs")], "identical text"),
    ("dipolar", "per_face_gradients",                 [("v2_19", "per_face_gradients")], "identical code"),
    ("dipolar", "_gradient_covariance_spectral_gap_from_precomputed", [("v2_19", "_gradient_covariance_spectral_gap_from_precomputed")], "identical text"),
    ("dipolar", "find_dipolar_arcs",                  [("v2_19", "find_dipolar_arcs")], "identical text"),
    ("dipolar", "CriterionContext",                   [("v2_19", "CriterionContext")], "identical text"),
    ("dipolar", "_arc_midpoint_theta",                [("v2_19", "_arc_midpoint_theta")], "identical text"),
    ("dipolar", "criterion_arc_midpoint",             [("v2_19", "criterion_arc_midpoint")], "identical text"),
    ("dipolar", "criterion_spectral_gap",             [("v2_19", "criterion_spectral_gap")], "identical text"),
    ("dipolar", "select_dipolar_angle",               [("v2_19", "select_dipolar_angle")], "identical text"),
    ("dipolar", "compute_dipolar_triplet",            [("v2_19", "compute_dipolar_triplet")], "changed"),
    ("dipolar", "process_dipolar_modes",              [("v12", "process_dipolar_modes")], "identical text"),

    ("gyrification", "_meshlab_absolute",        [("v2_19", "_meshlab_absolute")], "identical text"),
    ("gyrification", "remesh_regular",           [("v2_19", "remesh_regular")], "identical text"),
    ("gyrification", "convex_hull_remeshed",     [("v2_19", "process_mesh")], "new"),
    ("gyrification", "directional_gyrification", [("v2_19", "save_gyrification_csv")], "new"),

    ("files", "prepare_output_folder",   [("v12", "prepare_output_folder"), ("v2_19", "prepare_output_folder")], "changed"),
    ("files", "copy_mesh_to_folder",     [("v12", "process_mesh"), ("v2_19", "process_mesh")], "new"),
    ("files", "mesh_version",            [("v12", "process_mesh")], "new"),
    ("files", "list_mesh_files",         [("v12", "main"), ("v2_19", "batch_process_meshes")], "new"),
    ("files", "load_largest_component",  [("v2_19", "process_mesh")], "new"),
    ("files", "load_mesh_and_spectrum_with_version", [("v12", "load_mesh_and_spectrum_with_version")], "identical text"),
    ("files", "save_cached_spectrum",    [("v12", "save_cached_spectrum")], "identical text"),
    ("files", "save_dipolar_modes_csv",  [("v2_19", "save_cached_spectrum")], "identical code"),
    ("files", "save_gyrification_csv",   [("v2_19", "save_gyrification_csv")], "changed"),

    ("visualization", "pyvista_surface",      [("v12", "visualize_modes"), ("v2_19", "process_mesh")], "new"),
    ("visualization", "compute_color_limit",  [("v12", "compute_color_limit"), ("v2_19", "compute_color_limit")], "identical code"),
    ("visualization", "setup_plotter",        [("v12", "setup_plotter"), ("v2_19", "setup_plotter")], "identical code"),
    ("visualization", "add_original_mesh",    [("v12", "add_original_mesh"), ("v2_19", "add_original_mesh")], "identical code"),
    ("visualization", "add_mesh_scale_bar",   [("v12", "add_mesh_scale_bar"), ("v2_19", "add_mesh_scale_bar")], "identical code",
        {"label_text": "label", "scale_bar": "bar"}),
    ("visualization", "add_shared_colorbar",  [("v12", "add_shared_colorbar"), ("v2_19", "add_shared_colorbar")], "identical code"),
    ("visualization", "add_eigenmode_subplot",     [("v12", "add_eigenmode_subplot")], "identical code"),
    ("visualization", "add_mode_dipole_scale_bar", [("v2_19", "add_mode_dipole_scale_bar")], "identical code",
        {"_mode_scale_bar_length": "mode_wavelength"}),
    ("visualization", "add_dipolar_mode_subplot",  [("v2_19", "add_eigenmode_subplot")], "identical code"),
    ("visualization", "plot_eigenmodes",      [("v12", "plot_eigenmodes"), ("v2_19", "plot_eigenmodes")], "changed"),
    ("visualization", "show_plot",            [("v12", "show_plot"), ("v2_19", "show_plot")], "changed"),
    ("visualization", "visualize_modes",      [("v12", "visualize_modes")], "changed"),
    ("visualization", "show_dipolar_triplet", [("v2_19", "process_mesh")], "new"),

    ("spectralmesh.py", "load_mesh_and_modes",  [("v12", "process_mesh")], "changed"),
    ("spectralmesh.py", "process_mesh",         [("v12", "main")], "new"),
    ("spectralmesh.py", "batch_process_meshes", [("v12", "main")], "new"),
    ("spectralmesh.py", "main",                 [("v12", "main")], "changed"),

    ("spectralmesh_dipolar_modes.py", "process_mesh",         [("v2_19", "process_mesh")], "changed"),
    ("spectralmesh_dipolar_modes.py", "batch_process_meshes", [("v2_19", "batch_process_meshes")], "changed"),
    ("spectralmesh_dipolar_modes.py", "main",                 [("v2_19", "main")], "changed"),
]


def top_level_definitions(path: Path) -> dict:
    """{name: (source text, ast node)} for every top-level function and class of a file."""
    text  = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    found = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            found[node.name] = ("\n".join(lines[first - 1:node.end_lineno]), node)
    return found


def code_fingerprint(node, renames=None) -> str:
    """
    The statements of a function: its name, docstring and type annotations are
    left out, and the identifiers listed in `renames` are renamed.
    """
    node = ast.parse(ast.unparse(node)).body[0]            # private copy
    node.name = "_"
    first = node.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        node.body = node.body[1:] or [ast.Pass()]
    if isinstance(node, ast.FunctionDef):
        node.returns = None
    for part in ast.walk(node):
        if isinstance(part, ast.arg):
            part.annotation = None
        if isinstance(part, ast.Name) and renames and part.id in renames:
            part.id = renames[part.id]
    return ast.dump(node)


def check_source() -> bool:
    legacy = {key: top_level_definitions(path) for key, path in LEGACY.items()}
    new    = {key: top_level_definitions(path) for key, path in NEW.items()}

    print("PART 1: SOURCE")
    ok, counts, mapped, rows = True, {}, set(), []
    for entry in MAP:
        where, name, sources, expected = entry[:4]
        renames = entry[4] if len(entry) > 4 else None
        text, node = new[where][name]
        if expected in ("identical text", "identical code"):
            verdicts = []
            for src, old_name in sources:
                old_text, old_node = legacy[src][old_name]
                if text == old_text:
                    verdicts.append("identical text")
                elif code_fingerprint(node) == code_fingerprint(old_node, renames):
                    verdicts.append("identical code")
                else:
                    verdicts.append("DIFFERENT")
            rank = {"identical text": 0, "identical code": 1, "DIFFERENT": 2}
            verdict = max(verdicts, key=rank.get)
            if rank[verdict] > rank[expected]:
                ok = False
                verdict += f"   <-- expected {expected}"
        else:
            verdict = expected
        counts[verdict] = counts.get(verdict, 0) + 1
        mapped.update(sources)
        same_name = all(old == name for _, old in sources)
        origin = (" + ".join(src for src, _ in sources) if same_name
                  else ", ".join(f"{src} {old}" for src, old in sources))
        rows.append((f"{where}: {name}" if where.endswith(".py") else f"{where}.{name}", origin, verdict))

    widths = [max(len(r[i]) for r in rows) for i in (0, 1)]
    print(f"  {'now':<{widths[0]}}  {'from':<{widths[1]}}  verdict")
    for now, origin, verdict in rows:
        print(f"  {now:<{widths[0]}}  {origin:<{widths[1]}}  {verdict}")

    unmapped_new = [f"{w}.{n}" for w in new for n in new[w] if not any(e[0] == w and e[1] == n for e in MAP)]
    unmapped_old = [f"{s} {n}" for s in legacy for n in legacy[s] if (s, n) not in mapped]
    print("\nTotals: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    print("New functions not in the table: " + (", ".join(unmapped_new) or "none"))
    print("Legacy functions not carried over: " + (", ".join(unmapped_old) or "none"))
    if unmapped_new:
        ok = False
    return ok


# =============================================================================
# Part 2: results
# =============================================================================

# Runs a script with ARPACK's start vector fixed; with FIGURE_PREFIX set, PyVista
# windows are rendered off screen and saved as <prefix>_1.png, <prefix>_2.png, ...
RUNNER = r'''
import os, runpy, sys
import numpy as np
import scipy.sparse.linalg as sla

_eigsh = sla.eigsh
def eigsh_fixed_start(A, *args, **kwargs):
    if kwargs.get("v0") is None:
        kwargs["v0"] = np.random.default_rng(0).standard_normal(A.shape[0])
    return _eigsh(A, *args, **kwargs)
sla.eigsh = eigsh_fixed_start

figure_prefix = os.environ.get("FIGURE_PREFIX")
if figure_prefix:
    import pyvista as pv
    pv.OFF_SCREEN = True
    _show, shown = pv.Plotter.show, []
    def show_to_file(self, *args, **kwargs):
        shown.append(1)
        kwargs["screenshot"] = f"{figure_prefix}_{len(shown)}.png"
        return _show(self, *args, **kwargs)
    pv.Plotter.show = show_to_file

script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
'''

SCRIPTS = {   # tool -> (legacy script, new script)
    "spectralmesh": ("spectralmesh_v12.py",                 "spectralmesh.py"),
    "dipolar":      ("spectralmesh_dipolar_modes_v2_19.py", "spectralmesh_dipolar_modes.py"),
}

# (title, meshes placed in _Input_Meshes, [(tool, arguments), ...])
# "MESHES" in an argument stands for the folder of test meshes.
SCENARIOS = [
    ("spectralmesh: first run, fewer modes (cache), more modes (recompute)", [], [
        ("spectralmesh", ["MESHES/folded_small.stl", "--no-visualize"]),
        ("spectralmesh", ["MESHES/folded_small.stl", "--no-visualize", "--modes", "6"]),
        ("spectralmesh", ["MESHES/folded_small.stl", "--no-visualize", "--modes", "16"]),
    ]),
    ("spectralmesh: --dipolar-modes; .ply and .obj input; two components", [], [
        ("spectralmesh", ["MESHES/ellipsoid.stl", "--no-visualize", "--dipolar-modes"]),
        ("spectralmesh", ["MESHES/folded_large.ply", "--no-visualize", "--dipolar-modes"]),
        ("spectralmesh", ["MESHES/two_parts.obj", "--no-visualize", "--modes", "8"]),
    ]),
    ("spectralmesh: batch", ["ellipsoid.stl", "folded_small.stl", "two_parts.obj"], [
        ("spectralmesh", ["--no-visualize", "--modes", "5"]),
    ]),
    ("spectralmesh_dipolar_modes: default, --spectral-gap, --verbose", [], [
        ("dipolar", ["MESHES/folded_small.stl", "--no-visualize"]),
        ("dipolar", ["MESHES/folded_large.ply", "--no-visualize", "--spectral-gap"]),
        ("dipolar", ["MESHES/two_parts.obj", "--no-visualize", "--verbose"]),
    ]),
    ("spectralmesh_dipolar_modes: batch", ["ellipsoid.stl", "folded_small.stl", "two_parts.obj"], [
        ("dipolar", ["--no-visualize"]),
    ]),
]
# The legacy spectralmesh walks _Input_Meshes in the order the system lists it;
# the new one sorts. Its console text is compared without regard to line order.
ANY_ORDER = {"spectralmesh: batch"}

FIGURE_SCENARIOS = [
    ("figures of spectralmesh", [], [
        ("spectralmesh", ["MESHES/folded_small.stl"]),
        ("spectralmesh", ["MESHES/ellipsoid.stl", "--dipolar-modes"]),
    ]),
    ("figures of spectralmesh_dipolar_modes", [], [
        ("dipolar", ["MESHES/folded_small.stl"]),
        ("dipolar", ["MESHES/folded_large.ply", "--spectral-gap"]),
    ]),
]


def folded_ellipsoid(subdivisions: int, scale, amplitude: float, wavenumber: float, seed: int):
    """An ellipsoid with smooth bumps: a closed surface that is not convex."""
    rng    = np.random.default_rng(seed)
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions)
    v      = np.asarray(sphere.vertices)
    bumps  = np.zeros(len(v))
    for _ in range(12):
        k = rng.normal(size=3)
        k *= wavenumber / np.linalg.norm(k)
        bumps += rng.normal() * np.sin(v @ k + rng.uniform(0.0, 2.0 * np.pi))
    bumps /= np.abs(bumps).max()
    v = v * (1.0 + amplitude * bumps)[:, None] * np.asarray(scale)
    return trimesh.Trimesh(v, sphere.faces, process=False)


def make_test_meshes(folder: Path):
    folder.mkdir()
    ellipsoid = trimesh.creation.icosphere(subdivisions=3)
    ellipsoid.vertices = ellipsoid.vertices * np.array([1.0, 0.7, 0.5])
    ellipsoid.export(folder / "ellipsoid.stl")

    folded_ellipsoid(4, (1.0, 0.8, 0.6), 0.12, 14.0, seed=1).export(folder / "folded_small.stl")
    folded_ellipsoid(5, (1.0, 0.75, 0.65), 0.12, 24.0, seed=2).export(folder / "folded_large.ply")

    # A surface plus a small separate sphere: only the larger part must be kept.
    main_part = folded_ellipsoid(4, (1.0, 0.7, 0.8), 0.10, 12.0, seed=3)
    crumb = trimesh.creation.icosphere(subdivisions=2, radius=0.2)
    crumb.apply_translation([3.0, 0.0, 0.0])
    trimesh.util.concatenate([main_part, crumb]).export(folder / "two_parts.obj")


def run_scenario(work: Path, number: int, scenario, meshes: Path, figures: bool):
    """Run one scenario with the legacy and with the new scripts. Returns the two run folders and the console texts."""
    title, inbox, steps = scenario
    folders, consoles = {}, {}
    for which in ("legacy", "new"):
        run_dir = work / f"scenario_{number}" / which
        run_dir.mkdir(parents=True)
        run_dir = run_dir.resolve()
        if which == "legacy":
            for path in LEGACY.values():
                shutil.copy2(path, run_dir)
        else:
            shutil.copy2(REPO / "spectralmesh.py", run_dir)
            shutil.copy2(REPO / "spectralmesh_dipolar_modes.py", run_dir)
            shutil.copytree(REPO / "meshtools", run_dir / "meshtools",
                            ignore=shutil.ignore_patterns("__pycache__"))
        (run_dir / "run_fixed_start.py").write_text(RUNNER, encoding="utf-8")
        if inbox:
            (run_dir / "_Input_Meshes").mkdir()
            for name in inbox:
                shutil.copy2(meshes / name, run_dir / "_Input_Meshes")

        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        text = ""
        for step, (tool, arguments) in enumerate(steps, start=1):
            if figures:
                env["FIGURE_PREFIX"] = str(run_dir / f"figure_step{step}")
            script = SCRIPTS[tool][0 if which == "legacy" else 1]
            arguments = [a.replace("MESHES", str(meshes)) for a in arguments]
            done = subprocess.run([sys.executable, "run_fixed_start.py", script, *arguments],
                                  cwd=run_dir, env=env, capture_output=True,
                                  text=True, encoding="utf-8", errors="replace")
            if done.returncode != 0:
                raise RuntimeError(f"{which} {script} {' '.join(arguments)} failed:\n{done.stderr[-2000:]}")
            # Paths and timings differ between the two runs by construction.
            out = done.stdout.replace(str(run_dir), "<RUN>")
            out = re.sub(r"(Computed \d+ modes in )[\d.]+ s", r"\1<time> s", out)
            text += f"$ {tool} {' '.join(arguments)}\n{out}"
        folders[which], consoles[which] = run_dir, text
    return folders, consoles


def same_file(a: Path, b: Path) -> bool:
    if a.suffix == ".npz":          # zip archives carry time stamps: compare the arrays
        with np.load(a) as x, np.load(b) as y:
            return set(x.files) == set(y.files) and all(np.array_equal(x[k], y[k]) for k in x.files)
    if a.suffix == ".png" and a.read_bytes() != b.read_bytes():
        import pyvista as pv        # the same pixels in a different encoding still count as equal
        pixels = [np.asarray(image.point_data[image.point_data.keys()[0]])
                  for image in (pv.read(str(a)), pv.read(str(b)))]
        return np.array_equal(*pixels)
    return a.read_bytes() == b.read_bytes()


def compare_scenario(folders, consoles, any_order: bool):
    """
    Differences between the legacy run and the new run, as a list of messages
    (empty when there are none), and the number of files compared.
    """
    program_files = {"run_fixed_start.py", "spectralmesh.py", "spectralmesh_dipolar_modes.py",
                     "spectralmesh_v12.py", "spectralmesh_dipolar_modes_v2_19.py"}

    def produced(root: Path) -> dict:
        return {p.relative_to(root).as_posix(): p for p in root.rglob("*")
                if p.is_file() and p.name not in program_files
                and not {"meshtools", "_Input_Meshes", "__pycache__"} & set(p.relative_to(root).parts)}

    old, new = produced(folders["legacy"]), produced(folders["new"])
    problems = [f"only in {w}: {n}" for w, s in (("legacy", old.keys() - new.keys()), ("new", new.keys() - old.keys())) for n in sorted(s)]
    problems += [f"differs: {n}" for n in sorted(old.keys() & new.keys()) if not same_file(old[n], new[n])]

    a, b = consoles["legacy"].split("\n"), consoles["new"].split("\n")
    if any_order:
        a, b = sorted(a), sorted(b)
    if a != b:
        line = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        problems.append(f"console differs at line {line + 1}:\n      legacy: {a[line] if line < len(a) else '(end)'}"
                        f"\n      new:    {b[line] if line < len(b) else '(end)'}")
    return problems, len(old.keys() & new.keys())


def check_results(work: Path, figures: bool) -> bool:
    print("\nPART 2: RESULTS")
    meshes = work / "meshes"
    make_test_meshes(meshes)
    ok = True
    for number, scenario in enumerate(SCENARIOS + (FIGURE_SCENARIOS if figures else []), start=1):
        is_figure = scenario in FIGURE_SCENARIOS
        folders, consoles = run_scenario(work, number, scenario, meshes, figures=is_figure)
        any_order = scenario[0] in ANY_ORDER
        problems, n_files = compare_scenario(folders, consoles, any_order)
        n_lines = consoles["new"].count("\n")
        if problems:
            ok = False
            print(f"  FAIL  {scenario[0]}")
            for p in problems:
                print(f"        {p}")
        else:
            print(f"  ok    {scenario[0]}: {n_files} output files identical, "
                  f"{n_lines} console lines identical" + (" (in any order)" if any_order else ""))
    return ok


# =============================================================================
# Part 3: known answer
# =============================================================================

def check_known_answer() -> bool:
    from meshtools import spectrum, files
    print("\nPART 3: KNOWN ANSWER")
    sphere = trimesh.creation.icosphere(subdivisions=4)
    evals, _ = spectrum.compute_spectrum_LB(np.asarray(sphere.vertices), np.asarray(sphere.faces), 10)
    exact = np.array([2.0] * 3 + [6.0] * 5 + [12.0])
    worst = float(np.max(np.abs(evals - exact) / exact))
    ok = worst < 0.01
    print(f"  {'ok  ' if ok else 'FAIL'}  unit sphere, {len(sphere.vertices)} vertices: first 9 eigenvalues within "
          f"{100 * worst:.2f}% of l(l+1) = 2, 6, 12")

    # A table of no modes is its header row alone (the legacy code wrote exactly this by hand).
    with tempfile.TemporaryDirectory() as tmp:
        files.save_dipolar_modes_csv(Path(tmp) / "empty.csv", [], [])
        empty_ok = (Path(tmp) / "empty.csv").read_bytes() == b"index\r\n"
    print(f"  {'ok  ' if empty_ok else 'FAIL'}  table of zero dipolar modes is the header row alone")
    return ok and empty_ok


def main():
    parser = argparse.ArgumentParser(description="Compare meshtools with the legacy codes")
    parser.add_argument("--figures", action="store_true", help="also render and compare the PyVista figures")
    parser.add_argument("--keep", action="store_true", help="keep the working folder and print where it is")
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="meshtools_check_")).resolve()
    try:
        results = [check_source(), check_results(work, args.figures), check_known_answer()]
    finally:
        if args.keep:
            print(f"\nWorking folder kept: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)

    print("\nALL CHECKS PASSED" if all(results) else "\nSOME CHECKS FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
