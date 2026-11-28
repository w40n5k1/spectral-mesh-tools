"""
Compare meshtools 1.2 with the two legacy codes it came from.

    python tests/check_against_legacy.py
    python tests/check_against_legacy.py --keep       keep the working folder

Version 1.0 reproduced the legacy codes: same output files, same console text,
same figures. The check of that statement is this file as it stands in the
commit "meshtools 1.0". Versions 1.1 and 1.2 depart from the legacy codes on
purpose (README.md lists where). This script shows that they depart from them
only there.

Part 1, source.  Every function of the package and of the two command-line
scripts is compared with the legacy function it came from, and classed as

    identical text   moved character for character
    identical code   same statements; only the name, the docstring, or the
                     name of a function it calls differs
    changed          the statements differ (the reasons are in README.md)
    new              made from part of a legacy function, or added since 1.0

The run fails if a function expected to be identical is not.

Part 2, spectralmesh.py against v12.  Both are run on generated test meshes,
in separate folders.  Every output file must be identical, with two
exceptions: mesh.version (a time stamp then, the SHA-256 of the mesh and the
cache layout now), and the cleaned mesh, which v12 stored in single precision
and which must be the same mesh once rounded to single precision.  The
console text must be identical apart from the stamp.

Part 3, spectralmesh_dipolar_modes.py against v2.19.  The two result tables of
every mesh are compared entry by entry:

    areas, g_global          equal
    directions 1 and 2       eigenvalues, g_dir and axis_alignment equal
    direction 3              with --spectral-gap: equal.  Otherwise theta* is
                             now the centre of the dipolar arc, with the ends
                             of the arc located by bisection, where v2.19 took
                             sample len(arc)//2 of the 0.5 degree grid.  For an
                             arc with an odd number of samples v2.19 took the
                             middle sample, and the new theta* must be within
                             0.25 degree of it.  For an even number v2.19
                             returned one of two eigenvalues, according to the
                             sign ARPACK happens to give e4; both are obtained
                             here (v2.19 is run a second time with e4
                             reversed) and the new eigenvalue must lie between
                             them.
    wavelengths              2*pi*sqrt(2/lambda) now, 2*sqrt(2/lambda) then
    g_dir                    sqrt(lambda_hull / lambda_surface), then and now
    modes and dipole axes    where the mode is the same, equal up to sign; the
                             sign now makes the largest component of the
                             dipole axis positive

About the start vector.  ARPACK starts its iteration from a random vector.
meshtools now fixes it (spectrum.ARPACK_SEED); the legacy codes let SciPy draw
a new one at every call.  For the comparison the legacy codes are run with
the vector meshtools uses (see RUNNER below).  Nothing else in them is
altered.
"""

import argparse
import ast
import csv
import math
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
    ("dipolar", "mode_wavelength",                    [("v2_19", "_mode_scale_bar_length")], "changed"),
    ("dipolar", "mode_scale_bar_length",              [("v2_19", "_mode_scale_bar_length")], "changed"),
    ("dipolar", "dipole_axis",                        [("v2_19", "dipole_axis")], "identical text"),
    ("dipolar", "orient_mode",                        [], "new"),
    ("dipolar", "_extract_circular_runs",             [("v2_19", "_extract_circular_runs")], "identical text"),
    ("dipolar", "per_face_gradients",                 [("v2_19", "per_face_gradients")], "identical code"),
    ("dipolar", "_gradient_covariance_spectral_gap_from_precomputed", [("v2_19", "_gradient_covariance_spectral_gap_from_precomputed")], "identical text"),
    ("dipolar", "find_dipolar_arcs",                  [("v2_19", "find_dipolar_arcs")], "identical text"),
    ("dipolar", "CriterionContext",                   [("v2_19", "CriterionContext")], "identical text"),
    ("dipolar", "_arc_midpoint_theta",                [("v2_19", "_arc_midpoint_theta")], "changed"),
    ("dipolar", "locate_arc_ends",                    [], "new"),
    ("dipolar", "criterion_arc_midpoint",             [("v2_19", "criterion_arc_midpoint")], "changed"),
    ("dipolar", "criterion_spectral_gap",             [("v2_19", "criterion_spectral_gap")], "identical text"),
    ("dipolar", "select_dipolar_angle",               [("v2_19", "select_dipolar_angle")], "changed"),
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
    ("files", "load_largest_component",  [("v12", "load_mesh_and_spectrum_with_version"), ("v2_19", "process_mesh")], "new"),
    ("files", "save_mesh_ply",           [], "new"),
    ("files", "load_mesh_and_spectrum_with_version", [("v12", "load_mesh_and_spectrum_with_version")], "changed"),
    ("files", "save_cached_spectrum",    [("v12", "save_cached_spectrum")], "identical text"),
    ("files", "save_dipolar_modes_csv",  [("v2_19", "save_cached_spectrum")], "identical code"),
    ("files", "save_gyrification_csv",   [("v2_19", "save_gyrification_csv")], "changed"),

    ("visualization", "pyvista_surface",      [("v12", "visualize_modes"), ("v2_19", "process_mesh")], "new"),
    ("visualization", "compute_color_limit",  [("v12", "compute_color_limit"), ("v2_19", "compute_color_limit")], "identical code"),
    ("visualization", "setup_plotter",        [("v12", "setup_plotter"), ("v2_19", "setup_plotter")], "identical code"),
    ("visualization", "widen_view_to_fit",    [], "new"),
    ("visualization", "add_original_mesh",    [("v12", "add_original_mesh"), ("v2_19", "add_original_mesh")], "identical code"),
    ("visualization", "add_mesh_scale_bar",   [("v12", "add_mesh_scale_bar"), ("v2_19", "add_mesh_scale_bar")], "changed"),
    ("visualization", "add_shared_colorbar",  [("v12", "add_shared_colorbar"), ("v2_19", "add_shared_colorbar")], "identical code"),
    ("visualization", "add_eigenmode_subplot",     [("v12", "add_eigenmode_subplot")], "changed"),
    ("visualization", "add_mode_dipole_scale_bar", [("v2_19", "add_mode_dipole_scale_bar")], "identical code",
        {"_mode_scale_bar_length": "mode_scale_bar_length"}),
    ("visualization", "add_dipolar_mode_subplot",  [("v2_19", "add_eigenmode_subplot")], "changed"),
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
        origin = ("added since 1.0" if not sources
                  else " + ".join(src for src, _ in sources) if same_name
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
# Running the scripts
# =============================================================================

# Runs a legacy script with the start vector meshtools uses. With REVERSE_E4 set,
# the sign of the fourth nontrivial eigenvector is reversed as it leaves ARPACK.
RUNNER = r"""
import os, runpy, sys
import numpy as np
import scipy.sparse.linalg as sla

_eigsh = sla.eigsh
def eigsh_fixed_start(A, *args, **kwargs):
    if kwargs.get("v0") is None:
        kwargs["v0"] = np.random.default_rng(0).standard_normal(A.shape[0])
    evals, evecs = _eigsh(A, *args, **kwargs)
    if os.environ.get("REVERSE_E4"):
        evecs[:, np.argsort(evals)[4]] *= -1.0        # 0 is the trivial mode
    return evals, evecs
sla.eigsh = eigsh_fixed_start

script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
"""

SCRIPTS = {   # tool -> (legacy script, new script)
    "spectralmesh": ("spectralmesh_v12.py",                 "spectralmesh.py"),
    "dipolar":      ("spectralmesh_dipolar_modes_v2_19.py", "spectralmesh_dipolar_modes.py"),
}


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

    # folded_small: its dipolar arc has an even number of samples; folded_odd: an odd number.
    folded_ellipsoid(4, (1.0, 0.8, 0.6), 0.12, 14.0, seed=1).export(folder / "folded_small.stl")
    folded_ellipsoid(4, (1.0, 0.8, 0.6), 0.12, 14.0, seed=2).export(folder / "folded_odd.stl")
    folded_ellipsoid(5, (1.0, 0.75, 0.65), 0.12, 24.0, seed=2).export(folder / "folded_large.ply")

    # A surface plus a small separate sphere: only the larger part must be kept.
    main_part = folded_ellipsoid(4, (1.0, 0.7, 0.8), 0.10, 12.0, seed=3)
    crumb = trimesh.creation.icosphere(subdivisions=2, radius=0.2)
    crumb.apply_translation([3.0, 0.0, 0.0])
    trimesh.util.concatenate([main_part, crumb]).export(folder / "two_parts.obj")


def copy_programs(run_dir: Path, legacy: bool):
    """Put the legacy scripts, or the new scripts and the package, into a fresh folder."""
    run_dir.mkdir(parents=True)
    if legacy:
        for path in LEGACY.values():
            shutil.copy2(path, run_dir)
        (run_dir / "run_fixed_start.py").write_text(RUNNER, encoding="utf-8")
    else:
        shutil.copy2(REPO / "spectralmesh.py", run_dir)
        shutil.copy2(REPO / "spectralmesh_dipolar_modes.py", run_dir)
        shutil.copytree(REPO / "meshtools", run_dir / "meshtools",
                        ignore=shutil.ignore_patterns("__pycache__"))


def run_steps(run_dir: Path, legacy: bool, inbox, steps, meshes: Path, reverse_e4: bool = False) -> str:
    """
    Run a list of (tool, arguments) in `run_dir` and return the console text.
    `inbox` lists the test meshes placed in _Input_Meshes for a batch run;
    "MESHES" in an argument stands for the folder of test meshes.
    """
    run_dir = run_dir.resolve()
    copy_programs(run_dir, legacy)
    if inbox:
        (run_dir / "_Input_Meshes").mkdir()
        for name in inbox:
            shutil.copy2(meshes / name, run_dir / "_Input_Meshes")

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if reverse_e4:
        env["REVERSE_E4"] = "1"
    text = ""
    for tool, arguments in steps:
        script    = SCRIPTS[tool][0 if legacy else 1]
        arguments = [a.replace("MESHES", str(meshes)) for a in arguments]
        command   = [sys.executable] + (["run_fixed_start.py"] if legacy else []) + [script, *arguments]
        done = subprocess.run(command, cwd=run_dir, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace")
        if done.returncode != 0:
            raise RuntimeError(f"{script} {' '.join(arguments)} failed:\n{done.stderr[-2000:]}")
        # Paths, timings and the version stamp differ between the two runs by construction.
        out = done.stdout.replace(str(run_dir), "<RUN>")
        out = re.sub(r"(Computed \d+ modes in )[\d.]+ s", r"\1<time> s", out)
        out = re.sub(r"\(version: [^)]*\)", "(version: <stamp>)", out)
        text += f"$ {tool} {' '.join(arguments)}\n{out}"
    return text


def same_file(a: Path, b: Path) -> bool:
    if a.suffix == ".npz":          # zip archives carry time stamps: compare the arrays
        with np.load(a) as x, np.load(b) as y:
            return set(x.files) == set(y.files) and all(np.array_equal(x[k], y[k]) for k in x.files)
    return a.read_bytes() == b.read_bytes()


def same_mesh_in_single_precision(a: Path, b: Path) -> bool:
    """The same faces, and the same vertices once rounded to single precision."""
    x, y = trimesh.load_mesh(a, process=False), trimesh.load_mesh(b, process=False)
    return (np.array_equal(x.faces, y.faces)
            and np.array_equal(np.asarray(x.vertices, dtype=np.float32), np.asarray(y.vertices, dtype=np.float32)))


def produced(root: Path) -> dict:
    """{relative path: path} of every file a run wrote, programs and inputs left out."""
    programs = {"run_fixed_start.py", "spectralmesh.py", "spectralmesh_dipolar_modes.py",
                "spectralmesh_v12.py", "spectralmesh_dipolar_modes_v2_19.py"}
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*")
            if p.is_file() and p.name not in programs
            and not {"meshtools", "_Input_Meshes", "__pycache__"} & set(p.relative_to(root).parts)}


# =============================================================================
# Part 2: spectralmesh.py against v12
# =============================================================================

# (title, meshes placed in _Input_Meshes, [(tool, arguments), ...])
DECOMPOSER_SCENARIOS = [
    ("first run, fewer modes (cache), more modes (recompute)", [], [
        ("spectralmesh", ["MESHES/folded_small.stl", "--no-visualize"]),
        ("spectralmesh", ["MESHES/folded_small.stl", "--no-visualize", "--modes", "6"]),
        ("spectralmesh", ["MESHES/folded_small.stl", "--no-visualize", "--modes", "16"]),
    ]),
    ("--dipolar-modes; .ply and .obj input; two components", [], [
        ("spectralmesh", ["MESHES/ellipsoid.stl", "--no-visualize", "--dipolar-modes"]),
        ("spectralmesh", ["MESHES/folded_large.ply", "--no-visualize", "--dipolar-modes"]),
        ("spectralmesh", ["MESHES/two_parts.obj", "--no-visualize", "--modes", "8"]),
    ]),
    ("batch", ["ellipsoid.stl", "folded_small.stl", "two_parts.obj"], [
        ("spectralmesh", ["--no-visualize", "--modes", "5"]),
    ]),
]
# v12 walks _Input_Meshes in the order the system lists it; spectralmesh.py
# sorts. The console text of a batch run is compared without regard to line order.
ANY_ORDER = {"batch"}


def check_decomposer(work: Path, meshes: Path) -> bool:
    print("\nPART 2: spectralmesh.py AGAINST v12")
    ok = True
    for number, (title, inbox, steps) in enumerate(DECOMPOSER_SCENARIOS, start=1):
        roots, consoles = {}, {}
        for which in ("legacy", "new"):
            roots[which]    = work / f"decomposer_{number}" / which
            consoles[which] = run_steps(roots[which], which == "legacy", inbox, steps, meshes)
        old, new = produced(roots["legacy"]), produced(roots["new"])

        problems  = [f"only in {w}: {n}" for w, names in (("v12", old.keys() - new.keys()), ("1.2", new.keys() - old.keys()))
                     for n in sorted(names)]
        common    = sorted(old.keys() & new.keys())
        cleaned   = [n for n in common if n.endswith("_clean.ply")]
        compared  = [n for n in common if Path(n).name != "mesh.version" and n not in cleaned]
        problems += [f"differs: {n}" for n in compared if not same_file(old[n], new[n])]
        problems += [f"not the same mesh: {n}" for n in cleaned if not same_mesh_in_single_precision(old[n], new[n])]

        a, b = consoles["legacy"].split("\n"), consoles["new"].split("\n")
        if title in ANY_ORDER:
            a, b = sorted(a), sorted(b)
        if a != b:
            line = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            problems.append(f"console differs at line {line + 1}:\n      v12: {a[line] if line < len(a) else '(end)'}"
                            f"\n      1.2: {b[line] if line < len(b) else '(end)'}")
        if problems:
            ok = False
            print(f"  FAIL  {title}")
            for problem in problems:
                print(f"        {problem}")
        else:
            print(f"  ok    {title}: {len(compared)} output files identical, {len(cleaned)} cleaned "
                  f"mesh{'es' if len(cleaned) != 1 else ''} the same in single precision, "
                  f"{len(b) - 1} console lines identical" + (" (in any order)" if title in ANY_ORDER else ""))
    return ok


# =============================================================================
# Part 3: spectralmesh_dipolar_modes.py against v2.19
# =============================================================================

DIPOLAR_STEPS = [
    ("dipolar", ["MESHES/folded_small.stl", "--no-visualize"]),
    ("dipolar", ["MESHES/folded_large.ply", "--no-visualize", "--spectral-gap"]),
    ("dipolar", ["MESHES/two_parts.obj", "--no-visualize", "--verbose"]),
    ("dipolar", ["--no-visualize"]),                                   # batch
]
DIPOLAR_INBOX = ["ellipsoid.stl", "folded_odd.stl"]

TOLERANCE = 1e-9          # the tables hold ten significant digits


def read_table(path: Path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE * max(abs(a), abs(b), 1.0)


def selected_angles(console: str) -> dict:
    """{(mesh stem, 'surface' or 'hull'): (theta* in degrees, criterion)} as printed by a run."""
    found, stem = {}, None
    for line in console.split("\n"):
        started = re.match(r"Processing: (\S+)", line)
        if started:
            stem = Path(started.group(1)).stem
        chosen = re.match(r"\[(surface|hull)\]\s+Selected θ\* = ([\d.]+)°\s+\[(arc-midpoint|spectral-gap)", line)
        if chosen:
            found[stem, chosen.group(1)] = (float(chosen.group(2)), chosen.group(3))
    return found


def angle_between(a: float, b: float) -> float:
    """
    Distance in degrees between two values of theta. theta is defined modulo
    180 degrees, and reversing e3 or e4 turns it into 180 - theta, so b and
    -b stand for the same mode.
    """
    circular = lambda x: min(x % 180.0, 180.0 - x % 180.0)
    return min(circular(a - b), circular(a + b))


def compare_dipolar_results(stem: str, old_dir: Path, reversed_dir: Path, new_dir: Path,
                            theta_old: dict, theta_new: dict):
    """
    Compare the two tables one mesh gets from v2.19 (`old_dir`; `reversed_dir`
    with e4 reversed) and from the new program (`new_dir`). Returns the list of
    problems and the lines that report direction 3.
    """
    problems, report = [], []
    old = read_table(old_dir / f"{stem}_gyrification.csv")
    rev = read_table(reversed_dir / f"{stem}_gyrification.csv")
    new = read_table(new_dir / f"{stem}_gyrification.csv")
    number = lambda row, key: float(row[key])

    # Whole-mesh entries
    for key in ("area_surface", "area_hull", "g_global", "g_global_pow_1p5"):
        if any(n[key] != o[key] for n, o in zip(new, old)):
            problems.append(f"{key} differs")

    same_mode = {}        # (direction, side) -> the mode is the one v2.19 computed
    for i in range(3):
        o, r, n = old[i], rev[i], new[i]
        for side in ("surface", "hull"):
            lam_old, lam_rev, lam_new = (number(x, f"lambda_{side}") for x in (o, r, n))
            if i < 2:
                same_mode[i, side] = True
                if not (n[f"lambda_{side}"] == o[f"lambda_{side}"] == r[f"lambda_{side}"]):
                    problems.append(f"direction {i + 1}, {side}: eigenvalue differs")
            else:
                low, high = min(lam_old, lam_rev), max(lam_old, lam_rev)
                (angle_old, criterion), (angle_new, _) = theta_old[stem, side], theta_new[stem, side]
                moved = angle_between(angle_new, angle_old)
                same_mode[i, side] = criterion == "spectral-gap"
                if criterion == "spectral-gap":
                    verdict = "equal" if close(lam_new, lam_old) and close(low, high) else "DIFFERENT"
                    report.append(f"direction 3, {side:<8} spectral gap: λ = {lam_old:.9f} in v2.19, "
                                  f"{lam_new:.9f} in 1.2   {verdict}")
                elif close(low, high):          # arc with an odd number of samples
                    verdict = "within 0.25°" if moved <= 0.25 + 1e-9 else "TOO FAR"
                    report.append(f"direction 3, {side:<8} v2.19: θ* = {angle_old:g}°, λ = {lam_old:.9f} for either sign "
                                  f"of e4; 1.2: θ* = {angle_new:.3f}°, λ = {lam_new:.9f}   "
                                  f"θ* moved by {moved:.3f}°: {verdict}")
                else:                           # arc with an even number of samples
                    inside  = low * (1 - TOLERANCE) <= lam_new <= high * (1 + TOLERANCE)
                    verdict = "between" if inside and moved <= 0.5 + 1e-9 else "NOT BETWEEN"
                    report.append(f"direction 3, {side:<8} v2.19: λ = {low:.9f} or {high:.9f}; "
                                  f"1.2: θ* = {angle_new:.3f}°, λ = {lam_new:.9f}   {verdict}")
                if verdict.isupper():
                    problems.append(f"direction 3, {side}: {verdict.lower()}")

            # Length convention, then and now
            if not close(number(n, f"wavelength_{side}"), 2.0 * math.pi * math.sqrt(2.0 / lam_new)):
                problems.append(f"direction {i + 1}, {side}: wavelength is not 2*pi*sqrt(2/lambda)")
            if not close(number(o, f"wavelength_{side}"), 2.0 * math.sqrt(2.0 / lam_old)):
                problems.append(f"direction {i + 1}, {side}: legacy wavelength is not 2*sqrt(2/lambda)")

            # Dipole axis: unit vector whose largest component is positive
            axis = np.array([number(n, f"axis_{side}_{c}") for c in "xyz"])
            if axis[np.argmax(np.abs(axis))] <= 0 or not close(float(np.linalg.norm(axis)), 1.0):
                problems.append(f"direction {i + 1}, {side}: axis is not oriented")

        for row, name in ((n, "1.2"), (o, "v2.19")):
            ratio = math.sqrt(number(row, "lambda_hull") / number(row, "lambda_surface"))
            if not close(number(row, "g_dir"), ratio):
                problems.append(f"direction {i + 1}: g_dir of {name} is not sqrt(lambda_hull/lambda_surface)")

        # Where the mode itself is unchanged, so are g_dir, the alignment and, up to sign, the axes
        if same_mode[i, "surface"] and same_mode[i, "hull"]:
            for key in ("g_dir", "axis_alignment"):
                if not close(number(n, key), number(o, key)):
                    problems.append(f"direction {i + 1}: {key} differs")
            for side in ("surface", "hull"):
                a_new = np.array([number(n, f"axis_{side}_{c}") for c in "xyz"])
                a_old = np.array([number(o, f"axis_{side}_{c}") for c in "xyz"])
                if min(np.abs(a_new - a_old).max(), np.abs(a_new + a_old).max()) > TOLERANCE:
                    problems.append(f"direction {i + 1}, {side}: axis differs by more than its sign")

    product = math.prod(number(row, "g_dir") for row in new)
    if not close(number(new[0], "g_dir_product"), product):
        problems.append("g_dir_product is not the product of the three g_dir")

    # The saved modes of the surface: equal to those of v2.19 up to sign
    load = lambda folder: np.loadtxt(folder / f"{stem}_dipolar.csv", delimiter=",", skiprows=1)[:, 1:]
    modes_old, modes_new = load(old_dir), load(new_dir)
    if modes_old.shape != modes_new.shape:
        problems.append("the tables of modes have different shapes")
    else:
        for j in range(modes_new.shape[1]):
            a, b = modes_new[:, j], modes_old[:, j]
            if j < 2:
                if not (np.array_equal(a, b) or np.array_equal(a, -b)):
                    problems.append(f"mode {j + 1} differs from v2.19 by more than its sign")
            elif same_mode[2, "surface"] and min(np.abs(a - b).max(), np.abs(a + b).max()) > TOLERANCE:
                problems.append("mode 3 differs from v2.19 by more than its sign")
    return problems, report


def check_dipolar(work: Path, meshes: Path) -> bool:
    print("\nPART 3: spectralmesh_dipolar_modes.py AGAINST v2.19")
    roots = {"v2.19": work / "dipolar" / "legacy",
             "v2.19, e4 reversed": work / "dipolar" / "legacy_e4_reversed",
             "1.2": work / "dipolar" / "new"}
    theta_old = selected_angles(run_steps(roots["v2.19"], True, DIPOLAR_INBOX, DIPOLAR_STEPS, meshes))
    run_steps(roots["v2.19, e4 reversed"], True, DIPOLAR_INBOX, DIPOLAR_STEPS, meshes, reverse_e4=True)
    theta_new = selected_angles(run_steps(roots["1.2"], False, DIPOLAR_INBOX, DIPOLAR_STEPS, meshes))

    ok = True
    stems = sorted(p.name for p in roots["1.2"].iterdir()
                   if p.is_dir() and p.name not in ("meshtools", "_Input_Meshes", "__pycache__"))
    for stem in stems:
        problems, report = compare_dipolar_results(stem, *(roots[k] / stem for k in roots), theta_old, theta_new)
        print(f"  {'FAIL' if problems else 'ok  '}  {stem}")
        for line in report:
            print(f"          {line}")
        for problem in problems:
            ok = False
            print(f"          PROBLEM: {problem}")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Compare meshtools with the legacy codes")
    parser.add_argument("--keep", action="store_true", help="keep the working folder and print where it is")
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="meshtools_check_")).resolve()
    try:
        make_test_meshes(work / "meshes")
        results = [check_source(),
                   check_decomposer(work, work / "meshes"),
                   check_dipolar(work, work / "meshes")]
    finally:
        if args.keep:
            print(f"\nWorking folder kept: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)

    print("\nALL CHECKS PASSED" if all(results) else "\nSOME CHECKS FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
