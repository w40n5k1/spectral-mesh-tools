# Mirror mesh v.1
# by Bruno Mota - metaBIO lab

import argparse
from pathlib import Path

import numpy as np
import trimesh


def mirror_mesh(input_path: Path, output_path: Path) -> Path:
    """
    Load a mesh, mirror across the YZ plane (x → -x), and write it out.

    Parameters
    ----------
    input_path : Path
        Path to the original mesh (.stl, .ply, .obj, etc.)
    output_path : Path
        Path where the mirrored mesh will be written (same format).

    Returns
    -------
    Path
        The path to the mirrored mesh file.
    """
    # Load without automatic repairs
    mesh = trimesh.load(input_path, process=False)
    # If a Scene object is returned, concatenate all geometry into one mesh
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(mesh.dump())

    # Mirror the x-coordinate of each vertex
    mirrored = mesh.copy()
    mirrored.vertices = mirrored.vertices.copy()
    mirrored.vertices[:, 0] *= -1

    # Export to disk
    mirrored.export(str(output_path))
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Mirror a mesh across the YZ plane (x → -x)."
    )
    parser.add_argument(
        "input_mesh",
        type=Path,
        help="Path to the input mesh (.stl, .ply, .obj, etc.)",
    )
    args = parser.parse_args()

    input_path = args.input_mesh
    if not input_path.exists():
        parser.error(f"File not found: {input_path}")

    # Build output filename: <stem>_mirror<suffix>
    output_path = input_path.with_name(f"{input_path.stem}_mirror{input_path.suffix}")

    result = mirror_mesh(input_path, output_path)
    print(f"Mirrored mesh written to: {result}")


if __name__ == "__main__":
    main()
