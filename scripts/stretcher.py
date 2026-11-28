#Stretcher!!!
#Stretch your .stl files like a medieval interrogator!
#by Bruno Mota 2025

import sys
import os
import numpy as np
import pyvista as pv

def main():
    if len(sys.argv) != 5:
        print("Usage: py stretcher.py <file.stl> X Y Z")
        sys.exit(1)

    # Parser
    input_file = sys.argv[1]
    try:
        scale_x = float(sys.argv[2])
        scale_y = float(sys.argv[3])
        scale_z = float(sys.argv[4])
    except ValueError:
        print("Error: X, Y, and Z must be numerical")
        sys.exit(1)

    if not os.path.exists(input_file):
        print(f"Error: File '{input_file}' does not exist")
        sys.exit(1)

    
    mesh = pv.read(input_file)
    scaling_factors = np.array([scale_x, scale_y, scale_z])
    mesh.points = mesh.points * scaling_factors

    # Create the output filename.
    base, _ = os.path.splitext(input_file)
    out_file = f"{base}_stretch_{scale_x}_{scale_y}_{scale_z}.stl"
    mesh.save(out_file)
    print(f"Stretched mesh saved to: {out_file}")

if __name__ == "__main__":
    main()