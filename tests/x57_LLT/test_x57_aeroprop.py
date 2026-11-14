"""
This file aims at reproducing a rectangular propeller-blown wing of the x-57 prototype. 
The setup is composed of one rectangular wing with one prop at the center. 
Our results are compared with a study in which an Actuator Disk model is used for the propeller, 
and the Reynolds Averaged Navier Stokes equations are solved for the aerodynamics, using Overflow. 

References:
-Sheridan, C. N., Pham, D. D., & Whiteside, S. (2021). 
Evaluation of VSPAERO analysis capabilities for conceptual design of aircraft with propeller-blown wings. 
In AIAA Aviation 2021 Forum (p. 2510).
"""

from aeroprop.polars.neuralfoil import get_bemt_polars, get_liftingline_polars
import bemt
from aeroprop.propulsion.bemt import run_bemt
from aeroprop.coupling.solver import run_bemt_LLT
import numpy as np
import os

# BEMT setup:
# Geometry
n_blades = 5
R_tip = 0.576 / 2.0
R_hub = 0.1168 / 2.0
collective_pitch = 0.0
n_elements = 50

blade_data = np.loadtxt(os.path.join(os.path.dirname(__file__),'geometry/x57_midspan_blade_geometry.txt'), skiprows = 1)
r_R_vect = np.array(blade_data[:, 0])
radius_vect = r_R_vect * R_tip
chords_vect = np.array(blade_data[:, 1])
twists_vect = np.deg2rad(np.array(blade_data[:, 2]))

# Mesh
r, chord, twist = bemt.generate_bemt_mesh(radius_vect, chords_vect, twists_vect, n_elements=n_elements)

# Get the polars of the mh114 airfoil of the propeller:
aoa_bounds = [-20, 20]
Reynolds_bounds = [20000.0, 500000.0]
n_aoa_vals = 100
n_Re_vals = 100
Re_vect, aoa_vect, cl_matrix, cd_matrix = get_bemt_polars(aoa_bounds, Reynolds_bounds, n_aoa_vals, n_Re_vals, None, "mh114", xtr_lower=0.0, xtr_upper=0.0)

# Configuration
pycfg = {
    "geometry": {
        "radius_vect": r.tolist(),
        "chords_vect": chord.tolist(),
        "twists_vect": twist.tolist(),
        "radius_hub": R_hub,
        "radius_tip": R_tip,
        "collective_pitch": collective_pitch,
        "n_elements": n_elements,
        "n_blades": n_blades,
    },

    "performance_map": {
    "vinf_vect": [29.83829],
    "Omega_vect": [4550.0 * 2.0 * np.pi / 60.0],
    "collective_pitch_vect": [0.0],
    "altitude_vect": [0.0],
    },
    
    "wake": {
    "method": "ConwayBemt",
    },

    "polars": {
    "Re_vect": Re_vect.tolist(),
    "alpha_vect": np.deg2rad(aoa_vect).tolist(),
    "cl_matrix": cl_matrix.T.ravel(order="C").tolist(),
    "cd_matrix": cd_matrix.T.ravel(order="C").tolist(),
    },

    "freestream": {
        "vinf": 29.83829,
        "altitude": 0.0,
        "Omega": 4550.0 * 2.0 * np.pi / 60.0,
        "aoa": 0.0,
    },

    "solver": {
        "max_iter": 1000,
        "tol": 1e-6,
    },
}

# Lifting line setup:
# Get the polars of the gnews5bp93b of the wing:
wing_af_file = os.path.join(os.path.dirname(__file__),'geometry/GNEW5BP93B.dat')
Reynolds_bounds = np.array([500000.0, 3000000.0])
polar_wing = get_liftingline_polars(aoa_bounds, Reynolds_bounds, n_aoa_vals, n_Re_vals, wing_af_file, None)

# Run the coupling:
dico = run_bemt_LLT(pycfg, np.array([0.259, 0.0, 0.108]), 0.0, 3.048, 0.7141, 0.0, 50, polar_wing, 1.46e-5)

print("L = ", dico['CL'] * 0.5 * 1.225 * 29.83829**2 * 3.048 * 0.7141)
print("D_i = ", dico['CDi'] * 0.5 * 1.225 * 29.83829**2 * 3.048 * 0.7141)



