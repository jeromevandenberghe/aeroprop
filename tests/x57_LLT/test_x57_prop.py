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
import numpy as np
import os

# BEMT setup:
# Geometry
n_blades = 5
R_tip = 0.576 / 2.0
R_hub = 0.1168 / 2.0
collective_pitch = 0.0
n_elements = 200

blade_data = np.loadtxt(os.path.join(os.path.dirname(__file__),'geometry/blade_geometry.txt'), skiprows = 1)
r_R_vect = np.array(blade_data[:, 0])
radius_vect = r_R_vect * R_tip
chords_vect = np.array(blade_data[:, 1])
twists_vect = np.deg2rad(np.array(blade_data[:, 2]))

# Mesh
r, chord, twist = bemt.generate_bemt_mesh(radius_vect, chords_vect, twists_vect, n_elements=n_elements)

# Get the polars of the mh114 airfoil of the propeller:
aoa_bounds = [-20, 20]
Reynolds_bounds = [20000.0, 300000.0]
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

# Wake evaluation grid
nx = 150
nr = 100
x_vect = np.linspace(-R_tip, 5.0 * R_tip, nx)
r_vect = np.linspace(0.0, 1.5 * R_tip, nr)
X, R = np.meshgrid(x_vect, r_vect)
coordinates = np.column_stack((X.ravel(), R.ravel(), np.zeros(X.size)))

# Run the bemt:
va, vr, vu, thrust, power = run_bemt(pycfg, coordinates, True)
va = va.reshape(R.shape)
vr = vr.reshape(R.shape)
vu = vu.reshape(R.shape)