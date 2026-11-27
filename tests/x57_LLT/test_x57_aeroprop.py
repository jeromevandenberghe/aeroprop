"""
This file aims at reproducing a rectangular propeller-blown wing of the X-57 prototype.
The setup is composed of one rectangular wing with one propeller at the center.

Our results are compared with a study in which an Actuator Disk model is used
for the propeller, and the Reynolds Averaged Navier Stokes equations are solved
for the aerodynamics, using OVERFLOW.

References:
- Sheridan, C. N., Pham, D. D., & Whiteside, S. (2021).
  Evaluation of VSPAERO analysis capabilities for conceptual design of aircraft
  with propeller-blown wings.
  In AIAA Aviation 2021 Forum (p. 2510).
"""

from aeroprop.polars.neuralfoil import get_bemt_polars, get_liftingline_polars
from aeroprop.coupling.bemt_LLT import run_bemt_LLT
import bemt
import numpy as np
import os


# BEMT setup:
# Geometry
n_blades = 5
R_tip = 0.576 / 2.0
R_hub = 0.1168 / 2.0
collective_pitch = 0.0
n_elements = 50

blade_data = np.loadtxt(os.path.join(os.path.dirname(__file__), 'geometry/x57_midspan_blade_geometry.txt'), skiprows=1)

r_R_vect = np.array(blade_data[:, 0])
radius_vect = r_R_vect * R_tip
chords_vect = np.array(blade_data[:, 1])
twists_vect = np.deg2rad(np.array(blade_data[:, 2]))

# Mesh
r, chord, twist = bemt.generate_bemt_mesh(radius_vect, chords_vect, twists_vect, n_elements=n_elements)

# Get the polars of the MH114 airfoil of the propeller.
aoa_bounds = [-20, 20]
Reynolds_bounds = [20000.0, 500000.0]
n_aoa_vals = 100
n_Re_vals = 100

Re_vect, aoa_vect, cl_matrix, cd_matrix = get_bemt_polars(
    aoa_bounds, Reynolds_bounds, n_aoa_vals, n_Re_vals, None, "mh114",
    xtr_lower=0.0, xtr_upper=0.0
)

# Freestream
vinf = 29.83829
rho = 1.225
nu = 1.46e-5
omega = 4550.0 * 2.0 * np.pi / 60.0

# Wing geometry
span = 3.048
root_chord = 0.7141
twist_wing = -0.23512
nstrips = 50
area = span * root_chord

# Propeller position (wrt leading edge of the wing center).
prop_centers = np.array([
    [-0.259, 0.0, -0.108]
])


# Lifting-line polar
wing_af_file = os.path.join(os.path.dirname(__file__), 'geometry/GNEW5BP93B.dat')
Reynolds_bounds_wing = [500000.0, 3000000.0]

polar_wing = get_liftingline_polars(
    aoa_bounds, Reynolds_bounds_wing, n_aoa_vals, n_Re_vals, wing_af_file, None
)

# Angles of attack
aoas = np.array([-5.0, 0.0, 5.0])

lift = []
drag = []
thrust = []
power = []

for aoa in aoas:

    # BEMT configuration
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
            "vinf_vect": [vinf],
            "Omega_vect": [omega],
            "collective_pitch_vect": [collective_pitch],
            "altitude_vect": [0.0],
        },

        "wake": {
            "method": "ConwayJohnson",
        },

        "polars": {
            "Re_vect": Re_vect.tolist(),
            "alpha_vect": np.deg2rad(aoa_vect).tolist(),
            "cl_matrix": cl_matrix.T.ravel(order="C").tolist(),
            "cd_matrix": cd_matrix.T.ravel(order="C").tolist(),
        },

        "freestream": {
            "vinf": vinf,
            "altitude": 0.0,
            "Omega": omega,
            "aoa": np.deg2rad(aoa),
        },

        "solver": {
            "max_iter": 1000,
            "tol": 1e-6,
        },
    }

    # Run the BEMT-LLT coupling.
    dico = run_bemt_LLT(
        pycfg,
        prop_centers,
        aoa,
        span,
        root_chord,
        twist_wing,
        nstrips,
        polar_wing,
        nu
    )

    qS = 0.5 * rho * vinf**2 * area

    L = dico["CL"] * qS
    D = dico["CDi"] * qS

    print("\n--- X-57 one-propeller BEMT-LLT results ---")
    print("Angle of attack =", aoa, "deg")
    print("CL =", dico["CL"])
    print("CDi =", dico["CDi"])
    print("Lift =", L, "N")
    print("Streamwise wing force =", D, "N")
    print("Thrust =", dico["thrust"], "N")
    print("Power =", dico["power"], "W")

    lift.append(L)
    drag.append(D)
    thrust.append(dico["thrust"])
    power.append(dico["power"])


# Save results.
thisdir = os.path.dirname(os.path.abspath(__file__))

datas_matrix = np.zeros((len(aoas), 5))
datas_matrix[:, 0] = aoas
datas_matrix[:, 1] = np.array(lift)
datas_matrix[:, 2] = np.array(drag)
datas_matrix[:, 3] = np.array(thrust)
datas_matrix[:, 4] = np.array(power)

results_dir = os.path.join(thisdir, "Results")
os.makedirs(results_dir, exist_ok=True)

np.savetxt(
    os.path.join(results_dir, "datas_blown_wing_LLT.txt"),
    datas_matrix,
    header="AoA (deg)    Lift (N)    Streamwise force (N)    Thrust (N)    Power (W)"
)