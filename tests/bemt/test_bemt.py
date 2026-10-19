import numpy as np
import os
import matplotlib.pyplot as plt

import bemt 
from clarkypolarsRe import clarkypolarsRe

# Geometry
n_blades = 3
R_tip = 1.7 / 2.0
R_hub = 0.3 / 2.0
collective_pitch = 0.0
n_elements = 40

blade_data = np.loadtxt(os.path.join(os.path.dirname(__file__),'geometry/blade_geometry.txt'), skiprows = 1)
r_R_vect = np.array(blade_data[:, 0])
radius_vect = r_R_vect * R_tip
chords_vect = np.array(blade_data[:, 1])
twists_vect = np.deg2rad(np.array(blade_data[:, 2]))

# Mesh
r, chord, twist = bemt.generate_bemt_mesh(radius_vect, chords_vect, twists_vect, n_elements=n_elements)

# Polar data
Re_vect, alpha_vect, cl_matrix, cd_matrix = clarkypolarsRe()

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
    "vinf_vect": np.linspace(40.0, 200.0, 60).tolist(),
    "Omega_vect": [2100.0 * 2.0 * np.pi / 60.0],
    "collective_pitch_vect": np.deg2rad([0.0, 10.0, 20.0, 30.0]).tolist(),
    "altitude_vect": [0.0],
    },
    "wake": {
    "method": "ConwayBemt",
    },

    "polars": {
    "Re_vect": Re_vect.tolist(),
    "alpha_vect": alpha_vect.tolist(),
    "cl_matrix": cl_matrix.ravel(order="C").tolist(),
    "cd_matrix": cd_matrix.ravel(order="C").tolist(),
    },

    "freestream": {
        "vinf": 45.0,
        "altitude": 0.0,
        "Omega": 2100.0 * 2.0 * np.pi / 60.0,
        "aoa": 0.0,
    },

    "solver": {
        "max_iter": 1000,
        "tol": 1e-6,
    },
}

cfg = bemt.parse_config(pycfg)

# Driver
driver = bemt.Driver(cfg)
driver.run()

# Wake evaluation grid
nx = 150
nr = 100
x_vect = np.linspace(-R_tip, 5.0 * R_tip, nx)
r_vect = np.linspace(0.0, 1.5 * R_tip, nr)
X, R = np.meshgrid(x_vect, r_vect)
coordinates = np.column_stack((X.ravel(), R.ravel(), np.zeros(X.size)))

# Wake computation
wake = driver.compute_wake(coordinates.ravel().tolist())
va = np.asarray(wake.get_axial_velocity()).reshape(R.shape)
vr = np.asarray(wake.get_radial_velocity()).reshape(R.shape)
vu = np.asarray(wake.get_tangential_velocity()).reshape(R.shape)

# Axial velocity field
plt.figure(figsize=(10, 5))
plt.contourf(X / R_tip, R / R_tip, va, levels=50, cmap="jet")
plt.colorbar(label="Axial induced velocity (m/s)")
plt.axvline(0.0, color="k", linestyle="--")
plt.xlabel("x/R")
plt.ylabel("r/R")
plt.title("Conway - Axial velocity")
plt.tight_layout()

# Radial velocity field
plt.figure(figsize=(10, 5))
plt.contourf(X / R_tip, R / R_tip, vr, levels=50, cmap="jet")
plt.colorbar(label="Radial induced velocity (m/s)")
plt.axvline(0.0, color="k", linestyle="--")
plt.xlabel("x/R")
plt.ylabel("r/R")
plt.title("Conway - Radial velocity")
plt.tight_layout()

# Tangential velocity field
plt.figure(figsize=(10, 5))
plt.contourf(X / R_tip, R / R_tip, vu, levels=50, cmap="jet")
plt.colorbar(label="Tangential induced velocity (m/s)")
plt.axvline(0.0, color="k", linestyle="--")
plt.xlabel("x/R")
plt.ylabel("r/R")
plt.title("Bemt - Tangential velocity")
plt.tight_layout()

plt.show()



