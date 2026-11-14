"""
This file aims at reproducing the rectangular wing of the X-57 prototype
without the propeller.

Our results are compared with a study in which the Reynolds Averaged
Navier Stokes equations are solved for the aerodynamics, using OVERFLOW.

References:
-Sheridan, C. N., Pham, D. D., & Whiteside, S. (2021).
Evaluation of VSPAERO analysis capabilities for conceptual design of aircraft with propeller-blown wings.
In AIAA Aviation 2021 Forum (p. 2510).
"""

from aeroprop.polars.neuralfoil import get_liftingline_polars
from aeroprop.aero.liftingline import LiftingLine, make_wing
import numpy as np
import os

# Lifting line setup:
# Geometry
span = 3.048
root_chord = 0.7141
twist = 0.0
nstrips = 100

# Freestream
vinf = 29.83829
alpha = 0.0
rho = 1.225
nu = 1.46e-5

# Wing mesh
wing, x, z = make_wing(
    y_sec=(0.0, span / 2.0),
    chord_sec=(root_chord, root_chord),
    twist_sec=(twist, twist),
    nstrips=nstrips
)

# Get the polars of the GNEW5BP93B airfoil of the wing:
wing_af_file = os.path.join(os.path.dirname(__file__), 'geometry/GNEW5BP93B.dat')

aoa_bounds = [-20, 20]
Reynolds_bounds = [500000.0, 3000000.0]
n_aoa_vals = 100
n_Re_vals = 100

polar_wing = get_liftingline_polars(aoa_bounds, Reynolds_bounds, n_aoa_vals, n_Re_vals, wing_af_file, None)

# Run the lifting line solver:
lifting = LiftingLine(wing, alpha=alpha, Vinf=vinf, local_speed=True, polar=polar_wing, nu=nu)

G = np.asarray(lifting.run())
F, alpha_eff = lifting.forces(G)

# Aerodynamic coefficients
alpha_rad = np.radians(alpha)
u_inf = np.array([np.cos(alpha_rad), 0.0, np.sin(alpha_rad)])
lift_dir = np.array([-np.sin(alpha_rad), 0.0, np.cos(alpha_rad)])

lift = np.dot(F, lift_dir)
drag = np.dot(F, u_inf)

area = float(np.sum(wing.delta_A))

CL = np.sum(lift) / area
CDi = np.sum(drag) / area

# Aerodynamic forces
L = CL * 0.5 * rho * vinf**2 * area
D = CDi * 0.5 * rho * vinf**2 * area

print("CL = ", CL)
print("CDi = ", CDi)
print("Lift = ", L, "N")
print("Induced drag = ", D, "N")