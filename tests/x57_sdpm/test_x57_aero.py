"""
This file aims at reproducing the rectangular wing of the X-57 prototype
without the propeller, using SDPM.

The clean-wing results are compared with the blown-wing results obtained
using the BEMT-SDPM coupling.

References:
- Sheridan, C. N., Pham, D. D., & Whiteside, S. (2021).
Evaluation of VSPAERO analysis capabilities for conceptual design of aircraft
with propeller-blown wings. AIAA Aviation 2021 Forum (p. 2510).
"""

import sdpm
import numpy as np
import os

from sdpm.gmsh import MeshLoader


# Wing geometry and freestream conditions.
span = 3.048
chord_ref = 0.7141
area = span * chord_ref
vinf = 29.838
rho = 1.225
mach = 0.087674
isSym = False

# Angles of attack.
aoas_vect = np.array([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0])
lift = []
drag = []

# Mesh.
thisdir = os.path.dirname(os.path.abspath(__file__))
mesh_file = os.path.join(thisdir, 'geometry', 'rectangularwingwithhighliftpropeller.msh')

for aoa in aoas_vect:

    # Initialize SDPM.
    mesh = MeshLoader(mesh_file).run()
    problem = sdpm.Problem(mesh)
    problem.setGeometry(area, chord_ref, 0.0, 0.0, 0.0, isSym)
    problem.setFreestream(np.deg2rad(aoa), 0.0, mach)

    wing = sdpm.Body(mesh, 'Wing')
    wing.addWake('wTe', chord_ref, 30)
    wing.initialize(1, 1)
    problem.addBody(wing)

    solver = sdpm.Solver(problem, vrb=1)
    solver.update()

    # Run aerodynamic analysis without propeller-induced velocity.
    solver.run()

    # Aerodynamic coefficients.
    CL = solver.getLiftCoeff()
    CDi = solver.getDragCoeff()

    # Aerodynamic forces.
    qS = 0.5 * rho * vinf**2 * area
    L = CL * qS
    D = CDi * qS

    print('\n--- SDPM X-57 clean-wing results ---')
    print('AoA (deg) =', aoa)
    print('Wing area (m²) =', area)
    print('CL =', CL)
    print('CDi =', CDi)
    print('Lift (N) =', L)
    print('Induced drag (N) =', D)

    lift.append(L)
    drag.append(D)

    print('CL SDPM:', solver.getLiftCoeff())
    print('CD SDPM:', solver.getDragCoeff())

# Save results.
datas_matrix = np.zeros((len(aoas_vect), 3))
datas_matrix[:, 0] = aoas_vect
datas_matrix[:, 1] = np.array(lift)
datas_matrix[:, 2] = np.array(drag)

results_dir = os.path.join(thisdir, 'Results')
os.makedirs(results_dir, exist_ok=True)

np.savetxt(os.path.join(results_dir, 'datas_clean_wing.txt'), datas_matrix,
           header='AoA (deg)    Lift (N)    Drag (N)')