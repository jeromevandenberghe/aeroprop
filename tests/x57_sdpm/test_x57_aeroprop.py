"""X-57 rectangular wing with one mid-span propeller: BEMT/Conway + SDPM.

Run from the aeroprop repository root:
    python3 tests/x57_sdpm/test_x57_sdpm_prop.py

The full-wing Gmsh mesh has x=0 at the leading edge and y=0 at mid-span.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import bemt
import sdpm

from sdpm.gmsh import MeshLoader
from aeroprop.polars.neuralfoil import get_bemt_polars
from aeroprop.coupling.bemt_sdpm import run_bemt_sdpm_solver

aoas_vect = np.array([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0])
lift = []
drag = []
thrust = []
power = []
for aoa in aoas_vect:

    # Wing geometry and freestream conditions.
    span = 3.048
    chord_ref = 0.7141
    area = span * chord_ref
    vinf = 29.838
    rho = 1.225
    alpha_deg = aoa
    mach = 0.087674

    # Propeller position.
    # prop_centers = np.array([[-0.259, -1.524, -0.108],
    #                      [-0.259, -0.762, -0.108],
    #                      [-0.259,  0.000, -0.108],
    #                      [-0.259,  0.762, -0.108],
    #                      [-0.259,  1.524, -0.108]])
    prop_centers = np.array([
                             [-0.259, 0.0, -0.108],
                             ])
    rotation_sign = 1.0

    # Propeller geometry and operating conditions.
    n_blades = 5
    radius_tip = 0.576 / 2.0
    radius_hub = 0.1168 / 2.0
    collective_pitch = 0.0
    n_elements = 50
    rpm = 4550.0
    omega = rpm * 2.0 * np.pi / 60.0

    thisdir = os.path.dirname(os.path.abspath(__file__))
    geometry_dir = os.path.join(thisdir, 'geometry')
    blade_file = os.path.join(geometry_dir, 'x57_midspan_blade_geometry.txt')
    mesh_file = os.path.join(geometry_dir, 'rectangularwingwithhighliftpropeller.msh')

    # BEMT mesh.
    blade_data = np.loadtxt(blade_file, skiprows=1)
    radius_vect = np.asarray(blade_data[:, 0]) * radius_tip
    chords_vect = np.asarray(blade_data[:, 1])
    twists_vect = np.deg2rad(np.asarray(blade_data[:, 2]))
    r, chord, twist = bemt.generate_bemt_mesh(radius_vect, chords_vect, twists_vect, n_elements=n_elements)

    # MH114 blade airfoil polars.
    aoa_bounds = [-20, 20]
    Reynolds_bounds = [20000.0, 500000.0]
    n_aoa_vals = 100
    n_Re_vals = 100
    Re_vect, aoa_vect, cl_matrix, cd_matrix = get_bemt_polars(aoa_bounds, Reynolds_bounds, n_aoa_vals, n_Re_vals, None, 'mh114', xtr_lower=0.0, xtr_upper=0.0)

    # Config the bemt of the propellers:
    bemt_cfg_1 = {
        'geometry': {
            'radius_vect': r.tolist(),
            'chords_vect': chord.tolist(),
            'twists_vect': twist.tolist(),
            'radius_hub': radius_hub,
            'radius_tip': radius_tip,
            'collective_pitch': collective_pitch,
            'n_elements': n_elements,
            'n_blades': n_blades,
        },
        'performance_map': {
            'vinf_vect': [vinf],
            'Omega_vect': [omega],
            'collective_pitch_vect': [collective_pitch],
            'altitude_vect': [0.0],
        },
        'wake': {'method': 'ConwayJohnson'},
        'polars': {
            'Re_vect': Re_vect.tolist(),
            'alpha_vect': np.deg2rad(aoa_vect).tolist(),
            'cl_matrix': cl_matrix.T.ravel(order='C').tolist(),
            'cd_matrix': cd_matrix.T.ravel(order='C').tolist(),
        },
        'freestream': {
            'vinf': vinf,
            'altitude': 0.0,
            'Omega': omega,
            'aoa': np.deg2rad(aoa),
        },
        'solver': {'max_iter': 1000, 'tol': 1e-6},
    }

    bemt_cfg_2 = bemt_cfg_1
    bemt_cfg_3 = bemt_cfg_1 
    bemt_cfg_4 = bemt_cfg_1 
    bemt_cfg_5 = bemt_cfg_1
    # bemt_cfg = [bemt_cfg_1, bemt_cfg_2, bemt_cfg_3, bemt_cfg_4, bemt_cfg_5]
    bemt_cfg = [bemt_cfg_1]

    # Initialize SDPM.
    mesh = MeshLoader(mesh_file).run()
    problem = sdpm.Problem(mesh)
    problem.setGeometry(area, chord_ref, 0.0, 0.0, 0.0, False)
    problem.setFreestream(np.deg2rad(alpha_deg), 0.0, mach)

    wing = sdpm.Body(mesh, 'Wing')
    wing.addWake('wTe', chord_ref, 10)
    wing.initialize(1, 1)
    problem.addBody(wing)

    solver = sdpm.Solver(problem, vrb=1)
    solver.update()

    # One-way BEMT-SDPM coupling.
    results = run_bemt_sdpm_solver(solver, bemt_cfg, prop_centers, rotation_sign=rotation_sign)

    qS = 0.5 * rho * vinf**2 * area

    print('\n--- SDPM / BEMT X-57 blown-wing results ---')
    print('Panel count =', len(results['panel_centers']))
    print('Propeller centers (m) =', prop_centers)
    print('Wing area (m²) =', area)
    print('CL =', results['CL'])
    print('CDi =', results['CDi'])
    print('Lift (N) =', results['CL'] * qS)
    print('Induced drag (N) =', results['CDi'] * qS)
    print('Maximum induced speed (m/s) =', np.max(np.linalg.norm(results['propeller_velocity'], axis=1)))

    lift.append(results['CL'] * qS)
    drag.append(results['CDi'] * qS)
    thrust.append(results['thrust'])
    power.append(results['power'])



datas_matrix = np.zeros((len(aoas_vect), 5))
datas_matrix[:, 0] = aoas_vect
datas_matrix[:, 1] = np.array(lift)
datas_matrix[:, 2] = np.array(drag)
datas_matrix[:, 3] = np.array(thrust)
datas_matrix[:, 4] = np.array(power)

results_dir = os.path.join(thisdir, 'Results')
os.makedirs(results_dir, exist_ok=True)
np.savetxt(os.path.join(results_dir, 'datas_blown_wing.txt'), datas_matrix, header='AoA (deg)    Lift (N)    Drag (N)')