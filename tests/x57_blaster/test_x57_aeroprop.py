"""
X-57 rectangular wing with one mid-span propeller: BEMT/Conway + SDPM + BLASTER.

References:
- Sheridan, C. N., Pham, D. D., & Whiteside, S. (2021).
Evaluation of VSPAERO analysis capabilities for conceptual design of aircraft
with propeller-blown wings. AIAA Aviation 2021 Forum (p. 2510).

Run from the aeroprop repository root:
    python3 tests/x57_sdpm/test_x57_bemt_blaster.py
"""

import os
import numpy as np
import bemt

from aeroprop.polars.neuralfoil import get_bemt_polars
from aeroprop.coupling.bemt_blaster import run_bemt_blaster
from aeroprop.aero.sdpm import trefftz_drag


# Wing geometry and freestream conditions.
span = 3.048
chord_ref = 0.7141
area = span * chord_ref
vinf = 29.838
rho = 1.225
nu = 1.46e-5
mach = 0.087674
Re = vinf * chord_ref / nu
isSym = False

# Angles of attack.
aoas_vect = np.array([-5.0, 0.0, 5.0])

lift = []
drag = []
thrust = []
power = []

# Geometry files.
thisdir = os.path.dirname(os.path.abspath(__file__))
geometry_dir = os.path.join(thisdir, 'geometry')
blade_file = os.path.join(geometry_dir, 'x57_midspan_blade_geometry.txt')
mesh_file = os.path.join(geometry_dir, 'rectangularwingwithhighliftpropeller.msh')

# Propeller position.
prop_centers = np.array([[-0.259, 0.0, -0.108]])
rotation_sign = 1.0

# Propeller geometry and operating conditions.
n_blades = 5
radius_tip = 0.576 / 2.0
radius_hub = 0.1168 / 2.0
collective_pitch = 0.0
n_elements = 50
rpm = 4550.0
omega = rpm * 2.0 * np.pi / 60.0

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


for aoa in aoas_vect:

    # BEMT configuration.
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

    bemt_cfg = [bemt_cfg_1]

    # SDPM configuration.
    icfg = {
        'options': {'verbosity': 0},
        'io': {'model_file': mesh_file, 'parameters': {}},
        'bodies': [{'tag': 'Wing', 'wakes': [{'te_tag': 'wTe', 'ref_length': chord_ref, 'num_divisions': 30}]}],
        'freestream': {'mach': mach, 'aoa': aoa, 'aos': 0.0},
        'geometry': {'symmetry': isSym, 'area': area, 'length': chord_ref, 'center': [0.0, 0.0, 0.0]}
    }

    # BLASTER configuration.
    vcfg = {
        'Re': Re,
        'Minf': mach,
        'CFL0': 0.0,
        'xtrF': [-1., -1.],

        'bodies': {
            'wing': {
                'sections': np.linspace(-1.5, 1.5, 100),
                'nPoints': 400,
                'span': span,
                'sref': area,
            }
        },

        'genSections': 'slice',

        'interpolator': 'linear',
        'cosine_spacing': False,
        'smoothing': 1e-8,
        'degree': 0,
        'neighbors': 10,

        'couplIter': 300,
        'couplTol': 1e-4,
        'iterPrint': 1,
        'resetInv': False,
        'smoothTE': True,
        'use_aki': False,

        'filesfx': f'{aoa}',
        'writeSections': [-1.4, 0.0, 1.4],
    }
    # vcfg = {
    #         'Re': Re,
    #         'Minf': mach,
    #         'CFL0': 0.0,
    #         'xtrF': [-1., -1.],
    
    #         'bodies': {
    #             'wing': {
    #                 'sections': np.linspace(-span/2, span/2, 61),
    #                 'span': span,
    #                 'sref': area,
    #             }
    #         },
    
    #         'interpolator': 'Matching',
    
    #         'couplIter': 2000,
    #         'couplTol': 1e-4,
    #         'iterPrint': 1,
    #         'resetInv': False,
    #         'smoothTE': True,
    #         'use_aki': False,
    
    #         'filesfx': f'{aoa}',
    #         'writeSections': [-1.4, 0.0, 1.4],
    #     }

    # Run BEMT-SDPM-BLASTER coupling.
    results, isol, vsol = run_bemt_blaster(icfg, vcfg, bemt_cfg, prop_centers, rotation_sign=rotation_sign, write=True)

    # Aerodynamic coefficients.
    CL = results['CL']
    CDp = results['CDp']
    CDf = results['CDf']
    CD = results['CD']


    trefftz_data = np.asarray(isol.solver.getTrefftzDataFlat()).reshape(-1, 3)
        
    y = trefftz_data[:, 0]
    gamma = trefftz_data[:, 2]
        
    CL_trefftz, CDi_trefftz, e, A = trefftz_drag(y, gamma, span, area)

    CD_sdpm = isol.getCd()
    CDi_trefftz = CDi_trefftz
    CDf = vsol.getCdf()
    Cdt = vsol.getCdt()

    CD_1 = CD_sdpm + CDf
    CD_2 = CDi_trefftz + CDf
    CD_3 = CDi_trefftz + Cdt

    print('SDPM + friction:', CD_1)
    print('Trefftz + friction:', CD_2)
    print('Trefftz + momentum thickness:', CD_3)

    # Aerodynamic forces.
    qS = 0.5 * rho * vinf**2 * area
    L = CL * qS
    D = CD_3 * qS

    # Propeller results.
    T = results['thrust']
    P = results['power']

    print('\n--- BEMT-SDPM-BLASTER X-57 blown-wing results ---')
    print('AoA (deg) =', aoa)
    print('Re =', Re)
    print('Converged =', results['converged'])
    print('CL =', CL)
    print('CDp =', CDp)
    print('CDf =', CDf)
    print('CD =', CD)
    print('Lift (N) =', L)
    print('Drag (N) =', D)
    print('Thrust (N) =', T)
    print('Power (W) =', P)
    print('Panel count =', len(results['panel_centers']))
    print('Maximum induced speed (m/s) =', np.max(np.linalg.norm(results['propeller_velocity'], axis=1)))

    lift.append(L)
    drag.append(D)
    thrust.append(T)
    power.append(P)


# Save results.
datas_matrix = np.zeros((len(aoas_vect), 5))
datas_matrix[:, 0] = aoas_vect
datas_matrix[:, 1] = np.array(lift)
datas_matrix[:, 2] = np.array(drag)
datas_matrix[:, 3] = np.array(thrust)
datas_matrix[:, 4] = np.array(power)

results_dir = os.path.join(thisdir, 'Results')
os.makedirs(results_dir, exist_ok=True)

np.savetxt(
    os.path.join(results_dir, 'datas_blown_wing.txt'),
    datas_matrix,
    header='AoA (deg)    Lift (N)    Drag (N)    Thrust (N)    Power (W)'
)