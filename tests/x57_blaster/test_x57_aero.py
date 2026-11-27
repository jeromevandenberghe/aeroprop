"""
This file aims at reproducing the rectangular wing of the X-57 prototype
without the propeller, using SDPM coupled with BLASTER.

References:
- Sheridan, C. N., Pham, D. D., & Whiteside, S. (2021).
Evaluation of VSPAERO analysis capabilities for conceptual design of aircraft
with propeller-blown wings. AIAA Aviation 2021 Forum (p. 2510).
"""

import numpy as np
import os
import blast.blUtils as vutils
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
aoas_vect = np.array([-5., 0., 5.])
lift = []
drag = []

# Mesh.
thisdir = os.path.dirname(os.path.abspath(__file__))
mesh_file = os.path.join(thisdir, 'geometry/rectangularwingwithhighliftpropeller.msh')

for aoa in aoas_vect:

    # SDPM configuration.
    icfg = {
        'options': {'verbosity': 0},
        'io': {'model_file': mesh_file, 'parameters': {}},
        'bodies': [{'tag': 'Wing', 'wakes': [{'te_tag': 'wTe', 'ref_length': chord_ref, 'num_divisions': 30}]}],
        'freestream': {'mach': mach, 'aoa': aoa, 'aos': 0.0},
        'geometry': {'symmetry': isSym, 'area': area, 'length': chord_ref, 'center': [0.0, 0.0, 0.0]}
    }
    smoothTe = False

    vcfg = {
        'Re': Re,
        'Minf': mach,
        'CFL0': 0.0,
        'xtrF': [-1., -1.],

        'bodies': {'wing': {'sections': np.linspace(-1.5, 1.5, 100), 'nPoints': 400, 'span': span, 'sref': area}},
        'genSections': 'slice',

        'interpolator': 'linear',
        # 'rbftype': 'linear',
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

    # Initialize BLASTER.
    coupler, isol, vsol = vutils.initBlast(icfg, vcfg, iSolver='SDPM')

    # Run viscous-inviscid interaction.
    converged = coupler.run(write=True)

    vutils.save(coupler.vsol.bodies, sfx=f'{aoa}')

    bl_solution = {k: np.array(v, dtype=float) for k, v in vsol.bodies[0].sections[len(vsol.bodies[0].sections)//2].getSolutionMap().items()}

    # Aerodynamic coefficients.
    CL = isol.getCl()
    CDp = isol.getCd()
    CDf = vsol.getCdf()
    CD = CDp + CDf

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
    print('oswald factor', e)
    

    # Aerodynamic forces.
    qS = 0.5 * rho * vinf**2 * area
    L = CL * qS
    # D = CD * qS
    D = (CD_3) * qS

    print('\n--- SDPM-BLASTER X-57 clean-wing results ---')
    print('AoA (deg) =', aoa)
    print('Re =', Re)
    print('Converged =', converged)
    print('CL =', CL)
    print('CDf =', CDf)
    print('CD =', CD)
    print('Lift (N) =', L)
    print('Drag (N) =', D)

    lift.append(L)
    drag.append(D)

    # results_dir = os.path.join(thisdir, 'Results')
    # os.path.join(results_dir, 'datas_clean_wing.txt')

    # cpv = np.loadtxt('Cp_viscous.dat', skiprows=1, delimiter=',')
    # cpi = np.loadtxt('Cp_inviscid.dat', skiprows=1, delimiter=',')

# Save results.
datas_matrix = np.zeros((len(aoas_vect), 3))
datas_matrix[:, 0] = aoas_vect
datas_matrix[:, 1] = np.array(lift)
datas_matrix[:, 2] = np.array(drag)

results_dir = os.path.join(thisdir, 'Results')
os.makedirs(results_dir, exist_ok=True)

np.savetxt(os.path.join(results_dir, 'datas_clean_wing.txt'), datas_matrix,
           header='AoA (deg)    Lift (N)    Drag (N)')