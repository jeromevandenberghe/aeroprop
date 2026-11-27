"""
One-way BEMT/Conway coupling with SDPM-BLASTER.

The propeller-induced velocity is imposed on SDPM, while BLASTER
performs the viscous-inviscid interaction on the wing.
"""

import numpy as np
import blast.blUtils as vutils

from aeroprop.coupling.bemt_sdpm import run_bemt_sdpm_solver


def run_bemt_blaster(icfg, vcfg, bemt_cfg, prop_centers, rotation_sign=1.0, write=True):
    """
    Run the BEMT-SDPM-BLASTER coupling.

    Parameters
    ----------
    icfg : dict
        SDPM configuration.
    vcfg : dict
        BLASTER configuration.
    bemt_cfg : list
        BEMT configurations for the propellers.
    prop_centers : ndarray
        Propeller positions in metres.
    rotation_sign : float
        Direction of propeller rotation.
    write : bool
        Write BLASTER results.

    Returns
    -------
    dict
        Aerodynamic and propulsive results.
    """


    # Initialize BLASTER using the sdpm interface.
    coupler, isol, vsol = vutils.initBlast(icfg, vcfg, iSolver='SDPM')

    # Initialize SDPM before imposing the propeller velocity.
    isol.solver.update()
    isol.updated = True

    # Calculate the propeller induced velocity and impose it on SDPM.
    prop_results = run_bemt_sdpm_solver(isol.solver, bemt_cfg, prop_centers, rotation_sign=rotation_sign, run_solver=False)

    # Run the viscous-inviscid coupling.
    converged = coupler.run(write=write)

    # Aerodynamic coefficients.
    CL = float(isol.getCl())
    CDp = float(isol.getCd())
    CDf = float(vsol.getCdf())
    CD = CDp + CDf

    # Propeller results.
    thrust = prop_results['thrust']
    power = prop_results['power']

    results = {
        'converged': converged,
        'CL': CL,
        'CDp': CDp,
        'CDf': CDf,
        'CD': CD,
        'thrust': thrust,
        'power': power,
        'panel_centers': prop_results['panel_centers'],
        'propeller_velocity': prop_results['propeller_velocity'],
        'cp': np.asarray(isol.solver.getPressure(), dtype=float),
    }
    

    return results, isol, vsol