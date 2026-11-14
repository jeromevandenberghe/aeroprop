"""One-way coupling of BEMT's prescribed Conway wake with steady SDPM.

The propeller axis must coincide with global +x, as assumed in BEMT's
wake model. All input coordinates are expressed in metres.
"""

import numpy as np
from sdpm.api.core import init_sdpm
from aeroprop.propulsion.bemt import run_bemt


def run_bemt_sdpm(sdpm_cfg, bemt_cfg, prop_center, rotation_sign=1.0):
    """Return SDPM results for a wing immersed in a prescribed propeller wake.

    Parameters
    ----------
    sdpm_cfg : dict
        Standard SDPM configuration; only steady Solver is supported.
    bemt_cfg : dict
        BEMT configuration, with the same physical freestream speed as SDPM.
    prop_center : (3,) sequence
        Propeller disk center in global wing coordinates, metres.
    rotation_sign : +1 or -1
        Sign of the azimuthal velocity for the selected propeller rotation.
    """
    if sdpm_cfg.get('unsteady', {}).get('num_motions', 0):
        raise ValueError('BEMT-SDPM coupling currently supports steady runs only')
    if sdpm_cfg.get('unsteady', {}).get('dcp_file'):
        raise ValueError('Transonic-corrected SDPM is not supported by this coupling')
    if rotation_sign not in (-1, 1):
        raise ValueError('rotation_sign must be -1 or +1')
    vinf = float(bemt_cfg['freestream']['vinf'])
    if vinf <= 0:
        raise ValueError('BEMT freestream speed must be positive')

    sdpm_data = init_sdpm(sdpm_cfg)
    solver = sdpm_data['solver']
    solver.update()

    centers = np.asarray(solver.getPanelCentersFlat(), dtype=float).reshape(-1, 3)
    relative = centers - np.asarray(prop_center, dtype=float).reshape(1, 3)
    va, vr, vu = run_bemt(bemt_cfg, relative)
    va, vr, vu = (np.asarray(v, dtype=float).ravel() for v in (va, vr, vu))
    radius = np.hypot(relative[:, 1], relative[:, 2])
    er_y = np.divide(relative[:, 1], radius, out=np.zeros_like(radius), where=radius > 0)
    er_z = np.divide(relative[:, 2], radius, out=np.zeros_like(radius), where=radius > 0)
    induced = np.column_stack((va, vr * er_y - rotation_sign * vu * er_z, vr * er_z + rotation_sign * vu * er_y))

    solver.setPropellerVelocity((induced / vinf).ravel().tolist())
    solver.run()
    return {
        'sdpm': sdpm_data,
        'panel_centers': centers,
        'propeller_velocity': induced,
        'cp': np.asarray(solver.getPressure(), dtype=float),
        'CL': float(solver.getLiftCoeff()),
        'CD': float(solver.getDragCoeff()),
    }
