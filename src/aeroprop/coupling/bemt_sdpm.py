"""One-way coupling of prescribed BEMT/Conway propeller wakes to a ready SDPM solver.

Coordinates are global (x, y, z), in metres. The propeller axes are +x.
BEMT outputs are assumed to be induced velocity components in m/s.
"""

import numpy as np
from aeroprop.propulsion.bemt import run_bemt


def run_bemt_sdpm_solver(solver, bemt_cfg, prop_centers, rotation_sign=1.0):
    """Apply propeller wakes to an initialized SDPM solver, then run SDPM.

    Call solver.update() before this function, as in the working clean-wing test.
    """
    if rotation_sign not in (-1, 1):
        raise ValueError('rotation_sign must be +1 or -1')

    prop_centers = np.asarray(prop_centers, dtype=float)
    if prop_centers.ndim != 2 or prop_centers.shape[1] != 3:
        raise ValueError('prop_centers must have shape (n_propellers, 3)')
    if len(bemt_cfg) != len(prop_centers):
        raise ValueError('Number of BEMT configurations must match number of propellers')

    centers = np.asarray(solver.getPanelCentersFlat(), dtype=float).reshape(-1, 3)
    induced = np.zeros_like(centers)
    thrust_total = 0.0
    power_total = 0.0

    for i, prop_center in enumerate(prop_centers):

        cfg = bemt_cfg[i]
        vinf = float(cfg['freestream']['vinf'])
        if vinf <= 0:
            raise ValueError('BEMT freestream speed must be positive')

        relative = centers - prop_center[None, :]

        va, vr, vu, thrust, power = run_bemt(cfg, relative)
        va = np.asarray(va, dtype=float).reshape(-1)
        vr = np.asarray(vr, dtype=float).reshape(-1)
        vu = np.asarray(vu, dtype=float).reshape(-1)
        if any(len(v) != len(centers) for v in (va, vr, vu)):
            raise ValueError('BEMT returned velocity arrays of incorrect length')

        radius = np.hypot(relative[:, 1], relative[:, 2])
        er_y = np.divide(relative[:, 1], radius, out=np.zeros_like(radius), where=radius > 0)
        er_z = np.divide(relative[:, 2], radius, out=np.zeros_like(radius), where=radius > 0)

        # Cylindrical components (axial, radial, azimuthal) -> Cartesian (x, y, z).
        induced_prop = np.column_stack((va, vr * er_y - rotation_sign * vu * er_z, vr * er_z + rotation_sign * vu * er_y))

        # Restrict induced velocities to each downstream propeller slipstream.
        prop_radius = float(cfg['geometry']['radius_tip'])
        mask = (relative[:, 0] > 0.0) & (radius <= prop_radius)
        induced_prop[~mask] = 0.0

        print(f'Propeller {i + 1}: panels inside slipstream: {np.count_nonzero(mask)} / {len(mask)}')

        induced += induced_prop
        thrust_total += float(thrust)
        power_total += float(power)

    if not np.all(np.isfinite(induced)):
        raise ValueError('BEMT returned non-finite induced velocities')

    # The custom SDPM setter expects induced velocities normalized by U_inf.
    vinf = float(bemt_cfg[0]['freestream']['vinf'])
    solver.setPropellerVelocity((induced / vinf).ravel().tolist())
    solver.run()

    return {
        'panel_centers': centers,
        'propeller_velocity': induced,
        'cp': np.asarray(solver.getPressure(), dtype=float),
        'CL': float(solver.getLiftCoeff()),
        'CDi': float(solver.getDragCoeff()),
        'thrust': thrust_total,
        'power': power_total,
    }
