"""One-way BEMT/Conway wake coupling to SDPM, for one or more propellers.

Coordinates are global (x, y, z), in metres.
"""

import numpy as np
from aeroprop.propulsion.bemt import run_bemt


def run_bemt_sdpm_solver(solver, bemt_cfg, prop_centers, rotation_sign=1.0, run_solver=True):
    """Apply prescribed propeller wakes to an initialized SDPM solver.
    """
    prop_centers = np.asarray(prop_centers, dtype=float)
    if prop_centers.ndim != 2 or prop_centers.shape[1] != 3:
        raise ValueError('prop_centers must have shape (n_propellers, 3)')
    if len(bemt_cfg) != len(prop_centers):
        raise ValueError('Number of BEMT configurations must match number of propellers')
    if len(prop_centers) == 0:
        raise ValueError('At least one propeller is required')

    n_propellers = len(prop_centers)
    if np.isscalar(rotation_sign):
        rotation_sign = np.full(n_propellers, rotation_sign, dtype=float)
    else:
        rotation_sign = np.asarray(rotation_sign, dtype=float)
    if rotation_sign.shape != (n_propellers,) or not np.all(np.isin(rotation_sign, [-1.0, 1.0])):
        raise ValueError('rotation_sign must be +1 or -1, or one +/-1 sign per propeller')

    centers = np.asarray(solver.getPanelCentersFlat(), dtype=float).reshape(-1, 3)
    induced = np.zeros_like(centers)
    thrust_total = 0.0
    power_total = 0.0
    vinf = float(bemt_cfg[0]['freestream']['vinf'])
    if vinf <= 0 or not np.isfinite(vinf):
        raise ValueError('BEMT freestream speed must be positive and finite')

    for i, prop_center in enumerate(prop_centers):
        cfg = bemt_cfg[i]
        if not np.isclose(float(cfg['freestream']['vinf']), vinf):
            raise ValueError('All propellers must use the same freestream velocity')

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

        induced_prop = np.column_stack((
            va,
            vr * er_y - rotation_sign[i] * vu * er_z,
            vr * er_z + rotation_sign[i] * vu * er_y
        ))

        prop_radius = float(cfg['geometry']['radius_tip'])
        mask = (relative[:, 0] > 0.0) & (radius <= prop_radius)
        induced_prop[~mask] = 0.0
        print(f'Propeller {i + 1}: panels inside slipstream: {np.count_nonzero(mask)} / {len(mask)}')

        induced += induced_prop
        thrust_total += float(thrust)
        power_total += float(power)

    if not np.all(np.isfinite(induced)):
        raise ValueError('BEMT returned non finite induced velocities')

    solver.setPropellerVelocity((induced / vinf).ravel().tolist())
    results = {
        'panel_centers': centers,
        'propeller_velocity': induced,
        'thrust': thrust_total,
        'power': power_total,
    }

    if run_solver:
        solver.run()
        results['cp'] = np.asarray(solver.getPressure(), dtype=float)
        results['CL'] = float(solver.getLiftCoeff())
        results['CDi'] = float(solver.getDragCoeff())

    return results
