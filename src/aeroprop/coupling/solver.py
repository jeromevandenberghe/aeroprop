from aeroprop.aero.liftingline import LiftingLine, make_wing
from aeroprop.propulsion.bemt import run_bemt

import numpy as np


def run_bemt_LLT(bemt_pycfg, wing_LE_coords, alpha, span, root_chord, twist, nstrip, wingpolar, nu):

    # Wing mesh
    wing, x, z = make_wing(
        y_sec=(0.0, span / 2.0),
        chord_sec=(root_chord, root_chord),
        twist_sec=(twist, twist),
        nstrips=nstrip
    )

    y = np.asarray(wing.x_wing[:, 1])

    # Wing coordinates wrt propeller center
    wing_coords = np.asarray(wing.x_wing).copy()

    wing_coords[:, 0] += wing_LE_coords[0] + 0.25 * root_chord 
    wing_coords[:, 1] += wing_LE_coords[1]
    wing_coords[:, 2] += wing_LE_coords[2]

    # Solve BEMT
    va, vr, vu, thrust, power = run_bemt(bemt_pycfg, coordinates=wing_coords)

    va = np.asarray(va)
    vr = np.asarray(vr)
    vu = np.asarray(vu)

    # Cylindrical to Cartesian velocities
    r = np.hypot(wing_coords[:, 1], wing_coords[:, 2])

    er_y = np.divide(wing_coords[:, 1], r, out=np.zeros_like(r), where=r > 0.0)
    er_z = np.divide(wing_coords[:, 2], r, out=np.zeros_like(r), where=r > 0.0)


    U_slipstream = np.column_stack((
        va,
        vr * er_y - vu * er_z,
        vr * er_z + vu * er_y
    ))

    # Run lifting line
    vinf = bemt_pycfg["freestream"]["vinf"]

    lifting = LiftingLine(wing, alpha=alpha, Vinf=vinf, local_speed=True, polar=wingpolar, nu=nu)

    G = np.asarray(lifting.run(U_slipstream))
    F, alpha_eff = lifting.forces(G, U_slipstream)

    n = len(G)

    alpha_rad = np.radians(alpha)
    u_inf = np.array([np.cos(alpha_rad), 0.0, np.sin(alpha_rad)])
    lift_dir = np.array([-np.sin(alpha_rad), 0.0, np.cos(alpha_rad)])

    width = np.asarray(wing.width)
    area = float(np.sum(wing.delta_A))

    lift = np.zeros(n)
    drag = np.zeros(n)
    alpha_geo = np.zeros(n)

    for i in range(n):
        lift[i] = np.dot(F[i], lift_dir)
        drag[i] = np.dot(F[i], u_inf)
        alpha_geo[i] = np.arctan2(np.dot(u_inf, wing.u_n[i]), np.dot(u_inf, wing.u_a[i]))

    return {'y': y,
            'gamma': G * np.asarray(wing.c_bar),
            'lift': lift / width,
            'drag': drag / width,
            'alpha_i': alpha_geo - alpha_eff,
            'CL': np.sum(lift) / area,
            'CDi': np.sum(drag) / area,
            'area': area
            }