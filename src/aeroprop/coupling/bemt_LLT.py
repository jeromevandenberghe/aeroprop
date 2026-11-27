"""
This interface aims at computing the aerodynamic of a wing located in the wake of a propeller
using the Blade Element Momentum Theory for the propeller, and the Lifting Line theory for the 
aerodynamics.
"""

from aeroprop.aero.liftingline import LiftingLine, make_wing
from aeroprop.propulsion.bemt import run_bemt

import numpy as np

def run_bemt_LLT(bemt_cfg, prop_centers, alpha, span, root_chord, twist, nstrip, wingpolar, nu, rotation_sign=1.0):

    # Wing mesh
    wing, x, z = make_wing(y_sec=(0.0, span / 2.0), chord_sec=(root_chord, root_chord), twist_sec=(twist, twist), nstrips=nstrip)

    y = np.asarray(wing.x_wing[:, 1])

    # BEMT configurations
    bemt_cfg = bemt_cfg if isinstance(bemt_cfg, (list, tuple)) else [bemt_cfg]
    n_propellers = len(bemt_cfg)

    if n_propellers == 0:
        raise ValueError("At least one BEMT configuration is required")

    # Propeller centers in global coordinates
    prop_centers = np.asarray(prop_centers, dtype=float)

    if prop_centers.shape != (n_propellers, 3):
        raise ValueError("prop_centers must have shape (n_propellers, 3)")


    # Propeller rotation directions
    if np.isscalar(rotation_sign):
        rotation_sign = np.full(n_propellers, rotation_sign, dtype=float)
    else:
        rotation_sign = np.asarray(rotation_sign, dtype=float)

    if rotation_sign.shape != (n_propellers,) or not np.all(np.isin(rotation_sign, [-1.0, 1.0])):
        raise ValueError("rotation_sign must contain +1 or -1 for each propeller")

    # LLT control points in global coordinates. Origin: middle of the wing at the leading edge.
    wing_coords = np.asarray(wing.x_wing, dtype=float).copy()
    wing_coords[:, 0] += 0.25 * root_chord

    # Sum the induced velocities of all propellers.
    U_slipstream = np.zeros_like(wing_coords)
    thrust_total = 0.0
    power_total = 0.0

    vinf = float(bemt_cfg[0]["freestream"]["vinf"])

    for i, prop_center in enumerate(prop_centers):

        cfg = bemt_cfg[i]

        if not np.isclose(cfg["freestream"]["vinf"], vinf):
            raise ValueError("All propellers must use the same freestream velocity")

        # LLT control points relative to the current propeller.
        relative = wing_coords - prop_center[None, :]

        # Solve BEMT and evaluate the wake at LLT control points.
        va, vr, vu, thrust, power = run_bemt(cfg, coordinates=relative)

        va = np.asarray(va, dtype=float).reshape(-1)
        vr = np.asarray(vr, dtype=float).reshape(-1)
        vu = np.asarray(vu, dtype=float).reshape(-1)

        if any(len(v) != len(wing_coords) for v in (va, vr, vu)):
            raise ValueError("BEMT returned velocity arrays of incorrect length")

        # Cylindrical coordinates relative to the propeller axis.
        radius = np.hypot(relative[:, 1], relative[:, 2])

        er_y = np.divide(relative[:, 1], radius, out=np.zeros_like(radius), where=radius > 0.0)
        er_z = np.divide(relative[:, 2], radius, out=np.zeros_like(radius), where=radius > 0.0)

        # Cylindrical to Cartesian induced velocities.
        induced_prop = np.column_stack((
            va,
            vr * er_y - rotation_sign[i] * vu * er_z,
            vr * er_z + rotation_sign[i] * vu * er_y
        ))

        # Apply the same slipstream restriction as SDPM.
        prop_radius = float(cfg["geometry"]["radius_tip"])

        mask = (relative[:, 0] > 0.0) & (radius <= prop_radius)
        induced_prop[~mask] = 0.0

        print(f"Propeller {i + 1}: LLT points inside slipstream: {np.count_nonzero(mask)} / {len(mask)}")

        U_slipstream += induced_prop

        thrust_total += float(thrust)
        power_total += float(power)

    if not np.all(np.isfinite(U_slipstream)):
        raise ValueError("BEMT returned non-finite induced velocities")

    # Run lifting line.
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

    return {
        "y": y,
        "gamma": G * np.asarray(wing.c_bar),
        "lift": lift / width,
        "drag": drag / width,
        "alpha_i": alpha_geo - alpha_eff,
        "CL": np.sum(lift) / area,
        "CDi": np.sum(drag) / area,
        "area": area,
        "thrust": thrust_total,
        "power": power_total,
        "propeller_velocity": U_slipstream,
        "wing_coords": wing_coords
    }