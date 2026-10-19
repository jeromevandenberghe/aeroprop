import numpy as np

from aeroprop.aero.liftingline import LiftingLine, make_elliptic_wing

def prandl(alpha, span, area, y):
    ar = span**2 / area
    cl = 2.0 * np.pi * alpha / (1.0 + 2.0 / ar)
    gamma = 2.0 * span * cl / (np.pi * ar) * np.sqrt(1.0 - (2.0 * y / span)**2)

    return {'y': y,
           'gamma': gamma,
           'lift': 2.0 * gamma,                          # Kutta-Joukowski: l = rho V Gamma
           'drag': 2.0 * gamma * cl/(np.pi*ar),                # d_i = l * alpha_i
           'alpha_i': cl/(np.pi*ar) * np.ones_like(y),
           'gamma_cp': 2.0 * span * cl / (np.pi * ar) * np.sqrt(1.0 - (2.0 * y / span)**2),   # at the control points
           'CL': cl,
           'CDi': cl**2 / (np.pi * ar)
           }

def depaero(alpha, span, root_chord, twist, nstrip):
    wing, x, z = make_elliptic_wing(span, root_chord, twist, nstrip)
    lifting = LiftingLine(wing, alpha=alpha, Vinf=1.0)
    G = np.asarray(lifting.run())
    F, alpha_eff = lifting.forces(G)

    n = len(G)

    y = np.asarray(wing.x_wing[:, 1])

    # alpha is in degrees for LiftingLine, the directions below need radians
    alpha_rad = np.radians(alpha)
    u_inf = np.array([np.cos(alpha_rad), 0.0, np.sin(alpha_rad)])
    lift_dir = np.array([-np.sin(alpha_rad), 0.0, np.cos(alpha_rad)])

    width = np.asarray(wing.width)
    area = float(np.sum(wing.delta_A))
    lift = np.zeros(n)      # lift of each strip, m^2
    drag = np.zeros(n)      # induced drag of each strip, m^2
    alpha_geo = np.zeros(n)  # angle of attack without induced velocity, rad
    for i in range(n):
        lift[i] = np.dot(F[i], lift_dir)
        drag[i] = np.dot(F[i], u_inf)
        alpha_geo[i] = np.arctan2(np.dot(u_inf, wing.u_n[i]), np.dot(u_inf, wing.u_a[i]))

    return {'y': y,
            'gamma': G * np.asarray(wing.c_bar),          # Gamma / Vinf, m
            'lift': lift / width,                         # lift per unit span, m
            'drag': drag / width,                         # induced drag per unit span, m
            'alpha_i': alpha_geo - alpha_eff,             # induced angle of attack, rad
            'CL': np.sum(lift) / area,
            'CDi': np.sum(drag) / area,
            'area': float(np.sum(wing.delta_A))
            }


def main():

    import time

    alpha = 10.0
    nstrip = 80

    span = 2.18
    root_chord = 0.45
    twist = 0.0

    t0 = time.time()
    res_da = depaero(alpha, span, root_chord, twist, nstrip)
    tf = time.time()
    res_prandl = prandl(np.radians(alpha), span, res_da['area'], res_da['y'])

    print('DEPAERO in ', tf-t0)

    from matplotlib import pyplot as plt

    plt.figure()
    plt.plot(res_da['y']/span, res_da['gamma'], 's', color='royalblue', markerfacecolor='tab:red', markeredgecolor='red', label='DEPAERO')
    plt.plot(res_prandl['y']/span, res_prandl['gamma'], '-', color='black', label='Prandl')
    plt.legend(frameon=False)
    plt.xlabel(r'$y/b$ [-]')
    plt.ylabel(r'$\Gamma / V_\infty$ [m]')
    plt.draw()

    plt.figure()
    plt.plot(res_da['y']/span, res_da['drag'], 's', color='royalblue', markerfacecolor='tab:red', markeredgecolor='red', label='DEPAERO')
    plt.plot(res_prandl['y']/span, res_prandl['drag'], '-', color='black', label='Prandl')
    plt.legend(frameon=False)
    plt.xlabel(r'$y/b$ [-]')
    plt.ylabel(r"$d_i\,' / (\frac{1}{2} \rho V_\infty^2)$ [m]")
    plt.draw()

    plt.figure()
    plt.plot(res_da['y']/span, res_da['alpha_i'], 's', color='royalblue', markerfacecolor='tab:red', markeredgecolor='red', label='DEPAERO')
    plt.plot(res_prandl['y']/span, res_prandl['alpha_i'], '-', color='black', label='Prandl')
    plt.legend(frameon=False)
    plt.xlabel(r'$y/b$ [-]')
    plt.ylabel(r'$\alpha_i$ [rad]')
    # axis from zero: with the automatic limits the figure zooms on differences of 0.4 %
    plt.ylim(0.0, 1.25 * np.max(res_prandl['alpha_i']))
    plt.draw()

    plt.show()


def test_elliptic_wing():
    alpha = 5.0
    span = 10.0
    num = depaero(alpha, span, 1.0, 0.0, 40)
    ref = prandl(np.radians(alpha), span, num['area'], num['y'])
    # totals. Measured with 40 strips at 5 deg: CL -0.005 %, CDi -0.011 %
    assert abs(num['CL'] / ref['CL'] - 1.0) < 5e-4
    assert abs(num['CDi'] / ref['CDi'] - 1.0) < 5e-4
    # measured: 7e-4 of the root value (the chord of the mesh is linear in each strip, not an exact ellipse)
    assert np.max(np.abs(num['gamma'] - ref['gamma'])) < 2e-3 * np.max(ref['gamma'])
    # induced angle of attack: constant along the span for the elliptic wing
    # measured: -0.01 % on every strip (cosine spacing over the whole span; with the spacing on each semi wing,
    # used with sweep or dihedral, it was +0.45 % on the root strips and -0.19 % on the tip strips)
    assert np.max(np.abs(num['alpha_i'] - ref['alpha_i'][0])) < 1e-3 * ref['alpha_i'][0]


if __name__ == '__main__':
    main()
