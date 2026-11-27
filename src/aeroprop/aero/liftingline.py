from typing import NamedTuple
import numpy as np


class WingMesh(NamedTuple):
    nodes: np.ndarray     # (n + 1, 3) ends of the bound segments on the quarter-chord line, left tip to right tip
    x_wing: np.ndarray    # (n, 3) control points, on the bound segments, midway in the cosine variable (Eq. 36)
    chord: np.ndarray     # (n,) m, at the control points
    twist: np.ndarray     # (n,) rad, at the control points
    width: np.ndarray     # (n,) m
    isec: np.ndarray      # (n,) int, inboard section of each strip (for the polar blend)
    wsec: np.ndarray      # (n,) weight of the outboard section

    delta_l: np.ndarray # (n, 3) bound segment vectors, used by xi
    delta_A: np.ndarray # (n,) Eq. 31
    c_bar: np.ndarray # (n,) Eq. 32
    zeta: np.ndarray # (n, 3) c_bar * delta_l / delta_A, used in the residual
    u_a: np.ndarray # (n, 3) Chordwise unit vector of the section (from twist)
    u_n: np.ndarray # (n, 3) Unit vector normal to the chord, in the section plane (changes with dihedral)
    u_s: np.ndarray # (n, 3) u_a x u_n

def cosine_nodes(span, n, semi_wing=False):
    """Strip edges of the full span, size (n + 1,), from -span / 2 to span / 2, n strips in total (n even).

    semi_wing = False: cosine clustering over the whole span, y = -span / 2 * cos(theta) with theta uniform from 0
        (left tip) to pi (right tip). The strips are small at the tips. For a straight quarter-chord line.
    semi_wing = True: cosine clustering on each semi wing separately (paper Eq. 35), |y| = span / 4 * (1 - cos(theta))
        with theta uniform from 0 (root) to pi (tip). The strips are small at the tips and at the root. For a
        quarter-chord line with a kink at the root (sweep or dihedral).
    """
    if n % 2 != 0:
        raise RuntimeError(f"Invalid number of strips: expected an even number, got {n}.")

    if not semi_wing:
        y = -0.5 * span * np.cos(np.linspace(0.0, np.pi, n + 1))
        y[n // 2] = 0.0                                  # the root, exactly
        return y

    n_semi = n // 2
    theta = np.linspace(0.0, np.pi, n_semi + 1)
    y_semi = 0.25 * span * (1.0 - np.cos(theta))         # from the root to the right tip
    return np.concatenate([-y_semi[:0:-1], y_semi])      # left tip to root, then root to right tip


def make_wing(y_sec=(0.0, 1.0), chord_sec=(1.0, 1.0), twist_sec=(0.0, 0.0), sweep=0.0, dihedral=(0.0), nstrips=40):
    """
    m is the number of sections

    Args
    ----
        All are given for semi wing
        y_sec (tuple): Spanwise position of the sections, size m
        chord_sec (tuple): Chord at each section, size m
        twist_sec (tuple): Twist at each section, size m
        sweep (float): Quarter chord sweep in degree
        dihedral (tuple): Dihedral angle between sections in degree, size m-1
        nstrips (int): Number of strips on the full span, even (more if a section is not on a strip edge)

    The strips are clustered on each semi wing if there is sweep or dihedral, over the whole span otherwise
    (see cosine_nodes).
    """
    y_sec = np.array(y_sec, dtype=float)
    chord_sec = np.array(chord_sec, dtype=float)
    twist_sec = np.array(twist_sec, dtype=float)
    dihedral = np.atleast_1d(dihedral)

    m = y_sec.shape[0]

    if chord_sec.shape[0] != m:
        raise RuntimeError(f"Invalid shape of chord_sec: expected {m}, got {chord_sec.shape[0]}.")
    if twist_sec.shape[0] != m:
        raise RuntimeError(f"Invalid shape of twist_sec: expected {m}, got {twist_sec.shape[0]}.")
    if dihedral.shape[0] != m-1:
        raise RuntimeError(f"Invalid shape of dihedral: expected {m-1}, got {dihedral.shape[0]}.")

    x_sec = y_sec * np.tan(np.radians(sweep))
    z_sec = np.concatenate([[0.0], np.cumsum(np.diff(y_sec) * np.tan(np.radians(dihedral)))])

    span = 2.0 * (np.max(y_sec) - np.min(y_sec))

    # with sweep or dihedral the quarter-chord line has a kink at the root: small strips are needed there too
    semi_wing = bool(sweep != 0.0 or np.any(dihedral != 0.0))

    y_nodes = np.sort(np.concatenate([-y_sec, y_sec, cosine_nodes(span, int(nstrips), semi_wing)]))
    # a cosine node can fall on a section within round-off (y = 0 for an even nstrips): keep one of the two
    y_nodes = y_nodes[np.concatenate([[True], np.diff(y_nodes) > 1e-9 * span])]
    return make_mesh(y_nodes, y_sec, x_sec, z_sec, chord_sec, np.radians(twist_sec), semi_wing), x_sec, z_sec


def make_elliptic_wing(span=10.0, chord_root=1.0, twist=0.0, nstrips=40):
    """
    Elliptic wing with a straight quarter-chord line (no sweep, no dihedral)
    """
    # strip edges of the right semi wing, root included: same cosine distribution as in make_wing without sweep
    y_nodes = cosine_nodes(span, int(nstrips))
    y_sec = y_nodes[int(nstrips) // 2:]

    chord_sec = chord_root * np.sqrt(np.maximum(1.0 - (2.0 * y_sec / span)**2, 0.0))
    twist_sec = twist * np.ones(y_sec.shape[0])
    dihedral = np.zeros(y_sec.shape[0] - 1)

    return make_wing(y_sec, chord_sec, twist_sec, 0.0, dihedral, nstrips)


def make_mesh(y_nodes, y_sec, x_sec, z_sec, chord_sec, twist_sec, semi_wing=False):
    """Strips of the full span from the section values; linear in |y| between sections, symmetric about y = 0.

    x_sec, z_sec: position of the quarter-chord point of each section (sweep and dihedral). twist_sec (rad, nose up)
    is a rotation through the quarter-chord point about the span line of the strip in (y, z), not swept.

    Control points (paper Eq. 36): the control point of a strip is at the middle of its two edges in the cosine
    variable theta of cosine_nodes, not in y. semi_wing must be the value given to cosine_nodes.
    semi_wing = False: theta over the whole span. The control point is closer to the tip on the tip strips.
    semi_wing = True: theta on each semi wing. The control point is also closer to the root on the root strips.
        y_nodes must contain y = 0: a strip cannot cover both semi wings.
    """
    # (n + 1,) cosine variable of the strip edges, then (n,) y of the control points
    half_span = 0.5 * (y_nodes[-1] - y_nodes[0])
    if semi_wing:
        theta_nodes = np.arccos(np.clip(1.0 - 2.0 * np.abs(y_nodes) / half_span, -1.0, 1.0))
        theta = 0.5 * (theta_nodes[1:] + theta_nodes[:-1])
        side = np.sign(y_nodes[1:] + y_nodes[:-1])      # -1 on the left semi wing, +1 on the right one
        y = side * 0.5 * half_span * (1.0 - np.cos(theta))
    else:
        theta_nodes = np.arccos(np.clip(-y_nodes / half_span, -1.0, 1.0))
        theta = 0.5 * (theta_nodes[1:] + theta_nodes[:-1])
        y = -half_span * np.cos(theta)
    # (n,) position of the control point on its bound segment: 0 at the first edge, 1 at the second
    t_control = (y - y_nodes[:-1]) / (y_nodes[1:] - y_nodes[:-1])

    eta = np.abs(y)
    isec = np.clip(np.searchsorted(y_sec, eta, side='right') - 1, 0, y_sec.shape[0] - 2)
    wsec = (eta - y_sec[isec]) / (y_sec[isec + 1] - y_sec[isec])
    eta_nodes = np.abs(y_nodes)
    nodes = np.stack([np.interp(eta_nodes, y_sec, x_sec), y_nodes, np.interp(eta_nodes, y_sec, z_sec)], axis=1)

    # Other parameters
    # (n + 1,)
    chord_nodes = np.interp(eta_nodes, y_sec, chord_sec)
    # (n,) each: the two ends of every strip
    c1, c2 = chord_nodes[:-1], chord_nodes[1:]

    # (n, 3)
    delta_l = nodes[1:] - nodes[:-1]

    # (n,) strip length along the span line
    ds = np.sqrt(delta_l[:, 1]**2 + delta_l[:, 2]**2)

    # (n,) strip length along the span line
    delta_A = 0.5 * (c1 + c2) * ds

    # size (n,) eq. 32
    c_bar = 2.0 / 3.0 * (c1**2 + c1*c2 + c2**2) / (c1 + c2)

    zeta = c_bar[:, None] * delta_l / delta_A[:, None] # (n, 3)

    # Section axes (Fig. 3). The section plane contains x_hat and is normal to the span line of the strip in (y, z),
    # so twist is a rotation about that span line (about y when there is no dihedral).
    # (n,) twist of each strip, rad, nose up
    twist = np.interp(eta, y_sec, twist_sec)
    ct, st = np.cos(twist)[:, None], np.sin(twist)[:, None]

    # (n, 3) spanwise direction of the strip, without the sweep: (0, dy, dz) / ds
    zeros = np.zeros_like(ds)
    span_dir = np.stack([zeros, delta_l[:, 1] / ds, delta_l[:, 2] / ds], axis=1)
    # (n, 3) normal of the untwisted section, x_hat cross span_dir: z_hat without dihedral
    n0 = np.stack([zeros, -span_dir[:, 2], span_dir[:, 1]], axis=1)
    x_hat = np.array([1.0, 0.0, 0.0])

    u_a = ct * x_hat - st * n0      # (n, 3) chordwise, leading edge to trailing edge
    u_n = st * x_hat + ct * n0      # (n, 3) normal to the chord, upwards
    u_s = np.cross(u_a, u_n)       # (n, 3) eq. 29; equal to -span_dir (towards the left tip)

    return WingMesh(nodes=nodes,
                    x_wing=nodes[:-1] + t_control[:, None] * delta_l,
                    chord=np.interp(eta, y_sec, chord_sec),
                    twist=twist,
                    width=y_nodes[1:] - y_nodes[:-1],
                    isec=isec, wsec=wsec,

                    delta_l = delta_l,
                    delta_A = delta_A,
                    c_bar = c_bar,
                    zeta = zeta,
                    u_a = u_a,
                    u_n = u_n,
                    u_s = u_s,
                    )


class LiftingLine:

    def __init__(self, wing, alpha, Vinf, polar=None, nu=None, local_speed=False):
        """polar: section model with cl(alpha_deg, Re) and cl_alpha(alpha_deg, Re) [per degree], for example a
        PolarTable or a NeuralFoilPolar (depaero.polars.polars). None: cl = 2 pi alpha.
        nu: kinematic viscosity, m^2/s, for the Reynolds number of the strips. Needed with a polar.
        local_speed: False: cl is referred to Vinf, as in the paper (Eq. 14). True: cl is referred to the local
            speed of the strip (free stream + u_ext + induced), needed with propellers (u_ext in run)."""
        if polar is not None and nu is None:
            raise RuntimeError("LiftingLine: nu is needed with a polar.")
        self._wing = wing
        self._polar = polar
        self._nu = nu
        self._local_speed = local_speed
        self._alpha_rad = np.radians(alpha)

        # Unit vector of the freestream
        self._uinf = np.array([np.cos(self._alpha_rad), 0.0, np.sin(self._alpha_rad)])
        # Freestream speed
        self._Vinf = Vinf

        n = len(wing.chord)
        # Control point minus node 1 / node 2 of the horseshoe
        self._r1 = np.zeros((n, n, 3))
        self._r2 = np.zeros((n, n, 3))

        self._v = np.zeros((n, n, 3))

        self.initialize_flow()


    def initialize_flow(self):

        x_wing = np.asarray(self._wing.x_wing)
        nodes = np.asarray(self._wing.nodes)
        c_bar = np.asarray(self._wing.c_bar)
        uinf = np.asarray(self._uinf)

        n = len(self._wing.chord)
        # for i in range(n): # loop on control points
        #     for j in range(n): # loop on horseshoe
        #         self._r1[i, j, :] = self._wing.x_wing[i, :] - self._wing.nodes[j, :]
        #         self._r2[i, j, :] = self._wing.x_wing[i, :] - self._wing.nodes[j+1, :]

        # eq. 6
        # for i in range(n): # loop on control points
        #     for j in range(n): # loop on horseshoe
        #         r1 = self._r1[i, j] # size (3,)
        #         r2 = self._r2[i, j] # size (3,)

        #         norm_r1 = np.sqrt(r1[0]**2 + r1[1]**2 + r1[2]**2)
        #         norm_r2 = np.sqrt(r2[0]**2 + r2[1]**2 + r2[2]**2)

        #         uinf_cross_r1 = np.cross(self._uinf, r1)
        #         uinf_cross_r2 = np.cross(self._uinf, r2)

        #         denom_r1 = norm_r1 * (norm_r1 - np.dot(self._uinf, r1))
        #         denom_r2 = norm_r2 * (norm_r2 - np.dot(self._uinf, r2))

        #         bound_term = 0.0
        #         if i != j:
        #             bound_term = (norm_r1 + norm_r2) * np.cross(r1, r2) / ((norm_r1 * norm_r2) * (norm_r1 * norm_r2 + np.dot(r1, r2)))

        #         self._v[i,j] = self._wing.c_bar[j] / (4.0 * np.pi) \
        #                     * (uinf_cross_r2 / denom_r2 \
        #                      + bound_term \
        #                      - uinf_cross_r1 / denom_r1)

        for i in range(n): # loop on control points
            # control point i minus node 1 / node 2 of all the horseshoes, size (n, 3)
            r1 = x_wing[i] - nodes[:-1]
            r2 = x_wing[i] - nodes[1:]
            self._r1[i] = r1
            self._r2[i] = r2

            # size (n,)
            norm_r1 = np.linalg.norm(r1, axis=1)
            norm_r2 = np.linalg.norm(r2, axis=1)
            r1_dot_r2 = np.sum(r1 * r2, axis=1)
            denom_r1 = norm_r1 * (norm_r1 - np.dot(r1, uinf))
            denom_r2 = norm_r2 * (norm_r2 - np.dot(r2, uinf))

            # size (n,); the horseshoe j = i gives 0 / 0 (r1 and r2 opposite), so it is left at 0
            factor = np.zeros(n)
            other = np.arange(n) != i
            factor[other] = (norm_r1[other] + norm_r2[other]) \
                / ((norm_r1[other] * norm_r2[other]) * (norm_r1[other] * norm_r2[other] + r1_dot_r2[other]))

            # eq. 6, one component k at a time, size (n,)
            for k in range(3):
                self._v[i, :, k] = c_bar / (4.0 * np.pi) * (np.cross(uinf, r2)[:, k] / denom_r2
                                                            + factor * np.cross(r1, r2)[:, k]
                                                            - np.cross(uinf, r1)[:, k] / denom_r1)



    def run(self, u_ext=None, G0=None):
        """u_ext: velocity induced by the propellers at the control points x_wing, size (n, 3), m/s.
        None: no propeller.
        G0: first guess of the vortex strengths, size (n,), for example the solution at a close angle of attack.
        None: zero."""

        n = len(self._wing.chord)

        G = np.zeros(n)
        if G0 is not None:
            G = np.asarray(G0)

        if u_ext is None:
            u_ext = np.zeros((n, 3))


        uinf = np.asarray(self._uinf)
        zeta = np.asarray(self._wing.zeta)
        u_n = np.asarray(self._wing.u_n)
        u_a = np.asarray(self._wing.u_a)

        for it in range(5000):
            # local velocity vector divided by Vinf, size (n, 3)
            # in the paper this is vinfty + sum(v_ji G_j) eq. 14; the propellers add u_ext / Vinf
            # v_loc = np.zeros((n, 3))
            # for i in range(n):
            #     v_loc[i] = self._uinf + u_ext[i] / self._Vinf
            #     for j in range(n):
            #         # self._v[i, j] is the velocity at control point i induced by horseshoe j (v_ji in the paper)
            #         v_loc[i] += self._v[i, j] * G[j]
            v_loc = uinf + u_ext / self._Vinf + np.tensordot(self._v, G, axes=(1, 0))

            # cross (v_loc, zeta eq. 17) size (n, 3)
            w = np.cross(v_loc, zeta)

            # Eq 18, 19, size (n,)
            v_n = np.sum(v_loc * u_n, axis=1)
            v_a = np.sum(v_loc * u_a, axis=1)

            # Eq 12 size (n,)
            # this is the effective angle of attack, called alpha_i in the paper
            alpha = np.arctan2(v_n, v_a)

            if self._polar is None:
                # size (n,)
                cl = 2. * np.pi * (alpha - 0.0)

                # Used for Eq. 16, size (n,)
                cl_alpha = 2.0 * np.pi * np.ones(n)
            else:
                # Reynolds number of each strip, with the local speed, size (n,)
                reynolds = np.linalg.norm(v_loc, axis=1) * self._Vinf * np.asarray(self._wing.chord) / self._nu
                
                alpha_deg = np.degrees(np.asarray(alpha))

                # size (n,)
                cl = self._polar.cl(alpha_deg, reynolds)

                # Used for Eq. 16, size (n,). The polar gives it per degree, Eq. 16 needs it per radian
                # d cl / d Re is not in the Jacobian yet (the Reynolds number changes with G through the local speed)
                cl_alpha = self._polar.cl_alpha(alpha_deg, reynolds) * 180.0 / np.pi

            # q size (n,): square of the local speed in the section plane, divided by Vinf^2
            # the lift of the section is 0.5 rho (q Vinf^2) c cl; the paper refers cl to Vinf (q = 1)
            if self._local_speed:
                q = v_a**2 + v_n**2
            else:
                q = np.ones(n)

            # R size (n,) Eq. 14 (with q = 1)
            R = 2.0 * np.linalg.norm(w, axis=1) * G - q * cl

            if np.linalg.norm(R) < 1e-10:
                return G

            # Eq. 16, size (n, n): J[i, j] = dR_i / dG_j
            # self._v[i, j] is the velocity at control point i induced by horseshoe j (v_ji in the paper), size (3,)
            J = np.zeros((n, n))
            # for i in range(n):
            #     w_norm = np.linalg.norm(w[i])
            #     for j in range(n):
            #         v_ji = self._v[i, j]

            #         # 2 w_i . (v_ji x zeta_i) / |w_i| * G_i
            #         J[i, j] = 2.0 * np.dot(w[i], np.cross(v_ji, self._wing.zeta[i])) / w_norm * G[i]

            #         # - dCl_i/dalpha_i * (v_ai (v_ji . u_ni) - v_ni (v_ji . u_ai)) / (v_ai^2 + v_ni^2)
            #         vn_ij = np.dot(v_ji, self._wing.u_n[i])
            #         va_ij = np.dot(v_ji, self._wing.u_a[i])
            #         J[i, j] -= cl_alpha[i] * (v_a[i] * vn_ij - v_n[i] * va_ij) / (v_a[i]**2 + v_n[i]**2)

            #     # extra term of the case j = i: 2 |w_i|
            #     J[i, i] += 2.0 * w_norm
            for i in range(n):
                w_norm = np.linalg.norm(w[i])
                # self._v[i] is v_ji for all the horseshoes j, size (n, 3)
                v_i = self._v[i]

                # 2 w_i . (v_ji x zeta_i) / |w_i| * G_i, size (n,)
                J[i] = 2.0 * np.dot(np.cross(v_i, zeta[i]), w[i]) / w_norm * G[i]

                # - dCl_i/dalpha_i * (v_ai (v_ji . u_ni) - v_ni (v_ji . u_ai)) / (v_ai^2 + v_ni^2)
                vn_i = np.dot(v_i, u_n[i])      # (n,)
                va_i = np.dot(v_i, u_a[i])      # (n,)
                J[i] -= q[i] * cl_alpha[i] * (v_a[i] * vn_i - v_n[i] * va_i) / (v_a[i]**2 + v_n[i]**2)

                # - Cl_i * dq_i/dG_j = - 2 Cl_i (v_ai (v_ji . u_ai) + v_ni (v_ji . u_ni)), not in the paper
                if self._local_speed:
                    J[i] -= 2.0 * cl[i] * (v_a[i] * va_i + v_n[i] * vn_i)

                # extra term of the case j = i: 2 |w_i|
                J[i, i] += 2.0 * w_norm

            delta_G = np.linalg.solve(J, -R)

            G += delta_G 

            print('delta_G', np.linalg.norm(delta_G))
            print('R norm', np.linalg.norm(R))
        return G

    def forces(self, G, u_ext=None):
        """Force on each strip for the vortex strengths G, Eq. 25 before the sum over the strips.

        Returns
        -------
            F: size (n, 3), m^2. Force on strip i divided by (0.5 * rho * Vinf^2). Wing alone, inviscid.
            alpha: size (n,), rad. Effective angle of attack of strip i (Eq. 12).
        """
        n = len(self._wing.chord)

        if u_ext is None:
            u_ext = np.zeros((n, 3))

        F = np.zeros((n, 3))
        alpha = np.zeros(n)
        for i in range(n):
            # local velocity vector divided by Vinf, same as in run
            v_loc = self._uinf + u_ext[i] / self._Vinf
            for j in range(n):
                v_loc += self._v[i, j] * G[j]

            # 2 G_i (v_loc_i x zeta_i) delta_A_i
            F[i] = 2.0 * G[i] * np.cross(v_loc, self._wing.zeta[i]) * self._wing.delta_A[i]

            v_n = np.dot(v_loc, self._wing.u_n[i])
            v_a = np.dot(v_loc, self._wing.u_a[i])
            alpha[i] = np.arctan2(v_n, v_a)

        return F, alpha
