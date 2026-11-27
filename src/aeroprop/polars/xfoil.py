"""
Interface between aeroprop and XFOIL polar files.

Expected filenames: airfoilname_Revalue.txt (e.g. naca0012_Re1500000.txt).
XFOIL polar files must contain alpha, CL and CD in their first three columns.
"""

import os
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from types import SimpleNamespace


def read_polars(folder, airfoil_name, n_aoa_vals=100):
    """Read XFOIL polar files and assemble CL/CD tables on a common AoA grid."""

    files = []
    prefix = airfoil_name + '_Re'

    for name in os.listdir(folder):
        if name.startswith(prefix) and name.endswith('.txt'):
            try:
                Re = float(name[len(prefix):-4])
            except ValueError:
                continue
            files.append((Re, os.path.join(folder, name)))

    files.sort()
    if not files:
        raise ValueError(f'No XFOIL polar files found for {airfoil_name} in {folder}')

    polars = []
    for Re, path in files:
        rows = []
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                try:
                    rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    continue

        if len(rows) < 2:
            raise ValueError(f'Not enough polar points in {path}')

        data = np.asarray(rows)
        data = data[np.argsort(data[:, 0])]
        if np.any(np.diff(data[:, 0]) == 0):
            raise ValueError(f'Duplicate angles of attack in {path}')
        polars.append(data)

    # Only use AoA values covered by every Reynolds number polar.
    alpha_min = max(data[0, 0] for data in polars)
    alpha_max = min(data[-1, 0] for data in polars)
    if alpha_min >= alpha_max:
        raise ValueError('XFOIL polars have no common angle-of-attack range')

    aoa_vect = np.linspace(alpha_min, alpha_max, n_aoa_vals)
    Re_vect = np.array([Re for Re, _ in files])
    cl_matrix = np.column_stack([np.interp(aoa_vect, data[:, 0], data[:, 1]) for data in polars])
    cd_matrix = np.column_stack([np.interp(aoa_vect, data[:, 0], data[:, 2]) for data in polars])

    return Re_vect, aoa_vect, cl_matrix, cd_matrix


def get_bemt_polars(folder, airfoil_name, n_aoa_vals=100):
    """Return Reynolds, AoA, CL and CD tables in the BEMT input format."""
    return read_polars(folder, airfoil_name, n_aoa_vals)


def get_liftingline_polars(folder, airfoil_name, n_aoa_vals=100):
    """Return CL and CLalpha interpolators compatible with LiftingLine."""

    Re_vect, aoa_vect, cl_matrix, _ = read_polars(folder, airfoil_name, n_aoa_vals)
    cl_alpha_matrix = np.gradient(cl_matrix, aoa_vect, axis=0)  # per degree

    cl_interpolator = RegularGridInterpolator((aoa_vect, Re_vect), cl_matrix, bounds_error=False, fill_value=None)
    cl_alpha_interpolator = RegularGridInterpolator((aoa_vect, Re_vect), cl_alpha_matrix, bounds_error=False, fill_value=None)

    def evaluate(interpolator, alpha, Re):
        alpha, Re = np.broadcast_arrays(np.atleast_1d(alpha), np.atleast_1d(Re))
        Re = np.clip(Re, Re_vect[0], Re_vect[-1])
        return interpolator(np.column_stack((alpha.ravel(), Re.ravel()))).reshape(alpha.shape)

    return SimpleNamespace(
        cl=lambda alpha, Re: evaluate(cl_interpolator, alpha, Re),
        cl_alpha=lambda alpha, Re: evaluate(cl_alpha_interpolator, alpha, Re)
    )
